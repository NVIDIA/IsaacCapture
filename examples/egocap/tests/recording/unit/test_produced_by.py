# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What a session states of the software that recorded it: the version, the commit of a git checkout and
whether it was changed, a plain absence without one, and what a session from before the record reads as."""

from __future__ import annotations

import shutil
import subprocess
import time
from importlib import metadata
from pathlib import Path

import pytest
import yaml

from egocap.recording import produced_by as module
from egocap.recording.produced_by import PRODUCED_BY_KEY, produced_by, read, source_revision, stamp

ABSENT = {"revision": None, "modified": None}
NOTHING_STATED = {"software": None, "version": None, "revision": None, "modified": None}
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def _run_git(directory: Path, *arguments: str) -> str:
    # The machine's own git settings (signing, hooks, templates) stay out of a repository made for a test.
    settings = ("-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false")
    done = subprocess.run(
        ["git", "-C", str(directory), *settings, *arguments], capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """A git checkout with one committed source file; the file's path."""
    root = tmp_path / "checkout"
    (root / "pkg").mkdir(parents=True)
    source = root / "pkg" / "module.py"
    source.write_text("VALUE = 1\n")
    (root / "other.txt").write_text("a\n")
    _run_git(root, "init", "--quiet")
    _run_git(root, "add", "pkg/module.py", "other.txt")
    _run_git(root, "commit", "--quiet", "-m", "first")
    return source


@pytest.fixture(autouse=True)
def _asked_afresh():
    produced_by.cache_clear()
    yield
    produced_by.cache_clear()


@needs_git
def test_a_clean_checkout_states_its_commit_and_that_nothing_was_changed(checkout: Path):
    head = _run_git(checkout.parent, "rev-parse", "HEAD")
    assert len(head) == 40
    assert source_revision(checkout) == {"revision": head, "modified": False}


@needs_git
def test_a_changed_tracked_file_anywhere_in_the_checkout_is_stated_as_modified(checkout: Path):
    head = _run_git(checkout.parent, "rev-parse", "HEAD")
    (checkout.parents[1] / "other.txt").write_text("b\n")
    assert source_revision(checkout) == {"revision": head, "modified": True}


@needs_git
def test_a_staged_change_is_stated_as_modified(checkout: Path):
    checkout.write_text("VALUE = 2\n")
    _run_git(checkout.parent, "add", "module.py")
    assert source_revision(checkout)["modified"] is True


@needs_git
def test_a_file_git_does_not_track_is_not_a_change(checkout: Path):
    (checkout.parent / "scratch.txt").write_text("notes\n")
    assert source_revision(checkout)["modified"] is False


@needs_git
def test_a_file_the_checkout_does_not_track_has_no_revision(checkout: Path):
    # Installed software inside an environment that some checkout holds is not that checkout's commit.
    installed = checkout.parents[1] / "env" / "module.py"
    installed.parent.mkdir()
    installed.write_text("VALUE = 1\n")
    assert source_revision(installed) == ABSENT


@needs_git
def test_a_directory_that_is_no_checkout_has_no_revision(tmp_path: Path):
    source = tmp_path / "module.py"
    source.write_text("VALUE = 1\n")
    assert source_revision(source) == ABSENT


@needs_git
def test_a_checkout_with_no_commit_yet_has_no_revision(tmp_path: Path):
    source = tmp_path / "module.py"
    source.write_text("VALUE = 1\n")
    _run_git(tmp_path, "init", "--quiet")
    _run_git(tmp_path, "add", "module.py")
    assert source_revision(source) == ABSENT


def test_without_git_installed_there_is_no_revision_and_no_error(tmp_path: Path, monkeypatch):
    empty = tmp_path / "bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    assert source_revision(tmp_path / "module.py") == ABSENT


def test_a_git_that_does_not_answer_is_given_up_on_within_the_budget(tmp_path: Path, monkeypatch):
    stand_in = tmp_path / "bin" / "git"
    stand_in.parent.mkdir()
    # exec: the process this test started is the one that sleeps, and the one the timeout ends.
    stand_in.write_text("#!/bin/sh\nexec sleep 30\n")
    stand_in.chmod(0o755)
    monkeypatch.setenv("PATH", f"{stand_in.parent}:/bin:/usr/bin")
    began = time.monotonic()
    assert source_revision(tmp_path / "module.py", budget_s=0.3) == ABSENT
    assert time.monotonic() - began < 10


def test_no_question_is_asked_once_the_budget_is_spent(tmp_path: Path, monkeypatch):
    def never(*_args, **_kwargs):
        raise AssertionError("git was asked after the budget ran out")

    monkeypatch.setattr(module.subprocess, "run", never)
    assert source_revision(tmp_path / "module.py", budget_s=0.0) == ABSENT


def test_a_commit_whose_changes_could_not_be_read_states_the_commit_and_no_more(tmp_path: Path, monkeypatch):
    commit = "ab" * 20
    answers = {"ls-files": "module.py\n", "rev-parse": commit + "\n", "status": None}
    monkeypatch.setattr(module, "_git", lambda _directory, _deadline, *arguments: answers[arguments[0]])
    assert source_revision(tmp_path / "module.py") == {"revision": commit, "modified": None}


def test_the_record_states_the_installed_version_and_asks_git_once_in_a_process(monkeypatch):
    asked = []

    def revision(source_file: Path):
        asked.append(source_file)
        return {"revision": "cd" * 20, "modified": True}

    monkeypatch.setattr(module, "source_revision", revision)
    first, second = produced_by(), produced_by()
    assert (
        first
        == second
        == {
            "software": "egocap",
            "version": metadata.version("egocap"),
            "revision": "cd" * 20,
            "modified": True,
        }
    )
    # Asked about the file this software runs from, and only the first time.
    assert asked == [Path(module.__file__)]


def test_a_stamp_adds_the_record_beside_a_sessions_own_keys_and_survives_the_file(monkeypatch):
    monkeypatch.setattr(module, "source_revision", lambda _file: dict(ABSENT))
    config = {"meta": {"egocap_station_name": "Station 01"}}
    stamp(config)
    assert config["meta"] == {"egocap_station_name": "Station 01"}
    stated = {"software": "egocap", "version": metadata.version("egocap"), **ABSENT}
    assert config[PRODUCED_BY_KEY] == stated
    assert read(yaml.safe_load(yaml.safe_dump(config))) == stated
    # What a session holds is its own copy: changing it changes no later session's record.
    config[PRODUCED_BY_KEY]["version"] = "edited"
    assert produced_by()["version"] == metadata.version("egocap")


def test_the_record_of_this_tree_is_one_a_reader_takes_whole():
    record = produced_by()
    assert read({PRODUCED_BY_KEY: record}) == record
    # No revision never comes with a word on changes.
    assert record["revision"] is not None or record["modified"] is None


@pytest.mark.parametrize(
    "config",
    [
        {"meta": {"egocap_station_name": "Station 01"}, "numeric_sources": []},  # before the record existed
        {},
        None,
        "text",
        {PRODUCED_BY_KEY: None},
        {PRODUCED_BY_KEY: "0.1.0"},
        {PRODUCED_BY_KEY: {"software": 3, "version": ["0.1.0"], "revision": 7, "modified": "yes"}},
    ],
)
def test_a_session_without_a_usable_record_reads_as_nothing_stated(config):
    assert read(config) == NOTHING_STATED
