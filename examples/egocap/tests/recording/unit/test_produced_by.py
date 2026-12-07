# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What a session states of the software that recorded it: the version, the commit of a git checkout and
whether it was changed, a plain absence without one, what a session from before the record reads as, and that
opening a session never waits for git."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from importlib import metadata
from pathlib import Path

import pytest
import yaml

from egocap.recording import produced_by as module
from egocap.recording.produced_by import (
    PRODUCED_BY_KEY,
    produced_by,
    read,
    resolve_early,
    source_revision,
    stamp,
)

ABSENT = {"revision": None, "modified": None}
NOTHING_STATED = {"software": None, "version": None, "revision": None, "modified": None}
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def _run_git(directory: Path, *arguments: str) -> str:
    # git's own variables (GIT_DIR and its like, which git sets for hooks) would turn these commands on some
    # other repository, a developer's real one among them; the machine's settings stay out as well.
    environment = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    environment |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    settings = ("-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false")
    done = subprocess.run(
        ["git", "-C", str(directory), *settings, *arguments],
        capture_output=True,
        text=True,
        check=True,
        env=environment,
    )
    return done.stdout.strip()


def _make_checkout(root: Path) -> Path:
    (root / "pkg").mkdir(parents=True)
    source = root / "pkg" / "module.py"
    source.write_text("VALUE = 1\n")
    (root / "other.txt").write_text("a\n")
    _run_git(root, "init", "--quiet")
    _run_git(root, "add", "pkg/module.py", "other.txt")
    _run_git(root, "commit", "--quiet", "-m", "first")
    return source


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """A git checkout with one committed source file; the file's path."""
    return _make_checkout(tmp_path / "checkout")


def _point_git_at(repository: Path, monkeypatch) -> None:
    # What git exports to a hook it runs, in a linked worktree most of all.
    monkeypatch.setenv("GIT_DIR", str(repository / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(repository))
    monkeypatch.setenv("GIT_INDEX_FILE", str(repository / ".git" / "index"))
    monkeypatch.setenv("GIT_COMMON_DIR", str(repository / ".git"))


def _forget() -> None:
    asking = module._resolving
    if asking is not None:
        asking.join(timeout=30)
    module._resolved = None
    module._resolving = None


@pytest.fixture(autouse=True)
def _asked_afresh():
    _forget()
    yield
    _forget()


@needs_git
def test_the_tests_own_git_commands_leave_a_repository_named_by_the_environment_untouched(
    tmp_path: Path, monkeypatch
):
    bystander = tmp_path / "bystander"
    bystander.mkdir()
    _run_git(bystander, "init", "--quiet")
    (bystander / "kept.txt").write_text("kept\n")

    def state() -> list[tuple[str, bytes | None]]:
        return [
            (str(path), path.read_bytes() if path.is_file() else None) for path in sorted(bystander.rglob("*"))
        ]

    before = state()
    _point_git_at(bystander, monkeypatch)
    source = _make_checkout(tmp_path / "checkout")
    head = _run_git(source.parent, "rev-parse", "HEAD")
    assert source_revision(source) == {"revision": head, "modified": False}
    # Nothing was committed, staged or written there: not by the fixture, not by the question.
    assert state() == before and not (bystander / ".git" / "index").exists()
    with pytest.raises(subprocess.CalledProcessError):
        _run_git(bystander, "rev-parse", "--verify", "HEAD")


@needs_git
def test_a_repository_named_by_the_environment_is_not_the_one_asked_about(tmp_path: Path, monkeypatch):
    source = _make_checkout(tmp_path / "checkout")
    other = tmp_path / "other"
    other.mkdir()
    (other / "module.py").write_text("VALUE = 3\n")
    _run_git(other, "init", "--quiet")
    _run_git(other, "add", "module.py")
    _run_git(other, "commit", "--quiet", "-m", "another")
    head, another = _run_git(source.parent, "rev-parse", "HEAD"), _run_git(other, "rev-parse", "HEAD")
    assert head != another
    _point_git_at(other, monkeypatch)
    monkeypatch.setenv("GIT_NAMESPACE", "elsewhere")
    monkeypatch.setenv("GIT_OBJECT_DIRECTORY", str(other / ".git" / "objects"))
    assert source_revision(source) == {"revision": head, "modified": False}


def test_git_is_given_none_of_its_own_variables_but_the_two_this_module_sets(monkeypatch):
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "GIT_NAMESPACE", "GIT_PREFIX"):
        monkeypatch.setenv(name, "elsewhere")
    monkeypatch.setenv("SOMETHING_ELSE", "kept")
    environment = module._git_environment()
    assert {name: value for name, value in environment.items() if name.startswith("GIT_")} == {
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_TERMINAL_PROMPT": "0",
    }
    assert environment["SOMETHING_ELSE"] == "kept" and environment["PATH"] == os.environ["PATH"]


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


@pytest.mark.parametrize("head_after", ["cd" * 20 + "\n", None])
def test_a_checkout_that_moved_while_it_was_asked_states_the_first_commit_and_no_word_on_changes(
    tmp_path: Path, monkeypatch, head_after
):
    commit = "ab" * 20
    # The clean answer is about the commit that landed in between, not about the one read first.
    heads = iter([commit + "\n", head_after])
    answers = {"ls-files": lambda: "module.py\n", "rev-parse": lambda: next(heads), "status": lambda: ""}
    monkeypatch.setattr(module, "_git", lambda _directory, _deadline, *arguments: answers[arguments[0]]())
    assert source_revision(tmp_path / "module.py") == {"revision": commit, "modified": None}


@needs_git
def test_a_commit_landing_between_the_questions_is_not_reported_as_an_unchanged_first_commit(
    checkout: Path, monkeypatch
):
    first = _run_git(checkout.parent, "rev-parse", "HEAD")
    real = module._git

    def commit_lands_before_status(directory, deadline, *arguments):
        if arguments[0] == "status":
            checkout.write_text("VALUE = 2\n")
            _run_git(checkout.parent, "commit", "--quiet", "-am", "second")
        return real(directory, deadline, *arguments)

    monkeypatch.setattr(module, "_git", commit_lands_before_status)
    assert source_revision(checkout) == {"revision": first, "modified": None}
    assert _run_git(checkout.parent, "rev-parse", "HEAD") != first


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
    produced_by()
    config = {"meta": {"egocap_station_name": "Station 01"}}
    stamp(config)
    assert config["meta"] == {"egocap_station_name": "Station 01"}
    stated = {"software": "egocap", "version": metadata.version("egocap"), **ABSENT}
    assert config[PRODUCED_BY_KEY] == stated
    assert read(yaml.safe_load(yaml.safe_dump(config))) == stated
    # What a session holds is its own copy: changing it changes no later session's record.
    config[PRODUCED_BY_KEY]["version"] = "edited"
    assert produced_by()["version"] == metadata.version("egocap")


def test_a_stamp_before_git_has_answered_states_no_revision_and_does_not_wait(monkeypatch):
    asked, answer = threading.Event(), threading.Event()

    def slow(_file: Path):
        asked.set()
        answer.wait(timeout=30)
        return {"revision": "ef" * 20, "modified": False}

    monkeypatch.setattr(module, "source_revision", slow)
    early, later = {}, {}
    try:
        began = time.monotonic()
        stamp(early)
        waited = time.monotonic() - began
        # The stamp itself set the question going, on another thread.
        assert asked.wait(timeout=30)
    finally:
        answer.set()
    assert waited < 5
    version = metadata.version("egocap")
    assert early[PRODUCED_BY_KEY] == {"software": "egocap", "version": version, **ABSENT}
    module._resolving.join(timeout=30)
    stamp(later)
    assert later[PRODUCED_BY_KEY] == {
        "software": "egocap",
        "version": version,
        "revision": "ef" * 20,
        "modified": False,
    }


def test_git_is_never_asked_on_the_thread_that_stamps_and_only_once_however_often_it_is_set_going(monkeypatch):
    askers = []

    def revision(_file: Path):
        askers.append(threading.current_thread())
        return dict(ABSENT)

    monkeypatch.setattr(module, "source_revision", revision)
    resolve_early()
    resolve_early()
    stamp({})
    module._resolving.join(timeout=30)
    stamp({})
    assert askers == [module._resolving] and askers[0] is not threading.current_thread()
    assert askers[0].daemon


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
