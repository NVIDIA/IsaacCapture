# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys

import pytest
import synth
import yaml


@pytest.fixture
def run(repo_root):
    def go(*args):
        return subprocess.run(
            [sys.executable, "-W", "ignore", "-m", "egocap_to_human1m.cli", *map(str, args)],
            capture_output=True,
            text=True,
            env=synth.env_for_cli(repo_root),
            check=False,
        )

    return go


@pytest.fixture
def delivery_file(tmp_path, delivery):
    path = tmp_path / "delivery.yaml"
    path.write_text(yaml.safe_dump(delivery))
    return path


def test_cli_convert_validate_exit_zero_and_json(run, take, delivery_file, out_dir):
    done = run("convert", take, "--metadata", delivery_file, "--output", out_dir)
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout)
    assert report["ok"] is True and report["operation"] == "convert"
    checked = run("validate", out_dir, "--source", take)
    assert checked.returncode == 0, checked.stderr
    assert json.loads(checked.stdout)["operation"] == "validate"


def test_cli_inspect_exit_codes(run, take, delivery_file):
    ok = run("inspect", take, "--metadata", delivery_file)
    assert ok.returncode == 0 and json.loads(ok.stdout)["operation"] == "inspect"
    not_ok = run("inspect", take)  # no delivery file: required evidence is missing
    assert not_ok.returncode == 1
    assert json.loads(not_ok.stdout)["ok"] is False


def test_cli_not_ok_exit_one_leaves_no_output(run, make_take, delivery_file, out_dir):
    bad = make_take(synth.Spec(identity_head_row=4))
    done = run("convert", bad, "--metadata", delivery_file, "--output", out_dir)
    assert done.returncode == 1
    assert json.loads(done.stdout)["ok"] is False
    assert not out_dir.exists()


def test_cli_existing_output_exits_two(run, take, delivery_file, out_dir):
    out_dir.mkdir()
    done = run("convert", take, "--metadata", delivery_file, "--output", out_dir)
    assert done.returncode == 2
    assert "FileExistsError" in done.stderr and done.stdout == ""


def test_cli_wrong_metadata_version_exits_two(run, take, tmp_path, out_dir):
    path = tmp_path / "old.yaml"
    path.write_text("version: 9\n")
    done = run("convert", take, "--metadata", path, "--output", out_dir)
    assert done.returncode == 2 and "ValueError" in done.stderr


def test_cli_missing_source_exits_two(run, tmp_path):
    assert run("inspect", tmp_path / "nope").returncode == 2


def test_cli_argument_error_exits_two(run):
    assert run("convert").returncode == 2
