# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import io
from pathlib import Path
import shlex
import subprocess
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "deploy_sender.py"
spec = importlib.util.spec_from_file_location("deploy_sender", SCRIPT)
deploy_sender = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deploy_sender)

RUN_CONFIG = deploy_sender.RUN_CONFIG
RELEASES_DIR = deploy_sender.RELEASES
RELEASE = "~/camera-streamer/releases/rel"
CONFIGS = SCRIPT.parents[1] / "configs"
LFS_POINTER = (
    "version https://git-lfs.github.com/spec/v1\noid sha256:" + "0" * 64 + "\nsize 12\n"
)


def dry_run_lines(capsys, *argv):
    assert deploy_sender.main(["user@host", "--dry-run", *argv]) == 0
    # A quoted multi-line script spans lines, so split on the marker rather than on newlines.
    return [part.strip() for part in capsys.readouterr().out.split("DRY-RUN ")[1:]]


def remote_scripts(lines):
    """The bash scripts passed to `bash -lc` in the dry-run ssh commands."""
    scripts = []
    for line in lines:
        for word in shlex.split(line):
            if word.startswith("bash -lc "):
                scripts.append(shlex.split(word)[2])
    return scripts


def test_run_config_lives_inside_the_release_source_tree():
    assert RUN_CONFIG == "src/configs/run-config.yaml"


def test_run_uploads_to_and_starts_with_the_run_config(capsys, tmp_path):
    config = tmp_path / "mine.yaml"
    config.write_text("cameras: []\n")
    lines = dry_run_lines(capsys, "run", "--name", "rel", "--config", str(config))
    upload = shlex.split(lines[0])
    assert f"cat > {RELEASES_DIR}/rel/{RUN_CONFIG}" in upload
    (script,) = remote_scripts(lines[1:])
    assert f"./build/argus_sender --config {RUN_CONFIG}" in script


def test_run_passes_verbose_to_the_sender_only_when_asked(capsys, tmp_path):
    config = tmp_path / "c.yaml"
    config.write_text("x: 1\n")
    command = f"./build/argus_sender --config {RUN_CONFIG}"
    (quiet,) = remote_scripts(
        dry_run_lines(capsys, "run", "--name", "rel", "--config", str(config))[1:]
    )
    assert f"{command} --verbose" not in quiet
    (loud,) = remote_scripts(
        dry_run_lines(
            capsys, "run", "--verbose", "--name", "rel", "--config", str(config)
        )[1:]
    )
    assert f"{command} --verbose" in loud


def test_run_checks_for_other_senders_without_matching_itself_and_keeps_its_exit_status(
    monkeypatch, capsys, tmp_path
):
    config = tmp_path / "c.yaml"
    config.write_text("x: 1\n")
    lines = dry_run_lines(capsys, "run", "--name", "rel", "--config", str(config))
    (script,) = remote_scripts(lines[1:])
    # An exact process-name match; a command-line match would also find the shell whose command line holds this script.
    assert "pgrep -x argus_sender" in script
    assert "pgrep -f '/argus_sender'" not in script
    assert script.index("set +e") < script.index("exit 0")
    # A 124 from timeout counts as the time limit only after about that long; a signalled timeout is a failure.
    assert "/proc/uptime" in script  # a wall-clock step must not hide an early stop
    assert "elapsed + 2 >=" in script
    assert "before its 60 s limit" in script


def test_stop_and_reset_patterns_match_the_started_command(capsys):
    started = f"^\\./build/argus_sender --config {RUN_CONFIG}"
    (stop,) = remote_scripts(dry_run_lines(capsys, "stop"))
    assert stop.count(f'pgrep -f "{started}"') == 2
    (reset,) = remote_scripts(dry_run_lines(capsys, "reset"))
    assert f'pgrep -f "{started}"' in reset


def test_stop_daemon_only_stops_the_daemon_and_checks_the_result(capsys):
    started = f"^\\./build/argus_sender --config {RUN_CONFIG}"
    (script,) = remote_scripts(dry_run_lines(capsys, "stop-daemon"))
    assert f'pgrep -f "{started}"' in script
    assert "sudo -n systemctl stop nvargus-daemon.service" in script
    assert "is not running" in script
    assert (
        "inactive|failed" in script
    )  # only a definite stopped state counts; a query error is not "stopped"
    assert "after 20 s" in script
    for broader in ("disable", "restart", "reboot", "rm "):
        assert broader not in script


def deploy_script(monkeypatch, capsys, *extra):
    monkeypatch.setattr(deploy_sender, "repo_root", lambda: Path("/repo"))
    monkeypatch.setattr(
        deploy_sender,
        "git_output",
        lambda root, *args: "" if args[0] == "status" else "abc123def",
    )
    lines = dry_run_lines(capsys, "deploy", *extra, "--name", "rel")
    return remote_scripts(lines)


def test_deploy_checks_for_lfs_remap_pointers_after_the_copy(monkeypatch, capsys):
    scripts = deploy_script(monkeypatch, capsys)
    checks = [s for s in scripts if "git-lfs.github.com/spec/v1" in s]
    assert len(checks) == 1
    assert "*.remap" in checks[0]
    assert scripts.index(checks[0]) == 1  # after prepare, before the build


def test_deploy_dry_run_shows_a_pointer_scan_that_cannot_end_the_deploy(
    monkeypatch, capsys
):
    _, scan, build = deploy_script(monkeypatch, capsys)
    assert "exit" not in scan
    assert "note: these remap files are Git LFS pointers" in scan
    assert "ctest" in build


@pytest.fixture
def lfs_check(monkeypatch, capsys, tmp_path):
    script = next(
        s
        for s in deploy_script(monkeypatch, capsys)
        if "git-lfs.github.com/spec/v1" in s
    )
    release = tmp_path / "release"
    (release / "src/configs").mkdir(parents=True)
    script = script.replace(RELEASE, str(release))
    assert str(release) in script

    def run():
        return subprocess.run(
            ["bash", "-c", script], capture_output=True, text=True, check=False
        )

    return release, run


def test_deploy_notes_pointer_remaps_and_continues(lfs_check):
    release, run = lfs_check
    (release / "src/configs/good.remap").write_bytes(b"\x00\x01binary")
    (release / "src/configs/bad.remap").write_text(LFS_POINTER)
    (release / "src/configs/notes.txt").write_text(LFS_POINTER)
    result = run()
    assert result.returncode == 0, result.stderr
    assert "note: these remap files are Git LFS pointers, not data" in result.stderr
    assert "a config that names one of them cannot be run" in result.stderr
    assert "git lfs install && git lfs pull" in result.stderr
    assert str(release / "src/configs/bad.remap") in result.stderr
    assert "good.remap" not in result.stderr
    assert "notes.txt" not in result.stderr


def test_lfs_check_passes_without_pointers(lfs_check):
    release, run = lfs_check
    (release / "src/configs/good.remap").write_bytes(b"\x00\x01binary")
    result = run()
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


@pytest.mark.parametrize(
    ("archive_status", "extract_status", "hint"),
    # git's own failure, the pipe closing under git, and only the target's tar failing
    [(128, 1, True), (-13, 255, False), (0, 255, False)],
)
def test_a_failed_copy_names_the_lfs_way_out_only_when_git_archive_failed(
    monkeypatch, capsys, archive_status, extract_status, hint
):
    monkeypatch.setattr(deploy_sender, "repo_root", lambda: Path("/repo"))
    monkeypatch.setattr(
        deploy_sender,
        "git_output",
        lambda root, *args: "" if args[0] == "status" else "abc123def",
    )
    monkeypatch.setattr(deploy_sender, "remote", lambda *args: None)
    monkeypatch.setattr(
        deploy_sender.subprocess,
        "Popen",
        lambda *args, **kwargs: SimpleNamespace(
            stdout=io.BytesIO(), wait=lambda: archive_status
        ),
    )
    monkeypatch.setattr(
        deploy_sender.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=extract_status),
    )
    assert deploy_sender.main(["user@host", "deploy", "--name", "rel"]) == 1
    error = capsys.readouterr().err
    assert error.startswith("error: copying the source failed")
    assert ("GIT_LFS_SKIP_SMUDGE=1" in error) is hint
    assert ("names no remap" in error) is hint
    assert hint or error == "error: copying the source failed\n"


@pytest.mark.parametrize(
    ("config", "names"),
    [
        ("remap:\n  file: ../remaps/cam4.remap\n", ["../remaps/cam4.remap"]),
        ("remap: {file: m.remap, capture_width: 2560}\n", ["m.remap"]),
        ('remap: {"file":"m.remap"}\n', ["m.remap"]),
        ("remap: [m.remap]\n", ["m.remap"]),
        ('file: "../remaps/wrist left.remap"\n', ["../remaps/wrist left.remap"]),
        ("file: 'it''s.remap'\n", ["it's.remap"]),
        ("file: /opt/maps/wrist.remap\n", ["/opt/maps/wrist.remap"]),
        ("file: ../../maps/./v2/../wrist.remap\n", ["../../maps/./v2/../wrist.remap"]),
        ("# file: ../remaps/old.remap\n", []),
        ("  # file: 'old.remap'\nfile: new.remap  # was older.remap\n", ["new.remap"]),
        ("file: maps/cam#4.remap\n", ["maps/cam#4.remap"]),
        ('file: "maps/cam #4.remap" # "old.remap"\n', ["maps/cam #4.remap"]),
        ("file: &wrist ../remaps/cam4.remap\n", ["../remaps/cam4.remap"]),
        ("file: >-\n  ../remaps/cam4.remap\n", ["../remaps/cam4.remap"]),
        (
            "- {file: one.remap}\n- {file: two.remap}\n- {file: one.remap}\n",
            ["one.remap", "two.remap"],
        ),
        # A quote that does not close on its line must not hide the lines after it.
        (
            "note: mix 'n match\nfile: a.remap\nnote: say \"hi\nfile: 'b.remap'\n",
            ["a.remap", "b.remap"],
        ),
        ("file: maps/cam4.remap.bak\nid: remap\nremapped: true\n", []),
        ("cameras: []\n", []),
    ],
)
def test_remap_names_finds_what_a_config_names(config, names):
    assert deploy_sender.remap_names(config) == names


def test_remap_names_reads_the_shipped_configs():
    names = {
        path.name: deploy_sender.remap_names(path.read_text())
        for path in CONFIGS.glob("*.yaml")
    }
    default = names.pop("cameras.yaml")
    assert default == ["../remaps/cam4.remap", "../remaps/cam5.remap"]
    # Relative to the config's directory, as the sender resolves them.
    assert all((CONFIGS / name).is_file() for name in default)
    assert not any(names.values()), names


@pytest.fixture
def run_guard(capsys, tmp_path):
    """What `run` does on the target before it starts the sender, against a release under tmp_path."""
    release = tmp_path / "release"
    (release / "src/configs").mkdir(parents=True)
    (release / "src/remaps").mkdir()
    (release / "build").mkdir()
    (release / "build/argus_sender").write_text("#!/bin/sh\n")
    (release / "build/argus_sender").chmod(0o755)

    def run(config_text):
        config = tmp_path / "config.yaml"
        config.write_text(config_text)
        lines = dry_run_lines(capsys, "run", "--name", "rel", "--config", str(config))
        (script,) = remote_scripts(lines[1:])
        guard, start = script.split("\ncd $d\n")
        assert f"./build/argus_sender --config {RUN_CONFIG}" in start
        return subprocess.run(
            ["bash", "-c", guard.replace(RELEASE, str(release))],
            capture_output=True,
            text=True,
            check=False,
        )

    return release, run


def test_run_refuses_a_config_that_names_a_pointer_remap(run_guard):
    release, run = run_guard
    (release / "src/remaps/cam4.remap").write_text(LFS_POINTER)
    (release / "src/remaps/cam5.remap").write_bytes(b"RMAP\x00\x01binary")
    result = run(
        "streams:\n"
        "  - output: {remap: {file: ../remaps/cam4.remap}}\n"
        "  - output: {remap: {file: ../remaps/cam5.remap}}\n"
    )
    assert result.returncode == 1
    assert "the config names these remap files, which are Git LFS pointers" in (
        result.stderr
    )
    assert "git lfs install && git lfs pull" in result.stderr
    assert f"{release}/src/configs/../remaps/cam4.remap" in result.stderr
    assert "cam5.remap" not in result.stderr


def test_run_leaves_a_remap_it_does_not_find_to_the_sender(run_guard):
    release, run = run_guard
    (release / "src/remaps/wrist left.remap").write_bytes(b"RMAP\x00\x01binary")
    result = run(
        "a: {file: ../remaps/absent.remap}\nb:\n  file: ../remaps/wrist left.remap\n"
    )
    assert result.returncode == 0, result.stderr
    assert "remap" not in result.stderr


def test_run_checks_an_absolute_or_quoted_remap_where_the_sender_opens_it(
    run_guard, tmp_path
):
    release, run = run_guard
    elsewhere = tmp_path / "other maps"
    elsewhere.mkdir()
    (elsewhere / "wrist.remap").write_text(LFS_POINTER)
    (release / "src/configs/it's here.remap").write_text(LFS_POINTER)
    result = run(
        f"a: {{file: '{elsewhere}/wrist.remap'}}\nb: {{file: \"it's here.remap\"}}\n"
    )
    assert result.returncode == 1
    assert f"\n{elsewhere}/wrist.remap\n" in result.stderr
    assert f"{release}/src/configs/it's here.remap\n" in result.stderr


def test_run_checks_only_the_remaps_the_config_names(run_guard):
    release, run = run_guard
    (release / "src/remaps/cam4.remap").write_text(LFS_POINTER)
    (release / "src/remaps/cam5.remap").write_bytes(b"RMAP\x00\x01binary")
    result = run("remap:\n  file: ../remaps/cam5.remap\n")
    assert result.returncode == 0, result.stderr
    assert "remap" not in result.stderr


def test_run_with_a_config_that_names_no_remap_is_not_checked(run_guard, capsys):
    release, run = run_guard
    (release / "src/remaps/cam4.remap").write_text(LFS_POINTER)
    config = release / "mono.yaml"
    config.write_text("streams:\n  - {id: head, type: mono}  # no cam4.remap\n")
    lines = dry_run_lines(capsys, "run", "--name", "rel", "--config", str(config))
    (script,) = remote_scripts(lines[1:])
    assert "git-lfs" not in script
    assert "remap" not in script
    result = run(config.read_text())
    assert result.returncode == 0, result.stderr
    assert "remap" not in result.stderr


SIPL_CHECK_FILES = (
    "/usr/lib/nvsipl_drv/libnvuddf_shw5g_cameramodule_library.so",
    "/usr/lib/nvsipl_drv/libnvsipl_qry_vb1940.so",
    "/var/nvidia/nvcam/settings/sipl/SHW5G.nito",
)


def test_deploy_with_sipl_checks_the_shipped_platform_file_and_system_files(
    monkeypatch, capsys
):
    scripts = deploy_script(monkeypatch, capsys, "--with-sipl")
    (check,) = [s for s in scripts if "nvsipl_query" in s]
    assert "nvsipl_query -t src/configs/shw5g_csi_cd.json -c SHW5G_2" in check
    for path in SIPL_CHECK_FILES:
        assert path in check


def test_deploy_without_sipl_has_no_sipl_check(monkeypatch, capsys):
    scripts = deploy_script(monkeypatch, capsys)
    assert not any("nvsipl_query" in s for s in scripts)


def test_deploy_replace_stops_senders_and_deletes_only_the_release_before_preparing(
    monkeypatch, capsys
):
    scripts = deploy_script(monkeypatch, capsys, "--replace")
    stop, delete, prepare = scripts[0], scripts[1], scripts[2]
    assert "kill -INT" in stop
    assert delete.strip() == f"rm -rf {RELEASES_DIR}/rel"
    assert "already exists" in prepare


def test_deploy_without_replace_still_refuses_an_existing_release(monkeypatch, capsys):
    scripts = deploy_script(monkeypatch, capsys)
    assert not any(s.strip().startswith("rm -rf") for s in scripts)
    assert "already exists" in scripts[0]


def test_reboot_dry_run_checks_sudo_and_no_running_sender_before_rebooting(capsys):
    lines = dry_run_lines(capsys, "reboot")
    (script,) = remote_scripts(lines[:1])
    assert "run 'stop' first" in script
    assert "sudo -n true" in script
    assert "sudo -n systemctl reboot" in lines[-1]


def _reboot_environment(monkeypatch, ssh_results):
    """Stand in for ssh and the clock: the reboot command, then each ssh probe's exit status in turn."""
    calls = []
    results = iter(ssh_results)
    clock = [0.0]

    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=next(results))

    monkeypatch.setattr(deploy_sender.subprocess, "run", run)
    monkeypatch.setattr(deploy_sender.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        deploy_sender.time,
        "sleep",
        lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    )
    return calls


def test_reboot_returns_once_ssh_answers_again(monkeypatch, capsys):
    # Pre-check script, the reboot (its status is meaningless), a probe that fails, then one that answers.
    calls = _reboot_environment(monkeypatch, [0, 255, 255, 0])
    deploy_sender.cmd_reboot("user@host", 60, False)
    assert "target is back" in capsys.readouterr().out
    assert "sudo -n systemctl reboot" in calls[1][-1]
    assert len(calls) == 4


def test_reboot_fails_when_ssh_never_comes_back(monkeypatch):
    _reboot_environment(monkeypatch, [0, 255] + [255] * 50)
    with pytest.raises(
        deploy_sender.DeployError, match="did not accept ssh within 30 s"
    ):
        deploy_sender.cmd_reboot("user@host", 30, False)
