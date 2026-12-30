# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private per-launch paths retain diagnostics across failure and shutdown."""

import asyncio
import os
import secrets
import stat
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from cloudxr_py_test_ns import oob_teleop_adb as adb


@pytest.fixture
def relay(tmp_path, monkeypatch):
    binary = tmp_path / "turnserver"
    binary.write_text(
        f"#!{sys.executable}\n"
        "from pathlib import Path\n"
        "import sys, time\n"
        "config = Path(sys.argv[2])\n"
        "values = dict(line.split('=', 1) for line in config.read_text().splitlines() if '=' in line)\n"
        "Path(values['log-file']).write_text('relay ready\\n')\n"
        "if Path(__file__).with_name('early').exists(): sys.exit(7)\n"
        "config.with_name('ready').touch()\n"
        "time.sleep(30)\n"
    )
    binary.chmod(0o700)
    directories, processes = [], []
    mkdtemp = adb.mkdtemp

    def directory(**kwargs):
        kwargs["dir"] = tmp_path
        path = mkdtemp(**kwargs)
        directories.append(Path(path))
        return path

    monkeypatch.setattr(adb, "mkdtemp", directory)
    monkeypatch.setattr(adb, "coturn_binary_path", lambda: str(binary))
    credential = secrets.token_urlsafe(24)

    def launch():
        proc = adb.start_coturn(3478, "test-user", credential)
        if proc is not None:
            processes.append(proc)
            deadline = time.monotonic() + 5
            while not Path(proc.log_path).with_name("ready").exists():
                assert proc.poll() is None
                assert time.monotonic() < deadline
                time.sleep(0.01)
        return proc

    yield launch, directories, credential
    for proc in processes:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5)


def test_same_port_launches_use_private_independent_files(relay, caplog):
    launch, directories, credential = relay
    first, second = launch(), launch()
    assert first.log_path != second.log_path
    for directory in directories:
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700
        for name in ("turnserver.conf", "coturn.log"):
            assert stat.S_IMODE((directory / name).stat().st_mode) == 0o600
        assert credential in (directory / "turnserver.conf").read_text()
    assert credential not in caplog.text


def test_shutdown_retains_complete_log(relay):
    launch, directories, _ = relay
    proc = launch()
    content = "first diagnostic\n" + "details\n" * 100
    Path(proc.log_path).write_text(content)
    adb.stop_coturn(proc)
    proc.wait(timeout=5)
    assert Path(proc.log_path).read_text() == content
    assert directories[0].is_dir()


def test_early_exit_retains_log_and_reports_tail(relay, tmp_path, caplog):
    launch, directories, _ = relay
    (tmp_path / "early").touch()
    assert launch() is None
    assert (directories[0] / "coturn.log").read_text() == "relay ready\n"
    assert "relay ready" in caplog.text
    assert "exit code 7" in caplog.text


@pytest.mark.parametrize("failure", ["config", "spawn"])
def test_start_failure_keeps_diagnostics_directory(relay, monkeypatch, caplog, failure):
    launch, directories, _ = relay

    def fail(*args, **kwargs):
        raise OSError("injected failure")

    monkeypatch.setattr(
        adb, "_open_private" if failure == "config" else "_CoturnProcess", fail
    )
    assert launch() is None
    assert directories[0].is_dir()
    assert "injected failure" in caplog.text


async def test_watchdog_reads_each_process_own_log(relay, monkeypatch, caplog):
    launch, _, _ = relay
    first, second = launch(), launch()
    Path(first.log_path).write_text("first failure\n")
    Path(second.log_path).write_text("second failure\n")
    for proc in (first, second):
        proc.terminate()
        proc.wait(timeout=5)
    monkeypatch.setattr(adb, "start_coturn", lambda *args: second)
    box = [first]
    await asyncio.wait_for(
        adb.watch_coturn(
            box, turn_port=3478, user="u", credential="", poll_seconds=0.001
        ),
        timeout=5,
    )
    assert "first failure" in caplog.text
    assert "second failure" in caplog.text
    assert Path(first.log_path).read_text() == "first failure\n"
    assert Path(second.log_path).read_text() == "second failure\n"


def test_temp_root_ignores_inherited_tmpdir(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path / "unsafe"))
    calls = []
    monkeypatch.setattr(
        adb, "mkdtemp", lambda **kwargs: calls.append(kwargs) or str(tmp_path)
    )
    assert adb._coturn_directory() == tmp_path
    assert calls == [{"prefix": "cloudxr-coturn-", "dir": Path("/tmp").resolve()}]


@pytest.mark.parametrize("mode,foreign", [(0o777, False), (0o1777, True)])
def test_unsafe_temp_root_is_refused_before_allocation(monkeypatch, mode, foreign):
    info = SimpleNamespace(
        st_mode=stat.S_IFDIR | mode,
        st_uid=os.geteuid() + 1 if foreign else os.geteuid(),
    )
    monkeypatch.setattr(Path, "stat", lambda *args, **kwargs: info)
    monkeypatch.setattr(Path, "resolve", lambda self, **kwargs: self)
    monkeypatch.setattr(
        adb, "mkdtemp", lambda **kwargs: pytest.fail("unsafe root was used")
    )
    with pytest.raises(OSError, match="unsafe coturn"):
        adb._coturn_directory()
