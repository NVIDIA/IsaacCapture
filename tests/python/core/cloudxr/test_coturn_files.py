# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Own coturn files with the process that can reopen them."""

import asyncio
import gc
import os
import secrets
import signal
import shutil
import stat
import subprocess
import tempfile
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock

import pytest

# Match the lifecycle import so mocks reach the same module instance.
from isaaccapture.cloudxr import oob_teleop_adb as adb
from isaaccapture.cloudxr.oob_teleop_lifecycle import OobLifecycle, RecoveryConfig


def lifecycle(proc=None):
    state = OobLifecycle(
        hub=None,
        resolved_port=48322,
        usb_local=True,
        host_client=False,
        config=RecoveryConfig(60, 5),
        turn_port=3478,
    )
    state.coturn = proc
    return state


def write_relay(root):
    binary = root / "turnserver"
    binary.write_text(
        f"#!{sys.executable}\n"
        + """
from pathlib import Path
import signal, sys, time
root = Path(__file__).parent
config = Path(sys.argv[2])
values = dict(line.split('=', 1) for line in config.read_text().splitlines() if '=' in line)
log = Path(values['log-file'])
log.write_text('relay ready\\n')
mode = (root / 'mode').read_text() if (root / 'mode').exists() else 'live'
if mode == 'early': sys.exit(7)
if mode == 'ignore-term': signal.signal(signal.SIGTERM, signal.SIG_IGN)
config.with_name('ready').touch()
deadline = time.monotonic() + 30
while not (root / 'stop').exists() and time.monotonic() < deadline:
    time.sleep(.01)
"""
    )
    binary.chmod(0o700)
    return binary


@asynccontextmanager
async def watching(monkeypatch, launch, first):
    box = [first]
    monkeypatch.setattr(adb, "start_coturn", launch)
    task = asyncio.create_task(
        adb.watch_coturn(
            box, turn_port=3478, user="test-user", credential="", poll_seconds=0.001
        )
    )
    try:
        deadline = time.monotonic() + 5
        while box[0] is first:
            assert not task.done(), task.exception()
            assert time.monotonic() < deadline
            await asyncio.sleep(0.01)
        yield box[0], task
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


# Reuse this bounded relay for failure cases; separate child protocols obscure ownership.
@pytest.fixture
def relay(tmp_path, monkeypatch):
    binary = write_relay(tmp_path)
    mode = tmp_path / "mode"
    directories = []

    mkdtemp = adb.mkdtemp

    def directory(**kwargs):
        kwargs["dir"] = tmp_path
        owned = mkdtemp(**kwargs)
        directories.append(Path(owned))
        return owned

    monkeypatch.setattr(adb, "mkdtemp", directory)
    monkeypatch.setattr(adb, "coturn_binary_path", lambda: str(binary))
    credential = secrets.token_urlsafe(24)
    processes = []
    child_pids = []
    start = adb.start_coturn

    def launch(port=3478, user="test-user", secret=None):
        proc = start(port, user, credential if secret is None else secret)
        if proc is not None:
            processes.append(proc)
            child_pids.append(proc.pid)
            deadline = time.monotonic() + 5
            while not (Path(proc.directory.name) / "ready").exists():
                assert proc.poll() is None, "stand-in exited before becoming ready"
                assert time.monotonic() < deadline
                time.sleep(0.01)
        return proc

    yield launch, processes, directories, mode, credential
    # A failing ownership assertion may drop the only retained Popen handle.
    binary.with_name("stop").touch()
    for proc in processes:
        adb.stop_coturn(proc)
    for pid in child_pids:
        try:
            os.waitpid(pid, 0)
        except ChildProcessError:
            # stop_coturn or Popen may already have reaped this child.
            pass


def test_private_files_live_until_the_owned_process_stops(relay, caplog):
    launch, _, directories, _, credential = relay
    proc = launch()
    directory = directories[0]
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    for name in ("turnserver.conf", "coturn.log"):
        assert stat.S_IMODE((directory / name).stat().st_mode) == 0o600
    assert credential in (directory / "turnserver.conf").read_text()
    assert credential not in caplog.text
    assert adb._tail_file(proc.log_path, 20) == "relay ready"

    adb.stop_coturn(proc)
    assert proc.poll() is not None
    assert not directory.exists()


def test_same_port_launches_have_separate_files(relay):
    launch, _, directories, _, _ = relay
    first = launch()
    second = launch()
    assert first.log_path != second.log_path
    assert len(set(directories)) == 2
    assert all(directory.exists() for directory in directories)


@pytest.mark.parametrize(
    ("failure", "retain"),
    [
        ("directory", False),
        ("config", False),
        ("spawn", False),
        ("config", True),
        ("spawn", True),
    ],
)
def test_start_failure_preserves_result_and_reports_leftovers(
    relay, monkeypatch, caplog, failure, retain
):
    if retain and os.geteuid() == 0:
        pytest.skip("root bypasses owner directory permissions")
    launch, _, directories, _, _ = relay

    def fail(*args, **kwargs):
        if retain:
            (directories[0] / "retained").touch()
            directories[0].chmod(0o500)
        raise OSError("original startup failure")

    target = {
        "directory": "mkdtemp",
        "config": "_open_private",
        "spawn": "_CoturnProcess",
    }[failure]
    monkeypatch.setattr(adb, target, fail)
    try:
        assert launch() is None
        assert "original startup failure" in caplog.text
        if retain:
            assert "retained for manual cleanup" in caplog.text
            assert str(directories[0]) in caplog.text
        else:
            assert not any(directory.exists() for directory in directories)
    finally:
        if retain:
            directories[0].chmod(0o700)
            shutil.rmtree(directories[0])


def test_early_exit_reports_tail_and_removes_files(relay, caplog):
    launch, _, directories, mode, _ = relay
    mode.write_text("early")
    assert launch() is None
    assert not directories[0].exists()
    assert "relay ready" in caplog.text


def test_stop_waits_for_forced_exit_before_removing_files(relay, monkeypatch):
    launch, _, directories, mode, _ = relay
    mode.write_text("ignore-term")
    proc = launch()
    wait = proc.wait
    first = True

    def interrupted_stop(timeout):
        nonlocal first
        if first:
            first = False
            raise subprocess.TimeoutExpired(proc.args, timeout)
        return wait(timeout=timeout)

    monkeypatch.setattr(proc, "wait", interrupted_stop)
    adb.stop_coturn(proc)
    assert proc.returncode == -signal.SIGKILL
    assert not directories[0].exists()


def test_failed_stop_keeps_live_process_files(tmp_path):
    directory = TemporaryDirectory(dir=tmp_path)
    proc = MagicMock(pid=123)
    proc.directory = directory
    proc.poll.return_value = None
    proc.cleanup_files.side_effect = directory.cleanup
    proc.terminate.side_effect = OSError("stop failed")
    proc.kill.side_effect = OSError("kill failed")
    try:
        adb.stop_coturn(proc)
        assert Path(directory.name).exists()
    finally:
        directory.cleanup()


def test_dead_process_tail_is_reported_before_cleanup(relay, caplog):
    launch, _, directories, _, _ = relay
    proc = launch()
    proc.terminate()
    proc.wait(timeout=5)
    adb.stop_coturn(proc)
    assert "exited before shutdown" in caplog.text
    assert "relay ready" in caplog.text
    assert not directories[0].exists()


def test_repeated_stop_leaves_a_replacement_at_the_old_path_alone(relay, caplog):
    launch, _, directories, _, _ = relay
    proc = launch()
    adb.stop_coturn(proc)
    directory = directories[0]
    directory.mkdir()
    replacement = directory / "coturn.log"
    replacement.write_text("replacement must not be read or deleted")
    caplog.clear()

    adb.stop_coturn(proc)

    assert replacement.read_text() == "replacement must not be read or deleted"
    assert "replacement must not be read or deleted" not in caplog.text


@pytest.mark.parametrize("consumer", ["cleanup", "stop", "watch"])
def test_concurrent_retirement_preserves_reused_path(
    tmp_path, monkeypatch, caplog, consumer
):
    directory = TemporaryDirectory(dir=tmp_path)
    path = Path(directory.name)
    (path / "coturn.log").write_text("owned log")
    proc = adb._CoturnProcess([sys.executable, "-c", "pass"], directory)
    proc.wait(timeout=5)
    cleanup, tail = directory.cleanup, adb._tail_file
    entered, contended, release, replaced = (threading.Event() for _ in range(4))
    lock, calls = threading.Lock(), []
    replacement = "retired pathname must not be read or deleted"

    class ObservedLock:
        def __enter__(self):
            if not lock.acquire(blocking=False):
                contended.set()
                assert lock.acquire(timeout=5)

        def __exit__(self, *args):
            lock.release()

    def retire():
        calls.append(True)
        if len(calls) == 1:
            entered.set()
            assert release.wait(5)
            cleanup()
            path.mkdir()
            (path / "coturn.log").write_text(replacement)
            replaced.set()
        else:
            contended.set()  # An unlocked cleanup reaches the directory twice.
            assert replaced.wait(5)
            cleanup()

    def delayed_tail(filename, lines):
        contended.set()  # An unlocked reader reaches the reused pathname.
        assert replaced.wait(5)
        return tail(filename, lines)

    def consume():
        if consumer == "cleanup":
            proc.cleanup_files()
        elif consumer == "stop":
            adb.stop_coturn(proc)
        else:
            asyncio.run(
                adb.watch_coturn(
                    [proc],
                    turn_port=3478,
                    user="test-user",
                    credential="",
                    poll_seconds=0,
                )
            )

    monkeypatch.setattr(proc, "_cleanup_lock", ObservedLock(), raising=False)
    monkeypatch.setattr(directory, "cleanup", retire)
    monkeypatch.setattr(adb, "_tail_file", delayed_tail)
    monkeypatch.setattr(adb, "start_coturn", lambda *args: None)
    with ThreadPoolExecutor(max_workers=2) as pool:
        retired = pool.submit(proc.cleanup_files)
        try:
            assert entered.wait(5)
            consumed = pool.submit(consume)
            assert contended.wait(5)
        finally:
            release.set()
        retired.result(timeout=5)
        consumed.result(timeout=5)
    assert len(calls) == 1
    assert (path / "coturn.log").read_text() == replacement
    assert replacement not in caplog.text


async def test_restart_uses_new_files_and_cleans_both_dead_processes(
    relay, monkeypatch
):
    launch, _, directories, _, _ = relay
    first = launch()
    first.terminate()
    first.wait(timeout=5)
    async with watching(monkeypatch, launch, first) as (second, task):
        assert not directories[0].exists()
        assert Path(second.directory.name).exists()
        second.terminate()
        second.wait(timeout=5)
        await asyncio.wait_for(task, timeout=5)
        assert not any(directory.exists() for directory in directories)


def test_tail_refuses_fifo_without_waiting_for_a_writer(tmp_path):
    fifo = tmp_path / "log"
    os.mkfifo(fifo, 0o600)
    assert adb._tail_file(str(fifo), 20) == ""


def test_tail_refuses_symlink(tmp_path):
    target = tmp_path / "target"
    target.write_text("private")
    link = tmp_path / "log"
    link.symlink_to(target)
    assert adb._tail_file(str(link), 20) == ""


async def test_recovery_retains_a_relay_that_cannot_be_stopped(relay, monkeypatch):
    launch, processes, directories, _, _ = relay
    state = lifecycle()
    state.coturn = launch()
    processes.clear()  # The lifecycle must be the only owner of the process handle.
    starts = []
    monkeypatch.setattr(adb, "verify_coturn_listening", lambda _port: False)
    monkeypatch.setattr(adb, "start_coturn", lambda *args: starts.append(args))

    def refuse_stop(self):
        raise OSError("injected failure to signal relay")

    try:
        with monkeypatch.context() as stop_failure:
            stop_failure.setattr(adb._CoturnProcess, "terminate", refuse_stop)
            stop_failure.setattr(adb._CoturnProcess, "kill", refuse_stop)
            for _ in range(2):
                with pytest.raises(adb.OobAdbError, match="could not be stopped"):
                    await state._ensure_coturn()
                gc.collect()
                assert state.coturn.poll() is None
                assert directories[0].exists()
                assert (directories[0] / "turnserver.conf").is_file()
                assert not starts
                assert not state._turn_listener_ready
    finally:
        if state.coturn is not None:
            state.coturn.terminate()
            state.coturn.wait(timeout=5)
            adb.stop_coturn(state.coturn)
    assert not directories[0].exists()


async def test_cancelled_launch_keeps_the_result_owned_until_shutdown(monkeypatch):
    state, result = lifecycle(), object()
    entered, release = threading.Event(), threading.Event()

    def delayed_launch(*args):
        entered.set()
        assert release.wait(5)
        return result

    monkeypatch.setattr(adb, "start_coturn", delayed_launch)
    task = asyncio.create_task(state._ensure_coturn())
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        for _ in range(2):
            task.cancel()
            await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
    assert task.cancelled()
    assert state.coturn is result


def test_private_files_survive_owner_interpreter_exit(tmp_path):
    owner = """
import pathlib, sys, types
package = types.ModuleType('isaaccapture')
package.__path__ = [sys.argv[1]]
sys.modules['isaaccapture'] = package
from isaaccapture.cloudxr.oob_teleop_adb import _CoturnDirectory
owned = _CoturnDirectory()
(pathlib.Path(owned.name) / 'turnserver.conf').write_text('retained')
pathlib.Path(sys.argv[2]).write_text(owned.name)
"""
    marker = tmp_path / "owner.path"
    package = str(Path(adb.__file__).parent.parent)
    subprocess.run(
        [sys.executable, "-c", owner, package, str(marker)], check=True, timeout=10
    )
    path = Path(marker.read_text())
    try:
        assert (path / "turnserver.conf").read_text() == "retained"
    finally:
        shutil.rmtree(path)


@pytest.mark.parametrize("unsafe_system_root", [False, True])
def test_directory_uses_protected_system_root_instead_of_tmpdir(
    tmp_path, monkeypatch, unsafe_system_root
):
    inherited = tmp_path / "inherited"
    inherited.mkdir(mode=0o777)
    inherited.chmod(0o777)
    root = tmp_path / "system-parent" / "system-temp"
    # mkdir(parents=True) applies its mode only to the leaf.
    root.parent.mkdir(mode=0o700)
    root.mkdir(mode=0o700)
    if unsafe_system_root:
        root.parent.chmod(0o777)
    monkeypatch.setenv("TMPDIR", str(inherited))
    monkeypatch.setattr(tempfile, "tempdir", str(inherited))
    resolve = Path.resolve

    def resolve_root(path, *args, **kwargs):
        return root if path == Path("/tmp") else resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve_root)
    directory = None
    try:
        if unsafe_system_root:
            with pytest.raises(OSError, match="temporary-root ancestor"):
                directory = adb._CoturnDirectory()
            assert not list(root.iterdir())
        else:
            directory = adb._CoturnDirectory()
            assert Path(directory.name).parent == root
        assert not list(inherited.iterdir())
    finally:
        if directory is not None:
            directory.cleanup()


@pytest.mark.parametrize("consumer", ["stop", "watch", "recovery"])
async def test_failed_removal_reports_retained_files_without_blocking_recovery(
    relay, monkeypatch, caplog, consumer
):
    if os.geteuid() == 0:
        pytest.skip("root bypasses owner directory permissions")
    launch, _, directories, _, _ = relay
    first = launch()
    first.terminate()
    first.wait(timeout=5)
    directory = directories[0]
    directory.chmod(0o500)
    try:
        if consumer == "stop":
            adb.stop_coturn(first)
        elif consumer == "watch":
            async with watching(monkeypatch, launch, first) as (second, _):
                assert second is not None
        else:
            state = lifecycle(first)
            monkeypatch.setattr(adb, "start_coturn", launch)
            monkeypatch.setattr(adb, "verify_coturn_listening", lambda _port: True)
            assert await state._ensure_coturn()
            assert state.coturn is not first
        assert directory.exists()
        assert "retained for manual cleanup" in caplog.text
        assert str(directory) in caplog.text
        assert first.log_tail(10) is None
        caplog.clear()
        adb.stop_coturn(first)
        assert "could not remove" not in caplog.text
    finally:
        directory.chmod(0o700)
        shutil.rmtree(directory)


async def test_recovery_retires_files_when_the_relay_exits_after_failed_stop(
    relay, monkeypatch
):
    launch, _, directories, _, _ = relay
    first = launch()
    state = lifecycle()
    state.coturn = first
    stop = adb.stop_coturn
    probes = iter([False, True])

    def stop_then_exit(proc):
        def refuse_stop():
            raise OSError("injected failed stop")

        with monkeypatch.context() as stopping:
            stopping.setattr(proc, "terminate", refuse_stop)
            stopping.setattr(proc, "kill", refuse_stop)
            stop(proc)
        assert directories[0].exists()
        proc.terminate()
        proc.wait(timeout=5)

    def replacement(*args):
        assert not directories[0].exists()
        return launch(*args)

    with monkeypatch.context() as recovery:
        recovery.setattr(adb, "stop_coturn", stop_then_exit)
        recovery.setattr(adb, "start_coturn", replacement)
        recovery.setattr(adb, "verify_coturn_listening", lambda _port: next(probes))
        assert await state._ensure_coturn()
    assert state.coturn is not first
