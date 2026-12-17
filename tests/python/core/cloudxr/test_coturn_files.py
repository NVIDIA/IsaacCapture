# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Own coturn files with the process that can reopen them."""

import asyncio
import gc
import json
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
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock

import pytest

# Match the lifecycle import so mocks reach the same module instance.
from isaaccapture.cloudxr import oob_teleop_adb as adb
from isaaccapture.cloudxr.oob_teleop_lifecycle import OobLifecycle, RecoveryConfig


@pytest.fixture
def relay(tmp_path, monkeypatch):
    binary = tmp_path / "turnserver"
    mode = tmp_path / "mode"
    binary.write_text(
        f"#!{sys.executable}\n"
        "from pathlib import Path\n"
        "import signal, sys, time\n"
        "config = Path(sys.argv[2])\n"
        "values = dict(line.split('=', 1) for line in config.read_text().splitlines() if '=' in line)\n"
        "mode = Path(__file__).with_name('mode')\n"
        "mode = mode.read_text() if mode.exists() else 'live'\n"
        "Path(values['log-file']).write_text('relay ready\\n')\n"
        "if mode == 'early': sys.exit(7)\n"
        "if mode == 'ignore-term': signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "config.with_name('ready').touch()\n"
        "stop = Path(__file__).with_name('stop')\n"
        "deadline = time.monotonic() + 30\n"
        "while not stop.exists() and time.monotonic() < deadline: time.sleep(0.01)\n"
    )
    binary.chmod(0o700)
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
                assert time.monotonic() < deadline, "stand-in did not become ready"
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


@pytest.mark.parametrize("failure", ["directory", "config", "spawn"])
def test_start_failure_removes_its_private_files(relay, monkeypatch, failure):
    launch, _, directories, _, _ = relay

    def fail(*args, **kwargs):
        raise OSError("injected startup failure")

    target = {
        "directory": "mkdtemp",
        "config": "_open_private",
        "spawn": "_CoturnProcess",
    }[failure]
    monkeypatch.setattr(adb, target, fail)
    assert launch() is None
    assert not any(directory.exists() for directory in directories)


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


@pytest.mark.parametrize("reader", ["stop", "watch"])
def test_concurrent_log_reader_does_not_read_a_retired_path(
    tmp_path, monkeypatch, caplog, reader
):
    directory = TemporaryDirectory(dir=tmp_path)
    path = Path(directory.name)
    (path / "coturn.log").write_text("owned log")
    proc = adb._CoturnProcess([sys.executable, "-c", "pass"], directory)
    proc.wait(timeout=5)
    cleanup = directory.cleanup
    tail = adb._tail_file
    cleanup_entered = threading.Event()
    reader_waiting = threading.Event()
    release = threading.Event()
    replacement_ready = threading.Event()
    lock = threading.Lock()
    failures = []
    replacement_text = "retired pathname must not be read"

    class ObservedLock:
        def __enter__(self):
            if not lock.acquire(blocking=False):
                reader_waiting.set()
                assert lock.acquire(timeout=5)

        def __exit__(self, *args):
            lock.release()

    def retire_and_replace():
        cleanup_entered.set()
        assert release.wait(5)
        cleanup()
        path.mkdir()
        (path / "coturn.log").write_text(replacement_text)
        replacement_ready.set()

    def delayed_tail(filename, lines):
        # An unlocked reader reaches the old pathname instead of waiting for cleanup.
        reader_waiting.set()
        assert replacement_ready.wait(5)
        return tail(filename, lines)

    def read():
        if reader == "stop":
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

    def checked(action):
        try:
            action()
        except Exception as exc:
            failures.append(exc)

    monkeypatch.setattr(proc, "_cleanup_lock", ObservedLock())
    monkeypatch.setattr(directory, "cleanup", retire_and_replace)
    monkeypatch.setattr(adb, "_tail_file", delayed_tail)
    monkeypatch.setattr(adb, "start_coturn", lambda *args: None)
    cleanup_thread = threading.Thread(target=checked, args=(proc.cleanup_files,))
    reader_thread = threading.Thread(target=checked, args=(read,))
    started = []
    try:
        cleanup_thread.start()
        started.append(cleanup_thread)
        assert cleanup_entered.wait(5)
        reader_thread.start()
        started.append(reader_thread)
        assert reader_waiting.wait(5)
    finally:
        release.set()
        for thread in started:
            thread.join(timeout=5)
            assert not thread.is_alive()

    assert not failures
    assert (path / "coturn.log").read_text() == replacement_text
    assert replacement_text not in caplog.text


async def test_concurrent_cleanup_leaves_a_replacement_at_the_old_path_alone(
    tmp_path, monkeypatch
):
    directory = TemporaryDirectory(dir=tmp_path)
    path = Path(directory.name)
    proc = adb._CoturnProcess([sys.executable, "-c", "pass"], directory)
    proc.wait(timeout=5)
    cleanup = directory.cleanup
    entered = threading.Event()
    contended = threading.Event()
    release = threading.Event()
    replacement_ready = threading.Event()
    lock = threading.Lock()
    calls = 0

    class ObservedLock:
        def __enter__(self):
            if not lock.acquire(blocking=False):
                contended.set()
                assert lock.acquire(timeout=5)

        def __exit__(self, *args):
            lock.release()

    def interleaved_cleanup():
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            assert release.wait(5)
            cleanup()
            path.mkdir()
            (path / "unrelated.txt").write_text("preserve")
            replacement_ready.set()
        else:
            # Unserialized cleanup reaches the directory instead of contending.
            contended.set()
            assert replacement_ready.wait(5)
            cleanup()

    monkeypatch.setattr(proc, "_cleanup_lock", ObservedLock(), raising=False)
    monkeypatch.setattr(directory, "cleanup", interleaved_cleanup)
    tasks = [asyncio.create_task(asyncio.to_thread(proc.cleanup_files))]
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        tasks.append(asyncio.create_task(asyncio.to_thread(proc.cleanup_files)))
        assert await asyncio.to_thread(contended.wait, 5)
    finally:
        release.set()
        await asyncio.gather(*tasks)

    assert calls == 1
    assert (path / "unrelated.txt").read_text() == "preserve"


async def test_restart_uses_new_files_and_cleans_both_dead_processes(
    relay, monkeypatch
):
    launch, _, directories, _, credential = relay
    first = launch()
    first.terminate()
    first.wait(timeout=5)
    proc_box = [first]
    monkeypatch.setattr(adb, "start_coturn", launch)
    task = asyncio.create_task(
        adb.watch_coturn(
            proc_box,
            turn_port=3478,
            user="test-user",
            credential=credential,
            poll_seconds=0.001,
        )
    )
    try:
        deadline = time.monotonic() + 5
        while proc_box[0] is first:
            assert not task.done(), task.exception()
            assert time.monotonic() < deadline
            await asyncio.sleep(0.01)
        second = proc_box[0]
        assert not directories[0].exists()
        assert Path(second.directory.name).exists()
        second.terminate()
        second.wait(timeout=5)
        await asyncio.wait_for(task, timeout=5)
        assert not any(directory.exists() for directory in directories)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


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
    lifecycle = OobLifecycle(
        hub=None,
        resolved_port=48322,
        usb_local=True,
        host_client=False,
        config=RecoveryConfig(60, 5),
        turn_port=3478,
    )
    lifecycle.coturn = launch()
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
                    await lifecycle._ensure_coturn()
                gc.collect()
                assert lifecycle.coturn.poll() is None
                assert directories[0].exists()
                assert (directories[0] / "turnserver.conf").is_file()
                assert not starts
                assert not lifecycle._turn_listener_ready
    finally:
        if lifecycle.coturn is not None:
            lifecycle.coturn.terminate()
            lifecycle.coturn.wait(timeout=5)
            adb.stop_coturn(lifecycle.coturn)
    assert not directories[0].exists()


async def test_cancelled_launch_keeps_the_result_owned_until_shutdown(
    relay, monkeypatch
):
    launch, processes, directories, _, _ = relay
    lifecycle = OobLifecycle(
        hub=None,
        resolved_port=48322,
        usb_local=True,
        host_client=False,
        config=RecoveryConfig(60, 5),
        turn_port=3478,
    )
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def delayed_launch(*args):
        entered.set()
        try:
            assert release.wait(5)
            return launch()
        finally:
            finished.set()

    monkeypatch.setattr(adb, "start_coturn", delayed_launch)
    task = asyncio.create_task(lifecycle._ensure_coturn())
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        for _ in range(2):
            task.cancel()
            await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
        assert await asyncio.to_thread(finished.wait, 5)
        await asyncio.gather(task, return_exceptions=True)

    assert task.cancelled()
    assert lifecycle.coturn is processes[0]
    assert lifecycle.coturn.poll() is None
    assert directories[0].is_dir()
    adb.stop_coturn(lifecycle.coturn)
    assert not directories[0].exists()


def test_failed_stop_keeps_live_relay_files_after_launcher_exit(tmp_path):
    binary = tmp_path / "turnserver"
    # A created marker can still be empty; publish the response by rename.
    binary.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys, time\n"
        "root = pathlib.Path(__file__).parent\n"
        "config = pathlib.Path(sys.argv[2])\n"
        "values = dict(line.split('=', 1) for line in config.read_text().splitlines() if '=' in line)\n"
        "log = pathlib.Path(values['log-file'])\n"
        "log.write_text('relay ready')\n"
        "(root / 'ready').touch()\n"
        "deadline = time.monotonic() + 15\n"
        "while not (root / 'stop').exists() and time.monotonic() < deadline:\n"
        " if (root / 'check').exists() and not (root / 'after-exit').exists():\n"
        "  response = root / 'after-exit.tmp'\n"
        "  response.write_text(str(config.is_file() and log.is_file()))\n"
        "  response.replace(root / 'after-exit')\n"
        " time.sleep(.01)\n"
        "(root / 'exited').touch()\n"
    )
    binary.chmod(0o700)
    owner = """
import gc, json, pathlib, subprocess, sys, types
package = types.ModuleType('isaaccapture')
package.__path__ = [sys.argv[1]]
package.__version__ = '0+unknown'
sys.modules['isaaccapture'] = package
from isaaccapture.cloudxr import oob_teleop_adb as adb
root = pathlib.Path(sys.argv[2])
adb.coturn_binary_path = lambda: str(root / 'turnserver')
proc = adb.start_coturn(3478, 'test-user', '')
assert proc is not None and proc.poll() is None
def fail():
    raise OSError('injected signal failure')
proc.terminate = proc.kill = fail
adb.stop_coturn(proc)
assert proc.poll() is None
path, pid = pathlib.Path(proc.directory.name), proc.pid
del proc
gc.collect()
(root / 'owner.json').write_text(json.dumps({
    'path': str(path),
    'gc_retained': path.is_dir() and any(p.pid == pid for p in subprocess._active),
}))
"""
    try:
        subprocess.run(
            [
                sys.executable,
                "-c",
                owner,
                str(Path(adb.__file__).parent.parent),
                str(tmp_path),
            ],
            env={**os.environ, "TMPDIR": str(tmp_path)},
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        metadata = json.loads((tmp_path / "owner.json").read_text())
        assert metadata["gc_retained"]
        (tmp_path / "check").touch()
        deadline = time.monotonic() + 5
        while not (tmp_path / "after-exit").exists():
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert (tmp_path / "after-exit").read_text() == "True"
        assert (Path(metadata["path"]) / "turnserver.conf").is_file()
    finally:
        (tmp_path / "stop").touch()
        if (tmp_path / "ready").exists():
            deadline = time.monotonic() + 5
            while not (tmp_path / "exited").exists():
                assert time.monotonic() < deadline
                time.sleep(0.01)


@pytest.mark.parametrize("unsafe_system_root", [False, True])
def test_directory_uses_protected_system_root_instead_of_tmpdir(
    tmp_path, monkeypatch, unsafe_system_root
):
    inherited = tmp_path / "inherited"
    inherited.mkdir(mode=0o777)
    inherited.chmod(0o777)
    parent = tmp_path / "system-parent"
    parent.mkdir()
    root = parent / "system-temp"
    root.mkdir(mode=0o700)
    if unsafe_system_root:
        parent.chmod(0o777)
    monkeypatch.setenv("TMPDIR", str(inherited))
    monkeypatch.setattr(tempfile, "tempdir", str(inherited))
    resolve = Path.resolve
    monkeypatch.setattr(
        Path,
        "resolve",
        lambda path, *args, **kwargs: (
            root if path == Path("/tmp") else resolve(path, *args, **kwargs)
        ),
    )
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
    launch, _, directories, _, credential = relay
    first = launch()
    first.terminate()
    first.wait(timeout=5)
    directory = directories[0]
    directory.chmod(0o500)
    task = None
    try:
        if consumer == "stop":
            adb.stop_coturn(first)
        elif consumer == "watch":
            proc_box = [first]
            monkeypatch.setattr(adb, "start_coturn", launch)
            task = asyncio.create_task(
                adb.watch_coturn(
                    proc_box,
                    turn_port=3478,
                    user="test-user",
                    credential=credential,
                    poll_seconds=0.001,
                )
            )
            deadline = time.monotonic() + 5
            while proc_box[0] is first:
                assert not task.done(), task.exception()
                assert time.monotonic() < deadline
                await asyncio.sleep(0.01)
            assert proc_box[0] is not None
        else:
            lifecycle = OobLifecycle(
                hub=None,
                resolved_port=48322,
                usb_local=True,
                host_client=False,
                config=RecoveryConfig(60, 5),
                turn_port=3478,
            )
            lifecycle.coturn = first
            monkeypatch.setattr(adb, "start_coturn", launch)
            monkeypatch.setattr(adb, "verify_coturn_listening", lambda _port: True)
            assert await lifecycle._ensure_coturn()
            assert lifecycle.coturn is not first
        assert directory.exists()
        assert "retained for manual cleanup" in caplog.text
        assert str(directory) in caplog.text
        assert first.log_tail(10) is None
        caplog.clear()
        adb.stop_coturn(first)
        assert "could not remove" not in caplog.text
    finally:
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        directory.chmod(0o700)
        shutil.rmtree(directory)


@pytest.mark.parametrize("failure", ["config", "spawn"])
def test_start_failure_keeps_original_result_when_directory_removal_fails(
    relay, monkeypatch, caplog, failure
):
    if os.geteuid() == 0:
        pytest.skip("root bypasses owner directory permissions")
    launch, _, directories, _, _ = relay

    def fail(*args, **kwargs):
        directory = directories[0]
        (directory / "retained").touch()
        directory.chmod(0o500)
        raise OSError("original startup failure")

    monkeypatch.setattr(
        adb, "_open_private" if failure == "config" else "_CoturnProcess", fail
    )
    try:
        assert launch() is None
        assert "original startup failure" in caplog.text
        assert "retained for manual cleanup" in caplog.text
        assert str(directories[0]) in caplog.text
    finally:
        directories[0].chmod(0o700)
        shutil.rmtree(directories[0])


async def test_recovery_retires_files_when_the_relay_exits_after_failed_stop(
    relay, monkeypatch
):
    launch, _, directories, _, _ = relay
    first = launch()
    lifecycle = OobLifecycle(
        hub=None,
        resolved_port=48322,
        usb_local=True,
        host_client=False,
        config=RecoveryConfig(60, 5),
        turn_port=3478,
    )
    lifecycle.coturn = first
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
        assert await lifecycle._ensure_coturn()
    assert lifecycle.coturn is not first
