# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The CloudXR session tool against real processes that stand in for the service.

The stand-in is a package named as the real one, put first on the Python path of what the tool starts, so a
stand-in service has the real one's command line (``python -m isaaccapture.cloudxr.service run ...``) and the
tool's ``start`` runs the real entry point's command unchanged. It keeps what the real service keeps: the pid
file, the runtime's socket, the log, the headset's port, the status file and a runtime worker started with the
real one's code. Every stand-in serves an install directory of the test's own, which is also what keeps the
tool, here, from ever touching a real service of the machine. What is asserted is the process table.

No test here signals a process it did not start, whatever the tool decides. Every stand-in is written into a
registry when it is started, with the time it started, by itself or by the parent that still holds it: while the
number cannot have gone to another process. The process table the tool reads holds the registered processes and
nothing else, and ``os.kill`` refuses, failing the test, any process that is not registered. A number is the
registered process only while a process with that number has the recorded start time; a record without one is
never taken for a running process. (What is left: a number given again within the same second, which needs every
number of the system to be used up in that second.) A mistake in what the tool takes for the service's then fails
a test instead of ending processes of the machine. Do not take either guard away to
make a test pass, and never run a loosened rule of the tool against the machine's real process table.
"""

from __future__ import annotations

import builtins
import importlib.util
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

EGOCAP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EGOCAP / "tools"))
import cloudxr_session as cs  # noqa: E402
import start_system as ss  # noqa: E402

MODULE = "isaaccapture.cloudxr.service"

#: The machine's real process table, for the tests' own looking; the tool is given ``Registry.table``.
REAL_TABLE = cs.process_table
REAL_KILL = os.kill
OUTSIDE = "outside the test: only processes the test started may be signalled"

SERVICE = '''
import json, os, signal, socket, subprocess, sys, time
from pathlib import Path

WORKER = """\\
import sys, os
sys.path = [p for p in sys.path if p]
from isaaccapture.cloudxr.runtime import run
run()
"""

STARTER = """\\
import os, subprocess, sys, time
daemon = subprocess.Popen([sys.executable, "-c", sys.argv[2]], start_new_session=True)
# As register() of the service does: the start time with the number, written whole.
started = subprocess.run(["ps", "-o", "lstart=", "-p", str(daemon.pid)], capture_output=True, text=True).stdout
record = os.path.join(os.environ["STANDIN_REGISTRY"], str(daemon.pid))
if started.strip():
    open(record + ".new", "w").write(started.strip())
    os.replace(record + ".new", record)
open(sys.argv[1], "w").write(str(daemon.pid))
while True:
    time.sleep(0.05)
"""
STAY = "import time\\nwhile True:\\n    time.sleep(0.05)\\n"


def register(pid):
    # Written before anything else: only a registered process is shown to the tool or may be signalled. The
    # start time is read here, by the process itself or by the parent that has not collected it, so the number
    # is still this process's; the record replaces any other in one step, so no reader sees it half written.
    started = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True).stdout
    record = os.path.join(os.environ["STANDIN_REGISTRY"], str(pid))
    if started.strip():
        draft = f"{record}.new{os.getpid()}"
        open(draft, "w").write(started.strip())
        os.replace(draft, record)


def answers(path):
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.connect(str(path))
        return True
    except OSError:
        return False
    finally:
        probe.close()


def run(argv):
    mode = os.environ.get("STANDIN_MODE", "ok")
    install = Path(argv[argv.index("--cloudxr-install-dir") + 1])
    run_dir = install / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    (install / "argv.json").write_text(json.dumps(argv))
    if mode == "exit":
        print("stand-in: exiting during startup", flush=True)
        return 1
    worker = None

    def leave(*_):
        if worker is not None:
            os.killpg(worker.pid, signal.SIGKILL)
        os._exit(0)

    signal.signal(signal.SIGTERM, signal.SIG_IGN if mode == "ignore_term" else leave)
    if os.environ.get("STANDIN_DAEMON"):
        # A child that stays, as a client of a device server does, and the server it started, detached.
        starter = subprocess.Popen([sys.executable, "-c", STARTER, str(run_dir / "daemon.pid"), STAY])
        register(starter.pid)
        (run_dir / "starter.pid").write_text(str(starter.pid))
    if os.environ.get("STANDIN_WORKER"):
        worker = subprocess.Popen([sys.executable, "-c", WORKER], start_new_session=True)
        register(worker.pid)
        (run_dir / "worker.pid").write_text(str(worker.pid))
        status = {"schemaVersion": 1, "writerPid": os.getpid(), "runtimePid": worker.pid, "state": "ACTIVE",
                  "streaming": True, "health": "ok", "reason": ""}
        (run_dir / "oob_status.json").write_text(json.dumps(status))
    if mode != "never_ready":
        path = run_dir / "ipc_cloudxr"
        if path.exists():
            path.unlink()
        ipc = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        ipc.bind(str(path))
        ipc.listen()
        proxy = socket.create_server(("127.0.0.1", int(os.environ["PROXY_PORT"])))
    while True:
        time.sleep(0.05)


def start(argv):
    install = Path(argv[argv.index("--cloudxr-install-dir") + 1])
    (install / "logs").mkdir(parents=True, exist_ok=True)
    (install / "run").mkdir(parents=True, exist_ok=True)
    log = install / "logs" / "service.log"
    with open(log, "a") as handle:
        child = subprocess.Popen(
            [sys.executable, "-m", "isaaccapture.cloudxr.service", "run", *argv],
            start_new_session=True, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
        )
    register(child.pid)
    (install / "run" / "service.pid").write_text(f"{child.pid}\\n")
    deadline = time.monotonic() + float(os.environ.get("STANDIN_START_WAIT", "10"))
    while time.monotonic() < deadline:
        if answers(install / "run" / "ipc_cloudxr"):
            print(f"CloudXR service: detached (pid {child.pid}), log file: {log}")
            return 0
        if child.poll() is not None:
            print(f"The CloudXR service exited during startup.  See {log}", file=sys.stderr)
            return 1
        time.sleep(0.05)
    return 1


register(os.getpid())
sys.exit({"run": run, "start": start}[sys.argv[1]](sys.argv[2:]))
'''

RUNTIME = """
import os, signal, time


def run():
    if os.environ.get("STANDIN_MODE") == "ignore_term":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    while True:
        time.sleep(0.05)
"""

SLEEPER = "import time\nwhile True:\n    time.sleep(0.05)\n"


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def until(what, timeout_s: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if what():
            return True
        time.sleep(0.05)
    return bool(what())


def runs(pid: int) -> bool:
    """Whether the process table still has ``pid`` as a running process (one that ended and is not collected by
    its parent yet is not running)."""
    return any(process.pid == pid and process.argv for process in REAL_TABLE()) and not _defunct(pid)


def _defunct(pid: int) -> bool:
    state = ss._said(["ps", "-o", "stat=", "-p", str(pid)]).strip()
    return state.startswith("Z")


class Registry:
    """The processes a test started, one file each, and the two guards that keep the tool to them.

    A file is named for the process's number and holds when the process was started, written by whoever
    registers it while the number is certainly its own, so that a number the system has since given to another
    process is not taken for the one that was registered.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        #: Signals the guard refused; a test that ends with one has failed.
        self.refused: list[tuple[int, int]] = []

    def add(self, pid: int) -> None:
        """Register a child the caller started and has not collected, with the time it started."""
        started = ss._said(["ps", "-o", "lstart=", "-p", str(pid)]).strip()
        if started:
            draft = self.directory / f"{pid}.new{os.getpid()}"
            draft.write_text(started)
            os.replace(draft, self.directory / str(pid))

    def pids(self) -> set[int]:
        return {int(entry.name) for entry in self.directory.iterdir() if entry.name.isdigit()}

    def running(self) -> set[int]:
        """The registered processes that are still the ones registered."""
        pids = self.pids()
        if not pids:
            return set()
        listing = ss._said(["ps", "-o", "pid=,lstart=", "-p", ",".join(str(pid) for pid in sorted(pids))])
        same = set()
        for line in listing.splitlines():
            number, _, started = line.strip().partition(" ")
            # A record with no start time says nothing about what has the number now: never running.
            recorded = (self.directory / number).read_text()
            if recorded and recorded == started.strip():
                same.add(int(number))
        return same

    def table(self, _proc_root: Path | None = None) -> list:
        known = self.running()
        return [process for process in REAL_TABLE() if process.pid in known]

    def kill(self, pid: int, sig: int) -> None:
        if pid <= 1 or pid in (os.getpid(), os.getppid()) or pid not in self.pids():
            self.refused.append((pid, sig))
            pytest.fail(f"pid {pid} was sent signal {sig}, {OUTSIDE}")
        if pid not in self.running():
            # The registered process ended; whatever has its number now is not the test's.
            raise ProcessLookupError(pid)
        REAL_KILL(pid, sig)

    def killpg(self, pgid: int, sig: int) -> None:
        self.refused.append((pgid, sig))
        pytest.fail(f"process group {pgid} was sent signal {sig}, {OUTSIDE}")


@pytest.fixture(autouse=True)
def registry(monkeypatch):
    # For every test of this file, with or without stand-ins: the tool sees and signals registered processes only.
    directory = Path(tempfile.mkdtemp(prefix="cxr-registry"))
    one = Registry(directory)
    monkeypatch.setenv("STANDIN_REGISTRY", str(directory))
    monkeypatch.setattr(cs, "process_table", one.table)
    monkeypatch.setattr(os, "kill", one.kill)
    monkeypatch.setattr(os, "killpg", one.killpg)
    yield one
    shutil.rmtree(directory, ignore_errors=True)
    assert one.refused == [], f"signals {OUTSIDE}: {one.refused}"


class Station:
    """A machine's worth of stand-ins: the package, an install directory and the processes started."""

    def __init__(self, root: Path, monkeypatch, registry: Registry) -> None:
        self.root = root
        self.registry = registry
        self.install = root / "i"
        self.monkeypatch = monkeypatch
        self.started: list[subprocess.Popen] = []
        package = root / "pkg" / "isaaccapture" / "cloudxr" / "service"
        package.mkdir(parents=True)
        for init in (package.parents[1], package.parent, package):
            (init / "__init__.py").write_text("")
        (package / "__main__.py").write_text(SERVICE)
        (package.parent / "runtime.py").write_text(RUNTIME)
        monkeypatch.setenv("PYTHONPATH", str(root / "pkg"))
        monkeypatch.delenv("ISAAC_ROOT", raising=False)
        # Ports of the test's own: the machine's real ones are neither probed for nor bound.
        self.port = free_port()
        monkeypatch.setenv("PROXY_PORT", str(self.port))
        monkeypatch.setenv("USB_BACKEND_PORT", str(free_port()))
        monkeypatch.setenv("USB_TURN_PORT", str(free_port()))

    def mode(self, mode: str | None = None, worker: bool = False, start_wait: float | None = None) -> None:
        if mode is not None:
            self.monkeypatch.setenv("STANDIN_MODE", mode)
        if worker:
            self.monkeypatch.setenv("STANDIN_WORKER", "1")
        if start_wait is not None:
            self.monkeypatch.setenv("STANDIN_START_WAIT", str(start_wait))

    def spawn(self, argv: list[str]) -> subprocess.Popen:
        process = subprocess.Popen(argv, start_new_session=True)
        self.registry.add(process.pid)
        self.started.append(process)
        return process

    def service(self, install: Path | None = None) -> subprocess.Popen:
        """A service as an operator runs it in a terminal, waited for until its runtime answers."""
        install = install or self.install
        process = self.spawn([sys.executable, "-m", MODULE, "run", "--cloudxr-install-dir", str(install)])
        if os.environ.get("STANDIN_MODE") != "never_ready":
            assert until(lambda: cs.runtime_answers(install / "run"))
        else:
            assert until(lambda: (install / "argv.json").is_file())
        return process

    def tool(self, *argv: str) -> int:
        command, *rest = argv
        return cs.main([command, "--cloudxr-install-dir", str(self.install), *rest])

    def detached_pid(self) -> int:
        return int((self.install / "run" / "service.pid").read_text())

    def worker_pid(self) -> int:
        assert until(lambda: (self.install / "run" / "worker.pid").is_file())
        return int((self.install / "run" / "worker.pid").read_text())

    def clear(self) -> None:
        # Through the guard, like every other signal of a test: only what is registered and still has the
        # start time on its record.
        for pid in self.registry.running():
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for process in self.started:
            process.wait(timeout=10)
        shutil.rmtree(self.root, ignore_errors=True)


@pytest.fixture
def station(monkeypatch, registry):
    # The system's own temporary directory keeps the path short: the name of a Unix socket is limited to about
    # a hundred characters, which pytest's tmp_path can exceed.
    one = Station(Path(tempfile.mkdtemp(prefix="cxr")).resolve(), monkeypatch, registry)
    yield one
    one.clear()


def end(bystander: subprocess.Popen) -> None:
    """End a process a test started without registering it, which the guarded ``os.kill`` would refuse."""
    REAL_KILL(bystander.pid, signal.SIGKILL)
    bystander.wait()


def wide_helpers(parents, table, uid):
    """A helper rule gone wrong, as a test gives it to the tool: everything in the table it is handed."""
    return [process for process in table if process not in parents], []


# ---- the guards themselves ------------------------------------------------------------------------------


def test_the_tool_is_shown_only_processes_the_test_started(station, registry):
    station.service()
    bystander = subprocess.Popen([sys.executable, "-c", SLEEPER])
    try:
        shown = {process.pid for process in cs.process_table()}
        assert shown and shown <= registry.pids()
        assert bystander.pid not in shown and os.getpid() not in shown
    finally:
        end(bystander)


def test_a_helper_rule_gone_wide_reaches_only_processes_the_test_started(station, registry, monkeypatch, capsys):
    service = station.service()
    bystander = subprocess.Popen([sys.executable, "-c", SLEEPER])
    try:
        monkeypatch.setattr(cs, "_started_by", wide_helpers)
        assert station.tool("stop", "--yes", "--wait", "1") == 0
        assert until(lambda: service.poll() is not None)
        assert bystander.poll() is None
        assert registry.refused == []
    finally:
        end(bystander)


@pytest.mark.parametrize("record", ["", "Thu Jan  1 00:00:00 1970"])
def test_a_record_without_the_running_process_start_time_is_never_shown_or_signalled(registry, record):
    # What a stand-in that ended leaves behind, once the system gives its number to another process: the
    # bystander here has the number of a record that is not its own.
    bystander = subprocess.Popen([sys.executable, "-c", SLEEPER])
    try:
        (registry.directory / str(bystander.pid)).write_text(record)
        assert bystander.pid in registry.pids()
        assert bystander.pid not in registry.running()
        assert bystander.pid not in {process.pid for process in registry.table()}
        with pytest.raises(ProcessLookupError):
            os.kill(bystander.pid, signal.SIGKILL)
        assert runs(bystander.pid)
    finally:
        end(bystander)


def test_a_registered_process_is_recorded_with_its_start_time_at_once(registry):
    child = subprocess.Popen([sys.executable, "-c", SLEEPER])
    try:
        registry.add(child.pid)
        assert (registry.directory / str(child.pid)).read_text()
        assert child.pid in registry.running()
    finally:
        end(child)


def test_a_signal_to_a_process_outside_the_test_fails_the_test_and_is_not_sent(station, registry, monkeypatch):
    station.service()
    bystander = subprocess.Popen([sys.executable, "-c", SLEEPER])
    try:
        assert until(lambda: any(process.pid == bystander.pid for process in REAL_TABLE()))
        row = next(process for process in REAL_TABLE() if process.pid == bystander.pid)
        # Both things at once that the first guard rules out: a table that holds one process of the machine,
        # and a helper rule that takes whatever the table holds.
        monkeypatch.setattr(cs, "process_table", lambda *_: [*registry.table(), row])
        monkeypatch.setattr(cs, "_started_by", wide_helpers)
        with pytest.raises(pytest.fail.Exception, match=f"pid {bystander.pid} was sent signal .*{OUTSIDE}"):
            station.tool("stop", "--yes", "--wait", "0.5")
        assert registry.refused and {pid for pid, _ in registry.refused} == {bystander.pid}
        assert bystander.poll() is None
        registry.refused.clear()
    finally:
        end(bystander)


def test_the_guard_refuses_this_process_its_parent_and_a_group(registry):
    for pid in (0, 1, os.getpid(), os.getppid()):
        # Registered or not: never these.
        registry.add(pid)
        with pytest.raises(pytest.fail.Exception, match=OUTSIDE):
            os.kill(pid, 0)
    with pytest.raises(pytest.fail.Exception, match=OUTSIDE):
        os.killpg(os.getpgid(0), 0)
    registry.refused.clear()


# ---- what counts as the service -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "arguments"),
    [
        (["python", "-m", MODULE, "run", "--setup-oob"], ("--setup-oob",)),
        (["/opt/venv/bin/python3.12", "-u", "-m", MODULE, "run"], ()),
        (["python3", "-m", "isaacteleop.cloudxr.service", "run", "--usb-local"], ("--usb-local",)),
        (["python", "-m", "isaaccapture.cloudxr", "--accept-eula"], ("--accept-eula",)),
        (["python", "-m", "isaacteleop.cloudxr"], ()),
        # The entry point's commands that end by themselves.
        (["python", "-m", MODULE, "start", "--setup-oob"], None),
        (["python", "-m", MODULE, "status"], None),
        (["python", "-m", MODULE, "logs", "-f"], None),
        (["python", "-m", MODULE], None),
        # The name without being what the interpreter runs.
        (["uv", "run", "python", "-m", MODULE, "run"], None),
        (["tail", "-f", f"/home/op/.cloudxr/logs/{MODULE}.log"], None),
        (["python", "-c", "pass", "-m", MODULE, "run"], None),
        (["python", f"/tmp/{MODULE}", "run"], None),
        (["python", "-m", MODULE + "x", "run"], None),
        (["python", "-m", "isaaccapture.cloudxr.runtime"], None),
        (["pkill", "-f", MODULE], None),
        (["bash", "-m", MODULE, "run"], None),
        # A program read from standard input or given with -c, with the words as its arguments.
        (["python", "-", "-m", MODULE, "run"], None),
        (["python", "-c", "-m", MODULE, "run"], None),
        (["python", "-u", "-c", "-m", MODULE, "run"], None),
        # -m as the value of the option before it runs no module.
        (["python", "-X", "-m", MODULE, "run"], None),
        (["python", "-W", "ignore", "-X", "dev", "-m", MODULE, "run"], ()),
        # The interpreter's name in full, and as the program's own name only.
        (["python3.12-config", "-m", MODULE, "run"], None),
        (["xpython", "-m", MODULE, "run"], None),
        (["pythonw-wrapper", "-m", MODULE, "run"], None),
        (["/opt/python/bin/bash", "-m", MODULE, "run"], None),
        (["/home/op/python3/run.sh", "-m", MODULE, "run"], None),
        ([], None),
    ],
)
def test_only_the_entry_point_run_by_an_interpreter_is_a_service(argv, arguments):
    assert cs.service_arguments(argv) == arguments


def test_a_runtime_worker_is_known_by_the_code_the_service_gives_it():
    real = (
        'import sys, os\nif sys.platform.startswith("linux"):\n    import ctypes, signal\n'
        "    ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0)\n    if os.getppid() != 41:\n"
        "        raise SystemExit(1)\nsys.path = [p for p in sys.path if p]\n"
        "from isaaccapture.cloudxr.runtime import run\nrun()\n"
    )
    assert cs.is_runtime_worker(["/usr/bin/python3", "-c", real])
    # As a system without /proc tells it: split at white space.
    assert cs.is_runtime_worker(["/usr/bin/python3", "-c", *real.split()])
    assert cs.is_runtime_worker(["python", "-c", real.replace("cloudxr.runtime", "cloudxr_exp.runtime")])
    assert not cs.is_runtime_worker(["python", "-c", "from isaaccapture.cloudxr.runtime import run"])
    assert not cs.is_runtime_worker(["python", "-c", real + "print(1)"])
    assert not cs.is_runtime_worker(["python", "script.py", real])
    assert not cs.is_runtime_worker(["bash", "-c", real])
    assert not cs.is_runtime_worker(["/opt/python/bin/sh", "-c", real])
    assert not cs.is_runtime_worker(["python3-wrapper", "-c", real])


def test_the_install_directory_is_read_as_the_service_parser_reads_it(tmp_path):
    there = str(tmp_path)
    assert cs.install_dir_of(["--setup-oob"]) == cs.default_install_dir()
    assert cs.install_dir_of(["--cloudxr-install-dir", there, "--setup-oob"]) == tmp_path.resolve()
    assert cs.install_dir_of([f"--cloudxr-install-dir={there}"]) == tmp_path.resolve()
    assert cs.install_dir_of(["--cloudxr-install", there]) == tmp_path.resolve()
    assert cs.install_dir_of(["--cloudxr-env-config", there]) == cs.default_install_dir()


def test_the_process_table_of_a_linux_proc_keeps_arguments_whole(tmp_path):
    def entry(pid: int, cmdline: bytes, stat: str) -> None:
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "cmdline").write_bytes(cmdline)
        (tmp_path / str(pid) / "stat").write_text(stat)

    entry(41, b"python\0-m\0" + MODULE.encode() + b"\0run\0--flag\0\0", "41 (python) S 1 40 39 0")
    entry(42, b"python\0-c\0import sys, os\nrun()\n\0", "42 (a) b (c) S 41 42 42 0")
    entry(43, b"", "43 (gone) Z 41 43 43 0")
    (tmp_path / "self").mkdir()
    (tmp_path / "44").mkdir()
    table = {process.pid: process for process in cs._proc_table(tmp_path)}
    assert set(table) == {41, 42, 43}
    assert table[41].argv == ("python", "-m", MODULE, "run", "--flag", "")
    assert (table[41].ppid, table[41].pgid, table[41].uid) == (1, 40, os.getuid())
    assert table[42].argv == ("python", "-c", "import sys, os\nrun()\n")
    assert table[42].ppid == 41
    assert table[43].argv == ()


def test_a_worker_left_alone_is_placed_by_its_own_environment(tmp_path):
    install = tmp_path / "install"
    code = "import sys, os\nfrom isaaccapture.cloudxr.runtime import run\nrun()\n"
    for pid, run_dir in ((51, install / "run"), (52, tmp_path / "elsewhere" / "run")):
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "environ").write_bytes(b"A=1\0NV_CXR_RUNTIME_DIR=" + os.fsencode(run_dir) + b"\0")
    table = [cs.Process(pid, 1, os.getuid(), ("python", "-c", code)) for pid in (51, 52, 53)]
    session = cs.find_session(install.resolve(), table, tmp_path)
    assert [process.pid for process in session.workers] == [51]
    assert sorted(process.pid for process, _ in session.others) == [52, 53]


def test_another_users_service_is_shown_and_never_signalled(tmp_path, monkeypatch, capsys):
    install = tmp_path.resolve()
    theirs = cs.Process(
        4242, 1, os.getuid() + 1, ("python", "-m", MODULE, "run", "--cloudxr-install-dir", str(install))
    )
    worker = cs.Process(
        4243, 4242, os.getuid() + 1, ("python", "-c", "from isaaccapture.cloudxr.runtime import run run()")
    )
    session = cs.find_session(install, [theirs, worker], tmp_path / "no-proc")
    assert session.processes == []
    assert [process.pid for process, _ in session.others] == [4242, 4243]
    monkeypatch.setattr(os, "kill", lambda *_: pytest.fail("signalled a process"))
    assert cs.stop_session(session, os.environ, yes=True, wait_s=0.1) == 0
    out = capsys.readouterr().out
    assert "not touched: a CloudXR service of another user: pid 4242" in out
    assert "nothing to stop" in out


# ---- status ---------------------------------------------------------------------------------------------


def test_status_says_not_running_and_exits_3(station, capsys):
    assert station.tool("status") == 3
    out = capsys.readouterr().out
    assert f"CloudXR service: not running ({station.install})" in out
    assert f"port {station.port}: free" in out


def test_status_of_a_running_service_names_its_processes_ports_headset_and_log(station, capsys):
    station.mode(worker=True)
    assert station.tool("start") == 0
    service, worker = station.detached_pid(), station.worker_pid()
    capsys.readouterr()
    assert station.tool("status") == 0
    out = capsys.readouterr().out
    assert f"CloudXR service: running, serving {station.install}" in out
    assert f"service  pid {service} " in out
    assert "(detached, since " in out
    assert f"runtime  pid {worker} " in out
    assert f"port {station.port}: held" in out
    assert "headset: connected and streaming (ACTIVE)" in out
    assert f"log of a detached service: {station.install / 'logs' / 'service.log'}" in out
    # Status changed nothing.
    assert runs(service) and runs(worker)


def test_status_of_a_service_run_in_a_terminal_reports_no_headset(station, capsys):
    process = station.service()
    assert station.tool("status") == 0
    out = capsys.readouterr().out
    assert f"service  pid {process.pid} " in out
    assert "started in a terminal or by another program" in out
    assert "headset: not reported" in out


def test_status_of_a_service_whose_runtime_does_not_answer_exits_3(station, capsys):
    station.mode("never_ready")
    process = station.service()
    assert station.tool("status") == 3
    out = capsys.readouterr().out
    assert "NOT serving" in out and "does not answer" in out
    assert f"service  pid {process.pid} " in out
    assert "cloudxr_session.py stop" in out


def test_status_of_a_worker_left_behind_by_a_killed_service_exits_3(station, capsys):
    station.mode("ignore_term", worker=True)
    process = station.service()
    worker = station.worker_pid()
    process.kill()
    process.wait()
    assert station.tool("status") == 3
    out = capsys.readouterr().out
    assert "processes of an earlier run are left behind" in out
    assert f"runtime  pid {worker} " in out
    assert runs(worker)
    # And stop ends it: the polite signal is ignored by this one, so it is killed.
    assert station.tool("stop", "--yes", "--wait", "1") == 0
    assert until(lambda: not runs(worker))


# ---- stop -----------------------------------------------------------------------------------------------


def test_stop_with_nothing_running_exits_0(station, capsys):
    assert station.tool("stop") == 0
    assert "nothing to stop" in capsys.readouterr().out


def test_stop_ends_the_service_and_only_the_service(station, capsys):
    station.mode(worker=True)
    assert station.tool("start") == 0
    service, worker = station.detached_pid(), station.worker_pid()
    install = str(station.install)
    # Command lines that hold the service's name and directory without being the service.
    script = station.root / MODULE
    script.write_text(SLEEPER)
    lookalikes = [
        station.spawn([sys.executable, "-c", SLEEPER, "-m", MODULE, "run", "--cloudxr-install-dir", install]),
        station.spawn([sys.executable, str(script), "run", "--cloudxr-install-dir", install]),
        station.spawn(["tail", "-f", str(station.install / "logs" / "service.log")]),
    ]
    # A real stand-in service, of another install directory.
    other_port = free_port()
    station.monkeypatch.setenv("PROXY_PORT", str(other_port))
    neighbour = station.service(station.root / "j")
    station.monkeypatch.setenv("PROXY_PORT", str(station.port))
    capsys.readouterr()

    assert station.tool("stop", "--yes") == 0

    out = capsys.readouterr().out
    assert until(lambda: not runs(service) and not runs(worker))
    assert f"stopped, asked (SIGTERM): pid {service}" in out
    assert f"stopped, ended: pid {worker}" in out
    assert "killing" not in out
    assert "not touched: a CloudXR service of another install directory" in out
    assert f"pid {neighbour.pid} " in out
    assert "its runtime no longer answers and the headset's port is free" in out
    time.sleep(0.3)
    assert all(one.poll() is None for one in [*lookalikes, neighbour])
    assert cs.runtime_answers(station.root / "j" / "run")
    assert not cs.runtime_answers(station.install / "run")
    assert not ss.port_open("127.0.0.1", station.port)
    assert not (station.install / "run" / "service.pid").exists()
    assert station.tool("status") == 3


def test_stop_kills_what_ignores_the_polite_signal(station, capsys):
    station.mode("ignore_term", worker=True)
    assert station.tool("start") == 0
    service, worker = station.detached_pid(), station.worker_pid()
    capsys.readouterr()
    began = time.monotonic()
    assert station.tool("stop", "--yes", "--wait", "1") == 0
    assert time.monotonic() - began >= 1.0
    out = capsys.readouterr().out
    assert "2 still running after 1 s; killing:" in out
    assert f"stopped, killed (SIGKILL): pid {service}" in out
    assert f"stopped, killed (SIGKILL): pid {worker}" in out
    assert until(lambda: not runs(service) and not runs(worker))
    assert not ss.port_open("127.0.0.1", station.port)


def test_stop_names_what_it_could_not_stop_and_exits_1(station, capsys, monkeypatch):
    process = station.service()
    capsys.readouterr()

    def refuse(pid, sig):
        raise PermissionError(1, "Operation not permitted")

    # Undone before the test ends: the station's own clearing away signals for real.
    with monkeypatch.context() as patched:
        patched.setattr(cs.os, "kill", refuse)
        patched.setattr(ss, "KILL_WAIT_S", 0.5)
        assert station.tool("stop", "--yes", "--wait", "0.5") == 1
    captured = capsys.readouterr()
    assert f"NOT stopped: pid {process.pid} " in captured.out
    assert "Operation not permitted" in captured.out
    assert "1 could not be stopped" in captured.err
    assert process.poll() is None


def test_stop_without_yes_and_nobody_to_ask_is_a_dry_run(station, capsys, monkeypatch):
    process = station.service()
    capsys.readouterr()
    monkeypatch.setattr(cs.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr(builtins, "input", lambda *_: pytest.fail("asked where nobody answers"))
    assert station.tool("stop") == 4
    out = capsys.readouterr().out
    assert "these would be stopped:" in out
    assert f"service  pid {process.pid} " in out
    assert "Nothing was stopped: this is a dry run. Pass --yes to stop them." in out
    assert process.poll() is None


@pytest.mark.parametrize(("answer", "status", "stopped"), [("n", 4, False), ("", 4, False), ("y", 0, True)])
def test_stop_in_a_terminal_asks_first(station, capsys, monkeypatch, answer, status, stopped):
    process = station.service()
    asked = []
    monkeypatch.setattr(cs.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(builtins, "input", lambda prompt: asked.append(prompt) or answer)
    assert station.tool("stop") == status
    assert asked == ["Stop this process? [y/N] "]
    assert until(lambda: process.poll() is not None, 3.0) is stopped


def test_stop_of_a_runtime_nobody_here_owns_exits_1(station, capsys):
    # A socket that answers with no service process of this user behind it, as a runtime of another user's is.
    run_dir = station.install / "run"
    run_dir.mkdir(parents=True)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(run_dir / "ipc_cloudxr"))
        listener.listen()
        assert station.tool("status") == 0
        assert "this tool cannot stop it" in capsys.readouterr().out
        assert station.tool("stop", "--yes") == 1
        assert "nothing was stopped" in capsys.readouterr().err
        assert station.tool("start") == 1
        assert "is already running" in capsys.readouterr().err


# ---- start and restart ----------------------------------------------------------------------------------


def test_start_runs_the_entry_point_detached_and_waits_until_it_is_ready(station, capsys):
    assert station.tool("start") == 0
    service = station.detached_pid()
    assert cs.runtime_answers(station.install / "run")
    assert runs(service)
    # The service leads a session of its own: nothing of this terminal reaches it.
    assert os.getsid(service) == service
    out = capsys.readouterr().out
    assert f"starting: -m {MODULE} start --cloudxr-install-dir {station.install} --setup-oob --usb-local" in out
    assert f"log: {station.install / 'logs' / 'service.log'}" in out
    assert f"service  pid {service} " in out
    assert "To connect: put the headset on." in out
    assert json.loads((station.install / "argv.json").read_text()) == [
        "--cloudxr-install-dir",
        str(station.install),
        "--setup-oob",
        "--usb-local",
    ]


def test_start_passes_what_follows_the_dashes_instead_of_the_station_options(station):
    assert station.tool("start", "--", "--accept-eula", "--setup-oob") == 0
    assert json.loads((station.install / "argv.json").read_text())[2:] == ["--accept-eula", "--setup-oob"]


def test_start_refuses_while_one_runs(station, capsys):
    assert station.tool("start") == 0
    service = station.detached_pid()
    capsys.readouterr()
    assert station.tool("start") == 1
    err = capsys.readouterr().err
    assert "is already running" in err and "not started" in err
    assert "cloudxr_session.py restart" in err
    assert runs(service) and station.detached_pid() == service


def test_start_refuses_over_processes_an_earlier_run_left(station, capsys):
    station.mode("never_ready")
    station.service()
    assert station.tool("start") == 1
    assert "has processes of an earlier run left" in capsys.readouterr().err


def test_start_refuses_while_the_headset_port_is_taken(station, capsys):
    with socket.create_server(("127.0.0.1", station.port)):
        assert station.tool("start") == 1
    err = capsys.readouterr().err
    assert f"Not started: port {station.port} (the CloudXR service's, TCP) is already in use" in err
    assert not (station.install / "run" / "service.pid").exists()


def test_start_gives_up_after_its_timeout_and_says_what_may_be_left(station, capsys):
    station.mode("never_ready", start_wait=60)
    began = time.monotonic()
    assert station.tool("start", "--timeout", "2") == 1
    assert 2.0 <= time.monotonic() - began < 15.0
    err = capsys.readouterr().err
    assert "did not finish within 2 s" in err
    assert "may still be starting or stuck" in err
    # True: the service it detached is still there, not serving, and stop ends it.
    service = station.detached_pid()
    assert runs(service)
    assert station.tool("status") == 3
    assert station.tool("stop", "--yes") == 0
    assert until(lambda: not runs(service))


def test_start_of_a_service_that_exits_at_once_fails_with_its_log(station, capsys):
    station.mode("exit")
    assert station.tool("start") == 1
    err = capsys.readouterr().err
    assert "The CloudXR service did not come up (its start exited with 1)" in err
    assert "stand-in: exiting during startup" in err
    assert station.tool("status") == 3


def test_start_says_when_the_package_is_not_found(station, capsys, monkeypatch):
    if importlib.util.find_spec("isaaccapture") is not None:
        pytest.skip("the real package is installed here: without the stand-in first, a start would run it")
    monkeypatch.setenv("PYTHONPATH", str(station.root / "nowhere"))
    # Whatever this Python finds, no service is started from a test without the stand-in on its path.
    monkeypatch.setattr(cs, "start_command", lambda *_: pytest.fail("a service would have been started"))
    assert station.tool("start") == 1
    assert "does not find the isaaccapture package" in capsys.readouterr().err


def test_start_takes_the_package_of_the_built_checkout(station, tmp_path):
    built = tmp_path / "checkout" / cs.BUILD_SUBDIR
    (built / "isaaccapture").mkdir(parents=True)
    (built / "isaaccapture" / "__init__.py").write_text("")
    environment = cs.start_environment({"ISAAC_ROOT": str(tmp_path / "checkout"), "PYTHONPATH": "/other"})
    assert environment["PYTHONPATH"] == os.pathsep.join([str(built), "/other"])
    assert (
        cs.start_environment({"ISAAC_ROOT": str(tmp_path / "unbuilt"), "PYTHONPATH": "/other"})["PYTHONPATH"]
        == "/other"
    )


def test_restart_replaces_the_running_service(station, capsys):
    assert station.tool("start") == 0
    first = station.detached_pid()
    assert station.tool("restart", "--yes") == 0
    second = station.detached_pid()
    assert second != first
    assert until(lambda: not runs(first))
    assert runs(second) and cs.runtime_answers(station.install / "run")
    out = capsys.readouterr().out
    assert f"stopped, asked (SIGTERM): pid {first}" in out
    assert f"service  pid {second} " in out


def test_restart_that_is_not_confirmed_starts_nothing(station, monkeypatch):
    assert station.tool("start") == 0
    first = station.detached_pid()
    monkeypatch.setattr(cs.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    assert station.tool("restart") == 4
    assert runs(first) and station.detached_pid() == first


def test_restart_with_nothing_running_starts(station):
    assert station.tool("restart") == 0
    assert runs(station.detached_pid())


# ---- the command line and the launcher ------------------------------------------------------------------


@pytest.mark.parametrize("command", ["status", "start", "stop", "restart"])
def test_each_command_explains_itself(command):
    done = subprocess.run(
        [sys.executable, str(EGOCAP / "tools" / "cloudxr_session.py"), command, "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "CloudXR service" in done.stdout
    assert "--cloudxr-install-dir" in done.stdout


def test_run_as_a_script_status_exits_3_for_an_empty_directory(station):
    done = subprocess.run(
        [
            sys.executable,
            str(EGOCAP / "tools" / "cloudxr_session.py"),
            "status",
            "--cloudxr-install-dir",
            str(station.install),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 3, done.stderr
    assert "not running" in done.stdout


def test_status_and_stop_take_nothing_after_the_dashes(station, capsys):
    with pytest.raises(SystemExit) as refused:
        station.tool("stop", "--", "--setup-oob")
    assert refused.value.code == 2
    assert "stop takes nothing after `--`" in capsys.readouterr().err


def test_the_launcher_reports_a_running_service_and_names_the_command(
    station, capsys, monkeypatch, report_cloudxr
):
    monkeypatch.setattr(cs, "default_install_dir", lambda: station.install)
    report_cloudxr()
    out = capsys.readouterr().out
    assert "CloudXR service: not running." in out
    assert "`uv run python tools/cloudxr_session.py start` starts it" in out

    process = station.service()
    report_cloudxr()
    out = capsys.readouterr().out
    assert f"CloudXR service: already running (pid {process.pid})" in out
    assert "`uv run python tools/cloudxr_session.py stop` stops it" in out
    # Told only: the launcher stops nothing.
    assert process.poll() is None


def test_the_launcher_reports_what_an_earlier_run_left(station, capsys, monkeypatch, report_cloudxr):
    monkeypatch.setattr(cs, "default_install_dir", lambda: station.install)
    station.mode("never_ready")
    process = station.service()
    report_cloudxr()
    out = capsys.readouterr().out
    assert f"processes of an earlier run are left behind (pid {process.pid})" in out
    assert "cloudxr_session.py restart" in out


# ---- what a stop never ends -----------------------------------------------------------------------------

SERVICE_ROW = ("python", "-m", MODULE, "run")


def made_up(install: Path, *rows: cs.Process) -> cs.Session:
    """A session found in a table that holds only what a test wrote into it; numbers no system gives."""
    service = cs.Process(4000001, 1, os.getuid(), (*SERVICE_ROW, "--cloudxr-install-dir", str(install)), 4000001)
    return cs.find_session(install, [service, *rows], install / "no-proc")


def test_a_daemon_the_service_started_is_listed_and_left_running(station, capsys):
    station.mode("ignore_term")
    station.monkeypatch.setenv("STANDIN_DAEMON", "1")
    service = station.service()
    run_dir = station.install / "run"
    assert until(lambda: (run_dir / "daemon.pid").is_file() and (run_dir / "daemon.pid").read_text())
    starter, daemon = int((run_dir / "starter.pid").read_text()), int((run_dir / "daemon.pid").read_text())

    assert station.tool("stop", "--yes", "--wait", "1") == 0

    out = capsys.readouterr().out
    assert f"helper   pid {starter} " in out
    assert f"left running: a daemon the service started: pid {daemon} " in out
    assert f"stopped, killed (SIGKILL): pid {service.pid}" in out
    assert f"stopped, killed (SIGKILL): pid {starter}" in out
    assert until(lambda: not runs(service.pid) and not runs(starter))
    time.sleep(0.3)
    assert runs(daemon)


def test_a_device_server_under_a_client_of_the_service_is_not_a_helper(tmp_path):
    me, install = os.getuid(), tmp_path.resolve()
    client = cs.Process(4000002, 4000001, me, ("adb", "shell", "true"), 4000001)
    server = cs.Process(4000003, 4000002, me, ("adb", "-L", "tcp:5037", "fork-server", "server"), 4000003)
    under_server = cs.Process(4000004, 4000003, me, ("sh",), 4000003)
    session = made_up(install, client, server, under_server)
    assert [process.pid for process in session.processes] == [4000001, 4000002]
    assert session.spared == [(server, "a daemon the service started")]


def test_a_stop_from_a_shell_the_service_started_stops_nothing_and_says_so(tmp_path, capsys):
    me, install = os.getuid(), tmp_path.resolve()
    shell = cs.Process(4000002, 4000001, me, ("bash",), 4000001)
    tool = cs.Process(os.getpid(), 4000002, me, ("python", "tools/cloudxr_session.py", "stop"), 4000001)
    relay = cs.Process(4000004, 4000001, me, ("turnserver",), 4000001)
    session = made_up(install, shell, tool, relay)
    # The service is above this command, so neither it nor anything under it is this command's to stop.
    assert session.processes == []
    assert [(process.pid, why) for process, why in session.spared] == [
        (4000001, "this command runs under the service: not stopped")
    ]
    assert cs.stop_session(session, os.environ, yes=True, wait_s=0.1) == 1
    captured = capsys.readouterr()
    assert "left running: this command runs under the service: not stopped: pid 4000001" in captured.out
    assert "nothing was stopped. Run it from another terminal." in captured.err


def test_this_command_and_what_it_runs_under_are_never_helpers():
    me = os.getuid()
    parent = cs.Process(4000001, 1, me, SERVICE_ROW, 4000001)
    shell = cs.Process(os.getppid(), 4000001, me, ("bash",), 4000001)
    tool = cs.Process(os.getpid(), os.getppid(), me, ("python", "tools/cloudxr_session.py", "stop"), 4000001)
    relay = cs.Process(4000004, 4000001, me, ("turnserver",), 4000001)
    helpers, spared = cs._started_by([parent], [parent, shell, tool, relay], me)
    assert helpers == [relay]
    assert spared == [(shell, "this command runs under the service: not stopped")]


@pytest.mark.parametrize("pid", [0, 1, -1, "self"])
def test_no_signal_is_sent_to_the_system_or_to_the_tool_itself(pid, monkeypatch):
    pid = os.getpid() if pid == "self" else pid
    row = cs.Process(pid, 1, os.getuid(), SERVICE_ROW)
    # Even where a table says the process is there and is the same.
    monkeypatch.setattr(cs, "_still_there", lambda processes: list(processes))
    monkeypatch.setattr(os, "kill", lambda *_: pytest.fail("signalled"))
    assert cs._signal(row, signal.SIGTERM) == "not a process this tool signals"


# ---- a look that cannot fail a start --------------------------------------------------------------------


@pytest.fixture
def closed_run_directory(station):
    # As a service once run by another user leaves it: a run directory this user may not look into.
    run_dir = station.install / "run"
    run_dir.mkdir(parents=True)
    (run_dir / "oob_status.json").write_text("{}")
    run_dir.chmod(0)
    yield run_dir
    run_dir.chmod(0o700)


def test_a_run_directory_that_cannot_be_read_fails_neither_status_nor_the_launchers_look(
    station, closed_run_directory, capsys, monkeypatch, report_cloudxr
):
    if os.access(closed_run_directory, os.R_OK | os.X_OK):
        pytest.skip("this user reads any directory")
    assert station.tool("status") == 0
    assert "this tool cannot stop it" in capsys.readouterr().out
    monkeypatch.setattr(cs, "default_install_dir", lambda: station.install)
    report_cloudxr()
    assert "CloudXR service: already running (no process of this user)" in capsys.readouterr().out


def test_a_status_file_nested_too_deep_is_read_as_no_status(station):
    run_dir = station.install / "run"
    run_dir.mkdir(parents=True)
    (run_dir / "oob_status.json").write_text("[" * 200000)
    assert cs.status_file(run_dir) is None


def test_whatever_the_launchers_look_raises_is_one_line_and_the_start_goes_on(capsys, monkeypatch, report_cloudxr):
    def broken(*_):
        raise RuntimeError("a detail no operator needs")

    monkeypatch.setattr(cs, "find_session", broken)
    report_cloudxr()
    out = capsys.readouterr().out
    assert out == (
        "CloudXR service: could not be looked for; the start goes on. "
        "`uv run python tools/cloudxr_session.py status` says more.\n"
    )


# ---- rules checked against made-up tables only ----------------------------------------------------------

WORKER_ROW = ("python", "-c", "import sys, os\nfrom isaaccapture.cloudxr.runtime import run\nrun()\n")


def status_naming(install: Path, pid: int) -> None:
    (install / "run").mkdir(parents=True, exist_ok=True)
    (install / "run" / "oob_status.json").write_text(json.dumps({"schemaVersion": 1, "runtimePid": pid}))


def test_the_status_file_alone_makes_no_process_a_worker(tmp_path):
    me, install = os.getuid(), tmp_path.resolve()
    status_naming(install, 4000009)
    unrelated = cs.Process(4000009, 1, me, ("sleep", "1000"), 4000009)
    session = made_up(install, unrelated)
    assert [process.pid for process in session.processes] == [4000001]
    assert session.others == [] and session.spared == []
    # The same file does place a process that is a worker by its own command line.
    left_behind = cs.Process(4000009, 1, me, WORKER_ROW, 4000009)
    assert made_up(install, left_behind).workers == [left_behind]


def test_another_users_worker_or_child_under_this_users_service_is_never_taken(tmp_path):
    me, install = os.getuid(), tmp_path.resolve()
    status_naming(install, 4000002)
    worker = cs.Process(4000002, 4000001, me + 1, WORKER_ROW, 4000001)
    child = cs.Process(4000003, 4000001, me + 1, ("turnserver",), 4000001)
    under_child = cs.Process(4000004, 4000003, me, ("sh",), 4000001)
    session = made_up(install, worker, child, under_child)
    assert [process.pid for process in session.processes] == [4000001]
    assert session.others == [(worker, "a CloudXR runtime of another user")]
    assert session.spared == []


def test_a_worker_under_a_service_of_another_directory_is_not_this_sessions(tmp_path):
    me, install = os.getuid(), tmp_path.resolve()
    status_naming(install, 4000006)
    neighbour = cs.Process(
        4000005, 1, me, (*SERVICE_ROW, "--cloudxr-install-dir", str(install / "other")), 4000005
    )
    worker = cs.Process(4000006, 4000005, me, WORKER_ROW, 4000006)
    session = made_up(install, neighbour, worker)
    assert [process.pid for process in session.processes] == [4000001]
    assert [process.pid for process, _ in session.others] == [4000005]


def test_a_relative_install_directory_is_read_from_where_the_service_works(tmp_path):
    me, install = os.getuid(), (tmp_path / "work" / "xr").resolve()
    proc = tmp_path / "proc"
    (proc / "4000007").mkdir(parents=True)
    (proc / "4000007" / "cwd").symlink_to(tmp_path / "work")
    there = cs.Process(4000007, 1, me, (*SERVICE_ROW, "--cloudxr-install-dir", "xr"), 4000007)
    unknown = cs.Process(4000008, 1, me, (*SERVICE_ROW, "--cloudxr-install-dir=xr"), 4000008)
    session = cs.find_session(install, [there, unknown], proc)
    assert session.services == [there]
    assert session.others == [
        (unknown, "a CloudXR service whose install directory is given relative to a place not known")
    ]
    assert cs.install_dir_of(["--cloudxr-install-dir", "xr"]) is None


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "0", "-3", "soon", ""])
@pytest.mark.parametrize(
    ("command", "option"), [("stop", "--wait"), ("restart", "--wait"), ("start", "--timeout")]
)
def test_a_wait_that_is_not_a_time_is_refused(command, option, value, capsys):
    with pytest.raises(SystemExit) as refused:
        cs.parse_args([command, f"{option}={value}"])
    assert refused.value.code == 2
    assert "needs a number of seconds above 0" in capsys.readouterr().err


def test_the_install_directory_is_not_taken_after_the_dashes(capsys):
    with pytest.raises(SystemExit) as refused:
        cs.parse_args(["start", "--", "--cloudxr-install-dir", "/somewhere/else"])
    assert refused.value.code == 2
    assert "give --cloudxr-install-dir before `--`" in capsys.readouterr().err


def _status_of(station, process, **said) -> None:
    """Write the headset status as the service ``process`` would: its own, in the state a test asks for."""
    status = {"schemaVersion": 1, "writerPid": process.pid, "streaming": False, "health": "degraded", **said}
    (station.install / "run" / "oob_status.json").write_text(json.dumps(status))


def _headset(out: str) -> str:
    """The headset line of a ``status``."""
    (line,) = [line for line in out.splitlines() if line.startswith("  headset: ")]
    return line.removeprefix("  headset: ")


def test_status_right_after_a_start_with_the_headset_setup_says_the_headset_is_not_reported_yet(station, capsys):
    # `start` passes --setup-oob, and returns when the runtime answers: the service has written no status yet.
    assert station.tool("start") == 0
    assert not (station.install / "run" / "oob_status.json").exists()
    capsys.readouterr()
    assert station.tool("status") == 0
    assert _headset(capsys.readouterr().out) == (
        "not reported yet (the service is still setting up the headset; ask again in a few seconds)"
    )
    # A status an earlier service left is not this one's: still "not yet", not the other's state.
    stale = {"schemaVersion": 1, "writerPid": station.detached_pid() + 1, "state": "ACTIVE", "streaming": True}
    (station.install / "run" / "oob_status.json").write_text(json.dumps(stale))
    assert station.tool("status") == 0
    assert _headset(capsys.readouterr().out) == cs.HEADSET_NOT_YET


def test_status_of_a_service_started_without_the_headset_setup_keeps_its_sentence(station, capsys):
    station.service()
    assert station.tool("status") == 0
    assert _headset(capsys.readouterr().out) == (
        "not reported (the service tells it only when started with --setup-oob)"
    )


@pytest.mark.parametrize(
    ("state", "hint"),
    [
        ("VERIFYING_EXISTING_BROWSER", cs.BROWSER_HINT),
        ("VERIFYING_BROWSER", cs.BROWSER_HINT),
        ("AUTOMATING_BROWSER", cs.BROWSER_HINT),
        ("WAITING_FOR_AWAKE", "Put the headset on, or wake it: it is asleep."),
        (
            "WAITING_FOR_ADB",
            "Connect the headset's USB cable, unlock the headset and accept its USB debugging prompt.",
        ),
    ],
)
def test_status_says_what_to_do_at_the_headset_in_a_state_the_service_waits_in(station, capsys, state, hint):
    process = station.service()
    _status_of(station, process, state=state, reason="waiting")
    assert station.tool("status") == 0
    assert _headset(capsys.readouterr().out) == f"not streaming ({state}: waiting). {hint}"


def test_the_hint_for_a_browser_that_is_not_in_front_names_the_browser_and_restart():
    assert cs.BROWSER_HINT == (
        "Put the headset on and bring its browser with the CloudXR page to the front (leave any other "
        "application); it connects by itself. If it stays like this, run restart."
    )


def test_status_gives_no_hint_for_a_headset_that_streams_or_a_state_without_one(station, capsys):
    process = station.service()
    # Streaming, even in a state that has a hint and with a time: nothing to do, and nothing said of a wait.
    _status_of(station, process, state="VERIFYING_EXISTING_BROWSER", streaming=True, episodeStartedAt=1.0)
    assert station.tool("status") == 0
    assert _headset(capsys.readouterr().out) == "connected and streaming (VERIFYING_EXISTING_BROWSER)"
    _status_of(station, process, state="DEGRADED", reason="no route")
    assert station.tool("status") == 0
    assert _headset(capsys.readouterr().out) == "not streaming (DEGRADED: no route)"


@pytest.mark.parametrize(
    ("ago", "said"),
    [(0.5, ""), (40, " for 40 s"), (60, " for 1 min"), (14 * 60 + 30, " for 14 min"), (3 * 3600 + 5, " for 3 h")],
)
def test_status_says_for_how_long_the_headset_has_waited_by_the_services_own_time(station, monkeypatch, ago, said):
    process = station.service()
    session = cs.find_session(station.install)
    reason = "Existing browser is alive; waiting for fresh stream evidence"
    _status_of(station, process, state="VERIFYING_EXISTING_BROWSER", reason=reason, episodeStartedAt=1000.0 - ago)
    expected = f"not streaming{said} (VERIFYING_EXISTING_BROWSER: {reason}). {cs.BROWSER_HINT}"
    assert cs.headset_line(session, now=1000.0) == expected
    # `status` reads the clock itself.
    monkeypatch.setattr(cs.time, "time", lambda: 1000.0)
    assert cs.headset_line(session) == expected


@pytest.mark.parametrize("since", [None, "soon", True, float("nan"), 2000.0])
def test_a_time_that_is_none_or_not_in_the_past_says_nothing_of_how_long(station, since):
    process = station.service()
    _status_of(station, process, state="WAITING_FOR_AWAKE", episodeStartedAt=since)
    line = cs.headset_line(cs.find_session(station.install), now=1000.0)
    assert line == "not streaming (WAITING_FOR_AWAKE). Put the headset on, or wake it: it is asleep."


def test_start_ends_by_saying_that_the_headsets_browser_must_be_in_front(station, capsys):
    assert station.tool("start") == 0
    out = capsys.readouterr().out
    assert out.rstrip().endswith(
        "If the headset shows another application, it does not connect: bring its browser with the CloudXR "
        "page to the front. The service waits for that as long as it takes, and status says what it waits for."
    )


# --- for how long it has not streamed, and a status that will not come ----------------------------------------


@pytest.mark.parametrize(
    ("episode_ago", "stream_ago", "said"),
    [
        # Two hours of streaming, then the stream stopped five seconds ago: five seconds, not two hours.
        (7200, 5, " for 5 s"),
        # A failure after the last stream set the episode anew: the later of the two again.
        (40, 3600, " for 40 s"),
        # Never streamed: the episode's time alone.
        (14 * 60, None, " for 14 min"),
        # The episode's time is no time: the stream's alone.
        (None, 90, " for 1 min"),
        # The later one is not in the past: no duration, rather than the older one's.
        (7200, -5, ""),
    ],
)
def test_not_streaming_is_counted_from_the_later_of_the_last_stream_and_the_last_change(
    station, episode_ago, stream_ago, said
):
    process = station.service()
    times = {
        "episodeStartedAt": None if episode_ago is None else 100000.0 - episode_ago,
        "lastStreamAt": None if stream_ago is None else 100000.0 - stream_ago,
    }
    _status_of(station, process, state="ACTIVE", reason="Browser is retrying the stream", **times)
    line = cs.headset_line(cs.find_session(station.install), now=100000.0)
    assert line == f"not streaming{said} (ACTIVE: Browser is retrying the stream)"


@pytest.mark.parametrize("unusable", [None, "soon", True, float("nan"), float("inf"), 10**400])
def test_with_no_usable_time_at_all_no_duration_is_said_and_nothing_is_raised(station, capsys, unusable):
    process = station.service()
    _status_of(station, process, state="WAITING_FOR_AWAKE", episodeStartedAt=unusable, lastStreamAt=unusable)
    line = cs.headset_line(cs.find_session(station.install), now=1000.0)
    assert line == "not streaming (WAITING_FOR_AWAKE). Put the headset on, or wake it: it is asleep."
    # The command itself ends as for any service that is running.
    assert station.tool("status") == 0
    assert _headset(capsys.readouterr().out) == line


def test_a_time_too_large_to_be_one_leaves_the_other_time_to_say_how_long(station):
    process = station.service()
    _status_of(station, process, state="ACTIVE", episodeStartedAt=10**400, lastStreamAt=960.0)
    assert cs.headset_line(cs.find_session(station.install), now=1000.0) == "not streaming for 40 s (ACTIVE)"


@pytest.mark.parametrize("version", [2, "1", None])
def test_a_status_of_another_version_is_said_to_be_unreadable_and_not_to_be_on_its_way(station, capsys, version):
    # Started with the headset setup, so that without the version it would read "not reported yet".
    assert station.tool("start") == 0
    capsys.readouterr()
    status = {"schemaVersion": version, "writerPid": station.detached_pid(), "state": "ACTIVE", "streaming": True}
    (station.install / "run" / "oob_status.json").write_text(json.dumps(status))
    assert station.tool("status") == 0
    line = _headset(capsys.readouterr().out)
    assert line == f"not readable (the service wrote its status as version {version}; this tool reads version 1)"
    assert "ask again" not in line
    # Another service's file of another version says nothing of this one: still on its way.
    status["writerPid"] = station.detached_pid() + 1
    (station.install / "run" / "oob_status.json").write_text(json.dumps(status))
    assert station.tool("status") == 0
    assert _headset(capsys.readouterr().out) == cs.HEADSET_NOT_YET


def test_a_service_that_holds_its_headset_setup_back_is_not_said_to_be_setting_it_up(station, capsys):
    install = station.install
    argv = [sys.executable, "-m", MODULE, "run", "--cloudxr-install-dir", str(install)]
    process = station.spawn([*argv, "--setup-oob", "--defer-oob-connect"])
    assert until(lambda: cs.runtime_answers(install / "run"))
    assert station.tool("status") == 0
    line = _headset(capsys.readouterr().out)
    assert line == (
        "not reported (the service was started with --defer-oob-connect: it sets up the headset, and tells of "
        "it, only once it is asked to connect)"
    )
    assert "ask again" not in line
    # Once it was asked and has written its status, that is what is said.
    _status_of(station, process, state="WAITING_FOR_AWAKE")
    assert station.tool("status") == 0
    assert _headset(capsys.readouterr().out) == (
        "not streaming (WAITING_FOR_AWAKE). Put the headset on, or wake it: it is asleep."
    )
