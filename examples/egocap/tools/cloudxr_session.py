# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Shows, starts and stops the CloudXR service a recording station's headset connects to.

    uv run python tools/cloudxr_session.py status
    uv run python tools/cloudxr_session.py start
    uv run python tools/cloudxr_session.py stop
    uv run python tools/cloudxr_session.py restart

CaptureServer never starts the CloudXR service: it attaches to one that is already serving the install directory
(``~/.cloudxr``) and fails its capture session when none is. The service is started by its own entry point,
``python -m isaaccapture.cloudxr.service start``, which detaches it from the terminal, so one left by an earlier
run, by another checkout or by a run that crashed keeps the headset, the GPU and its ports until somebody finds
and stops it. This tool is that somebody.

``start`` runs the service's own entry point and nothing of its own: the readiness wait, the log and the lines
that say how to connect are the service's. ``stop`` signals only processes it has identified exactly:

- a service is a Python process of this user whose command line is the service's entry point as an interpreter
  runs it (``python -m isaaccapture.cloudxr.service run ...``, or the older ``python -m isaaccapture.cloudxr
  ...``), and that serves the install directory this tool was given;
- a runtime worker is the Python process the service starts for the native runtime, known by the code the
  service gives it, and tied to the install directory by its parent, by the service's status file or by its own
  environment;
- a helper is a process one of those started that is still in its process group (the TURN relay, the runtime's
  own children).

A name that merely appears in a command line, a process of another user and a service of another install
directory are shown by ``status`` and never signalled. Neither is a process the service started that has put
itself in a process group of its own (a daemon, such as a device server, that is meant to outlive it), nor this
tool, nor anything this tool runs under: a stop asked for from a shell the service started stops nothing and
says so. A stop is the polite signal first, which is what the service's own ``stop`` sends, then a kill for what
is still there after a bounded wait, then a check that the processes are gone, the runtime no longer answers and
its ports are free.

Exit status: ``status`` 0 when a runtime is serving, 3 when not; ``stop`` 0 when nothing is left, 1 when
something could not be stopped, 4 when nothing was attempted (no ``--yes`` and nobody to ask, or the answer was
no); ``start`` and ``restart`` 0 when the service is ready, 1 otherwise.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

# The launcher's port checks and its wait for a killed process are shared, not copied: both tools then say the
# same thing about the same port.
import start_system

#: The service's entry point, as ``start`` runs it and as a running service's command line names it.
ENTRY_POINT = "isaaccapture.cloudxr.service"
#: Module names a running service may carry: the entry point, and the name the package had before.
SERVICE_MODULES = (ENTRY_POINT, "isaacteleop.cloudxr.service")
#: The older alias of ``service run``, which takes the run options directly.
ALIAS_MODULES = ("isaaccapture.cloudxr", "isaacteleop.cloudxr")
#: The modules whose ``run`` a runtime worker imports, in the code the service gives it.
RUNTIME_MODULES = tuple(
    f"{package}.{runtime}.runtime"
    for package in ("isaaccapture", "isaacteleop")
    for runtime in ("cloudxr", "cloudxr_exp")
)
DEFAULT_INSTALL_DIR = "~/.cloudxr"
INSTALL_DIR_OPTION = "--cloudxr-install-dir"
#: What the capture server's guide starts the service with at a station: the headset set up over its USB cable.
STATION_OPTIONS = ("--setup-oob", "--usb-local")
#: Where a built checkout keeps the package, under ``ISAAC_ROOT``; the same place CaptureServer loads it from.
BUILD_SUBDIR = Path("build/python_package/Release")
#: How long the polite signal is given. The service waits 10 s for its runtime before it kills it itself.
STOP_WAIT_S = 20.0
#: How long the service's own start is given. It waits 30 s for the runtime itself; the rest is its setup.
START_TIMEOUT_S = 90.0
EXIT_NOT_RUNNING = 3
EXIT_NOT_ATTEMPTED = 4
_THIS_TOOL = "tools/cloudxr_session.py"
#: Interpreter options whose next argument is their value, not an option of its own.
_OPTIONS_WITH_A_VALUE = ("-W", "-X", "--check-hash-based-pycs")
_PYTHON = re.compile(r"python[\d.]*", re.IGNORECASE)
_PS_ROW = re.compile(r"\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(.*)")
#: Why a process the service started is listed and left running.
_A_DAEMON = "a daemon the service started"
_THIS_COMMAND = "this command runs under the service: not stopped"


@dataclass(frozen=True)
class Process:
    """One row of the process table."""

    pid: int
    ppid: int
    uid: int
    argv: tuple[str, ...]
    #: The process group; 0 where a table does not tell.
    pgid: int = 0

    def said(self) -> str:
        """The process as a line names it: its number and the start of its command line."""
        program = os.path.basename(self.argv[0]) if self.argv else "?"
        return f"pid {self.pid}  {' '.join([program, *self.argv[1:]])[:110]}"


def _proc_table(root: Path) -> list[Process]:
    """The process table read from a Linux ``/proc``, where a command line is kept argument by argument."""
    table = []
    for entry in root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
            # The parent is the second field after the name, which may itself hold spaces and brackets.
            fields = (entry / "stat").read_text(errors="replace").rsplit(")", 1)[1].split()
            ppid, pgid = int(fields[1]), int(fields[2])
            uid = entry.stat().st_uid
        except (OSError, ValueError, IndexError):
            # A process that ended while the table was read is not in it.
            continue
        # Every argument ends with a NUL; only that last one is dropped, since an argument may be empty.
        text = raw[:-1] if raw.endswith(b"\0") else raw
        argv = tuple(text.decode(errors="replace").split("\0")) if text else ()
        table.append(Process(int(entry.name), ppid, uid, argv, pgid))
    return table


def _ps_table() -> list[Process]:
    """The process table from ``ps``, for a system without ``/proc``: arguments are split at white space there,
    which is as much as ``ps`` tells."""
    table: list[Process] = []
    listing = start_system._said(["ps", "-axww", "-o", "pid=,ppid=,pgid=,uid=,command="])
    # Some systems print a line end or a tab inside a command line as a backslash and its octal number.
    listing = re.sub(r"\\01[12]", " ", listing)
    for line in listing.splitlines():
        row = _PS_ROW.fullmatch(line)
        if row is not None:
            table.append(Process(int(row[1]), int(row[2]), int(row[4]), tuple(row[5].split()), int(row[3])))
        elif table:
            # A command line that holds line ends (the runtime worker's code) is printed over several lines.
            last = table[-1]
            table[-1] = Process(last.pid, last.ppid, last.uid, (*last.argv, *line.split()), last.pgid)
    return table


def process_table(proc_root: Path = Path("/proc")) -> list[Process]:
    """Every process this user can see, with its parent, its owner and its command line."""
    return _proc_table(proc_root) if proc_root.is_dir() else _ps_table()


def service_arguments(argv: Sequence[str]) -> tuple[str, ...] | None:
    """The options a CloudXR service was started with, when ``argv`` is the service's entry point run by a
    Python interpreter; None for anything else.

    The module has to be what ``-m`` runs, with only interpreter options before it: a command line that merely
    holds the name (a ``tail`` of its log, an editor, a wrapper such as ``uv run``, a ``-c`` script given the
    name as an argument) is not the service. The entry point's other commands (``start``, ``stop``, ``status``,
    ``logs``) end by themselves and are not the service either.
    """
    if not argv or _PYTHON.fullmatch(os.path.basename(argv[0])) is None:
        return None
    a_value = False
    for place, arg in enumerate(argv[1:], 1):
        if a_value:
            # The value of the option before it, whatever it looks like (``-X -m`` runs no module).
            a_value = False
            continue
        if arg == "-m":
            rest = tuple(argv[place + 1 :])
            if rest[:1] and rest[0] in ALIAS_MODULES:
                return rest[1:]
            if len(rest) >= 2 and rest[0] in SERVICE_MODULES and rest[1] == "run":
                return rest[2:]
            return None
        if arg in ("-", "-c") or not arg.startswith("-"):
            # A script, a program read from standard input or one given with ``-c``: whatever follows is its
            # own arguments, not the interpreter's.
            return None
        a_value = arg in _OPTIONS_WITH_A_VALUE
    return None


def is_runtime_worker(argv: Sequence[str]) -> bool:
    """Whether ``argv`` is the process the service starts for the native runtime: a Python interpreter given,
    with ``-c``, the code that ends by importing a CloudXR runtime module's ``run`` and calling it.

    Compared word by word, so that it reads the same where the system keeps the code as one argument and where
    it only tells the command line split at white space.
    """
    if len(argv) < 3 or argv[1] != "-c" or _PYTHON.fullmatch(os.path.basename(argv[0])) is None:
        return False
    words = " ".join(argv[2:]).split()
    return any(words[-5:] == ["from", module, "import", "run", "run()"] for module in RUNTIME_MODULES)


def _resolved(text: str) -> Path:
    """A directory as given on a command line, made comparable with another one."""
    return Path(os.path.expanduser(text)).resolve()


def _working_dir(pid: int, proc_root: Path) -> Path | None:
    """The directory a process works in; None where the system does not tell (no ``/proc``, or a process this
    user may not ask about)."""
    try:
        return Path(os.readlink(proc_root / str(pid) / "cwd"))
    except OSError:
        return None


def install_dir_of(arguments: Sequence[str], working_dir: Path | None = None) -> Path | None:
    """The install directory a service serves, read from the options it was started with; the default one when
    it was given none.

    A directory given relative is relative to where the service works, ``working_dir``; None when that is not
    known, since read against this tool's own directory it would name some other place.
    """
    value = DEFAULT_INSTALL_DIR
    for place, arg in enumerate(arguments):
        name, equals, joined = arg.partition("=")
        # The service's parser also takes the option shortened, as long as it is still its only match.
        if not (name.startswith("--cloudxr-i") and INSTALL_DIR_OPTION.startswith(name)):
            continue
        if equals:
            value = joined
        elif place + 1 < len(arguments):
            value = arguments[place + 1]
    value = os.path.expanduser(value)
    if not os.path.isabs(value):
        if working_dir is None:
            return None
        value = os.path.join(working_dir, value)
    return _resolved(value)


def runtime_answers(run_dir: Path) -> bool:
    """Whether a CloudXR runtime is serving the run directory: its IPC socket takes a connection.

    The same question, asked the same way, as the service's own ``is_runtime_live``, without importing the
    package: a stale service may be of another build than the one this Python finds. The socket file outlives
    its process, so only a connection tells; an unclear refusal counts as serving, since a start refused in
    error is put right more easily than a second runtime on one directory.
    """
    path = run_dir / "ipc_cloudxr"
    try:
        os.stat(path)
    except FileNotFoundError:
        return False
    except OSError:
        # A run directory this user may not look into (a service once run by another user): not known, which
        # counts as serving for the reason above.
        return True
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        try:
            probe.connect(str(path))
        except (ConnectionRefusedError, FileNotFoundError):
            return False
        except OSError:
            return True
    return True


#: The version of the service's status file this tool reads.
STATUS_SCHEMA = 1


def written_status(run_dir: Path) -> dict | None:
    """The mapping in the service's status file (``oob_status.json``), of whatever version; None when there is
    no file, or none that holds a mapping."""
    try:
        status = json.loads((run_dir / "oob_status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        # Unreadable, not JSON, or nested past what the parser follows: nothing this tool can read.
        return None
    return status if isinstance(status, dict) else None


def status_file(run_dir: Path) -> dict | None:
    """What the service last wrote about its headset (``oob_status.json``); None when it wrote nothing this
    tool can read. A service started without its headset setup writes none."""
    status = written_status(run_dir)
    return status if status is not None and status.get("schemaVersion") == STATUS_SCHEMA else None


def _worker_run_dir(pid: int, proc_root: Path) -> Path | None:
    """The run directory a runtime worker serves, from its own environment; None where the system does not
    tell (no ``/proc``, or a process whose environment this user may not read)."""
    try:
        environment = (proc_root / str(pid) / "environ").read_bytes()
    except OSError:
        return None
    for entry in environment.split(b"\0"):
        name, _, value = entry.partition(b"=")
        if name == b"NV_CXR_RUNTIME_DIR" and value:
            return _resolved(os.fsdecode(value))
    return None


def cloudxr_ports(environ: Mapping[str, str]) -> list[start_system.NeededPort]:
    """The ports of this PC a CloudXR service listens on, as the service reads them from the environment.

    The first is the one a headset connects to; the service binds it whatever its options. The other two are
    used with the headset on its USB cable.
    """

    def number(name: str, default: int) -> int:
        """A port from the environment, or its default where the setting is absent or not a port."""
        text = environ.get(name, "").strip()
        return int(text) if text.isascii() and text.isdigit() and 1 <= int(text) <= 65535 else default

    whose = "the CloudXR service's"
    return [
        start_system.NeededPort(number("PROXY_PORT", 48322), "tcp", whose, "PROXY_PORT in the environment", ""),
        start_system.NeededPort(number("USB_BACKEND_PORT", 49100), "tcp", whose, None, ""),
        start_system.NeededPort(number("USB_TURN_PORT", 3478), "tcp", whose, None, ""),
    ]


@dataclass
class Session:
    """What is there of a CloudXR service for one install directory."""

    install_dir: Path
    #: Service processes of this user that serve the install directory.
    services: list[Process] = field(default_factory=list)
    #: Runtime workers of this user tied to the install directory.
    workers: list[Process] = field(default_factory=list)
    #: Processes of this user that a service or a worker started and that are still in its process group.
    helpers: list[Process] = field(default_factory=list)
    #: Processes of the service that a stop leaves running, each with the reason.
    spared: list[tuple[Process, str]] = field(default_factory=list)
    #: CloudXR processes that are not this session's to stop, each with the reason.
    others: list[tuple[Process, str]] = field(default_factory=list)
    #: Whether a runtime answers on the install directory's socket.
    serving: bool = False

    @property
    def run_dir(self) -> Path:
        """Where the service keeps its socket, its pid file and its status."""
        return self.install_dir / "run"

    @property
    def service_log(self) -> Path:
        """Where a detached service's output goes."""
        return self.install_dir / "logs" / "service.log"

    @property
    def processes(self) -> list[Process]:
        """Every process a stop would signal."""
        return [*self.services, *self.workers, *self.helpers]


def find_session(
    install_dir: Path, table: Sequence[Process] | None = None, proc_root: Path = Path("/proc")
) -> Session:
    """Look for the CloudXR service of ``install_dir``: its processes in the process table, and whether its
    runtime answers. Reads only."""
    table = process_table(proc_root) if table is None else table
    session = Session(install_dir, serving=runtime_answers(install_dir / "run"))
    me = os.getuid()
    # First the services, since a worker is placed by the service that started it.
    elsewhere: set[int] = set()
    for process in table:
        arguments = service_arguments(process.argv)
        if arguments is None:
            continue
        served = install_dir_of(arguments, _working_dir(process.pid, proc_root))
        if process.uid != me:
            session.others.append((process, "a CloudXR service of another user"))
        elif served is None:
            # Not counted with the services of other directories either: its worker stays unplaced.
            session.others.append(
                (process, "a CloudXR service whose install directory is given relative to a place not known")
            )
        elif served != install_dir:
            elsewhere.add(process.pid)
            session.others.append(
                (process, f"a CloudXR service of another install directory ({INSTALL_DIR_OPTION} {served})")
            )
        else:
            session.services.append(process)
    ours = {process.pid for process in session.services}
    status = status_file(session.run_dir) or {}
    for process in table:
        if not is_runtime_worker(process.argv) or process.ppid in elsewhere:
            continue
        if process.uid != me:
            session.others.append((process, "a CloudXR runtime of another user"))
        elif (
            process.ppid in ours
            # A worker left without its service: the service's status file, or the worker's own environment,
            # says which directory it serves.
            or status.get("runtimePid") == process.pid
            or _worker_run_dir(process.pid, proc_root) == session.run_dir
        ):
            session.workers.append(process)
        else:
            session.others.append((process, "a CloudXR runtime whose install directory is not known"))
    # A stop asked for from under the service must not end the shell it was typed in, nor itself.
    own = _own_chain(table)
    for found in (session.services, session.workers):
        session.spared += [(process, _THIS_COMMAND) for process in found if process.pid in own]
        found[:] = [process for process in found if process.pid not in own]
    session.helpers, spared = _started_by(session.services + session.workers, table, me)
    session.spared += spared
    return session


def _own_chain(table: Sequence[Process]) -> set[int]:
    """This process and every process it runs under, which this tool never lists as its own to stop."""
    parents = {process.pid: process.ppid for process in table}
    chain = {os.getpid()}
    # The parent as the system tells it, where the table does not hold this process.
    above = parents.get(os.getpid(), os.getppid())
    while above > 1 and above not in chain:
        chain.add(above)
        above = parents.get(above, 0)
    return chain


def _started_by(
    parents: Sequence[Process], table: Sequence[Process], uid: int
) -> tuple[list[Process], list[tuple[Process, str]]]:
    """The processes of ``uid`` that ``parents`` started, directly or through one another, parents left out:
    first the helpers, then the ones that are left running, each with the reason.

    A helper is still in a process group of one of ``parents``. A process that leads or joined another group
    detached itself to outlive its starter (a device server); it and what it started are left running. So are
    this tool, what it runs under, and what those started.
    """
    own = _own_chain(table)
    groups = {process.pgid for process in parents}
    known = {process.pid for process in parents}
    helpers: list[Process] = []
    spared: dict[int, tuple[Process, str]] = {}
    grew = True
    while grew:
        grew = False
        for process in table:
            if process.pid in known or process.pid in spared or process.ppid not in known or process.uid != uid:
                continue
            if process.pid in own:
                # Not reached while a service this tool runs under is itself spared; kept so that no change
                # there can make this tool, or the shell it was typed in, a helper.
                spared[process.pid] = (process, _THIS_COMMAND)
            elif process.pgid not in groups:
                spared[process.pid] = (process, _A_DAEMON)
            else:
                # Only a helper is looked under: what a spared process started is not the service's to lose.
                known.add(process.pid)
                helpers.append(process)
                grew = True
    return helpers, list(spared.values())


def detached_pid(session: Session) -> int | None:
    """The service the service's own pid file names, when it is one of the processes found; None for a service
    run in a terminal and for a pid file left by a process that is gone."""
    try:
        pid = int((session.run_dir / "service.pid").read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    return pid if any(process.pid == pid for process in session.services) else None


def started_at(pid: int) -> str:
    """When a process was started, as ``ps`` says it; empty where it does not."""
    return start_system._said(["ps", "-o", "lstart=", "-p", str(pid)]).strip()


#: What to do at the headset in a state the service can stay in for as long as nobody acts, by state. The
#: service never gives up in these states and nothing here restarts it: each ends by itself once the headset
#: is as the sentence says.
BROWSER_HINT = (
    "Put the headset on and bring its browser with the CloudXR page to the front (leave any other "
    "application); it connects by itself. If it stays like this, run restart."
)
HEADSET_HINTS = {
    "VERIFYING_EXISTING_BROWSER": BROWSER_HINT,
    "VERIFYING_BROWSER": BROWSER_HINT,
    "AUTOMATING_BROWSER": BROWSER_HINT,
    "WAITING_FOR_AWAKE": "Put the headset on, or wake it: it is asleep.",
    "WAITING_FOR_ADB": "Connect the headset's USB cable, unlock the headset and accept its USB debugging prompt.",
}
#: Said while a service started with its headset setup has not written its first status: it deletes the
#: status of the run before at its start and writes its own once the runtime is up.
HEADSET_NOT_YET = "not reported yet (the service is still setting up the headset; ask again in a few seconds)"
HEADSET_NOT_TOLD = "not reported (the service tells it only when started with --setup-oob)"
#: Said of a service that holds its headset setup back until a program asks it to connect: it writes no status
#: before that, however long that is.
HEADSET_DEFERRED = (
    "not reported (the service was started with --defer-oob-connect: it sets up the headset, and tells of it, "
    "only once it is asked to connect)"
)
#: Said of a status this service wrote in a form this tool does not read; asking again changes nothing.
HEADSET_OTHER_VERSION = (
    f"not readable (the service wrote its status as version {{version}}; this tool reads version {STATUS_SCHEMA})"
)


def _time(value: object) -> float | None:
    """A wall-clock time of the status file as a number of seconds, or None for anything that is none: no
    number, a bool, not finite, or an integer too large to be a time at all."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        seconds = float(value)
    except OverflowError:
        return None
    return seconds if math.isfinite(seconds) else None


def _lasted(sinces: Sequence[object], now: float) -> str:
    """How long ago the latest of ``sinces`` was, as " for 14 min"; empty when none of them is a time, or the
    latest is not in the past."""
    times = [seconds for seconds in map(_time, sinces) if seconds is not None]
    if not times:
        return ""
    seconds = now - max(times)
    if seconds < 1:
        return ""
    if seconds < 60:
        return f" for {int(seconds)} s"
    if seconds < 7200:
        return f" for {int(seconds // 60)} min"
    return f" for {int(seconds // 3600)} h"


def _no_status_line(session: Session) -> str:
    """What to say of the headset when this session's service has written no status this tool can read: what
    is known of why, and never that asking again helps where it does not."""
    ours = {process.pid for process in session.services}
    written = written_status(session.run_dir)
    if written is not None and written.get("writerPid") in ours and written.get("schemaVersion") != STATUS_SCHEMA:
        return HEADSET_OTHER_VERSION.format(version=str(written.get("schemaVersion"))[:20])
    options = [service_arguments(process.argv) or () for process in session.services]
    if not any("--setup-oob" in said for said in options):
        return HEADSET_NOT_TOLD
    # Every service that sets the headset up holds it back: nothing will be written until it is asked.
    if all("--defer-oob-connect" in said for said in options if "--setup-oob" in said):
        return HEADSET_DEFERRED
    return HEADSET_NOT_YET


def headset_line(session: Session, now: float | None = None) -> str:
    """What the service says of its headset, from its status file; the file of a service that is gone says
    nothing about this one. Where the service waits for something done at the headset, what that is, and for
    how long it has not streamed: since the later of the last time it streamed (``lastStreamAt``) and the
    time the headset's situation last changed (``episodeStartedAt``, which the service sets anew on a failure
    but not when a stream simply stops, so alone it would count the time spent streaming too)."""
    status = status_file(session.run_dir)
    if status is None or status.get("writerPid") not in {process.pid for process in session.services}:
        return _no_status_line(session)
    state = str(status.get("state", "unknown"))[:40]
    if status.get("streaming") is True:
        return f"connected and streaming ({state})"
    reason = str(status.get("reason", "")).strip()[:120]
    lasted = _lasted(
        (status.get("episodeStartedAt"), status.get("lastStreamAt")), time.time() if now is None else now
    )
    hint = HEADSET_HINTS.get(state)
    return f"not streaming{lasted} ({state}{': ' + reason if reason else ''}){'. ' + hint if hint else ''}"


def port_lines(environ: Mapping[str, str]) -> list[str]:
    """One line for each port of the service: whether it is held and, where the system tells, by which
    program."""
    lines = []
    for port in cloudxr_ports(environ):
        if start_system.port_taken(port.kind, port.number, port.host):
            holder = start_system.port_holder(port.kind, port.number)
            lines.append(f"port {port.number}: held{' by ' + holder if holder else ''}")
        else:
            lines.append(f"port {port.number}: free")
    return lines


def _said_processes(session: Session, detached: int | None) -> list[str]:
    """The processes of a session, one line each, as ``status`` and ``stop`` list them."""
    lines = []
    for process in session.services:
        how = "detached" if process.pid == detached else "started in a terminal or by another program"
        since = started_at(process.pid)
        lines.append(f"  service  {process.said()}  ({how}{', since ' + since if since else ''})")
    lines += [f"  runtime  {process.said()}" for process in session.workers]
    lines += [f"  helper   {process.said()}" for process in session.helpers]
    return lines


def _said_others(session: Session) -> list[str]:
    """The processes this tool leaves alone, with why: CloudXR processes that are not this session's, and
    processes of this session's service that a stop leaves running."""
    return [f"  left running: {why}: {process.said()}" for process, why in session.spared] + [
        f"  not touched: {why}: {process.said()}" for process, why in session.others
    ]


def show_status(session: Session, environ: Mapping[str, str]) -> int:
    """Print what is there of the service and return 0 when its runtime is serving, 3 when not."""
    stop_it = f"`uv run python {_THIS_TOOL} stop`"
    if session.serving and session.processes:
        print(f"CloudXR service: running, serving {session.install_dir}")
    elif session.serving:
        # A runtime that another user or another program runs: nothing here is this tool's to signal.
        print(
            f"CloudXR service: a runtime is serving {session.install_dir}, but no service process of this user "
            "was identified (it runs under another user, or inside another program); this tool cannot stop it"
        )
    elif session.services:
        print(
            f"CloudXR service: NOT serving {session.install_dir}; a service process is there whose runtime does "
            f"not answer (still starting, or stuck). {stop_it} ends it."
        )
    elif session.processes:
        print(
            f"CloudXR service: NOT serving {session.install_dir}; processes of an earlier run are left behind. "
            f"{stop_it} ends them."
        )
    else:
        print(f"CloudXR service: not running ({session.install_dir})")
    for line in _said_processes(session, detached_pid(session)):
        print(line)
    for line in _said_others(session):
        print(line)
    for line in port_lines(environ):
        print(f"  {line}")
    if session.services:
        print(f"  headset: {headset_line(session)}")
    # Asked without raising where the directory may not be looked into.
    if os.path.isfile(session.service_log):
        print(f"  log of a detached service: {session.service_log}")
    return 0 if session.serving else EXIT_NOT_RUNNING


def default_install_dir() -> Path:
    """The install directory a service serves when it is given none, which is the one CaptureServer attaches
    to."""
    return _resolved(DEFAULT_INSTALL_DIR)


def launch_lines(session: Session) -> list[str]:
    """What the example's launcher says of the CloudXR service before it starts real capture: whether one is
    there, and the command of this tool that stops, replaces or starts it."""
    tool = f"uv run python {_THIS_TOOL}"
    if session.serving:
        pids = ", ".join(f"pid {process.pid}" for process in session.services) or "no process of this user"
        return [
            f"CloudXR service: already running ({pids}); CaptureServer attaches to it. "
            f"`{tool} status` shows it, `{tool} stop` stops it, `{tool} restart` replaces it."
        ]
    if session.processes:
        pids = ", ".join(f"pid {process.pid}" for process in session.processes)
        return [
            f"CloudXR service: NOT serving, and processes of an earlier run are left behind ({pids}). "
            f"Tracking will not start; `{tool} restart` replaces them."
        ]
    return [f"CloudXR service: not running. Tracking will not start without it; `{tool} start` starts it."]


def _still_there(processes: Sequence[Process]) -> list[Process]:
    """The ones of ``processes`` that still run. A number alone does not tell: the system gives the number of
    a process that ended to a new one, and one that ended but is not collected yet keeps its number without a
    command line. The command line, the user and the process group have to be the same (the group, unlike the
    parent, stays when the parent ends)."""
    now = {process.pid: (process.argv, process.uid, process.pgid) for process in process_table()}
    return [one for one in processes if now.get(one.pid) == (one.argv, one.uid, one.pgid)]


def _signal(process: Process, sig: int) -> str | None:
    """Send ``sig`` to one process, once it is seen to be the same process still; returns why it could not be
    sent, None when it was or when the process is gone."""
    if process.pid <= 1 or process.pid == os.getpid():
        # Whatever a table said: 0 and -1 are whole groups of processes to the system, 1 is the system's own
        # first process, and this tool does not end itself.
        return "not a process this tool signals"
    if not _still_there([process]):
        return None
    try:
        os.kill(process.pid, sig)
    except ProcessLookupError:
        return None
    except PermissionError as error:
        return str(error)
    return None


def _wait_gone(processes: Sequence[Process], timeout_s: float) -> list[Process]:
    """Wait until none of ``processes`` runs or the time is up; returns the ones still there."""
    deadline = time.monotonic() + timeout_s
    while True:
        left = _still_there(processes)
        if not left or time.monotonic() >= deadline:
            return left
        time.sleep(0.2)


def _confirmed(yes: bool, count: int) -> bool:
    """Whether the stop may go ahead: ``--yes``, or a yes typed by the operator. Where nobody can be asked the
    answer is no, so a script that forgot ``--yes`` stops nothing."""
    if yes:
        return True
    if not sys.stdin.isatty():
        print("Nothing was stopped: this is a dry run. Pass --yes to stop them.")
        return False
    try:
        answer = input(f"Stop {'this process' if count == 1 else f'these {count} processes'}? [y/N] ")
    except EOFError:
        answer = ""
    if answer.strip().lower() in ("y", "yes"):
        return True
    print("Nothing was stopped.")
    return False


def _left_after_stop(session: Session, environ: Mapping[str, str]) -> list[str]:
    """What still stands in the way of a new service once the processes are gone: a runtime that still answers,
    or the port a headset connects to still held. Both are given the time the system takes to let go."""
    port = cloudxr_ports(environ)[0]
    deadline = time.monotonic() + start_system.KILL_WAIT_S
    while True:
        left = []
        if runtime_answers(session.run_dir):
            left.append(f"a runtime still answers in {session.run_dir}")
        if start_system.port_taken(port.kind, port.number, port.host):
            holder = start_system.port_holder(port.kind, port.number)
            left.append(f"port {port.number} is still held{' by ' + holder if holder else ''}")
        if not left or time.monotonic() >= deadline:
            return left
        time.sleep(0.2)


def stop_session(session: Session, environ: Mapping[str, str], yes: bool, wait_s: float) -> int:
    """List the processes of the session, ask, stop them and check; returns ``stop``'s exit status."""
    for line in _said_others(session):
        print(line)
    if any(why == _THIS_COMMAND for _, why in session.spared):
        # Ending the service would end the shell this was typed in, and this command before it could finish.
        print(
            "This command runs under the CloudXR service (in a shell or a program the service started), so "
            "nothing was stopped. Run it from another terminal.",
            file=sys.stderr,
        )
        return 1
    if not session.processes:
        if session.serving:
            print(
                f"A runtime is serving {session.install_dir}, but no process of this user was identified as its "
                "service: nothing was stopped. Stop it where it was started, or as the user who started it.",
                file=sys.stderr,
            )
            return 1
        print(f"No CloudXR service of this user is running for {session.install_dir}: nothing to stop.")
        return 0
    detached = detached_pid(session)
    print(f"CloudXR service of {session.install_dir}; these would be stopped:")
    for line in _said_processes(session, detached):
        print(line)
    if start_system.port_open("127.0.0.1", start_system.CAPTURE_SERVER_PORT):
        # CaptureServer only attaches to the runtime; it does not look for a new one by itself.
        print(
            f"  note: something listens on CaptureServer's port ({start_system.CAPTURE_SERVER_PORT}). A capture "
            "session open there loses its runtime, ends with an error and has to be begun again."
        )
    if not _confirmed(yes, len(session.processes)):
        return EXIT_NOT_ATTEMPTED
    return _stop_processes(session, environ, detached, wait_s)


def _stop_processes(session: Session, environ: Mapping[str, str], detached: int | None, wait_s: float) -> int:
    """Signal the processes of the session politely, kill what is left after ``wait_s``, check that nothing
    remains and say what was done."""
    refused: dict[int, str] = {}
    served = {process.pid for process in session.services}
    # The polite signal goes to the service, whose own handler ends its runtime and its helpers in order, and
    # to a worker that has no service of this session over it any more.
    asked = session.services + [worker for worker in session.workers if worker.ppid not in served]
    for process in asked:
        why = _signal(process, signal.SIGTERM)
        if why is not None:
            refused[process.pid] = why
    left = _wait_gone(session.processes, wait_s)
    killed: list[Process] = []
    if left:
        # What the survivors started since the list was made goes with them: a worker killed without its
        # children would leave them holding the GPU.
        left += [one for one in _started_by(left, process_table(), os.getuid())[0] if one not in left]
        print(f"{len(left)} still running after {wait_s:.0f} s; killing:")
        for process in left:
            print(f"  {process.said()}")
            why = _signal(process, signal.SIGKILL)
            if why is not None:
                refused[process.pid] = why
            else:
                killed.append(process)
        left = _wait_gone(left, start_system.KILL_WAIT_S)
    for process in session.processes + [one for one in killed if one not in session.processes]:
        if process in left:
            print(f"NOT stopped: {process.said()}{': ' + refused[process.pid] if process.pid in refused else ''}")
        else:
            how = "killed (SIGKILL)" if process in killed else "asked (SIGTERM)" if process in asked else "ended"
            print(f"stopped, {how}: pid {process.pid}")
    if detached is not None and not any(process.pid == detached for process in left):
        # As the service's own stop leaves it: no pid file naming a process that is gone.
        with contextlib.suppress(OSError):
            (session.run_dir / "service.pid").unlink()
    if left:
        print(f"{len(left)} could not be stopped; see above.", file=sys.stderr)
        return 1
    remaining = _left_after_stop(session, environ)
    if remaining:
        print(f"The processes are gone, but {'; '.join(remaining)}.", file=sys.stderr)
        return 1
    print("The CloudXR service is stopped: its runtime no longer answers and the headset's port is free.")
    return 0


def _log_tail(log: Path, lines: int = 15) -> list[str]:
    """The last lines of a log, for a start that failed; nothing where it cannot be read."""
    try:
        return log.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
    except OSError:
        return []


def start_environment(environ: Mapping[str, str]) -> dict[str, str]:
    """The environment the service is started in: this one, with the built package of ``ISAAC_ROOT`` first on
    the Python path where there is one, so that the service comes from the checkout CaptureServer uses and not
    from some other installed copy."""
    child = dict(environ)
    root = environ.get("ISAAC_ROOT", "").strip()
    built = Path(root).expanduser() / BUILD_SUBDIR if root else None
    if built is not None and (built / "isaaccapture" / "__init__.py").is_file():
        child["PYTHONPATH"] = os.pathsep.join(filter(None, [str(built), environ.get("PYTHONPATH", "")]))
    return child


def start_command(install_dir: str | None, extra: Sequence[str]) -> list[str]:
    """The service's own entry point with its own options: the station's documented ones, or exactly what was
    given after ``--``."""
    place = [INSTALL_DIR_OPTION, install_dir] if install_dir is not None else []
    return [sys.executable, "-m", ENTRY_POINT, "start", *place, *(extra or STATION_OPTIONS)]


def start_session(
    session: Session, environ: Mapping[str, str], install_dir: str | None, extra: Sequence[str], timeout_s: float
) -> int:
    """Start the service through its entry point and wait, at most ``timeout_s``, for it to say it is ready;
    returns ``start``'s exit status."""
    restart = f"`uv run python {_THIS_TOOL} restart`"
    if session.serving or session.processes:
        what = "is already running" if session.serving else "has processes of an earlier run left"
        print(
            f"A CloudXR service {what} for {session.install_dir}: not started. Use {restart} to replace it, or "
            f"`uv run python {_THIS_TOOL} status` to see it.",
            file=sys.stderr,
        )
        return 1
    try:
        # Only the port a headset connects to: the service binds it whatever its options.
        start_system.refuse_taken_ports(cloudxr_ports(environ)[:1])
    except start_system.StartupError as error:
        print(f"Not started: {error}", file=sys.stderr)
        return 1
    child_environment = start_environment(environ)
    importable = "import importlib.util, sys; sys.exit(importlib.util.find_spec('isaaccapture') is None)"
    if subprocess.run([sys.executable, "-c", importable], env=child_environment, check=False).returncode != 0:
        print(
            "Not started: this Python does not find the isaaccapture package. Set ISAAC_ROOT to the built "
            f"checkout (the package is looked for in $ISAAC_ROOT/{BUILD_SUBDIR}), or put it on PYTHONPATH.",
            file=sys.stderr,
        )
        return 1
    command = start_command(install_dir, extra)
    print(f"starting: {' '.join(command[1:])}")
    print(f"log: {session.service_log}")
    # The entry point detaches the service, sends its output to the log and waits for the runtime itself; its
    # own lines, which say how to connect, go to this terminal.
    starter = subprocess.Popen(command, stdin=subprocess.DEVNULL, env=child_environment)  # noqa: S603
    try:
        status = starter.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        # Only the entry point's waiting command is ended here; a service it detached is not this one's child.
        starter.kill()
        starter.wait()
        print(
            f"The service's start did not finish within {timeout_s:.0f} s and was given up on. A service it "
            f"detached may still be starting or stuck: `uv run python {_THIS_TOOL} status` shows it, "
            f"{restart} replaces it. Its log is {session.service_log}.",
            file=sys.stderr,
        )
        return 1
    found = find_session(session.install_dir)
    if status != 0 or not found.serving:
        print(
            f"The CloudXR service did not come up (its start exited with {status}). "
            f"The last lines of {session.service_log}:",
            file=sys.stderr,
        )
        for line in _log_tail(session.service_log):
            print(f"  {line}", file=sys.stderr)
        return 1
    print(f"CloudXR service is ready, serving {found.install_dir}:")
    for line in _said_processes(found, detached_pid(found)):
        print(line)
    print(
        "To connect: put the headset on. Started with --setup-oob, the service opens its page on the headset "
        "over the USB cable and connects by itself; otherwise open the web client address printed above in the "
        f"headset's browser. `uv run python {_THIS_TOOL} status` says when the headset is streaming, "
        f"`uv run python {_THIS_TOOL} stop` ends the service."
    )
    print(
        "If the headset shows another application, it does not connect: bring its browser with the CloudXR "
        "page to the front. The service waits for that as long as it takes, and status says what it waits for."
    )
    return 0


def seconds(text: str) -> float:
    """A wait given on the command line, once it is a time a wait can be: a number above zero that ends.
    Anything else would make a wait that never ends, or one that never reaches the kill."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError(f"needs a number of seconds above 0, got {text!r}")
    return value


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    """Read the command line; what follows a bare ``--`` is kept apart, for the service's own entry point."""
    argv = list(argv)
    extra: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1 :]
    parser = argparse.ArgumentParser(
        description="Show, start and stop the CloudXR service a recording station's headset connects to.",
        epilog="Exit status: status 0 serving, 3 not; stop 0 nothing left, 1 something could not be stopped, "
        "4 nothing attempted; start and restart 0 ready, 1 not.",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def command(name: str, summary: str, description: str) -> argparse.ArgumentParser:
        """One subcommand, with the option every one of them takes."""
        sub = commands.add_parser(name, help=summary, description=description)
        sub.add_argument(
            INSTALL_DIR_OPTION,
            default=None,
            metavar="PATH",
            help=f"the CloudXR install directory the service serves (default: {DEFAULT_INSTALL_DIR}); only "
            "a service of this directory is shown as this one, started or stopped",
        )
        return sub

    def stopping(sub: argparse.ArgumentParser) -> None:
        """The options of a command that stops processes."""
        sub.add_argument(
            "--yes",
            action="store_true",
            help="stop without asking; without it the processes are listed and, in a terminal, you are asked "
            "(anywhere else nothing is stopped)",
        )
        sub.add_argument(
            "--wait",
            type=seconds,
            default=STOP_WAIT_S,
            metavar="SECONDS",
            help="how long the processes are given to end by themselves before they are killed "
            f"(default: {STOP_WAIT_S:.0f})",
        )

    def starting(sub: argparse.ArgumentParser) -> None:
        """The options of a command that starts the service."""
        sub.add_argument(
            "--timeout",
            type=seconds,
            default=START_TIMEOUT_S,
            metavar="SECONDS",
            help=f"how long the service is given to become ready (default: {START_TIMEOUT_S:.0f})",
        )

    documented = " ".join(STATION_OPTIONS)
    passed = (
        f"The service is started by its own entry point, `python -m {ENTRY_POINT} start {documented}`: the "
        "headset set up over its USB cable. Anything after a bare `--` replaces those options and is passed "
        f"to the entry point as it is, for example `start -- --accept-eula {documented}` the first time, or "
        "`start -- --setup-oob` for a headset on Wi-Fi."
    )
    command(
        "status",
        "say whether a CloudXR service is running, and show its processes and ports",
        "Say whether a CloudXR service is running: its processes and since when, the ports it holds, what it "
        "says of the headset and where its log is. Changes nothing. Exit status 0 when a runtime is serving, "
        "3 when not (processes an earlier run left behind are then listed).",
    )
    starting(
        command(
            "start",
            "start the CloudXR service in the background and wait until it is ready",
            "Start the CloudXR service detached from this terminal, with its output in a log file, and wait "
            f"until it is ready. Refuses when one is already running. {passed}",
        )
    )
    stopping(
        command(
            "stop",
            "stop the CloudXR service of this user, also one left by an earlier run",
            "Stop the CloudXR service of this user: list its processes, ask (or --yes), signal them to end, "
            "kill the ones that do not, then check that they are gone and the headset's port is free. Only "
            "processes identified as the service, its runtime and what those started are signalled; another "
            "user's are listed and left alone. Exit status 0 when nothing is left, 1 when something could not "
            "be stopped, 4 when nothing was attempted.",
        )
    )
    both = command(
        "restart",
        "stop the CloudXR service, then start it again",
        f"Stop the CloudXR service as `stop` does, then start it as `start` does. {passed}",
    )
    stopping(both)
    starting(both)
    args = parser.parse_args(argv)
    if extra and args.command not in ("start", "restart"):
        parser.error(f"{args.command} takes nothing after `--`")
    if any(arg.startswith("--cloudxr-i") for arg in extra):
        # The service would serve a directory this command is not looking at, and would report on another.
        parser.error(f"give {INSTALL_DIR_OPTION} before `--`, so that this command looks at the same directory")
    args.extra = extra
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command and return its exit status."""
    args = parse_args(sys.argv[1:] if argv is None else argv)
    environ = os.environ
    install_dir = _resolved(args.cloudxr_install_dir or DEFAULT_INSTALL_DIR)
    session = find_session(install_dir)
    if args.command == "status":
        return show_status(session, environ)
    if args.command in ("stop", "restart"):
        status = stop_session(session, environ, args.yes, args.wait)
        if args.command == "stop" or status != 0:
            return status
        # Looked for again: the start below refuses whatever the stop left.
        session = find_session(install_dir)
    return start_session(session, environ, args.cloudxr_install_dir, args.extra, args.timeout)


if __name__ == "__main__":
    sys.exit(main())
