#!/usr/bin/env python

# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Measure how far each camera's frame times lag what the camera saw, from a take of a time code.

``display`` serves a page that shows this computer's recording clock as a time code. ``measure`` reads a take in
which the cameras filmed that page, and says for each camera named how far its frames' recorded times lag the
code they show; with ``--install`` the figures go into the station's calibration directory, where every later
session copies them and the time aligner places the wrist cameras against the head camera with them. The take
is only read. See CALIBRATION_TOOLS.md, "Camera latency".

Usage, from this example's ``egocap`` directory::

    uv run python recording/tools/measure_camera_latency.py display [--host 127.0.0.1] [--port 8791] [--verbose]

    uv run python recording/tools/measure_camera_latency.py measure EPISODE_DIR --camera ROLE=NAME \
        [--camera ROLE=NAME ...] [--display-lag-ms MS] [--calibration-dir DIR] [--install --operator NAME] \
        [--verbose]

``measure`` exits 0 when every camera named was measured (and, with ``--install``, installed) and 1 otherwise;
an argument error exits 2. ``display`` runs until it is interrupted.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from egocap.calibration import camera_latency, station_store, timecode_display
from egocap.calibration.board import CalibrationError
from egocap.calibration.camera_latency import HEAD_ROLE, ROLE_WORDS, Measurement
from egocap.calibration.files import CAMERA_LATENCY
from egocap.calibration.rectification_files import take_sessions
from egocap.calibration.session_camera_roles import recorded_roles
from egocap.calibration.take import CalibrationTake
from egocap.core.data_root import calibration_dir

logger = logging.getLogger("isaaccapture.egocap.measure_camera_latency")

#: The logger this tool and the calibration library both log under, which ``--verbose`` shows.
_LOG_ROOT = "isaaccapture.egocap"
#: The subcommands.
_DISPLAY, _MEASURE = "display", "measure"
#: Where the page is served unless told otherwise: this computer alone, since the code must be shown by the
#: computer whose clock stamps the frames.
_HOST, _PORT = "127.0.0.1", 8791
#: The largest port there is.
_MAX_PORT = 65535
#: The largest display lag taken, in milliseconds: a display and its browser lag by tens of milliseconds.
_MAX_DISPLAY_LAG_MS = 500.0


def _role_camera(text: str) -> tuple[str, str]:
    """A ``ROLE=NAME`` argument as the role and the camera's name in the take."""
    role, _, camera = text.partition("=")
    if role not in ROLE_WORDS or not camera:
        raise argparse.ArgumentTypeError(f"expected ROLE=NAME with ROLE one of {', '.join(ROLE_WORDS)}")
    return role, camera


def _port(text: str) -> int:
    """A port to serve at; zero asks for any free one."""
    try:
        value = int(text)
    except ValueError:
        value = -1
    # Refused here in a line: a socket asked for a port out of range raises past the one error it is told by.
    if not 0 <= value <= _MAX_PORT:
        raise argparse.ArgumentTypeError(f"expected a port from 0 to {_MAX_PORT}")
    return value


def _display_lag(text: str) -> float:
    """A display lag in milliseconds, as seconds."""
    try:
        value = float(text)
    except ValueError:
        value = float("nan")
    # The comparison also refuses NaN and the infinities.
    if not 0.0 <= value <= _MAX_DISPLAY_LAG_MS:
        raise argparse.ArgumentTypeError(f"expected milliseconds from 0 to {_MAX_DISPLAY_LAG_MS:.0f}")
    return value / 1000.0


def _add_parsers(commands: Any) -> None:
    """The two subcommands and their arguments."""
    display = commands.add_parser(_DISPLAY, help="serve the page that shows the time code")
    display.add_argument(
        "--host",
        default=_HOST,
        help=f"the address to serve at (default: {_HOST}). Any other address hands this computer's clock, with "
        "no login, to whoever reaches it on the network",
    )
    display.add_argument("--port", type=_port, default=_PORT, help=f"the port to serve at (default: {_PORT})")
    display.set_defaults(run=_display)
    measure = commands.add_parser(_MEASURE, help="measure cameras' latency from a take of the time code")
    measure.add_argument(
        "episode", type=Path, metavar="EPISODE_DIR", help="the recorded take, read and never written"
    )
    measure.add_argument(
        "--camera",
        action="append",
        required=True,
        type=_role_camera,
        metavar="ROLE=NAME",
        help="a camera to measure: the station role it fills and its name in the take; repeat for each camera",
    )
    measure.add_argument(
        "--display-lag-ms",
        type=_display_lag,
        metavar="MS",
        help="the display's own lag, when it is known: taken off the latency reported for each camera. Without "
        "it the figures hold that lag; the differences between cameras, which the aligner uses, never do",
    )
    measure.add_argument(
        "--calibration-dir",
        type=Path,
        metavar="DIR",
        help="the station's calibration directory, for --install (default: $EGOCAP_CALIBRATION_DIR, or "
        "<data root>/calibration)",
    )
    measure.add_argument("--install", action="store_true", help="install the figures measured")
    measure.add_argument("--operator", metavar="NAME", help="who installs, for the station's calibration log")
    measure.set_defaults(run=_measure)
    for parser in (display, measure):
        parser.add_argument("--verbose", action="store_true", help="show the log on stderr")
        parser.set_defaults(parser=parser)


def _display(args: argparse.Namespace) -> int:
    """Run the ``display`` subcommand until it is interrupted; returns the exit status."""
    try:
        server = timecode_display.serve(args.host, args.port)
    except OSError as failure:
        print(f"the page could not be served at {args.host} port {args.port}: {failure.strerror}", file=sys.stderr)
        return 1
    host, port = server.server_address[:2]
    print(f"Showing the time code at http://{host}:{port}/ until interrupted (Ctrl-C).")
    # Flushed: the command then runs until interrupted, and output sent to a file or a pipe would hold the
    # address back until it ends.
    print(
        "Open it in a browser on this computer, full screen, and film it with each camera in one take.", flush=True
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        # The way this command is meant to end.
        pass
    finally:
        server.server_close()
    return 0


def _in_session(directory: Path, episode: Path) -> bool:
    """Whether ``directory`` is the take's recorded session or lies in it, links resolved."""
    target = directory.resolve()
    return any(session.resolve() in (target, *target.parents) for session in take_sessions(episode))


def _print_measured(role: str, camera: str, measured: Measurement) -> None:
    """One camera's figure, in lines an operator reads."""
    print(
        f"{ROLE_WORDS[role]} ({camera}): frames are stamped {measured.measured_s * 1000:.1f} ms after the time "
        f"code they show, uncertain by about {measured.uncertainty_s * 1000:.1f} ms ({measured.readings} "
        f"readings of {measured.pictures} pictures, covering {measured.spread_s / measured.refresh_s:.0%} of the "
        f"{1.0 / measured.refresh_s:.0f} Hz display's refresh)"
    )
    if measured.display_lag_s is None:
        print("  that figure holds the display's own lag: the camera's latency is no more than it")
    else:
        print(
            f"  camera latency {measured.latency_s * 1000:.1f} ms, with the display's "
            f"{measured.display_lag_s * 1000:.1f} ms taken off"
        )
    if measured.row_note is not None:
        print(f"  note: {measured.row_note}")


def _print_differences(measured: dict[str, tuple[str, Measurement]]) -> None:
    """How each wrist camera stands against the head camera, which is what the aligner takes; or that it
    takes nothing without the head camera."""
    wrists = [role for role in measured if role != HEAD_ROLE]
    if HEAD_ROLE not in measured:
        if wrists:
            print(
                "The head camera was not measured in this run, so the time aligner does not use these figures: "
                "it places a camera against the head camera measured on the same display. Film the code with "
                "the head camera in the same take."
            )
        return
    head = measured[HEAD_ROLE][1]
    for role in wrists:
        camera, figure = measured[role]
        difference = (figure.measured_s - head.measured_s) * 1000
        print(f"{ROLE_WORDS[role]} ({camera}) stamps its frames {difference:+.1f} ms later than the head camera")


def _role_problem(episode: Path, named: list[tuple[str, str]]) -> str | None:
    """Why the roles named do not fit the take: its session's own record of the camera roles gives a role
    named to another camera, or a camera named to another role. None when the record says nothing against
    them, which a session that carries no record never does."""
    then = recorded_roles(episode)
    for role, camera in named:
        held = then.get(role)
        if held is not None and held != camera:
            return (
                f"the take's session recorded {held!r} as its {ROLE_WORDS[role]}, and --camera names {camera!r} "
                "in that role; name each camera with the role it filled in the take"
            )
        elsewhere = next((other for other, holder in then.items() if holder == camera and other != role), None)
        if elsewhere is not None:
            return (
                f"the take's session recorded {camera!r} as its {ROLE_WORDS[elsewhere]}, and --camera names it "
                f"as the {ROLE_WORDS[role]}; name each camera with the role it filled in the take"
            )
    return None


#: Why the time aligner does not use an installed wrist entry, and what to do, by the library's reason.
_UNUSED = {
    camera_latency.NOT_OF_ONE_RUN: (
        "and the head camera's are not of one run. Film the code with both cameras in one take and install again."
    ),
    camera_latency.NO_HEAD_FIGURE: (
        "has no figure for the head camera to stand against: the file holds none, or one outside the limits a "
        "figure is installed under. Film the code with the head camera and this one in one take and install "
        "again."
    ),
    camera_latency.OUT_OF_LIMITS: (
        "is outside the limits a figure is installed under, as an entry edited by hand is. Film the code with "
        "that camera and the head camera in one take and install again."
    ),
}


def _print_unused(directory: Path) -> None:
    """Which entries of the installed file the time aligner does not use as the file now stands, and why: a
    partial install leaves a wrist camera's figure beside a head camera's of another run, or beside none."""
    record = camera_latency.session_record(directory) or {}
    for role, reason in camera_latency.unused_roles(record).items():
        print(
            f"Not used: the {ROLE_WORDS[role]}'s figure in {CAMERA_LATENCY} {_UNUSED[reason]} Until then the time "
            "aligner does not offset that camera: it gets what the head camera gets, as if it had no figure."
        )


def _measure(args: argparse.Namespace) -> int:
    """Run the ``measure`` subcommand; returns the exit status."""
    roles = [role for role, _ in args.camera]
    cameras = [camera for _, camera in args.camera]
    # One figure per role and per camera: a second naming of either would overwrite the first without a word.
    if len(set(roles)) != len(roles) or len(set(cameras)) != len(cameras):
        args.parser.error("--camera names each role and each camera once")
    operator = station_store.operator_name(args.operator)
    if args.install and operator is None:
        args.parser.error(
            "--install needs --operator NAME: a name that is not blank, has no control character and is at "
            f"most {station_store.MAX_OPERATOR_LENGTH} characters long"
        )
    directory = args.calibration_dir or calibration_dir()
    try:
        take = CalibrationTake(args.episode)
    except CalibrationError as refused:
        print(f"Not measured: {refused}", file=sys.stderr)
        return 1
    # An install replaces a file by name: in the take's session that would be the copy frozen with the take.
    if args.install and _in_session(directory, args.episode):
        print(
            "Not measured: --install would write into the recorded session the take lies in; name the station's "
            "calibration directory with --calibration-dir",
            file=sys.stderr,
        )
        return 1
    # Asked of the take before the station: roles swapped on the command line would otherwise pass wherever no
    # lens file is stamped for a camera.
    swapped = _role_problem(args.episode, args.camera)
    if swapped is not None:
        print(f"Not measured: {swapped}", file=sys.stderr)
        return 1
    measured: dict[str, tuple[str, Measurement]] = {}
    for role, camera in args.camera:

        def progress(done: int, total: int, camera: str = camera) -> None:
            """A line on stderr at each tenth of a camera's frames."""
            if done == total or done * 10 // total != (done - 1) * 10 // total:
                print(f"{camera}: {done} of {total} frames", file=sys.stderr)

        try:
            figure = camera_latency.measure_take(
                take, camera, display_lag_s=args.display_lag_ms, progress=progress
            )
        except CalibrationError as refused:
            # The measurement's refusal with what to change, or the take's own words: a camera it does not
            # hold, a video that ends early.
            print(f"Not measured: {ROLE_WORDS[role]} ({camera}): {refused}")
            continue
        measured[role] = (camera, figure)
        _print_measured(role, camera, figure)
    _print_differences(measured)
    whole = len(measured) == len(args.camera)
    if not args.install or not measured:
        return 0 if whole else 1
    try:
        camera_latency.install(directory, measured, operator=operator)
    except (station_store.StationStoreError, OSError) as refused:
        reason = refused.strerror if isinstance(refused, OSError) else str(refused)
        print(f"Not installed: {CAMERA_LATENCY}: {reason}")
        return 1
    print(f"Installed: {CAMERA_LATENCY} in {directory} ({', '.join(ROLE_WORDS[role] for role in measured)})")
    _print_unused(directory)
    return 0 if whole else 1


@contextlib.contextmanager
def _log_shown(verbose: bool) -> Iterator[None]:
    """Show this tool's and the library's log on stderr, down to debug records, while the body runs.

    This program imports none of the logging package the rest of the repository shares, so nothing else puts
    a handler on these loggers; without ``verbose`` nothing is changed.
    """
    if not verbose:
        yield
        return
    shown = logging.getLogger(_LOG_ROOT)
    handler, level = logging.StreamHandler(sys.stderr), shown.level
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    shown.addHandler(handler)
    shown.setLevel(logging.DEBUG)
    try:
        yield
    finally:
        # main() may be called by a program that goes on running, which gets its logging back as it was.
        shown.removeHandler(handler)
        shown.setLevel(level)


def main(argv: list[str] | None = None) -> int:
    """Run the subcommand named on the command line; returns the process exit status."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True, metavar=f"{{{_DISPLAY},{_MEASURE}}}")
    _add_parsers(commands)
    args = parser.parse_args(argv)
    with _log_shown(args.verbose):
        return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
