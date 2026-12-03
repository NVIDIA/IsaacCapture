#!/usr/bin/env python

# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Calibrate a station camera from a recorded take, write a rectified copy of a take, or build a remap table.

``camera`` and ``rectify`` only read the take, and write nothing into the recorded session the take lies in.
``camera`` runs the solve the Headset calibration tool runs and writes its review files to ``--out``; with
``--install`` the parts the grade allows are installed into the station's calibration directory. A take recorded
already corrected is treated as the page treats it: its lens is not solved, and its position is solved against
the corrected picture's camera. ``rectify``
writes the named cameras' videos again, corrected into the picture asked for, into a new directory outside the
recorded session. Each is corrected with the intrinsics frozen in the take's own session, or the station's where
the session holds none, and the report says which. ``table`` plans one camera's rectification from the station's
intrinsics and writes the remap table a camera bridge's ``rectify`` step loads, for bringing a bridge up by hand.

Where the corrected picture is much smaller than the camera's, one pass of the correction skips source pixels.
``--oversample N`` corrects into a picture N times the output size a side and box-filters it down by N, which is
what a station whose rectification plan states that oversample publishes and records. ``rectify`` without the
option uses the oversample each camera needs; ``table`` without it plans none, and says which would be needed.

``rectify`` writes H.264 at the constant quality a station records at unless ``--quality`` names another, from the
best picture and the largest file at the low end to the smallest file at the high end. A quality the encoder
cannot honour is an argument error, as is any for the encoder that has none to set, and one that is not a whole
number written in plain digits.

Whether a take's video was recorded corrected is written in its session, beside the episode. A take named
outside the session it was recorded in cannot say, and ``camera`` and ``rectify`` refuse it unless
``--video-as-received`` states that its video was recorded without rectification.

Usage, from this example's ``egocap`` directory::

    uv run python recording/tools/calibrate_station.py camera EPISODE_DIR --camera NAME \
        --role {ego,wrist_left,wrist_right} [--mode {both,intrinsic,extrinsic}] [--model {pinhole,fisheye}] \
        [--squares 14x9] [--square-mm 40] [--marker-mm 30] [--dictionary DICT_5X5_1000] \
        [--camera-latency-ms auto] [--latency-search-ms 200] [--scan-step 1] [--picks 30] [--out DIR] \
        [--calibration-dir DIR] [--install --operator NAME] [--stream-divisor D --stream-source-size WxH] \
        [--video-as-received] [--verbose]

    uv run python recording/tools/calibrate_station.py rectify EPISODE_DIR --camera ROLE=NAME \
        [--camera ROLE=NAME ...] [--out DIR] [--calibration-dir DIR] [--out-size 640x480] [--balance 0] \
        [--fov-scale 1] [--matrix FX FY CX CY] [--allow-border] [--oversample N] [--encoder NAME] \
        [--quality Q] [--video-as-received] [--verbose]

    uv run python recording/tools/calibrate_station.py table --role {ego,wrist_left,wrist_right} \
        --source-size WxH --out FILE [--out-size WxH] [--balance 0] [--fov-scale 1] \
        [--matrix FX FY CX CY] [--allow-border] [--oversample N] [--calibration-divisor D] \
        [--calibration-dir DIR] [--verbose]

``camera`` exits 0 when the take was solved, whatever its grade, and 1 when it could not be solved, a file
could not be written or a place it was told to write is refused. ``rectify`` exits 0 when at least one camera
was rectified and 1 otherwise, ``table`` 0 when the table was written and 1 otherwise. An argument error exits
2. Progress and the reason for a failure are on stderr, the reason as one line. ``--verbose`` adds the log
there, and with it the traceback of a failure ``camera`` has no words for.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import math
import os
import re
import shutil
import sys
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any, get_args

from egocap.calibration import station_store
from egocap.calibration.board import BoardError, BoardSpec, CalibrationError
from egocap.calibration.camera_pipeline import (
    DEFAULT_LAG_SEARCH_S,
    DEFAULT_PICKS,
    MODES,
    CameraCalibrationResult,
    run_camera_calibration,
)
from egocap.calibration.files import (
    FISHEYE,
    HEAD_EXTRINSICS,
    PINHOLE,
    ROLE_INTRINSICS,
    CalibrationFileError,
    absent,
    load_intrinsics,
)
from egocap.calibration.rectification_files import (
    TAKE_OUTSIDE_SESSION,
    TAKE_RECORDED_CORRECTED,
    TakeCamera,
    TakeRecordError,
    camera_as_recorded,
    declared_divisor,
    knows_how_recorded,
    published_by,
    recorded_rectification,
    stamp_stream,
    stream_stamp,
    take_sessions,
)
from egocap.calibration.rectify import (
    OutputGeometry,
    RectificationError,
    RectificationPlan,
    RemapTableError,
    checked_geometry,
    plan_rectification,
    read_remap_table,
    share_text,
    write_remap_table,
)
from egocap.calibration.rectify_take import (
    DEFAULT_ENCODER,
    DEFAULT_OUTPUT_SIZE_WH,
    DEFAULT_QUALITY,
    QUALITY_RANGES,
    CameraRectification,
    RectifyTakeError,
    checked_quality,
    default_rectified_dir,
    rectified_notes,
    rectify_episode,
)
from egocap.calibration.take import CalibrationTake
from egocap.core.data_root import calibration_dir
from egocap.recording.episode_layout import QUARANTINE_DIR
from egocap.recording.video_writer_backends import VideoEncoderKind

logger = logging.getLogger("isaaccapture.egocap.calibrate_station")

#: The logger this tool and the calibration library both log under, which ``--verbose`` shows.
_LOG_ROOT = "isaaccapture.egocap"
#: The role whose camera rides on the tracked headset, the only one with a position to solve.
_HEAD_ROLE = "ego"
#: The subcommands.
_CAMERA, _RECTIFY, _TABLE = "camera", "rectify", "table"
#: The default board is the library's, so the page and this tool cannot drift apart.
_BOARD = BoardSpec()
#: The word that has the camera's lag found from the take.
_AUTO = "auto"
#: A whole number as it is written in plain digits: no sign, no space, no leading zero, no other script's digits.
_PLAIN_DIGITS = re.compile(r"0|[1-9][0-9]*", re.ASCII)
#: The furthest either side of no lag the search may be sent, in milliseconds. A camera lags its tracking by tens
#: of milliseconds, and every step of the range is one more solve: without a bound a slip of the hand asks for a
#: search that does not end.
_MAX_LATENCY_SEARCH_MS = 1000.0
#: How an operator states what a take outside its session cannot: said after the library's sentence.
_AS_RECEIVED_HINT = "; pass --video-as-received if it was recorded without rectification"
#: The size rectified videos are written at unless another is asked for: the library's, which the page's copy
#: starts from too.
_OUT_SIZE = DEFAULT_OUTPUT_SIZE_WH
#: The balance and the field-of-view scale of a view nobody chose: what both arguments default to.
_FITTED_VIEW = (0.0, 1.0)
#: Frames between progress lines for a video whose container does not say how many frames it holds.
_UNDECLARED_STEP = 100
#: The program the encoders named after it launch to write a video; it is looked for on PATH.
_FFMPEG = "ffmpeg"


def _pair(text: str) -> tuple[int, int]:
    """Two whole numbers written ``AxB``, as a board's squares and an image size are given."""
    # One part, three parts and a part that is no number all fail here, in the unpacking or the conversion.
    try:
        first, second = (int(part) for part in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not two whole numbers written like 14x9") from None
    return first, second


def _count(text: str) -> int:
    """A whole number of at least 1."""
    # Text that is no number is refused in the same words as a number that is too small.
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number of at least 1")
    return value


def _finite(text: str) -> float:
    """A finite number; ``float`` alone would accept ``nan`` and ``inf``."""
    # Text that is no number joins the two that are numbers only in name.
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"{text!r} is not a number")
    return value


def _positive(text: str) -> float:
    """A finite number above zero."""
    value = _finite(text)
    # A search range reaches that far either side of a lag; nothing reaches zero or less.
    if not value > 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not more than 0")
    return value


def _search_range(text: str) -> float:
    """How far either side of no lag to look, in milliseconds: above zero and no further than the bound."""
    value = _positive(text)
    if value > _MAX_LATENCY_SEARCH_MS:
        raise argparse.ArgumentTypeError(
            f"{text!r} is more than {_MAX_LATENCY_SEARCH_MS:g}, the furthest a camera's lag is looked for"
        )
    return value


def _whole(text: str) -> int:
    """A whole number written in plain digits; what it may be is its user's to say.

    Taken only as it is written. Python would also read a sign, spaces, underscores, leading zeros and the
    digits of other scripts as a number, and a value that was not the one typed would shape the copy.
    """
    if not _PLAIN_DIGITS.fullmatch(text):
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number written in plain digits")
    return int(text)


def _latency(text: str) -> float | None:
    """A camera lag in milliseconds to use as given, or None for ``auto``: find the lag from the take."""
    return None if text.lower() == _AUTO else _finite(text)


def _role_camera(text: str) -> tuple[str, str]:
    """A camera named ``ROLE=NAME``: the station role whose intrinsics rectify the video ``NAME.mp4``."""
    role, separator, name = text.partition("=")
    # A role decides which calibration file is used, so one this station has no file for is refused here.
    if not separator or role not in ROLE_INTRINSICS or not name:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not ROLE=NAME, where ROLE is one of {', '.join(ROLE_INTRINSICS)} "
            "and NAME is a camera in the take"
        )
    return role, name


def _add_take(parser: argparse.ArgumentParser) -> None:
    """The recorded take a subcommand reads, and what an operator may state about it."""
    parser.add_argument(
        "episode", type=Path, metavar="EPISODE_DIR", help="the recorded take, read and never written"
    )
    parser.add_argument(
        "--video-as-received",
        action="store_true",
        help="state that the take's video was recorded as received, without rectification; needed for a take "
        "named outside the session it was recorded in, where the record of a corrected run is kept",
    )


def _add_common(parser: argparse.ArgumentParser, used_for: str = "") -> None:
    """The arguments every subcommand takes; ``used_for`` says what this one reads the calibration files for."""
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        metavar="DIR",
        help=f"the station's calibration directory{used_for} (default: $EGOCAP_CALIBRATION_DIR, or "
        "<data root>/calibration)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="show the log on stderr, and with it the traceback of a failure the tool has no words for",
    )


def _add_camera_parser(commands: Any) -> None:
    """The ``camera`` subcommand: solve one camera from a take."""
    parser = commands.add_parser(_CAMERA, help="solve a camera's calibration from a recorded take")
    _add_take(parser)
    _add_common(parser)
    parser.add_argument("--camera", required=True, metavar="NAME", help="the camera's name in the take")
    parser.add_argument("--role", required=True, choices=tuple(ROLE_INTRINSICS), help="the station role it fills")
    parser.add_argument(
        "--mode", choices=MODES, help="what to solve (default: both for ego, intrinsic for a wrist role)"
    )
    parser.add_argument(
        "--model",
        choices=(PINHOLE, FISHEYE),
        help=f"the lens model the intrinsics are solved under: {PINHOLE} (OpenCV's radial-tangential model) or "
        f"{FISHEYE} (OpenCV's fisheye model, for a wide-angle lens) (default {PINHOLE})",
    )
    squares = f"{_BOARD.squares[0]}x{_BOARD.squares[1]}"
    parser.add_argument(
        "--squares", type=_pair, default=_BOARD.squares, metavar="COLSxROWS", help=f"the board (default {squares})"
    )
    parser.add_argument(
        "--square-mm",
        type=float,
        default=1000.0 * _BOARD.square_length_m,
        metavar="MM",
        help="side of a square (default %(default)g)",
    )
    parser.add_argument(
        "--marker-mm",
        type=float,
        default=1000.0 * _BOARD.marker_length_m,
        metavar="MM",
        help="side of a marker (default %(default)g)",
    )
    parser.add_argument(
        "--dictionary",
        default=_BOARD.dictionary,
        metavar="DICT",
        help="the ArUco dictionary (default %(default)s)",
    )
    parser.add_argument(
        "--camera-latency-ms",
        type=_latency,
        metavar=f"MS|{_AUTO}",
        help="how far the camera's frame times lag the head tracking: a number to use as it is given, or "
        f"{_AUTO} to find the lag from the take (default {_AUTO})",
    )
    parser.add_argument(
        "--latency-search-ms",
        type=_search_range,
        metavar="MS",
        help=f"with {_AUTO}, how far either side of no lag to look, at most {_MAX_LATENCY_SEARCH_MS:g} "
        f"(default {1000.0 * DEFAULT_LAG_SEARCH_S:g})",
    )
    parser.add_argument(
        "--scan-step", type=_count, default=1, metavar="N", help="look at every N-th frame only (default 1)"
    )
    parser.add_argument(
        "--picks",
        type=_count,
        default=DEFAULT_PICKS,
        metavar="N",
        help="frames to solve from (default %(default)s)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        metavar="DIR",
        help="the review folder: a new or empty one outside the recorded session "
        f"(default: <calibration dir>/{station_store.RUNS_DIR}/<time>_{station_store.CAMERA_RUN_TOOL}_<role>)",
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="install the parts the grade allows into the calibration directory, which must not lie in the "
        "recorded session",
    )
    parser.add_argument(
        "--operator",
        metavar="NAME",
        help="who is installing, stored as takes store it (spaces as underscores); required with --install",
    )
    parser.add_argument(
        "--stream-divisor",
        type=_count,
        metavar="D",
        help="the whole number the camera bridge divided this camera's picture by before the take recorded it, "
        "written into the solved intrinsics with --stream-source-size as their stream entry. Needed when the "
        "take was recorded from a bridged camera and the launcher is to rectify with these intrinsics: without "
        "the entry it takes them only for a picture of their own size and refuses to start on a divided one. "
        "The Rectification tool's card for the camera states both numbers",
    )
    parser.add_argument(
        "--stream-source-size",
        type=_pair,
        metavar="WxH",
        help="size of the picture the camera bridge receives from this camera, before it divides it; given "
        "with --stream-divisor. Refused when the take's picture is not this size divided by D",
    )
    parser.set_defaults(run=_camera, parser=parser)


def _add_geometry(parser: argparse.ArgumentParser, default_size: str, default_oversample: str) -> None:
    """The arguments that state the corrected picture: its size, which part of the lens's view it shows, and
    how many times that size it is corrected at before a box filter brings it down."""
    parser.add_argument(
        "--out-size",
        type=_pair,
        metavar="WxH",
        help=f"size of the corrected picture, even in both directions (default {default_size})",
    )
    parser.add_argument(
        "--balance",
        type=_finite,
        default=_FITTED_VIEW[0],
        metavar="B",
        help="which part of the lens's view to show, from 0 (only where the camera supplies every pixel) to 1 "
        "(the camera's whole view) (default %(default)g)",
    )
    parser.add_argument(
        "--fov-scale",
        type=_finite,
        default=_FITTED_VIEW[1],
        metavar="S",
        help="widens that view when above 1, narrows it when below (default %(default)g)",
    )
    parser.add_argument(
        "--matrix",
        type=_finite,
        nargs=4,
        metavar=("FX", "FY", "CX", "CY"),
        help="state the corrected picture's camera matrix outright instead: its focal lengths and principal "
        "point, in pixels of the output size; --balance and --fov-scale do not apply to it",
    )
    parser.add_argument(
        "--allow-border",
        action="store_true",
        help="accept a view that leaves pixels no source pixel fills, written black; without it such a view is "
        "refused",
    )
    parser.add_argument(
        "--oversample",
        type=_count,
        metavar="N",
        help="correct into a picture N times the output size a side, then box-filter it down by N, so that a "
        f"correction which shrinks the picture a lot skips no source pixels (default: {default_oversample})",
    )


def _add_rectify_parser(commands: Any) -> None:
    """The ``rectify`` subcommand: a rectified copy of a take's videos."""
    parser = commands.add_parser(_RECTIFY, help="write a rectified copy of a take's camera videos")
    _add_take(parser)
    _add_common(parser, ", used for a camera whose intrinsics the take's own session does not hold")
    parser.add_argument(
        "--camera",
        type=_role_camera,
        action="append",
        required=True,
        metavar="ROLE=NAME",
        help="a camera to rectify, with the intrinsics of its role frozen in the take's session, or the "
        "station's where the session holds none; repeat for each camera",
    )
    parser.add_argument("--out", type=Path, metavar="DIR", help="default: <session>_rectified/<episode>")
    _add_geometry(parser, f"{_OUT_SIZE[0]}x{_OUT_SIZE[1]}", "what each camera needs")
    parser.add_argument(
        "--encoder",
        choices=get_args(VideoEncoderKind),
        default=DEFAULT_ENCODER,
        help="the video writer (default %(default)s)",
    )
    ranges = ", ".join(f"{low} to {high} for {encoder}" for encoder, (low, high) in QUALITY_RANGES.items())
    parser.add_argument(
        "--quality",
        type=_whole,
        metavar="Q",
        help="the H.264 constant-quality factor the videos are written at, a whole number written in plain "
        f"digits, a lower number being a better picture and a larger file: {ranges} (default {DEFAULT_QUALITY}, "
        "which is what a station records at); 0 is not taken: the stream written at it is one most players "
        "refuse; the other encoder has no quality to set",
    )
    parser.set_defaults(run=_rectify, parser=parser)


def _add_table_parser(commands: Any) -> None:
    """The ``table`` subcommand: one camera's remap table, for a bridge started by hand."""
    parser = commands.add_parser(
        _TABLE, help="plan a camera's rectification and write the remap table a camera bridge loads"
    )
    _add_common(parser, ", whose intrinsics for --role the table is planned from")
    parser.add_argument("--role", required=True, choices=tuple(ROLE_INTRINSICS), help="the camera's station role")
    parser.add_argument(
        "--source-size",
        required=True,
        type=_pair,
        metavar="WxH",
        help="size of the picture the bridge's rectify step receives: the stream's own, before any downscale",
    )
    _add_geometry(parser, "the source size", "1, which is the table making the output picture itself")
    parser.add_argument(
        "--calibration-divisor",
        type=_count,
        metavar="D",
        help="the whole number the picture was box-downscaled by before the calibration was solved on it "
        "(default: what the calibration's stream stamp declares, else 1)",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        metavar="FILE",
        help="the table file to write, in a directory that exists; an earlier table there is replaced, any "
        "other file is not",
    )
    parser.set_defaults(run=_table, parser=parser)


class _Progress:
    """Progress lines on stderr: one each time the work enters a new stage or a new tenth of one.

    The library reports far more often than a terminal wants to scroll, and a run of minutes must not go silent.
    """

    def __init__(self) -> None:
        """Start with nothing reported."""
        self._last: tuple[str, int] | None = None

    def _line(self, stage: str, step: int, text: str) -> None:
        """Print ``text`` unless the last line printed was for the same stage and step."""
        if (stage, step) != self._last:
            self._last = (stage, step)
            print(text, file=sys.stderr)

    def solve(self, fraction: float, message: str) -> None:
        """A camera solve's progress, as ``camera_pipeline`` reports it."""
        # Scan messages differ only after the colon; what precedes it names the stage.
        self._line(message.partition(":")[0], int(10 * fraction), f"[{round(100 * fraction):3d}%] {message}")

    def frames(self, camera: str, written: int, declared: int) -> None:
        """A rectification's progress, as ``rectify_take`` reports it."""
        # A container that declares no frame count gives no fraction to report against.
        step = 10 * written // declared if declared > 0 else written // _UNDECLARED_STEP
        self._line(camera, step, f"{camera}: {written}{f' of {declared}' if declared > 0 else ''} frames")


def _same_directory(one: Path, other: Path) -> bool:
    """Whether two resolved paths are one directory on disk, however each is spelled.

    A volume that ignores case, or the form of an accented letter, finds one directory under many spellings,
    and resolving a path keeps the spelling it was given: compared as text, a session named another way would
    pass for another place.
    """
    try:
        return os.path.samefile(one, other)
    except OSError:
        # What is not there yet has nothing on disk to compare, only the spelling it would be made under.
        return one == other


def _is_or_in(path: Path, directory: Path) -> bool:
    """Whether the resolved ``path`` is ``directory`` or lies inside it, as the volume has it."""
    return any(_same_directory(place, directory) for place in (path, *path.parents))


def _session_refusal(episode: Path, directory: Path, install: bool, out: Path | None) -> str | None:
    """Why this run may not write where it was told to, or None when it may.

    The directory a take lies in is its recorded session, which also holds the calibration files the recorder
    froze with it; so is the directory that holds a link to a take stored elsewhere. Those may be read and
    solved against. What this tool would write beside them may not be: an install into the calibration
    directory ``directory``, the review folder it defaults to there, and a review folder ``out`` that reaches
    a session where the library does not look.
    """
    # Every directory that is the take's session, and links resolved first, so a link into one is refused as
    # the session itself is.
    sessions, target = take_sessions(episode), directory.resolve()
    # An install replaces files by name in that one directory, so a directory around the session harms nothing.
    in_session = any(_is_or_in(target, session) for session in sessions)
    if install and in_session:
        return (
            "--install would write into the recorded session the take lies in, replacing the calibration "
            "files frozen with it; name the station's calibration directory with --calibration-dir"
        )
    if out is None:
        # The library would refuse this folder without saying how the operator, who named none, gets another.
        if in_session:
            return (
                f"the review folder defaults to {station_store.RUNS_DIR}/ in the calibration directory, which "
                "here lies in "
                "the take's recorded session; name one outside the session with --out"
            )
        return None
    review = out.resolve()
    # The library refuses a named folder whose path shows the session the take really lies in, in its own words
    # and for the page's solves too. Left for this tool: that session under a spelling that hides it, and the
    # session a link to the take lies in, which the library does not look at.
    shown = episode.resolve().parent in (review, *review.parents)
    if shown or not any(_is_or_in(review, session) for session in sessions):
        return None
    return (
        "the review folder named is the take's recorded session or lies in it; name one outside the session "
        "with --out"
    )


def _failed_side(failure: OSError, episode: Path) -> str:
    """What an operating-system failure during the solve was a failure of, judged by the file it names.

    The solve reads the take and writes the review folder, and touches nothing else.
    """
    name = failure.filename
    # An error that names no file cannot be laid at either door.
    if not isinstance(name, (str, bytes, os.PathLike)):
        return "a file could not be read or written"
    # Both are resolved, as the take may have been named through a link.
    take, failed = episode.resolve(), Path(os.fsdecode(name)).resolve()
    if failed == take or take in failed.parents:
        return "the take could not be read"
    return "the review folder could not be written"


def _camera_of_take(
    episode: Path, camera: str, mode: str, lens_file: Path, as_received: bool
) -> TakeCamera | None:
    """The camera a position-only run is solved against, as the take saw it: the corrected picture's camera for
    a take recorded corrected, else the role's installed intrinsics in ``lens_file``.

    None for a run that solves the lens itself, and when there are no installed intrinsics, which the solve
    refuses in its own words. ``TakeRecordError`` for a lens solve of a take recorded corrected, for a take
    whose record of that cannot be read, and for one that is not in its recorded session unless
    ``as_received`` states how its video was recorded; ``CalibrationFileError`` for installed intrinsics that
    cannot be read.
    """
    # Away from its session a take reads as recorded as received, whatever was done to its video: a lens solved
    # from it, or a position solved through the lens, would be wrong with nothing to show it.
    if not as_received and not knows_how_recorded(episode):
        # Said of a take only. What is no take at all is refused as that, in the library's words.
        CalibrationTake(episode)
        raise TakeRecordError(f"{TAKE_OUTSIDE_SESSION}{_AS_RECEIVED_HINT}")
    if mode != "extrinsic":
        # Solved from corrected video, a lens model would describe a lens that barely bends light.
        if recorded_rectification(episode, camera) is not None:
            raise TakeRecordError(TAKE_RECORDED_CORRECTED)
        return None
    try:
        return camera_as_recorded(episode, camera, lens_file)
    except CalibrationFileError:
        # Only a file that is not there means there are no installed intrinsics. One that stands there and
        # cannot be read, in a directory that may not be looked into, say, is refused as that.
        if not absent(lens_file):
            raise
        return None


def _decision(part: dict[str, Any]) -> str:
    """One graded part's install decision as a line of the summary."""
    if not part["installable"]:
        return f"not installable: {part['not_installable_reason']}"
    # A position solved in the same run as intrinsics is only right for them, and the grade ties the two.
    return "may be installed, with this run's intrinsics" if part.get("with_intrinsics") else "may be installed"


def _lag_line(record: dict[str, Any]) -> str:
    """The summary's line on the camera lag the position was solved under, and where that lag came from.

    A positive lag means the frames were taken that long before the times recorded for them.
    """
    lag = f"camera lag {1000.0 * record['camera_latency_s']:.0f} ms"
    search = record["camera_latency_search"]
    # No search was run: the lag is the number given on the command line.
    if search is None:
        return f"{lag}, as given"
    if not search["adopted"]:
        return f"{lag}: no clearly better lag found within {1000.0 * search['half_range_s']:.0f} ms either way"
    with_lag = f"the board stands within {1000.0 * search['spread_at_best_m']:.1f} mm with it"
    # Without the lag the take either solved worse, or could not be solved at all.
    if search["spread_at_given_m"] is None:
        return f"{lag}, found from the take ({with_lag}; the take cannot be solved without it)"
    return f"{lag}, found from the take ({with_lag}, {1000.0 * search['spread_at_given_m']:.1f} mm without)"


def _print_intrinsics(record: dict[str, Any], part: dict[str, Any]) -> None:
    """The intrinsics section of the summary."""
    K, size = record["K"], record["image_size_wh"]
    print(f"Intrinsics: {part['grade']}")
    print(f"  fx {K[0][0]:.2f}  fy {K[1][1]:.2f}  cx {K[0][2]:.2f}  cy {K[1][2]:.2f}  ({size[0]}x{size[1]})")
    # The model is named beside the coefficients: the same numbers mean another lens under the other one.
    print(f"  {record['model']} model, distortion {' '.join(f'{value:+.5f}' for value in record['dist_coeffs'])}")
    print(
        f"  RMS {record['rms_calibrate_camera']:.3f} px from {record['num_views_used']} views "
        f"({record['num_views_outlier_removed']} removed as outliers)"
    )
    print(f"  {part['field_of_view']}")
    print(f"  {_decision(part)}")


def _print_extrinsics(record: dict[str, Any], part: dict[str, Any]) -> None:
    """The extrinsics section of the summary."""
    forward, left, up = (1000.0 * record["T_headset_camera"][axis][3] for axis in range(3))
    print(f"Extrinsics: {part['grade']}")
    print(f"  best solver {record['best_method']} over {record['n_views']} views")
    print(
        f"  board position spread {1000.0 * part['board_position_spread_m']:.1f} mm, "
        f"PnP RMS {part['mean_pnp_reproj_rms_px']:.2f} px"
    )
    print(f"  camera on the headset: {forward:+.1f} mm forward, {left:+.1f} mm left, {up:+.1f} mm up")
    print(f"  {_lag_line(record)}")
    print(f"  {_decision(part)}")


def _print_summary(result: CameraCalibrationResult, extrinsics_problem: str | None) -> None:
    """What the solve found, for a person to read: the views, each part's numbers and grade, and the advice."""
    picks, grade = result.picks, result.grade
    layout = " (printed in the legacy layout)" if picks["legacy_layout"] else ""
    print(
        f"Views: {picks['found']} found of {picks['targets']} looked for{layout}, "
        f"{picks['frames_scanned']} of {picks['frames']} frames scanned"
    )
    if result.intrinsics is not None:
        _print_intrinsics(result.intrinsics, grade["intrinsics"])
    if result.extrinsics is not None:
        _print_extrinsics(result.extrinsics, grade["extrinsics"])
    # A run of both parts keeps its intrinsics when only the position could not be solved.
    if extrinsics_problem is not None:
        print(f"Extrinsics: not solved: {extrinsics_problem}")
    print(f"Overall: {grade['overall']}")
    for sentence in grade["feedback"]:
        print(f"  - {sentence}")


def _install(
    result: CameraCalibrationResult, role: str, directory: Path, operator: str, extrinsics_problem: str | None
) -> None:
    """Install the solved parts the grade's policy allows, and say what became of each.

    The intrinsics go first. A position solved in the same run is right only for them, and the grade allows
    it only when they are installable, so the two are installed together or the position not at all.
    """
    # One moment for both files, so the archive and the ledger show them as one calibration.
    moment = datetime.now().astimezone()
    solved = (
        ("intrinsics", ROLE_INTRINSICS[role], result.intrinsics),
        ("extrinsics", HEAD_EXTRINSICS, result.extrinsics),
    )
    for part, name, record in solved:
        # A part the run did not attempt has nothing to report; one it attempted and lost does.
        if record is None:
            if part == "extrinsics" and extrinsics_problem is not None:
                print(f"Not installed: {name}: it was not solved")
            continue
        graded = result.grade[part]
        if not graded["installable"]:
            print(f"Not installed: {name}: {graded['not_installable_reason']}")
            continue
        # Under the kind the page installs this role's files under, so a station's ledger has one entry for it.
        kind = station_store.ROLE_KINDS[role]
        station_store.install(directory, name, record, kind=kind, operator=operator, now=moment)
        together = ", with the intrinsics it was solved under" if graded.get("with_intrinsics") else ""
        print(f"Installed: {name} in {directory}{together}")


def _stream_stamp(args: argparse.Namespace, mode: str) -> dict[str, Any] | None:
    """The stream entry the solved intrinsics are to carry, from the two options that state it; None when
    neither was given. An argument error for one without the other, and beside a run that solves no lens."""
    divisor, source = args.stream_divisor, args.stream_source_size
    if divisor is None and source is None:
        return None
    # The entry is both numbers: half of it would declare a picture nobody stated.
    if divisor is None or source is None:
        args.parser.error("--stream-divisor and --stream-source-size are given together")
    # A position-only run writes no intrinsics for the entry to go into.
    if mode == "extrinsic":
        args.parser.error(
            "--stream-divisor applies only when the intrinsics are solved, not with --mode extrinsic"
        )
    return stream_stamp(divisor, source)


def _stream_refusal(stamp: dict[str, Any], size_wh: tuple[int, int]) -> str:
    """Why a take is not solved with the stream stated for it: its picture is not that stream's published one."""
    (width, height), (source_width, source_height) = size_wh, stamp["source_size_wh"]
    return (
        f"the take's {width}x{height} picture is not the {source_width}x{source_height} picture the camera bridge "
        f"receives divided by {stamp['divisor']}; give the stream's own --stream-divisor and "
        "--stream-source-size, or leave both out for a take that was not recorded from a divided stream"
    )


def _camera(args: argparse.Namespace) -> int:
    """Run the ``camera`` subcommand; returns the exit status."""
    mode = args.mode or ("both" if args.role == _HEAD_ROLE else "intrinsic")
    # A wrist camera is not fixed to anything tracked, so it has no position to solve.
    if args.role != _HEAD_ROLE and mode != "intrinsic":
        args.parser.error(f"--role {args.role} takes only --mode intrinsic: a wrist camera has no extrinsics")
    # A run that solves no intrinsics takes the lens model of the installed ones; one named beside it would be
    # ignored without a word.
    if mode == "extrinsic" and args.model is not None:
        args.parser.error(
            "--model applies only when the intrinsics are solved: --mode extrinsic uses the lens model of the "
            "installed intrinsics"
        )
    # The ledger exists to say who installed a calibration, under the name that person's takes carry. The
    # station store's rule decides what such a name is, as it does for the page's installs.
    operator = station_store.operator_name(args.operator)
    if args.install and operator is None:
        args.parser.error(
            "--install needs --operator NAME: a name that is not blank, has no control character and is at "
            f"most {station_store.MAX_OPERATOR_LENGTH} characters long"
        )
    try:
        spec = BoardSpec(args.squares, args.square_mm / 1000.0, args.marker_mm / 1000.0, args.dictionary)
    except BoardError as refused:
        args.parser.error(f"the board: {refused}")
    stamp = _stream_stamp(args, mode)
    searching = args.camera_latency_ms is None
    # A lag given as a number is used as it stands; a range to search around it would be ignored without a word.
    if not searching and args.latency_search_ms is not None:
        args.parser.error(f"--latency-search-ms applies only with --camera-latency-ms {_AUTO}")
    # Unless told otherwise the search reaches as far as the library's default, which the page's solve uses too.
    search_s = DEFAULT_LAG_SEARCH_S if args.latency_search_ms is None else args.latency_search_ms / 1000.0
    directory = args.calibration_dir or calibration_dir()
    # Named as the page names its solves' folders, so a station's review folders sort as one series.
    out = args.out or station_store.run_directory(directory, station_store.CAMERA_RUN_TOOL, args.role)
    # Settled before the solve, so a run that is refused has written nothing and scanned nothing.
    refusal = _session_refusal(args.episode, directory, args.install, args.out)
    if refusal is not None:
        print(f"not solved: {refusal}", file=sys.stderr)
        return 1

    try:
        # Asked before the solve, as the page asks: a take recorded corrected is not a picture of the lens.
        lens_file = directory / ROLE_INTRINSICS[args.role]
        seen = _camera_of_take(args.episode, args.camera, mode, lens_file, args.video_as_received)
        # Settled before the solve as well: a divisor that is not the take's would be found only after it.
        if stamp is not None:
            size = CalibrationTake(args.episode).image_size(args.camera)
            if not published_by(stamp, size):
                print(f"not solved: {_stream_refusal(stamp, size)}", file=sys.stderr)
                return 1
        result = run_camera_calibration(
            args.episode,
            args.camera,
            mode=mode,
            spec=spec,
            model=args.model or PINHOLE,
            n_picks=args.picks,
            scan_step=args.scan_step,
            camera_latency_s=0.0 if searching else args.camera_latency_ms / 1000.0,
            latency_search_s=search_s if searching else None,
            # Only a position-only run solves against a camera it is given.
            installed_intrinsics=None if seen is None else seen.intrinsics,
            progress=_Progress().solve,
            work_dir=out,
        )
    except (CalibrationError, CalibrationFileError, TakeRecordError) as refused:
        # These are written for an operator, so they are the whole report: no traceback.
        print(f"not solved: {refused}", file=sys.stderr)
        return 1
    except OSError as failure:
        # Reading the take fails this way as well as writing the review folder; the file named says which.
        print(f"not solved: {_failed_side(failure, args.episode)}: {failure}", file=sys.stderr)
        return 1
    except Exception as failure:
        # zarr, OpenCV and scipy raise errors of their own on a take whose files are damaged, and a fault in
        # this code ends up here as well. The line names what was raised without choosing between the two;
        # the traceback goes to the log, which --verbose shows.
        logger.debug("the solve failed on %s", args.episode, exc_info=True)
        detail = f"{type(failure).__name__}: {failure}".splitlines()[0]
        shown = "the log above shows" if args.verbose else "--verbose shows"
        print(
            f"not solved: the solve failed in a way it has no words for ({detail}); the take may be damaged, "
            f"and {shown} where it failed",
            file=sys.stderr,
        )
        return 1

    # Read this way so the tool also runs against a library whose result does not carry the field.
    extrinsics_problem = getattr(result, "extrinsics_problem", None)
    print(f"Camera {args.camera}, role {args.role}, mode {mode}")
    # Said, so the position is not read as one solved through the installed lens calibration.
    if seen is not None and seen.rectified:
        print(
            "Corrected video: this take was recorded already corrected, so the position is solved against the "
            f"corrected picture's camera and not the installed {ROLE_INTRINSICS[args.role]}"
        )
    _print_summary(result, extrinsics_problem)
    # Stamped as the page's solve stamps it, so the launcher reads the same entry whoever installs the file.
    if stamp is not None and result.intrinsics is not None:
        print(stamp_stream(result.intrinsics, stamp)[1])
    print(f"Review files: {out}")
    if args.install:
        try:
            _install(result, args.role, directory, operator, extrinsics_problem)
        except station_store.StationStoreError as refused:
            # The store's own sentence, such as a move of lens files a stopped backend left unfinished.
            print(f"not installed: {refused}", file=sys.stderr)
            return 1
        except OSError as failure:
            print(f"not installed: the calibration directory could not be written: {failure}", file=sys.stderr)
            return 1
    return 0


def _geometry(args: argparse.Namespace, size_wh: tuple[int, int]) -> OutputGeometry:
    """The corrected picture the arguments ask for, checked by the library; a bad one is an argument error.

    Settled before anything is read or written: a size no encoder or table can hold, or a view that cannot
    exist, would otherwise stop a run that had already made directories.
    """
    stated = None
    if args.matrix is not None:
        # A stated matrix is the whole view: a balance or scale given with it would be dropped in silence.
        if (args.balance, args.fov_scale) != _FITTED_VIEW:
            args.parser.error("--matrix states the view outright: leave out --balance and --fov-scale")
        fx, fy, cx, cy = args.matrix
        stated = [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]
    asked = OutputGeometry(
        size_wh, args.balance, args.fov_scale, args.allow_border, K=stated, oversample=args.oversample or 1
    )
    try:
        return checked_geometry(asked)
    except RectificationError as refused:
        args.parser.error(f"the corrected picture: {refused}")


def _print_rectified(name: str, entry: dict[str, Any], station_file: Path) -> None:
    """One rectified camera's part of the report: whose calibration was used, and what the picture came to."""
    source, output = entry["source_image_size_wh"], entry["image_size_wh"]
    across, down = entry["field_of_view_deg"]
    whose = "the take's own" if entry["calibration_source"] == "session" else "the station's"
    print(
        f"{name}: rectified {entry['frames']} frames with {whose} {entry['calibration']['file']} "
        f"({entry['source_model']}), {source[0]}x{source[1]} to {output[0]}x{output[1]}, field of view "
        f"{across:.1f} by {down:.1f} degrees"
    )
    # The library's sentences, which the page shows of a copy it started too. Named as the station names it: a
    # session recorded corrected holds the lens under another name.
    for note in rectified_notes(entry, station_file):
        print(f"  {note}")


def _rectify(args: argparse.Namespace) -> int:
    """Run the ``rectify`` subcommand; returns the exit status."""
    roles, names = zip(*args.camera)
    # One role's calibration belongs to one camera, and one video is rectified one way.
    if len(set(roles)) != len(roles) or len(set(names)) != len(names):
        args.parser.error("--camera: each role and each camera name may be given once")
    geometry = _geometry(args, args.out_size or _OUT_SIZE)
    # Settled with the other arguments: a quality the encoder would not honour is not found out mid-run.
    try:
        quality = checked_quality(args.encoder, args.quality)
    except RectifyTakeError as refused:
        args.parser.error(f"--quality: {refused}")
    # Said with the way out; the library's own refusal names the encoder and stops there.
    if args.encoder.startswith(_FFMPEG) and shutil.which(_FFMPEG) is None:
        print(
            f"not rectified: the {args.encoder} encoder needs {_FFMPEG} on PATH; install it or pass "
            "--encoder opencv_mp4v",
            file=sys.stderr,
        )
        return 1
    directory = args.calibration_dir or calibration_dir()
    out = args.out or default_rectified_dir(args.episode)
    # A take the recorder set apart lies in the quarantine folder, and "beside its session" is in there too,
    # among the takes set apart. A place that is named is the caller's to choose. Without regard to case: on a
    # disk that ignores it, another spelling names the same folder.
    if args.out is None and out.parent.parent.name.casefold() == QUARANTINE_DIR:
        print(
            "not rectified: this take lies in the quarantine folder, where no copy is written beside it; "
            "say where to write one with --out",
            file=sys.stderr,
        )
        return 1
    role_of = dict(zip(names, roles))
    # Left unsaid, each camera gets the oversample its own reduction needs; a number given is used as it is,
    # which is how a station whose plan states it records.
    as_needed = args.oversample is None
    cameras = {name: CameraRectification(role, geometry, as_needed) for name, role in role_of.items()}
    try:
        # The library reads each camera's intrinsics itself: the take's session's first, then the station's.
        record = rectify_episode(
            args.episode,
            out,
            cameras,
            station_calibration_dir=directory,
            encoder=args.encoder,
            quality=quality,
            progress=_Progress().frames,
            video_as_received=args.video_as_received,
        )
    except RectifyTakeError as refused:
        # The library says what it cannot know of a take outside its session; how to state it is this tool's.
        hint = _AS_RECEIVED_HINT if str(refused) == TAKE_OUTSIDE_SESSION else ""
        print(f"not rectified: {refused}{hint}", file=sys.stderr)
        return 1

    for name, entry in record["cameras"].items():
        if entry["rectified"]:
            _print_rectified(name, entry, directory / ROLE_INTRINSICS[role_of[name]])
        else:
            print(f"{name}: left out: {entry['reason']}")
    # A name the take has no video of is in no record; said here, or a typing mistake would pass unnoticed.
    for name in names:
        if name not in record["cameras"]:
            print(f"{name}: left out: the take has no video of this camera")
    # Said for an encoder that has a quality, so a copy's size can be weighed against the number it was made at.
    written = record["encoder"]
    at_quality = "" if written["quality"] is None else f" at quality {written['quality']}"
    print(f"Encoded with {written['name']}{at_quality}")
    print(f"Rectified copy: {out}")
    return 0


def _table_place_refusal(out: Path) -> str | None:
    """Why a table may not be written at ``out``, or None when it may."""
    # The table is written beside its destination and renamed over it, so the directory has to be there.
    if not out.parent.is_dir():
        return f"the directory {out.parent} does not exist"
    # A table is rebuilt whenever its view is changed, so an earlier one gives way. Any other file named by
    # mistake, a calibration for one, would be lost to the rename.
    if os.path.lexists(out):
        try:
            read_remap_table(out)
        except RemapTableError as other:
            return f"{other}; only an earlier table is replaced, so name another file or remove this one"
    return None


def _print_table(
    out: Path, plan: RectificationPlan, facts: dict[str, Any], calibration: str, declared: str
) -> None:
    """What was written and what the plan amounts to, for a person about to start a bridge with it."""
    figures = plan.figures()
    source, output, oversample = plan.source_size_wh, plan.size_wh, plan.geometry.oversample
    made = plan.table_size_wh
    K, pixels = figures["K"], figures["source_pixels_per_output_pixel"]
    across, down = figures["field_of_view_deg"]
    reach, seen = figures["field_angle_deg"]["view"], figures["field_angle_deg"]["calibrated"]
    # Past where the board was seen the lens model is an extrapolation, so both angles are put side by side.
    known = "does not say how far out it saw the board" if seen is None else f"saw the board out to {seen:.0f}"
    print(f"Table: {out}")
    print(f"  {facts['bytes']} bytes, payload hash {facts['fnv1a64']} (FNV-1a 64-bit)")
    print(f"  source {source[0]}x{source[1]}, output {output[0]}x{output[1]}")
    # The table's own picture is the output only at an oversample of 1; the bridge has to be told the rest.
    if oversample > 1:
        print(
            f"  oversample {oversample}: the table makes {made[0]}x{made[1]}, which the bridge shrinks by "
            f"{oversample} to the output"
        )
    print(f"  calibration {calibration} ({plan.calibration.model}), divisor {plan.calibration_divisor} {declared}")
    print(f"  output camera: fx {K[0][0]:.2f}  fy {K[1][1]:.2f}  cx {K[0][2]:.2f}  cy {K[1][2]:.2f}")
    print(f"  field of view {across:.1f} by {down:.1f} degrees")
    print(f"  looks up to {reach:.0f} degrees off the lens's axis; the calibration {known}")
    # One pass of the correction is what skips source pixels, and it makes the table's picture.
    per = "output pixel" if oversample == 1 else "pixel of the table's picture"
    print(f"  source pixels per {per}: {pixels['centre']:.2f} at the centre, {pixels['worst']:.2f} at most")
    print(f"  without a source pixel: {share_text(figures['outside_share'])} of the picture")
    print(f"  plan {plan.plan_id}")
    for warning in plan.warnings:
        print(f"  warning: {warning}")
    # The step is given per stream, and everything after its "=" is the path, so the path is printed whole.
    # The stream's divisor runs after the step, and is what brings an oversampled picture to the output size.
    divided = "" if oversample == 1 else f":{oversample}"
    print(f"Bridge: --stream NAME=TRACK{divided} --gpu-step NAME:rectify={out.resolve()}")


def _table(args: argparse.Namespace) -> int:
    """Run the ``table`` subcommand; returns the exit status."""
    geometry = _geometry(args, args.out_size or args.source_size)
    refusal = _table_place_refusal(args.out)
    if refusal is not None:
        print(f"not written: {refusal}", file=sys.stderr)
        return 1
    calibration = ROLE_INTRINSICS[args.role]
    try:
        intrinsics = load_intrinsics((args.calibration_dir or calibration_dir()) / calibration)
        # A solve made on a stream the bridge had shrunk says by how much in its stream stamp, which is what
        # the launcher plans with: whatever the stamp says, null included, is the planner's to refuse. A number
        # given here stands in for it.
        if args.calibration_divisor is not None:
            divisor, declared = args.calibration_divisor, "as given"
        else:
            stamp = intrinsics.record.get("stream")
            stated = isinstance(stamp, dict) and "divisor" in stamp
            divisor = declared_divisor(intrinsics)
            declared = "from the calibration's stream stamp" if stated else "(the calibration declares none)"
        plan = plan_rectification(intrinsics, args.source_size, geometry, calibration_divisor=divisor)
        facts = write_remap_table(args.out, plan)
    except (CalibrationFileError, RectificationError) as refused:
        # Both are written for an operator and name a file, never a directory.
        print(f"not written: {refused}", file=sys.stderr)
        return 1
    _print_table(args.out, plan, facts, calibration, declared)
    return 0


@contextlib.contextmanager
def _log_shown(verbose: bool) -> Iterator[None]:
    """Show this tool's and the library's log on stderr, down to debug records, while the body runs.

    Without ``verbose`` nothing is changed. This program imports none of the logging package the rest of the
    repository shares, so nothing else puts a handler on these loggers: left alone, only their warnings reach
    the terminal.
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
    commands = parser.add_subparsers(dest="command", required=True, metavar=f"{{{_CAMERA},{_RECTIFY},{_TABLE}}}")
    _add_camera_parser(commands)
    _add_rectify_parser(commands)
    _add_table_parser(commands)
    args = parser.parse_args(argv)
    with _log_shown(args.verbose):
        return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
