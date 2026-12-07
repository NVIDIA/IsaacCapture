# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The calibration tools' state for one station: the calibration take and its live guide, the camera solve and
its install, the board last used, and which take a tool means.

A calibration take is recorded through the recording coordinator like any other take, under a task text of its
own and exempt from the capture checks: a board waved at one camera or hands held still would be rejected or set
aside as a bad take. Its storage integrity is still checked. The operator's task text is put back when the take
ends, whoever ends it. What became of a take is read in the recording page's own words (take_outcome.py), and a
refusal of the recorder is worded as the page's commands are answered. Everything here is kept in memory: a
restarted backend has no calibration recording and no solve.

The recorder's state is read on the event loop only. Decoding, detection, solving and file work run in worker
threads, which are handed what they need. Every refusal is a ``CalibrationRefusal`` whose sentence is shown to
the operator as written.

What the launcher did to each camera's stream in this run (streams_state.py) decides this much here: a camera
whose video is being corrected, or may be for all the backend was told, cannot have its lens calibrated; a
lens that is solved is stamped with its stream's divisor; and whatever looks through a take's pictures is
given the camera as that take saw it (rectification_service.py).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import secrets
import threading
import time
from collections.abc import Callable, Coroutine, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from capture_server import protocol as capture_protocol
from egocap.calibration import provenance, station_store
from egocap.calibration.board import BoardError, BoardSpec, CalibrationError
from egocap.calibration.camera_pipeline import (
    DEFAULT_LAG_SEARCH_S,
    MAX_TRACKING_GAP_S,
    MODES,
    CameraCalibrationResult,
    run_camera_calibration,
)
from egocap.calibration.extrinsics import board_position_spread_m
from egocap.calibration.files import (
    FISHEYE,
    HEAD_EXTRINSICS,
    HEAD_INTRINSICS,
    PINHOLE,
    ROLE_INTRINSICS,
    WRIST_OFFSETS,
    CalibrationFileError,
    Intrinsics,
    load_headset_extrinsics_with_record,
    load_intrinsics,
    picture_size_note,
    pose_source_problem,
    read_json_object,
)
from egocap.calibration.grading import field_of_view_line
from egocap.calibration.guidance import HEAD_TRACKING_HINT, CaptureGuide, annotate
from egocap.calibration.hand_view import HandViewError, HandViewGuide
from egocap.calibration.rectification_files import TAKE_RECORDED_CORRECTED, StreamsState, stamp_stream
from egocap.calibration.take import CalibrationTake
from egocap.calibration.wrist_offset import SIDES
from egocap.recording.constants import PENDING_SUFFIX
from egocap.recording.episode_layout import write_json_atomic

from . import take_outcome
from .calibration_common import (
    DERIVED_SUFFIXES,
    EPISODE_DIR,
    HEAD_ROLE,
    INSTALLED_UNLOGGED,
    LIVE_PREVIEW_QUALITY,
    NOT_A_TAKE,
    ROLE_PHRASES,
    TAKE_NOT_FINISHED,
    CalibrationRefusal,
    bounded,
    decoded_jpeg,
    file_holds,
    finite,
    install_operator,
    jpeg_text,
    live_preview,
    other_camera_problem,
    sendable,
    size_wh,
    with_sentences,
)
from .calibration_frames import DecodedFrame, NewestFrames
from .calibration_moves import ROLE_WORDS, quoted
from .capture_preview import TrackingSlot
from .operator_settings import OperatorSettingsError, OperatorSettingsStore
from .recording_adapter import (
    PICO_CONTROLLER_SOURCE,
    build_manus_glove_fields,
    build_pico_controller_fields,
    convert_controller_aim_pose,
    convert_hand_pose,
    convert_head_pose,
)
from .recording_command import (
    RECORDER_REFUSALS,
    interrupted_take,
    normalize_operator,
    refusal_sentence,
    restart_needed,
)
from .recording_session import CoordinatorBusyError
from .rectification_service import (
    RECTIFIED_NOW,
    RECTIFIED_UNKNOWN,
    camera_as_recorded,
    planned,
    record_size_problem,
    recorded_rectification,
    restarts_waiting,
    run_notes,
    streams_reported,
)
from .stations import TRACKING_DEVICES
from .streams_state import SessionFiles, streams_unknown

logger = logging.getLogger("isaaccapture.egocap.calibration_service")

#: The tools that record a calibration take, as a request names them.
CAMERA_TOOL, GLOVE_TOOL = "camera", "glove"
#: Where a calibration recording stands, and where the camera solve stands.
RECORDING, STOPPING, SAVED, FAILED = "recording", "stopping", "saved", "failed"
IDLE, RUNNING, DONE = "idle", "running", "done"
#: The parts of a camera solve, in the order they are installed: the extrinsics were solved with the intrinsics.
PARTS = ("intrinsics", "extrinsics")

#: The checklist item a calibration take is not held for: the take is what produces those files.
CALIBRATION_ITEMS = frozenset({"calibration"})
#: The tracking devices each tool's take records with. A station's requirement of any other device does not
#: hold that tool's take: the headset calibration records the headset and both controllers (the recorder keeps
#: tracking only while all three are tracked) and no glove; the controller-glove offset is fitted on all five.
TOOL_DEVICES = {
    CAMERA_TOOL: frozenset({"headset", "controller_left", "controller_right"}),
    GLOVE_TOOL: frozenset(TRACKING_DEVICES),
}
GLOVE_PHRASE = "controller–glove offset"
#: The lens models a camera's intrinsics are solved with, and the one each camera type's lens needs when a
#: request names none: a wide-angle lens is a fisheye, and a lens of an unknown type is taken for the other.
LENS_MODELS = (PINHOLE, FISHEYE)
MODEL_OF_CAMERA_TYPE = {"sensing_gmsl": FISHEYE, "oak_d": PINHOLE}

#: The board last used on the station, beside its calibration files; hidden so nothing takes it for one.
BOARD_FILE = ".calibration_board.json"

NO_RECORDING = "no calibration recording has been started"
NOT_RECORDING = "no calibration recording is in progress"
ALREADY_RECORDING = "a calibration recording is already in progress"
ALREADY_ENDING = "the calibration take is already being stopped"
TAKE_BEING_WRITTEN = "finish the take being recorded first"
#: An interrupted take holds the recorder until the operator resolves it, which the recording page does.
INTERRUPTED_TAKE_WAITS = "an interrupted take is waiting; recover or discard it on the recording page first"
CALIBRATE_HEADSET_FIRST = "calibrate the headset first"
INTRINSICS_FIRST = "the head camera's intrinsics must be installed before its position is solved alone"
RECORD_A_TAKE_FIRST = "record a calibration take first"
TAKE_DAMAGED = "the take could not be opened: its recorded data is damaged"
CANCELLED = "cancelled"
TAKE_INTERRUPTED = (
    "the take was interrupted and waits unfinished; recover or discard it on the recording page to go on"
)
#: Said in place of both when a video encoder of the take outlived a kill: another discard may end it, and a
#: restart of the backend does when that fails.
TAKE_NEEDS_RESTART = (
    "a video encoder of the interrupted take was still running when the take was stopped; discard the take "
    "again on the recording page, and if that fails restart the backend"
)
OUTCOME_UNKNOWN = "the take ended outside the calibration tool and its outcome is not known"
SOLVE_RUNNING = "a solve is already running"
SOLVE_FAILED = "the solve failed unexpectedly; see the backend log"
NOT_WRITTEN = "the calibration could not be written"
TAKE_NOT_STARTED = "the take could not be started; see the backend log"
TAKE_NOT_ENDED = "the take could not be ended; see the backend log"
NO_SOLVE = "there is no finished solve to install"
NO_SOLVE_RUNNING = "no solve is running"
#: Said to a page that names another solve than the one held: the result it shows is no longer the backend's.
ANOTHER_SOLVE = "another solve has taken the place of the one this page shows; read the result again"
NO_PICK = "no such picked frame"
NO_LIVE_PICTURE = "there is no live picture from this camera"
GUIDE_FAILED = "live guidance failed on this picture; the take still records"
#: Why a take needs the headset and both controllers tracked, as the end of a hint that names what is not.
ROWS_NEED_ALL_THREE = (
    "the recorder stores tracking only while the headset and both controllers are tracked, and a take without "
    "any is not kept"
)
NO_TRACKING_RECORDED = (
    "no tracking was recorded: the recorder stores it only while the headset and both controllers are tracked, "
    "and a take without any is not kept"
)
#: Said while a guide counts nothing, because the take stores no rows of the moment to solve or label from.
VIEWS_NOT_COUNTED = (
    "Nothing is counted meanwhile: the camera's position is solved only from moments the take holds tracking for."
)
HANDS_NOT_COUNTED = (
    "Neither hand is counted meanwhile: only a moment the take holds the headset, both controllers and both "
    "gloves for can be labelled."
)
#: What an install's reply says of the takes recorded next; a session copies the calibration files as it opens.
BATCH_ENDED = "A new batch was started, so the takes recorded from now on carry this calibration."
NEW_BATCH_NEEDED = (
    "The batch that is open does not carry this calibration: start a new batch on the recording page, and the "
    "takes after it will."
)
#: Said of a take whose outcome is a word this tool does not know: never taken for a kept one.
NOT_KEPT = "the take was not kept"
#: What becomes of a take the integrity check rejected: its data is left where it was until someone removes it.
DATA_KEPT = "its data stays on disk and can be discarded on the recording page"
#: How a take that was not kept ended, by the outcome the recording page shows for it. A calibration take is
#: exempt from the capture checks, so only the integrity check can reject one; the checks' other outcomes are
#: worded for a take that was judged all the same.
_ENDINGS = {
    take_outcome.REJECTED_DATA_KEPT: f"the integrity check rejected it; {DATA_KEPT}",
    take_outcome.REJECTED: "the capture checks rejected it and removed its media",
    take_outcome.FLAGGED: "the capture checks marked it bad",
    take_outcome.QUARANTINED: "the capture checks marked it bad and set it aside",
    take_outcome.DISCARDED: "the take was discarded",
    take_outcome.INTERRUPTED: TAKE_INTERRUPTED,
}

#: How old the newest picture may be and still count as live; the window recording readiness uses.
_LIVE_SECONDS = 2.0
#: How often a take is looked at while no page polls it, so one ended elsewhere gets its task text back.
_WATCH_SECONDS = 0.5
#: How long shutdown waits for a solve to notice it was told to stop.
_STOP_SECONDS = 5.0
#: Longer than any take's path under the output; a longer one is refused before the filesystem is asked.
_MAX_TAKE_CHARS = 512
#: The most frames a solve looks for the board in, over its one scan of the take: far more than the views it
#: picks, so each still has many frames to choose from. It bounds the detection alone. The decoder passes over
#: every frame between two that are looked at, so a longer take still takes longer to read.
_MAX_SCANNED_FRAMES = 3600
#: A camera lags tracking by tens of milliseconds; a second is a typing mistake.
_MAX_LATENCY_MS = 1000.0
#: Colour (BGR) of the dot drawn where each controller appears in the head camera's picture.
_SIDE_COLOURS = {"left": (255, 160, 0), "right": (0, 160, 255)}

_PENDING_DIR = re.compile(EPISODE_DIR.pattern + re.escape(PENDING_SUFFIX))
_PICK_IMAGE = re.compile(r"pick_\d+\.jpg")


class _SolveStopped(Exception):
    """Raised in the solve's worker thread, from its progress report, once the solve was told to stop."""


@dataclass(frozen=True)
class RecordingRequest:
    """What a calibration take is for, as ``POST /api/calibration/recording`` names it."""

    tool: str
    operator: str
    #: The camera tool's role, what it will solve, and the board the take shows; None for the glove tool.
    role: str | None = None
    mode: str | None = None
    board: BoardSpec | None = None
    #: The lens model the take is recorded for, as the request names it; None leaves it to the camera type's
    #: default, and means nothing for a take that solves no lens.
    model: str | None = None


@dataclass(frozen=True)
class SolveRequest:
    """What ``POST /api/calibration/camera/solve`` asks for."""

    role: str
    mode: str
    #: The take, relative to the recording output; None for the take the last camera recording saved.
    take: str | None
    #: The camera's lag behind the tracking, and how far either side of it to look for a better one; None
    #: solves at that lag alone.
    camera_latency_s: float
    latency_search_s: float | None
    board: BoardSpec
    #: The lens model to solve, as the request names it; None leaves it to the camera type's default.
    model: str | None = None


@dataclass(frozen=True)
class LiveTracking:
    """The newest tracking sample as the guides take it: poses in OpenXR axes, None where not tracked."""

    head: np.ndarray | None
    controllers: dict[str, np.ndarray | None]
    #: Whether each glove sends the valid wrist joint the recorder needs of a hand; kept per glove so a hint
    #: can name the one that does not.
    gloves: dict[str, bool]
    #: Whether the recorder would write a tracking row from this sample; a take with none is not kept.
    recorded: bool = False
    #: Whether the recorder would write a glove row from this sample: one row holds both hands, or is left out.
    glove_row: bool = False


@dataclass(frozen=True)
class _Outcome:
    """What became of a take, as the recording page is told (``take_outcome.describe_result``)."""

    #: The outcome word the page shows; one of ``take_outcome.OUTCOMES``.
    word: str
    #: Where the take's data is, relative to the recording output; None once it is gone.
    location: str | None
    #: Why it ended that way: the page's own sentences, which hold no path and no recorder text.
    reasons: tuple[str, ...]
    #: Tracking rows the take holds, when the recorder's result says; None when only the page's record is left.
    tracking_rows: int | None = None


@dataclass
class _TaskSwap:
    """The operator's task text, held while the calibration one is in its place."""

    calibration_text: str
    task_text: str
    task_details: str


@dataclass
class _Recording:
    """One calibration take: what it is for, where it stands, and its guide."""

    request: RecordingRequest
    #: The camera whose live picture the guide follows.
    camera: str
    episode_id: str
    #: Where the recorder writes the take; a kept take is this directory without its pending suffix.
    pending_path: Path
    started: float
    #: The lens model the take is recorded for, the default filled in; None for a take that solves no lens.
    model: str | None = None
    #: The head camera as this run's pictures show it, and its pose, which the glove tool's guide projects with.
    head: tuple[Intrinsics, np.ndarray] | None = None
    phase: str = RECORDING
    #: True while this service's own stop or discard is in flight; reported as the stopping phase.
    ending: bool = False
    ended: float | None = None
    take: str | None = None
    problem: str | None = None
    #: Built from the first live picture, whose size it needs.
    guide: CaptureGuide | HandViewGuide | None = None
    guide_record: dict[str, Any] = field(default_factory=dict)
    #: The newest live picture as the page is sent it, and how many this take has had: each carries the take's
    #: id and its number as ``seq``, by which a page says which one it already holds.
    preview: dict[str, Any] | None = None
    previews: int = 0
    #: The live picture last looked at, by where it came from and its place there, and whether a poll is
    #: looking at one now.
    seen: tuple[Any, ...] | None = None
    looking: bool = False
    #: The tracking the last poll found, and how many polls found a tracking row being recorded or not.
    tracking: LiveTracking = field(default_factory=lambda: live_tracking(None))
    polls_with_row: int = 0
    polls_without_row: int = 0
    #: How far the camera guide's head track has been handed over: the sequence of the last tracking sample
    #: taken for it (the newest one when the take began, so the track holds only poses of the take), and the
    #: time on the guide's clock of the last pose it was given.
    track_handed: int | None = None
    track_seconds: float = -math.inf
    #: Where the capture server's times lie on the guide's clock, for the whole take: one tracking sample's
    #: arrival on that clock and its capture time in nanoseconds. Set by the first look that hands samples
    #: over and never moved, so two poses are as far apart for the guide as they were captured, whichever
    #: looks handed them over.
    track_anchor: tuple[float, int] | None = None


@dataclass
class _Job:
    """One camera solve: what was asked, how far it is, and what it found."""

    role: str
    mode: str
    take: str
    work_dir: Path
    #: The lens model solved; None for a solve of the position alone.
    model: str | None = None
    #: The camera whose pictures were solved: the one in the role when the solve was asked for. An install is
    #: refused once another camera, or none, fills the role.
    camera: str | None = None
    #: What tells this solve from the one that replaces it: a page installs and reads the solve it names.
    id: str = field(default_factory=lambda: secrets.token_hex(8))
    #: How many usable frames apart the solve looks for the board; more than one only for a long take.
    scan_step: int = 1
    state: str = RUNNING
    #: The fraction done and what is being done; replaced whole by the worker thread, read by the event loop.
    progress: tuple[float, str] = (0.0, "Starting")
    error: str | None = None
    #: The result as the page reads it, and the solved records an install writes.
    result: dict[str, Any] | None = None
    records: dict[str, dict[str, Any] | None] = field(default_factory=dict)
    #: File names of the picked frames' images in the work directory, in the order the search lists them.
    picks: list[str] = field(default_factory=list)
    installed: list[str] = field(default_factory=list)
    installing: bool = False
    stop: threading.Event = field(default_factory=threading.Event)
    task: asyncio.Task[None] | None = None


def parse_board(raw: Any) -> BoardSpec:
    """The board a request describes; a 400 with the reason for one no printed board could be."""
    try:
        return BoardSpec.from_record(raw)
    except BoardError as exc:
        # The library's sentence is written for the operator; it can quote a value sent, so it is cut.
        raise CalibrationRefusal(400, bounded(exc)) from None
    except OverflowError:
        # JSON carries whole numbers of any size, and the library's check of a length converts it to a float.
        raise CalibrationRefusal(400, "the board's lengths must be ordinary numbers of meters") from None


def _lens_model(body: Mapping[str, Any]) -> str | None:
    """The lens model a request names; None when it names none and leaves it to the camera type's default."""
    model = body.get("model")
    # Compared as text: a list or an object here must be refused, not looked up.
    if model is not None and not (isinstance(model, str) and model in LENS_MODELS):
        raise CalibrationRefusal(400, f"model must be one of {', '.join(LENS_MODELS)}, or null")
    return model


def default_model(camera_type: str | None) -> str:
    """The lens model a solve uses when a request names none, by the station's camera type."""
    return MODEL_OF_CAMERA_TYPE.get(camera_type, PINHOLE)


def _role_and_mode(body: Mapping[str, Any]) -> tuple[str, str]:
    """The camera role and what to solve for it, from a request body."""
    role, mode = body.get("role"), body.get("mode")
    if not isinstance(role, str) or role not in ROLE_INTRINSICS:
        raise CalibrationRefusal(400, f"role must be one of {', '.join(ROLE_INTRINSICS)}")
    if not isinstance(mode, str) or mode not in MODES:
        raise CalibrationRefusal(400, f"mode must be one of {', '.join(MODES)}")
    # Only the head camera sits on the tracked headset; a wrist camera has no position to solve.
    if role != HEAD_ROLE and mode != "intrinsic":
        raise CalibrationRefusal(400, "a wrist camera's calibration solves its intrinsics only")
    return role, mode


def parse_recording_request(body: Mapping[str, Any]) -> RecordingRequest:
    """A recording request from its JSON body; a 400 for a malformed one."""
    tool = body.get("tool")
    if tool not in (CAMERA_TOOL, GLOVE_TOOL):
        raise CalibrationRefusal(400, "tool must be camera or glove")
    # The same normalisation recording commands apply, so a calibration take is attributed like any other.
    operator = normalize_operator(body.get("operator"))
    if operator is None:
        raise CalibrationRefusal(400, "enter an operator name before recording")
    if tool == GLOVE_TOOL:
        return RecordingRequest(GLOVE_TOOL, operator)
    role, mode = _role_and_mode(body)
    return RecordingRequest(CAMERA_TOOL, operator, role, mode, parse_board(body.get("board")), _lens_model(body))


def parse_solve_request(body: Mapping[str, Any]) -> SolveRequest:
    """A solve request from its JSON body; a 400 for a malformed one."""
    role, mode = _role_and_mode(body)
    take = body.get("take")
    if take is not None and not isinstance(take, str):
        raise CalibrationRefusal(400, "take must be a path under the recording output, or null")
    model = _lens_model(body)
    latency = body.get("camera_latency_ms")
    # No lag given leaves it to the solve, which tries lags around none and keeps one only when clearly better.
    if latency is None:
        return SolveRequest(role, mode, take, 0.0, DEFAULT_LAG_SEARCH_S, parse_board(body.get("board")), model)
    # A bool is a number to Python. The range is compared as written, which is false for a NaN and never
    # converts a whole number too large for a float.
    numeric = isinstance(latency, (int, float)) and not isinstance(latency, bool)
    if not numeric or not -_MAX_LATENCY_MS <= latency <= _MAX_LATENCY_MS:
        limit = f"{_MAX_LATENCY_MS:g}"
        raise CalibrationRefusal(400, f"camera_latency_ms must be a number between -{limit} and {limit}, or null")
    return SolveRequest(role, mode, take, float(latency) / 1000.0, None, parse_board(body.get("board")), model)


def parse_install_request(body: Mapping[str, Any]) -> tuple[str, tuple[str, ...]]:
    """The operator and the parts to install, from a request body; a 400 for a malformed one."""
    operator = install_operator(body.get("operator"))
    what = body.get("what")
    named = isinstance(what, list) and bool(what) and all(isinstance(part, str) and part in PARTS for part in what)
    if not named:
        raise CalibrationRefusal(400, f"what must list one or both of {', '.join(PARTS)}")
    return operator, tuple(part for part in PARTS if part in what)


def stored_camera_roles(store: OperatorSettingsStore) -> dict[str, str | None]:
    """The camera roles of the stored operator settings, used while no station is in use; none when the
    settings cannot be read. Reads the file, so not for the event loop."""
    try:
        return dict(store.load().camera_roles)
    except (OperatorSettingsError, OSError):
        return {}


def stored_camera_type(store: OperatorSettingsStore) -> str | None:
    """The camera type of the stored operator settings, used while no station is in use; none when they name
    none or cannot be read. Reads the file, so not for the event loop."""
    try:
        return store.load().camera_type
    except (OperatorSettingsError, OSError):
        return None


def remembered_board(directory: Path) -> BoardSpec:
    """The board last used on the station; the default when none was remembered or the note is unreadable."""
    try:
        return BoardSpec.from_record(read_json_object(Path(directory) / BOARD_FILE))
    except (CalibrationFileError, BoardError, OverflowError):
        # Whatever is wrong with the note, down to a number too large to be a length, costs only the prefill.
        return BoardSpec()


def remember_board(directory: Path, spec: BoardSpec) -> None:
    """Keep the board a calibration take was recorded with, for the next time the tool opens."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_json_atomic(directory / BOARD_FILE, spec.to_record())


def live_tracking(payload: bytes | None) -> LiveTracking:
    """A tracking payload as poses, through the recorder's own conversions, so a guide sees what a take records."""
    untracked = LiveTracking(None, {side: None for side in SIDES}, {side: False for side in SIDES})
    if payload is None:
        return untracked
    try:
        values = capture_protocol.decode_tracking_frame(payload)
    except capture_protocol.TrackingPayloadError:
        return untracked
    return LiveTracking(
        head=convert_head_pose(values),
        controllers={side: convert_controller_aim_pose(values, side) for side in SIDES},
        # A hand is one the recorder can write when its wrist joint is valid, which this conversion requires.
        gloves={side: convert_hand_pose(values, side) is not None for side in SIDES},
        # Asked of the recorder's own row builders, so the guide and the take cannot disagree on what is stored.
        recorded=build_pico_controller_fields(values) is not None,
        glove_row=build_manus_glove_fields(values) is not None,
    )


def untracked_hint(tracking: LiveTracking) -> str | None:
    """What to tell the operator while no tracking row is being recorded, naming the devices that are not
    tracked; None while one is."""
    if tracking.recorded:
        return None
    lost = [side for side in SIDES if tracking.controllers[side] is None]
    missing = ["the headset"] if tracking.head is None else []
    missing += ["both controllers"] if len(lost) == len(SIDES) else [f"the {side} controller" for side in lost]
    # The recorder alone decides what a row needs; should it come to need more than these, the hint still holds.
    subject = " and ".join(missing) or "a tracking device"
    verb = "are" if len(missing) > 1 or len(lost) == len(SIDES) else "is"
    return f"{subject[0].upper()}{subject[1:]} {verb} not tracked: {ROWS_NEED_ALL_THREE}."


def described_outcome(described: Mapping[str, Any], tracking_rows: int | None = None) -> _Outcome:
    """The outcome the tool settles from, read from a take's description as the recording page gets it: the
    record ``take_outcome.describe_result`` makes, which the recording context keeps of the last take."""
    reasons = tuple(reason for reason in described.get("reasons", ()) if isinstance(reason, str))
    return _Outcome(described.get("outcome", ""), described.get("location"), reasons, tracking_rows)


def interrupted_take_waits(coordinator: Any) -> str | None:
    """Why nothing can be started while an interrupted take holds the recorder, or None when none does: what
    the operator does about it on the recording page, or that only a restart of the backend lets go of it."""
    if not interrupted_take(coordinator.snapshot().service):
        return None
    return TAKE_NEEDS_RESTART if restart_needed(coordinator) else INTERRUPTED_TAKE_WAITS


def outcome_of(result: Any) -> _Outcome:
    """A recording-service result as the outcome the tool settles from, worded once for the page and the tool:
    the recorder's own notes can hold a directory or an exception's text, and stay in the backend log."""
    rows = next((count.accepted for count in result.counts if count.source_name == PICO_CONTROLLER_SOURCE), None)
    return described_outcome(take_outcome.describe_result(result), rows)


def _no_guide(reason: str) -> dict[str, Any]:
    """The guide of a take that has no live guidance, with why; the page reads ``ready`` and ``hints`` always."""
    return {"available": False, "unavailable_reason": reason, "ready": False, "hints": []}


#: The hand guide's hint that a glove sends no joints, by glove.
_GLOVE_HINTS = {side: HandViewGuide.GLOVE_HINT.format(side=side) for side in SIDES}
#: The guides' own hints about a device, untracked or silent. A guide's record is of the tracking sample that
#: came with its last picture, and a poll can bring a newer sample with no new picture: the service says what
#: the newest one shows in their place.
_DEVICE_HINTS = frozenset(
    {
        HEAD_TRACKING_HINT,
        HandViewGuide.HEADSET_HINT,
        *(HandViewGuide.CONTROLLER_HINT.format(side=side) for side in SIDES),
        *_GLOVE_HINTS.values(),
    }
)
#: What each tool's guide says while it counts nothing.
_NOT_COUNTED = {CAMERA_TOOL: VIEWS_NOT_COUNTED, GLOVE_TOOL: HANDS_NOT_COUNTED}


def _counted(request: RecordingRequest, tracking: LiveTracking) -> bool:
    """Whether the take stores what its guide counts from, for the moment of a tracking sample. A picture of
    any other moment is looked at and credited nothing."""
    if request.tool == GLOVE_TOOL:
        # A hand can be labelled only in a frame the take holds both rows for.
        return tracking.recorded and tracking.glove_row
    # A position is solved from the frames that have a head pose, and the guide counts one set of views for
    # both parts. A take for the intrinsics alone is solved from every frame.
    return request.mode == "intrinsic" or tracking.recorded


def _follows_head_track(request: RecordingRequest) -> bool:
    """Whether a take's guide reads the head's motion from every head pose that arrives: the camera tool's,
    where the camera's position is solved. One pose per picture is too coarse to tell a head whose position
    is lost from one that is tracked, since both move little between two pictures' poses."""
    return request.tool == CAMERA_TOOL and request.mode != "intrinsic"


def head_track(
    request: RecordingRequest, samples: Sequence[TrackingSlot], anchor: tuple[float, int], after: float
) -> list[tuple[float, np.ndarray]]:
    """The head poses of tracking samples as the camera guide takes its head track: ``(seconds, pose)`` pairs,
    oldest first, on the clock the guide is given the time of each picture on.

    ``samples`` are the tracking samples that arrived since the last look, oldest first. Each is placed by
    the capture server's own time, since arrivals bunch: ``anchor`` says where one capture time lies on the
    guide's clock (seconds there, and that capture time in nanoseconds), and is the same for a whole take, so
    the spacing of two poses is their capture spacing across looks as within one. Only a moment the take
    stores counts, as for the pose that goes with the picture. Times rise strictly from ``after``, the time
    of the last pose handed over before: a sample the capture server stamped no later than the one before it
    is left out. Decodes every sample, so it is for a worker thread.
    """
    anchored_seconds, anchored_ns = anchor
    track: list[tuple[float, np.ndarray]] = []
    for sample in samples:
        tracking = live_tracking(sample.payload)
        if tracking.head is None or not _counted(request, tracking):
            continue
        # The difference is taken in whole nanoseconds: capture times are large numbers a float would round.
        seconds = anchored_seconds + (sample.capture_time_ns - anchored_ns) / 1e9
        if seconds > after:
            track.append((seconds, tracking.head))
            after = seconds
    return track


def _with_controller_dots(picture: np.ndarray, record: Mapping[str, Any], scale: float = 1.0) -> np.ndarray:
    """A copy of the head camera's picture with a dot where each controller appears in it. ``scale`` is the
    size of ``picture`` over the size the record's pixels are of, for a picture that was shrunk to be sent:
    a pixel centre moves as ``camera_model.resampled_K`` moves the principal point."""
    shown = picture.copy()
    radius = max(4, round(min(picture.shape[:2]) / 60))
    for side in SIDES:
        hand = record["hands"][side]
        # A controller outside the picture has a pixel too; only one inside it can be drawn.
        if hand["in_view"]:
            u, v = hand["pixel"]
            centre = (round((u + 0.5) * scale - 0.5), round((v + 0.5) * scale - 0.5))
            cv2.circle(shown, centre, radius, _SIDE_COLOURS[side], -1, cv2.LINE_AA)
    return shown


def _intrinsics_figures(record: Mapping[str, Any]) -> dict[str, Any]:
    """A solved intrinsics record as the figures the result page shows."""
    K = record["K"]
    return {
        "rms_px": record["rms_calibrate_camera"],
        "fx": K[0][0],
        "fy": K[1][1],
        "cx": K[0][2],
        "cy": K[1][2],
        "model": record.get("model"),
        "dist_coeffs": list(record["dist_coeffs"]),
        "views_used": record["num_views_used"],
        "views_removed": record["num_views_outlier_removed"],
        "image_size_wh": list(record["image_size_wh"]),
        # How far from the optical axis a corner the solve used was seen, and where the picture's own corner
        # lies under the solved model: the model is an extrapolation between the two.
        "field_angle_deg": {
            "seen": record.get("max_field_angle_deg"),
            "picture_corner": record.get("picture_corner_angle_deg"),
        },
    }


def _extrinsics_figures(record: Mapping[str, Any]) -> dict[str, Any]:
    """A solved head-camera extrinsics record as the figures the result page shows."""
    # The headset frame is forward, left, up, so the translation's rows are the camera's place in those words.
    forward, left, up = (1000.0 * record["T_headset_camera"][axis][3] for axis in range(3))
    search = record["camera_latency_search"]
    return {
        # The lag the head poses were looked up under, and whether the solve found it or was given it.
        "camera_lag_ms": 1000.0 * record["camera_latency_s"],
        "camera_lag_found": search is not None and bool(search["adopted"]),
        "best_method": record["best_method"],
        "position_spread_mm": 1000.0 * board_position_spread_m(record),
        "pnp_rms_px": record["mean_pnp_reproj_rms_px"],
        "views": record["n_views"],
        "camera_position_mm": {"forward": forward, "left": left, "up": up},
        "head_rotation_deg": dict(record["headset_inter_frame_rotation_deg"]),
    }


def _install_decision(part: Mapping[str, Any] | None, unsolved: str) -> dict[str, Any]:
    """Whether the grade's policy lets one part be installed, and why not; a part not solved never is."""
    if part is None:
        return {"allowed": False, "reason": unsolved}
    return {"allowed": bool(part["installable"]), "reason": part["not_installable_reason"]}


def solve_result(result: CameraCalibrationResult, images: int) -> dict[str, Any]:
    """A finished solve as the page reads it; ``images`` is how many picked frames can be shown."""
    grade = result.grade
    intrinsics, extrinsics = grade["intrinsics"], grade["extrinsics"]
    # Set only when a run of both parts solved the intrinsics and could not solve the extrinsics.
    problem = getattr(result, "extrinsics_problem", None)
    figures = {
        "intrinsics": None if result.intrinsics is None else _intrinsics_figures(result.intrinsics),
        "extrinsics": None if result.extrinsics is None else _extrinsics_figures(result.extrinsics),
        "extrinsics_problem": problem,
        "grade": {
            "overall": grade["overall"],
            "intrinsics": None if intrinsics is None else intrinsics["grade"],
            "extrinsics": None if extrinsics is None else extrinsics["grade"],
            # A run that solved no intrinsics assessed no field of view, and says so.
            "field_of_view": field_of_view_line(None) if intrinsics is None else intrinsics["field_of_view"],
            "feedback": list(grade["feedback"]),
        },
        "install": {
            "intrinsics": _install_decision(intrinsics, "the intrinsics were not solved in this run"),
            "extrinsics": {
                **_install_decision(
                    extrinsics, problem or "the camera's position on the headset was not solved in this run"
                ),
                # A position solved in the same run as intrinsics is only right under them: both are installed.
                "with_intrinsics": extrinsics is not None and bool(extrinsics.get("with_intrinsics")),
            },
        },
        "picks": {"wanted": result.picks["targets"], "found": result.picks["found"], "images": images},
        "log": list(result.log),
    }
    return finite(figures)


#: The files whose poses come from the tracking: a head-camera position and the wrist offsets. One that does
#: not say it was made with this application's tracking is listed with why it is not built on.
_POSE_FILES = frozenset({HEAD_EXTRINSICS, WRIST_OFFSETS})

#: What an install says, and the position's file row after it, when head-camera intrinsics went in over a
#: position another solve made: the position's poses were fitted through the lens calibration it replaced.
POSITION_UNDER_OTHER_LENS = (
    f"{HEAD_EXTRINSICS} was solved under another lens calibration than the one now installed: "
    "run the headset calibration again for the position"
)


def _file_row(
    described: Mapping[str, Any],
    camera: Any = None,
    record: Mapping[str, Any] | None = None,
    outlived: str | None = None,
) -> dict[str, Any]:
    """One calibration file as the overview lists it: the store's facts, its headline figure as ``quality``,
    the camera its solve stamped it with, when it names one, and why a file whose content is ``record`` is
    not built on (``problem``): it is written in a newer layout than this software reads, it is a file of
    poses that does not say which tracking made it, or it is the position ``outlived`` holds, whose lens
    calibration was replaced under it."""
    row = {key: described[key] for key in ("name", "present", "readable", "calibrated_at") if key in described}
    quality = {key: value for key, value in described.items() if key not in row}
    # A date written by hand can hold text no reply can be encoded with; the file is then shown without one.
    if not sendable(row.get("calibrated_at")):
        row.pop("calibrated_at", None)
    if sendable(camera):
        row["camera"] = camera
    problem = None
    if record is not None:
        # No reader here takes a file of a newer layout, whatever kind of file it is. Then: a lens is a lens
        # whoever solved it; only poses are tied to the tracking they were measured against.
        problem = provenance.layout_problem(record, row["name"])
        if problem is None and row["name"] in _POSE_FILES:
            problem = pose_source_problem(record, row["name"])
        # Which tracking made it comes first: a position for other poses is wrong under any lens calibration.
        if problem is None and outlived is not None and row["name"] == HEAD_EXTRINSICS:
            problem = POSITION_UNDER_OTHER_LENS if _as_text(record) == outlived else None
    if problem is not None:
        row["problem"] = problem
    # The same names and units the solve's own result uses, so the page shows one vocabulary.
    if "rms_calibrate_camera" in quality:
        quality["rms_px"] = quality.pop("rms_calibrate_camera")
    if "board_position_std_norm_m" in quality:
        spread_mm = 1000.0 * quality.pop("board_position_std_norm_m")
        # The largest lengths a float holds overflow once they are millimetres, and JSON has no infinity.
        if math.isfinite(spread_mm):
            quality["position_spread_mm"] = spread_mm
    return {**row, "quality": quality} if quality else row


def _as_text(record: Mapping[str, Any]) -> str:
    """A calibration record as text that is the same for the same content, to tell one file's content from
    another's with."""
    return json.dumps(record, sort_keys=True)


def _installed_files(directory: Path, outlived: str | None = None) -> list[dict[str, Any]]:
    """Every calibration file as the overview lists it; ``outlived`` is the content of a head-camera position
    whose lens calibration was replaced under it, None when there is none. File work, for a worker thread."""
    rows = []
    for described in station_store.installed(directory):
        record = None
        # The store says what a file is worth, not which camera its solve stamped it with or which tracking
        # its poses came from; read for those alone.
        if described.get("readable"):
            try:
                record = read_json_object(Path(directory) / described["name"])
            except CalibrationFileError:
                # Replaced or removed since the store read it: the row stands, without either.
                pass
        rows.append(_file_row(described, None if record is None else record.get("camera"), record, outlived))
    return rows


def _installed_lenses(directory: Path) -> dict[str, Intrinsics]:
    """The lens file installed for each camera role that has a readable one; file work, for a worker thread.
    A role whose file is missing or unreadable is left out: the files' own rows say that."""
    lenses = {}
    for role, name in ROLE_INTRINSICS.items():
        try:
            lenses[role] = load_intrinsics(Path(directory) / name)
        except CalibrationFileError:
            continue
    return lenses


def _ledger_rows(ledger: Mapping[str, Any]) -> dict[str, Any]:
    """The ledger as the page reads it: who last installed each kind of calibration, when, and which of its
    files that install left unchanged. The file can be edited by hand, so only what has the expected shape,
    and can be sent at all, is passed on."""
    rows = {}
    for kind, entry in ledger.items():
        if not sendable(kind) or not isinstance(entry, dict):
            continue
        files = entry.get("files") if isinstance(entry.get("files"), list) else []
        rows[kind] = {
            **{key: entry[key] for key in ("date", "at", "operator") if sendable(entry.get(key))},
            # Only the names the station keeps: whatever else a hand wrote there names no file of it.
            "files": [name for name in files if name in station_store.CALIBRATION_FILES],
        }
        # The entry's files that its last install found already installed and left as they were, so the page
        # does not read the note as a calibration that was made.
        noted = entry.get("unchanged") if isinstance(entry.get("unchanged"), list) else []
        unchanged = [name for name in rows[kind]["files"] if name in noted]
        if unchanged:
            rows[kind]["unchanged"] = unchanged
    return rows


class CalibrationService:
    """One station's calibration tools: at most one calibration recording and one camera solve at a time.

    It is also what the other calibration route modules ask: the glove tool's
    (``calibration_common.CalibrationHost``) the calibration directory, the camera of a role, whether a take
    is being written, which take a tool means, and to make an install reach the takes recorded next; the
    rectification tool's (``rectification_service.RectificationHost``) a camera's live picture besides.
    """

    def __init__(
        self,
        *,
        context: Any,
        monitor: Any,
        stations: Any,
        setup_gate: Callable[..., str | None],
        calibration_dir: Callable[[], Path],
        output_root: Path,
        stored_roles: Callable[[], Mapping[str, str | None]] = dict,
        stored_camera_type: Callable[[], str | None] = lambda: None,
        streams: StreamsState | None = None,
        session_files: SessionFiles | None = None,
        decoded_frames: NewestFrames | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], datetime] = datetime.now,
        watch_seconds: float = _WATCH_SECONDS,
    ) -> None:
        """``context`` is the recording context (its coordinator records the take, its ``revision`` tells
        viewers of a change), ``monitor`` the capture monitor (live pictures and tracking), ``stations`` the
        station service, and ``setup_gate`` the setup service's ``block_reason``. ``calibration_dir`` is
        read at each use: it is an environment setting. ``stored_roles`` and ``stored_camera_type`` read the
        operator settings' camera roles and camera type from their file, for when no station is in use.
        ``streams`` is what the launcher did to each camera's stream in this run; none means it reported
        nothing, and no camera's video is taken for corrected. ``session_files`` are the files every session
        of a run that corrects a camera carries, looked for before a take; ``decoded_frames`` holds the newest
        decoded picture of each camera the recorder is fed over LiveKit, which the live guide looks at for a
        camera the capture server does not deliver. Without one the service keeps its own, which nothing
        feeds."""
        self._context = context
        self._monitor = monitor
        self._stations = stations
        self._setup_gate = setup_gate
        self._calibration_dir = calibration_dir
        self._output_root = Path(output_root)
        self._read_stored_roles = stored_roles
        self._read_stored_camera_type = stored_camera_type
        self._streams = streams if streams is not None else StreamsState()
        self._session_files = session_files
        self._decoded_frames = decoded_frames if decoded_frames is not None else NewestFrames(monotonic)
        self._monotonic = monotonic
        self._wall_clock = wall_clock
        self._watch_seconds = watch_seconds
        self._stored_roles: dict[str, str | None] = {}
        self._stored_camera_type: str | None = None
        # The recording output with its links resolved, as the last take resolution found it.
        self._resolved_root: Path | None = None
        self._recording: _Recording | None = None
        # True from a start request's admission until its take is recording or refused.
        self._starting = False
        self._swap: _TaskSwap | None = None
        #: The take each tool's last recording saved, by tool, relative to the recording output.
        self._last_take: dict[str, str] = {}
        #: The camera take kept last, with what it was recorded for; a glove take kept after it leaves it be.
        self._last_camera_take: dict[str, Any] | None = None
        #: The content of the head-camera position that intrinsics were installed over without it, so its file
        #: row says so for as long as that file stays. Kept in memory: a restart forgets it.
        self._outlived_position: str | None = None
        self._job: _Job | None = None
        # True while a solve request is being prepared, before its job exists.
        self._preparing = False
        self._watcher: asyncio.Task[None] | None = None
        # Requests' work under way, held here because the event loop keeps only weak references to tasks.
        self._owned_tasks: set[asyncio.Future[Any]] = set()

    # --- what the station is -----------------------------------------------------------------------------

    def calibration_dir(self) -> Path:
        """The calibration directory, resolved now. It is the backend's, set by its environment: every station
        of the registry put in use here shares it."""
        return self._calibration_dir()

    def camera_for(self, role: str) -> str | None:
        """The camera the station in use assigns to a role; with no station in use, the one the stored
        operator settings assign."""
        selected = self._stations.registry.selected
        roles = selected.camera_roles if selected is not None else self._stored_roles
        return roles.get(role)

    async def refresh_roles(self) -> None:
        """Read the stored camera roles and camera type again. They live in a file, so the read leaves the
        event loop; they only matter while no station is in use."""
        if self._stations.registry.selected is None:
            roles, camera_type = await asyncio.to_thread(
                lambda: (self._read_stored_roles(), self._read_stored_camera_type())
            )
            self._stored_roles, self._stored_camera_type = dict(roles), camera_type

    def roles_held(self) -> AbstractAsyncContextManager[str | None]:
        """Hold the camera roles as they are while a calibration is installed, as the station service holds
        them: entered, it answers why nothing may be installed now, or None."""
        return self._stations.roles_held()

    def default_model(self) -> str:
        """The lens model a solve uses when its request names none: the one the lens of the station's camera
        type needs. With no station in use, the stored operator settings name the type."""
        selected = self._stations.registry.selected
        return default_model(selected.camera_type if selected is not None else self._stored_camera_type)

    def live_picture(self, camera: str | None) -> Any | None:
        """The newest picture the backend holds of a camera, or None: no camera, one that reaches the page
        over LiveKit, or a picture too old to call live."""
        slot = self._monitor.preview.camera(camera) if camera is not None else None
        if slot is None or self._monotonic() - slot.received_monotonic > _LIVE_SECONDS:
            return None
        return slot

    def _picture_notes(self, role: str, camera: str | None, lens: Intrinsics | None) -> dict[str, str | None]:
        """What Set up says before a take when ``camera`` sends another size of picture than its installed
        lens file was solved at: ``lens`` for a take that solves the lens, which would replace that file, and
        ``position`` for a take of the position alone, which builds on it. Each None when there is nothing to
        say: no such file, a file solved for another camera, a size that is not known, or the same size."""
        nothing: dict[str, str | None] = {"lens": None, "position": None}
        # The size the capture session says the camera sends, which is the size a take records.
        name, size = ROLE_INTRINSICS[role], self._monitor.camera_size(camera)
        # A corrected picture has the size its rectification gave it, not the lens's; that case has its own words.
        corrected = self._streams.rectified(camera) or streams_unknown(self._streams)
        if lens is None or size is None or corrected:
            return nothing
        # A file solved for another camera is replaced whatever its size; that is said of the file itself.
        if other_camera_problem(lens.record, camera, name) is not None:
            return nothing
        return {
            "lens": picture_size_note(lens, size, name, lens_solved=True),
            # Only the head camera has a position to solve.
            "position": picture_size_note(lens, size, name, lens_solved=False) if role == HEAD_ROLE else None,
        }

    def _cameras(self) -> list[tuple[str, str | None, bool]]:
        """Every role with the camera filling it and whether that camera has a live picture."""
        cameras = {role: self.camera_for(role) for role in ROLE_INTRINSICS}
        return [(role, camera, self.live_picture(camera) is not None) for role, camera in cameras.items()]

    # --- which take a tool means ---------------------------------------------------------------------------

    def take_in_progress(self) -> str | None:
        """Why no solve may start now because the recorder is writing a take, else None."""
        snapshot = self._context.coordinator.snapshot()
        service = snapshot.service
        # An interrupted take is still the recorder's episode, but nothing is writing it.
        writing = service is not None and service.episode is not None and not interrupted_take(service)
        return TAKE_BEING_WRITTEN if writing or snapshot.active_operation is not None else None

    def resolve_take(self, take: str | None, tool: str) -> Path:
        """The finalized episode directory a take names, relative to the recording output; ``None`` means the
        take the last recording of ``tool`` saved. Looks at the filesystem and reads no recorder state, so it
        may be called from a worker thread."""
        if take is None:
            take = self._last_take.get(tool)
            if take is None:
                raise CalibrationRefusal(404, RECORD_A_TAKE_FIRST)
        # A NUL or an over-long name makes the path calls raise instead of answering.
        if not isinstance(take, str) or take.strip() == "" or "\x00" in take or len(take) > _MAX_TAKE_CHARS:
            raise CalibrationRefusal(400, "take must be a path under the recording output")
        try:
            return self._recorded_episode(self._output_root.resolve(), take)
        except (OSError, RuntimeError, UnicodeEncodeError):
            # A name the filesystem will not even look up is not a take, and the cause is not the caller's to
            # read. Resolving raises RuntimeError for a loop of links and UnicodeEncodeError for half of a
            # surrogate pair, neither of them an OSError.
            raise CalibrationRefusal(404, NOT_A_TAKE) from None

    def _recorded_episode(self, base: Path, take: str) -> Path:
        """The finalized episode ``take`` names under the resolved output ``base``; refused otherwise."""
        target = (base / take).resolve()
        # Resolved first, so a traversal, an absolute path and a link out of the output are all caught here.
        if base not in target.parents:
            raise CalibrationRefusal(400, "the take is outside the recording output")
        parts = target.relative_to(base).parts
        # A copy made from a recording has other times or other pixels than the cameras delivered. Compared
        # without regard to case: on a disk that ignores it, another spelling names the same folder of copies.
        if any(part.casefold().endswith(DERIVED_SUFFIXES) for part in parts):
            raise CalibrationRefusal(400, "choose the take as recorded, not an aligned or rectified copy of it")
        if _PENDING_DIR.fullmatch(target.name):
            raise CalibrationRefusal(409, TAKE_NOT_FINISHED)
        hidden = any(part.startswith(".") for part in parts)
        if hidden or not EPISODE_DIR.fullmatch(target.name) or not (target / "zarr.json").is_file():
            raise CalibrationRefusal(404, NOT_A_TAKE)
        self._resolved_root = base
        return target

    def take_name(self, episode_dir: Path) -> str:
        """An episode directory as the page names it: its path relative to the recording output."""
        for root in (self._resolved_root, self._output_root):
            if root is not None and root in Path(episode_dir).parents:
                return Path(episode_dir).relative_to(root).as_posix()
        # Never the whole path: a name that leads nowhere is refused later, a directory is not shown.
        return Path(episode_dir).name

    # --- the calibration recording ---------------------------------------------------------------------------

    async def _owned(self, work: Coroutine[Any, Any, Any]) -> Any:
        """Run a request's work as a task of its own: a page that closes its request must not leave a take
        started and untracked, or a task text replaced."""
        task = asyncio.ensure_future(work)
        self._owned_tasks.add(task)
        task.add_done_callback(self._owned_tasks.discard)
        return await asyncio.shield(task)

    async def start_recording(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Start a calibration take and answer with the recording's status."""
        request = parse_recording_request(body)
        self.settle()
        recording = self._recording
        # Claimed before the first await, so a second request cannot start a take beside this one.
        if self._starting or (recording is not None and recording.phase == RECORDING):
            raise CalibrationRefusal(409, ALREADY_RECORDING)
        self._starting = True
        return await self._owned(self._start(request))

    async def _start(self, request: RecordingRequest) -> dict[str, Any]:
        """Check that the take may start, start it, and begin following it."""
        try:
            await self.refresh_roles()
            self._refuse_unless_recorder_free()
            # A missing calibration file never holds the take that produces it, and neither does a station's
            # requirement of a device this tool does not record with; everything else holds as usual.
            unused = frozenset(TRACKING_DEVICES) - TOOL_DEVICES[request.tool]
            held = self._setup_gate(ignore=CALIBRATION_ITEMS, unused_devices=unused)
            if held is not None:
                raise CalibrationRefusal(409, bounded(held))
            camera = self._camera_to_record(request)
            model = self._model_for(request.mode, request.model)
            if model is not None:
                self._refuse_lens_of_corrected_video(camera)
            directory = self.calibration_dir()
            head = await asyncio.to_thread(self._take_prerequisites, request, camera, directory)
            # The files were read off the loop; the recorder may have started something meanwhile.
            self._refuse_unless_recorder_free()
            recording = await self._begin_take(request, camera, head, model)
            self._recording = recording
        finally:
            self._starting = False
            # Also after a refused start whose task text could not be put back at once.
            self._watch_if_needed()
        if request.board is not None:
            await self._remember_board(request.board)
        await self._look(recording)
        return self._status(recording)

    def _refuse_unless_recorder_free(self) -> None:
        """Refuse while the recorder cannot take a new take, or still carries the last calibration task text."""
        waits = interrupted_take_waits(self._context.coordinator)
        if waits is not None:
            raise CalibrationRefusal(409, waits)
        blocked = self.take_in_progress()
        # A task text not yet put back would be taken for the operator's own and restored in its place.
        if blocked is not None or self._swap is not None:
            raise CalibrationRefusal(409, blocked or TAKE_BEING_WRITTEN)

    def _model_for(self, mode: str | None, named: str | None) -> str | None:
        """The lens model a take or a solve of ``mode`` is for: the one its request names, else the camera
        type's default. None where no lens is solved: a position alone, and the glove tool's take."""
        if mode is None or mode == "extrinsic":
            return None
        return named or self.default_model()

    def _refuse_lens_of_corrected_video(self, camera: str) -> None:
        """Refuse (409) a lens take or a lens solve of a camera whose video this run corrects, or may correct
        for all the backend was told: a lens solved from video the bridge has already corrected describes no
        lens."""
        if self._streams.rectified(camera):
            raise CalibrationRefusal(409, RECTIFIED_NOW)
        # A report that could not be read is not a report of no correction.
        if streams_unknown(self._streams):
            raise CalibrationRefusal(409, RECTIFIED_UNKNOWN)

    def _camera_to_record(self, request: RecordingRequest) -> str:
        """The camera the take is for, refused unless the station assigns one and the session offers it."""
        role = request.role or HEAD_ROLE
        camera = self.camera_for(role)
        if camera is None:
            raise CalibrationRefusal(409, f"no camera is assigned to the {ROLE_PHRASES[role]} role")
        offered = self._monitor.offered_camera_names()
        if offered is None or camera not in offered:
            raise CalibrationRefusal(409, bounded(f"camera {camera!r} is not offered by the capture session"))
        return camera

    def _take_prerequisites(
        self, request: RecordingRequest, camera: str, directory: Path
    ) -> tuple[Intrinsics, np.ndarray] | None:
        """What a take needs from the disk before it starts: the files its session will carry of this run's
        rectification, and the installed calibration it builds on; file work, for a worker thread."""
        # Asked before the recorder is: its own refusal of a session over a missing file names the directory.
        missing = None if self._session_files is None else self._session_files.ensure()
        if missing is not None:
            raise CalibrationRefusal(409, missing)
        return self._installed_prerequisites(request, camera, directory)

    def _installed_prerequisites(
        self, request: RecordingRequest, camera: str, directory: Path
    ) -> tuple[Intrinsics, np.ndarray] | None:
        """The installed calibration a take of ``camera`` builds on, refused when it is missing or was solved
        for another camera; file work, for a worker thread. The glove tool's guide projects with the head
        camera as this run's pictures show it, which is returned with its pose."""
        glove = request.tool == GLOVE_TOOL
        # A take that solves the intrinsics itself builds on nothing installed.
        if not glove and request.mode != "extrinsic":
            return None
        why = CALIBRATE_HEADSET_FIRST if glove else INTRINSICS_FIRST
        try:
            # The position is solved against the installed camera matrix; the glove tool looks through both
            # head files.
            intrinsics = load_intrinsics(directory / HEAD_INTRINSICS)
            stamps = [other_camera_problem(intrinsics.record, camera, HEAD_INTRINSICS)]
            headset_camera = None
            if glove:
                # One read: the stamps checked are those of the file the pose came from, whatever replaces it.
                headset_camera, position = load_headset_extrinsics_with_record(directory / HEAD_EXTRINSICS)
                stamps.append(other_camera_problem(position, camera, HEAD_EXTRINSICS))
                stamps.append(pose_source_problem(position, HEAD_EXTRINSICS))
        except CalibrationFileError as exc:
            raise CalibrationRefusal(409, bounded(f"{why}: {exc}")) from None
        elsewhere = next(filter(None, stamps), None)
        if elsewhere is not None:
            raise CalibrationRefusal(409, bounded(f"{why}: {elsewhere}"))
        if not glove:
            return None
        try:
            # A picture the bridge corrected is one of the corrected camera, which the lens's numbers do not fit.
            corrected = self._streams.corrected_camera(camera)
        except CalibrationFileError as unusable:
            raise CalibrationRefusal(
                409, bounded(f"this camera's video is being corrected, and {unusable}")
            ) from None
        return (intrinsics if corrected is None else corrected), headset_camera

    async def _begin_take(
        self, request: RecordingRequest, camera: str, head: tuple[Intrinsics, np.ndarray] | None, model: str | None
    ) -> _Recording:
        """Put the calibration task text in place and start the take, exempt from the capture checks; the
        operator's text goes back if the start is refused."""
        coordinator = self._context.coordinator
        # Readiness is the coordinator's to ask, after what it does before a take, which may change it. A
        # take it holds is refused below in its own sentence, and the task text goes back.
        before = coordinator.snapshot().context
        what = GLOVE_PHRASE if request.tool == GLOVE_TOOL else ROLE_PHRASES[request.role]
        swap = _TaskSwap(f"Calibration: {what}", before.task_text, before.task_details)
        try:
            coordinator.set_task(swap.calibration_text, task_details="")
        except CoordinatorBusyError as exc:
            raise CalibrationRefusal(409, self._recorder_refusal(exc, "started", TAKE_NOT_STARTED)) from None
        self._swap = swap
        # The coordinator announces no task change of its own; viewers are sent one when this advances.
        self._context.revision += 1
        try:
            # Exempt, for every take either tool starts: a board waved at one camera and hands held still are
            # what the capture checks reject or set aside. The flag is this code's own: no request names it.
            # It is held only by what its tool records with: said with the take, for whoever gates it.
            episode = await coordinator.start_episode(
                request.operator, exempt_from_capture_checks=True, devices=TOOL_DEVICES[request.tool]
            )
        except Exception as exc:  # noqa: BLE001 -- a refusal or a full disk: the task text must go back
            self._restore_task()
            raise CalibrationRefusal(
                409, bounded(self._recorder_refusal(exc, "started", TAKE_NOT_STARTED))
            ) from None
        # The head track is of the take: what arrived before it began is not handed to its guide.
        newest = self._monitor.preview.tracking()
        return _Recording(
            request=request,
            camera=camera,
            episode_id=episode.episode_id,
            pending_path=Path(episode.pending_path),
            started=self._monotonic(),
            model=model,
            head=head,
            guide_record=_no_guide("waiting for the first live picture"),
            track_handed=None if newest is None else newest.sequence,
        )

    def _recorder_refusal(self, exc: Exception, doing: str, otherwise: str) -> str:
        """The sentence for a take the recorder would not have ``doing`` (started, ended), as the recording page
        words a refused command. What was raised names recorder states, ids and directories: it goes to the log."""
        # A refusal on purpose is an expected answer; anything else is a fault and keeps its traceback.
        expected = isinstance(exc, RECORDER_REFUSALS)
        level = logging.WARNING if expected else logging.ERROR
        logger.log(level, "A calibration take could not be %s: %s", doing, exc, exc_info=not expected)
        return refusal_sentence(self._context.coordinator, exc, otherwise)

    async def _remember_board(self, spec: BoardSpec) -> None:
        """Keep the take's board for the station. A note that cannot be written costs a prefilled form, so it
        is logged and the take goes on."""
        try:
            await asyncio.to_thread(remember_board, self.calibration_dir(), spec)
        except OSError:
            logger.warning("The calibration board could not be remembered", exc_info=True)

    def _restore_task(self) -> None:
        """Put the operator's task text back, once the recorder lets it be changed."""
        swap = self._swap
        if swap is None:
            return
        coordinator = self._context.coordinator
        # A task the operator set since the take ended is theirs, and stands.
        if coordinator.snapshot().context.task_text != swap.calibration_text:
            self._swap = None
            return
        try:
            coordinator.set_task(swap.task_text, task_details=swap.task_details)
        except CoordinatorBusyError:
            # The take is still being finished; the next look at it tries again.
            return
        self._swap = None
        self._context.revision += 1

    def settle(self) -> None:
        """Bring the recording up to date with the recorder: notice a take that ended without this service,
        and put the operator's task text back once no calibration take is recording. Answers from memory, on
        the event loop; the recording page calls it before it reads the task text or starts a take, so a
        calibration take ended there never lends its task text to the next take."""
        recording = self._recording
        if recording is not None and recording.phase == RECORDING and not recording.ending:
            self._notice_ending(recording)
        # While a start is in flight the calibration text is in place on purpose.
        if not self._starting and (recording is None or recording.phase != RECORDING):
            self._restore_task()

    def _notice_ending(self, recording: _Recording) -> None:
        """Settle a take that is no longer being recorded, from what the recorder says became of it."""
        service = self._context.coordinator.snapshot().service
        current = service.episode.episode_id if service is not None and service.episode is not None else None
        if current == recording.episode_id:
            # Still the recorder's take. One that was interrupted waits there for the operator, not for this tool.
            if interrupted_take(service):
                self._finish(recording, FAILED, problem=self._interrupted())
            return
        outcome = self._recorded_outcome(recording, service)
        if outcome is None:
            self._finish(recording, FAILED, problem=OUTCOME_UNKNOWN)
        else:
            self._apply_outcome(recording, outcome)

    def _recorded_outcome(self, recording: _Recording, service: Any) -> _Outcome | None:
        """What the recorder says became of the take, or None when nothing remembers it."""
        result = service.last_result if service is not None else None
        if result is not None and result.episode_id == recording.episode_id:
            return outcome_of(result)
        last = self._context.last_result
        if last is not None and last.get("episode_id") == recording.episode_id:
            # The page's record of the last take is the same description, less the count of tracking rows.
            return described_outcome(last)
        return None

    def _apply_outcome(self, recording: _Recording, outcome: _Outcome) -> None:
        """Settle the recording from a take's outcome: saved when it was kept, failed with why otherwise."""
        if outcome.word == take_outcome.KEPT and outcome.location is not None:
            # Named as the recording page names it: relative to the recording output, with no directory above.
            take = outcome.location
            request = recording.request
            self._last_take[request.tool] = take
            if request.tool == CAMERA_TOOL:
                # Kept with what it was recorded for, so the page can solve it as it was meant however many
                # glove takes were recorded since.
                self._last_camera_take = {
                    "take": take,
                    "role": request.role,
                    "mode": request.mode,
                    "model": recording.model,
                }
            self._finish(recording, SAVED, take=take)
            return
        problem = _ENDINGS.get(outcome.word, NOT_KEPT)
        if outcome.word == take_outcome.REJECTED_DATA_KEPT and self._without_tracking(recording, outcome):
            # The integrity check names a source with no rows, which says nothing to an operator; this says why.
            problem = f"{NO_TRACKING_RECORDED}; {DATA_KEPT}"
        # An interrupted take waits on the recording page, which says why beside the buttons that resolve it.
        if outcome.word == take_outcome.INTERRUPTED:
            self._finish(recording, FAILED, problem=self._interrupted())
            return
        # Any other take's reasons are the recording page's own sentences, so the tool and the page never disagree.
        self._finish(recording, FAILED, problem=with_sentences(problem, outcome.reasons))

    def _interrupted(self) -> str:
        """What is said of the tool's own take once it was interrupted: where it is resolved, or that only a
        restart of the backend lets go of it."""
        return TAKE_NEEDS_RESTART if restart_needed(self._context.coordinator) else TAKE_INTERRUPTED

    @staticmethod
    def _without_tracking(recording: _Recording, outcome: _Outcome) -> bool:
        """Whether the take holds no tracking row: by the recorder's own count, else by what the polls saw."""
        if outcome.tracking_rows is not None:
            return outcome.tracking_rows == 0
        return recording.polls_with_row == 0 and recording.polls_without_row > 0

    def _finish(
        self, recording: _Recording, phase: str, *, take: str | None = None, problem: str | None = None
    ) -> None:
        """Record how the take ended. The last guidance stays to be read; the picture is dropped, since
        every later status would carry it again."""
        recording.phase, recording.take, recording.problem = phase, take, problem
        recording.ended = self._monotonic()
        recording.preview = None

    def _unsettled(self) -> bool:
        """Whether a calibration take is recording, or its task text still stands in for the operator's."""
        recording = self._recording
        return self._swap is not None or (recording is not None and recording.phase == RECORDING)

    def _watch_if_needed(self) -> None:
        """Start following the take, unless something already does or nothing is left to follow."""
        if self._unsettled() and (self._watcher is None or self._watcher.done()):
            self._watcher = asyncio.create_task(self._watch())

    async def _watch(self) -> None:
        """Follow the take while no page polls it: a take ended from another page still gets settled, and
        the operator's task text put back."""
        while self._unsettled():
            await asyncio.sleep(self._watch_seconds)
            self.settle()

    async def poll_recording(self, have: str | None = None) -> dict[str, Any]:
        """Where the calibration recording stands, after looking at the newest live picture. ``have`` is the
        ``seq`` of the picture the page already holds: when that is still the newest, its JPEG is not sent
        again."""
        recording = self._recording
        if recording is None:
            raise CalibrationRefusal(404, NO_RECORDING)
        self.settle()
        if recording.phase == RECORDING and not recording.ending:
            await self._look(recording)
        status = self._status(recording)
        preview = status["preview"]
        # Asked for several times a second: a picture that did not change since is named, not sent.
        if preview is not None and have is not None and preview["seq"] == have:
            status["preview"] = {key: value for key, value in preview.items() if key != "jpeg"}
        return status

    async def stop_recording(self) -> dict[str, Any]:
        """Stop the calibration take and keep it."""
        return await self._owned(self._end_take(discard=False))

    async def cancel_recording(self) -> dict[str, Any]:
        """Discard the calibration take."""
        return await self._owned(self._end_take(discard=True))

    async def _end_take(self, *, discard: bool) -> dict[str, Any]:
        """End the take through the recorder and settle the recording from the result."""
        recording = self._recording
        if recording is None or recording.phase != RECORDING:
            raise CalibrationRefusal(409, NOT_RECORDING)
        # This service's own stop or discard is in flight and settles the recording when the recorder answers.
        # A second one would reach a recorder that is busy with the first, and its refusal would be reported
        # as the take still recording.
        if recording.ending:
            raise CalibrationRefusal(409, ALREADY_ENDING)
        self.settle()
        # It ended without this tool between two polls; what became of it is the answer.
        if recording.phase != RECORDING:
            return self._status(recording)
        coordinator = self._context.coordinator
        refusal: str | None = None
        recording.ending = True
        try:
            end = coordinator.discard_episode if discard else coordinator.stop_episode
            result = await end(recording.episode_id)
        except Exception as exc:  # noqa: BLE001 -- the reply must say the take is still recording, whatever failed
            refusal = self._recorder_refusal(exc, "ended", TAKE_NOT_ENDED)
        else:
            outcome = outcome_of(result)
            # A discard the recorder could not carry out leaves the take with it, interrupted, and that is
            # what the page must hear: the recorder now refuses the next take until it is dealt with.
            if discard and outcome.word == take_outcome.DISCARDED:
                self._finish(recording, FAILED, problem=CANCELLED)
            else:
                self._apply_outcome(recording, outcome)
        finally:
            recording.ending = False
        # Puts the task text back; after a refusal, also notices a take the recorder had already ended.
        self.settle()
        if refusal is not None and recording.phase == RECORDING:
            raise CalibrationRefusal(409, refusal)
        return self._status(recording)

    def _status(self, recording: _Recording) -> dict[str, Any]:
        """The recording as the page reads it."""
        request = recording.request
        until = recording.ended if recording.ended is not None else self._monotonic()
        return {
            "tool": request.tool,
            "role": request.role,
            "camera": recording.camera,
            "mode": request.mode,
            "model": recording.model,
            "phase": STOPPING if recording.ending else recording.phase,
            "elapsed_s": round(until - recording.started, 1),
            "guide": self._guide(recording),
            "preview": recording.preview,
            "take": recording.take,
            "problem": recording.problem,
        }

    # --- the live guide ----------------------------------------------------------------------------------------

    @staticmethod
    def _guide(recording: _Recording) -> dict[str, Any]:
        """The guide as the page reads it: the library's record of the last live picture, with what the
        newest tracking sample says of the take. That sample is read on every poll, with or without a new
        picture, so whether the take is getting the rows it needs, and what is not counted meanwhile, is said
        from it and never kept in the record."""
        request, tracking, record = recording.request, recording.tracking, recording.guide_record
        hint = untracked_hint(tracking)
        # Said first, and never beside "enough has been captured": a take without tracking is not kept.
        said = [] if hint is None else [hint]
        ready = record["ready"] and hint is None
        # What the last picture showed stands, less its lines about devices. Of a take that had enough it
        # showed that, which is not said while no row is recorded.
        shown = [each for each in record["hints"] if each not in _DEVICE_HINTS]
        if record["ready"] and not ready:
            shown = []
        # A take with no live guidance counts nothing at any time, so there is only its tracking to say.
        if record["available"]:
            if request.tool == GLOVE_TOOL:
                said += [_GLOVE_HINTS[side] for side in SIDES if not tracking.gloves[side]]
            # After the devices that are the cause, and not beside "enough has been collected".
            if not record["ready"] and not _counted(request, tracking):
                said.append(_NOT_COUNTED[request.tool])
        return {
            **record,
            "ready": ready,
            "hints": [*said, *shown],
            "tracking_recorded": tracking.recorded,
            "headset_tracked": tracking.head is not None,
            "controllers_tracked": {side: tracking.controllers[side] is not None for side in SIDES},
        }

    async def _look(self, recording: _Recording) -> None:
        """Bring the guide up to date, unless another poll is already at it: the tracking on every poll, the
        guide's own record when there is a new live picture."""
        # Polls must not pile up behind a detection: one that finds another at work answers with what is known.
        if recording.looking:
            return
        key, picture = self._newest_picture(recording.camera)
        if picture is None:
            # Delivered by the capture server or fed to the take over LiveKit, no picture of it is young enough.
            recording.guide_record = _no_guide(NO_LIVE_PICTURE)
            recording.preview = None
        new = picture if key != recording.seen else None
        tracking = self._monitor.preview.tracking()
        fresh = tracking is not None and self._monotonic() - tracking.received_monotonic <= _LIVE_SECONDS
        payload = tracking.payload if fresh else None
        # Every tracking sample since the last one handed over, for a guide that reads the head's motion from
        # them. Taken only for a look that reaches the guide; each has its own time, so samples that stopped
        # arriving a while ago are handed over as what they are.
        arrived: tuple[TrackingSlot, ...] = ()
        if new is not None and _follows_head_track(recording.request):
            arrived = self._monitor.preview.tracking_after(recording.track_handed)
            if arrived:
                recording.track_handed = arrived[-1].sequence
        recording.looking = True
        if new is not None:
            recording.seen = key
        # Owned, so a poll that goes away cannot free the guide for a second thread while the first is in it.
        await self._owned(self._advance(recording, new, payload, arrived))

    def _newest_picture(self, camera: str) -> tuple[tuple[Any, ...] | None, bytes | DecodedFrame | None]:
        """The newest live picture of a camera and what tells it from the one before: the JPEG the capture
        server delivered, else the newest frame the recorder was fed of a camera that arrives over LiveKit,
        which it is only while a take records. Neither when the camera has no picture young enough to call
        live. Answers from memory, on the event loop."""
        slot = self.live_picture(camera)
        if slot is not None:
            return ("delivered", slot.sequence, slot.receive_time_ns), slot.jpeg
        frame = self._decoded_frames.newest(camera)
        if frame is None or self._monotonic() - frame.received_monotonic > _LIVE_SECONDS:
            return None, None
        return ("decoded", frame.sequence), frame

    async def _advance(
        self,
        recording: _Recording,
        picture: bytes | DecodedFrame | None,
        payload: bytes | None,
        arrived: Sequence[TrackingSlot] = (),
    ) -> None:
        """Read the tracking, and run the guide on a new live picture, in a worker thread; keep what they say.
        ``arrived`` are the tracking samples since the last look, for a guide that follows the head's track."""
        try:
            looked = await asyncio.to_thread(
                self._observe, recording, picture, payload, self._monotonic(), arrived
            )
        except Exception:  # noqa: BLE001 -- the guide only advises; its failure must not fail the poll
            logger.exception("The calibration guide failed on a live picture")
            looked = _no_guide(GUIDE_FAILED), None
        finally:
            recording.looking = False
        # Without a new picture the guide's record stands. A take that ended while the picture was looked at
        # keeps the status it ended with.
        if looked is not None and recording.phase == RECORDING:
            recording.guide_record, recording.preview = looked

    def _observe(
        self,
        recording: _Recording,
        picture: bytes | DecodedFrame | None,
        payload: bytes | None,
        now: float,
        arrived: Sequence[TrackingSlot] = (),
    ) -> tuple[dict[str, Any], dict[str, Any] | None] | None:
        """Read the newest tracking and, when there is a new live picture, feed both to the take's guide;
        returns the guide's record and the picture with its overlay, or None without a new picture. The
        picture is a delivered JPEG or a frame the recorder was fed decoded, and ``arrived`` the tracking
        samples since the last look. Decoding, detection, drawing and JPEG encoding, all for a worker thread
        and never the event loop; one call at a time."""
        tracking = live_tracking(payload)
        recording.tracking = tracking
        # Counted per poll, so a take that never had a tracking row can be told apart when it is rejected.
        if tracking.recorded:
            recording.polls_with_row += 1
        else:
            recording.polls_without_row += 1
        if picture is None:
            return None
        # A decoded frame is the take's own array, so the guide is given a copy in its channel order.
        frame = decoded_jpeg(picture) if isinstance(picture, bytes) else picture.bgr()
        if frame is None:
            return _no_guide("the live picture could not be decoded"), None
        if recording.request.tool == CAMERA_TOOL:
            record, shown = self._observe_board(recording, frame, tracking, now, arrived)
        else:
            try:
                record, shown = self._observe_hands(recording, frame, tracking, now)
            except HandViewError as exc:
                # The library's own sentence for a picture its guide cannot work from: said, not a fault.
                return _no_guide(bounded(exc)), None
        width, height = size_wh(shown)
        recording.previews += 1
        preview = {
            "jpeg": jpeg_text(shown, LIVE_PREVIEW_QUALITY),
            "width": width,
            "height": height,
            # The take's own id with the picture's number in it: no other take's picture has the same.
            "seq": f"{recording.episode_id}:{recording.previews}",
        }
        return {**finite(record), "available": True, "unavailable_reason": None}, preview

    @staticmethod
    def _observe_board(
        recording: _Recording,
        frame: np.ndarray,
        tracking: LiveTracking,
        now: float,
        arrived: Sequence[TrackingSlot] = (),
    ) -> tuple[dict[str, Any], np.ndarray]:
        """The camera tool's guide on one picture: its record, and the picture with coverage and corners drawn.
        Where the position is solved the guide is also handed the head pose of every tracking sample in
        ``arrived``, which is what it reads the head's motion from."""
        request = recording.request
        if recording.guide is None:
            # Head motion matters only where the position is solved, coverage only where the intrinsics are.
            # How many views are enough follows the lens model: a fisheye solve needs more of them.
            recording.guide = CaptureGuide(
                request.board,
                size_wh(frame),
                needs_head_motion=request.mode != "intrinsic",
                needs_coverage=request.mode != "extrinsic",
                **({} if recording.model is None else {"model": recording.model}),
            )
        # A picture of a moment the solve cannot use is still looked at, so the board in it is found and
        # drawn; it adds no view, no coverage and no head motion.
        counts = _counted(request, tracking)
        dense: dict[str, Any] = {}
        if _follows_head_track(request):
            if recording.track_anchor is None and arrived:
                # Once for the take: the newest sample lies where it arrived, which is this look's time less
                # the moment since. Anchored at every look instead, the poses of two looks would be as far
                # apart as the looks were, not as they were captured.
                recording.track_anchor = (arrived[-1].received_monotonic, arrived[-1].capture_time_ns)
            # Handed over at every look of such a take, empty when no pose arrived since the last: the guide
            # is told that its head track comes from here.
            dense["head_track"] = (
                head_track(request, arrived, recording.track_anchor, recording.track_seconds) if arrived else []
            )
            if dense["head_track"]:
                recording.track_seconds = dense["head_track"][-1][0]
        pose = tracking.head if tracking.recorded else None
        status = recording.guide.observe(frame, pose, now, counts=counts, **dense)
        # The guide looks at the picture as the camera sent it; what is drawn for the page is drawn on the
        # picture at the size the page is sent, which costs a fraction of drawing on the whole of it.
        shown, _scale = live_preview(frame)
        return status.to_record(), annotate(shown, status)

    @staticmethod
    def _observe_hands(
        recording: _Recording, frame: np.ndarray, tracking: LiveTracking, now: float
    ) -> tuple[dict[str, Any], np.ndarray]:
        """The glove tool's guide on one picture: its record, and the picture with each controller marked."""
        if recording.guide is None:
            intrinsics, headset_camera = recording.head
            recording.guide = HandViewGuide(intrinsics, headset_camera, size_wh(frame))
        # The guide counts a hand whose glove it is told sends joints. A moment the take does not store is
        # therefore shown to it without gloves, and each glove's own state is then put back in its record.
        stored = _counted(recording.request, tracking)
        gloves = tracking.gloves if stored else dict.fromkeys(SIDES, False)
        record = recording.guide.observe(tracking.head, tracking.controllers, gloves, now)
        if not stored:
            hands = record["hands"]
            record["hands"] = {side: {**hands[side], "glove_present": tracking.gloves[side]} for side in SIDES}
        shown, scale = live_preview(frame)
        return record, _with_controller_dots(shown, record, scale)

    # --- the camera solve --------------------------------------------------------------------------------------

    async def start_solve(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Start solving a take in the background and answer with the job."""
        request = parse_solve_request(body)
        # Claimed before the first await; a finished job is simply replaced.
        if self._preparing or (self._job is not None and self._job.state == RUNNING):
            raise CalibrationRefusal(409, SOLVE_RUNNING)
        self._preparing = True
        try:
            await self.refresh_roles()
            blocked = self.take_in_progress()
            if blocked is not None:
                raise CalibrationRefusal(409, blocked)
            camera = self.camera_for(request.role)
            if camera is None:
                raise CalibrationRefusal(409, f"no camera is assigned to the {ROLE_PHRASES[request.role]} role")
            model = self._model_for(request.mode, request.model)
            # Whatever take is named: a lens is solved from the published stream as it is received, and what
            # the launcher reports of this camera's stream in this run is of the corrected one, or is unknown.
            if model is not None:
                self._refuse_lens_of_corrected_video(camera)
            episode, seen, work_dir, scan_step = await asyncio.to_thread(
                self._prepare_solve, request, camera, self.calibration_dir(), self._wall_clock()
            )
            # The take was resolved off the loop; a take started meanwhile is refused like one started before.
            blocked = self.take_in_progress()
            if blocked is not None:
                raise CalibrationRefusal(409, blocked)
            job = _Job(
                role=request.role,
                mode=request.mode,
                take=self.take_name(episode),
                work_dir=work_dir,
                model=model,
                camera=camera,
                scan_step=scan_step,
            )
            # A task of its own, so the solve outlives the request that asked for it.
            job.task = asyncio.create_task(self._run_job(job, episode, camera, request, seen))
            self._job = job
        finally:
            self._preparing = False
        return self.job_status()

    def _prepare_solve(
        self, request: SolveRequest, camera: str, directory: Path, now: datetime
    ) -> tuple[Path, Intrinsics | None, Path, int]:
        """What a solve needs from the disk: the episode, the camera as the take saw it for a position-only
        solve to be made against, a fresh work directory's path, and how many frames apart to look for the
        board. File work, for a worker thread."""
        episode = self.resolve_take(request.take, CAMERA_TOOL)
        try:
            found = self._usable_frames(episode, camera, request)
        except CalibrationError as exc:
            raise CalibrationRefusal(409, bounded(exc)) from None
        except Exception:  # noqa: BLE001 -- damaged metadata raises whatever its reader happened to trip over
            # What it raised can quote the store's internals, so the log gets it and the page a sentence.
            logger.exception("A take could not be opened for a solve")
            raise CalibrationRefusal(409, TAKE_DAMAGED) from None
        # Refused now, not minutes into a job: the station's role may have changed hands since the take.
        if found is None:
            raise CalibrationRefusal(409, bounded(f"camera {camera!r} is not in this take"))
        usable, video_size_wh = found
        seen = None
        if request.mode == "extrinsic":
            seen = self._camera_of_take(episode, camera, directory, request.role, video_size_wh)
        elif recorded_rectification(episode, camera) is not None:
            # Solved from corrected video, a lens model would describe a lens that barely bends light.
            raise CalibrationRefusal(409, TAKE_RECORDED_CORRECTED)
        # Named as the command line names its runs, so a station's review folders sort as one series.
        work_dir = station_store.run_directory(directory, station_store.CAMERA_RUN_TOOL, request.role, now)
        # Rounded up: a step rounded down would let a take just short of twice the bound be searched whole.
        scan_step = max(1, -(-usable // _MAX_SCANNED_FRAMES))
        return episode, seen, work_dir, scan_step

    @staticmethod
    def _camera_of_take(
        episode: Path, camera: str, directory: Path, role: str, video_size_wh: tuple[int, int]
    ) -> Intrinsics:
        """The camera a position-only solve of a take is made against: the corrected pinhole camera when the
        take was recorded corrected, else the role's installed lens calibration, refused when that is missing
        or was solved for another camera. ``video_size_wh`` is the size of the take's video, which a record of
        corrected video must be of. File work."""
        name = ROLE_INTRINSICS[role]
        try:
            seen = camera_as_recorded(episode, camera, directory, role)
        except CalibrationFileError as exc:
            raise CalibrationRefusal(409, bounded(f"{INTRINSICS_FIRST}: {exc}")) from None
        # Said of the record: the solve's own refusal of a size that does not fit names the installed
        # intrinsics and asks for them to be calibrated again, which is not what is wrong here.
        mismatch = record_size_problem(seen, video_size_wh)
        if mismatch is not None:
            raise CalibrationRefusal(409, mismatch)
        # A position solved against another camera's matrix would be graded on its own figures and pass. The
        # corrected camera is the take's own record of itself, and carries no stamp to hold against the role.
        elsewhere = None if seen.rectified else other_camera_problem(seen.intrinsics.record, camera, name)
        if elsewhere is not None:
            raise CalibrationRefusal(409, bounded(f"{INTRINSICS_FIRST}: {elsewhere}"))
        return seen.intrinsics

    @staticmethod
    def _usable_frames(episode: Path, camera: str, request: SolveRequest) -> tuple[int, tuple[int, int]] | None:
        """How many frames of ``camera`` a solve of the take may pick its views from, with the size of its
        video, or None when the take does not hold that camera; reads the take, for a worker thread."""
        take = CalibrationTake(episode)
        if camera not in take.cameras():
            return None
        frames, size = take.frame_count(camera), take.image_size(camera)
        # The intrinsics are picked from every frame, alone or in a run of both parts.
        if request.mode != "extrinsic":
            return frames, size
        # A position-only solve picks from the frames that have a head pose, found the way the solve finds
        # them; with none it refuses the take itself.
        times = take.camera_times(camera, request.camera_latency_s)
        _, tracked = take.head_poses_at(times, max_gap_s=MAX_TRACKING_GAP_S)
        return (int(tracked.sum()) or frames), size

    async def _run_job(
        self, job: _Job, episode: Path, camera: str, request: SolveRequest, seen: Intrinsics | None
    ) -> None:
        """Run one solve in a worker thread and keep how it ended."""
        try:
            records, result, picks = await asyncio.to_thread(self._solve, job, episode, camera, request, seen)
        except _SolveStopped:
            # Told to stop, by the operator or at shutdown: nothing of it is worth reading. Only the current
            # job is ever told, so it is the one to clear.
            self._job = None
        except CalibrationError as exc:
            # The library's own refusals are written for the operator.
            job.error, job.state = str(exc), FAILED
        except Exception:  # noqa: BLE001 -- a job that died must say so, not stay running for ever
            logger.exception("A camera calibration solve failed")
            job.error, job.state = SOLVE_FAILED, FAILED
        else:
            job.records, job.result, job.picks = records, result, picks
            job.progress = (1.0, "Solved")
            job.state = DONE

    def _solve(
        self, job: _Job, episode: Path, camera: str, request: SolveRequest, seen: Intrinsics | None
    ) -> tuple[dict[str, dict[str, Any] | None], dict[str, Any], list[str]]:
        """The solve itself, in its worker thread: the solved records an install writes, the result as the
        page reads it, and the picked frames' image files. ``seen`` is the camera a position-only solve is
        made against."""

        def report(fraction: float, message: str) -> None:
            """Keep the latest progress for the page; the one place a running solve can be told to stop."""
            if job.stop.is_set():
                raise _SolveStopped
            job.progress = (min(max(float(fraction), 0.0), 1.0), str(message))

        result = run_camera_calibration(
            episode,
            camera,
            mode=request.mode,
            spec=request.board,
            camera_latency_s=request.camera_latency_s,
            latency_search_s=request.latency_search_s,
            installed_intrinsics=seen,
            progress=report,
            work_dir=job.work_dir,
            scan_step=job.scan_step,
            # A solve of the position alone solves no lens, and is not told a model.
            **({} if job.model is None else {"model": job.model}),
        )
        self._stamp_stream(result, camera)
        # In the order the search summary lists them, which is the order picks.json holds.
        named = [pick.get("image") for pick in result.picks.get("picks", [])]
        picks = [
            name
            for name in named
            if isinstance(name, str) and _PICK_IMAGE.fullmatch(name) and (job.work_dir / name).is_file()
        ]
        records = {"intrinsics": result.intrinsics, "extrinsics": result.extrinsics}
        # Built here, inside the job's own failure handling: a result that cannot be read must fail the job.
        return records, solve_result(result, len(picks)), picks

    def _stamp_stream(self, result: CameraCalibrationResult, camera: str) -> None:
        """Record in solved intrinsics what the launcher reported of the camera's stream, so a rectification
        planned from them brings the lens to the bridge's picture by a declared divisor and never a guessed
        one. Said in the solve's log either way; a camera the launcher did not report gets no stamp."""
        record, stamp = result.intrinsics, self._streams.stamp(camera)
        if record is None or stamp is None:
            return
        # The library decides whether the take's picture is this stream's, as it does for the command line.
        _written, said = stamp_stream(record, stamp)
        result.log.append(said)

    def job_status(self) -> dict[str, Any]:
        """The camera solve the service holds, as the page reads it."""
        return self._status_of(self._job)

    @staticmethod
    def _status_of(job: _Job | None) -> dict[str, Any]:
        """One camera solve as the page reads it; idle when there is none."""
        if job is None:
            return {"state": IDLE}
        fraction, message = job.progress
        status: dict[str, Any] = {
            "state": job.state,
            "progress": fraction,
            "message": message,
            "role": job.role,
            "mode": job.mode,
            "model": job.model,
            "take": job.take,
            "id": job.id,
        }
        if job.state == FAILED:
            status["error"] = job.error
        if job.state == DONE:
            status.update(result=job.result, installed=list(job.installed))
        return status

    def cancel_solve(self) -> dict[str, Any]:
        """Tell the running solve to stop and answer with the job. The solve hears it at its next progress
        report; until its worker thread has left, the job stays running and no other solve starts."""
        job = self._job
        # A solve that finished or failed has nothing left to stop, and its result stays to be read.
        if job is None or job.state != RUNNING:
            raise CalibrationRefusal(409, NO_SOLVE_RUNNING)
        job.stop.set()
        # The worker reports nothing more once it has been told, so this is what the page reads until it left.
        job.progress = (job.progress[0], "Stopping")
        return self.job_status()

    @staticmethod
    def _refuse_another_solve(job: _Job | None, named: Any) -> None:
        """Refuse (409) a request that names another solve than the one held: what its page shows was replaced.
        A request that names none means whichever solve is held."""
        if job is not None and named is not None and named != job.id:
            raise CalibrationRefusal(409, ANOTHER_SOLVE)

    async def pick_image(self, index: str, solve: str | None = None) -> bytes:
        """The JPEG of one frame the finished solve picked, with its corners drawn; ``index`` is a URL's text
        and ``solve`` the id of the solve the frame is meant to be of, when the page names it."""
        job = self._job
        # Frames are numbered within one solve: the same number of another solve is another picture.
        self._refuse_another_solve(job, solve)
        # Bounded before it is a number: the text comes from a URL.
        numbered = index.isascii() and index.isdigit() and len(index) <= 6
        if job is None or job.state != DONE or not numbered or int(index) >= len(job.picks):
            raise CalibrationRefusal(404, NO_PICK)
        try:
            return await asyncio.to_thread((job.work_dir / job.picks[int(index)]).read_bytes)
        except OSError:
            # The work directory is an operator's to tidy; a frame that is gone is simply not there.
            raise CalibrationRefusal(404, NO_PICK) from None

    async def install(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Install parts of the finished solve into the calibration directory and make them reach the takes
        recorded next; answers with the job, and with what became of the batch as ``recording_batch``."""
        operator, parts = parse_install_request(body)
        job = self._job
        # Before anything else: the operator reviewed one solve's figures, and only that solve is theirs to
        # install.
        self._refuse_another_solve(job, body.get("solve"))
        if job is None or job.state != DONE:
            raise CalibrationRefusal(409, NO_SOLVE)
        decisions, asked = job.result["install"], parts
        # A position solved in the same run as intrinsics is only right under them, so they are installed
        # with it, unless this job's are the station's already. Asked of the file: intrinsics this job
        # installed can have been replaced since.
        if "extrinsics" in parts and decisions["extrinsics"]["with_intrinsics"]:
            station_file = self.calibration_dir() / ROLE_INTRINSICS[job.role]
            if not await asyncio.to_thread(file_holds, station_file, job.records["intrinsics"]):
                parts = PARTS
        # The policy is the server's to hold: a page that offers a refused part must not get it installed.
        # What was asked for is judged first, so a refusal gives the reason for that part.
        for part in sorted(parts, key=lambda part: part not in asked):
            if not decisions[part]["allowed"]:
                raise CalibrationRefusal(409, bounded(decisions[part]["reason"]))
        if job.installing:
            raise CalibrationRefusal(409, "this solve is already being installed")
        job.installing = True
        # Owned, so a page that closes its request cannot leave the files installed and the batch not ended.
        return await self._owned(self._install_and_carry(job, parts, operator))

    async def _install_and_carry(self, job: _Job, parts: Sequence[str], operator: str) -> dict[str, Any]:
        """Write the parts, then end the batch that predates them; the install's reply, which is of the solve
        that was installed whatever solve the service holds by then. A file that went in before the install
        failed is the station's all the same, so the batch is ended for it too and the refusal says so.

        Nothing is written while a move of lens files is not ended, or once the role is filled by another
        camera than the one solved: the file would go under the role's name as that camera's."""
        written: list[str] = []
        unlogged: list[str] = []
        try:
            # Held against a change of the camera roles for as long as the files are written: a role that
            # changed hands in between would get this camera's calibration under its name.
            async with self.roles_held() as half_done:
                refusal = half_done or await self._role_changed_hands(job)
                if refusal is not None:
                    raise CalibrationRefusal(409, bounded(refusal))
                directory = self.calibration_dir()
                await asyncio.to_thread(self._install, job, parts, operator, directory, written, unlogged)
        except (station_store.StationStoreError, OSError) as failure:
            if isinstance(failure, OSError):
                logger.exception("A calibration could not be installed")
                status, why = 503, NOT_WRITTEN
            else:
                # The store's own refusals are written for the operator.
                status, why = 409, bounded(failure)
            if not written and not unlogged:
                raise CalibrationRefusal(status, why) from None
            # The open session predates the file that did go in, exactly as after a whole install.
            batch = await self.after_install()
            names = [self._part_file(job, part) for part in parts]
            said = self._partly_installed(why, written, unlogged, names, batch["note"])
            carried = {"installed": list(job.installed), "recording_batch": batch, **await self._lens_warning(job)}
            raise CalibrationRefusal(status, said, carried) from None
        finally:
            job.installing = False
        batch = await self.after_install()
        return {**self._status_of(job), "recording_batch": batch, **await self._lens_warning(job)}

    async def _lens_warning(self, job: _Job) -> dict[str, str]:
        """What an install's reply adds when it left the station's head-camera position under a lens
        calibration the position was not solved with: a ``warning`` in words for the operator, else nothing.
        The position is remembered, so the overview says the same of its file."""
        outlived = await asyncio.to_thread(self._position_outlived, job, self.calibration_dir())
        if outlived is None:
            return {}
        self._outlived_position = outlived
        return {"warning": POSITION_UNDER_OTHER_LENS}

    @staticmethod
    def _position_outlived(job: _Job, directory: Path) -> str | None:
        """The content of the station's head-camera position when this job's head intrinsics are installed
        and the position is not this job's; None otherwise. File work, for a worker thread.

        A position is fitted through one lens calibration. Nothing in its file names that calibration, so
        all that can be told is that the intrinsics changed and the position did not.
        """
        intrinsics = job.records.get("intrinsics")
        # Only the head camera has a position, and only intrinsics that are the station's now replaced any.
        if ROLE_INTRINSICS[job.role] != HEAD_INTRINSICS or intrinsics is None:
            return None
        if not file_holds(Path(directory) / HEAD_INTRINSICS, intrinsics):
            return None
        try:
            position = read_json_object(Path(directory) / HEAD_EXTRINSICS)
        except CalibrationFileError:
            # No position, or one that cannot be read: there is nothing to say this of.
            return None
        solved_here = job.records.get("extrinsics")
        # The position of this very solve was fitted through these intrinsics.
        if solved_here is not None and file_holds(Path(directory) / HEAD_EXTRINSICS, solved_here):
            return None
        return _as_text(position)

    async def _role_changed_hands(self, job: _Job) -> str | None:
        """Why a solve is not installed for its role: another camera than the one solved fills the role now,
        or none does. None while the role holds the solve's camera. The caller holds the roles
        (``roles_held``), so the answer stands until the files are written."""
        await self.refresh_roles()
        now = self.camera_for(job.role)
        if now == job.camera:
            return None
        role = ROLE_WORDS[job.role]
        holder = "has no camera now" if now is None else f"is filled by {quoted(now)} now"
        return (
            f"this solve is of camera {quoted(str(job.camera))}, and the {role} role {holder}; nothing was "
            f"installed. Solve a take of the camera now in the role, or give the role back to "
            f"{quoted(str(job.camera))}"
        )

    @staticmethod
    def _partly_installed(
        why: str, written: Sequence[str], unlogged: Sequence[str], asked: Sequence[str], note: str | None
    ) -> str:
        """What a failed install says when a file of it went in: which file is the station's now, what was not
        installed, and what became of the batch. ``written`` went in whole, ``unlogged`` went in before the
        calibration log could be updated, and ``asked`` is every file the install was for."""
        before = f"; {', '.join(written)} was installed before that" if written else ""
        if unlogged:
            # The file is live and the failure was the log's: saying it "could not be written" would be false.
            left = [name for name in asked if name not in written and name not in unlogged]
            said = INSTALLED_UNLOGGED.format(name=", ".join(unlogged)) + before
            said += f"; {', '.join(left)} was not installed" if left else ""
        else:
            said = why + before
        return f"{said}. {note or ''}".rstrip()

    @staticmethod
    def _part_file(job: _Job, part: str) -> str:
        """The station file a part of a solve is installed as."""
        return ROLE_INTRINSICS[job.role] if part == "intrinsics" else HEAD_EXTRINSICS

    async def after_install(self) -> dict[str, Any]:
        """Make calibration files that were just installed reach the takes recorded next, and say what became
        of the batch: ``ended`` (this call ended it), ``new_batch_needed`` (a session stays open that does not
        hold the files) and ``note``, the sentence for the operator. The glove tool's install calls it too.

        The recorder copies the calibration files into a session when the session opens, so the batch is ended
        the way a change of station ends it. A take being written is never interrupted for it.
        """
        # First, so a calibration take that ended unnoticed is settled while the recorder still remembers it.
        self.settle()
        coordinator = self._context.coordinator
        service = coordinator.snapshot().service
        # No session is open: the next take opens one, and that one copies the files as they are now.
        if service is None:
            return {"ended": False, "new_batch_needed": False, "note": None}
        waits = {"ended": False, "new_batch_needed": True, "note": NEW_BATCH_NEEDED}
        # A take being written is never interrupted. An interrupted one waits for the operator, who recovers or
        # discards it on the recording page: ending the batch under it stays their own step.
        if interrupted_take(service) or self.take_in_progress() is not None:
            return waits
        try:
            await coordinator.new_batch()
        except Exception:  # noqa: BLE001 -- the files are installed, whatever the recorder says to this
            logger.warning("The batch could not be ended after a calibration was installed", exc_info=True)
            return waits
        return {"ended": True, "new_batch_needed": False, "note": BATCH_ENDED}

    def _install(
        self,
        job: _Job,
        parts: Sequence[str],
        operator: str,
        directory: Path,
        written: list[str],
        unlogged: list[str],
    ) -> None:
        """Write each part as the station's file for it, adding its name to ``written``, or to ``unlogged``
        when the file went in and the install then failed; file work, for a worker thread."""
        # One install is one moment: each file states it as the time it stands from, and the ledger as when
        # the install was made, so the three agree. Local time with its offset, as the store stamps it.
        moment = self._wall_clock().astimezone()
        for part in parts:
            name = self._part_file(job, part)
            # The kind the command line installs the role's files under, so the ledger keeps one entry for both.
            kind = station_store.ROLE_KINDS[job.role]
            try:
                station_store.install(directory, name, job.records[part], kind=kind, operator=operator, now=moment)
            except (station_store.StationStoreError, OSError):
                # The store puts the file in place before it writes its log, so a failure after that leaves
                # the solve's record as the station's file: installed, whatever the request came to.
                if file_holds(Path(directory) / name, job.records[part]):
                    unlogged.append(name)
                    if name not in job.installed:
                        job.installed.append(name)
                raise
            # Noted file by file, so a failure on the second still shows the first as installed.
            written.append(name)
            if name not in job.installed:
                job.installed.append(name)

    # --- the overview and shutdown -----------------------------------------------------------------------------

    async def overview(self, glove_session: Mapping[str, Any] | None) -> dict[str, Any]:
        """What is installed, which camera fills each role, the board last used, and everything in progress,
        so a dialog that is reopened can resume. ``glove_session`` is the glove tool's own summary."""
        await self.refresh_roles()
        self.settle()
        directory, cameras = self.calibration_dir(), self._cameras()
        roles = [(role, camera) for role, camera, _live in cameras]
        files, ledger, board, lenses = await asyncio.to_thread(
            lambda: (
                _installed_files(directory, self._outlived_position),
                station_store.ledger(directory),
                remembered_board(directory),
                _installed_lenses(directory),
            )
        )
        # Whether a saved choice waits is the planner's to say, and planning has a worker of its own.
        waiting = await planned(restarts_waiting, directory, roles, self._streams)
        recording, model = self._recording, self.default_model()
        # Unknown is not "not corrected": a report that could not be read says nothing of any camera.
        unknown = streams_unknown(self._streams)
        return {
            "files": files,
            "ledger": _ledger_rows(ledger),
            "cameras": [
                {
                    "role": role,
                    "camera": camera,
                    "live": live,
                    # Whether the camera reaches the backend through the LiveKit room, which the live check
                    # then joins while it runs; said on the page before a check is started.
                    "video_room": self._monitor.livekit_stream(camera) is not None,
                    "intrinsics_file": ROLE_INTRINSICS[role],
                    "default_model": model,
                    "rectified": None if unknown else self._streams.rectified(camera),
                    # Per camera: a change saved for another camera says nothing of this one's next start.
                    "rectification_waits": waiting[role],
                    # Said before a take: the camera's picture is not the size its lens file was solved at.
                    "picture_notes": self._picture_notes(role, camera, lenses.get(role)),
                }
                for role, camera, live in cameras
            ],
            "board": board.to_record(),
            "recording": None if recording is None else self._status(recording),
            "camera_job": self.job_status(),
            "glove_session": glove_session,
            "rectification": {
                "restart_needed": any(waiting.values()),
                "streams_reported": streams_reported(self._streams),
                # What holds for the run as a whole, in sentences: a report that could not be read, a role the
                # launcher and the station fill differently.
                "notes": run_notes(roles, self._streams),
            },
            "last_camera_take": None if self._last_camera_take is None else dict(self._last_camera_take),
        }

    async def aclose(self) -> None:
        """Stop what runs in the background, when the application stops. A solve is told to stop and waited
        for, for a bounded time. That bounds this wait and nothing more: a solve inside a long OpenCV call
        notices the stop only when the call returns, and its worker thread holds the process until then."""
        job, watcher = self._job, self._watcher
        waited = [task for task in (watcher, job.task if job is not None else None) if task is not None]
        if job is not None:
            job.stop.set()
        if watcher is not None:
            watcher.cancel()
        if waited:
            await asyncio.wait(waited, timeout=_STOP_SECONDS)
