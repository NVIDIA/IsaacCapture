# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The rectification tool's state for one station: the correction saved for each camera role, what this run
applies, a preview of a choice on a picture of the camera, and what a recorded take says was done to its video.

Nothing here corrects video. The camera bridge does, from a table the launcher builds when the capture stack
starts, out of the choices saved here (the station's plan file) and the lens calibrations installed beside
them. What the launcher applied is the run's streams state (streams_state.py), which never changes under a
running backend, so a saved choice takes effect at the next start and the listing says when the two differ.

The plan file, the streams state and a take's record of its rectification are each read and written by the
library (``egocap.calibration.rectification_files``), which the launcher and the command line ask too; what is
here is what the page is told of them. Looking through a kept take (take_inspection.py) and writing a corrected
copy of one (rectified_copy.py) are the tool's too, each in a module of its own and reached through this
service. A plan is made the way the launcher makes it: for the picture the
bridge receives, with the divisor the calibration file declares, for the camera the launcher bridges as the
role. Every refusal is a ``CalibrationRefusal`` whose sentence is shown to the operator as written.

File work, decoding and planning run on one worker thread of their own (``planned``): a plan takes about a
hundred bytes per pixel of the corrected picture, so one is made at a time, and work that waits its turn waits
there and not on the executor the recorder converts a take's samples on.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import threading
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar

import cv2
import numpy as np

from egocap.calibration import rectification_files
from egocap.calibration.files import (
    FISHEYE,
    PINHOLE,
    ROLE_INTRINSICS,
    CalibrationFileError,
    Intrinsics,
    absent,
    intrinsics_identity,
    load_intrinsics_with_sha256,
)
from egocap.calibration.rectification_files import (
    CameraStream,
    PlanFileError,
    StreamsState,
    TakeCamera,
    TakeRecordError,
    declared_divisor,
    plan_path,
    read_plan,
    write_plan,
)

# The library's word on a take's record against its video, handed on with this module's own: the calibration
# tools ask one module about a take's rectification.
from egocap.calibration.rectification_files import record_size_problem as record_size_problem  # isort: skip
from egocap.calibration.rectify import (
    OutputGeometry,
    RectificationError,
    RectificationPlan,
    checked_geometry,
    plan_rectification,
    preview_tiles,
    rectification_problems,
)
from egocap.calibration.take import CalibrationTake

from .calibration_common import (
    DERIVED_SUFFIXES,
    EPISODE_DIR,
    HEAD_ROLE,
    NUMBER_TOO_LARGE,
    ROLE_PHRASES,
    CalibrationRefusal,
    bounded,
    decoded_jpeg,
    finite,
    jpeg_text,
    other_camera_problem,
    size_wh,
)
from .rectified_copy import CopyHost, RectifiedCopyService
from .streams_state import streams_unknown
from .take_inspection import TakeHost, TakeInspection

logger = logging.getLogger("isaaccapture.egocap.rectification_service")

RECTIFIED_NOW = (
    "this camera's video is being corrected; start the capture stack without rectification to calibrate its lens"
)
#: Said of a lens take or a lens solve in a run whose report could not be read: taken for uncorrected, a camera
#: the bridge does correct would have a lens solved from corrected video.
RECTIFIED_UNKNOWN = (
    "whether this camera's video is being corrected is not known, because the launcher's report of the camera "
    "streams could not be read; start the capture stack again to calibrate its lens"
)
NO_PICTURE = (
    "there is no live picture of this camera as it is received, and no recorded take holds its picture "
    "uncorrected at the size its calibration was solved at; record a take with the capture stack started without "
    "rectification"
)
PLAN_NOT_WRITTEN = "the rectification choices could not be saved"
ENABLED_NOT_STATED = "whether the camera's picture is corrected must be true or false"

#: What the listing's ``notes`` say of the station's rectification as a whole, each a sentence the page shows as
#: it comes. None is a camera's problem: the page takes a camera's controls away over its ``problems``, and a
#: plan file that cannot be read is repaired with those controls.
PLAN_FILE_NOTE = (
    "The saved rectification choices are not used: {problem}. Saving from this tool replaces the file with what "
    "its controls show."
)
RECTIFICATION_OFF_NOTE = (
    "This run was started with rectification switched off: saved corrections are not applied until the capture "
    "stack is started without that option."
)
STREAMS_UNKNOWN_NOTE = (
    "This tool cannot tell what this run applies: the backend was given no report of the camera streams, as when "
    "it is not started by the launcher."
)
STREAMS_UNREAD_NOTE = (
    "The launcher's report of this run's camera streams could not be read, so what this run applies to each "
    "camera is unknown and no take is recorded. Start the capture stack again."
)
_ROLE_DISAGREES = (
    "The launcher takes camera {{bridged}} for the {{phrase}} and applies that role's correction to it, and the "
    "station's roles give the {{phrase}} to {{assigned}}. The rectification tool shows {shown}. Start the capture "
    "stack again to apply the station's roles."
)
#: A role this run started another camera as than the roles in effect give it, by which camera the tool shows
#: for the role: the launcher's, where the station's is not bridged; the station's, with that camera's own
#: stream; or none, where the role is given to no camera and the launcher's camera to another role.
ROLE_DISAGREES_NOTE = _ROLE_DISAGREES.format(shown="the launcher's camera for the role")
ROLE_FOLLOWS_STATION_NOTE = _ROLE_DISAGREES.format(
    shown="the station's camera for the role, with what this run applies to that camera"
)
ROLE_SHOWS_NONE_NOTE = _ROLE_DISAGREES.format(shown="no camera for the role")

#: The longer side a preview's pictures are sent at. A picture as the bridge receives it is several megabytes
#: as a JPEG, and the page shows the two side by side in a dialog.
_MAX_TILE_SIDE = 1280
#: How far below the recording output an episode lies at most: a session's episodes, or a studio's dated group's.
_MAX_TAKE_DEPTH = 3
#: The most directories listed in one search for a take, so a tree that is not a recording output ends it.
_MAX_LISTED_DIRECTORIES = 50_000
#: The most takes of one camera whose video is opened for its size in one search, newest first. Each opening
#: starts a decoder; a station that changed its picture size has a run of takes of the old one to pass over.
_MAX_OPENED_TAKES = 32

#: The one worker planning runs on, for the whole process; made at first use and again after
#: ``release_planner``. Not the default executor: a burst of previews would fill that with threads waiting
#: their turn, and the recorder converts every sample of a take on it.
_PLANNER: ThreadPoolExecutor | None = None
_PLANNER_LOCK = threading.Lock()
#: What was last said in the log about each plan file, so a file that stays damaged is not said at every read.
_SAID: dict[Path, str] = {}
#: The planner's last word on each role's saved choice, by calibration directory and role, with what it was
#: asked about: the listing and the overview ask again at every read, and a plan is costly to make.
_VERDICTS: dict[tuple[Path, str], tuple[str, tuple[str | None, tuple[str, ...]]]] = {}

T = TypeVar("T")


def _planner() -> ThreadPoolExecutor:
    """The planning worker, made when there is none."""
    global _PLANNER
    with _PLANNER_LOCK:
        if _PLANNER is None:
            _PLANNER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="egocap-planning")
        return _PLANNER


def release_planner() -> None:
    """Let the planning worker go, when the application stops: plans still waiting their turn are dropped, and
    the one being made is not waited for. A plan asked for afterwards gets a new worker, so an application
    started later in the same process plans as the first did."""
    global _PLANNER
    with _PLANNER_LOCK:
        planner, _PLANNER = _PLANNER, None
    if planner is not None:
        planner.shutdown(wait=False, cancel_futures=True)


async def planned(work: Callable[..., T], *arguments: Any) -> T:
    """Run file work that may make a plan on the planning worker, one piece at a time, and wait for it without
    holding a thread of the default executor."""
    return await asyncio.get_running_loop().run_in_executor(_planner(), work, *arguments)


# --- what a recorded take says was done to its video ----------------------------------------------------------


def recorded_rectification(episode_dir: Path, camera: str) -> dict[str, Any] | None:
    """What a take's own records say was done to the video of ``camera``, as the library reads them: the record
    of its rectification, or None when the video was recorded as received. Refused (409) when a record is there
    and cannot be read. Reads files, for a worker thread."""
    try:
        return rectification_files.recorded_rectification(episode_dir, camera)
    except TakeRecordError as unreadable:
        # The library's sentence is written for the operator and names no directory.
        raise CalibrationRefusal(409, bounded(unreadable)) from None


def camera_as_recorded(episode_dir: Path, camera: str, directory: Path, role: str = HEAD_ROLE) -> TakeCamera:
    """The camera as a take saw it, as the library decides it: the corrected pinhole camera when the take's
    records list ``camera`` as corrected, else the lens calibration installed for ``role`` in ``directory``.

    ``CalibrationFileError`` when the installed file cannot be read, which each tool words its own way;
    refused (409) when the take's record cannot be read or does not describe the corrected camera. Reads
    files, for a worker thread.
    """
    try:
        return rectification_files.camera_as_recorded(episode_dir, camera, Path(directory) / ROLE_INTRINSICS[role])
    except TakeRecordError as unusable:
        raise CalibrationRefusal(409, bounded(unusable)) from None


# --- the saved choices ----------------------------------------------------------------------------------------


def _say_once(path: Path, problem: str | None) -> None:
    """Log what is wrong with a plan file when that changes; the listing reads the file at every poll."""
    if _SAID.get(path) == problem:
        return
    if problem is None:
        # Popped, not deleted: two reads in two worker threads can both find the file sound again.
        _SAID.pop(path, None)
        return
    _SAID[path] = problem
    logger.warning("%s", problem)


def _checked_choice(entry: Any) -> dict[str, Any]:
    """One role's choice in the plan file's own form: ``enabled``, and the geometry checked and in plain types.
    ``RectificationError`` says what is wrong with it."""
    geometry = OutputGeometry.from_record(entry)
    enabled = entry.get("enabled")
    # A switch read as on because it was the text "false" would correct a camera nobody asked for.
    if not isinstance(enabled, bool):
        raise RectificationError(ENABLED_NOT_STATED)
    return {"enabled": enabled, **geometry.record()}


def _saved_choices(directory: Path) -> tuple[dict[str, dict[str, Any]], str | None]:
    """The choice saved for each camera role, by role, checked and in plain types; and the library's sentence
    for a plan file its reader cannot understand, None for one it can.

    Such a file, on which the launcher refuses to start, holds no choice here, and an entry whose geometry is
    not well formed is left out; the log says which. The next save writes the file again whole, which is how
    either is repaired from the page. Reads a file.
    """
    path = plan_path(directory)
    try:
        entries = read_plan(directory)
    except PlanFileError as unusable:
        _say_once(path, f"The saved rectification choices are not used: {unusable}")
        return {}, str(unusable)
    plans: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    # Only the roles a station has are asked for: an entry under any other name is nothing to the page.
    for role in ROLE_INTRINSICS:
        # A role without an entry is not corrected.
        if role not in entries:
            continue
        try:
            plans[role] = _checked_choice(entries[role])
        except RectificationError as refused:
            # The planner's sentence covers a number written by hand that no float can hold, too.
            problems.append(f"{role}: {refused}")
    _say_once(path, f"Saved rectification choices left out ({'; '.join(problems)})" if problems else None)
    return plans, None


def read_plans(directory: Path) -> dict[str, dict[str, Any]]:
    """The choice saved for each camera role, by role, as ``_saved_choices`` reads them. Reads a file."""
    return _saved_choices(directory)[0]


# --- which camera fills a role ---------------------------------------------------------------------------------


def bridged_stream(
    streams: StreamsState, role: str, assigned: str | None, elsewhere: Collection[str] = ()
) -> CameraStream | None:
    """The stream a role's lens file and saved choice are judged for, or None when this run bridges none for it.

    The roles in effect decide, as they do at the next start: a lens file follows its camera to the role those
    roles give it, and the launcher plans that role's choice for that camera's picture. So the stream is the
    one of the camera the roles give the role (``assigned``), whatever role this run started it as. Only where
    they give the role no camera, or one this run does not bridge, does the stream the launcher took for the
    role stand in, as for a profile's only stream taken for the head camera; and not when the roles give that
    stream's camera to another role (``elsewhere``), where it is shown instead.
    """
    own = streams.camera(assigned)
    if own is not None:
        return own
    return _started_as(streams, role, elsewhere)


def _started_as(streams: StreamsState, role: str, elsewhere: Collection[str] = ()) -> CameraStream | None:
    """The stream this run started as a role, leaving out the cameras named in ``elsewhere``; None when it
    started none as it. Two streams under one role, which only a file written by hand states, give the same
    one at every read."""
    stated = (stream for stream in streams.cameras.values() if stream.role == role)
    return min((stream for stream in stated if stream.camera not in elsewhere), key=_camera_name, default=None)


def _camera_name(stream: CameraStream) -> str:
    """A stream's camera name, to order streams by."""
    return stream.camera


def role_camera(
    streams: StreamsState, role: str, assigned: str | None, elsewhere: Collection[str] = ()
) -> tuple[str | None, CameraStream | None]:
    """The camera a role's correction is about, with its stream: the one the roles in effect give the role,
    with its own stream when this run bridges it; else the one the launcher took for the role (see
    ``bridged_stream``). ``elsewhere`` names the cameras the roles in effect give to the other roles."""
    stream = bridged_stream(streams, role, assigned, elsewhere)
    return (assigned if stream is None else stream.camera), stream


def _elsewhere(roles: Sequence[tuple[str, str | None]], role: str) -> frozenset[str]:
    """The cameras the roles in effect give to every role but ``role``."""
    return frozenset(camera for other, camera in roles if other != role and camera is not None)


def _role_notes(roles: Sequence[tuple[str, str | None]], streams: StreamsState) -> list[str]:
    """A sentence for each role this run started another camera as than the roles in effect give it, saying
    which camera the tool shows for the role."""
    notes = []
    for role, assigned in roles:
        started = _started_as(streams, role)
        if started is None or started.camera == assigned:
            continue
        shown, _stream = role_camera(streams, role, assigned, _elsewhere(roles, role))
        if shown == started.camera:
            note = ROLE_DISAGREES_NOTE
        else:
            note = ROLE_SHOWS_NONE_NOTE if shown is None else ROLE_FOLLOWS_STATION_NOTE
        notes.append(
            note.format(
                bridged=repr(started.camera),
                phrase=ROLE_PHRASES[role],
                assigned="no camera" if assigned is None else f"camera {assigned!r}",
            )
        )
    return notes


# --- a role's calibration and its plan ------------------------------------------------------------------------


def _whole_divisor(divisor: Any) -> bool:
    """Whether a declared divisor is one the planner takes: a whole number of at least 1."""
    return type(divisor) is int and divisor >= 1


def planning_source(intrinsics: Intrinsics, stream: CameraStream | None) -> tuple[tuple[int, int], Any]:
    """The picture size a camera's rectification is planned for and the divisor between it and the calibration,
    as the launcher takes them: the size the bridge receives when the launcher reported the camera's stream,
    else the calibration's own size times the divisor it declares."""
    divisor = declared_divisor(intrinsics)
    if stream is not None and stream.source_size_wh is not None:
        return stream.source_size_wh, divisor
    width, height = intrinsics.image_size_wh
    # With a divisor the planner will refuse there is no picture to name; the calibration's own stands in.
    scale = divisor if _whole_divisor(divisor) else 1
    return (width * scale, height * scale), divisor


def _stream_problem(intrinsics: Intrinsics, stream: CameraStream | None) -> str | None:
    """Why a calibration cannot correct the picture the bridge receives from its camera in this run: the two
    sizes are not related by the divisor the calibration declares. The launcher refuses to start on it."""
    source, divisor = planning_source(intrinsics, stream)
    if not _whole_divisor(divisor):
        return "the calibration's stream stamp must declare a divisor that is a whole number of at least 1"
    solved = intrinsics.image_size_wh
    if (solved[0] * divisor, solved[1] * divisor) == source:
        return None
    picture = f"{source[0]}x{source[1]} picture the camera bridge receives"
    return (
        f"the calibration was solved at {solved[0]}x{solved[1]}, which is not the "
        f"{picture if divisor == 1 else f'{picture} divided by {divisor}'}"
    )


def _usable_calibration(directory: Path, role: str, camera: str | None) -> Intrinsics:
    """A role's installed lens calibration, refused (409) when there is none, it cannot be read, or it was
    solved for another camera than the one now in the role."""
    name = ROLE_INTRINSICS[role]
    path = Path(directory) / name
    # Only a file that is not there is "not calibrated yet": one out of reach fails the read below by name.
    if absent(path):
        raise CalibrationRefusal(409, f"the {ROLE_PHRASES[role]} is not calibrated yet")
    try:
        intrinsics, _sha256 = load_intrinsics_with_sha256(path)
    except CalibrationFileError as unreadable:
        raise CalibrationRefusal(
            409, bounded(f"the {ROLE_PHRASES[role]}'s calibration cannot be used: {unreadable}")
        ) from None
    # Refused before any plan: through another camera's lens the pictures would look sound and be wrong.
    elsewhere = other_camera_problem(intrinsics.record, camera, name)
    if elsewhere is not None:
        raise CalibrationRefusal(409, bounded(elsewhere))
    return intrinsics


def _planned(intrinsics: Intrinsics, stream: CameraStream | None, geometry: OutputGeometry) -> RectificationPlan:
    """The plan the launcher would build from a calibration and a geometry, refused (409) with the planner's
    own sentence when it builds none."""
    source, divisor = planning_source(intrinsics, stream)
    try:
        return plan_rectification(intrinsics, source, geometry, calibration_divisor=divisor)
    except RectificationError as refused:
        # Passed on whole: each of the planner's sentences is written for the operator and names no path.
        raise CalibrationRefusal(409, str(refused)) from None
    except OverflowError:
        # A picture size too large for a float, in a calibration file written by hand: the reader takes any
        # whole number for one, and the planner's gates cannot lay their grid over it.
        raise CalibrationRefusal(409, f"the calibration cannot be used: {NUMBER_TOO_LARGE}") from None


# --- the listing ----------------------------------------------------------------------------------------------


def _real(value: Any) -> int | float | None:
    """A number a file states, when a reply can carry it and a page can show it: real and finite."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return value if math.isfinite(value) else None
    except OverflowError:
        # A whole number too large for a float is no measurement.
        return None


def _pair(value: Any) -> list[int | float] | None:
    """Two numbers a file states (a size, a field of view), or None for anything else."""
    numbers = [_real(item) for item in value] if isinstance(value, list) and len(value) == 2 else [None]
    return None if None in numbers else numbers


def _matrix(value: Any) -> list[list[int | float]] | None:
    """A camera matrix a file states, three rows of three numbers a reply can carry, or None for anything
    else."""
    if not isinstance(value, list) or len(value) != 3:
        return None
    rows = [[_real(item) for item in row] if isinstance(row, list) and len(row) == 3 else [None] for row in value]
    return None if any(None in row for row in rows) else rows


def _oversample(record: Mapping[str, Any]) -> Any:
    """The oversample a choice or a recorded rectification states; 1 for one written before the key existed,
    which is what it then was."""
    return record.get("oversample", 1)


def _same_choice(saved: Mapping[str, Any], applied: Mapping[str, Any]) -> bool:
    """Whether a saved choice is the one a recorded rectification was planned from."""
    stated = applied.get("explicit_K") is True
    same = (
        saved["output_size_wh"] == applied.get("image_size_wh")
        and saved["allow_border"] == applied.get("allow_border")
        and (saved["K"] is not None) == stated
        and _oversample(saved) == _oversample(applied)
    )
    # A stated matrix is the whole view: the balance and the scale took no part in it, and its record has none.
    if stated:
        return same and saved["K"] == applied.get("K")
    return same and saved["balance"] == applied.get("balance") and saved["fov_scale"] == applied.get("fov_scale")


def _same_calibration(installed: Intrinsics, applied: Mapping[str, Any]) -> bool:
    """Whether the installed calibration is the one a recorded rectification was built from: the same lens
    model, numbers and size however the file was written out, declared against the same divisor."""
    calibration = applied.get("calibration")
    identity = calibration.get("identity") if isinstance(calibration, dict) else None
    try:
        same = identity == intrinsics_identity(installed)
    except OverflowError:
        # A picture size no identity can hold, in a file written by hand: no run was built from such a file.
        return False
    return same and applied.get("calibration_divisor") == declared_divisor(installed)


def _applied(
    applied: Mapping[str, Any], saved: Mapping[str, Any] | None, installed: Intrinsics | None
) -> dict[str, Any]:
    """What this run applies to a camera, with whether it is still what is saved and installed."""
    # A view stated outright took no balance and no scale: the record says so, and its camera matrix is then
    # the one that was stated.
    stated = applied.get("explicit_K") is True
    return {
        "plan_matches": saved is not None and saved["enabled"] and _same_choice(saved, applied),
        "calibration_matches": installed is not None and _same_calibration(installed, applied),
        "output_size_wh": _pair(applied.get("image_size_wh")),
        "balance": _real(applied.get("balance")),
        "fov_scale": _real(applied.get("fov_scale")),
        "explicit_K": stated,
        # As a plan entry carries it: the matrix where the view was stated, null where it was fitted.
        "K": _matrix(applied.get("K")) if stated else None,
        "oversample": _real(_oversample(applied)),
        "outside_share": _real(applied.get("outside_share")),
        "field_of_view_deg": _pair(applied.get("field_of_view_deg")),
    }


@dataclass
class _Role:
    """One camera role as the listing works on it: what the page is told (``row``) and what that was made from."""

    role: str
    #: The camera the role's correction is about: the launcher's for a bridged role, else the station's.
    camera: str | None
    stream: CameraStream | None
    #: The choice saved for the role, None when there is none.
    saved: dict[str, Any] | None
    #: The installed lens calibration and the hash of its file; None when there is none that can be read.
    intrinsics: Intrinsics | None
    sha256: str | None
    row: dict[str, Any]


def _installed_calibration(
    directory: Path, role: str, camera: str | None, stream: CameraStream | None
) -> tuple[Intrinsics | None, str | None, list[str]]:
    """A role's installed calibration and its file's hash, when it can be read, and every reason it cannot be
    corrected with."""
    name = ROLE_INTRINSICS[role]
    try:
        intrinsics, sha256 = load_intrinsics_with_sha256(Path(directory) / name)
    except CalibrationFileError as unreadable:
        # One camera's unusable calibration is a line of its row, not a failure of the listing.
        return None, None, [str(unreadable)]
    try:
        # Listed one by one; a plan would give the same reasons joined into one sentence.
        problems = rectification_problems(intrinsics.record)
    except OverflowError:
        # A picture size too large for a float, in a file written by hand: the gates cannot measure the lens
        # over it. Any other number of the file that no float can hold is refused by the reader or the gates.
        return intrinsics, sha256, [f"{name}: {NUMBER_TOO_LARGE}"]
    # Another camera's lens describes no picture of this one, whatever the file's own figures say.
    elsewhere = other_camera_problem(intrinsics.record, camera, name)
    return intrinsics, sha256, [*problems, *filter(None, (elsewhere, _stream_problem(intrinsics, stream)))]


def _role_state(
    directory: Path,
    role: str,
    assigned: str | None,
    streams: StreamsState,
    saved: Mapping[str, Any] | None,
    elsewhere: Collection[str] = (),
) -> _Role:
    """One role of the listing, before the planner is asked about its saved choice; file work. ``elsewhere``
    names the cameras the roles in effect give to the other roles."""
    camera, stream = role_camera(streams, role, assigned, elsewhere)
    name = ROLE_INTRINSICS[role]
    row: dict[str, Any] = {
        "role": role,
        "camera": camera,
        "intrinsics_file": name,
        "installed": False,
        "model": None,
        "problems": [],
        "plan": None if saved is None else dict(saved),
        "applied": None,
        "stream": None,
        # The role this run started the camera's stream as, which is what its track and what the run applies
        # to it went by: another than this role once the roles changed, none for a camera identified since.
        "started_as": None if stream is None else stream.role,
    }
    intrinsics = sha256 = None
    # Only a file that is not there is "not installed": one out of reach is installed and has a reason.
    if not absent(Path(directory) / name):
        intrinsics, sha256, row["problems"] = _installed_calibration(directory, role, camera, stream)
        row["installed"] = True
        # What the file states, not what its coefficients are read as: a file that names no model is refused.
        stated = None if intrinsics is None else intrinsics.record.get("model")
        row["model"] = stated if stated in (PINHOLE, FISHEYE) else None
    if stream is not None:
        row["stream"] = {
            "source_size_wh": None if stream.source_size_wh is None else list(stream.source_size_wh),
            "divisor": stream.divisor,
            "published_size_wh": None if stream.published_size_wh is None else list(stream.published_size_wh),
        }
        if stream.rectification is not None:
            row["applied"] = _applied(stream.rectification, saved, intrinsics)
    return _Role(role, camera, stream, None if saved is None else dict(saved), intrinsics, sha256, row)


def _verdict(directory: Path, state: _Role) -> tuple[str | None, tuple[str, ...]]:
    """What the planner says of the choice saved and switched on for a role, planned as a save plans it and as
    the launcher will at the next start: its refusal in its own sentence, or None with its warnings.

    Nothing is asked for a role with nothing switched on, or whose calibration already has reasons: those say
    why no plan can be made. The answer is kept until the choice, the calibration file or the picture it is
    planned for changes.
    """
    saved, intrinsics = state.saved, state.intrinsics
    if saved is None or not saved["enabled"] or intrinsics is None or state.row["problems"]:
        return None, ()
    source = None if state.stream is None else state.stream.source_size_wh
    asked = json.dumps([saved, state.sha256, state.camera, source], sort_keys=True, default=str)
    key = (Path(directory), state.role)
    kept = _VERDICTS.get(key)
    if kept is not None and kept[0] == asked:
        return kept[1]
    try:
        verdict = None, tuple(_planned(intrinsics, state.stream, OutputGeometry.from_record(saved)).warnings)
    except CalibrationRefusal as refused:
        verdict = refused.detail, ()
    _VERDICTS[key] = (asked, verdict)
    return verdict


def _waits_for_restart(row: Mapping[str, Any]) -> bool:
    """Whether starting the capture stack again would change what is applied to a role's camera."""
    # The launcher corrects only a stream it bridges: what is saved for any other camera is applied by no start.
    if row["stream"] is None:
        return False
    saved = row["plan"] is not None and row["plan"]["enabled"]
    # The launcher refuses to start on a switched-on choice whose calibration cannot be corrected with, or that
    # the planner refuses for it, so that start applies nothing either.
    if saved and (not row["installed"] or row["problems"] or row["plan_problem"] is not None):
        return False
    # Started as another role, or as none: the next start publishes the camera as this role and applies this
    # role's choice to it, whatever this run applies to it now.
    if row["started_as"] != row["role"]:
        return True
    applied = row["applied"]
    if applied is None:
        return saved
    return not (saved and applied["plan_matches"] and applied["calibration_matches"])


def streams_reported(streams: StreamsState) -> bool:
    """Whether the launcher's report of this run's camera streams is at hand: it was read from the file the
    launcher named, or the state holds a camera's stream. A report that names no camera is one too: that run
    bridges none. One that was named and could not be used is not."""
    return not streams_unknown(streams) and (streams.path is not None or bool(streams.cameras))


def camera_streams(streams: StreamsState) -> dict[str, dict[str, bool]]:
    """For each camera the launcher reported it bridges in this run, by camera name: whether the bridge corrects
    its picture before it is shown and recorded. Empty when the report could not be read or names no camera.

    Read from the report alone, never from the saved plan: a choice that is saved and not applied yet must not
    be shown as a corrected picture. Answers from memory."""
    # Unknown is not "as received": nothing is said of any camera of a run whose report could not be read.
    if streams_unknown(streams):
        return {}
    return {name: {"corrected": stream.rectified} for name, stream in streams.cameras.items()}


def run_notes(roles: Sequence[tuple[str, str | None]], streams: StreamsState) -> list[str]:
    """What every calibration tool is told of this run's camera streams: a report that could not be read, else
    each role the launcher took another camera for than the station assigns it. Answers from memory."""
    # Unknown is said alone: nothing else about the run can be told without the report.
    return [STREAMS_UNREAD_NOTE] if streams_unknown(streams) else _role_notes(roles, streams)


def station_notes(roles: Sequence[tuple[str, str | None]], streams: StreamsState) -> list[str]:
    """What the rectification tool says of this run's camera streams as a whole, most pressing first: a report
    that could not be read, a run started with rectification off, no report at all, and a role the launcher
    took another camera for than the station assigns it. Answers from memory."""
    of_the_run = run_notes(roles, streams)
    if streams_unknown(streams):
        return of_the_run
    notes = []
    # Started the same way again, such a run applies no saved choice either.
    if streams.no_rectify:
        notes.append(RECTIFICATION_OFF_NOTE)
    # Without the report no camera is known to be corrected or bridged, which is not the same as none being.
    if not streams_reported(streams):
        notes.append(STREAMS_UNKNOWN_NOTE)
    return [*notes, *of_the_run]


def _roles(
    directory: Path, roles: Sequence[tuple[str, str | None]], streams: StreamsState
) -> tuple[list[_Role], str | None]:
    """Every role of the listing with the planner's word on its saved choice, and the library's sentence for a
    plan file that cannot be understood; file work and planning, for the planning worker."""
    plans, unusable = _saved_choices(directory)
    states = [
        _role_state(directory, role, assigned, streams, plans.get(role), _elsewhere(roles, role))
        for role, assigned in roles
    ]
    for state in states:
        refused, warnings = _verdict(directory, state)
        # Shown with the card, never among its ``problems``: the calibration is sound, the choice is what the
        # planner refuses, and the controls that change it must stay.
        state.row["plan_problem"] = refused
        # Listed with the card, so a warning is seen without a preview and after the restart that applies it.
        state.row["warnings"] = list(warnings)
        state.row["restart_needed"] = _waits_for_restart(state.row)
    return states, unusable


def _summary(
    states: Sequence[_Role], unusable: str | None, roles: Sequence[tuple[str, str | None]], streams: StreamsState
) -> dict[str, Any]:
    """The roles of the listing as the page is sent them, with what holds for the station as a whole."""
    notes = station_notes(roles, streams)
    # The launcher refuses to start on this file, and the save that replaces it is made from this tool.
    if unusable is not None:
        notes.insert(0, PLAN_FILE_NOTE.format(problem=unusable))
    return {
        "cameras": [state.row for state in states],
        "restart_needed": any(state.row["restart_needed"] for state in states),
        "plan_file_usable": unusable is None,
        "streams_reported": streams_reported(streams),
        # By camera, not by role: the live tiles name cameras, and a stream may be bridged under no role.
        "streams": camera_streams(streams),
        "notes": notes,
    }


def standing(directory: Path, roles: Sequence[tuple[str, str | None]], streams: StreamsState) -> dict[str, Any]:
    """For each role with the camera its correction is about: its calibration, what is saved for it with the
    planner's refusal or warnings, what this run applies and whether starting the capture stack again would
    change that (``restart_needed``, also for the station as a whole); whether the plan file could be understood
    and the launcher's report was at hand; what ``camera_streams`` says of each bridged camera; and the notes
    that say so. ``roles`` is the station's assignment of a camera to each role. File work and planning, for the
    planning worker."""
    states, unusable = _roles(directory, roles, streams)
    return _summary(states, unusable, roles, streams)


def restarts_waiting(
    directory: Path, roles: Sequence[tuple[str, str | None]], streams: StreamsState
) -> dict[str, bool]:
    """For each role, whether what is saved for it differs from what this run applies and a restart would apply
    it; file work and planning, for the planning worker."""
    return {row["role"]: row["restart_needed"] for row in standing(directory, roles, streams)["cameras"]}


# --- a picture to preview on ----------------------------------------------------------------------------------


def _episodes(root: Path) -> Iterator[Path]:
    """Every episode directory under the recording output, however its sessions are grouped. Links are not
    followed, hidden directories and copies made from a recording are passed over."""
    waiting = [(Path(root), 1)]
    listed = 0
    while waiting and listed < _MAX_LISTED_DIRECTORIES:
        directory, depth = waiting.pop()
        listed += 1
        try:
            with os.scandir(directory) as entries:
                names = [entry.name for entry in entries if entry.is_dir(follow_symlinks=False)]
        except OSError:
            # Gone or not ours to list since it was found: it holds no take to offer.
            continue
        for name in names:
            if name.startswith(".") or name.endswith(DERIVED_SUFFIXES):
                continue
            if EPISODE_DIR.fullmatch(name):
                yield directory / name
            elif depth < _MAX_TAKE_DEPTH:
                waiting.append((directory / name, depth + 1))


def _as_received(episode: Path, camera: str) -> bool:
    """Whether a take's own records say the video of ``camera`` was recorded as received. A record that
    cannot be read does not: unknown is not "as received", and a preview would correct corrected video."""
    try:
        return recorded_rectification(episode, camera) is None
    except CalibrationRefusal:
        return False


def _video_size(episode: Path, camera: str) -> tuple[int, int] | None:
    """The picture size of a camera's video in a take, or None when the video cannot be opened."""
    try:
        return CalibrationTake(episode).image_size(camera)
    except Exception:  # noqa: BLE001 -- a damaged take raises whatever its reader happened to trip over
        return None


def newest_uncorrected_takes(output_root: Path, cameras: Mapping[str, tuple[int, int] | None]) -> dict[str, Path]:
    """For each camera, the finalized take changed last that holds its video as received at the size given
    with it (any size for None); a camera with none is left out. The listing and the preview both ask here, so
    the take one promises is the take the other uses. File work."""
    # A name that is not one path component would look outside the episode it is joined to.
    plain = [name for name in cameras if name and name == os.path.basename(name) and "\x00" not in name]
    # Asked at every listing, and with every camera live there is none to look for: the output is not walked.
    if not plain:
        return {}
    found: dict[str, list[tuple[float, str]]] = {name: [] for name in plain}
    for episode in _episodes(output_root):
        for name, takes in found.items():
            try:
                changed = os.stat(episode / f"{name}.mp4").st_mtime
            except OSError:
                continue
            # A pending take is renamed once it is finalized, so only a finalized one has this name and this
            # file: a kept take, or one the capture checks set aside in quarantine, whose video is as received.
            if os.path.isfile(episode / "zarr.json"):
                takes.append((changed, str(episode)))
    newest: dict[str, Path] = {}
    for name, takes in found.items():
        wanted, opened = cameras[name], 0
        for _changed, episode in sorted(takes, reverse=True):
            if not _as_received(Path(episode), name):
                continue
            if wanted is not None:
                # Telling a video's size starts a decoder, so only so many takes are opened in one search.
                if opened == _MAX_OPENED_TAKES:
                    break
                opened += 1
                if _video_size(Path(episode), name) != wanted:
                    continue
            newest[name] = Path(episode)
            break
    return newest


def _take_picture(episode: Path, camera: str) -> np.ndarray:
    """The middle frame of a camera's video in a take: a calibration take shows its board there, where its
    first frames show the operator walking up."""
    take = CalibrationTake(episode)
    frames = take.frames(camera, [take.frame_count(camera) // 2])
    try:
        _index, frame = next(frames)
    finally:
        # The generator holds the decoder until it is closed.
        frames.close()
    return frame


def _picture(
    camera: str, live_jpeg: bytes | None, output_root: Path, solved_wh: tuple[int, int]
) -> tuple[np.ndarray, str]:
    """A picture of ``camera`` as it is received, and where it came from: the live picture when the capture
    server delivers the camera, else a frame of the newest take that holds it uncorrected at the size its
    calibration was solved at. Refused (409) without either."""
    if live_jpeg is not None:
        picture = decoded_jpeg(live_jpeg)
        if picture is None:
            raise CalibrationRefusal(409, "the live picture could not be decoded")
        shown = size_wh(picture)
        # Any other size is another picture, and how it relates to the calibrated one would be a guess.
        if shown != solved_wh:
            raise CalibrationRefusal(
                409,
                f"the live picture is {shown[0]}x{shown[1]}, and the calibration was solved at "
                f"{solved_wh[0]}x{solved_wh[1]}",
            )
        return picture, "live"
    episode = newest_uncorrected_takes(output_root, {camera: solved_wh}).get(camera)
    if episode is None:
        raise CalibrationRefusal(409, NO_PICTURE)
    try:
        return _take_picture(episode, camera), "take"
    except Exception:  # noqa: BLE001 -- a damaged take raises whatever its reader happened to trip over
        # What it raised can quote the store's internals, so the log gets it and the page a sentence.
        logger.exception("A recorded take could not be read for a rectification preview")
        raise CalibrationRefusal(409, "the newest take of this camera could not be read") from None


def _tile(image: np.ndarray) -> str:
    """A preview picture as the page is sent it: shrunk to a bounded size, as base64 JPEG text."""
    longer = max(image.shape[:2])
    if longer > _MAX_TILE_SIDE:
        scale = _MAX_TILE_SIDE / longer
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return jpeg_text(image)


def _preview(
    directory: Path,
    role: str,
    camera: str,
    stream: CameraStream | None,
    geometry: OutputGeometry,
    live_jpeg: bytes | None,
    output_root: Path,
) -> dict[str, Any]:
    """Plan one role's rectification for ``geometry`` and show it on a picture of its camera; for the planning
    worker."""
    intrinsics = _usable_calibration(directory, role, camera)
    # The picture is what a calibration take holds: the published stream, at the calibration's own size.
    picture, source = _picture(camera, live_jpeg, output_root, intrinsics.image_size_wh)
    plan = _planned(intrinsics, stream, geometry)
    if plan.source_size_wh != size_wh(picture):
        # The bridge corrects the picture it receives, which the published one is a box downscale of.
        # OpenCV's resize keeps pixel areas aligned, which is the relation the planner scales the lens by.
        picture = cv2.resize(picture, plan.source_size_wh, interpolation=cv2.INTER_LINEAR)
    received, corrected = preview_tiles(picture, plan)
    return finite(
        {
            "tiles": {"received": _tile(received), "corrected": _tile(corrected)},
            # The pictures' own sizes: the tiles are shrunk for sending.
            "received_size_wh": list(plan.source_size_wh),
            "corrected_size_wh": list(size_wh(corrected)),
            "figures": plan.figures(),
            "warnings": list(plan.warnings),
            "source": source,
        }
    )


# --- requests -------------------------------------------------------------------------------------------------


def _role_named(raw: Any) -> str:
    """A camera role a request names; a 400 for anything else."""
    if not isinstance(raw, str) or raw not in ROLE_INTRINSICS:
        raise CalibrationRefusal(400, f"role must be one of {', '.join(ROLE_INTRINSICS)}")
    return raw


def parse_preview_request(body: Mapping[str, Any]) -> tuple[str, OutputGeometry]:
    """The role and the geometry a preview request names. A geometry the planner would not take is refused
    (409) in the planner's words; a malformed role is a 400."""
    role = _role_named(body.get("role"))
    try:
        return role, checked_geometry(OutputGeometry.from_record(body))
    except RectificationError as refused:
        # JSON carries whole numbers of any size: one no float can hold is refused here too, as no number.
        raise CalibrationRefusal(409, str(refused)) from None


def parse_plan_request(body: Mapping[str, Any]) -> dict[str, Any]:
    """The roles a save names, each with its choice or None for a role that is not to be corrected; a 400 for
    a body that names no roles or one this station does not have. The choices themselves are checked when
    they are planned."""
    cameras = body.get("cameras")
    if not isinstance(cameras, dict):
        raise CalibrationRefusal(400, "cameras must be an object of camera role to its choice or null")
    return {_role_named(role): choice for role, choice in cameras.items()}


def _checked_change(
    directory: Path, role: str, camera: str | None, stream: CameraStream | None, entry: Any
) -> dict[str, Any]:
    """One role's choice as it is saved, after planning it when it is switched on: what cannot be planned now
    would stop the capture stack's next start. Refused (409) with the planner's sentence."""
    try:
        choice = _checked_choice(entry)
    except RectificationError as refused:
        raise CalibrationRefusal(409, str(refused)) from None
    # A choice that is switched off is kept for the day it is switched on, and corrects nothing until then.
    if choice["enabled"]:
        _planned(_usable_calibration(directory, role, camera), stream, OutputGeometry.from_record(choice))
    return choice


def _save(
    directory: Path, changes: Mapping[str, Any], assigned: Mapping[str, str | None], streams: StreamsState
) -> None:
    """Check every change and, when all of them stand, write the plan file; for the planning worker, on which
    one save reads, adds to and writes the file before the next begins. A refusal names the role it is about
    beside its sentence, and nothing is written."""
    plans = read_plans(directory)
    for role, entry in changes.items():
        if entry is None:
            plans.pop(role, None)
            continue
        camera, stream = role_camera(streams, role, assigned.get(role), _elsewhere(list(assigned.items()), role))
        try:
            plans[role] = _checked_change(directory, role, camera, stream, entry)
        except CalibrationRefusal as refusal:
            raise CalibrationRefusal(refusal.status, refusal.detail, {"role": role}) from None
    try:
        write_plan(directory, plans)
    except OSError:
        logger.exception("The rectification choices could not be written")
        raise CalibrationRefusal(503, PLAN_NOT_WRITTEN) from None


def _listing(
    directory: Path,
    roles: Sequence[tuple[str, str | None]],
    streams: StreamsState,
    live: Mapping[str, bool],
    output_root: Path,
) -> dict[str, Any]:
    """The listing with where each role's preview picture would come from: the live picture where the backend
    holds one of the camera as it is received (``live``), else the take a preview would use; for the planning
    worker."""
    states, unusable = _roles(directory, roles, streams)
    listing = _summary(states, unusable, roles, streams)
    # The take a preview would be made on: of the size the role's calibration was solved at, where there is one.
    wanted = {
        state.camera: None if state.intrinsics is None else state.intrinsics.image_size_wh
        for state in states
        if state.camera is not None and not live.get(state.camera, False)
    }
    recorded = newest_uncorrected_takes(output_root, wanted)
    for row in listing["cameras"]:
        camera = row["camera"]
        row["preview_source"] = "live" if live.get(camera, False) else "take" if camera in recorded else None
    return listing


class RectificationHost(TakeHost, CopyHost, Protocol):
    """What the rectification tool asks of the calibration service: what is here for the listing, the preview
    and the save, and what looking through a take and copying one ask (``TakeHost``, ``CopyHost``). All of it
    but resolving a take answers on the event loop, where the station in use and the live pictures are kept."""

    def calibration_dir(self) -> Path:
        """The calibration directory, resolved now."""
        ...

    def camera_for(self, role: str) -> str | None:
        """The camera the station in use assigns to a role (``ego``, ``wrist_left``, ``wrist_right``)."""
        ...

    async def refresh_roles(self) -> None:
        """Read again which camera fills each role where that is kept in a file; ``camera_for`` then answers
        from memory."""
        ...

    def live_picture(self, camera: str | None) -> Any | None:
        """The newest picture the backend holds of a camera, with its JPEG as ``jpeg``; None when the capture
        server does not deliver that camera, or its last picture is too old to call live."""
        ...


class RectificationService:
    """One station's rectification tool: the listing, a preview of a choice, and saving the choices.

    It asks the calibration service (``RectificationHost``) where the calibration directory is, which camera
    the station assigns a role and for a camera's live picture, on the event loop; everything else is file
    work and planning, on the planning worker.
    """

    def __init__(
        self,
        *,
        host: RectificationHost,
        streams: StreamsState,
        output_root: Path,
        take_asked: Callable[[], bool] = lambda: False,
    ) -> None:
        """``host`` is the calibration service, ``streams`` what the launcher applied in this run, and
        ``output_root`` the recording output, where a take to preview on is looked for. ``take_asked`` says
        whether the recorder was asked for a take whose start it has not answered yet, for the copy job."""
        self._host = host
        self._streams = streams
        self._output_root = Path(output_root)
        #: Looking through a kept take one frame at a time; its decoding and planning run on the planning worker.
        self.takes = TakeInspection(host=host, output_root=self._output_root, run=planned)
        #: The corrected copy of a kept take, written in the background.
        self.copies = RectifiedCopyService(host=host, output_root=self._output_root, take_asked=take_asked)

    async def aclose(self) -> None:
        """Stop what the tool runs in the background, when the application stops: a copy being written is
        told to stop and removes what it made, and the video being looked through is closed."""
        await self.copies.aclose()
        await self.takes.aclose()

    async def _roles(self) -> list[tuple[str, str | None]]:
        """Every role with the camera the station assigns it now."""
        await self._host.refresh_roles()
        return [(role, self._host.camera_for(role)) for role in ROLE_INTRINSICS]

    def _live_picture(self, camera: str | None) -> Any | None:
        """The live picture a preview of ``camera`` may be made on: the host's, unless this run corrects the
        camera's video or cannot say whether it does. A corrected picture corrected again would be shown as
        what the camera sends."""
        corrected = self._streams.rectified(camera) or streams_unknown(self._streams)
        return None if corrected else self._host.live_picture(camera)

    async def listing(self) -> dict[str, Any]:
        """For each camera role: the calibration its correction rests on, what is saved with the planner's
        refusal or warnings for it, what this run applies and where a preview's picture would come from;
        whether anything saved waits for a restart; and the notes on the plan file, on the launcher's report
        and on a role the launcher and the station fill differently."""
        roles = await self._roles()
        cameras = [
            role_camera(self._streams, role, assigned, _elsewhere(roles, role))[0] for role, assigned in roles
        ]
        # Asked here: the live pictures belong to the event loop.
        live = {camera: self._live_picture(camera) is not None for camera in cameras if camera is not None}
        return await planned(_listing, self._host.calibration_dir(), roles, self._streams, live, self._output_root)

    async def preview(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Plan one role's rectification for the geometry sent and answer with a picture of its camera before
        and after, the plan's figures and its warnings."""
        role, geometry = parse_preview_request(body)
        roles = await self._roles()
        camera, stream = role_camera(self._streams, role, dict(roles)[role], _elsewhere(roles, role))
        if camera is None:
            raise CalibrationRefusal(409, f"no camera is assigned to the {ROLE_PHRASES[role]} role")
        slot = self._live_picture(camera)
        return await planned(
            _preview,
            self._host.calibration_dir(),
            role,
            camera,
            stream,
            geometry,
            None if slot is None else slot.jpeg,
            self._output_root,
        )

    async def save_plan(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Save the choices sent, each planned first, and answer with the listing. Nothing is applied until
        the capture stack is started again, which the listing's ``restart_needed`` says."""
        changes = parse_plan_request(body)
        assigned = dict(await self._roles())
        await planned(_save, self._host.calibration_dir(), changes, assigned, self._streams)
        return await self.listing()
