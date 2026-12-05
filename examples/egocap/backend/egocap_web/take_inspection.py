# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Looking through a kept take one frame at a time: the frame as recorded, corrected to the lens's whole view,
and in the framing that is, or would be, stored.

Everything rests on the take's own files: the calibration frozen in its session and the record of what was
done to its video when it was recorded (``egocap.calibration.rectification_files``). The station's current
calibration is never read here: it may have been solved after the take, and a picture corrected with it would
show a lens the take never passed through. A session that holds no calibration for a camera gets the picture
as recorded and a sentence that says so.

A take recorded already corrected holds only the corrected picture. That picture is shown as what was
recorded and stored; the picture the lens delivered was never written, so neither it nor the lens's whole view
is made up from what is left.

A take is chosen from the recordings browser's own listing (``recordings.directory_listing``), with the folders
that hold copies made from a recording left out. What may be looked through is a finished take: kept, or
marked bad by the capture checks, flagged in its session or set apart in quarantine, which an operator looks
at to see what the checks saw. A take that still waits to be recovered or discarded, and one that was rejected
or discarded, is not listed as a take and not opened, whatever its directory is named: what became of a take
is asked of the record its session keeps of it, by the recorder's own reading
(``rectified_copy.recorded_outcome``). One request decodes one frame and answers with the views asked
for, each no larger than a cap. Stepping through a video would otherwise start a decoder and seek for every
step, so the video being looked at stays open, with the frames decoded last, until another is opened or
nothing has asked for a while. Describing a take and showing a frame run on the planning worker, one piece at a
time; listing folders opens no video and runs on a thread of the default pool, so it does not wait behind them.

What a take's files claim is weighed before it is believed, because memory would otherwise be bounded by the
take and not by the backend. A take that claims more frames than a day of recording holds (``MAX_TAKE_FRAMES``)
is refused before a row of its times is read, and a take is described from the shape of its times and their two
ends. A video that declares a picture larger than the planner's own largest (``MAX_PICTURE_PIXELS``) is refused
before a frame is decoded. Nothing is read through a link, and a take that is not in the session it was
recorded in cannot say how its video was recorded, so nothing of it is shown corrected.

Listing the recording output and showing pictures of takes is browsing recordings over the web, so all of it is
held to the recordings browser's switch (``recordings.browsing_refusal``): on a station that left it off,
nothing is listed, described or shown, whatever credential the request carries.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import re
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from egocap.calibration import files, rectification_files
from egocap.calibration.board import CalibrationError
from egocap.calibration.files import (
    FISHEYE,
    PINHOLE,
    ROLE_INTRINSICS,
    CalibrationFileError,
    Intrinsics,
    load_intrinsics,
)
from egocap.calibration.rectification_files import (
    TAKE_OUTSIDE_SESSION,
    TakeRecordError,
    record_size_problem,
    take_lens,
    take_sessions,
)
from egocap.calibration.rectify import OutputGeometry, RectificationError, RectificationPlan
from egocap.calibration.rectify_take import (
    DEFAULT_OUTPUT_SIZE_WH,
    CameraRectification,
    other_cameras_lens,
    picture_too_large,
    plan_for_video,
)
from egocap.calibration.take import CalibrationTake

from . import recordings
from .calibration_common import (
    DERIVED_SUFFIXES,
    EPISODE_DIR,
    ROLE_PHRASES,
    CalibrationRefusal,
    bounded,
    finite,
    jpeg_text,
    sendable,
    size_wh,
)
from .rectified_copy import (
    MAX_PICTURE_PIXELS,
    TAKE_IN_NO_SESSION,
    camera_name,
    copy_geometry,
    copy_place,
    recorded_outcome,
    refuse_unless_browsable,
)
from .session_roles import recorded_roles

__all__ = ["MAX_PICTURE_PIXELS", "TAKE_IN_NO_SESSION"]

logger = logging.getLogger("isaaccapture.egocap.take_inspection")

#: The views of a frame, as a request names them: as recorded, corrected to the lens's whole view, and in the
#: stored framing.
RECORDED, CORRECTED, STORED = "recorded", "corrected", "stored"
VIEWS = (RECORDED, CORRECTED, STORED)
#: How a take's video was recorded, as a reply says it.
AS_RECEIVED, RECORDED_CORRECTED, UNKNOWN = "as_received", "corrected", "unknown"

NOT_A_FOLDER = "that folder is not in the recording output"
TAKE_UNREADABLE = "the take could not be opened: its recorded data is damaged"
#: What a take's description says of a lens file its session holds and this software cannot read.
LENS_UNREADABLE = "the file could not be read, or is in a newer layout than this software reads"
#: Why two of the three views are not shown of a take whose video was corrected when it was recorded.
LENS_VIEW_NOT_KEPT = (
    "this take was recorded already corrected: the picture the lens delivered was not kept, and it cannot be made "
    "from the corrected one"
)
NO_ROLE = (
    "choose which of the station's cameras this video is from: the take's session keeps each camera's calibration "
    "under its role"
)
#: Why the station's own file is not used where a take's session holds none.
NOT_THE_STATIONS = (
    "the station's current calibration is not used here, because it may not be the one the take was recorded under"
)

#: What the take a request names is resolved for; a request always names its take.
_TOOL = "rectification"
#: The longer side a view is sent at when a request names none, and the bounds a request's own is held to. A
#: picture as a camera delivers it is megabytes as a JPEG, and the page shows up to three side by side.
_DEFAULT_SIDE, _MIN_SIDE, _MAX_SIDE = 960, 160, 1280
#: The longest folder path a listing request may name.
_MAX_PATH_CHARS = 1024
#: Seconds after the last request at which the open video is closed and its frames are let go of.
_IDLE_SECONDS = 60.0
#: The memory the frames decoded last may take, in bytes: at a station's largest picture a few dozen frames.
_FRAME_CACHE_BYTES = 256 * 1024 * 1024
#: Frames worth decoding and discarding rather than seeking over: a seek restarts at a key frame, so over a
#: short gap it decodes more than walking does.
_WALK_FRAMES = 48
#: Frames decoded ahead of a step backwards, so that the steps after it are answered from memory: every step
#: back would otherwise seek to a key frame and decode up to the frame again.
_BACK_WINDOW_FRAMES = 32
#: The plans kept for the open video: the whole view and the stored framing, at the sizes last asked for.
_MAX_PLANS = 4
#: The pixels the kept plans' maps may hold together. A plan keeps its maps, eight bytes a pixel, so this is
#: 256 MiB, as much as the frames kept. Every kept plan counts, the newest too. The budget holds the two plans
#: one frame is shown through at their largest (a stored framing of ``MAX_OUTPUT_SIDE_PX`` a side and the whole
#: view at the largest size a view is sent at, 222 MB together), so a frame's plans are made once. A plan whose
#: maps alone were more would be used for its frame and not kept. While a plan is being made it takes what the
#: planner takes, about a hundred bytes a pixel: 1.7 GB for the largest framing, given back when it is made.
_MAX_PLAN_PIXELS = 32 * 1024 * 1024
#: The most frames a take's files may claim for one camera: a day of recording at 120 frames a second, which is
#: more than a station's cameras deliver. The times of that many frames are 80 megabytes, kept while the video
#: is open. A recorder cannot have written more, so a larger claim is refused before a row of it is read.
MAX_TAKE_FRAMES = 24 * 60 * 60 * 120
#: The colour and the fractional bits of the outline of the stored part on the whole view.
_OUTLINE_BGR, _OUTLINE_SHIFT = (0, 255, 0), 3
_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}")


class TakeHost(Protocol):
    """What looking through a take asks of the calibration service."""

    def camera_for(self, role: str) -> str | None:
        """The camera the station in use assigns to a role, from memory."""
        ...

    async def refresh_roles(self) -> None:
        """Read again which camera fills each role where that is kept in a file."""
        ...

    def resolve_take(self, take: str | None, tool: str) -> Path:
        """The finalized episode directory a take names, relative to the recording output; refused when it
        names none. Looks at the filesystem, for a worker thread."""
        ...

    def take_name(self, episode_dir: Path) -> str:
        """An episode directory as the page names it: its path relative to the recording output."""
        ...


@dataclass(frozen=True)
class FrameRequest:
    """One frame of one camera of a take, and how it is to be shown."""

    take: str
    camera: str
    #: The station role whose files in the take's session describe the camera; None to have it found.
    role: str | None
    frame: int
    views: tuple[str, ...]
    #: The longer side each view is sent at, at most.
    max_side: int
    #: The framing a copy of the take would be stored in, for a take recorded as received.
    geometry: OutputGeometry
    #: Whether that framing gets the oversample its reduction needs, as a copy that states none does.
    oversample_as_needed: bool


def _whole(raw: Any, what: str, least: int) -> int:
    """A whole number of at least ``least`` from a request; a 400 for anything else. A bool is not one."""
    if type(raw) is not int or raw < least:
        raise CalibrationRefusal(400, f"{what} must be a whole number of at least {least}")
    return raw


def _views_named(raw: Any) -> tuple[str, ...]:
    """The views a request asks for, in the order they are always shown; all of them when it names none."""
    if raw is None:
        return VIEWS
    if not isinstance(raw, list) or not raw or any(view not in VIEWS for view in raw):
        raise CalibrationRefusal(400, f"views must name one or more of {', '.join(VIEWS)}")
    return tuple(view for view in VIEWS if view in raw)


def stored_geometry(raw: Any) -> tuple[OutputGeometry, bool]:
    """The stored framing a request states, read as a copy's request states its picture, and whether it leaves
    the oversample to what the picture needs; the framing a copy gets when nothing is chosen, for a request
    that states none."""
    return (OutputGeometry(DEFAULT_OUTPUT_SIZE_WH), True) if raw is None else copy_geometry(raw)


def parse_frame_request(body: Mapping[str, Any]) -> FrameRequest:
    """The frame a request asks for and how to show it. A malformed field is a 400; a stored framing the planner
    would not take is refused (409) in its words."""
    take = body.get("take")
    if not isinstance(take, str) or take.strip() == "":
        raise CalibrationRefusal(400, "take must be a path under the recording output")
    role = body.get("role")
    if role is not None and (not isinstance(role, str) or role not in ROLE_INTRINSICS):
        raise CalibrationRefusal(400, f"role must be one of {', '.join(ROLE_INTRINSICS)}, or left out")
    side = body.get("max_side")
    # Held to the bounds, not refused: a page asks for the size its window has, which may be any.
    max_side = _DEFAULT_SIDE if side is None else min(max(_whole(side, "max_side", 1), _MIN_SIDE), _MAX_SIDE)
    geometry, as_needed = stored_geometry(body.get("geometry"))
    return FrameRequest(
        take=take,
        camera=camera_name(body.get("camera")),
        role=role,
        frame=_whole(body.get("frame"), "frame", 0),
        views=_views_named(body.get("views")),
        max_side=max_side,
        geometry=geometry,
        oversample_as_needed=as_needed,
    )


# --- the listing a take is chosen from --------------------------------------------------------------------------


def _as_take(directory: Path, output_root: Path) -> tuple[bool, str | None]:
    """Whether a directory is a take to look through, and what became of it by the record its session keeps
    (``recorded_outcome``: kept, flagged or quarantined; None when no record says). A take is named as an
    episode, holds what the recorder writes last, and is finished by that record. Reads files."""
    if EPISODE_DIR.fullmatch(directory.name) is None or not os.path.isfile(directory / "zarr.json"):
        return False, None
    try:
        return True, recorded_outcome(directory, output_root)
    except CalibrationRefusal:
        # Still waiting by its record, or a record nobody can use: opening it would be refused the same way.
        return False, None


def take_listing(output_root: Path, path: str) -> dict[str, Any]:
    """The folders under ``path`` of the recording output, as the recordings browser lists them, each marked
    as a take to look through or not, with what became of a take that is one (``outcome``); a 404 for a path
    that leads to no folder there. Files are left out: a take is a folder. So are the folders of copies made
    from a recording, which are not takes to look through. File work, for a worker thread."""
    base = Path(output_root).resolve()
    listing = recordings.directory_listing(base, path)
    if listing is None:
        raise CalibrationRefusal(404, NOT_A_FOLDER)
    folders = []
    for entry in listing["entries"]:
        # Without regard to case: on a disk that ignores it, another spelling names the same folder of copies.
        if not entry["is_dir"] or entry["name"].casefold().endswith(DERIVED_SUFFIXES):
            continue
        take, outcome = _as_take(base / path / entry["name"], base)
        folders.append({"name": entry["name"], "take": take, "outcome": outcome, "mtime": entry["mtime"]})
    return {"path": listing["path"], "entries": folders}


# --- what a take's own files say of a camera --------------------------------------------------------------------


def _number(value: Any) -> int | float | None:
    """A number a file states, when a reply can carry it: real and finite."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return value if math.isfinite(value) else None
    except OverflowError:
        # A whole number too large for a float is no measurement.
        return None


def _numbers(value: Any, count: int) -> list[int | float] | None:
    """A list of exactly ``count`` numbers a file states, or None for anything else."""
    if not isinstance(value, list) or len(value) != count:
        return None
    read = [_number(item) for item in value]
    return None if None in read else read


def _matrix(value: Any) -> list[list[int | float]] | None:
    """A camera matrix a file states, three rows of three numbers, or None for anything else."""
    rows = [_numbers(row, 3) for row in value] if isinstance(value, list) and len(value) == 3 else [None]
    return None if None in rows else rows


def _calibration_facts(name: str, record: Mapping[str, Any]) -> dict[str, Any]:
    """What a reply says of a lens calibration file: its name, lens model, solve error and date, each as far
    as the file states it in a form a page can show."""
    model, stamp, camera = record.get("model"), record.get("calibrated_at"), record.get("camera")
    return {
        "file": name,
        "model": model if model in (PINHOLE, FISHEYE) else None,
        "rms_px": _number(record.get("rms_calibrate_camera")),
        "calibrated_at": stamp if sendable(stamp) else None,
        # The camera the solve was made for, which is what tells whose file this is in the take's session.
        "camera": camera if sendable(camera) else None,
    }


def _calibration_words(facts: Mapping[str, Any]) -> str:
    """A calibration file's facts as the clause that names it in a sentence."""
    stamp = facts["calibrated_at"]
    said = [
        None if facts["model"] is None else f"{facts['model']} lens model",
        None if facts["rms_px"] is None else f"error {facts['rms_px']:.2f} px",
        # The date and time as the station wrote them; any other text is not a date to show.
        f"calibrated {stamp[:10]} {stamp[11:16]}" if stamp is not None and _STAMP.match(stamp) else None,
    ]
    parts = [part for part in said if part is not None]
    return f"{facts['file']} ({', '.join(parts)})" if parts else facts["file"]


def _recorded_figures(applied: Mapping[str, Any]) -> dict[str, Any]:
    """The figures of the correction a take was recorded with, from its own record, under the keys the planner's
    figures have. A figure the record does not state in its shape is left out as None."""
    K = _matrix(applied.get("K"))
    density = applied.get("source_pixels_per_output_pixel")
    return {
        "outside_share": _number(applied.get("outside_share")),
        "field_of_view_deg": _numbers(applied.get("field_of_view_deg"), 2),
        "source_pixels_per_output_pixel": (
            {"centre": _number(density.get("centre")), "worst": _number(density.get("worst"))}
            if isinstance(density, dict)
            else None
        ),
        "principal_point": None if K is None else [K[0][2], K[1][2]],
        "K": K,
        "oversample": _number(applied.get("oversample", 1)),
        "table_size_wh": _numbers(applied.get("table_size_wh"), 2),
    }


def _how_recorded(episode: Path, camera: str) -> tuple[str, dict[str, Any] | None, str | None]:
    """How a take's video of ``camera`` was recorded by the take's own records: as received, or corrected with
    the record of the correction, or unknown with the library's sentence for why. Reads files."""
    # The record of a run that corrected its video stays in the session. A take that has left it reads as
    # recorded as received, and shown corrected it would be bent a second time: unknown, as a copy of it is.
    if not rectification_files.knows_how_recorded(episode):
        return UNKNOWN, None, TAKE_OUTSIDE_SESSION
    try:
        applied = rectification_files.recorded_rectification(episode, camera)
    except TakeRecordError as unknown:
        return UNKNOWN, None, bounded(unknown)
    return (AS_RECEIVED, None, None) if applied is None else (RECORDED_CORRECTED, applied, None)


def _record_problem(episode: Path, camera: str, video_size_wh: tuple[int, int]) -> str | None:
    """Why the record of a video recorded corrected does not describe that video, in the library's sentence:
    it describes no corrected camera, or one of another picture size. None when it does. Reads files."""
    try:
        # The lens file is read only for a video recorded as received, which this one is not.
        seen = rectification_files.camera_as_recorded(episode, camera, episode / ROLE_INTRINSICS["ego"])
    except (TakeRecordError, CalibrationFileError) as unusable:
        return bounded(unusable)
    return record_size_problem(seen, video_size_wh)


def _session_lenses(episode: Path) -> dict[str, dict[str, Any] | None]:
    """For each camera role, the lens calibration the take's own session holds: its file's facts, or None when
    the session holds none for the role. A file that cannot be read is named with nothing else known of it but
    that (``problem``): a copy leaves its camera out, so it must not read as the calibration in use.
    Reads files."""
    sessions = take_sessions(episode)
    lenses: dict[str, dict[str, Any] | None] = {}
    for role in ROLE_INTRINSICS:
        # A file a recorder did not write, a link or a pipe, is not read and counts as not held.
        held, _unread = take_lens(sessions, role)
        if held is None:
            lenses[role] = None
            continue
        try:
            record = files.read_json_object(held)
            # A layout newer than this build reads: its keys may mean something else there, so none is taken.
            files.refuse_newer_layout(record, held.name)
        except CalibrationFileError:
            lenses[role] = {**_calibration_facts(held.name, {}), "problem": LENS_UNREADABLE}
            continue
        lenses[role] = _calibration_facts(held.name, record)
    return lenses


def _role_of(
    camera: str,
    lenses: Mapping[str, Mapping[str, Any] | None],
    recorded: Mapping[str, str],
    assigned: Mapping[str, str | None],
) -> tuple[str | None, str | None]:
    """The role whose files in the take's session describe a camera, and how that was told: by the take's own
    session (``take``), which is the camera a file of the session is stamped for, else the role the session's
    record of its camera roles (``recorded``) gives the camera; else by the role the station assigns the
    camera now (``station``), which may be another than it filled when the take was recorded; neither when
    nothing tells."""
    for role, lens in lenses.items():
        if lens is not None and lens["camera"] == camera:
            return role, "take"
    for role, then in recorded.items():
        if then == camera:
            return role, "take"
    for role, now in assigned.items():
        if now == camera:
            return role, "station"
    return None, None


# --- the video being looked at ----------------------------------------------------------------------------------


@dataclass
class _OpenVideo:
    """One camera video of a take, kept open between requests with the frames decoded last. Used on the
    planning worker only."""

    episode: Path
    camera: str
    capture: cv2.VideoCapture
    #: When each frame was captured, in seconds; frame ``i`` of the video is row ``i``.
    times: np.ndarray
    fps: float
    size_wh: tuple[int, int]
    #: How the video was recorded, the record of its correction when it was corrected, and why that is unknown.
    recorded: str
    applied: dict[str, Any] | None
    recorded_note: str | None
    #: Why the record of a corrected video's correction does not describe this video, or None when it does.
    record_problem: str | None
    #: That the video declares another number of frames than the take's times have rows, or None when it does
    #: not: frame ``i`` may then not be row ``i``, and the time shown beside a picture not its own.
    count_problem: str | None
    #: The index of the frame the decoder gives next.
    position: int = 0
    #: The frames decoded last, by index, the one used last at the end.
    frames: OrderedDict[int, np.ndarray] = field(default_factory=OrderedDict)
    #: The take's own lens of each role asked for with its file's name, or the sentence for why it cannot be
    #: used.
    lenses: dict[str, tuple[Intrinsics, str] | str] = field(default_factory=dict)
    #: The plans made last, or the planner's refusal, by what they were made for.
    plans: OrderedDict[tuple[Any, ...], RectificationPlan | str] = field(default_factory=OrderedDict)

    @property
    def path(self) -> Path:
        """The video file."""
        return self.episode / f"{self.camera}.mp4"

    def close(self) -> None:
        """Give the decoder and the frames back."""
        self.capture.release()
        self.frames.clear()
        self.plans.clear()

    def _keep(self, index: int, frame: np.ndarray) -> None:
        """Remember a decoded frame, and forget those used longest ago once the memory allowed is used up."""
        self.frames[index] = frame
        self.frames.move_to_end(index)
        held = sum(kept.nbytes for kept in self.frames.values())
        # The frame just decoded always stays: it is the one being asked for.
        while held > _FRAME_CACHE_BYTES and len(self.frames) > 1:
            _oldest, dropped = self.frames.popitem(last=False)
            held -= dropped.nbytes

    def _seek(self, index: int) -> None:
        """Bring the decoder to where its next frame is ``index``.

        A seek is asked for and then checked: a decoder that lands before the frame is walked forward to it,
        and one that lands past it, or cannot say where it is, is opened again and walked from the start. The
        frame shown is then the frame numbered, whatever the build of the decoder makes of a seek.
        """
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        landed = int(self.capture.get(cv2.CAP_PROP_POS_FRAMES))
        if not 0 <= landed <= index:
            self.capture.release()
            self.capture = cv2.VideoCapture(str(self.path))
            landed = 0
        self.position = landed
        self._walk(index)

    def _walk(self, index: int) -> None:
        """Decode and discard up to ``index``; grabbing advances the decoder without converting a frame."""
        while self.position < index:
            if not self.capture.grab():
                raise CalibrationRefusal(409, f"{self.camera}.mp4 ends before frame {index}; the take is damaged")
            self.position += 1

    def _read(self, index: int) -> np.ndarray:
        """The frame the decoder stands at, which is ``index``, remembered."""
        decoded, frame = self.capture.read()
        if not decoded:
            raise CalibrationRefusal(409, f"{self.camera}.mp4 ends before frame {index}; the take is damaged")
        self.position = index + 1
        self._keep(index, frame)
        return frame

    def frame(self, index: int) -> np.ndarray:
        """Frame ``index`` of the video, decoded at most once while it is remembered."""
        kept = self.frames.get(index)
        if kept is not None:
            self.frames.move_to_end(index)
            return kept
        behind = self.position - index
        if 0 <= -behind <= _WALK_FRAMES:
            # The next frame, or one a short way on: reached by decoding, which is cheaper than a seek.
            self._walk(index)
            return self._read(index)
        window = min(_BACK_WINDOW_FRAMES, max(1, _FRAME_CACHE_BYTES // max(1, self._frame_bytes())))
        if 0 < behind <= window + 1:
            # A step backwards: the frames before it are decoded with it, so the steps that follow are remembered.
            first = max(0, index - window + 1)
            self._seek(first)
            for earlier in range(first, index):
                self._read(earlier)
            return self._read(index)
        # A jump: straight to the frame.
        self._seek(index)
        return self._read(index)

    def _frame_bytes(self) -> int:
        """The memory one decoded frame of this video takes."""
        return self.size_wh[0] * self.size_wh[1] * 3

    def planned(self, key: tuple[Any, ...], make: Callable[[], RectificationPlan]) -> RectificationPlan | str:
        """The plan ``make`` gives, or the planner's sentence for refusing it, made once while it is kept."""
        if key in self.plans:
            self.plans.move_to_end(key)
            return self.plans[key]
        try:
            plan: RectificationPlan | str = make()
        except RectificationError as refused:
            plan = str(refused)
        # A plan whose maps alone are over the budget is handed back for this frame and not kept.
        if isinstance(plan, RectificationPlan) and _pixels(plan) > _MAX_PLAN_PIXELS:
            return plan
        self.plans[key] = plan
        # A plan holds its maps, so only the last few are kept, and fewer still when their maps are large.
        while len(self.plans) > _MAX_PLANS or self._plan_pixels() > _MAX_PLAN_PIXELS:
            self.plans.popitem(last=False)
        return plan

    def _plan_pixels(self) -> int:
        """The pixels the kept plans' maps hold together; a refusal that is kept holds none."""
        return sum(_pixels(plan) for plan in self.plans.values() if isinstance(plan, RectificationPlan))


def _pixels(plan: RectificationPlan) -> int:
    """The pixels a plan's maps hold."""
    width, height = plan.table_size_wh
    return width * height


def _believable_frames(take: CalibrationTake, camera: str) -> int:
    """The frames a take's files claim for a camera, by the shape of its times; refused (409) for more than a
    recorder can have written. Nothing of the times is read."""
    claimed = take.frame_count(camera)
    if claimed > MAX_TAKE_FRAMES:
        raise CalibrationRefusal(
            409,
            bounded(
                f"this take claims {claimed} frames of camera {camera!r}, more than the {MAX_TAKE_FRAMES} a day "
                "of recording holds at 120 frames a second, so it is not opened"
            ),
        )
    return claimed


def _open_video(episode: Path, camera: str) -> _OpenVideo:
    """Open one camera video of a take to look through; refused (409) for a take that cannot be read, does
    not hold the camera, or claims more of itself than is believed. Reads files."""
    try:
        take = CalibrationTake(episode)
        if camera not in take.cameras():
            raise CalibrationRefusal(409, bounded(f"camera {camera!r} is not in this take"))
        # Weighed while it is still a claim: every row is read below, and kept while the video is open.
        _believable_frames(take, camera)
        times = take.camera_times(camera)
    except CalibrationError as unreadable:
        # The take reader's refusals are written for the operator and name no directory.
        raise CalibrationRefusal(409, bounded(unreadable)) from None
    except CalibrationRefusal:
        raise
    except Exception:  # noqa: BLE001 -- damaged metadata raises whatever its reader happened to trip over
        logger.exception("A take could not be opened to look through")
        raise CalibrationRefusal(409, TAKE_UNREADABLE) from None
    capture = cv2.VideoCapture(str(episode / f"{camera}.mp4"))
    size = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not capture.isOpened() or min(size) <= 0:
        capture.release()
        raise CalibrationRefusal(409, f"{camera}.mp4 could not be opened")
    # The size a video declares is weighed before a frame of it is decoded: a frame is three bytes a pixel.
    too_large = picture_too_large(f"{camera}.mp4", size, MAX_PICTURE_PIXELS)
    if too_large is not None:
        capture.release()
        raise CalibrationRefusal(409, bounded(too_large))
    # Without a frame there is nothing to look at, and no first frame to count the others' time from.
    if len(times) == 0:
        capture.release()
        raise CalibrationRefusal(409, bounded(f"this take holds no frames of camera {camera!r}"))
    recorded, applied, note = _how_recorded(episode, camera)
    problem = _record_problem(episode, camera, size) if recorded == RECORDED_CORRECTED else None
    declared = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    return _OpenVideo(
        episode,
        camera,
        capture,
        times,
        fps,
        size,
        recorded,
        applied,
        note,
        problem,
        _count_problem(declared, len(times)),
    )


def _count_problem(declared: int, recorded: int) -> str | None:
    """The sentence for a video that declares another number of frames than the take recorded, else None. A
    warning and no refusal: a container's count can be absent or wrong while every frame is there."""
    # A container that states no count says nothing either way.
    if declared <= 0 or declared == recorded:
        return None
    return (
        f"The video declares {declared} frames and the take recorded {recorded}, so a picture may be shown "
        "with another frame's time."
    )


# --- the views of a frame ---------------------------------------------------------------------------------------


def _fitted(size: tuple[int, int], max_side: int) -> tuple[int, int]:
    """A picture size shrunk to at most ``max_side`` on its longer side, keeping its shape, even both ways."""
    scale = min(1.0, max_side / max(size))
    return tuple(max(2, 2 * round(side * scale / 2)) for side in size)  # type: ignore[return-value]


def _tile(image: np.ndarray, max_side: int) -> dict[str, Any]:
    """A picture as a reply carries it: its own size, and its JPEG shrunk to the cap."""
    shown = image
    if max(image.shape[:2]) > max_side:
        scale = max_side / max(image.shape[:2])
        shown = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return {"jpeg": jpeg_text(shown), "size_wh": list(size_wh(image))}


def _unavailable(reason: str) -> dict[str, Any]:
    """A view that cannot be shown, with why, as a reply carries it."""
    return {"unavailable": bounded(reason)}


def _outlined(whole: np.ndarray, whole_K: np.ndarray, stored: RectificationPlan) -> np.ndarray:
    """The whole view with the part the stored framing keeps outlined. Both pictures are of ideal pinhole
    cameras that look where the lens looks, so the stored picture's border is a rectangle in the whole view."""
    width, height = stored.size_wh
    # The stored picture's outer edge, half a pixel beyond its outermost pixel centres.
    corners = np.array([[-0.5, -0.5], [width - 0.5, -0.5], [width - 0.5, height - 0.5], [-0.5, height - 0.5]])
    rays = (corners - stored.K[:2, 2]) / np.diag(stored.K)[:2]
    placed = rays * np.diag(whole_K)[:2] + whole_K[:2, 2]
    # Drawn only where it can be: a framing far wider than the whole view has corners no integer holds.
    reach = 4.0 * max(whole.shape[:2])
    if not np.all(np.abs(placed) < reach):
        return whole
    drawn = whole.copy()
    points = np.round(placed * (1 << _OUTLINE_SHIFT)).astype(np.int32)
    thickness = max(1, round(min(whole.shape[:2]) / 240))
    cv2.polylines(drawn, [points], True, _OUTLINE_BGR, thickness, cv2.LINE_AA, _OUTLINE_SHIFT)
    return drawn


def _take_lens(video: _OpenVideo, role: str) -> tuple[Intrinsics, str] | str:
    """The lens calibration the take's own session holds for a role, with its file's name, or the sentence for
    why the camera cannot be shown corrected with it. Read once for the open video."""
    if role in video.lenses:
        return video.lenses[role]
    name, phrase = ROLE_INTRINSICS[role], ROLE_PHRASES[role]
    held, unread = take_lens(take_sessions(video.episode), role)
    lens: tuple[Intrinsics, str] | str
    if held is None and unread is None:
        lens = (
            f"this take's session holds no {name}, so the {phrase}'s picture is shown only as recorded; "
            f"{NOT_THE_STATIONS}"
        )
    elif held is None:
        # A link or a pipe under the file's name is not read, and is said to be why nothing is corrected.
        lens = (
            f"in this take's session {unread}; the {phrase}'s picture is shown only as recorded, and never "
            "with the station's calibration"
        )
    else:
        try:
            read = load_intrinsics(held)
        except CalibrationFileError as unusable:
            lens = f"the take's own calibration cannot be used: {unusable}"
        else:
            # A role can change hands between takes: a file stamped for another camera is another lens. Said
            # in the words a copy of the take leaves the video out with.
            elsewhere = other_cameras_lens(read.record, video.camera, held.name)
            lens = (read, held.name) if elsewhere is None else f"the take's {elsewhere}"
    video.lenses[role] = lens
    return lens


def _stored_plan(video: _OpenVideo, lens: Intrinsics, request: FrameRequest) -> RectificationPlan | str:
    """The plan a copy of the take would be written through for the framing asked for, which is the library's
    own for a copy; or the planner's sentence for refusing it."""
    asked = CameraRectification(request.role or "", request.geometry, request.oversample_as_needed)
    key = (STORED, request.role, repr(request.geometry.record()), request.oversample_as_needed)
    return video.planned(key, lambda: plan_for_video(lens, video.size_wh, asked))


def _whole_plan(video: _OpenVideo, lens: Intrinsics, request: FrameRequest) -> RectificationPlan | str:
    """The plan that shows the lens's whole view, at the size the view is sent at; or the planner's sentence."""
    # Balance 1 keeps all the lens delivered; borders are what such a view has, so they are allowed.
    view = OutputGeometry(_fitted(video.size_wh, request.max_side), balance=1.0, allow_border=True)
    asked = CameraRectification(request.role or "", view, oversample_as_needed=True)
    return video.planned(
        (CORRECTED, request.role, view.size_wh), lambda: plan_for_video(lens, video.size_wh, asked)
    )


def _corrected_views(video: _OpenVideo, frame: np.ndarray, request: FrameRequest) -> dict[str, Any]:
    """The whole view and the stored framing of a frame recorded as received, each as far as it was asked for
    and can be made from the take's own calibration."""
    wanted = [view for view in (CORRECTED, STORED) if view in request.views]
    if request.role is None:
        return {view: _unavailable(NO_ROLE) for view in wanted}
    found = _take_lens(video, request.role)
    if isinstance(found, str):
        return {view: _unavailable(found) for view in wanted}
    lens, _name = found
    views: dict[str, Any] = {}
    stored = _stored_plan(video, lens, request)
    if STORED in wanted:
        if isinstance(stored, str):
            views[STORED] = _unavailable(stored)
        else:
            tile = _tile(stored.remap(frame), request.max_side)
            views[STORED] = {**tile, "figures": stored.figures(), "warnings": list(stored.warnings)}
    if CORRECTED in wanted:
        whole = _whole_plan(video, lens, request)
        if isinstance(whole, str):
            views[CORRECTED] = _unavailable(
                f"the lens's whole view cannot be shown as one corrected picture: {whole}"
            )
        else:
            picture = whole.remap(frame)
            outlined = not isinstance(stored, str)
            if outlined:
                picture = _outlined(picture, whole.K, stored)
            figures = {"field_of_view_deg": list(whole.field_of_view_deg), "outside_share": whole.outside_share}
            views[CORRECTED] = {**_tile(picture, request.max_side), "figures": figures, "outlined": outlined}
    return views


def _views(video: _OpenVideo, frame: np.ndarray, request: FrameRequest) -> dict[str, Any]:
    """Every view asked for of one frame, or why it cannot be shown."""
    views: dict[str, Any] = {}
    recorded = _tile(frame, request.max_side)
    if RECORDED in request.views:
        views[RECORDED] = recorded
    if video.recorded == AS_RECEIVED:
        made = _corrected_views(video, frame, request)
        # In the order the views are always shown, whichever was made first.
        views.update({name: made[name] for name in VIEWS if name in made})
        return views
    # Recorded corrected, or nobody can say: the lens's picture was not kept, or may not have been.
    not_kept = LENS_VIEW_NOT_KEPT if video.recorded_note is None else video.recorded_note
    if CORRECTED in request.views:
        views[CORRECTED] = _unavailable(not_kept)
    if STORED in request.views and video.recorded == UNKNOWN:
        views[STORED] = _unavailable(not_kept)
    elif STORED in request.views:
        # What was recorded is what is stored, and its figures are the take's own record's, when the record
        # is of this video.
        described = video.record_problem is None
        views[STORED] = {
            **recorded,
            "same_as_recorded": True,
            "figures": _recorded_figures(video.applied or {}) if described else None,
            "problem": video.record_problem,
        }
    return views


def _recorded_calibration(applied: Mapping[str, Any]) -> dict[str, Any] | None:
    """What the record of a corrected video says of the lens calibration its correction was built from, as a
    reply carries a calibration's facts; None when the record names no file."""
    calibration = applied.get("calibration")
    named = calibration.get("file") if isinstance(calibration, dict) else None
    if not sendable(named):
        return None
    stated = {
        "model": applied.get("source_model"),
        "rms_calibrate_camera": calibration.get("rms_px"),
        "calibrated_at": calibration.get("calibrated_at"),
    }
    return _calibration_facts(named, stated)


def _headline(video: _OpenVideo, request: FrameRequest) -> tuple[str, dict[str, Any] | None]:
    """The one sentence that says what is shown and what it rests on, and the facts of the calibration it
    names, when it names one."""
    if video.recorded == UNKNOWN:
        return f"Shown as recorded only: {video.recorded_note}.", None
    if video.recorded == RECORDED_CORRECTED:
        facts = _recorded_calibration(video.applied or {})
        built = "" if facts is None else f", with a correction built from {_calibration_words(facts)}"
        return (
            f"This take was recorded already corrected{built}: the picture as recorded is the stored framing.",
            facts,
        )
    if request.role is None:
        return "Shown as recorded only: which of the station's cameras this video is from is not known.", None
    found = _take_lens(video, request.role)
    if isinstance(found, str):
        return f"Shown as recorded only: {found}.", None
    lens, name = found
    facts = _calibration_facts(name, lens.record)
    return f"Corrected with the calibration frozen in this take's session: {_calibration_words(facts)}.", facts


def _frame_reply(video: _OpenVideo, request: FrameRequest, take: str) -> dict[str, Any]:
    """One frame's reply: where it lies in the take, what is shown and what it rests on, and the views."""
    count = len(video.times)
    if request.frame >= count:
        raise CalibrationRefusal(400, f"frame must be from 0 to {count - 1}: the take holds {count} frames")
    frame = video.frame(request.frame)
    # A frame of another size than the video declares would be corrected by a plan made for another picture.
    if size_wh(frame) != video.size_wh:
        raise CalibrationRefusal(409, f"{video.camera}.mp4 changes its picture size; the take is damaged")
    headline, calibration = _headline(video, request)
    # Said with every frame: which pictures stand beside the wrong time cannot be told from the count alone.
    if video.count_problem is not None:
        headline = f"{headline} {video.count_problem}"
    return finite(
        {
            "take": take,
            "camera": video.camera,
            "role": request.role,
            "frame": request.frame,
            "frames": count,
            # Seconds since the camera's first frame, by the capture times the recorder wrote.
            "time_s": float(video.times[request.frame] - video.times[0]),
            "duration_s": float(video.times[-1] - video.times[0]),
            "fps": video.fps,
            "recorded": video.recorded,
            "headline": headline,
            "calibration": calibration,
            "views": _views(video, frame, request),
        }
    )


class TakeInspection:
    """One station's look through its kept takes: the listing a take is chosen from, what a take holds, and the
    views of one frame. At most one video is open at a time."""

    def __init__(
        self,
        *,
        host: TakeHost,
        output_root: Path,
        run: Callable[..., Awaitable[Any]],
        idle_seconds: float = _IDLE_SECONDS,
    ) -> None:
        """``host`` is the calibration service and ``output_root`` the recording output. ``run`` runs file
        work on the worker every plan is made on, one piece at a time, and ``idle_seconds`` is how long the
        open video is kept after the last request."""
        self._host = host
        self._output_root = Path(output_root)
        self._run = run
        self._idle_seconds = idle_seconds
        # Touched on the worker only: the video being looked at.
        self._video: _OpenVideo | None = None
        self._idle: asyncio.TimerHandle | None = None
        # The closing under way, held here because the event loop keeps only weak references to tasks.
        self._closing: set[asyncio.Future[Any]] = set()

    async def takes(self, path: Any) -> dict[str, Any]:
        """The folders under ``path`` of the recording output, each marked as a kept take or not."""
        # Held to the recordings browser's switch before anything is read: of the request or of the disk.
        refuse_unless_browsable()
        # A NUL or an over-long name makes the path calls raise instead of answering.
        if not isinstance(path, str) or "\x00" in path or len(path) > _MAX_PATH_CHARS:
            raise CalibrationRefusal(400, "path must be a folder under the recording output")
        try:
            return await asyncio.to_thread(take_listing, self._output_root, path)
        except (OSError, RuntimeError, UnicodeEncodeError):
            # A name the filesystem will not even look up leads to no folder.
            raise CalibrationRefusal(404, NOT_A_FOLDER) from None

    async def describe(self, take: Any) -> dict[str, Any]:
        """What a kept take holds: each camera with its frames, how it was recorded and the role its files in
        the take's session are kept under; the lens calibration the session holds for each role; and whether
        a corrected copy of the take exists already."""
        # Held to the recordings browser's switch before anything is read: of the request or of the disk.
        refuse_unless_browsable()
        if not isinstance(take, str) or take.strip() == "":
            raise CalibrationRefusal(400, "take must be a path under the recording output")
        await self._host.refresh_roles()
        assigned = {role: self._host.camera_for(role) for role in ROLE_INTRINSICS}
        return await self._run(self._describe, take, assigned)

    def _describe(self, take: str, assigned: Mapping[str, str | None]) -> dict[str, Any]:
        """The description of a take; file work, for the worker."""
        episode = self._finished(take)
        try:
            reader = CalibrationTake(episode)
            cameras = reader.cameras()
            # From the shape of each camera's times and their two ends: the rows between are as many as the
            # take's files claim, and none of them is read to describe it.
            frames = {camera: _believable_frames(reader, camera) for camera in cameras}
            spans = {camera: reader.camera_time_span(camera) for camera in cameras}
        except CalibrationError as unreadable:
            raise CalibrationRefusal(409, bounded(unreadable)) from None
        except CalibrationRefusal:
            raise
        except Exception:  # noqa: BLE001 -- damaged metadata raises whatever its reader happened to trip over
            logger.exception("A take could not be opened to describe")
            raise CalibrationRefusal(409, TAKE_UNREADABLE) from None
        lenses = _session_lenses(episode)
        # The roles the session was recorded with tell more than the roles of today, which may have changed.
        roles_then = recorded_roles(episode)
        rows = []
        for camera in cameras:
            recorded, _applied, note = _how_recorded(episode, camera)
            role, told_by = _role_of(camera, lenses, roles_then, assigned)
            span = spans[camera]
            rows.append(
                {
                    "camera": camera,
                    "frames": frames[camera],
                    "duration_s": 0.0 if span is None else span[1] - span[0],
                    "recorded": recorded,
                    "recorded_note": note,
                    # Asked only of a video recorded as received: a corrected one needs no lens to be shown.
                    "role": role if recorded == AS_RECEIVED else None,
                    "role_told_by": told_by if recorded == AS_RECEIVED else None,
                }
            )
        return finite(
            {
                "take": self._host.take_name(episode),
                "cameras": rows,
                "lenses": lenses,
                "copy": self._copy_of(episode),
            }
        )

    def _finished(self, take: str) -> Path:
        """The episode directory a take's name leads to, refused unless the take is finished by the record its
        session keeps of it: a directory can carry a finished take's name while its take still waits. Looks at
        the filesystem, for the worker."""
        episode = self._host.resolve_take(take, _TOOL)
        recorded_outcome(episode, self._output_root)
        return episode

    def _copy_of(self, episode: Path) -> dict[str, Any]:
        """Where a corrected copy of a take would be written from the page, as takes are named, and whether
        one is there already; or, with no name, why none can be written there, in the sentence a copy's
        start is refused with. Looks at the filesystem."""
        try:
            place = copy_place(episode, self._output_root)
        except CalibrationRefusal as refused:
            return {"name": None, "exists": False, "problem": refused.detail}
        # A copy is never replaced, so one that is there is said before another is asked for.
        return {"name": self._host.take_name(place), "exists": os.path.lexists(place), "problem": None}

    async def frame(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """One frame of a take in the views asked for, with where it lies in the take and what the views rest
        on. The video stays open for the next request."""
        # Held to the recordings browser's switch before anything is read: of the request or of the disk.
        refuse_unless_browsable()
        request = parse_frame_request(body)
        try:
            return await self._run(self._frame, request)
        finally:
            self._keep_for_a_while()

    def _frame(self, request: FrameRequest) -> dict[str, Any]:
        """One frame's reply; decoding and planning, for the worker."""
        episode = self._finished(request.take)
        video = self._video
        # Another take, or another camera of it: the video that was open is let go of first.
        if video is None or (video.episode, video.camera) != (episode, request.camera):
            self._close()
            video = self._video = _open_video(episode, request.camera)
        try:
            return _frame_reply(video, request, self._host.take_name(episode))
        except CalibrationRefusal:
            raise
        except Exception:  # noqa: BLE001 -- a damaged video raises whatever its decoder happened to trip over
            # A decoder left in an unknown place is not read from again.
            logger.exception("A frame of a take could not be shown")
            self._close()
            raise CalibrationRefusal(409, TAKE_UNREADABLE) from None

    def _close(self) -> None:
        """Let go of the open video; for the worker."""
        video, self._video = self._video, None
        if video is not None:
            video.close()

    def _keep_for_a_while(self) -> None:
        """Start the wait after which the open video is closed, anew at each request."""
        if self._idle is not None:
            self._idle.cancel()
        self._idle = asyncio.get_running_loop().call_later(self._idle_seconds, self._close_idle)

    def _close_idle(self) -> None:
        """Close the open video once nothing has asked for a while: it holds a decoder and its frames."""
        self._idle = None
        closing = asyncio.ensure_future(self._run(self._close))
        self._closing.add(closing)
        closing.add_done_callback(self._closing.discard)

    async def aclose(self) -> None:
        """Close the open video when the application stops."""
        if self._idle is not None:
            self._idle.cancel()
            self._idle = None
        await self._run(self._close)
