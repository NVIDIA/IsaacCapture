# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The corrected copy of a kept take, as a job the page starts, watches and cancels.

The copy is the library's (``egocap.calibration.rectify_take.rectify_episode``), which the command line runs
too: it writes beside the recorded session, into a place of its own that appears complete or not at all, and
only reads the take. What is here is one job at a time around it, kept in memory: a restarted backend has none.
The job belongs to the backend, not to the page that asked for it, so it goes on when the page is closed and
is found again when it is opened.

The work runs on a thread of its own and never while a take is being written. Decoding, correcting and encoding
a video use every processor core, and the thread shares this process's interpreter with the recorder's frame
ingestion: a recorder that falls behind fails its take. So a copy is not started during a take, and one that
is running waits at its next frame while a take is written and goes on when the recorder is idle again. The
recorder says so itself as a take is about to start (``hold_for_a_take``), before the first thing a start
waits for: what the gloves do before a take, which can last seconds, else the recorder's own opening. That
goes for every take, a calibration tool's too. The look this job takes at the recorder every quarter second
is what holds the copy if that word never came, what keeps it held while a start is not answered yet
(``take_asked``), and what lets it go on afterwards: once the take has ended, or at once when its start was
refused or held. The frames the encoder still has queued are encoded at the lowest priority and on half the
processor's cores (``ENCODER_THREADS``), so the other half is free for the take.

What became of a take is asked of the record its session keeps of it, read by the recorder's own reading
(``recorded_outcome``), never from the take's name alone. A kept take is copied. One the capture checks marked
bad is looked through and not copied, flagged or set apart in quarantine: a copy holds videos and the record
of their correction, and nothing in it would say what the checks found. A take that still waits to be
recovered or discarded, and one that was rejected or discarded, is no take here at all.

A copy lands where the take's name led: in ``<session>_rectified`` under the recording output, a folder of
the output itself. A take that lies in no session folder, a copy's folder that is a link or a recorded session,
a place in the quarantine folder and a place that does not resolve under the output are refused before
anything is written (``copy_place``): a link or a take placed there by hand must not send a copy into another
recording, among the takes set apart or out of the output. The command line's ``--out`` is not held to this.

A copy is not what fills the disk under a take: none starts, and one that is running stops, when the
recordings disk has less room than the station checklist asks of a take. The limit and the figures said of it
are the checklist's own (``setup_checks.short_of_room``).

A copy is told to stop where the library reports its progress, after each frame; the library then removes all
it made. Every refusal is a ``CalibrationRefusal`` whose sentence is shown to the operator as written.

A copy reads a recorded take and is asked for from a screen that lists and shows takes, so none is started on a
station that left the recordings browser switched off (``recordings.browsing_refusal``): the control token is
no way round that switch.
"""

from __future__ import annotations

import asyncio
import logging
import os
import secrets
import shutil
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, get_args

from egocap.analytics.day_report import FLAGGED, KEPT, PENDING, QUARANTINED, take_disposition
from egocap.calibration.files import ROLE_INTRINSICS
from egocap.calibration.rectification_files import lies_in_recorded_session
from egocap.calibration.rectify import MAX_OUTPUT_SIDE_PX, OutputGeometry, RectificationError, checked_geometry
from egocap.calibration.rectify_take import (
    DEFAULT_ENCODER,
    DEFAULT_OUTPUT_SIZE_WH,
    DEFAULT_QUALITY,
    QUALITY_RANGES,
    CameraRectification,
    RectifyTakeError,
    checked_quality,
    default_rectified_dir,
    encoder_problem,
    rectified_notes,
    rectify_episode,
)
from egocap.recording.episode_layout import QUARANTINE_DIR, ManifestError
from egocap.recording.video_writer_backends import VideoEncoderKind

from . import recordings
from .calibration_common import NOT_A_TAKE, TAKE_NOT_FINISHED, CalibrationRefusal, bounded, finite
from .setup_checks import free_bytes_under, short_of_room

logger = logging.getLogger("isaaccapture.egocap.rectified_copy")

#: Where a copy stands. A job that was cancelled stays to say that nothing was written.
IDLE, RUNNING, DONE, FAILED, CANCELLED = "idle", "running", "done", "failed", "cancelled"

COPY_RUNNING = "a corrected copy is already being written; wait for it, or cancel it"
NO_COPY_RUNNING = "no corrected copy is being written"
#: Why no copy is started while the recorder is being asked for a take whose start it has not answered yet.
TAKE_STARTING = "a take is being started; write the copy once it has ended, or in a moment if it was refused"
COPY_FAILED = "the corrected copy failed unexpectedly, and nothing was written; see the backend log"
NO_VIDEO = "the take has no video of this camera"
PAUSED = (
    "Paused while a take is being recorded: writing a copy would take the processor the recorder needs. It goes "
    "on when the take has ended."
)
READING, STOPPING, WRITTEN = "Reading the take", "Stopping", "Written"
NOTHING_WRITTEN = "Cancelled. Nothing was written."
#: Every refusal of a copy's place ends by naming the command line, which writes where it is told and is not
#: held to the recording output.
TAKE_IN_NO_SESSION = (
    "this take lies directly in the recording output and not in a session's folder, so there is no place beside "
    "a session for its copy; the rectify command can be told where to write one"
)
COPY_OUTSIDE_OUTPUT = (
    "the corrected copy of this take would land outside the recording output, where none is written from the "
    "page; the rectify command can be told where to write one"
)
#: Why a take the capture checks marked bad is looked through and not copied: the copy holds videos and the
#: record of their correction, and nothing in it would say what the checks found.
COPY_OF_FLAGGED = (
    "the capture checks marked this take bad, and a corrected copy of it would not say so; from the page a copy "
    "is written of kept takes only, and the rectify command can be told where to write one"
)
#: Why a take set apart is not copied: its copy would land in the quarantine folder, beside the takes set apart.
COPY_OF_QUARANTINED = (
    "this take was set apart in quarantine, where no corrected copy is written; from the page a copy is written "
    "of kept takes only, and the rectify command can be told where to write one"
)
#: Why a take whose session's record of it cannot be used is neither shown nor copied, around the record's fault.
_OUTCOME_UNKNOWN = "what became of this take cannot be told from its session's record"
OUTCOME_UNREADABLE = f"{_OUTCOME_UNKNOWN}, which could not be looked up; it is neither shown nor copied"
#: How the refusal of a copy's folder that is a link, or is itself a recorded session, ends.
_BY_HAND = "use the rectify command, which can be told where to write"
RECORDER_UNREADABLE = (
    "whether a take is being recorded could not be read, so no corrected copy is started; try again, and see the "
    "backend log if it stays so"
)
DISK_UNREADABLE = "how much room the recordings disk has could not be read"
#: How a disk with less room than a take needs is said, before the checklist's own figures for it.
_DISK_SHORT = "the recordings disk has too little room for a take"
#: How the sentence of a copy that was stopped for the disk goes on after its reason.
_STOPPED = "so the copy was stopped and nothing was written"

#: The threads a copy's encoder program is held to: half the processor's cores, and at least one. The frames a
#: held copy has already handed its encoder are still encoded while a take starts; on every core that made
#: the start of a take over a second late where it otherwise takes a twentieth of one, and held to a third of
#: the cores it did not. Half is the round figure with the same effect.
ENCODER_THREADS = max(1, (os.cpu_count() or 2) // 2)
#: The most pixels a take's video may declare for a copy to be made of it from the page: the planner's own
#: largest picture, ``MAX_OUTPUT_SIDE_PX`` a side. One decoded frame is three bytes a pixel whatever the size of
#: the file that declares it, so a larger claim is refused before a frame is decoded.
MAX_PICTURE_PIXELS = MAX_OUTPUT_SIDE_PX * MAX_OUTPUT_SIDE_PX

#: What the take a request names is resolved for; a copy always names its take, so no tool's last take is meant.
_TOOL = "rectification"
#: How often the job looks whether a take is being written, in seconds: a take that starts under a copy holds
#: it within this long and one frame's work.
_WATCH_SECONDS = 0.25
#: How long a held copy sleeps between looks at whether it was told to stop, in seconds.
_HOLD_POLL_SECONDS = 0.1
#: How long a copy is given to notice that the application is stopping, in seconds. Not a bound on the exit:
#: shutting the worker down without waiting does not keep the interpreter from waiting for its thread, which
#: ends at the copy's next frame, once the encoder has flushed.
_STOP_SECONDS = 5.0
#: How often a running copy asks how much room the recordings disk has, in seconds: a copy writes a few
#: megabytes a second, and the floor it is held to is gigabytes.
_DISK_SECONDS = 1.0
#: The longest camera name a request may carry: a name is one component of a path.
_MAX_NAME_CHARS = 255


class _CopyStopped(Exception):
    """Raised inside the library's progress report to end a copy that was told to stop."""


class CopyHost(Protocol):
    """What the copy asks of the calibration service. ``calibration_dir`` and ``take_in_progress`` answer on
    the event loop, ``resolve_take`` on a worker thread, and ``take_name`` on either."""

    def calibration_dir(self) -> Path:
        """The calibration directory, resolved now."""
        ...

    def take_in_progress(self) -> str | None:
        """Why no heavy work may run now because the recorder is writing a take, else None."""
        ...

    def resolve_take(self, take: str | None, tool: str) -> Path:
        """The finalized episode directory a take names, relative to the recording output; refused when it
        names none. Looks at the filesystem, for a worker thread."""
        ...

    def take_name(self, episode_dir: Path) -> str:
        """An episode directory as the page names it: its path relative to the recording output. Reads no
        file, so the worker thread asks it too."""
        ...


@dataclass(frozen=True)
class CopyRequest:
    """What a start request asks for: the take, each camera video with its role, the picture and the encoding."""

    take: str
    #: Each video's name without ``.mp4``, with the station role whose lens calibration corrects it.
    cameras: Mapping[str, str]
    geometry: OutputGeometry
    #: Whether each camera gets the oversample its own reduction needs, which is so when the request states none.
    oversample_as_needed: bool
    encoder: str
    #: The quality the encoder is told; None for an encoder that has none.
    quality: int | None


@dataclass(frozen=True)
class _Progress:
    """How far a copy is: the camera being written, its frames so far and in all, and which camera that is."""

    camera: str | None = None
    written: int = 0
    #: The frames the video declares; zero when its container does not say.
    declared: int = 0
    #: The number of cameras begun so far, this one included.
    position: int = 0


@dataclass
class _Job:
    """One copy: what was asked, how far it is, and what it came to."""

    take: str
    request: CopyRequest
    #: What tells this copy from the one that replaces it.
    id: str = field(default_factory=lambda: secrets.token_hex(8))
    state: str = RUNNING
    #: Replaced whole by the worker thread, read by the event loop.
    progress: _Progress = field(default_factory=_Progress)
    error: str | None = None
    result: dict[str, Any] | None = None
    #: Set to end the copy at its next frame.
    stop: threading.Event = field(default_factory=threading.Event)
    #: Cleared while a take is being written: the copy waits at its next frame until it is set again.
    may_run: threading.Event = field(default_factory=threading.Event)
    #: Whether the copy is held for a take, as the last look found it.
    paused: bool = False
    task: asyncio.Task[None] | None = None


def recorded_outcome(episode: Path, output_root: Path) -> str | None:
    """What became of the finished take at ``episode`` by the record its session keeps of it, as the day
    report names it: kept, flagged or quarantined. None for a take no record under ``output_root`` owns, which
    its name alone then vouches for. Reads files, for a worker thread.

    Refused in a sentence for anything else: a take that waits to be recovered or discarded is not finished
    (409) whatever its directory is named, one that was rejected or discarded is no take to look at (404),
    and a record that cannot be used leaves what became of the take unknown (409). The reading is the
    recorder's own (``egocap.analytics.day_report.take_disposition``); nothing of a record is read here.
    """
    try:
        outcome = take_disposition(Path(output_root).resolve(), episode)
    except ManifestError as unusable:
        # The record's fault in the words the recorder's own scan shows, which name no file or directory.
        detail = f"{_OUTCOME_UNKNOWN} ({bounded(unusable)}); it is neither shown nor copied"
        raise CalibrationRefusal(409, detail) from None
    except (OSError, RuntimeError):
        logger.exception("A take's record could not be looked up")
        raise CalibrationRefusal(409, OUTCOME_UNREADABLE) from None
    if outcome in (None, KEPT, FLAGGED, QUARANTINED):
        return outcome
    raise CalibrationRefusal(409, TAKE_NOT_FINISHED) if outcome == PENDING else CalibrationRefusal(404, NOT_A_TAKE)


def copy_place(episode: Path, output_root: Path) -> Path:
    """Where the page's copy of the take at ``episode`` is written: the library's default place, held to the
    recording output ``output_root``. Refused (409) for a take the capture checks marked bad or set apart, for
    a take that lies directly in the output, for a copy's folder that is a link or is itself a recorded
    session, and for a place that does not resolve under the output or lies in the quarantine folder. A take
    that is not finished by its session's record is refused as ``recorded_outcome`` refuses it. Looks at the
    filesystem, for a worker thread.

    The take's name was confined to the output with links resolved; this confines where its copy goes. Without
    it a link standing as ``<session>_rectified`` sends the copy into another recorded session or out of the
    output, a take with no session folder sends it beside the output itself, and a take set apart sends it
    among the takes in quarantine.
    """
    base = Path(output_root).resolve()
    # Asked first: what became of the take decides before where its copy would go is looked at.
    outcome = recorded_outcome(episode, base)
    if outcome == FLAGGED:
        raise CalibrationRefusal(409, COPY_OF_FLAGGED)
    if outcome == QUARANTINED:
        raise CalibrationRefusal(409, COPY_OF_QUARANTINED)
    place = default_rectified_dir(episode)
    folder = place.parent
    # The session of such a take is the output itself, and "beside the session" is beside the output.
    if Path(episode).resolve().parent == base:
        raise CalibrationRefusal(409, TAKE_IN_NO_SESSION)
    if os.path.islink(folder):
        raise CalibrationRefusal(
            409,
            f"{folder.name} is a link, and a corrected copy is written only into a folder of the recording output "
            f"itself; remove the link, or {_BY_HAND}",
        )
    if base not in folder.resolve().parents:
        raise CalibrationRefusal(409, COPY_OUTSIDE_OUTPUT)
    # By where it would land too, for a take put there with no record of it. Without regard to case: on a disk
    # that ignores it, another spelling names the same quarantine folder.
    if folder.resolve().relative_to(base).parts[0].casefold() == QUARANTINE_DIR:
        raise CalibrationRefusal(409, COPY_OF_QUARANTINED)
    # A recorded session that happens to carry a copy's folder's name is a recording all the same.
    if lies_in_recorded_session(place):
        raise CalibrationRefusal(
            409,
            f"{folder.name} is a recorded session, and a corrected copy is never written into one; {_BY_HAND}",
        )
    return place


def refuse_unless_browsable() -> None:
    """Refuse (403) on a station whose recordings may not be browsed over the web, in the recordings browser's
    own sentence: listing takes, showing their pictures and copying one are that browsing under another name."""
    why = recordings.browsing_refusal()
    if why is not None:
        raise CalibrationRefusal(403, why)


def camera_name(raw: Any) -> str:
    """A camera video's name as a request gives it: one path component; a 400 for anything else."""
    plain = isinstance(raw, str) and 0 < len(raw) <= _MAX_NAME_CHARS and "\x00" not in raw
    if not plain or raw != os.path.basename(raw) or raw in (".", ".."):
        raise CalibrationRefusal(400, "cameras must name each camera video of the take by its plain name")
    return raw


def _cameras(raw: Any) -> dict[str, str]:
    """The cameras a request names with their roles: at least one, each role and each camera once."""
    if not isinstance(raw, dict) or not raw:
        raise CalibrationRefusal(400, "cameras must be an object of camera name to camera role, with at least one")
    cameras = {}
    for name, role in raw.items():
        if not isinstance(role, str) or role not in ROLE_INTRINSICS:
            raise CalibrationRefusal(400, f"each camera's role must be one of {', '.join(ROLE_INTRINSICS)}")
        cameras[camera_name(name)] = role
    # One role's calibration belongs to one camera.
    if len(set(cameras.values())) != len(cameras):
        raise CalibrationRefusal(400, "each camera role may be given to one camera")
    return cameras


def copy_geometry(raw: Any) -> tuple[OutputGeometry, bool]:
    """The picture a copy's videos are corrected into, as a request states it, and whether each camera gets the
    oversample its own reduction needs, which is so when the request states none, as on the command line. A
    400 for what is no object; a picture the planner would not take is refused (409) in its words."""
    if not isinstance(raw, dict):
        raise CalibrationRefusal(400, "geometry must be an object")
    oversample = raw.get("oversample")
    as_needed = oversample is None
    try:
        stated = OutputGeometry.from_record({**raw, "oversample": 1 if as_needed else oversample})
        return checked_geometry(stated), as_needed
    except RectificationError as refused:
        raise CalibrationRefusal(409, str(refused)) from None


def parse_copy_request(body: Mapping[str, Any]) -> CopyRequest:
    """What a start request asks for. A malformed take, camera or encoder is a 400; a picture the planner would
    not take and a quality the encoder cannot honour are refused (409) in the library's words."""
    take = body.get("take")
    if not isinstance(take, str) or take.strip() == "":
        raise CalibrationRefusal(400, "take must be a path under the recording output")
    cameras = _cameras(body.get("cameras"))
    geometry, as_needed = copy_geometry(body.get("geometry"))
    encoder = body.get("encoder", DEFAULT_ENCODER)
    if not isinstance(encoder, str) or encoder not in get_args(VideoEncoderKind):
        raise CalibrationRefusal(400, f"encoder must be one of {', '.join(get_args(VideoEncoderKind))}")
    try:
        quality = checked_quality(encoder, body.get("quality"))
    except RectifyTakeError as refused:
        raise CalibrationRefusal(409, str(refused)) from None
    return CopyRequest(take, cameras, geometry, as_needed, encoder, quality)


def copy_options() -> dict[str, Any]:
    """What a copy can be asked for, for the page's controls: each encoder with the qualities it takes and why
    it cannot be used on this computer, and the picture and encoding a copy gets when nothing is chosen. Looks
    for a program on the search path, for a worker thread."""
    encoders = []
    for name in get_args(VideoEncoderKind):
        limits = QUALITY_RANGES.get(name)
        quality = None if limits is None else {"min": limits[0], "max": limits[1], "default": DEFAULT_QUALITY}
        encoders.append({"name": name, "quality": quality, "problem": encoder_problem(name)})
    return {
        "encoders": encoders,
        "encoder": DEFAULT_ENCODER,
        # No oversample is stated: each camera then gets what its own reduction needs.
        "geometry": {**OutputGeometry(DEFAULT_OUTPUT_SIZE_WH).record(), "oversample": None},
    }


def _camera_result(camera: str, role: str, entry: Mapping[str, Any] | None, directory: Path) -> dict[str, Any]:
    """What became of one camera that was asked for, as the page reads it; reads the station's file for the
    library's notes."""
    # A name the take has no video of is in no record; said here, or a slip in a name would pass unnoticed.
    if entry is None:
        return {"camera": camera, "role": role, "rectified": False, "reason": NO_VIDEO}
    if not entry["rectified"]:
        return {"camera": camera, "role": role, "rectified": False, "reason": bounded(entry["reason"])}
    return {
        "camera": camera,
        "role": role,
        "rectified": True,
        "frames": entry["frames"],
        "source_size_wh": entry["source_image_size_wh"],
        "size_wh": entry["image_size_wh"],
        "field_of_view_deg": entry["field_of_view_deg"],
        "calibration_file": entry["calibration"]["file"],
        # Whose calibration the copy rests on: the take's own session's, or the station's as it is now.
        "calibration_source": entry["calibration_source"],
        "notes": rectified_notes(entry, directory / ROLE_INTRINSICS[role]),
    }


class RectifiedCopyService:
    """One station's corrected copies: at most one being written at a time, and the last one's outcome."""

    def __init__(
        self,
        *,
        host: CopyHost,
        output_root: Path,
        rectify: Callable[..., dict[str, Any]] = rectify_episode,
        watch_seconds: float = _WATCH_SECONDS,
        free_bytes: Callable[[Path], int] = lambda path: free_bytes_under(path, shutil.disk_usage),
        disk_seconds: float = _DISK_SECONDS,
        take_asked: Callable[[], bool] = lambda: False,
    ) -> None:
        """``host`` is the calibration service and ``output_root`` the recording output, which every copy is
        held to. ``rectify`` writes the copy and is the library's own unless a test passes one, and
        ``watch_seconds`` is how often a running copy is checked against the recorder. ``free_bytes`` answers
        how much room the disk under a directory has, as the station checklist asks it, and ``disk_seconds``
        is how often a running copy asks. ``take_asked`` says whether the recorder was asked for a take whose
        start it has not answered yet: until it has, nothing else of the recorder says a take is coming."""
        self._host = host
        self._output_root = Path(output_root)
        self._rectify = rectify
        self._watch_seconds = watch_seconds
        self._free_bytes = free_bytes
        self._disk_seconds = disk_seconds
        self._take_asked = take_asked
        self._job: _Job | None = None
        # True from a start request's admission until its job exists or it is refused.
        self._starting = False
        # One thread for the life of the service: a copy is minutes of work, which must not wait behind the
        # planner's, nor hold a thread of the executor the recorder converts a take's samples on.
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="egocap-rectified-copy")

    async def overview(self) -> dict[str, Any]:
        """The copy the service holds, what one can be asked for, and why none can be on a station whose
        recordings may not be browsed (``browsing_off``, null where they may)."""
        return {
            "job": self.status(),
            "options": await asyncio.to_thread(copy_options),
            "browsing_off": recordings.browsing_refusal(),
        }

    async def start(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Start writing a corrected copy of a kept take in the background and answer with the job. Refused
        on a station whose recordings may not be browsed, while another copy is being written, while the
        recorder is writing a take or has one to start, for a take that is not a kept one by its session's
        record, for a take whose copy has no place under the recording output, and on a disk with less room
        than a take needs."""
        # Before the request is even read: on such a station nothing it could say would be carried out.
        refuse_unless_browsable()
        request = parse_copy_request(body)
        # Claimed before the first await; a finished job is simply replaced.
        if self._starting or (self._job is not None and self._job.state == RUNNING):
            raise CalibrationRefusal(409, COPY_RUNNING)
        self._starting = True
        try:
            self._refuse_during_a_take()
            episode, place = await asyncio.to_thread(self._admitted, request.take)
            # The take was resolved off the loop; a take started meanwhile is refused like one started before.
            self._refuse_during_a_take()
            job = _Job(take=self._host.take_name(episode), request=request)
            job.may_run.set()
            # A task of its own, so the copy outlives the request and the page that asked for it.
            job.task = asyncio.create_task(self._run(job, episode, place, self._host.calibration_dir()))
            self._job = job
        finally:
            self._starting = False
        return await self.overview()

    def _admitted(self, take: str) -> tuple[Path, Path]:
        """The take a request names and where its copy goes, each refused as it must be, and the disk asked
        for room; file work, for a worker thread."""
        episode = self._host.resolve_take(take, _TOOL)
        place = copy_place(episode, self._output_root)
        short = self._too_little_room()
        if short is not None:
            raise CalibrationRefusal(409, short)
        return episode, place

    def _too_little_room(self) -> str | None:
        """Why no copy may be written for want of room on the recordings disk, as the sentence a start is
        refused with; None when there is room. Asks the filesystem, for a worker thread."""
        try:
            free = self._free_bytes(self._output_root)
        except OSError:
            # A disk that cannot say how much room it has is not written a copy on the hope that it has some.
            logger.exception("The room on the recordings disk could not be read for a corrected copy")
            return f"{DISK_UNREADABLE}, so no corrected copy is written; see the backend log"
        # The checklist's own limit and its own figures: a copy is held to what holds a take.
        short = short_of_room(free)
        if short is not None:
            return f"{_DISK_SHORT} ({short}), so no corrected copy is written; free some space first"
        return None

    def _refuse_during_a_take(self) -> None:
        """Refuse (409) while the recorder is writing a take, or was asked for one whose start it has not
        answered: the copy would compete with it for the processor. A recorder that cannot say is refused too
        (503), in a sentence: unheld, a copy could run through a take."""
        try:
            blocked = self._host.take_in_progress()
        except Exception:  # noqa: BLE001 -- whatever keeps the recorder from answering is a refusal, not a 500
            logger.exception("The recorder's state could not be read to start a corrected copy")
            raise CalibrationRefusal(503, RECORDER_UNREADABLE) from None
        if blocked is not None:
            raise CalibrationRefusal(409, blocked)
        # A take that was asked for is not being written yet, and may be a moment away from it.
        if self._take_asked():
            raise CalibrationRefusal(409, TAKE_STARTING)

    def hold_for_a_take(self) -> None:
        """Stop the running copy from handing its encoder another frame, now: a take is about to start.

        Called by the recorder on the event loop, before the first thing a start waits for (what the gloves
        do before a take, else the recorder's own opening). The copy waits where it reports its next frame,
        and what it had queued is encoded at the lowest priority, so the start of the take is not kept
        waiting. Nothing is held for good here: the look this job takes at the recorder decides from then on.
        It keeps the copy held for as long as the take's start is not answered, and lets it go on once the
        recorder is idle, as it also does after a start that was refused or held.
        """
        job = self._job
        if job is not None and job.state == RUNNING:
            job.may_run.clear()
            job.paused = True

    async def _run(self, job: _Job, episode: Path, place: Path, directory: Path) -> None:
        """Write one copy on the worker thread, hold it while a take is recorded, and keep how it ended."""
        watcher = asyncio.create_task(self._watch(job))
        try:
            job.result = await asyncio.get_running_loop().run_in_executor(
                self._worker, self._copy, job, episode, place, directory
            )
        except _CopyStopped:
            # Told to stop by the operator or at shutdown; or, with its reason kept, because the recorder could
            # not be watched or the disk ran short of room.
            job.state = CANCELLED if job.error is None else FAILED
        except RectifyTakeError as refused:
            # A writer that fails as it is closed for a copy that was told to stop is that stop, not a failure.
            if job.stop.is_set() and job.error is None:
                job.state = CANCELLED
            else:
                # The library's own refusals are written for the operator and name no directory.
                job.error, job.state = job.error or bounded(refused), FAILED
        except Exception:  # noqa: BLE001 -- a job that died must say so, not stay running for ever
            logger.exception("A corrected copy of a take failed")
            job.error, job.state = COPY_FAILED, FAILED
        else:
            job.state = DONE
        finally:
            watcher.cancel()

    async def _watch(self, job: _Job) -> None:
        """Hold the copy while the recorder writes a take, and let it go on afterwards. The recorder's state
        is read here, on the event loop; the worker thread only waits on what this sets."""
        try:
            while True:
                # A take that is asked for can wait a while before the recorder calls it under way.
                held = self._take_asked() or self._host.take_in_progress() is not None
                # Read by the worker after each frame: cleared, it waits there until this sets it again.
                if held:
                    job.may_run.clear()
                else:
                    job.may_run.set()
                job.paused = held
                await asyncio.sleep(self._watch_seconds)
        except Exception:  # noqa: BLE001 -- whatever stops the watching must stop the copy
            # A copy that cannot be held for a take is ended, never run through one.
            logger.exception("The recorder could not be watched for a corrected copy; the copy is stopped")
            job.error = COPY_FAILED
            job.stop.set()

    def _stop_on_a_full_disk(self, job: _Job) -> None:
        """End the copy, with the reason kept, when the recordings disk has less room than a take needs; on the
        worker thread. A copy must never be what fills the disk under a take."""
        try:
            free = self._free_bytes(self._output_root)
        except OSError:
            logger.exception("The room on the recordings disk could not be read; the corrected copy is stopped")
            job.error = f"{DISK_UNREADABLE}, {_STOPPED}; see the backend log"
            raise _CopyStopped from None
        short = short_of_room(free)
        if short is not None:
            job.error = f"{_DISK_SHORT} ({short}), {_STOPPED}; free some space and write the copy again"
            raise _CopyStopped

    def _copy(self, job: _Job, episode: Path, place: Path, directory: Path) -> dict[str, Any]:
        """The copy itself, on the worker thread, written to ``place``: what was written, as the page reads
        it."""
        request = job.request
        begun: list[str] = []
        # When the disk is next asked for room: at the first frame, then every so often.
        ask_disk_at = [time.monotonic()]

        def stand_aside() -> None:
            """Wait while a take is written, looking meanwhile whether the copy was told to stop."""
            while not job.may_run.wait(_HOLD_POLL_SECONDS):
                if job.stop.is_set():
                    raise _CopyStopped
            if job.stop.is_set():
                raise _CopyStopped

        def report(camera: str, written: int, declared: int) -> None:
            """Keep the latest progress for the page, and hold or stop the copy between two frames."""
            if camera not in begun:
                begun.append(camera)
            job.progress = _Progress(camera, written, declared, len(begun))
            if time.monotonic() >= ask_disk_at[0]:
                ask_disk_at[0] = time.monotonic() + self._disk_seconds
                self._stop_on_a_full_disk(job)
            stand_aside()

        cameras = {
            name: CameraRectification(role, request.geometry, request.oversample_as_needed)
            for name, role in request.cameras.items()
        }
        record = self._rectify(
            episode,
            place,
            cameras,
            station_calibration_dir=directory,
            encoder=request.encoder,
            quality=request.quality,
            progress=report,
            # Every camera is planned before the first frame is written, and a plan is the heaviest single
            # piece of the copy: a take that starts meanwhile holds the copy before each one.
            before_camera=lambda _camera: stand_aside(),
            # A video's claim of its picture size is held to a bound before a frame of it is decoded.
            max_source_pixels=MAX_PICTURE_PIXELS,
            # The other cores are a take's, should one start while frames are still queued for the encoder.
            encoder_threads=ENCODER_THREADS,
        )
        entries = record["cameras"]
        return finite(
            {
                # Named as takes are: by its place under the recording output, never by a directory.
                "copy": self._host.take_name(place),
                "encoder": request.encoder,
                "quality": request.quality,
                "cameras": [
                    _camera_result(name, role, entries.get(name), directory)
                    for name, role in request.cameras.items()
                ],
            }
        )

    def status(self) -> dict[str, Any]:
        """The copy the service holds, as the page reads it; idle when there is none."""
        job = self._job
        if job is None:
            return {"state": IDLE}
        request, progress = job.request, job.progress
        status: dict[str, Any] = {
            "state": job.state,
            "id": job.id,
            "take": job.take,
            "cameras": dict(request.cameras),
            "encoder": request.encoder,
            "quality": request.quality,
            "progress": self._fraction(job),
            "message": self._message(job),
            "paused": job.state == RUNNING and job.paused and not job.stop.is_set(),
            "camera": progress.camera,
            "frame": progress.written,
            "frames": progress.declared,
        }
        if job.state == FAILED:
            status["error"] = job.error
        if job.state == DONE:
            status["result"] = job.result
        return status

    @staticmethod
    def _fraction(job: _Job) -> float | None:
        """How much of a copy is written, from 0 to 1 over the cameras asked for; None while that cannot be
        told, as for a video whose container does not say how many frames it holds."""
        if job.state == DONE:
            return 1.0
        progress = job.progress
        if progress.camera is None:
            return 0.0
        if progress.declared <= 0:
            return None
        # A container can declare fewer frames than it holds; the bar then waits at full for that camera.
        within = min(progress.written / progress.declared, 1.0)
        return (progress.position - 1 + within) / len(job.request.cameras)

    @staticmethod
    def _message(job: _Job) -> str:
        """What a copy is doing or came to, in words for the operator."""
        if job.state == DONE:
            return WRITTEN
        if job.state == CANCELLED:
            return NOTHING_WRITTEN
        if job.state == FAILED:
            return bounded(job.error)
        # The worker reports nothing more once it has been told, so this is what the page reads until it left.
        if job.stop.is_set():
            return STOPPING
        if job.paused:
            return PAUSED
        progress, cameras = job.progress, len(job.request.cameras)
        if progress.camera is None:
            return READING
        frames = (
            f"frame {progress.written} of {progress.declared}"
            if progress.declared > 0
            else f"{progress.written} frames"
        )
        which = f" (camera {progress.position} of {cameras})" if cameras > 1 else ""
        return f"Writing {progress.camera}: {frames}{which}"

    async def cancel(self) -> dict[str, Any]:
        """Tell the running copy to stop and answer with the job. The copy hears it at its next frame; until
        its worker has left and removed what it made, the job stays running and no other copy starts."""
        job = self._job
        # A copy that finished or failed has nothing left to stop, and its outcome stays to be read.
        if job is None or job.state != RUNNING:
            raise CalibrationRefusal(409, NO_COPY_RUNNING)
        job.stop.set()
        return await self.overview()

    async def aclose(self) -> None:
        """Stop the copy being written, when the application stops, and give it a moment to remove what it
        made: its worker thread would otherwise hold the process until the copy was whole."""
        job = self._job
        if job is not None and job.task is not None:
            job.stop.set()
            await asyncio.wait([job.task], timeout=_STOP_SECONDS)
        self._worker.shutdown(wait=False)
