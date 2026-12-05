# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Correcting a recorded take, offline, into a derived copy.

Each camera video the caller names is written again, corrected into the geometry asked for, into a new episode
directory outside the recorded session, beside a record of what was done to each camera. The lens calibration
is the one frozen in the take's own session; the station's current one is used only when the session holds
none, and the record says which. The recording is only read. Errors here name a file, never a directory: they
are shown to an operator in a browser.
"""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
import tempfile
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, get_args

import cv2
import numpy as np

from egocap.recording.episode_layout import fsync_dir, fsync_tree, write_json_atomic
from egocap.recording.video_writer_backends import VideoEncoderKind, create_video_writer

from .board import CalibrationError
from .files import ROLE_INTRINSICS, CalibrationFileError, Intrinsics, absent, load_intrinsics_with_sha256
from .rectification_files import (
    RECORD_NAME,
    RECORD_VERSION,
    TAKE_OUTSIDE_SESSION,
    TakeRecordError,
    knows_how_recorded,
    lens_file_in,
    recorded_rectification,
    take_sessions,
)
from .rectify import (
    OutputGeometry,
    RectificationError,
    RectificationPlan,
    checked_geometry,
    plan_rectification,
)
from .take import CalibrationTake

logger = logging.getLogger("isaaccapture.egocap.rectify_take")

#: The writer used when a caller names none: software H.264, as a station records with unless told otherwise.
DEFAULT_ENCODER: VideoEncoderKind = "ffmpeg_h264"

#: Called after each frame with the camera, the frames written so far and the frames its video declares, which
#: is zero when the container does not say.
Progress = Callable[[str, int, int], None]


class RectifyTakeError(RuntimeError):
    """A take that cannot be rectified into the place asked for; the message is fit to show an operator."""


@dataclass(frozen=True)
class CameraRectification:
    """What to do with one camera video of a take."""

    #: The station role whose intrinsics file describes the camera: a key of ``files.ROLE_INTRINSICS``.
    role: str
    #: The corrected picture to make of it.
    geometry: OutputGeometry
    #: Whether the geometry's oversample is raised to what keeps one pass from skipping source pixels. A copy
    #: made that way is as sharp as the picture allows; one made without is what a station with this
    #: geometry in its plan records.
    oversample_as_needed: bool = False


@dataclass(frozen=True)
class _Stream:
    """One camera video of the episode that is going to be rectified."""

    camera: str
    video: Path
    plan: RectificationPlan
    fps: float
    declared_frames: int
    #: The intrinsics file the plan was made from, and its hash as it was read.
    calibration: Path
    calibration_sha256: str
    #: Whose calibration that is: the take's own ``session``, or the ``station`` as it is now.
    calibration_source: str


def default_rectified_dir(episode_dir: Path) -> Path:
    """Where an episode's rectified copy goes unless told otherwise: ``<session>_rectified/<episode>``."""
    episode = Path(episode_dir).resolve()
    return episode.parent.with_name(f"{episode.parent.name}_rectified") / episode.name


def _left_out(reason: str) -> dict[str, Any]:
    """The record of a camera whose video was not rectified, and why."""
    return {"rectified": False, "reason": reason}


def _lies_in(path: Path, directory: Path) -> bool:
    """Whether ``path``, which need not exist, is ``directory`` or lies inside it.

    Asked of the file system, not of the spelling: on a volume that ignores case, or through a link, two
    spellings name one directory, and comparing them as text would let a copy into the recording.
    """
    for ancestor in (path, *path.parents):
        # What does not exist yet cannot be the directory; an ancestor that exists can.
        with contextlib.suppress(OSError):
            if os.path.samefile(ancestor, directory):
                return True
    return False


def _output_dir(sessions: list[Path], out_episode_dir: Path) -> Path:
    """The resolved directory to publish into, refused unless it is new and apart from the recorded session."""
    out = out_episode_dir.resolve()
    # The session covers the episode, and whatever holds the session holds every recording beside it.
    if any(_lies_in(out, session) or _lies_in(session, out) for session in sessions):
        raise RectifyTakeError("a rectified copy must be written outside the recorded session")
    # Looked for where the copy will land: under its resolved parent, so that a link leading nowhere counts as
    # something there, and at the resolved path, which a spelling through a missing directory hides.
    for there in (out_episode_dir.parent.resolve() / out_episode_dir.name, out):
        # Named as it was found: a link leading nowhere is there under its own name, not its target's.
        if os.path.lexists(there):
            raise RectifyTakeError(f"{there.name} already exists; a rectified episode is never replaced")
    return out


def _checked_request(cameras: Mapping[str, CameraRectification], encoder: str) -> None:
    """Refuse, before any video is opened, what cannot work whatever the take holds."""
    if encoder not in get_args(VideoEncoderKind):
        raise RectifyTakeError(f"the video encoder {encoder!r} is not supported")
    # The pipe encoders are named for the program they start; its absence would surface as a failed write.
    if encoder.startswith("ffmpeg") and shutil.which("ffmpeg") is None:
        raise RectifyTakeError(f"the video encoder {encoder!r} needs ffmpeg, which was not found")
    for camera, request in cameras.items():
        if request.role not in ROLE_INTRINSICS:
            roles = ", ".join(ROLE_INTRINSICS)
            raise RectifyTakeError(f"{camera}: {request.role!r} is not a camera role ({roles})")
        # An odd or empty output size is refused here in words; an encoder would refuse it mid-write in none.
        try:
            checked_geometry(request.geometry)
        except RectificationError as refused:
            raise RectifyTakeError(f"{camera}: {refused}") from None


def _calibration_file(role: str, sessions: list[Path], station_dir: Path | None) -> tuple[Path, str] | None:
    """The lens file of a role and whose it is: the take's session's, else the station's, else None.

    In a session it is the role's lens file where the run corrected that camera, since the role's own file
    there describes the corrected picture, and the role's own file otherwise. Whatever stands under the name
    is chosen, a file that cannot be looked at included: reading it then fails by name, where passing it over
    would say there is none or fall back to another calibration.
    """
    for session in sessions:
        held = lens_file_in(session, role)
        if held is not None:
            return held, "session"
    # The station's file may have been solved after the take; it is only better than no correction at all.
    held = None if station_dir is None else lens_file_in(station_dir, role)
    return None if held is None else (held, "station")


def _videos(episode: Path) -> list[Path]:
    """The camera videos an episode holds, in name order; ``RectifyTakeError`` when it cannot be listed."""
    try:
        names = sorted(os.listdir(episode))
    except OSError:
        # Taken for an episode without videos, one that may not be read would be said to hold none.
        raise RectifyTakeError(f"{episode.name} could not be read") from None
    # A dot file is a system's or a tool's leftover, not a camera, and a directory is no video. A name that
    # cannot be looked at stays: opening it fails by name.
    named = (episode / name for name in names if name.endswith(".mp4") and not name.startswith("."))
    return [video for video in named if not os.path.isdir(video)]


def _declared_divisor(intrinsics: Intrinsics, video_size_wh: tuple[int, int]) -> int:
    """The box downscale a calibration declares between itself and a video of this size; 1 when it declares none.

    A solve made on a stream published at a divisor says so in its ``stream`` stamp. The number is passed on
    only when it is the exact relation between the two sizes; the planner refuses every other.
    """
    stamp = intrinsics.record.get("stream")
    divisor = stamp.get("divisor") if isinstance(stamp, dict) else None
    solved = intrinsics.image_size_wh
    declared = type(divisor) is int and divisor > 1 and (solved[0] * divisor, solved[1] * divisor) == video_size_wh
    return divisor if declared else 1


def _first_frame(video: Path) -> tuple[np.ndarray, float, int] | None:
    """A video's first frame, frame rate and declared frame count, or None when it cannot be read as one."""
    capture = cv2.VideoCapture(str(video))
    try:
        ok, frame = capture.read()
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        declared = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    # Without a frame there is no size to plan for, and without a frame rate the copy could not keep the timing.
    if not ok or not fps > 0:
        return None
    return frame, fps, declared


def _planned(
    video: Path,
    request: CameraRectification | None,
    episode_dir: Path,
    sessions: list[Path],
    station_dir: Path | None,
) -> _Stream | dict[str, Any]:
    """How one camera video of the take at ``episode_dir`` will be rectified, or the record of why it is left
    out."""
    # A camera nobody asked for stays as recorded, which is always safe.
    if request is None:
        return _left_out("no camera role was given for this video")
    # Correcting corrected video bends it again, and the session's own calibration is of the lens, not of it.
    try:
        corrected = recorded_rectification(episode_dir, video.stem) is not None
    except TakeRecordError as unknown:
        return _left_out(str(unknown))
    if corrected:
        return _left_out("this video was recorded already corrected")
    found = _calibration_file(request.role, sessions, station_dir)
    if found is None:
        return _left_out(f"neither the take's session nor the station holds {ROLE_INTRINSICS[request.role]}")
    calibration, source = found
    try:
        # Read once: the hash recorded beside the copy is of the very bytes the plan was made from.
        intrinsics, digest = load_intrinsics_with_sha256(calibration)
    except CalibrationFileError as unusable:
        return _left_out(str(unusable))
    # One unreadable video is that camera's loss alone; the others are still rectified.
    opened = _first_frame(video)
    if opened is None:
        return _left_out(f"{video.name} could not be read")
    frame, fps, declared = opened
    # The size is taken from a decoded frame: it is what the plan will be handed.
    size = (frame.shape[1], frame.shape[0])
    divisor = _declared_divisor(intrinsics, size)
    try:
        plan = plan_rectification(intrinsics, size, request.geometry, calibration_divisor=divisor)
        # Planned once to learn how much one pass reduces the picture, then again at the oversample that
        # keeps the pass from skipping source pixels.
        if request.oversample_as_needed and plan.suggested_oversample > plan.geometry.oversample:
            sharper = replace(plan.geometry, oversample=plan.suggested_oversample)
            plan = plan_rectification(intrinsics, size, sharper, calibration_divisor=divisor)
    except RectificationError as refused:
        return _left_out(str(refused))
    return _Stream(video.stem, video, plan, fps, declared, calibration, digest, source)


def _recorded_frames(episode: Path, camera: str) -> int | None:
    """How many frames the recorder wrote for a camera, by the rows of its frame times; None when the episode
    does not say (a directory of videos alone has no such rows)."""
    try:
        return CalibrationTake(episode).frame_count(camera)
    except CalibrationError:
        return None


@contextlib.contextmanager
def _unwritable(what: str) -> Iterator[None]:
    """Turn a failure of a video writer or of the disk into one fit to show an operator: theirs name full paths."""
    try:
        yield
    except (RuntimeError, OSError) as failure:
        raise RectifyTakeError(f"{what} could not be written") from failure


def _write_rectified(stream: _Stream, path: Path, encoder: str, progress: Progress | None) -> int:
    """Write every frame of a stream's video, rectified, to ``path``; returns how many frames that was."""
    width, height = stream.plan.size_wh
    what = f"{stream.video.name}: the rectified video"
    capture = cv2.VideoCapture(str(stream.video))
    frames = 0
    # The source is closed whatever becomes of the writer.
    try:
        with _unwritable(what):
            writer = create_video_writer(encoder, str(path), width, height, stream.fps)
        try:
            # Every decodable frame is written, in order, so frame indices mean the same in the copy.
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                rectified = stream.plan.remap(frame)
                with _unwritable(what):
                    writer.write(rectified)
                frames += 1
                if progress is not None:
                    progress(stream.camera, frames, stream.declared_frames)
        finally:
            # An encoder reports a failed encode only when it is closed.
            with _unwritable(what):
                writer.release()
    finally:
        capture.release()
    return frames


def _entry(stream: _Stream, frames: int) -> dict[str, Any]:
    """The record of one rectified camera: the plan's own, and what this copy adds to it."""
    return {
        **stream.plan.metadata(
            calibration_file=stream.calibration.name, calibration_sha256=stream.calibration_sha256
        ),
        "calibration_source": stream.calibration_source,
        "source_video": stream.video.name,
        "frames": frames,
    }


def _remove_created(directories: list[Path]) -> None:
    """Remove the directories a failed attempt made, deepest first.

    One that holds anything by now is another run's as well, and stays, as does everything above it. A run
    that made the same directory at the same moment can lose it to this; it then fails by name and may be
    repeated.
    """
    for directory in directories:
        with contextlib.suppress(OSError):
            directory.rmdir()


def rectify_episode(
    episode_dir: Path,
    out_episode_dir: Path,
    cameras: Mapping[str, CameraRectification],
    *,
    station_calibration_dir: Path | None = None,
    encoder: str = DEFAULT_ENCODER,
    progress: Progress | None = None,
    video_as_received: bool = False,
) -> dict[str, Any]:
    """Write a rectified copy of an episode's camera videos to ``out_episode_dir`` and return its record.

    ``cameras`` maps a video's name without ``.mp4`` to the station role of its camera and the geometry
    wanted. Each is corrected with the intrinsics file of that role in the take's own session, or, when the
    session has none, the one in ``station_calibration_dir``. A video that is not named, was recorded already
    corrected, has no usable calibration or is refused by the planner is left out, and the record says why.
    Each is made as the camera bridge makes a corrected stream: one pass through the plan's maps at its
    oversample, then a box filter. Where a camera asks for it, the oversample is raised to what keeps the pass
    from skipping source pixels; the record's ``oversample`` says what was used.
    The record, also written into the copy under ``RECORD_NAME``, is ``{"version": ..., "written_at": ...,
    "cameras": {camera: description}}``. The output must be new and outside the recorded session; it appears
    complete or not at all.

    A take that is not in its recorded session and carries no record of its own cannot say whether its video
    was recorded corrected, and is refused unless ``video_as_received`` states that it was not.
    ``RectifyTakeError`` then, and when the request or the output is refused, no camera can be rectified, or
    the copy cannot be written.
    """
    given = Path(episode_dir)
    # Links are resolved first: what must be protected is the session the episode really lies in.
    episode = given.resolve()
    if not os.path.isdir(episode):
        # Nothing there, or a file, is no episode. What stands there and cannot be looked at is said to be that.
        out_of_reach = not absent(episode) and not os.path.exists(episode)
        raise RectifyTakeError(
            f"{episode.name} could not be read" if out_of_reach else f"{episode.name} is not a recorded episode"
        )
    # The record of a run that corrected its video stays in the session. Away from it a take reads as recorded
    # as received, and correcting corrected video bends it a second time.
    if not video_as_received and not knows_how_recorded(given):
        raise RectifyTakeError(TAKE_OUTSIDE_SESSION)
    sessions = take_sessions(given)
    out = _output_dir(sessions, Path(out_episode_dir))
    _checked_request(cameras, encoder)
    station_dir = None if station_calibration_dir is None else Path(station_calibration_dir)

    # Every refusal is settled before anything is created, so a take that cannot be rectified leaves no trace.
    entries: dict[str, dict[str, Any]] = {}
    streams: list[_Stream] = []
    for video in _videos(episode):
        planned = _planned(video, cameras.get(video.stem), given, sessions, station_dir)
        if isinstance(planned, _Stream):
            streams.append(planned)
        else:
            logger.info("%s is left as recorded: %s", video.name, planned["reason"])
            entries[video.stem] = planned
    # An episode with nothing rectified in it would only stand in the way of a later, calibrated attempt.
    if not streams:
        reasons = "; ".join(f"{camera}: {entry['reason']}" for camera, entry in entries.items())
        raise RectifyTakeError(f"no camera video could be rectified ({reasons or 'the episode holds none'})")

    what = f"{out.name}: the rectified episode"
    # Deepest first, which is the order they can be removed in again.
    created = [directory for directory in (out.parent, *out.parent.parents) if not directory.exists()]
    published = False
    try:
        # Built in a private directory beside the destination, on the same filesystem, and moved in by one rename.
        with _unwritable(what):
            out.parent.mkdir(parents=True, exist_ok=True)
            staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.staging-", dir=out.parent))
        try:
            # The staging directory is owner-only; the episode inside it gets the permissions any new one would.
            built = staging / out.name
            with _unwritable(what):
                built.mkdir()
            for stream in streams:
                frames = _write_rectified(stream, built / stream.video.name, encoder, progress)
                # A video that stops decoding part-way would give a shorter copy that passes for the whole.
                recorded = _recorded_frames(episode, stream.camera)
                if recorded is not None and frames != recorded:
                    raise RectifyTakeError(
                        f"{stream.video.name} gave {frames} frames and the take recorded {recorded}: the video "
                        "is damaged, so no copy was made of it"
                    )
                logger.info(
                    "rectified %s: %d frames with the %s's %s, at an oversample of %d",
                    stream.video.name,
                    frames,
                    stream.calibration_source,
                    stream.calibration.name,
                    stream.plan.geometry.oversample,
                )
                entries[stream.camera] = _entry(stream, frames)
            record = {
                "version": RECORD_VERSION,
                "written_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "cameras": dict(sorted(entries.items())),
            }
            with _unwritable(what):
                write_json_atomic(built / RECORD_NAME, record)
                # Flushed before it is published, so a power loss cannot leave a published episode half written.
                fsync_tree(built)
                # A destination that appeared meanwhile and holds anything makes this fail, and is left alone.
                os.rename(built, out)
                fsync_dir(out.parent)
            published = True
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    finally:
        # Nothing of a failed attempt stays behind, the directories made to hold it included.
        if not published:
            _remove_created(created)
    return record
