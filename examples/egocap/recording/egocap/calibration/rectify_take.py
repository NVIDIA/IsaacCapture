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
import functools
import logging
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, get_args

import cv2
import numpy as np

from egocap.recording.episode_layout import fsync_dir, fsync_tree
from egocap.recording.video_writer_backends import VideoEncoderKind, create_video_writer

from .board import CalibrationError
from .files import (
    ROLE_INTRINSICS,
    CalibrationFileError,
    Intrinsics,
    absent,
    intrinsics_identity,
    load_intrinsics,
    load_intrinsics_with_sha256,
    other_camera_problem,
    write_json,
)
from .rectification_files import (
    RECORD_NAME,
    RECORD_VERSION,
    TAKE_OUTSIDE_SESSION,
    TakeRecordError,
    knows_how_recorded,
    lens_file_in,
    recorded_rectification,
    take_lens,
    take_sessions,
)
from .rectify import (
    MAX_SOURCE_SIDE_PX,
    OutputGeometry,
    RectificationError,
    RectificationPlan,
    checked_geometry,
    plan_rectification,
    share_text,
)
from .take import CalibrationTake

logger = logging.getLogger("isaaccapture.egocap.rectify_take")

#: The writer used when a caller names none: software H.264, as a station records with unless told otherwise.
DEFAULT_ENCODER: VideoEncoderKind = "ffmpeg_h264"
#: The quality an H.264 copy is written at when a caller names none: the constant-quality factor a station
#: records at unless told otherwise, so a copy is written as carefully as the take it is made from.
DEFAULT_QUALITY = 12
#: The qualities each encoder can be told, from the best picture to the smallest file: the H.264 constant-quality
#: factor. An encoder that is not listed has none to set. Neither range starts at 0: there the software encoder
#: writes a lossless stream in a profile most players and hardware decoders refuse, and the hardware encoder reads
#: it as "choose for me", which is no quality an operator asked for.
QUALITY_RANGES: Mapping[str, tuple[int, int]] = {"ffmpeg_h264": (1, 51), "ffmpeg_h264_nvenc": (1, 51)}
#: The size a copy's corrected pictures are written at unless another is asked for.
DEFAULT_OUTPUT_SIZE_WH = (640, 480)
#: The FFmpeg encoder each pipe writer asks its ffmpeg for.
FFMPEG_CODECS: Mapping[str, str] = {"ffmpeg_h264": "libx264", "ffmpeg_h264_nvenc": "h264_nvenc"}
#: The priority a copy's encoder process is run at: the lowest there is. A copy is never urgent. Measured on one
#: twelve-core computer this alone did not keep an encoder on every core from slowing a take's start; holding
#: the encoder to fewer threads did, which a caller that shares the computer with a recorder asks for.
ENCODER_NICENESS = 19

#: Seconds an ffmpeg is given to list its encoders before it is taken for one that cannot say.
_ASK_SECONDS = 10.0
#: What marks, in a pipe writer's failure, where the encoder program's own words begin.
_ENCODER_SAID = "--- ffmpeg stderr"
#: The words by which a line of an encoder program's output is taken to report a failure.
_FAILURE_WORDS = ("error", "cannot", "could not", "unknown", "unrecognized", "invalid", "failed", "not found")
#: The component and address ffmpeg writes before a line, which mean nothing to an operator.
_COMPONENT = re.compile(r"^\[[^\]]*\]\s*")
#: The longest piece of an encoder program's words that is passed on.
_MAX_SAID_CHARS = 160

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
    #: Why the session's own file was not read, when the station's stands in for one that was there as a link
    #: or a pipe; None otherwise.
    session_unread: str | None = None
    #: The frames the take recorded for this camera, by the rows of its frame times; None when it does not say.
    recorded_frames: int | None = None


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


@functools.lru_cache(maxsize=None)
def _ffmpeg_encoders(program: str) -> frozenset[str] | None:
    """The video encoders the ffmpeg at ``program`` says it has; None when it could not be asked.

    Asked once for the life of the process: the answer does not change while a station runs, and the page asks
    what a copy can be written with every time it looks at one.
    """
    try:
        listed = subprocess.run(  # noqa: S603 -- the program found on the search path, with fixed arguments
            [program, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=_ASK_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    # One line an encoder, its kind in the first letter of the flags before its name. The legend's rows have "="
    # where a name stands; their flags tell nothing apart, since an encoder with no capability flag has the same.
    rows = (line.split() for line in listed.stdout.splitlines())
    names = frozenset(row[1] for row in rows if len(row) >= 2 and row[0].startswith("V") and row[1] != "=")
    # An ffmpeg that fails or lists nothing has not answered the question.
    return names if listed.returncode == 0 and names else None


def encoder_problem(encoder: str) -> str | None:
    """Why no copy can be written with ``encoder`` on this computer, as a sentence for an operator; None when
    one can. Looks for a program on the search path and asks it, once, which encoders it has."""
    if encoder not in get_args(VideoEncoderKind):
        return f"the video encoder {encoder!r} is not supported"
    codec = FFMPEG_CODECS.get(encoder)
    if codec is None:
        return None
    # The pipe encoders are named for the program they start; its absence would surface as a failed write.
    program = shutil.which("ffmpeg")
    if program is None:
        return f"the video encoder {encoder!r} needs ffmpeg, which was not found"
    listed = _ffmpeg_encoders(program)
    # An ffmpeg that cannot say what it has is not held against the encoder: writing with it then says what is
    # wrong, where refusing here could take a working encoder away.
    if listed is not None and codec not in listed:
        return (
            f"the video encoder {encoder!r} needs the {codec} encoder, which the ffmpeg on this computer does not "
            "have"
        )
    return None


def checked_quality(encoder: str, quality: Any) -> int | None:
    """The quality a copy is written at by ``encoder``: the one asked for, ``DEFAULT_QUALITY`` where none is, and
    None for an encoder that has none to set.

    ``RectifyTakeError`` for a quality the encoder cannot honour. Written at another one without a word, the
    copy would pass for what was asked for.
    """
    limits = QUALITY_RANGES.get(encoder)
    if limits is None:
        # Dropped in silence, the number would be believed to have shaped the copy.
        if quality is not None:
            raise RectifyTakeError(
                f"the video encoder {encoder!r} has no quality to set; leave the quality out, or choose "
                f"{' or '.join(QUALITY_RANGES)}"
            )
        return None
    if quality is None:
        return DEFAULT_QUALITY
    low, high = limits
    # A bool is an int to Python, and an encoder would round a fraction without saying so.
    whole = isinstance(quality, (int, np.integer)) and not isinstance(quality, (bool, np.bool_))
    if not whole or not low <= quality <= high:
        raise RectifyTakeError(
            f"the quality must be a whole number from {low} (the best picture) to {high} (the smallest file) for "
            f"the video encoder {encoder!r}"
        )
    return int(quality)


def _checked_request(
    cameras: Mapping[str, CameraRectification], encoder: str, quality: Any, threads: Any
) -> int | None:
    """Refuse, before any video is opened, what cannot work whatever the take holds; returns the quality the
    encoder is to be told, None for one that has none."""
    unusable = encoder_problem(encoder)
    if unusable is not None:
        raise RectifyTakeError(unusable)
    told = checked_quality(encoder, quality)
    # A bool is an int to Python, and a writer would fail on any other nonsense far from here, in its own words.
    if threads is not None and (type(threads) is not int or threads < 1):
        raise RectifyTakeError("the encoder's threads must be a whole number of at least 1")
    for camera, request in cameras.items():
        if request.role not in ROLE_INTRINSICS:
            roles = ", ".join(ROLE_INTRINSICS)
            raise RectifyTakeError(f"{camera}: {request.role!r} is not a camera role ({roles})")
        # An odd or empty output size is refused here in words; an encoder would refuse it mid-write in none.
        try:
            checked_geometry(request.geometry)
        except RectificationError as refused:
            raise RectifyTakeError(f"{camera}: {refused}") from None
    return told


def _calibration_file(
    role: str, sessions: list[Path], station_dir: Path | None
) -> tuple[tuple[Path, str] | None, str | None]:
    """The lens file of a role with whose it is, the take's session's or else the station's, or None for
    neither; and why the session's own file is not read, when it is no file a recorder wrote.

    In a session it is the role's lens file where the run corrected that camera, since the role's own file
    there describes the corrected picture, and the role's own file otherwise. Whatever plain file stands under
    the name is chosen, one that cannot be looked at included: reading it then fails by name, where passing it
    over would say there is none or fall back to another calibration. A link or a pipe under the name is not
    read at all, as if the session held none, and the caller is handed the sentence that says so.
    """
    held, unread = take_lens(sessions, role)
    if held is not None:
        return (held, "session"), None
    # The station's file may have been solved after the take; it is only better than no correction at all.
    held = None if station_dir is None else lens_file_in(station_dir, role)
    return (None if held is None else (held, "station")), unread


def _videos(episode: Path) -> list[Path]:
    """The camera videos an episode holds, in name order; ``RectifyTakeError`` when it cannot be listed."""
    try:
        names = sorted(os.listdir(episode))
    except OSError:
        # Taken for an episode without videos, one that may not be read would be said to hold none.
        raise RectifyTakeError(f"{episode.name} could not be read") from None
    # A dot file is a system's or a tool's leftover, not a camera, and a directory is no video. Nor is a link:
    # a recorder never writes one, and followed it would copy whatever it leads to, from outside the recording
    # too. Any other name that cannot be looked at stays: opening it fails by name.
    named = (episode / name for name in names if name.endswith(".mp4") and not name.startswith("."))
    return [video for video in named if not os.path.isdir(video) and not os.path.islink(video)]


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


def other_cameras_lens(record: Mapping[str, Any], camera: str, name: str) -> str | None:
    """Why the lens file ``name``, whose content is ``record``, must not correct the video of ``camera`` in a
    take: its solve is stamped for another camera. None when it may: the stamp names this camera, or the file
    names none.

    A role can change hands between takes, and a video can be given the wrong role by whoever asks. Through
    another camera's lens the corrected picture looks sound and is wrong. The sentence is for an operator
    choosing a take's cameras, not for one calibrating a station.
    """
    if other_camera_problem(record, camera, name) is None:
        return None
    return (
        f"{name} was solved for camera {record['camera']!r}, not {camera!r}; give this video the role its camera "
        "filled when the take was recorded"
    )


def plan_for_video(
    intrinsics: Intrinsics, video_size_wh: tuple[int, int], request: CameraRectification
) -> RectificationPlan:
    """The plan a camera video of ``video_size_wh`` is corrected with for ``request``, from the lens calibration
    ``intrinsics``: what a copy of the video is written through, and what shows that copy's framing before it is
    made. ``RectificationError`` with the planner's sentence when it makes none."""
    divisor = _declared_divisor(intrinsics, video_size_wh)
    plan = plan_rectification(intrinsics, video_size_wh, request.geometry, calibration_divisor=divisor)
    # Planned once to learn how much one pass reduces the picture, then again at the oversample that keeps the
    # pass from skipping source pixels.
    if request.oversample_as_needed and plan.suggested_oversample > plan.geometry.oversample:
        sharper = replace(plan.geometry, oversample=plan.suggested_oversample)
        plan = plan_rectification(intrinsics, video_size_wh, sharper, calibration_divisor=divisor)
    return plan


def picture_too_large(name: str, size_wh: tuple[int, int], max_pixels: int | None = None) -> str | None:
    """Why a video that declares a picture of ``size_wh`` is not decoded, as a sentence naming it ``name``:
    a side is beyond what the planner corrects, or the picture holds more than ``max_pixels``, where a caller
    sets such a bound. None for a picture within both.

    Asked before the first frame is decoded. One decoded frame takes three bytes a pixel, whatever the size of
    the file that declares it, so a size is weighed while it is still only a claim.
    """
    width, height = size_wh
    if max(width, height) > MAX_SOURCE_SIDE_PX:
        return (
            f"{name} declares a picture of {width}x{height}, and no picture of more than {MAX_SOURCE_SIDE_PX} "
            "pixels a side is corrected"
        )
    if max_pixels is not None and width * height > max_pixels:
        return (
            f"{name} declares a picture of {width}x{height}, and a picture of more than {max_pixels} pixels is "
            "not opened here"
        )
    return None


def _first_frame(video: Path, max_pixels: int | None) -> tuple[np.ndarray, float, int] | str:
    """A video's first frame, frame rate and declared frame count, or the sentence for why it is left out: it
    declares a picture too large to decode, or cannot be read as a video."""
    capture = cv2.VideoCapture(str(video))
    try:
        declared_size = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        too_large = picture_too_large(video.name, declared_size, max_pixels)
        if too_large is not None:
            return too_large
        ok, frame = capture.read()
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        declared = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    # Without a frame there is no size to plan for, and without a frame rate the copy could not keep the timing.
    if not ok or not fps > 0:
        return f"{video.name} could not be read"
    return frame, fps, declared


def _planned(
    video: Path,
    request: CameraRectification | None,
    episode_dir: Path,
    sessions: list[Path],
    station_dir: Path | None,
    max_pixels: int | None,
) -> _Stream | dict[str, Any]:
    """How one camera video of the take at ``episode_dir`` will be rectified, or the record of why it is left
    out. ``max_pixels`` bounds the picture a video may declare, where the caller sets a bound."""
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
    found, unread = _calibration_file(request.role, sessions, station_dir)
    if found is None:
        name = ROLE_INTRINSICS[request.role]
        if unread is not None:
            return _left_out(f"in the take's session {unread}, and the station holds no {name}")
        return _left_out(f"neither the take's session nor the station holds {name}")
    calibration, source = found
    try:
        # Read once: the hash recorded beside the copy is of the very bytes the plan was made from.
        intrinsics, digest = load_intrinsics_with_sha256(calibration)
    except CalibrationFileError as unusable:
        return _left_out(str(unusable))
    # Refused before any plan, whoever's file it is: another camera's lens corrects this video wrongly.
    elsewhere = other_cameras_lens(intrinsics.record, video.stem, calibration.name)
    if elsewhere is not None:
        return _left_out(elsewhere)
    # One unreadable video is that camera's loss alone; the others are still rectified.
    opened = _first_frame(video, max_pixels)
    if isinstance(opened, str):
        return _left_out(opened)
    frame, fps, declared = opened
    # The size is taken from a decoded frame: it is what the plan will be handed.
    try:
        plan = plan_for_video(intrinsics, (frame.shape[1], frame.shape[0]), request)
    except RectificationError as refused:
        return _left_out(str(refused))
    recorded = _recorded_frames(episode_dir, video.stem)
    return _Stream(video.stem, video, plan, fps, declared, calibration, digest, source, unread, recorded)


def _recorded_frames(episode: Path, camera: str) -> int | None:
    """How many frames the recorder wrote for a camera, by the rows of its frame times; None when the episode
    does not say (a directory of videos alone has no such rows)."""
    try:
        return CalibrationTake(episode).frame_count(camera)
    except CalibrationError:
        return None


def _encoder_said(failure: BaseException) -> str | None:
    """What the encoder program itself said of a writer's failure, as one line fit to show an operator; None
    when the failure carries none.

    A pipe writer's failure ends with the program's own output. The first line of it that reports a failure
    is the reason an operator can act on (an encoder the program lacks, a driver that is missing). A line that
    names a path is never passed on, and what is passed on is cut to a length a page can show.
    """
    _before, found, said = str(failure).partition(_ENCODER_SAID)
    if not found:
        return None
    # The rest of the marker's own line is no word of the program's.
    for line in said.splitlines()[1:]:
        plain = _COMPONENT.sub("", line.strip())
        reports = any(word in plain.lower() for word in _FAILURE_WORDS)
        if reports and "/" not in plain and "\\" not in plain:
            return plain[:_MAX_SAID_CHARS]
    return None


@contextlib.contextmanager
def _unwritable(what: str) -> Iterator[None]:
    """Turn a failure of a video writer or of the disk into one fit to show an operator: theirs name full
    paths. What the encoder program itself said is kept, where it said why."""
    try:
        yield
    except (RuntimeError, OSError) as failure:
        said = _encoder_said(failure)
        why = "" if said is None else f": the encoder said {said!r}"
        raise RectifyTakeError(f"{what} could not be written{why}") from failure


def _run_low(writer: Any) -> None:
    """Run a writer's encoder process, where it has one, at the lowest priority.

    A copy is never urgent. Its encoder would otherwise take every core for the frames it still has queued,
    exactly while a take that starts under the copy needs them. The writer that encodes in this process has
    no process of its own and is left as it is.
    """
    pid = getattr(writer, "encoder_pid", None)
    if pid is None:
        return
    # An encoder that has already ended has nothing left to lower; its failure is told when it is written to.
    with contextlib.suppress(OSError):
        os.setpriority(os.PRIO_PROCESS, pid, ENCODER_NICENESS)


def _writer_options(encoder: str, quality: int | None, threads: int | None) -> dict[str, Any] | None:
    """What a video writer is told beyond the picture, as the recorder's sources state theirs: the quality, for
    an encoder that has one, and the most threads its encoder program may use, where a caller sets a bound and
    the encoder is a program of its own. None when there is nothing to tell."""
    options: dict[str, Any] = {}
    if quality is not None:
        options["video_encoder_options"] = {"crf": quality}
    if threads is not None and encoder in FFMPEG_CODECS:
        options["ffmpeg_threads"] = threads
    return options or None


def _write_rectified(
    stream: _Stream,
    path: Path,
    encoder: str,
    quality: int | None,
    progress: Progress | None,
    threads: int | None = None,
) -> int:
    """Write every frame of a stream's video, rectified, to ``path`` at ``quality``, which is None for an encoder
    that has none to set, with an encoder program held to ``threads`` where that is given; returns how many
    frames that was."""
    width, height = stream.plan.size_wh
    what = f"{stream.video.name}: the rectified video"
    options = _writer_options(encoder, quality, threads)
    capture = cv2.VideoCapture(str(stream.video))
    frames = 0
    # The source is closed whatever becomes of the writer.
    try:
        with _unwritable(what):
            writer = create_video_writer(encoder, str(path), width, height, stream.fps, source_config=options)
        _run_low(writer)
        try:
            # Every decodable frame is written, in order, so frame indices mean the same in the copy.
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                # A video that goes on past the frames the take recorded is not the take's video. Stopped at the
                # first frame too many: written to its end, it could be hours of somebody else's footage.
                if stream.recorded_frames is not None and frames >= stream.recorded_frames:
                    raise RectifyTakeError(
                        f"{stream.video.name} holds more frames than the {stream.recorded_frames} the take "
                        "recorded: the video is not the take's own, so no copy was made of it"
                    )
                try:
                    rectified = stream.plan.remap(frame)
                except RectificationError as refused:
                    # A picture that changes size part-way cannot be corrected by the one plan made for it.
                    raise RectifyTakeError(
                        f"{stream.video.name}: frame {frames} is not of the video's size ({refused}), so no copy "
                        "was made of it"
                    ) from None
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
    entry = {
        **stream.plan.metadata(
            calibration_file=stream.calibration.name, calibration_sha256=stream.calibration_sha256
        ),
        "calibration_source": stream.calibration_source,
        "source_video": stream.video.name,
        "frames": frames,
    }
    # Only where it happened: why the station's lens stands in for a session file that was there and not read.
    if stream.session_unread is not None:
        entry["session_calibration_unread"] = stream.session_unread
    # Only where it happened: a take with no frame-time rows gives nothing to count the video's frames against,
    # so a video cut short gives a shorter copy that passes for the whole.
    if stream.recorded_frames is None:
        entry["frame_count_checked"] = False
    return entry


def _station_differs(entry: Mapping[str, Any], station_file: Path) -> bool:
    """Whether the station's intrinsics file is another calibration than the one a camera was rectified with.

    Compared by what the files describe, not by their bytes, so a file written out again is the same one.
    """
    try:
        return intrinsics_identity(load_intrinsics(station_file)) != entry["calibration"]["identity"]
    except CalibrationFileError:
        # A station with no readable file for the camera has no calibration to differ.
        return False


def rectified_notes(entry: Mapping[str, Any], station_file: Path) -> list[str]:
    """What an operator should know of one rectified camera beyond its figures, a sentence each: whose
    calibration the copy rests on when that is not the plain case, that its frames could not be counted against
    the take, how much of the picture is black, and at what size it was corrected. ``entry`` is the camera's
    entry of the copy's record and ``station_file`` the station's intrinsics file for the camera's role, named
    as the station names it. Reads that file."""
    notes = []
    calibration, own = entry["calibration"]["file"], entry["calibration_source"] == "session"
    # A take is corrected with the lens calibration it was recorded under. When the station has moved on, or
    # the take brought none, the operator is told which calibration the copy rests on.
    if own and _station_differs(entry, station_file):
        notes.append(f"the station's {station_file.name} is another calibration by now; the take's own was used")
    if not own:
        unread = entry.get("session_calibration_unread")
        held = (
            f"the take's session holds no {calibration}" if unread is None else f"in the take's session {unread}"
        )
        notes.append(
            f"{held}, so the station's was used as it is now, which may not be the calibration the take was "
            "recorded under"
        )
    # Absent from a record means checked: the mark is written only where the check could not be made.
    if not entry.get("frame_count_checked", True):
        notes.append(
            f"the take does not say how many frames it recorded, so the copy's {entry['frames']} could not be "
            "checked against it: a video cut short gives a shorter copy"
        )
    if entry["outside_share"] > 0:
        notes.append(f"{share_text(entry['outside_share'])} of the picture has no source pixel and is black")
    if entry["oversample"] > 1:
        made = entry["table_size_wh"]
        notes.append(
            f"corrected at {made[0]}x{made[1]}, an oversample of {entry['oversample']}, then box-filtered down "
            "to the output size"
        )
    return notes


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
    quality: int | None = None,
    progress: Progress | None = None,
    video_as_received: bool = False,
    max_source_pixels: int | None = None,
    encoder_threads: int | None = None,
    before_camera: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Write a rectified copy of an episode's camera videos to ``out_episode_dir`` and return its record.

    ``cameras`` maps a video's name without ``.mp4`` to the station role of its camera and the geometry
    wanted. Each is corrected with the intrinsics file of that role in the take's own session, or, when the
    session has none, the one in ``station_calibration_dir``. A video that is not named, was recorded already
    corrected, has no usable calibration or is refused by the planner is left out, and the record says why.
    Each is made as the camera bridge makes a corrected stream: one pass through the plan's maps at its
    oversample, then a box filter. That is the same geometry, not the same pixels: the bridge works on its own
    pixel format and arithmetic. Where a camera asks for it, the oversample is raised to what keeps the pass
    from skipping source pixels; the record's ``oversample`` says what was used.
    The record, also written into the copy under ``RECORD_NAME``, is ``{"version": ..., "written_at": ...,
    "encoder": {"name": ..., "quality": ...}, "cameras": {camera: description}}``. The output must be new and
    outside the recorded session; it appears complete or not at all.

    ``quality`` is the encoder's constant-quality factor (``QUALITY_RANGES``); left out, an H.264 copy is
    written at ``DEFAULT_QUALITY``. One the encoder cannot honour is refused, as is any for an encoder that
    has none to set.

    Nothing of the take is read through a link: a video that is one is no video of the take, and a session's
    lens file that is one is not read, the station's then standing in for it with a note in the record. A
    video that declares a picture beyond what the planner corrects, or of more than ``max_source_pixels``
    where a caller sets that bound, is left out before a frame of it is decoded. An encoder that is a program
    of its own runs at the lowest priority (``ENCODER_NICENESS``), and on at most ``encoder_threads`` threads
    where a caller that shares the computer with a recorder gives that bound; left out, it uses what it likes.

    ``before_camera`` is called with each camera that was asked for before its video is opened and its plan is
    made, which is the heavy work that precedes the first frame: a caller that must stand aside for other work
    waits there, or raises to end the copy before anything is created.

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
    quality = _checked_request(cameras, encoder, quality, encoder_threads)
    station_dir = None if station_calibration_dir is None else Path(station_calibration_dir)

    # Every refusal is settled before anything is created, so a take that cannot be rectified leaves no trace.
    entries: dict[str, dict[str, Any]] = {}
    streams: list[_Stream] = []
    for video in _videos(episode):
        request = cameras.get(video.stem)
        if request is not None and before_camera is not None:
            before_camera(video.stem)
        planned = _planned(video, request, given, sessions, station_dir, max_source_pixels)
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
                frames = _write_rectified(
                    stream, built / stream.video.name, encoder, quality, progress, encoder_threads
                )
                # A video that stops decoding part-way would give a shorter copy that passes for the whole.
                recorded = stream.recorded_frames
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
                # How the videos were encoded, for whoever weighs a copy's size against its picture.
                "encoder": {"name": encoder, "quality": quality},
                "cameras": dict(sorted(entries.items())),
            }
            with _unwritable(what):
                # Written with the permissions of any new file, as the videos beside it are: whoever may read
                # the copy's video must be able to read what was done to it.
                write_json(built / RECORD_NAME, record)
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
