# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The files that carry a station's rectification from one program to the next, each named and read here alone.

The plan is the operator's choice for each camera role, in the station's calibration directory: the page writes
it and the launcher reads it at each start. The streams state is what the launcher did to each bridged stream in
one run, named to the backend in the environment. The record says what was done to a take's pictures: a session
whose video was corrected carries one, and an offline corrected copy of a take keeps its own. Errors here name
a file, never a directory: they are shown to an operator.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from egocap.recording.episode_layout import MANIFEST_DIR, SESSION_CONFIG_FILE

from .files import (
    ROLE_INTRINSICS,
    ROLE_LENS_INTRINSICS,
    CalibrationFileError,
    Intrinsics,
    absent,
    intrinsics_from_record,
    load_intrinsics,
    read_json_object,
    write_json,
)

#: Where the plan lies under a station's calibration directory, and the only layout of it.
PLAN_DIR = "rectification"
PLAN_FILE = "plan.json"
PLAN_VERSION = 1

#: The environment variable the launcher names its streams state file in, for the backend it starts.
STREAMS_STATE_ENV = "EGOCAP_STREAMS_STATE"
#: The only layout of the streams state.
STREAMS_STATE_VERSION = 1

#: The record of what was done to each camera's video: in a session whose video the capture stack corrected
#: while it was recorded, and inside an offline corrected copy of a take. One name, so one reader finds either.
RECORD_NAME = "rectification.json"
#: The layout of that record: ``{"version": ..., "cameras": {camera: what was done}}``.
RECORD_VERSION = 1

RECORD_UNREADABLE = (
    f"{RECORD_NAME} of this take cannot be read, so whether its video was recorded corrected is unknown"
)
#: Why a record that stands there as a link, a pipe or anything else a recorder does not write is not followed
#: or opened: a link may lead out of the recording, and a pipe would hold its reader for ever. Never read as
#: "there is no record", which would pass the take for recorded as received.
RECORD_NOT_READ = (
    f"{RECORD_NAME} of this take is not a file a recorder wrote (it is a link, or no regular file), so it is not "
    "read and whether its video was recorded corrected is unknown"
)
#: Why a lens is not solved from a take recorded corrected, whichever program is asked to.
TAKE_RECORDED_CORRECTED = (
    "this take's video was recorded already corrected, so the lens cannot be calibrated from it; record a take "
    "with the capture stack started without rectification"
)
#: Why a take is not read as recorded as received when its session holds what only a corrected run leaves.
RECORD_MISSING = (
    f"{RECORD_NAME} of this take is missing though its session holds the lens file of a corrected run, so "
    "whether its video was recorded corrected is unknown"
)
#: Why a take that has left its session is not worked on by a program that must know how its video was recorded.
TAKE_OUTSIDE_SESSION = (
    "this take is not in the session it was recorded in, so whether its video was recorded corrected is unknown"
)


class PlanFileError(CalibrationFileError):
    """A plan file that is there and cannot be understood. The message is one sentence for an operator and
    names the file by its base name."""


class TakeRecordError(ValueError):
    """A take's record of its rectification that cannot be read, or that lists a camera as corrected without
    describing the corrected camera. The message is one sentence for an operator."""


# --- the plan --------------------------------------------------------------------------------------------------


def plan_path(directory: Path) -> Path:
    """Where the plan file lies under the calibration directory ``directory``."""
    return Path(directory) / PLAN_DIR / PLAN_FILE


def _is_version(stated: Any, version: int) -> bool:
    """Whether a file states exactly this layout version. True and 1.0 equal 1 to Python and are not it: a file
    that says either was not written by a program that knows the layout."""
    return type(stated) is int and stated == version


def read_plan(directory: Path) -> dict[str, dict[str, Any]]:
    """Every camera role's entry of a station's plan, by role, as the file states it; none without a file.

    An entry says whether the role is corrected (``enabled``, a real true or false) and holds the geometry keys
    ``rectify.OutputGeometry.from_record`` reads. A role written as null has no entry. ``PlanFileError`` for a
    file that is there and cannot be understood: starting or listing without it would pass a station whose
    operator chose a correction for one that corrects nothing.
    """
    path = plan_path(directory)
    # Only a plan that is not there means "correct nothing".
    if absent(path):
        return {}
    try:
        record = read_json_object(path)
    except CalibrationFileError as unusable:
        raise PlanFileError(str(unusable)) from None
    cameras = record.get("cameras")
    # Another version may give the same keys another meaning, so it is not read as this one.
    if not _is_version(record.get("version"), PLAN_VERSION) or not isinstance(cameras, dict):
        raise PlanFileError(f"{path.name} is not a version {PLAN_VERSION} plan with a cameras object")
    entries: dict[str, dict[str, Any]] = {}
    for role, entry in cameras.items():
        # Null is how an entry is taken away.
        if entry is None:
            continue
        # Text such as "false" would pass for switched on, so only a real true or false is taken.
        if not isinstance(entry, dict) or not isinstance(entry.get("enabled"), bool):
            raise PlanFileError(f"{path.name} does not say whether its entry for {role} is enabled")
        entries[role] = entry
    return entries


def write_plan(directory: Path, cameras: Mapping[str, Mapping[str, Any]]) -> None:
    """Write every role's entry as the station's plan file, whole and atomically; the launcher reads it at the
    next start. A role without an entry is not corrected."""
    path = plan_path(directory)
    # A station that never saved a plan has no directory for one yet.
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {"version": PLAN_VERSION, "cameras": dict(cameras)})


# --- the streams state -----------------------------------------------------------------------------------------


def _corrected_camera(record: Mapping[str, Any]) -> Intrinsics:
    """The ideal pinhole camera a rectification's record describes; ``CalibrationFileError`` when it describes
    none."""
    # A plan's record reads as an intrinsics file of the corrected picture: no distortion, the output size.
    return intrinsics_from_record(dict(record), RECORD_NAME)


@dataclass(frozen=True)
class CameraStream:
    """One camera's stream as the launcher started it. A fact the file does not state usably is None."""

    #: The camera's name as the capture server offers it, which is also what its video is recorded under.
    camera: str
    #: The bridge's own name for the stream.
    stream: str | None
    #: The camera role the launcher took the stream for, whose intrinsics and plan it used.
    role: str | None
    #: The size of the picture the bridge receives.
    source_size_wh: tuple[int, int] | None
    #: The whole number the bridge divides a picture by before publishing it: the picture it receives, or for
    #: a corrected stream the picture its table makes, which is the plan's oversample.
    divisor: int | None
    #: The size of the picture the bridge publishes, which is what is shown and recorded.
    published_size_wh: tuple[int, int] | None
    #: What was applied to the stream: the plan's record, with the table file's facts. None when the stream
    #: is published as it is received.
    rectification: Mapping[str, Any] | None

    @property
    def rectified(self) -> bool:
        """Whether this camera's video is corrected before it is published."""
        return self.rectification is not None


@dataclass(frozen=True)
class StreamsState:
    """Every camera stream the launcher reported for one run, by camera name. Empty when it reported none."""

    cameras: Mapping[str, CameraStream] = field(default_factory=dict)
    #: The file this was read from; None when the launcher named none.
    path: Path | None = None
    #: Whether the run was started with rectification switched off, which is not the plan asking for none:
    #: started the same way again, such a run applies no saved choice either.
    no_rectify: bool = False
    #: The sender's capture backend the devices are numbered by (``argus`` or ``sipl``); None when the
    #: launcher stated none.
    capture_backend: str | None = None
    #: Each camera as the sender's profile names it (``cameras[0].device``), as text, by camera name. A camera
    #: the launcher stated no device for is absent, as every camera of a stand-in sender is.
    devices: Mapping[str, str] = field(default_factory=dict)

    def camera(self, name: str | None) -> CameraStream | None:
        """The stream of the camera ``name``, or None when the launcher reported none for it."""
        return None if name is None else self.cameras.get(name)

    def rectified(self, name: str | None) -> bool:
        """Whether the video of the camera ``name`` is being corrected in this run."""
        stream = self.camera(name)
        return stream is not None and stream.rectified

    def stamp(self, name: str | None) -> dict[str, Any] | None:
        """What a lens calibration solved from this camera's published picture says of the stream, as the
        ``stream`` entry of its file: the divisor and the size the bridge receives. None for a camera the
        launcher did not report, or reported without them, and for one whose video is corrected: its
        published picture is not the received one divided, and its divisor is the plan's oversample."""
        stream = self.camera(name)
        if stream is None or stream.rectified or stream.divisor is None or stream.source_size_wh is None:
            return None
        return stream_stamp(stream.divisor, stream.source_size_wh)

    def corrected_camera(self, name: str | None) -> Intrinsics | None:
        """The ideal pinhole camera the corrected video of ``name`` is a picture of; None when its video is not
        corrected in this run. ``CalibrationFileError`` when the launcher's record does not describe one."""
        stream = self.camera(name)
        if stream is None or stream.rectification is None:
            return None
        return _corrected_camera(stream.rectification)

    def session_record(self) -> dict[str, Any] | None:
        """What a session recorded in this run says was done to its pictures: each corrected camera with the
        record of its rectification. None when no camera is corrected, and a session then carries no record."""
        corrected = {name: dict(stream.rectification) for name, stream in self.cameras.items() if stream.rectified}
        return {"version": RECORD_VERSION, "cameras": corrected} if corrected else None


#: What a solve's log says of the stream a lens was solved on, whichever program solved it.
STREAM_RECORDED = (
    "Stream: solved on the {source[0]}x{source[1]} picture the camera bridge receives, divided by {divisor}; the "
    "calibration records that for rectification."
)
STREAM_NOT_RECORDED = (
    "Stream: the take's {size[0]}x{size[1]} picture is not the {source[0]}x{source[1]} picture the camera bridge "
    "receives divided by {divisor}, so the calibration records no stream; rectification will take it only for a "
    "picture of its own size."
)


def stream_stamp(divisor: int, source_size_wh: Iterable[int]) -> dict[str, Any]:
    """The ``stream`` entry of a lens calibration solved on a bridged camera's published picture: the whole
    number the bridge divides the picture by and the size of the picture it receives."""
    return {"divisor": divisor, "source_size_wh": list(source_size_wh)}


def published_by(stamp: Mapping[str, Any], size_wh: Iterable[int]) -> bool:
    """Whether a picture of ``size_wh`` is the one a stream with this stamp publishes: the picture the bridge
    receives, divided by the stamp's divisor."""
    width, height = size_wh
    divisor = stamp["divisor"]
    return [width * divisor, height * divisor] == list(stamp["source_size_wh"])


def stamp_stream(record: dict[str, Any], stamp: Mapping[str, Any]) -> tuple[bool, str]:
    """Record in solved intrinsics the stream they were solved on, so that a rectification planned from them
    brings the lens to the bridge's picture by a declared divisor and never a guessed one. Whether the entry
    was written, and the sentence for the solve's log either way.

    Written only when the take's picture is this stream's published one: a take recorded under another divisor
    would be declared against a picture it was not made from. The page's solve and the command line's both
    stamp here, so the launcher reads one entry whoever installed the file.
    """
    size, said = record["image_size_wh"], {"source": stamp["source_size_wh"], "divisor": stamp["divisor"]}
    if not published_by(stamp, size):
        return False, STREAM_NOT_RECORDED.format(size=size, **said)
    record["stream"] = dict(stamp)
    return True, STREAM_RECORDED.format(**said)


def declared_divisor(intrinsics: Intrinsics) -> Any:
    """The box downscale a calibration's ``stream`` stamp declares between its own picture and the picture the
    bridge receives, as the file states it; 1 when the file has no stamp or its stamp names none.

    Handed to the planner as it is. A stamp that declares nonsense, null included, is refused there and never
    read as no stamp: every program that plans from the file then says the same of it.
    """
    stamp = intrinsics.record.get("stream")
    return stamp.get("divisor", 1) if isinstance(stamp, dict) else 1


def _size(value: Any) -> tuple[int, int] | None:
    """A picture size a file states, as two positive whole numbers; None for anything else."""
    # A bool is an int to Python, and no picture is True pixels wide.
    sized = isinstance(value, list) and len(value) == 2 and all(type(n) is int and n > 0 for n in value)
    return (value[0], value[1]) if sized else None


def _stated_size(size: tuple[int, int] | None) -> list[int] | None:
    """A picture size as the file states it."""
    return None if size is None else list(size)


def _camera_stream(name: str, entry: Mapping[str, Any]) -> CameraStream:
    """One camera's entry of the streams state; a fact that is not of its expected shape is left out."""
    stream, role, divisor = entry.get("stream"), entry.get("role"), entry.get("divisor")
    rectification = entry.get("rectification")
    return CameraStream(
        camera=name,
        stream=stream if isinstance(stream, str) else None,
        role=role if isinstance(role, str) else None,
        source_size_wh=_size(entry.get("source_size_wh")),
        divisor=divisor if type(divisor) is int and divisor > 0 else None,
        published_size_wh=_size(entry.get("published_size_wh")),
        rectification=None if rectification is None else dict(rectification),
    )


def _stream_entry(stream: CameraStream) -> dict[str, Any]:
    """One camera's stream as its entry of the streams state."""
    return {
        "stream": stream.stream,
        "role": stream.role,
        "source_size_wh": _stated_size(stream.source_size_wh),
        "divisor": stream.divisor,
        "published_size_wh": _stated_size(stream.published_size_wh),
        "rectification": None if stream.rectification is None else dict(stream.rectification),
    }


def write_streams_state(
    path: Path,
    cameras: Iterable[CameraStream],
    *,
    no_rectify: bool,
    capture_backend: str | None = None,
    devices: Mapping[str, str] | None = None,
) -> None:
    """Write what a run publishes each bridged camera as, keyed by the camera's name, atomically.

    ``no_rectify`` says the run was started with rectification switched off, which ``StreamsState`` keeps
    apart from a plan that asked for none. ``devices`` names each camera as the sender's profile does, by
    camera name, and ``capture_backend`` the sender backend those devices are numbered by.
    """
    record = {
        "version": STREAMS_STATE_VERSION,
        # A station's own local time, with its offset so the moment is not ambiguous.
        "written_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "no_rectify": bool(no_rectify),
        "cameras": {stream.camera: _stream_entry(stream) for stream in cameras},
    }
    if capture_backend is not None or devices:
        # Beside the cameras, not among a camera's facts, and only when stated: what a camera is published
        # as, and the file of a run that states no sender, stay as they were.
        record["sender"] = {"capture_backend": capture_backend, "devices": dict(devices or {})}
    write_json(Path(path), record)


def read_streams_state(path: Path) -> StreamsState:
    """The streams state the launcher wrote at ``path``.

    ``CalibrationFileError`` for a file that is missing, damaged or of another layout; what a run is then
    taken for is its reader's to decide. A camera's fact that is not of its shape is left out and the camera
    stays known.
    """
    path = Path(path)
    record = read_json_object(path)
    if not _is_version(record.get("version"), STREAMS_STATE_VERSION):
        raise CalibrationFileError(f"{path.name} is not version {STREAMS_STATE_VERSION} of the streams state")
    cameras = record.get("cameras")
    if not isinstance(cameras, dict):
        raise CalibrationFileError(f"{path.name} does not list its cameras")
    for camera, entry in cameras.items():
        # A rectification that is neither absent nor an object says something was applied and not what: taken
        # for "not corrected", the lens could be calibrated from corrected video.
        applied = entry.get("rectification") if isinstance(entry, dict) else None
        if not isinstance(entry, dict) or not (applied is None or isinstance(applied, dict)):
            raise CalibrationFileError(f"{path.name} does not describe the stream of camera {camera!r}")
    sender = record.get("sender")
    backend, devices = (
        (sender.get("capture_backend"), sender.get("devices")) if isinstance(sender, dict) else (None, {})
    )
    return StreamsState(
        cameras={camera: _camera_stream(camera, entry) for camera, entry in cameras.items()},
        path=path,
        # Only a real true: a run is not taken for one with rectification switched off on a word that is not one.
        no_rectify=record.get("no_rectify") is True,
        # Only a name: the page says the device in words made from it.
        capture_backend=backend if isinstance(backend, str) and backend else None,
        # Only text stated for a camera of this file is a device.
        devices={
            camera: device
            for camera, device in (devices.items() if isinstance(devices, dict) else ())
            if camera in cameras and isinstance(device, str) and device
        },
    )


# --- what a take says was done to its video --------------------------------------------------------------------


def unread_reason(path: Path) -> str | None:
    """Why a file of a take or of its session is not read: it stands there as a link, or as something that is
    no regular file, such as a named pipe. None for a regular file, for nothing at all, and for a directory,
    which its reader fails on by name.

    A recorder writes plain files. A link under one of their names may lead anywhere, out of the recording
    too, and a pipe would hold whoever opens it for ever. Told from the name alone: nothing is opened.
    """
    path = Path(path)
    # Asked of the name itself first: every other question below follows a link to where it leads.
    special = os.path.lexists(path) and not os.path.isfile(path) and not os.path.isdir(path)
    if os.path.islink(path) or special:
        return f"{path.name} is not a file a recorder wrote (it is a link, or no regular file), so it is not read"
    return None


def _marked(directory: Path) -> bool:
    """Whether a directory carries the marks the recorder leaves in a session it wrote."""
    # os.path answers False for what it cannot look at, where Path can raise: unmarked is the careful reading.
    return os.path.isdir(directory / MANIFEST_DIR) or os.path.isfile(directory / SESSION_CONFIG_FILE)


def take_sessions(episode_dir: Path) -> list[Path]:
    """The directories that are a take's session, the one to read first leading.

    Always the directory the episode really lies in. An episode can also be a link, inside its session, to
    storage elsewhere: the directory holding the link is then the session the recorder wrote, with its
    calibration copies, and is one too when it carries a session's marks.
    """
    episode_dir = Path(episode_dir)
    real = episode_dir.resolve().parent
    # The path made absolute but not resolved: its last component is the link itself, not where it leads.
    named = episode_dir.absolute().parent.resolve()
    return [named, real] if named != real and _marked(named) else [real]


def lies_in_recorded_session(episode_dir: Path) -> bool:
    """Whether a take lies in a session the recorder wrote: a directory that is its session carries the marks.

    The record of a run whose video was corrected is kept in the session, beside the episode. A take copied
    or moved without its session, or named by where a link in its session leads, has left that record behind.
    """
    return any(_marked(session) for session in take_sessions(episode_dir))


def _record_holders(episode_dir: Path) -> tuple[Path, ...]:
    """Where a take's record of its rectification is looked for: its session directories, then the episode."""
    return (*take_sessions(episode_dir), Path(episode_dir))


def knows_how_recorded(episode_dir: Path) -> bool:
    """Whether a take can say if its video was recorded corrected: it lies in its recorded session, or a
    record stands where one is looked for, as inside an offline corrected copy.

    ``recorded_rectification`` answers "as received" for a take that has neither, which is right for a take
    read where it was recorded. A program handed a take from anywhere asks here first, and takes a no for
    ``TAKE_OUTSIDE_SESSION`` unless whoever runs it states how the video was recorded.
    """
    if lies_in_recorded_session(episode_dir):
        return True
    return any(not absent(holder / RECORD_NAME) for holder in _record_holders(episode_dir))


def recorded_rectification(episode_dir: Path, camera: str) -> dict[str, Any] | None:
    """What a take's own records say was done to the video of ``camera`` when it was recorded: the record of
    its rectification, or None when the video was recorded as received.

    The recorder copies the run's record into the take's session; an offline corrected copy of a take keeps
    its own inside the episode. ``TakeRecordError`` when a record is there and cannot be read, or is missing
    from a session that holds the lens file of a corrected run: what it says is then unknown for every
    camera, and unknown is never taken for "as received". Reads files.
    """
    applied: dict[str, Any] | None = None
    for holder in _record_holders(episode_dir):
        record = holder / RECORD_NAME
        # A link or a pipe under the record's name is not followed or opened, and what it would say is unknown.
        if unread_reason(record) is not None:
            raise TakeRecordError(RECORD_NOT_READ)
        # Only a record that is not there says nothing. A directory or a file out of reach is a record that
        # cannot be read: the read below fails on it.
        if absent(record):
            # A run leaves a lens file under its lens name only where it corrected that camera's video, and
            # then leaves the record too. One without the other is a session that lost its record.
            if any(not absent(holder / name) for name in ROLE_LENS_INTRINSICS.values()):
                raise TakeRecordError(RECORD_MISSING)
            continue
        try:
            cameras = read_json_object(record).get("cameras")
        except CalibrationFileError:
            cameras = None
        if not isinstance(cameras, dict):
            raise TakeRecordError(RECORD_UNREADABLE)
        # The first record that lists the camera as corrected stands; the others are still read, so that an
        # unreadable one is refused whichever comes first.
        if applied is not None or camera not in cameras:
            continue
        entry = cameras[camera]
        # An offline copy lists the cameras it left alone too, and says so; anything else listed is corrected.
        if isinstance(entry, dict) and entry.get("rectified") is False:
            continue
        applied = dict(entry) if isinstance(entry, dict) else {}
    return applied


@dataclass(frozen=True)
class TakeCamera:
    """The camera a take's pictures are pictures of."""

    intrinsics: Intrinsics
    #: Whether the take's video was recorded corrected, so ``intrinsics`` is the ideal pinhole camera of the
    #: corrected picture and not the lens.
    rectified: bool


def record_size_problem(seen: TakeCamera, video_size_wh: tuple[int, int]) -> str | None:
    """Why a take recorded corrected cannot be looked through the camera its record describes: the record
    states another picture size than the take's video has. None when they agree, and for a take recorded as
    received, whose lens file each tool holds to the video itself. The sentence is about the record: nothing
    installed is at fault, and calibrating again would not cure it."""
    stated = seen.intrinsics.image_size_wh
    if not seen.rectified or stated == tuple(video_size_wh):
        return None
    return (
        f"this take's {RECORD_NAME} says its corrected picture is {stated[0]}x{stated[1]}, and its video is "
        f"{video_size_wh[0]}x{video_size_wh[1]}: the record is not of this video"
    )


def lens_file_in(directory: Path, role: str) -> Path | None:
    """The file that holds a role's lens calibration in a session or in a station's calibration directory;
    None when the directory holds none.

    A run that corrects a camera's video leaves the lens in its sessions under the role's lens name, because
    the role's own intrinsics file there describes the corrected picture. Everywhere else, and in a session
    written before that layout, the role's own file is the lens. A directory that cannot be looked into is
    answered with the role's own file, which is the name every such directory has: reading it then fails
    under a name the operator knows.
    """
    lens, own = Path(directory) / ROLE_LENS_INTRINSICS[role], Path(directory) / ROLE_INTRINSICS[role]
    # Whatever stands under the lens name is the lens, a link that leads nowhere included.
    if os.path.lexists(lens):
        return lens
    return None if absent(own) else own


def take_lens_file(sessions: Iterable[Path], role: str) -> Path | None:
    """The file that holds a role's lens calibration as a take's own session froze it, looked for in the
    take's session directories (``take_sessions``) in their order; None when none of them holds one. Never
    the station's: what it holds now may have been solved after the take."""
    for session in sessions:
        held = lens_file_in(session, role)
        if held is not None:
            return held
    return None


def take_lens(sessions: Iterable[Path], role: str) -> tuple[Path | None, str | None]:
    """The file to read a role's lens from as a take's own session froze it, and why the session's file is
    not read when it is no file a recorder wrote (``unread_reason``): the file and None, or None and the
    sentence, or None twice for a session that holds none.

    A file that is not read counts as not held, and its sentence is for whoever is then shown less. Nothing
    else of the session is taken in its place: the role's own file beside a lens file describes the
    corrected picture, not the lens.
    """
    held = take_lens_file(sessions, role)
    unread = None if held is None else unread_reason(held)
    return (held, None) if unread is None else (None, unread)


def _lens_beside(lens_file: Path) -> Path:
    """The file to read a lens from when a caller names ``lens_file``: the role's lens file beside it where
    one stands, since a role's own intrinsics file in such a directory is the corrected picture's camera."""
    for role, name in ROLE_INTRINSICS.items():
        if lens_file.name == name:
            return lens_file_in(lens_file.parent, role) or lens_file
    return lens_file


def camera_as_recorded(episode_dir: Path, camera: str, lens_file: Path) -> TakeCamera:
    """The camera as a take saw it: the corrected pinhole camera when the take's records list ``camera`` as
    corrected, else the lens calibration, which is read only then.

    The corrected camera is the take's record of it, which is also what the role's own intrinsics file holds
    in the session of a corrected run. The lens is read from ``lens_file``, or from the role's lens file
    beside it when ``lens_file`` is a role's own file in a directory laid out as such a session.

    Everything that projects into a take's pictures or poses a board in them asks here, so none of it applies
    a lens to video that was already corrected. ``CalibrationFileError`` when the lens file cannot be read;
    ``TakeRecordError`` when the take's record cannot be read or does not describe the corrected camera.
    Reads files.
    """
    applied = recorded_rectification(episode_dir, camera)
    if applied is None:
        return TakeCamera(load_intrinsics(_lens_beside(Path(lens_file))), False)
    try:
        return TakeCamera(_corrected_camera(applied), True)
    except CalibrationFileError as unusable:
        raise TakeRecordError(f"this take's video was recorded corrected, and {unusable}") from None
