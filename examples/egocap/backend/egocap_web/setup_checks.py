# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The station checklist: what a station must show before it records.

A list of items, each passed, failed with the reason, warned about, or skipped. It covers every tracking device
the capture session reports, every tracking device the station requires, every camera the station uses, the
calibration files of those cameras, the glove calibration of the operator in use at a station with gloves, and
room on the recording disk. A device or check the station does not use is skipped, never failed.

Only a failed item holds a take. An item fails for what recording readiness itself refuses (capture not running,
no recent tracking sample or camera frame, a camera that cannot be recorded), for a full disk, and for a tracking
device the station requires that is not delivering its data. What goes beyond that is a warning: the reported
state of a device the station does not require, and calibration (the cameras' files and the gloves' alike)
unless the deployment requires it. One thing about a camera's calibration always fails: a file solved for another
camera than the one now in its role. One always warns and never fails: a file that names no camera.

This module is pure: it judges a :class:`CaptureFacts` value and never reads the capture session itself.
setup_service.py gathers the facts, keeps the checklist fresh and turns it into the recording gate.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from egocap.calibration.files import POSE_SOURCE_KEY, CalibrationFileError, pose_source_problem, read_json_object
from egocap.calibration.provenance import layout_problem

from .alignment_state import latency_unset_detail
from .camera_assignment import lens_state
from .livekit_sightings import NO_TRACK, NOT_CONNECTED, RECEIVING, SILENT
from .stations import TRACKING_DEVICES

#: ``warn`` is advisory: shown with its reason, and never a reason to hold a take.
PASS, FAIL, WARN, SKIP = "pass", "fail", "warn", "skip"

#: The groups items are listed under, in display order.
TRACKING, CAMERAS, SYSTEM = "tracking", "cameras", "system"

#: Free space, under the recording output, below which a take is refused: a take that fills the disk is lost.
MIN_FREE_BYTES = 10 * 1024**3
#: The bytes in the unit disk space is stated in.
_GIB = 1024**3

#: The id of the item for the cameras' calibration files.
CALIBRATION_ITEM = "calibration"

#: Operator-facing role names, shared by the items below.
ROLE_NAMES = {"ego": "Ego (head)", "wrist_left": "Left wrist", "wrist_right": "Right wrist"}

#: The calibration file each camera role needs before its video can be related to the tracked pose.
ROLE_CALIBRATION = {
    "ego": ("head_camera_intrinsics.json", "head_camera_extrinsics.json"),
    "wrist_left": ("left_wrist_camera_intrinsics.json",),
    "wrist_right": ("right_wrist_camera_intrinsics.json",),
}
#: Needed once a station has any wrist camera.
WRIST_OFFSETS = "wrist_calibration_offsets.json"
#: Of those files, the ones that hold a transform between tracked poses. Such a transform is right only for the
#: tracking it was made with, which the file states; a lens file is the same lens whatever tracks the headset.
POSE_CALIBRATION = ("head_camera_extrinsics.json", WRIST_OFFSETS)


@dataclass(frozen=True)
class CheckItem:
    """One device or check, and how it stands."""

    id: str
    group: str
    label: str
    status: str
    #: Why it failed, warns or was skipped; None for a pass that needs no comment.
    detail: str | None = None
    #: The tracking device this item is about, by the name a station requires it under; None for any other
    #: item. Not sent: it lets a take that does not use the device leave the item out of what holds it.
    device: str | None = None
    #: What the capture session calls a tracking device whose label is the station's name for it, so the row
    #: can be matched with the session's own list of devices; None where the two are one name, and for any
    #: other item. It is no part of a sentence made from the label and the detail.
    reported_as: str | None = None

    def to_json(self) -> dict[str, Any]:
        """The wire form."""
        return {
            "id": self.id,
            "group": self.group,
            "label": self.label,
            "status": self.status,
            "detail": self.detail,
            "reported_as": self.reported_as,
        }


#: The reasons, by the capture session's names for them, under which a device the session calls degraded still
#: delivers its data. One only: a glove that streams its skeleton although its calibration file was rejected.
#: Every other reason the session gives a degraded device (no current data, a device error) says the opposite:
#: a glove with no usable skeleton, a controller with a pose lost. A reason added to the session later is not
#: here until somebody has read what it means for the data. The page's hand view states the same rule for a
#: glove (``handDevices`` in ``frontend/src/deviceHealth.ts``): a reason added here is added there.
DELIVERING_WHILE_DEGRADED = frozenset({"CALIBRATION_FAILED"})


@dataclass(frozen=True)
class DeviceFact:
    """One tracking device as the capture status reports it."""

    label: str
    connected: bool
    #: The device's own error or state, shown when it is not connected.
    detail: str | None = None
    #: Whether this is the headset, whose connection is what proves the host address it was given.
    headset: bool = False
    #: Which device a station can require this is, by its ``TRACKING_DEVICES`` name; None for any other.
    kind: str | None = None
    #: Whether the session calls it degraded: there, with a problem of its own that ``reason`` names.
    degraded: bool = False
    #: Why the session gives the device its state, by the session's own name for the reason; None when a
    #: fact was built without one. It decides whether a degraded device still delivers its data.
    reason: str | None = None

    @property
    def delivers(self) -> bool:
        """Whether the device is delivering its data, as far as the session says: connected, or degraded for
        a reason under which it still streams. Anything else, a degraded state this build was told nothing
        about included, is not taken to deliver."""
        return self.connected or (self.degraded and self.reason in DELIVERING_WHILE_DEGRADED)


@dataclass(frozen=True)
class CameraFact:
    """One CaptureServer camera: whether it is connected and whether a frame arrived recently."""

    connected: bool
    fresh: bool
    detail: str | None = None


@dataclass(frozen=True)
class GloveFact:
    """How the glove calibration of the operator in use stands, at a station with gloves."""

    #: Why it does not stand, as a sentence: no pair to load, or a file CaptureServer or a glove refused. None
    #: when the operator's pair is loaded and both gloves took it.
    problem: str | None
    #: What to say of one that stands.
    detail: str | None = None


@dataclass(frozen=True)
class CaptureFacts:
    """Everything the checklist reads from the capture session, taken at one moment."""

    running: bool = False
    #: Why capture is not running, when it said.
    error: str | None = None
    #: A mock session has no real cameras to calibrate.
    mock: bool = False
    tracking_fresh: bool = False
    devices: tuple[DeviceFact, ...] = ()
    cameras: Mapping[str, CameraFact] | None = None
    #: Names of the camera streams offered over LiveKit.
    livekit_cameras: frozenset[str] = frozenset()
    #: Why an offered LiveKit stream cannot be recorded, or None.
    livekit_blocked: str | None = None
    #: What an operator's page last saw of each LiveKit stream, by name (see livekit_sightings.py); a stream no
    #: page is watching is absent.
    livekit_seen: Mapping[str, str] | None = None
    #: The tracking devices switched off in the capture configuration, by their ``TRACKING_DEVICES`` name. They
    #: are not among ``devices``: a station that does not require one has no row for it.
    disabled: tuple[str, ...] = ()

    @property
    def headset_connected(self) -> bool:
        """Whether a headset is connected right now."""
        return any(device.headset and device.connected for device in self.devices)


#: What follows the state of a device that fails only because the station in use requires it.
REQUIRED_HERE = "this station requires it"
#: Why a required device the session has no entry for fails, by why it has none.
NOT_REPORTED = "not reported by the capture session"
SWITCHED_OFF = "switched off in the capture configuration"
#: The same for a requirement read from the stations file that names no device this build knows.
NOT_A_DEVICE = "not a tracking device this software knows"


def tracking_device_kind(device_type: str, path: str) -> str | None:
    """Which device a station can require a reported device is, by its ``TRACKING_DEVICES`` name, or None.

    Read from the path, which names the side: the capture session gives controllers ``/controller/<side>``
    and every hand-tracking device ``/hand/<side>``, whatever type and description its provider states.
    """
    if device_type == "headset":
        return "headset"
    family, _, side = path.strip("/").partition("/")
    kind = {"controller": "controller", "hand": "glove"}.get(family)
    return f"{kind}_{side}" if kind is not None and side in ("left", "right") else None


def _tracking_items(facts: CaptureFacts, required: Collection[str]) -> list[CheckItem]:
    """One item per tracking device the session reports, one per requirement of the station that no reported
    device answers, and one for whether tracking data is arriving.

    A device is named as the Station tab names it, with the capture session's own name sent beside it.
    A device that is not connected warns: recording readiness judges the tracking data, not the state each
    device reports, and a station may leave a controller or a glove unused. A device the station requires
    fails instead unless it is delivering its data when Record is pressed: connected, or degraded for a
    reason under which it still streams, in which case it keeps its warning. The freshness item below cannot
    stand in for this: it is met by any one device's samples.
    """
    items = []
    for index, device in enumerate(facts.devices):
        state = None if device.connected else (device.detail or "not connected")
        needed = device.kind in required
        holds = needed and not device.delivers
        if holds:
            # Said with the reason it holds a take, since the same state only warns at another station.
            state = f"{state}; {REQUIRED_HERE}"
        status = PASS if device.connected else (FAIL if holds else WARN)
        # A device a station can require has one name in every row, the Station tab's, whether or not this
        # station requires it: the box that is ticked and the row name one thing, and a row does not change
        # its name with the box. The capture session's description goes with it; a device no station can
        # require has only that.
        label = TRACKING_DEVICES.get(device.kind, device.label)
        reported_as = device.label if device.label != label else None
        items.append(CheckItem(f"device:{index}", TRACKING, label, status, state, device.kind, reported_as))
    reported = {device.kind for device in facts.devices}
    # Every requirement no reported device answers fails under its own name: the devices in the order they are
    # listed to the operator, then whatever else the station names. A glove whose software is not running has
    # no entry at all, which must not read as nothing to check.
    unknown = [name for name in required if name not in TRACKING_DEVICES]
    for name in (*(name for name in TRACKING_DEVICES if name in required), *unknown):
        if name in reported:
            continue
        if name not in TRACKING_DEVICES:
            # A name a newer build or a hand wrote into the stations file: kept, and never met here.
            why = NOT_A_DEVICE
        else:
            why = SWITCHED_OFF if name in facts.disabled else NOT_REPORTED
        label = TRACKING_DEVICES.get(name, name)
        items.append(CheckItem(f"device:required:{name}", TRACKING, label, FAIL, f"{why}; {REQUIRED_HERE}", name))
    # Connected devices that deliver nothing would record an empty take.
    if facts.devices and not facts.tracking_fresh:
        items.append(CheckItem("tracking:samples", TRACKING, "Tracking data", FAIL, "no recent sample"))
    return items


#: How a LiveKit camera stands by what an operator's page last saw of it. Only arriving frames pass. The rest
#: warns and never fails: the page is not the recorder, which joins the room itself when a take starts and
#: refuses that take, with its own reason, when no frame reaches it. Each warning says what to check and that
#: the recorder is what checks next, so that none reads as this checklist holding a take.
_RECORDER_CHECKS = "the recorder checks this camera itself when a take starts"
_LIVEKIT_SEEN = {
    RECEIVING: (PASS, "frames are arriving in the preview"),
    SILENT: (WARN, f"no frames in the preview: check the camera and its sender; {_RECORDER_CHECKS}"),
    NO_TRACK: (WARN, f"its sender is not publishing it: start the camera sender; {_RECORDER_CHECKS}"),
    NOT_CONNECTED: (WARN, f"the preview cannot join the video room; {_RECORDER_CHECKS}"),
}
#: The same for a camera no page is watching: nothing has been received from it, which is not a pass.
LIVEKIT_UNSEEN = f"not checked here: keep this page in view with the control token entered; {_RECORDER_CHECKS}"


#: What the checklist calls a bridged camera that fills no camera role of the station in use.
NO_ROLE_CAMERA = "No role"


def _livekit_item(item_id: str, label: str, name: str, facts: CaptureFacts) -> CheckItem:
    """How one camera that arrives over LiveKit stands: failed when it cannot be recorded at all, passed only
    while an operator's page reports its frames arriving, and otherwise a warning that says what to check."""
    if facts.livekit_blocked:
        return CheckItem(item_id, CAMERAS, label, FAIL, facts.livekit_blocked)
    seen = (facts.livekit_seen or {}).get(name)
    status, detail = _LIVEKIT_SEEN.get(seen, (WARN, LIVEKIT_UNSEEN))
    return CheckItem(item_id, CAMERAS, label, status, detail)


def _camera_item(item_id: str, label: str, name: str, facts: CaptureFacts) -> CheckItem:
    """How one named camera stands: a CaptureServer camera must be delivering frames, a LiveKit camera must be
    recordable and is passed only while its frames are seen arriving. A camera that delivers frames while
    reporting another state than connected warns: its frames are what recording readiness judges."""
    if name in facts.livekit_cameras:
        return _livekit_item(item_id, label, name, facts)
    camera = (facts.cameras or {}).get(name)
    if camera is None:
        return CheckItem(item_id, CAMERAS, label, FAIL, f"camera {name!r} is not offered by the capture session")
    if not camera.fresh:
        # The camera's own reason, when it has one, says more than the missing frame it caused.
        detail = "no recent frame" if camera.connected else (camera.detail or "not connected")
        return CheckItem(item_id, CAMERAS, label, FAIL, detail)
    if not camera.connected:
        return CheckItem(item_id, CAMERAS, label, WARN, camera.detail or "not connected")
    return CheckItem(item_id, CAMERAS, label, PASS)


def _camera_items(facts: CaptureFacts, roles: Mapping[str, str | None] | None) -> list[CheckItem]:
    """The station's cameras by role, then every bridged camera no role names; with no station in use, every
    camera the session offers by name."""
    if roles is None:
        names = sorted({*(facts.cameras or {}), *facts.livekit_cameras})
        return [_camera_item(f"camera:{name}", name, name, facts) for name in names]
    items = []
    for role, camera in roles.items():
        label = ROLE_NAMES.get(role, role)
        if camera is None:
            # A station without this camera has nothing to check here.
            items.append(CheckItem(f"camera:{role}", CAMERAS, label, SKIP, "not used by this station"))
        else:
            items.append(_camera_item(f"camera:{role}", f"{label}: {camera}", camera, facts))
    # A bridged camera is recorded, and required of a kept take, whether or not a role names it. Its item's id
    # says stream, so that a camera called as a role is, is not taken for that role's item.
    for name in sorted(facts.livekit_cameras - {camera for camera in roles.values() if camera is not None}):
        items.append(_livekit_item(f"camera:stream:{name}", f"{NO_ROLE_CAMERA}: {name}", name, facts))
    return items


def _unusable_files(calibration_dir: Path, names: list[str]) -> tuple[list[str], list[str]]:
    """Why a file among ``names`` that is there is still no calibration this software uses, one sentence
    each: first those that hold a take where calibration is required (a file written in a newer layout than
    this software reads, a transform between tracked poses that states another tracking or cannot be read),
    then those of a transform that states no tracking at all. Reads the files."""
    wrong, unstated = [], []
    for name in names:
        try:
            record = read_json_object(calibration_dir / name)
        except CalibrationFileError as unreadable:
            # A file of poses that cannot be read cannot say what it was made with. The library's message
            # names the file and what is wrong with it, and no directory. A lens file is not held to that here.
            if name in POSE_CALIBRATION:
                wrong.append(str(unreadable))
            continue
        # No reader here takes a file of a newer layout, and nothing else at the start of the day says so.
        problem = layout_problem(record, name)
        if problem is not None:
            wrong.append(problem)
            continue
        problem = pose_source_problem(record, name) if name in POSE_CALIBRATION else None
        if problem is not None:
            # A file that names another tracking is known to be wrong here. One that names none may be right:
            # a station calibrated by a tool that wrote no such stamp has exactly this file.
            (unstated if record.get(POSE_SOURCE_KEY) is None else wrong).append(problem)
    return wrong, unstated


def _calibration_item(
    facts: CaptureFacts,
    roles: Mapping[str, str | None] | None,
    calibration_dir: Path,
    required: bool,
    setup_roles: Mapping[str, str | None] | None = None,
) -> CheckItem:
    """The calibration file each camera role in use needs; skipped for a mock session or with no station.

    With no station in use the camera setup's roles (``setup_roles``) are the ones in effect. Where they
    assign a camera their files are held to the one finding that always fails, and warned of the one that
    always warns, and to nothing else: a missing file stays nobody's concern there.

    Calibration files are optional unless the deployment requires them: a missing one, one written in a
    newer layout than this software reads, and a head-camera position or wrist offsets that state another
    tracking source, fails when ``required`` and otherwise warns, so a station that has not captured its
    calibration still records. A position or offsets that state no tracking source warn whatever ``required``
    is: a station must not stop recording because its file has no stamp. A file solved for another camera than
    the one now in its role always fails: recorded with a take, it would describe a camera the take's video
    was not made with. A file that names no camera always warns and never fails, whether or not files are
    required: a station whose files were made before files named their camera still records, and is told
    where to confirm them.
    """
    absent = FAIL if required else WARN
    if facts.mock or roles is None:
        if setup_roles is not None and not facts.mock:
            # The same reading and the same sentences as for a station in use.
            state = lens_state(calibration_dir, setup_roles)
            if state.notes:
                status = FAIL if state.problems else WARN
                return CheckItem(CALIBRATION_ITEM, SYSTEM, "Camera calibration", status, "; ".join(state.notes))
        why = "mock capture has nothing to calibrate" if facts.mock else "no station in use"
        return CheckItem(CALIBRATION_ITEM, SYSTEM, "Camera calibration", SKIP, why)
    needed = [name for role, names in ROLE_CALIBRATION.items() if roles.get(role) is not None for name in names]
    if roles.get("wrist_left") is not None or roles.get("wrist_right") is not None:
        needed.append(WRIST_OFFSETS)
    if not needed:
        return CheckItem("calibration", SYSTEM, "Camera calibration", SKIP, "the station has no cameras assigned")
    try:
        missing = [name for name in needed if not (calibration_dir / name).is_file()]
    except OSError as exc:
        # A directory that cannot be searched is reported with its cause, never an exception for the caller.
        detail = f"cannot read the calibration directory: {exc.strerror}"
        return CheckItem("calibration", SYSTEM, "Camera calibration", absent, detail)
    # A file that is there and cannot be used here is no more a calibration of this station than none.
    wrong, unstated = _unusable_files(calibration_dir, [name for name in needed if name not in missing])
    # Another camera's calibration under a role's name is not a missing file: recorded with a take, it would
    # describe a camera the take's video was not made with, so it fails whether or not files are required. A
    # file that names no camera only warns. The sentences are the Station tab's, which is where a file is
    # confirmed.
    state = lens_state(calibration_dir, roles)
    held = list(state.problems)
    holding = ([f"missing: {', '.join(missing)}"] if missing else []) + wrong
    # What only lacks a stamp, of its tracking or of its camera, never does more than warn.
    said = held + holding + unstated + state.warnings
    status = FAIL if held else absent if holding else WARN if said else PASS
    return CheckItem("calibration", SYSTEM, "Camera calibration", status, "; ".join(said) if said else None)


#: The checklist item for the glove calibration of the operator in use.
GLOVE_ITEM = "glove_calibration"
#: Items whose failure holds a take through a gate of their own, asked as the take is admitted, and so not
#: through this checklist's last result: that result is of a moment ago and of the operator in use, while
#: the gate answers now and for the operator of the take.
HELD_AT_THE_TAKE = frozenset({GLOVE_ITEM})


def _glove_item(gloves: GloveFact, required: bool) -> CheckItem:
    """Whether the operator in use has a glove calibration that capture loaded and the gloves accepted.

    It goes by the calibration files' rule: a pair that is missing or was refused fails when ``required`` and
    otherwise warns, so a station that does not calibrate its gloves per operator still records. What it
    says names no operator and no file: the checklist is read without a token.
    """
    if gloves.problem is None:
        return CheckItem(GLOVE_ITEM, SYSTEM, "Glove calibration", PASS, gloves.detail)
    return CheckItem(GLOVE_ITEM, SYSTEM, "Glove calibration", FAIL if required else WARN, gloves.problem)


#: The id of the item that says the station's takes cannot be time-aligned as its file stands.
ALIGNMENT_ITEM = "alignment_latency"


def _alignment_item(unaligned_tracking: Collection[str]) -> CheckItem:
    """That the station aligns its takes and its file sets no latency for these tracking sources. Advisory:
    the takes are recorded and kept all the same, so it never holds one."""
    return CheckItem(ALIGNMENT_ITEM, SYSTEM, "Time alignment", WARN, latency_unset_detail(unaligned_tracking))


def _free_words(free: int) -> str:
    """Free disk space as it is stated wherever it is: in gigabytes, to one decimal."""
    return f"{free / _GIB:.1f} GB free"


def short_of_room(free: int, min_free_bytes: int = MIN_FREE_BYTES) -> str | None:
    """How a disk with ``free`` bytes falls short of the room a take needs, as the checklist states it:
    ``3.0 GB free; 10 GB needed``. None when it has that room.

    The one comparison with the limit and the one wording of the shortfall. The checklist's item asks here, and
    so does whatever else must not write where a take could then not be recorded, such as a corrected copy.
    """
    if free >= min_free_bytes:
        return None
    return f"{_free_words(free)}; {min_free_bytes / _GIB:.0f} GB needed"


def _disk_item(output_root: Path, free_bytes: Callable[[Path], int], min_free_bytes: int) -> CheckItem:
    """Whether the recording output has room for takes."""
    try:
        free = free_bytes(output_root)
    except OSError as exc:
        return CheckItem(
            "disk", SYSTEM, "Free disk space", FAIL, f"cannot read the recording output: {exc.strerror}"
        )
    short = short_of_room(free, min_free_bytes)
    if short is not None:
        return CheckItem("disk", SYSTEM, "Free disk space", FAIL, short)
    return CheckItem("disk", SYSTEM, "Free disk space", PASS, _free_words(free))


def checklist(
    facts: CaptureFacts,
    roles: Mapping[str, str | None] | None,
    *,
    calibration_dir: Path,
    output_root: Path,
    free_bytes: Callable[[Path], int],
    min_free_bytes: int = MIN_FREE_BYTES,
    require_calibration: bool = False,
    required_devices: Collection[str] = (),
    gloves: GloveFact | None = None,
    setup_roles: Mapping[str, str | None] | None = None,
    unaligned_tracking: Collection[str] = (),
) -> list[CheckItem]:
    """Every item of the station checklist, in display order.

    ``roles`` is the station in use's camera per role, or None when no station is in use.
    ``require_calibration`` is the deployment's choice of whether missing calibration holds a take.
    ``required_devices`` names the tracking devices the station in use requires; one that is not connected
    then fails, where it otherwise warns.
    ``gloves`` is how the glove calibration of the operator in use stands; None at a station without gloves,
    which then has no such item.
    ``setup_roles`` is the camera setup's camera per role, read only while no station is in use: their
    calibration files are then held to what always fails and warned of what always warns (see
    ``_calibration_item``).
    ``unaligned_tracking`` names the tracking sources whose missing latency keeps the station's takes from
    being time-aligned while alignment is on; the item is listed only then, and only warns.
    Reads the calibration directory and the disk, so it is called from a worker thread.
    """
    system = [
        _calibration_item(facts, roles, calibration_dir, require_calibration, setup_roles),
        # The operator's own calibration, beside the station's: both are what a take is calibrated by.
        *([_glove_item(gloves, require_calibration)] if gloves is not None else []),
        _disk_item(output_root, free_bytes, min_free_bytes),
        *([_alignment_item(unaligned_tracking)] if unaligned_tracking else []),
    ]
    if not facts.running:
        # Nothing can be judged device by device without a running session; say that once.
        capture = CheckItem("capture", TRACKING, "Capture session", FAIL, facts.error or "capture is not running")
        return [capture, *system]
    return [*_tracking_items(facts, required_devices), *_camera_items(facts, roles), *system]


def _first(items: list[CheckItem], status: str) -> str | None:
    """The first item with ``status`` as one phrase, or None when there is none."""
    for item in items:
        if item.status == status:
            return f"{item.label}: {item.detail}" if item.detail else item.label
    return None


def first_failure(items: list[CheckItem]) -> str | None:
    """The first failing item as one phrase, or None when nothing failed."""
    return _first(items, FAIL)


def first_warning(items: list[CheckItem]) -> str | None:
    """The first item that warns as one phrase, or None when nothing does."""
    return _first(items, WARN)


def free_bytes_under(path: Path, disk_usage: Callable[[Path], Any]) -> int:
    """Free space on the filesystem that holds ``path``, which may not exist yet.

    The recording output is created by the first take, so before that the nearest existing ancestor is measured:
    it is on the same filesystem, and a missing directory is not a full disk.
    """
    current = path.resolve()
    while not current.exists() and current != current.parent:
        current = current.parent
    return disk_usage(current).free
