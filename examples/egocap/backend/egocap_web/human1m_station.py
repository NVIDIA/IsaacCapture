# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The station's calibration files read into a take's transforms, each hashed and parsed from the same bytes."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from egocap.calibration.camera_lag import CameraLagError, camera_lag_of_take
from egocap.calibration.files import (
    HEAD_EXTRINSICS,
    HEAD_INTRINSICS,
    WRIST_OFFSETS,
    CalibrationFileError,
    Intrinsics,
    absent,
    load_intrinsics_with_sha256,
    other_camera_problem,
    pose_source_problem,
    read_json_object_with_sha256,
    refuse_newer_layout,
)
from egocap.calibration.frames import R_OPENXR_FROM_FLU, homogeneous
from egocap.calibration.take import TRACKING_SOURCE
from egocap.calibration.wrist_offset import SIDES, SKELETON_IN_WRIST, offsets_from_record, wrist_in_controller
from recording_service.human1m_fields import HAND_LABEL_FIELDS, Human1MInputs, ViewIntrinsics

#: The head-camera file's pose in the headset's OpenXR axes, which is the frame the recorded head pose uses.
_OPENXR_KEY = "T_headset_camera_openxr"
_FLU_KEY = "T_headset_camera"
_OPENXR_FROM_FLU = homogeneous(R_OPENXR_FROM_FLU, np.zeros(3))
#: Absolute tolerance for the file's two spellings of the pose to agree, and for a matrix to be rigid.
_TOL = 1e-6


#: The name a corrected video's camera record carries in a take's hashes: it is a record, not a station file.
RECTIFIED_CAMERA = "rectified_camera"


class StationInputsError(ValueError):
    """The calibration cannot supply a take's inputs; the message names the file and what to do."""


@dataclass(frozen=True)
class StationTransforms:
    """The take-invariant transforms, the hashes of the bytes they came from, and the head-camera record read
    from those same bytes (its timing stamps serve the camera-lag correction)."""

    head_T_camera: np.ndarray
    controller_T_glove: dict[str, np.ndarray]
    sha256: dict[str, str]
    head_record: dict[str, Any]


def _rigid4(record: dict[str, Any], key: str, name: str) -> np.ndarray:
    """A rigid 4x4 pose (orthonormal right-handed rotation, bottom row 0 0 0 1) from ``record``."""
    try:
        pose = np.asarray(record[key], dtype=np.float64)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise StationInputsError(f"{name}: {key} is missing or not a matrix; calibrate again") from exc
    rotation = pose[:3, :3] if pose.shape == (4, 4) else None
    if (
        rotation is None
        or not np.isfinite(pose).all()
        or not np.allclose(pose[3], [0.0, 0.0, 0.0, 1.0], rtol=0, atol=_TOL)
        or not np.allclose(rotation @ rotation.T, np.eye(3), rtol=0, atol=_TOL)
        or np.linalg.det(rotation) <= 0.0
    ):
        raise StationInputsError(f"{name}: {key} is not a rigid 4x4 pose; calibrate again")
    return pose


def _read(path: Path) -> tuple[dict[str, Any], str]:
    """The file's record and hash from one read, with a missing or unreadable file named."""
    try:
        record, digest = read_json_object_with_sha256(path)
        refuse_newer_layout(record, path.name)
    except CalibrationFileError as exc:
        raise StationInputsError(f"{exc}; calibrate again") from exc
    return record, digest


def head_extrinsics(path: Path, camera: str | None) -> tuple[np.ndarray, dict[str, Any], str]:
    """The ego camera's pose in the headset's OpenXR frame, the file's record and its hash.

    The file must state the OpenXR pose source and, when stamped, name ``camera``: a pose made for another camera
    or tracking source is wrong by a fixed transform nothing else shows.
    """
    if camera is None:
        raise StationInputsError(f"no camera fills the ego role, so {path.name} cannot be held to one; assign it")
    record, digest = _read(path)
    problem = pose_source_problem(record, path.name) or other_camera_problem(record, camera, path.name)
    if problem:
        raise StationInputsError(problem)
    # Both spellings are required: the OpenXR one is what is applied, the other is the file's own record of the
    # pose it was solved as, so agreement of the two shows neither was edited alone (it is not a qualification).
    openxr = _rigid4(record, _OPENXR_KEY, path.name)
    flu = _rigid4(record, _FLU_KEY, path.name)
    if not np.allclose(openxr, _OPENXR_FROM_FLU @ flu, rtol=0, atol=_TOL):
        raise StationInputsError(f"{path.name}: {_OPENXR_KEY} and {_FLU_KEY} disagree; calibrate again")
    return openxr, record, digest


def glove_offsets(path: Path) -> tuple[dict[str, np.ndarray], str]:
    """Each hand's controller-to-glove transform, with the skeleton seated in the wrist, and the file hash."""
    record, digest = _read(path)
    problem = pose_source_problem(record, path.name)
    if problem:
        raise StationInputsError(problem)
    try:
        offsets = offsets_from_record(record, path.name)
    except CalibrationFileError as exc:
        raise StationInputsError(f"{exc}; calibrate again") from exc
    # The calibration works on controller poses conjugated into forward-left-up axes, so against recorded OpenXR
    # poses the wrist is ``P @ wrist_in_controller`` for the axis turn ``P``; the skeleton seat follows it.
    return {
        side: _OPENXR_FROM_FLU @ wrist_in_controller(offsets[side]) @ SKELETON_IN_WRIST[side] for side in SIDES
    }, digest


#: The distortion terms after ``fx fy cx cy``, by model and coefficient count.
_TERMS = ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6", "s1", "s2", "s3", "s4", "tau_x", "tau_y")
_DISTORTION_NAMES = {
    "pinhole": {n: _TERMS[:n] for n in (5, 8, 12, 14)},
    "fisheye": {4: ("k1", "k2", "k3", "k4")},
}


def _view_intrinsics(found: Intrinsics, delivered_wh: tuple[int, int]) -> ViewIntrinsics:
    """The writer's form of ``found``, for pictures of the delivered size."""
    fx, fy, cx, cy = found.K[0, 0], found.K[1, 1], found.K[0, 2], found.K[1, 2]
    names = _DISTORTION_NAMES[found.model][found.dist.size]
    values = tuple(float(v) for v in (fx, fy, cx, cy, *found.dist))
    return ViewIntrinsics(found.model, ("fx", "fy", "cx", "cy", *names), values, *delivered_wh)


def ego_intrinsics(
    path: Path, camera: str, delivered_wh: tuple[int, int], corrected: Intrinsics | None
) -> tuple[ViewIntrinsics | None, tuple[str, str] | None]:
    """The ego camera's intrinsics for the pictures it delivers, and what they were read from as a name and hash.

    Corrected video is a picture of the ideal camera the launcher's record describes (``corrected``); uncorrected
    video is the lens, which is the station's role file, stamped for ``camera``. Either must be for the size the
    camera delivers or it would describe other pixels. ``(None, None)`` when uncorrected and there is no file.
    """
    if corrected is not None:
        if corrected.image_size_wh != delivered_wh:
            raise StationInputsError(
                f"the corrected video of {camera!r} is {corrected.image_size_wh[0]}x{corrected.image_size_wh[1]} "
                f"and it delivers {delivered_wh[0]}x{delivered_wh[1]}: restart the capture so the two agree"
            )
        record = json.dumps(corrected.record, sort_keys=True).encode()
        return _view_intrinsics(corrected, delivered_wh), (RECTIFIED_CAMERA, hashlib.sha256(record).hexdigest())
    if absent(path):
        return None, None
    try:
        found, digest = load_intrinsics_with_sha256(path)
    except CalibrationFileError as exc:
        raise StationInputsError(f"{exc}; calibrate again") from exc
    problem = other_camera_problem(found.record, camera, path.name)
    if problem is None and found.image_size_wh != delivered_wh:
        problem = (
            f"{path.name} is for a {found.image_size_wh[0]}x{found.image_size_wh[1]} picture and {camera!r} "
            f"delivers {delivered_wh[0]}x{delivered_wh[1]}: calibrate this camera again at that size"
        )
    if problem:
        raise StationInputsError(problem)
    return _view_intrinsics(found, delivered_wh), (path.name, digest)


def load_station(calibration_dir: Path, ego_camera: str | None) -> StationTransforms:
    """Read the head-camera pose and both hands' offsets from ``calibration_dir``, each once."""
    head, record, head_hash = head_extrinsics(calibration_dir / HEAD_EXTRINSICS, ego_camera)
    glove, glove_hash = glove_offsets(calibration_dir / WRIST_OFFSETS)
    return StationTransforms(head, glove, {HEAD_EXTRINSICS: head_hash, WRIST_OFFSETS: glove_hash}, record)


#: The per-joint orientation basis after the glove skeleton's seat, identity for all 21 joints. The seat
#: (``SKELETON_IN_WRIST``: a quarter turn about Z per side and a half turn about Y) is part of the
#: controller-to-glove transform, as in the converter's ``legacy_umi`` convention, so no further basis applies.
#: That the skeleton's axes are the target format's joint axes is the calibration's convention; no image check
#: confirms it.
JOINT_BASIS = np.broadcast_to(np.eye(4), (21, 4, 4)).copy()


def station_inputs(
    calibration_dir: Callable[[], Path],
    ego_camera: Callable[[], str | None],
    tracking_latency: Mapping[str, float] | None = None,
    corrected_camera: Callable[[str], Intrinsics | None] = lambda camera: None,
    camera_time_basis: Callable[[], Mapping[str, tuple[str, str | None]] | None] | None = None,
) -> Callable[[Any], Human1MInputs]:
    """The provider of a take's inputs for the format: the station's files are read when each take is admitted,
    so a recalibration between takes is picked up and one within a take is not. The hand labels have no source,
    so they are declared unavailable.

    ``tracking_latency`` is what the recorder takes off each tracking source's times, by source name.
    ``corrected_camera`` is the launcher's record of the ideal camera a corrected video is a picture of.
    ``camera_time_basis`` is read per take; a mapping asks for the camera timing summary, None does not.
    """

    def provide(manifest: Any) -> Human1MInputs:
        """Read the calibration for one take, with the ego camera it was held to as the take's reference view."""
        # Resolved once: the camera the files are held to is the camera whose pictures are the rows.
        ego = ego_camera()
        directory = calibration_dir()
        station = load_station(directory, ego)
        # A tracking source with no latency configured has none taken off, which is what the lag rule reads as 0.
        recorded_under = (tracking_latency or {}).get(TRACKING_SOURCE, 0.0)
        try:
            lag = camera_lag_of_take(station.head_record, recorded_under)
        except CameraLagError as exc:
            raise StationInputsError(str(exc)) from exc
        # The aligner adds its offset to capture times and the lag is what comes off a camera's times.
        sizes = {d["name"]: (d["width"], d["height"]) for d in manifest.sources if d["kind"] == "video"}
        offsets = {name: -lag.seconds for name in sizes} if lag.stated else {}
        try:
            corrected = corrected_camera(ego)
        except CalibrationFileError as exc:
            raise StationInputsError(
                f"the corrected video of {ego!r} is not described by the launcher: {exc}"
            ) from exc
        # An ego camera the take does not record is refused at admission for that reason, not for its lens.
        if ego in sizes:
            intrinsics, used = ego_intrinsics(directory / HEAD_INTRINSICS, ego, sizes[ego], corrected)
        else:
            intrinsics, used = None, None
        hashes = dict(station.sha256)
        if used is not None:
            hashes[used[0]] = used[1]
        return Human1MInputs(
            intrinsics={} if intrinsics is None else {ego: intrinsics},
            reference_view=ego,
            head_T_camera=station.head_T_camera,
            controller_T_glove=station.controller_T_glove,
            joint_basis=JOINT_BASIS.copy(),
            unavailable_fields=HAND_LABEL_FIELDS,
            offsets=offsets,
            provenance={
                "calibration_sha256": hashes,
                "camera_lag_taken_off_s": lag.seconds,
                "camera_lag_stated_s": lag.stored_s,
                "camera_offsets_s": dict(offsets),
            },
            camera_time_basis=None if camera_time_basis is None else camera_time_basis(),
        )

    return provide
