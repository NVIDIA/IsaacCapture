# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read one finalized native episode and its session calibration into aligned arrays.

Reads the Zarr layout the recorder writes (``pico_controller`` and ``manus_glove`` groups with ``*_interp``
fields at the kept times) and the session's two calibration files, without importing the capture application.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import zarr

from ..errors import EvidenceUnavailable
from .resample import brackets, resample_poses, uniform_grid
from .robot import SIDES

#: Stored time arrays of the aligned (index-source) rows, in order of preference.
TIME_FIELDS = ("timestamp", "capture_time_interp", "capture_time")
POSE_SOURCE = "openxr"
EXTRINSICS_FILE = "head_camera_extrinsics.json"
WRIST_OFFSETS_FILE = "wrist_calibration_offsets.json"


@dataclass
class Take:
    """The aligned evidence of one episode."""

    times: np.ndarray
    head: np.ndarray
    controller: dict[str, np.ndarray]
    skeleton: dict[str, np.ndarray]
    skeleton_valid: dict[str, np.ndarray]
    tracked: dict[str, np.ndarray]
    t_headset_camera: np.ndarray
    wrist_rotation: dict[str, np.ndarray]
    wrist_translation: dict[str, np.ndarray]
    calibration_ids: dict[str, str]
    #: Row rate in Hz: the requested grid for raw episodes, the median recorded rate for aligned ones.
    fps: float = 30.0
    #: How the wrist was calibrated: ``"click"`` (one saved offset) or ``"two_matrix"`` (aim-to-coil then
    #: coil-to-wrist). The two-matrix variant carries ``controller_from_wrist`` in forward-left-up axes.
    wrist_method: str = "click"
    controller_from_wrist: dict[str, np.ndarray] | None = None
    #: Source brackets of each grid row by stream (``pico_controller``, ``manus_glove``); ``None`` for aligned
    #: episodes, whose rows were interpolated by the recorder.
    brackets: dict[str, dict[str, np.ndarray]] | None = None


def _read_json(path: Path) -> dict[str, Any]:
    """A JSON object file, or missing evidence naming it."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise EvidenceUnavailable(f"calibration file {path.name} cannot be read: {exc}") from exc
    if not isinstance(data, dict):
        raise EvidenceUnavailable(f"calibration file {path.name} is not a JSON object")
    return data


def _array(group: zarr.Group, name: str, shape_tail: tuple[int, ...], label: str) -> np.ndarray:
    """A named stored array of shape (N, *shape_tail), or missing evidence naming the stream."""
    if name not in group:
        raise EvidenceUnavailable(f"required stream {label} is missing")
    values = np.asarray(group[name][:], dtype=np.float64)
    if values.shape[1:] != shape_tail:
        raise EvidenceUnavailable(f"stream {label} has shape {values.shape}, expected (N, {shape_tail})")
    return values


def calibration_dir(episode: Path) -> Path:
    """The session directory that holds the calibration copies: the episode's parent."""
    return episode.parent


def _read_aligned(pico: zarr.Group, manus: zarr.Group):
    """The recorder's own aligned rows (``*_interp`` fields at the kept times)."""
    head = _array(pico, "head_pose_interp", (4, 4), "pico_controller/head_pose_interp")
    controller = {s: _array(pico, f"{s}_pose_interp", (4, 4), f"pico_controller/{s}_pose_interp") for s in SIDES}
    skeleton = {
        s: _array(manus, f"{s}_hand_pose_interp", (25, 4, 4), f"manus_glove/{s}_hand_pose_interp") for s in SIDES
    }
    times = None
    for group in (pico, manus):
        for name in TIME_FIELDS:
            if name in group:
                times = np.asarray(group[name][:], dtype=np.float64)
                break
        if times is not None:
            break
    if times is None:
        raise EvidenceUnavailable("the episode has no kept timestamps")
    n = head.shape[0]
    if not (times.shape == (n,) and all(a.shape[0] == n for a in (*controller.values(), *skeleton.values()))):
        raise EvidenceUnavailable("the aligned streams do not have one common row count")
    valid = {}
    for side in SIDES:
        name = f"{side}_hand_joint_valid_interp"
        valid[side] = (
            np.asarray(manus[name][:], dtype=bool) if name in manus else np.any(skeleton[side] != 0, axis=(2, 3))
        )
    tracked = {
        s: np.all(np.isfinite(controller[s]), axis=(1, 2)) & np.any(controller[s] != 0, axis=(1, 2)) for s in SIDES
    }
    return times, head, controller, skeleton, valid, tracked


def _source_times(group: zarr.Group, label: str) -> np.ndarray:
    """The capture times of a raw source group, or missing evidence."""
    if "capture_time" not in group:
        raise EvidenceUnavailable(f"{label} has no capture_time")
    return np.asarray(group["capture_time"][:], dtype=np.float64)


def _align_native(pico: zarr.Group, manus: zarr.Group, fps: float, max_gap_s: float):
    """Resample the raw pico and manus streams, each on its own clock, onto one grid at ``fps``."""
    tp, tm = _source_times(pico, "pico_controller"), _source_times(manus, "manus_glove")
    for label, t in (("pico_controller", tp), ("manus_glove", tm)):
        if t.size < 2 or not np.all(np.isfinite(t)):
            raise EvidenceUnavailable(f"{label} has fewer than two finite capture times")
    grid = uniform_grid(max(tp.min(), tm.min()), min(tp.max(), tm.max()), fps)
    if grid.size == 0:
        raise EvidenceUnavailable("the pico and manus streams do not overlap in time")
    raw_head = _array(pico, "head_pose", (4, 4), "pico_controller/head_pose")
    raw_ctrl = {s: _array(pico, f"{s}_pose", (4, 4), f"pico_controller/{s}_pose") for s in SIDES}
    for label, a, t in [("head_pose", raw_head, tp), *[(f"{s}_pose", raw_ctrl[s], tp) for s in SIDES]]:
        if a.shape[0] != t.size:
            raise EvidenceUnavailable(f"pico_controller/{label} does not match its capture times")

    def tracked_mask(poses: np.ndarray) -> np.ndarray:
        """Finite, non-zero 4x4 poses."""
        return np.all(np.isfinite(poses), axis=(1, 2)) & np.any(poses != 0, axis=(1, 2))

    head, head_ok = resample_poses(tp, raw_head, tracked_mask(raw_head), grid, max_gap_s)
    controller, tracked = {}, {}
    for side in SIDES:
        controller[side], tracked[side] = resample_poses(
            tp, raw_ctrl[side], tracked_mask(raw_ctrl[side]), grid, max_gap_s
        )
        tracked[side] &= head_ok
    trace = {"pico_controller": brackets(tp, grid, max_gap_s), "manus_glove": brackets(tm, grid, max_gap_s)}
    skeleton, valid = {}, {}
    for side in SIDES:
        raw = _array(manus, f"{side}_hand_pose", (25, 4, 4), f"manus_glove/{side}_hand_pose")
        if raw.shape[0] != tm.size:
            raise EvidenceUnavailable(f"manus_glove/{side}_hand_pose does not match its capture times")
        name = f"{side}_hand_joint_valid"
        if name in manus:
            node_ok = np.asarray(manus[name][:], dtype=bool)
        else:
            node_ok = np.any(raw != 0, axis=(2, 3))
        node_ok = node_ok & np.all(np.isfinite(raw), axis=(2, 3))
        skeleton[side], valid[side] = resample_poses(tm, raw, node_ok, grid, max_gap_s)
    return grid, head, controller, skeleton, valid, tracked, trace


def read_take(episode: str | Path, *, fps: float = 30.0, max_gap_s: float = 0.1) -> Take:
    """Read an episode and its session calibration; raises ``EvidenceUnavailable`` naming what is missing.

    Episodes with the recorder's ``*_interp`` rows are read as aligned; raw ones are resampled at ``fps``.
    """
    episode = Path(episode)
    try:
        root = zarr.open_group(str(episode), mode="r")
    except Exception as exc:  # noqa: BLE001 -- any storage failure is missing evidence
        raise EvidenceUnavailable(f"episode cannot be read: {exc}") from exc
    for group in ("pico_controller", "manus_glove"):
        if group not in root:
            raise EvidenceUnavailable(f"required stream group {group} is missing")
    pico, manus = root["pico_controller"], root["manus_glove"]
    if "head_pose_interp" in pico:
        times, head, controller, skeleton, valid, tracked = _read_aligned(pico, manus)
        trace = None
        steps = np.diff(times)
        fps = float(1.0 / np.median(steps)) if steps.size and np.median(steps) > 0 else fps
    else:
        times, head, controller, skeleton, valid, tracked, trace = _align_native(pico, manus, fps, max_gap_s)
    session = calibration_dir(episode)
    extrinsics = _read_json(session / EXTRINSICS_FILE)
    offsets = _read_json(session / WRIST_OFFSETS_FILE)
    for label, record in ((EXTRINSICS_FILE, extrinsics), (WRIST_OFFSETS_FILE, offsets)):
        if record.get("pose_source") != POSE_SOURCE:
            raise EvidenceUnavailable(
                f"{label} was not made with {POSE_SOURCE} poses: unsupported calibration variant"
            )
    method = wrist_method(offsets)
    try:
        t_hc = np.asarray(extrinsics["T_headset_camera"], dtype=np.float64)
        rotation, translation, controller_from_wrist = {}, {}, None
        if method == "click":
            for side in SIDES:
                entry = offsets[side]
                rotation[side] = np.asarray(entry[f"hand_{side}_pico_rotation"], dtype=np.float64)
                translation[side] = np.asarray(entry[f"hand_{side}_pico_translation"], dtype=np.float64)
        else:
            controller_from_wrist = {s: two_matrix_controller_from_wrist(offsets[s]) for s in SIDES}
            for side in SIDES:
                # Not used by this variant; the identity keeps the click fields well-formed.
                rotation[side], translation[side] = np.eye(3), np.zeros(3)
    except (KeyError, TypeError, ValueError) as exc:
        raise EvidenceUnavailable(f"a calibration transform is missing or malformed: {exc!r}") from exc
    if t_hc.shape != (4, 4) or any(rotation[s].shape != (3, 3) or translation[s].shape != (3,) for s in SIDES):
        raise EvidenceUnavailable("a calibration transform has the wrong shape")
    ids = {name: _digest(session / name) for name in (EXTRINSICS_FILE, WRIST_OFFSETS_FILE)}
    return Take(
        times, head, controller, skeleton, valid, tracked, t_hc, rotation, translation, ids, fps, method,
        controller_from_wrist, trace,
    )  # fmt: skip


def camera_provenance(take: Take, robot: Any = None) -> dict[str, Any]:
    """The camera calibration a take's targets were built with, and what is not verified about camera timing.

    Targets use the headset-to-camera extrinsics only; nothing here checks that video frames are time-aligned to
    the pose streams, so that is stated rather than implied. The robot-side camera placement is the robot
    profile's ``base_from_camera``: it is recorded with its profile, and is declared there, not measured here.
    """
    alignment: dict[str, Any] = {"source": "not recorded: no robot profile supplied", "verified": False}
    if robot is not None:
        alignment = {
            "source": f"robot profile {robot.profile_id}",
            "profile_digest": robot.digest,
            "base_from_camera": np.asarray(robot.base_from_camera).tolist(),
            "verified": False,
        }
    return {
        "robot_camera_alignment": alignment,
        "extrinsics": {
            "file": EXTRINSICS_FILE,
            "sha256": take.calibration_ids.get(EXTRINSICS_FILE),
            "T_headset_camera": np.asarray(take.t_headset_camera).tolist(),
            "pose_source": POSE_SOURCE,
        },
        "video_pose_alignment": "not verified: targets come from pose streams and the extrinsics only",
    }


#: Wrist calibration variants, by the ``method`` a ``wrist_calibration_offsets.json`` declares.
CLICK, TWO_MATRIX = "click", "two_matrix"


def wrist_method(offsets: dict[str, Any]) -> str:
    """The wrist calibration variant of a calibration record, from its explicit ``method``.

    A record with no ``method`` is the click variant if it carries that variant's saved offsets. Anything
    ambiguous or undeclared is unavailable evidence: the variant is never guessed from which keys happen to exist.
    """
    declared = offsets.get("method")
    has_click = any(f"hand_{s}_pico_rotation" in (offsets.get(s) or {}) for s in SIDES)
    has_two = any(
        "T_controller_manus" in (offsets.get(s) or {}) or "T_coil_wrist" in (offsets.get(s) or {}) for s in SIDES
    )
    if declared is None:
        if has_click and has_two:
            raise EvidenceUnavailable("the wrist calibration carries click and two-matrix transforms, no method")
        if has_two:
            raise EvidenceUnavailable("the wrist calibration has two-matrix transforms but declares no method")
        return CLICK
    if declared not in (CLICK, TWO_MATRIX):
        raise EvidenceUnavailable(f"unsupported wrist calibration method {declared!r}")
    if declared == CLICK and has_two and not has_click:
        raise EvidenceUnavailable("the wrist calibration declares method click but carries two-matrix transforms")
    return declared


def two_matrix_controller_from_wrist(entry: dict[str, Any]) -> np.ndarray:
    """The wrist in the controller frame, ``T_controller_manus @ T_coil_wrist``, in forward-left-up axes.

    The matrices are expressed in the controller's recorded (OpenXR) axes; conjugating by the axis change carries
    the product into the frame the converter works in, so that ``flu(aim) @ result == flu(aim @ product)``.
    """
    from .targets import C

    product = np.asarray(entry["T_controller_manus"], dtype=np.float64) @ np.asarray(
        entry["T_coil_wrist"], dtype=np.float64
    )
    if product.shape != (4, 4) or not np.all(np.isfinite(product)):
        raise ValueError("the two-matrix transforms must be finite 4x4 matrices")
    flu = np.eye(4)
    flu[:3, :3] = C @ product[:3, :3] @ C.T
    flu[:3, 3] = C @ product[:3, 3]
    return flu


def _digest(path: Path) -> str:
    """SHA-256 prefix of a file's bytes, for provenance."""
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
