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

from ..discovery import EXTRINSICS_FILE, WRIST_OFFSETS_FILE
from ..errors import EvidenceUnavailable
from .resample import resample_poses, uniform_grid
from .robot import SIDES

#: Stored time arrays of the aligned (index-source) rows, in order of preference.
TIME_FIELDS = ("timestamp", "capture_time_interp", "capture_time")
POSE_SOURCE = "openxr"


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
    #: Fixed-axis XYZ Euler angles (degrees) turning the offset controller frame into the wrist frame.
    wrist_correction_deg: dict[str, np.ndarray]
    calibration_ids: dict[str, str]
    #: Row rate in Hz: the requested grid for raw episodes, the median recorded rate for aligned ones.
    fps: float = 30.0


#: The recorder's turn from the offset controller frame to the wrist, used when a calibration file states none.
DEFAULT_WRIST_CORRECTION_DEG = (0.0, -90.0, 0.0)


def _read_json(path: Path) -> tuple[dict[str, Any], str]:
    """A JSON object file and the digest of the very bytes parsed, or missing evidence naming it."""
    try:
        raw = path.read_bytes()
        data = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise EvidenceUnavailable(f"calibration file {path.name} cannot be read: {exc}") from exc
    if not isinstance(data, dict):
        raise EvidenceUnavailable(f"calibration file {path.name} is not a JSON object")
    return data, _digest(raw)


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
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise EvidenceUnavailable("the kept timestamps are not finite and strictly increasing")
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
    return grid, head, controller, skeleton, valid, tracked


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
        steps = np.diff(times)
        fps = float(1.0 / np.median(steps)) if steps.size and np.median(steps) > 0 else fps
    else:
        times, head, controller, skeleton, valid, tracked = _align_native(pico, manus, fps, max_gap_s)
    session = calibration_dir(episode)
    extrinsics, extrinsics_id = _read_json(session / EXTRINSICS_FILE)
    offsets, offsets_id = _read_json(session / WRIST_OFFSETS_FILE)
    for label, record in ((EXTRINSICS_FILE, extrinsics), (WRIST_OFFSETS_FILE, offsets)):
        if record.get("pose_source") != POSE_SOURCE:
            raise EvidenceUnavailable(
                f"{label} was not made with {POSE_SOURCE} poses: unsupported calibration variant"
            )
    try:
        t_hc = np.asarray(extrinsics["T_headset_camera"], dtype=np.float64)
        rotation, translation, correction = {}, {}, {}
        for side in SIDES:
            entry = offsets[side]
            # A file that states no correction was made with the recorder's standard one.
            correction[side] = np.asarray(
                offsets.get(f"corr_{side}_deg", DEFAULT_WRIST_CORRECTION_DEG), dtype=np.float64
            )
            rotation[side] = np.asarray(entry[f"hand_{side}_pico_rotation"], dtype=np.float64)
            translation[side] = np.asarray(entry[f"hand_{side}_pico_translation"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise EvidenceUnavailable(f"a calibration transform is missing or malformed: {exc!r}") from exc
    if t_hc.shape != (4, 4) or any(
        rotation[s].shape != (3, 3) or translation[s].shape != (3,) or correction[s].shape != (3,) for s in SIDES
    ):
        raise EvidenceUnavailable("a calibration transform has the wrong shape")
    ids = {EXTRINSICS_FILE: extrinsics_id, WRIST_OFFSETS_FILE: offsets_id}
    return Take(
        times, head, controller, skeleton, valid, tracked, t_hc, rotation, translation, correction, ids, fps
    )


def _digest(raw: bytes) -> str:
    """SHA-256 prefix of file bytes, for provenance."""
    import hashlib

    return hashlib.sha256(raw).hexdigest()[:16]
