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
    corr_deg: dict[str, tuple[float, float, float]]
    calibration_ids: dict[str, str]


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


def read_take(episode: str | Path) -> Take:
    """Read an episode and its session calibration; raises ``EvidenceUnavailable`` naming what is missing."""
    episode = Path(episode)
    try:
        root = zarr.open_group(str(episode), mode="r")
    except Exception as exc:  # noqa: BLE001 -- any storage failure is missing evidence
        raise EvidenceUnavailable(f"episode cannot be read: {exc}") from exc
    for group in ("pico_controller", "manus_glove"):
        if group not in root:
            raise EvidenceUnavailable(f"required stream group {group} is missing")
    pico, manus = root["pico_controller"], root["manus_glove"]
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
    session = calibration_dir(episode)
    extrinsics = _read_json(session / EXTRINSICS_FILE)
    offsets = _read_json(session / WRIST_OFFSETS_FILE)
    for label, record in ((EXTRINSICS_FILE, extrinsics), (WRIST_OFFSETS_FILE, offsets)):
        if record.get("pose_source") != POSE_SOURCE:
            raise EvidenceUnavailable(
                f"{label} was not made with {POSE_SOURCE} poses: unsupported calibration variant"
            )
    try:
        t_hc = np.asarray(extrinsics["T_headset_camera"], dtype=np.float64)
        rotation, translation, corr = {}, {}, {}
        for side in SIDES:
            entry = offsets[side]
            rotation[side] = np.asarray(entry[f"hand_{side}_pico_rotation"], dtype=np.float64)
            translation[side] = np.asarray(entry[f"hand_{side}_pico_translation"], dtype=np.float64)
            corr[side] = tuple(float(v) for v in offsets.get(f"corr_{side}_deg", (0.0, -90.0, 0.0)))
    except (KeyError, TypeError, ValueError) as exc:
        raise EvidenceUnavailable(f"a calibration transform is missing or malformed: {exc!r}") from exc
    if t_hc.shape != (4, 4) or any(rotation[s].shape != (3, 3) or translation[s].shape != (3,) for s in SIDES):
        raise EvidenceUnavailable("a calibration transform has the wrong shape")
    ids = {name: _digest(session / name) for name in (EXTRINSICS_FILE, WRIST_OFFSETS_FILE)}
    return Take(times, head, controller, skeleton, valid, tracked, t_hc, rotation, translation, corr, ids)


def _digest(path: Path) -> str:
    """SHA-256 prefix of a file's bytes, for provenance."""
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
