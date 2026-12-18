# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Robot-base wrist targets and palm-local finger targets from a Human-1M episode's own fields.

Human-1M gives the camera's pose in the world and each hand's 21 joints in the camera frame (positions in
metres, rotations as XYZW quaternions; joint 0 is the wrist, then thumb and four fingers of four joints, MCP
first). The first camera pose fixes the reference:

    base_from_tool(t) = base_from_camera0 @ inverse(world_from_camera(0)) @ world_from_camera(t)
                         @ camera_from_joint0(t) @ wrist_from_tool

Fingers need no placement: each hand's landmarks are expressed in its own palm frame, so a hand can be assessed
when the camera pose is missing. A hand is eligible only with finite geometry that is not the zero sentinel and a
confidence that is not exactly zero; a missing confidence is unknown and never discards geometry.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..errors import EvidenceUnavailable
from .robot import SIDES, RobotModel

HAND_JOINTS = 21
#: 21-joint order: wrist, then thumb (CMC, MCP, IP, tip) and index, middle, ring, pinky (MCP, PIP, DIP, tip).
MCP_JOINTS = (5, 9, 13, 17)
INDEX_MCP, RING_MCP = 5, 13
LANDMARK_NAMES = tuple(
    f"{finger}_{joint}"
    for finger, joints in (
        ("thumb", ("cmc", "mcp", "ip", "tip")),
        *((f, ("mcp", "pip", "dip", "tip")) for f in ("index", "middle", "ring", "pinky")),
    )
    for joint in joints
)
_EPS = 1e-8
#: Quaternion norms outside this band are refused as unusable rather than normalised.
_QUAT_NORM_TOLERANCE = 1e-2

FIELDS = {
    "camera_position": "observation.state.camera_position",
    "camera_rotation": "observation.state.camera_rotation",
    **{f"{s}_pos": f"observation.state.hand_{s}_cam" for s in SIDES},
    **{f"{s}_rot": f"observation.state.hand_{s}_cam_rotation" for s in SIDES},
    **{f"{s}_confidence": f"{s}_hand_confidence" for s in SIDES},
}


@dataclass
class Tracking:
    """What an episode recorded, with unavailable or null entries made explicit."""

    times: np.ndarray
    camera_position: np.ndarray | None
    camera_rotation: np.ndarray | None
    hand_position: dict[str, np.ndarray | None]
    hand_rotation: dict[str, np.ndarray | None]
    #: ``None`` when the episode records no confidence for the side; unknown never zeroes geometry.
    confidence: dict[str, np.ndarray | None]


def _filled(array: np.ndarray | None, trailing: tuple[int, ...], rows: int, name: str) -> np.ndarray | None:
    """``array`` as ``(rows, *trailing)`` float64 with masked entries as NaN, or ``None`` when it is absent."""
    if array is None:
        return None
    mask = np.ma.getmaskarray(array)
    data = np.asarray(np.ma.getdata(array), dtype=np.float64)
    if data.shape != (rows, *trailing):
        raise EvidenceUnavailable(f"{name} has shape {data.shape}, expected {(rows, *trailing)}")
    data = data.copy()
    data[mask] = np.nan
    return data


def read_tracking(episode) -> Tracking:
    """The tracking fields of one reader ``Episode``; layouts other than 21 joints are refused."""
    present = [name for name in FIELDS.values() if name in episode.observations]
    arrays = episode.read(observations=["timestamp", *present])
    times = np.asarray(arrays["timestamp"], dtype=np.float64).reshape(-1)
    rows = times.size

    def get(key: str, trailing: tuple[int, ...]) -> np.ndarray | None:
        name = FIELDS[key]
        return _filled(arrays.get(name), trailing, rows, name)

    confidence = {}
    for side in SIDES:
        raw = get(f"{side}_confidence", ())
        confidence[side] = raw
    return Tracking(
        times=times,
        camera_position=get("camera_position", (3,)),
        camera_rotation=get("camera_rotation", (4,)),
        hand_position={s: get(f"{s}_pos", (HAND_JOINTS, 3)) for s in SIDES},
        hand_rotation={s: get(f"{s}_rot", (HAND_JOINTS, 4)) for s in SIDES},
        confidence=confidence,
    )


def quaternion_matrices(quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation matrices for XYZW quaternions (..., 4) and a mask of usable ones.

    A quaternion is usable when it is finite with norm within a small band of one; others are returned as the
    identity so downstream arithmetic stays finite, and are never used because the mask is false.
    """
    q = np.asarray(quat, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1)
    ok = np.all(np.isfinite(q), axis=-1) & (np.abs(norm - 1.0) <= _QUAT_NORM_TOLERANCE)
    safe = np.where(ok[..., None], q, np.array([0.0, 0.0, 0.0, 1.0]))
    safe = safe / np.linalg.norm(safe, axis=-1, keepdims=True)
    x, y, z, w = (safe[..., i] for i in range(4))
    m = np.empty((*safe.shape[:-1], 3, 3))
    m[..., 0, 0] = 1 - 2 * (y * y + z * z)
    m[..., 0, 1] = 2 * (x * y - z * w)
    m[..., 0, 2] = 2 * (x * z + y * w)
    m[..., 1, 0] = 2 * (x * y + z * w)
    m[..., 1, 1] = 1 - 2 * (x * x + z * z)
    m[..., 1, 2] = 2 * (y * z - x * w)
    m[..., 2, 0] = 2 * (x * z - y * w)
    m[..., 2, 1] = 2 * (y * z + x * w)
    m[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return m, ok


def poses(position: np.ndarray, quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rigid poses (..., 4, 4) from positions and XYZW quaternions, and a mask of rows where both are usable."""
    rotation, quat_ok = quaternion_matrices(quat)
    pos_ok = np.all(np.isfinite(position), axis=-1)
    out = np.zeros((*position.shape[:-1], 4, 4))
    out[..., :3, :3] = rotation
    out[..., :3, 3] = np.where(pos_ok[..., None], position, 0.0)
    out[..., 3, 3] = 1.0
    return out, quat_ok & pos_ok


def invert(pose: np.ndarray) -> np.ndarray:
    """Inverse of rigid poses of any leading shape."""
    out = np.zeros_like(pose)
    rt = np.swapaxes(pose[..., :3, :3], -1, -2)
    out[..., :3, :3] = rt
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", rt, pose[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def palm_frame(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Palm rotations (N, 3, 3; columns are the palm axes) of wrist-relative joint positions (N, 21, 3).

    x runs from the wrist to the mean of the four MCP joints; y is the knuckle-plane normal signed to agree with
    index x ring; z = x cross y. Also returns a mask of rows whose frame is not degenerate.
    """
    mcp = positions[:, list(MCP_JOINTS)]
    finite = np.all(np.isfinite(mcp), axis=(1, 2))
    mcp = np.nan_to_num(mcp)
    x = mcp.mean(axis=1)
    x_norm = np.linalg.norm(x, axis=1)
    x = x / np.maximum(x_norm, _EPS)[:, None]
    normal = np.linalg.svd(mcp, full_matrices=False)[2][:, -1]
    normal = normal / (np.linalg.norm(normal, axis=1, keepdims=True) + _EPS)
    reference = np.cross(np.nan_to_num(positions[:, INDEX_MCP]), np.nan_to_num(positions[:, RING_MCP]))
    ref_norm = np.linalg.norm(reference, axis=1)
    normal = normal * np.where(np.sum(normal * reference, axis=1) < 0, -1.0, 1.0)[:, None]
    z = np.cross(x, normal)
    z_norm = np.linalg.norm(z, axis=1)
    z = z / (z_norm[:, None] + _EPS)
    rotation = np.stack([x, normal, z], axis=2)
    u, _, vt = np.linalg.svd(rotation)
    good = finite & (x_norm > _EPS) & (ref_norm > _EPS) & (z_norm > 1e-3)
    return u @ vt, good


@dataclass
class Targets:
    """What the solver is asked to reach at every row, with why a row cannot be asked."""

    times: np.ndarray
    wrist: dict[str, np.ndarray]
    wrist_valid: dict[str, np.ndarray]
    landmarks: dict[str, np.ndarray]
    hand_valid: dict[str, np.ndarray]
    #: Whether a camera reference pose existed, so robot-base wrist targets could be formed at all.
    placement_available: bool
    placement_reason: str | None = None
    notes: dict[str, int] = field(default_factory=dict)


def _confidence_ok(tracking: Tracking, side: str) -> np.ndarray:
    """Rows whose confidence is not exactly zero; an unrecorded or masked confidence is unknown, so it passes."""
    confidence = tracking.confidence[side]
    if confidence is None:
        return np.ones(tracking.times.size, bool)
    return ~(confidence == 0.0)


def compute_targets(tracking: Tracking, robot: RobotModel) -> Targets:
    """Wrist targets in the robot base and palm-local landmarks for both sides."""
    rows = tracking.times.size
    camera_ok = np.zeros(rows, bool)
    world_from_camera = np.broadcast_to(np.eye(4), (rows, 4, 4)).copy()
    reason = None
    if tracking.camera_position is None or tracking.camera_rotation is None:
        reason = "the episode records no camera pose"
    else:
        world_from_camera, camera_ok = poses(tracking.camera_position, tracking.camera_rotation)
        if rows == 0 or not camera_ok[0]:
            reason = "the first camera pose is missing or unusable and it fixes the reference"
    placement = reason is None
    camera0_inverse = invert(world_from_camera[0]) if placement else np.eye(4)
    relative = camera0_inverse @ world_from_camera

    wrist, wrist_valid, landmarks, hand_valid = {}, {}, {}, {}
    notes: dict[str, int] = {}
    for side in SIDES:
        pos = tracking.hand_position[side]
        rot = tracking.hand_rotation[side]
        confident = _confidence_ok(tracking, side)
        landmark = np.zeros((rows, len(LANDMARK_NAMES), 3))
        fingers_ok = np.zeros(rows, bool)
        target = np.broadcast_to(np.eye(4), (rows, 4, 4)).copy()
        wrist_ok = np.zeros(rows, bool)
        if pos is not None:
            sentinel = np.all(pos == 0.0, axis=(1, 2))
            notes[f"{side}_sentinel_rows"] = int(sentinel.sum())
            relative_pos = np.nan_to_num(pos) - np.nan_to_num(pos[:, :1])
            palm, frame_ok = palm_frame(relative_pos)
            landmark = np.einsum("nji,nlj->nli", palm, relative_pos[:, 1:])
            fingers_ok = confident & ~sentinel & np.all(np.isfinite(pos), axis=(1, 2)) & frame_ok
            if placement and rot is not None:
                joint0, joint_ok = poses(pos[:, 0], rot[:, 0])
                target = robot.base_from_camera0 @ relative @ joint0 @ robot.wrist_from_tool[side]
                wrist_ok = confident & ~sentinel & joint_ok & camera_ok
        wrist[side], wrist_valid[side], landmarks[side], hand_valid[side] = target, wrist_ok, landmark, fingers_ok
    return Targets(tracking.times, wrist, wrist_valid, landmarks, hand_valid, placement, reason, notes)
