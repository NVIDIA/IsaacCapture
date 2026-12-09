# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compute the robot-base wrist targets and palm-local landmark targets once, for every solver.

Conventions (also written to the conversion manifest):

* Recorded controller and head poses are OpenXR (X right, Y up, Z back); they are conjugated into
  forward-left-up axes by ``C`` before anything else.
* ``T_world_wrist = T_world_controller @ inv([R|t])`` with ``R, t`` the saved pico offset; no further flange
  rotation is applied.
* Targets are relative to the first headset frame: ``T_base_wrist = base_from_camera @ inv(T_headset_camera) @
  inv(T_world_head[0]) @ T_world_wrist``, then the profile's gravity tilt about the wrist
  centroid and fixed base offset.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .episode import Take
from .robot import SIDES, RobotProfile

#: Rotates OpenXR coordinates into forward-left-up coordinates of the same body.
C = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
#: Manus skeleton nodes (25: root, thumb 1-4, five per finger) whose palm-local positions are the landmarks.
_FINGERS = ("index", "middle", "ring", "little")
LANDMARK_NODES = {
    **{f"thumb_{j}": 1 + i for i, j in enumerate(("cmc", "mcp", "ip", "tip"))},
    **{
        f"{finger}_{joint}": 5 + 5 * f + i
        for f, finger in enumerate(_FINGERS)
        for i, joint in enumerate(("metacarpal", "proximal", "intermediate", "distal", "tip"))
    },
}
#: The finger knuckle (MCP) nodes that define the palm frame, and the root node it is anchored to.
_MCP_NODES = {finger: 6 + 5 * f for f, finger in enumerate(_FINGERS)}
_ROOT_NODE = 0
_MIN_PALM_SPAN_M = 1e-3


def palm_frame(skeleton: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Palm frames (N, 4, 4) of skeleton poses (N, 25, 4, 4) and a mask of well-conditioned rows.

    The origin is the mean of the four finger knuckles; x runs from the root to the middle knuckle, y toward the
    index side of the knuckle line, z completes the right-handed frame. Degenerate or non-finite rows are masked.
    """
    pos = skeleton[:, :, :3, 3]
    mcp = pos[:, [_MCP_NODES[f] for f in _FINGERS]]
    origin = mcp.mean(axis=1)
    x = pos[:, _MCP_NODES["middle"]] - pos[:, _ROOT_NODE]
    y = pos[:, _MCP_NODES["index"]] - pos[:, _MCP_NODES["little"]]
    x_norm = np.linalg.norm(x, axis=1)
    x = x / np.where(x_norm > 0, x_norm, 1)[:, None]
    y = y - np.sum(y * x, axis=1, keepdims=True) * x
    y_norm = np.linalg.norm(y, axis=1)
    y = y / np.where(y_norm > 0, y_norm, 1)[:, None]
    z = np.cross(x, y)
    frame = np.tile(np.eye(4), (pos.shape[0], 1, 1))
    frame[:, :3, 0], frame[:, :3, 1], frame[:, :3, 2], frame[:, :3, 3] = x, y, z, origin
    good = np.all(np.isfinite(frame), axis=(1, 2)) & (x_norm > _MIN_PALM_SPAN_M) & (y_norm > _MIN_PALM_SPAN_M)
    return frame, good


@dataclass
class Targets:
    """What every backend is asked to reach, at each kept row."""

    times: np.ndarray
    head_relative: np.ndarray
    wrist: dict[str, np.ndarray]
    landmarks: dict[str, np.ndarray]
    landmark_names: tuple[str, ...]
    valid: dict[str, np.ndarray]
    hand_valid: dict[str, np.ndarray]
    reasons: dict[str, list[str]]


def openxr_to_flu(poses: np.ndarray) -> np.ndarray:
    """Poses given in OpenXR world axes, re-expressed in forward-left-up axes (rotation conjugated)."""
    out = np.array(poses, dtype=np.float64, copy=True)
    out[..., :3, 3] = poses[..., :3, 3] @ C.T
    out[..., :3, :3] = C @ poses[..., :3, :3] @ C.T
    return out


def invert(poses: np.ndarray) -> np.ndarray:
    """Inverse of rigid poses of any leading shape, from the transpose."""
    out = np.zeros_like(poses)
    rt = np.swapaxes(poses[..., :3, :3], -1, -2)
    out[..., :3, :3] = rt
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", rt, poses[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def euler_xyz_pose(deg: tuple[float, float, float]) -> np.ndarray:
    """Pure rotation for fixed-axis x, then y, then z turns in degrees."""
    rx, ry, rz = (math.radians(a) for a in deg)
    mx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
    my = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    mz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
    pose = np.eye(4)
    pose[:3, :3] = mz @ my @ mx
    return pose


def pose_9d(poses: np.ndarray) -> np.ndarray:
    """XYZ followed by the first two rows of the rotation matrix: (..., 9)."""
    return np.concatenate([poses[..., :3, 3], poses[..., 0, :3], poses[..., 1, :3]], axis=-1)


def compute_targets(take: Take, robot: RobotProfile) -> Targets:
    """Wrist targets (N, 4, 4, metres, robot base) and palm-local landmarks (N, L, 3) for each side."""
    head = openxr_to_flu(take.head)
    head0_inv = invert(head[0])
    camera_chain = robot.base_from_camera @ invert(take.t_headset_camera) @ head0_inv
    raw = {}
    for side in SIDES:
        offset = np.eye(4)
        offset[:3, :3], offset[:3, 3] = take.wrist_rotation[side], take.wrist_translation[side]
        raw[side] = camera_chain @ (openxr_to_flu(take.controller[side]) @ invert(offset))
    finite = {s: np.all(np.isfinite(raw[s]), axis=(1, 2)) for s in SIDES}
    # The gravity tilt turns the whole episode about the centroid of both wrists' valid positions.
    points = np.concatenate([raw[s][finite[s] & take.tracked[s], :3, 3] for s in SIDES])
    centroid = points.mean(axis=0) if len(points) else np.zeros(3)
    tilt = euler_xyz_pose((0.0, robot.gravity_tilt_deg, 0.0))
    pivot = np.eye(4)
    pivot[:3, 3] = centroid
    about_centroid = pivot @ tilt @ invert(pivot)
    wrist, landmarks, valid, hand_valid, reasons = {}, {}, {}, {}, {}
    names = tuple(LANDMARK_NODES)
    nodes = list(LANDMARK_NODES.values())
    for side in SIDES:
        target = np.where(finite[side][:, None, None], about_centroid @ raw[side], raw[side])
        target[:, :3, 3] += np.asarray(robot.base_offset_m)
        wrist[side] = target
        frame, frame_ok = palm_frame(take.skeleton[side])
        positions = take.skeleton[side][:, nodes][:, :, :3, 3]
        landmarks[side] = np.einsum(
            "nij,nlj->nli", frame[:, :3, :3].transpose(0, 2, 1), positions - frame[:, None, :3, 3]
        )
        needed = np.all(take.skeleton_valid[side][:, nodes + [_ROOT_NODE]], axis=1)
        hand_valid[side] = frame_ok & needed & np.all(np.isfinite(landmarks[side]), axis=(1, 2))
        valid[side] = finite[side] & take.tracked[side]
        reasons[side] = ["controller untracked or non-finite"] * len(valid[side])
    return Targets(take.times, pose_9d(head0_inv @ head), wrist, landmarks, names, valid, hand_valid, reasons)
