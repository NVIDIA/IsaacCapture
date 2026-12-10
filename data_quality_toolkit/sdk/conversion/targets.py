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
#: Palm-local landmarks: the skeleton nodes (25: root, thumb 1-4, five per finger) minus the finger metacarpals.
LANDMARK_NODES = {
    **{f"thumb_{j}": 1 + i for i, j in enumerate(("cmc", "mcp", "ip", "tip"))},
    **{
        f"{finger}_{joint}": 6 + 5 * f + i
        for f, finger in enumerate(("index_finger", "middle_finger", "ring_finger", "pinky"))
        for i, joint in enumerate(("mcp", "pip", "dip", "tip"))
    },
}
_MCP_NODES = (6, 11, 16, 21)  # index, middle, ring, pinky
_INDEX_MCP, _RING_MCP, _ROOT_NODE = 6, 16, 0
_EPS = 1e-8


def palm_frame(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Palm rotations (N, 3, 3; columns are palm axes in the root frame) of root-relative positions (N, 25, 3).

    x runs from the wrist to the mean of the four knuckles; y is the knuckle-plane normal (smallest singular
    vector), signed to agree with index x ring; z = x x y, then re-orthonormalised. Returns the rotations and a
    mask of non-degenerate rows.
    """
    mcp = positions[:, list(_MCP_NODES)]
    finite = np.all(np.isfinite(mcp), axis=(1, 2)) & np.all(
        np.isfinite(positions[:, [_INDEX_MCP, _RING_MCP]]), (1, 2)
    )
    mcp = np.nan_to_num(mcp)
    x = mcp.mean(axis=1)
    x_norm = np.linalg.norm(x, axis=1)
    x = x / np.maximum(x_norm, _EPS)[:, None]
    normal = np.linalg.svd(mcp, full_matrices=False)[2][:, -1]
    normal = normal / (np.linalg.norm(normal, axis=1, keepdims=True) + _EPS)
    reference = np.cross(np.nan_to_num(positions[:, _INDEX_MCP]), np.nan_to_num(positions[:, _RING_MCP]))
    ref_norm = np.linalg.norm(reference, axis=1)
    sign = np.where(np.sum(normal * reference, axis=1) < 0, -1.0, 1.0)
    normal = normal * sign[:, None]
    z = np.cross(x, normal)
    z = z / (np.linalg.norm(z, axis=1, keepdims=True) + _EPS)
    rotation = np.stack([x, normal, z], axis=2)
    u, _, vt = np.linalg.svd(rotation)
    good = finite & (x_norm > _EPS) & (ref_norm > _EPS)
    return u @ vt, good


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

    def joined(self, offset_rows: int, terminal: str = "hold") -> Targets:
        """These targets re-indexed so that row ``i`` is the target for a command row ``i`` at ``i + offset_rows``.

        Rows past the last target repeat it with ``terminal="hold"``, or are marked invalid with ``"invalid"``.
        """
        if terminal not in ("hold", "invalid"):
            raise ValueError(f"unknown terminal rule {terminal!r}")
        if offset_rows == 0:
            return self
        n = self.times.shape[0]
        source = np.arange(n) + offset_rows
        beyond = (source < 0) | (source >= n)
        source = np.clip(source, 0, n - 1)

        def pick(array: np.ndarray) -> np.ndarray:
            return array[source]

        def pick_valid(array: np.ndarray) -> np.ndarray:
            out = array[source]
            return out & ~beyond if terminal == "invalid" else out

        return Targets(
            self.times,
            pick(self.head_relative),
            {s: pick(v) for s, v in self.wrist.items()},
            {s: pick(v) for s, v in self.landmarks.items()},
            self.landmark_names,
            {s: pick_valid(v) for s, v in self.valid.items()},
            {s: pick_valid(v) for s, v in self.hand_valid.items()},
            {s: [v[i] for i in source] for s, v in self.reasons.items()},
        )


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


def _gravity_alignment(take: Take, robot: RobotProfile) -> np.ndarray:
    """Rotation (3, 3) turning measured gravity, in the base frame, onto base +Z.

    World +Z (up) is carried into the base through the first headset pose and the camera calibration.
    """
    head0 = openxr_to_flu(take.head[:1])[0]
    up = (
        robot.base_from_camera[:3, :3]
        @ invert(take.t_headset_camera)[:3, :3]
        @ head0[:3, :3].T
        @ np.array([0, 0, 1.0])
    )
    up = up / np.linalg.norm(up)
    axis = np.cross(up, [0.0, 0.0, 1.0])
    sin, cos = np.linalg.norm(axis), up[2]
    if sin < 1e-12:
        return np.eye(3) if cos > 0 else np.diag([1.0, -1.0, -1.0])
    k = axis / sin
    skew = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + sin * skew + (1 - cos) * skew @ skew


def compute_targets(take: Take, robot: RobotProfile) -> Targets:
    """Wrist targets (N, 4, 4, metres, robot base) and palm-local landmarks (N, L, 3) for each side."""
    head = openxr_to_flu(take.head)
    head0_inv = invert(head[0])
    camera_chain = robot.base_from_camera @ invert(take.t_headset_camera) @ head0_inv
    raw = {}
    for side in SIDES:
        if take.controller_from_wrist is not None:
            wrist_in_controller = take.controller_from_wrist[side]
        else:
            offset = np.eye(4)
            offset[:3, :3], offset[:3, 3] = take.wrist_rotation[side], take.wrist_translation[side]
            wrist_in_controller = invert(offset)
        raw[side] = camera_chain @ (openxr_to_flu(take.controller[side]) @ wrist_in_controller)
    finite = {s: np.all(np.isfinite(raw[s]), axis=(1, 2)) for s in SIDES}
    # Gravity correction turns the whole episode about the centroid of both wrists' valid positions.
    points = np.concatenate([raw[s][finite[s] & take.tracked[s], :3, 3] for s in SIDES])
    centroid = points.mean(axis=0) if len(points) else np.zeros(3)
    about_centroid = np.eye(4)
    if robot.align_gravity:
        about_centroid[:3, :3] = _gravity_alignment(take, robot)
        about_centroid[:3, 3] = centroid - about_centroid[:3, :3] @ centroid
    wrist, landmarks, valid, hand_valid, reasons = {}, {}, {}, {}, {}
    names = tuple(LANDMARK_NODES)
    nodes = list(LANDMARK_NODES.values())
    for side in SIDES:
        target = np.where(finite[side][:, None, None], about_centroid @ raw[side], raw[side])
        target[:, :3, 3] += np.asarray(robot.base_offset_m)
        wrist[side] = target
        skeleton = take.skeleton[side]
        positions = skeleton[:, :, :3, 3] - skeleton[:, _ROOT_NODE : _ROOT_NODE + 1, :3, 3]
        rotation, frame_ok = palm_frame(positions)
        landmarks[side] = np.einsum("nji,nlj->nli", rotation, positions[:, nodes])
        sentinel = np.all(skeleton[:, _ROOT_NODE] == 0, axis=(1, 2))
        needed = np.all(take.skeleton_valid[side][:, nodes + [_ROOT_NODE]], axis=1)
        hand_valid[side] = frame_ok & needed & ~sentinel & np.all(np.isfinite(landmarks[side]), axis=(1, 2))
        valid[side] = finite[side] & take.tracked[side]
        reasons[side] = ["controller untracked or non-finite"] * len(valid[side])
    return Targets(take.times, pose_9d(head0_inv @ head), wrist, landmarks, names, valid, hand_valid, reasons)
