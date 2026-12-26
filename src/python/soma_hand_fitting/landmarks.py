# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Shared 21-point correspondence, alignment and differentiable landmark cost."""

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import torch.nn.functional as F

# Native SOMA order without the four non-thumb metacarpals.
DEFAULT_JOINT_MAP = [i for i in range(25) if i not in (5, 10, 15, 20)]


def rigid_init_weights(wrist_source):
    """Prefer palm anchors when initializing orientation from articulated points."""
    weights = np.full(21, 0.05)
    weights[[5, 9, 13, 17]] = 1.0
    weights[0] = 1.0 if wrist_source == "landmark" else 0.0
    if wrist_source == "palm":
        # The thumb base gives the nearly collinear MCPs an off-axis anchor.
        weights[1] = 1.0
    return weights


def rotvec_matrix(v):
    """Stable Rodrigues formula with finite derivatives at zero rotation."""
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(
        *v.shape[:-1], 3, 3
    )
    theta = torch.linalg.vector_norm(v, dim=-1)[..., None, None]
    eye = torch.eye(3, dtype=v.dtype, device=v.device).expand_as(skew)
    return (
        eye
        + torch.sinc(theta / torch.pi) * skew
        + 0.5 * torch.sinc(theta / (2 * torch.pi)) ** 2 * (skew @ skew)
    )


def align_points(source, target, weights, estimate_scale=True):
    """Weighted proper similarity alignment, using row-vector point arrays."""
    valid = np.isfinite(source).all(1) & np.isfinite(target).all(1) & (weights > 0)
    if valid.sum() < 3:
        raise ValueError(
            "At least three reliable non-collinear correspondences are required."
        )
    x, y, w = source[valid], target[valid], weights[valid].astype(float)
    w /= w.sum()
    mx, my = (x * w[:, None]).sum(0), (y * w[:, None]).sum(0)
    xc, yc = x - mx, y - my
    if (
        np.linalg.matrix_rank(xc, tol=1e-6) < 2
        or np.linalg.matrix_rank(yc, tol=1e-6) < 2
    ):
        raise ValueError("Degenerate landmark geometry.")
    u, _, vt = np.linalg.svd((xc * w[:, None]).T @ yc)
    fix = np.eye(3)
    fix[-1, -1] = np.linalg.det(vt.T @ u.T)
    R = vt.T @ fix @ u.T
    scale = (
        float(
            ((xc @ R.T) * yc * w[:, None]).sum()
            / max((xc * xc * w[:, None]).sum(), 1e-12)
        )
        if estimate_scale
        else 1.0
    )
    scale = float(np.clip(scale, 0.4, 2.5))
    return R, my - scale * (R @ mx), scale


def matrix_rotvec(R):
    return Rotation.from_matrix(np.asarray(R)).as_rotvec().astype(np.float32)


def landmark_loss(pred, target, confidence, tolerance=0.008, scale=0.02):
    finite = torch.isfinite(target).all(-1)
    safe = torch.nan_to_num(target)
    residual = torch.linalg.vector_norm(pred - safe, dim=-1)
    outside = F.relu(residual - tolerance) / scale
    robust = F.smooth_l1_loss(
        outside, torch.zeros_like(outside), reduction="none", beta=1.0
    )
    weights = confidence * finite
    return (robust * weights).sum(-1) / weights.sum(-1).clamp_min(1e-6)
