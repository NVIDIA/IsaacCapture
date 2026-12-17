# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Offline, motion-adaptive smoothing of SOMA parameters.

Translations are in full-image camera coordinates (meters); ``poses`` are
the exported SOMA wrist/finger rotation matrices, after right-hand mirroring.
Geometry is decoded again with the matching hand layer, without translation,
then projected using the original camera and crop. Vertices are never averaged.

Each contiguous run of finite predictions is independent. The filter needs
timestamps in seconds and both temporal directions. Defaults are experimental;
they are not tuned to a particular motion capture dataset.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

# Same positive-depth threshold as the inference projection contract.
MIN_CAMERA_DEPTH = 1e-4


@dataclass(frozen=True)
class AdaptiveSmoothingConfig:
    """Physical-time widths and noise scales, independent of video frame rate."""

    max_sigma_seconds: float = 2.0 / 30.0
    shape_sigma_seconds: float = 0.2
    translation_speed_mps: float = 0.25
    angular_speed_radps: float = np.pi
    translation_noise_floor_m: float = 0.0015
    angular_noise_floor_rad: float = np.deg2rad(0.5)
    noise_radius_seconds: float = 0.2
    fit_tolerance: float = 1.25
    # A larger interval splits a track, even if both endpoints have predictions.
    max_gap_seconds: float = 0.15

    def __post_init__(self):
        for name, value in vars(self).items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive, got {value}")


def validate_frame_times(frame_times, count):
    times = np.asarray(frame_times, dtype=np.float64)
    if times.shape != (count,) or not np.isfinite(times).all():
        raise ValueError("frame_times must contain one finite timestamp per image")
    if count > 1 and np.any(np.diff(times) <= 0):
        raise ValueError("frame_times must be strictly increasing (seconds)")
    return times


def _motion_sigma(edge_speed, times, reference_speed, max_sigma):
    """Use speed magnitudes on both sides, so a reversal cannot cancel speed.

    A short centered average anticipates nearby motion. Taking the maximum of
    that estimate and the two incident edges responds immediately to a burst
    or reversal. This is deliberately conservative: isolated prediction
    outliers can also open the gate; no confidence score is invented here.
    """
    speed = np.zeros((len(times), *edge_speed.shape[1:]), dtype=np.float64)
    speed[:-1] = np.maximum(speed[:-1], edge_speed)
    speed[1:] = np.maximum(speed[1:], edge_speed)
    # Look ahead/behind a short physical-time interval to protect motion onset
    # and the exact turning point; this is independent for each joint.
    guarded = speed.copy()
    for i, time in enumerate(times):
        lo = np.searchsorted(times, time - max_sigma / 2, side="left")
        hi = np.searchsorted(times, time + max_sigma / 2, side="right")
        guarded[i] = np.maximum(speed[i], speed[lo:hi].mean(axis=0))
    return max_sigma / (1.0 + (guarded / reference_speed) ** 2)


def _neighbors(times, index, sigma):
    # Widths below one sample naturally become an identity operation. Avoid
    # forcing a minimum number of neighboring frames during fast motion.
    radius = 3.0 * float(np.max(sigma))
    lo = np.searchsorted(times, times[index] - radius, side="left")
    hi = np.searchsorted(times, times[index] + radius, side="right")
    delta = times[lo:hi] - times[index]
    return lo, hi, delta


def _short_translation(values, times, config):
    """Centered Gaussian with a width driven by camera-space linear speed."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return values.copy()
    speed = np.linalg.norm(np.diff(values, axis=0), axis=-1) / np.diff(times)
    sigma = _motion_sigma(
        speed, times, config.translation_speed_mps, config.max_sigma_seconds
    )
    out = values.copy()
    for i in range(len(times)):
        lo, hi, delta = _neighbors(times, i, sigma[i])
        weights = np.exp(-0.5 * (delta / max(sigma[i], 1e-12)) ** 2)
        out[i] = weights @ values[lo:hi] / weights.sum()
    return out


def _short_rotations(values, times, config):
    """Filter each joint in its current rotation's tangent space.

    R_out = R_t Exp(sum_i w_i Log(R_t.T R_i) / sum_i w_i).
    This is a local SO(3) mean, not an element-wise matrix/Euler average. The
    principal relative rotations handle quaternion sign and +/-180 degree
    wraparound. Fast motion narrows support before computing the mean.
    """
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return values.copy()
    relative = np.swapaxes(values[:-1], -1, -2) @ values[1:]
    angles = Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude()
    speed = angles.reshape(len(times) - 1, -1) / np.diff(times)[:, None]
    sigma = _motion_sigma(
        speed, times, config.angular_speed_radps, config.max_sigma_seconds
    )
    out = values.copy()
    for i in range(len(times)):
        lo, hi, delta = _neighbors(times, i, sigma[i])
        weights = np.exp(-0.5 * (delta[:, None] / np.maximum(sigma[i], 1e-12)) ** 2)
        weights[np.abs(delta[:, None]) > 3 * sigma[i]] = 0
        relative = np.swapaxes(values[i], -1, -2)[None] @ values[lo:hi]
        vectors = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec()
        vectors = vectors.reshape(hi - lo, values.shape[1], 3)
        mean = (weights[..., None] * vectors).sum(axis=0) / weights.sum(axis=0)[:, None]
        out[i] = values[i] @ Rotation.from_rotvec(mean).as_matrix()
    return out


def _local_noise(values, times, floor, radius, rotations):
    """Estimate vector RMS noise from normalized fifth divided differences.

    Six samples cancel polynomials through degree four, so a small, quick
    curved trajectory contributes much less than it would to a speed-based
    noise estimate. Normalizing the coefficients gives unit noise gain even
    with unequal frame intervals. Rotation differences use a local SO(3)
    tangent space; absolute axis-angle wraparound never enters the estimate.
    """
    indices = np.arange(len(times) - 5)[:, None] + np.arange(6)
    sample_times = times[indices]
    delta = sample_times[:, :, None] - sample_times[:, None, :]
    delta[:, np.arange(6), np.arange(6)] = 1
    coefficients = 1 / np.prod(delta, axis=-1)
    coefficients /= np.linalg.norm(coefficients, axis=-1, keepdims=True)
    blocks = values[indices]
    if rotations:
        relative = values[:-5, None].swapaxes(-1, -2) @ blocks
        blocks = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec()
        blocks = blocks.reshape(len(indices), 6, values.shape[1], 3)
    residual = np.linalg.norm(np.einsum("nk,nkjd->njd", coefficients, blocks), axis=-1)
    centers = sample_times.mean(axis=-1)
    noise = np.empty((len(times), values.shape[1]))
    for i, time in enumerate(times):
        lo = np.searchsorted(centers, time - radius)
        hi = np.searchsorted(centers, time + radius, side="right")
        # Eight residuals are the minimum for this robust local estimate.
        if hi - lo < 8:
            lo = max(0, min(len(centers) - 8, (lo + hi) // 2 - 4))
            hi = lo + 8
        # Median/RMS ratio of an isotropic 3D Gaussian vector is about .888.
        noise[i] = np.maximum(floor, np.median(residual[lo:hi], axis=0) / 0.888)
    return noise


def _quadratic_fit(values, delta, sigma, noise, robust=False, valid=None):
    """Fit an independent vector trajectory per joint, evaluated at time zero."""
    delta = delta[:, None] if delta.ndim == 1 else delta
    u = delta / np.asarray(sigma)
    design = np.stack((np.ones_like(u), u, u * u), axis=-1)
    weights = np.exp(-0.5 * u * u)
    weights[np.abs(u) > 3.5] = 0
    if valid is not None:
        weights[~valid] = 0

    def fit(current_weights):
        weighted_design = (design * current_weights[..., None]).transpose(1, 2, 0)
        gram = weighted_design @ design.transpose(1, 0, 2)
        rhs = weighted_design @ values.transpose(1, 0, 2)
        # Sub-frame support can have almost no information about derivatives.
        # Regularize only those terms; do not bias the estimated position.
        gram[:, 1, 1] += 1e-12
        gram[:, 2, 2] += 1e-12
        return np.linalg.solve(gram, rhs)

    estimate = fit(weights)
    residual = np.linalg.norm(
        values - (design.transpose(1, 0, 2) @ estimate).transpose(1, 0, 2), axis=-1
    )
    score = np.sqrt(
        (weights * np.minimum(residual, 3 * noise) ** 2).sum(axis=0)
        / weights.sum(axis=0)
    )
    if robust:
        for _ in range(2):
            influence = np.minimum(1, 2.5 * noise / np.maximum(residual, 1e-12))
            estimate = fit(weights * influence)
            residual = np.linalg.norm(
                values - (design.transpose(1, 0, 2) @ estimate).transpose(1, 0, 2),
                axis=-1,
            )
    return estimate[:, 0], score


def _smooth_local_motion(values, times, config, noise_floor, rotations=False):
    """Fit the same independent local trajectories in bounded frame batches.

    Only execution is batched: every frame keeps its original timestamps,
    symmetric support, noise estimate, width selection and robust fit. Padded
    window entries have zero weight and never contribute to the fit.
    """
    noise = _local_noise(
        values, times, noise_floor, config.noise_radius_seconds, rotations
    )
    widths = config.max_sigma_seconds * np.array([1.0, 0.7, 0.45, 0.275])
    out = values.copy()
    centers = np.arange(1, len(times) - 1)
    max_sigma = np.minimum(
        config.max_sigma_seconds,
        np.minimum(times[centers] - times[0], times[-1] - times[centers]) / 3.5,
    )
    lo = np.searchsorted(times, times[centers] - 3.5 * max_sigma)
    hi = np.searchsorted(times, times[centers] + 3.5 * max_sigma, side="right")
    usable = hi - lo >= 3
    centers, max_sigma, lo, hi = (a[usable] for a in (centers, max_sigma, lo, hi))
    if not len(centers):
        return out
    joints = values.shape[1]
    # Bound the temporary rotation windows, including high-rate inputs. This
    # does not split temporal support: each batch still reads the full track.
    batch_size = max(1, min(256, 65536 // (int(np.max(hi - lo)) * joints)))
    for start in range(0, len(centers), batch_size):
        stop = start + batch_size
        indices = centers[start:stop]
        local_widths = np.minimum(widths[None], max_sigma[start:stop, None])
        counts = hi[start:stop] - lo[start:stop]
        offsets = np.arange(int(counts.max()))
        valid = offsets[None] < counts[:, None]
        window_ids = lo[start:stop, None] + offsets[None]
        # Substitute the center for padding so all intermediate values stay
        # finite, even when a window ends at the last frame of the track.
        window_ids = np.where(valid, window_ids, indices[:, None])
        delta = times[window_ids] - times[indices, None]
        window = values[window_ids]
        if rotations:
            relative = values[indices, None].swapaxes(-1, -2) @ window
            window = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec()
            window = window.reshape(len(indices), len(offsets), joints, 3)

        # Flatten frame/joint pairs into independent trajectories. The existing
        # solver then handles many frames in one NumPy call.
        window = window.transpose(1, 0, 2, 3).reshape(len(offsets), -1, 3)
        delta = np.repeat(delta.T, joints, axis=1)
        valid = np.repeat(valid.T, joints, axis=1)
        local_noise = noise[indices].reshape(-1)
        candidate_widths = np.repeat(local_widths, joints, axis=0)
        chosen = np.zeros((len(indices) * joints, 3))
        pending = np.arange(len(chosen))
        previous_score = None
        previous_width = None
        for candidate in range(len(widths)):
            width = candidate_widths[pending, candidate]
            sigma = width.copy()
            _, score = _quadratic_fit(
                window[:, pending],
                delta[:, pending],
                sigma,
                local_noise[pending],
                valid=valid[:, pending],
            )
            accepted = (score <= config.fit_tolerance * local_noise[pending]) | (
                width == candidate_widths[pending, -1]
            )
            if accepted.any():
                if previous_score is not None:
                    fraction = np.clip(
                        (config.fit_tolerance * local_noise[pending] - score)
                        / np.maximum(previous_score - score, 1e-12),
                        0,
                        1,
                    )
                    sigma *= (previous_width / width) ** fraction
                selected = pending[accepted]
                estimate, _ = _quadratic_fit(
                    window[:, selected],
                    delta[:, selected],
                    sigma[accepted],
                    local_noise[selected],
                    robust=True,
                    valid=valid[:, selected],
                )
                chosen[selected] = estimate
            pending = pending[~accepted]
            if not len(pending):
                break
            previous_score, previous_width = score[~accepted], width[~accepted]
        chosen = chosen.reshape(len(indices), joints, 3)
        out[indices] = (
            values[indices]
            @ Rotation.from_rotvec(chosen.reshape(-1, 3))
            .as_matrix()
            .reshape(len(indices), joints, 3, 3)
            if rotations
            else chosen
        )
    return out


def smooth_translation(values, times, config):
    """Robust local trajectory smoothing in camera coordinates (meters)."""
    values = np.asarray(values, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    # Six-point noise differences need at least eight observations. Short
    # tracks retain the original speed-adaptive Gaussian as a fallback.
    if len(values) < 13:
        return _short_translation(values, times, config)
    return _smooth_local_motion(
        values[:, None], times, config, config.translation_noise_floor_m
    )[:, 0]


def smooth_rotations(values, times, config):
    """Fit each joint's motion in SO(3), including small, rapid articulation."""
    values = np.asarray(values, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    if not len(values):
        return values.copy()
    # BF16 inference can leave matrices slightly non-orthogonal. Project to
    # SO(3) before taking relative logs and before reconstructing geometry.
    values = (
        Rotation.from_matrix(values.reshape(-1, 3, 3)).as_matrix().reshape(values.shape)
    )
    if len(values) < 13:
        return _short_rotations(values, times, config)
    return _smooth_local_motion(
        values, times, config, config.angular_noise_floor_rad, rotations=True
    )


def _smooth_shape(values, times, sigma):
    """Vectorized Gaussian smoothing over physical time using padded (T, W) windows."""
    values = np.asarray(values, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    n = len(times)
    if n == 0:
        return values.copy()
    radius = 3.0 * float(np.max(sigma))
    lo = np.searchsorted(times, times - radius, side="left")
    hi = np.searchsorted(times, times + radius, side="right")
    counts = hi - lo
    orig_shape = values.shape
    flat_values = values.reshape(n, -1)
    dim = flat_values.shape[1]
    out = np.empty_like(flat_values)
    max_w = int(counts.max())
    # Bound temporary (chunk, W, D) allocation for very long high-FPS clips.
    chunk_size = max(1, min(n, 4_000_000 // max(1, max_w * dim)))
    for start in range(0, n, chunk_size):
        stop = min(n, start + chunk_size)
        c_lo = lo[start:stop]
        c_counts = counts[start:stop]
        c_max_w = int(c_counts.max())
        offsets = np.arange(c_max_w)
        valid = offsets[None, :] < c_counts[:, None]
        self_idx = np.arange(start, stop)[:, None]
        window_ids = np.where(valid, c_lo[:, None] + offsets[None, :], self_idx)
        delta = times[window_ids] - times[start:stop, None]
        weights = np.where(valid, np.exp(-0.5 * (delta / sigma) ** 2), 0.0)
        weights /= weights.sum(axis=1, keepdims=True)
        out[start:stop] = np.einsum("tw,twd->td", weights, flat_values[window_ids])
    return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Torch FP64 smoothing path (dispatched on CUDA; CPU-testable directly)
# ---------------------------------------------------------------------------


def _torch_project_so3(mats):
    """Project (..., 3, 3) float64 matrices to SO(3) via Newton-Schulz + SVD fallback."""
    import torch

    if mats.numel() == 0:
        return mats.clone()
    orig_shape = mats.shape
    x = mats.reshape(-1, 3, 3)
    eye = torch.eye(3, dtype=x.dtype, device=x.device)
    three_eye = 3.0 * eye
    # Newton-Schulz converges to the nearest rotation without singular-value sign
    # flips only when all singular values lie in (0, sqrt(3)). Bounding
    # ||x^T x - I||_F < 0.8 (||.||_F^2 < 0.64) guarantees every singular value
    # is in (0.447, 1.342); inputs outside this ball route directly to exact SVD.
    pre_diff = torch.bmm(x.transpose(-1, -2), x) - eye
    pre_frob_sq = (pre_diff * pre_diff).sum(dim=(-2, -1))
    out_of_domain = ~torch.isfinite(pre_frob_sq) | (pre_frob_sq >= 0.64)
    y = x
    for _ in range(6):
        y = 0.5 * torch.bmm(y, three_eye - torch.bmm(y.transpose(-1, -2), y))
    err = (torch.bmm(y.transpose(-1, -2), y) - eye).abs().amax(dim=(-2, -1))
    det = torch.linalg.det(y)
    bad = (
        out_of_domain
        | ~torch.isfinite(err)
        | (err > 1e-12)
        | ~torch.isfinite(det)
        | (det < 0.5)
    )
    if bad.any():
        u, _, vh = torch.linalg.svd(x[bad])
        r_bad = torch.bmm(u, vh)
        neg = torch.linalg.det(r_bad) < 0.0
        if neg.any():
            u = u.clone()
            u[neg, :, -1] *= -1.0
            r_bad = torch.bmm(u, vh)
        y = y.clone()
        y[bad] = r_bad
    return y.reshape(orig_shape)


def _torch_rotmat_to_rotvec(rotmats):
    """Convert SO(3) (..., 3, 3) float64 matrices to rotation vectors via Shepperd's method."""
    import torch

    r00 = rotmats[..., 0, 0]
    r01 = rotmats[..., 0, 1]
    r02 = rotmats[..., 0, 2]
    r10 = rotmats[..., 1, 0]
    r11 = rotmats[..., 1, 1]
    r12 = rotmats[..., 1, 2]
    r20 = rotmats[..., 2, 0]
    r21 = rotmats[..., 2, 1]
    r22 = rotmats[..., 2, 2]

    d0 = 1.0 + r00 + r11 + r22
    d1 = 1.0 + r00 - r11 - r22
    d2 = 1.0 - r00 + r11 - r22
    d3 = 1.0 - r00 - r11 + r22

    s0 = torch.sqrt(d0.clamp(min=1e-30))
    s1 = torch.sqrt(d1.clamp(min=1e-30))
    s2 = torch.sqrt(d2.clamp(min=1e-30))
    s3 = torch.sqrt(d3.clamp(min=1e-30))

    q0 = 0.5 * torch.stack(
        (s0, (r21 - r12) / s0, (r02 - r20) / s0, (r10 - r01) / s0), dim=-1
    )
    q1 = 0.5 * torch.stack(
        ((r21 - r12) / s1, s1, (r01 + r10) / s1, (r02 + r20) / s1), dim=-1
    )
    q2 = 0.5 * torch.stack(
        ((r02 - r20) / s2, (r01 + r10) / s2, s2, (r12 + r21) / s2), dim=-1
    )
    q3 = 0.5 * torch.stack(
        ((r10 - r01) / s3, (r02 + r20) / s3, (r12 + r21) / s3, s3), dim=-1
    )

    c0 = (d0 >= d1) & (d0 >= d2) & (d0 >= d3)
    c1 = (~c0) & (d1 >= d2) & (d1 >= d3)
    c2 = (~c0) & (~c1) & (d2 >= d3)
    q = torch.where(
        c0.unsqueeze(-1),
        q0,
        torch.where(
            c1.unsqueeze(-1),
            q1,
            torch.where(c2.unsqueeze(-1), q2, q3),
        ),
    )
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp(min=1e-30)
    # Canonicalize w >= 0 so rotation angle lies in [0, pi].
    q = torch.where(q[..., :1] < 0.0, -q, q)

    w = q[..., 0]
    v = q[..., 1:]
    v_norm = torch.linalg.norm(v, dim=-1)
    angle = 2.0 * torch.atan2(v_norm, w)
    scale = torch.where(
        v_norm > 1e-7,
        angle / v_norm.clamp(min=1e-30),
        2.0 * (1.0 + (v_norm * v_norm) / 6.0),
    )
    return v * scale.unsqueeze(-1)


def _torch_rotvec_to_rotmat(rotvec):
    """Convert (..., 3) float64 rotation vectors to SO(3) matrices via quaternion exp."""
    import torch

    theta = torch.linalg.norm(rotvec, dim=-1, keepdim=True)
    half = 0.5 * theta
    w = torch.cos(half)[..., 0]
    sinc_half = torch.where(
        theta > 1e-7,
        torch.sin(half) / theta.clamp(min=1e-30),
        0.5 - (theta * theta) / 48.0,
    )
    v = rotvec * sinc_half
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    row0 = torch.stack(
        (1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)), dim=-1
    )
    row1 = torch.stack(
        (2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)), dim=-1
    )
    row2 = torch.stack(
        (2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)), dim=-1
    )
    return torch.stack((row0, row1, row2), dim=-2)


def _torch_local_noise(values_t, times_np, floor, radius, rotations, device):
    """FP64 Torch equivalent of ``_local_noise`` using CPU searchsorted and exact sort median."""
    import torch

    n_times = len(times_np)
    n_res = n_times - 5
    indices_np = np.arange(n_res)[:, None] + np.arange(6)
    sample_times = times_np[indices_np]
    delta = sample_times[:, :, None] - sample_times[:, None, :]
    delta[:, np.arange(6), np.arange(6)] = 1.0
    coefficients_np = 1.0 / np.prod(delta, axis=-1)
    coefficients_np /= np.linalg.norm(coefficients_np, axis=-1, keepdims=True)
    centers = sample_times.mean(axis=-1)

    # Window indices computed on CPU in NumPy FP64 to avoid GPU FMA boundary drift.
    lo = np.searchsorted(centers, times_np - radius, side="left")
    hi = np.searchsorted(centers, times_np + radius, side="right")
    short = (hi - lo) < 8
    lo_adj = np.maximum(0, np.minimum(n_res - 8, (lo + hi) // 2 - 4))
    lo = np.where(short, lo_adj, lo)
    hi = np.where(short, lo + 8, hi)
    counts = hi - lo

    indices_t = torch.as_tensor(indices_np, dtype=torch.long, device=device)
    coeff_t = torch.as_tensor(coefficients_np, dtype=torch.float64, device=device)
    blocks = values_t[indices_t]
    if rotations:
        relative = values_t[:-5, None].transpose(-1, -2) @ blocks
        blocks = _torch_rotmat_to_rotvec(relative)
    residual = torch.linalg.norm(
        torch.einsum("nk,nkjd->njd", coeff_t, blocks), dim=-1
    )  # (N_res, J)

    joints = values_t.shape[1]
    max_w = int(counts.max())
    noise = torch.empty((n_times, joints), dtype=torch.float64, device=device)
    chunk_size = max(1, min(n_times, 2_000_000 // max(1, max_w * joints)))
    for start in range(0, n_times, chunk_size):
        stop = min(n_times, start + chunk_size)
        c_lo = lo[start:stop]
        c_counts = counts[start:stop]
        c_max_w = int(c_counts.max())
        offsets = np.arange(c_max_w)
        valid_np = offsets[None, :] < c_counts[:, None]
        win_idx_np = np.where(valid_np, c_lo[:, None] + offsets[None, :], 0)
        win_idx_t = torch.as_tensor(win_idx_np, dtype=torch.long, device=device)
        valid_t = torch.as_tensor(valid_np, dtype=torch.bool, device=device)
        win_res = residual[win_idx_t].masked_fill(~valid_t.unsqueeze(-1), float("inf"))
        sorted_res, _ = torch.sort(win_res, dim=1)
        row_idx = torch.arange(stop - start, device=device)
        mid_lo = torch.as_tensor((c_counts - 1) // 2, dtype=torch.long, device=device)
        mid_hi = torch.as_tensor(c_counts // 2, dtype=torch.long, device=device)
        med = 0.5 * (sorted_res[row_idx, mid_lo] + sorted_res[row_idx, mid_hi])
        noise[start:stop] = torch.clamp(med / 0.888, min=float(floor))
    return noise


def _torch_quadratic_fit(values, delta, sigma, noise, robust=False, valid=None):
    """Batched FP64 Torch equivalent of ``_quadratic_fit`` via 3x3 ``torch.linalg.solve``."""
    import torch

    if delta.ndim == 1:
        delta = delta[:, None]
    u = delta / sigma[None, :]
    design = torch.stack((torch.ones_like(u), u, u * u), dim=-1)  # (W, N, 3)
    weights = torch.exp(-0.5 * u * u)
    weights = weights.masked_fill(u.abs() > 3.5, 0.0)
    if valid is not None:
        weights = weights.masked_fill(~valid, 0.0)

    design_t = design.transpose(0, 1)  # (N, W, 3)
    values_t = values.transpose(0, 1)  # (N, W, 3)
    reg_mat = torch.diag(
        torch.tensor([0.0, 1e-12, 1e-12], dtype=values.dtype, device=values.device)
    )

    def fit(current_weights):
        weighted_design = (design * current_weights.unsqueeze(-1)).permute(1, 2, 0)
        gram = torch.bmm(weighted_design, design_t) + reg_mat
        rhs = torch.bmm(weighted_design, values_t)
        return torch.linalg.solve(gram, rhs)

    estimate = fit(weights)
    fitted = torch.bmm(design_t, estimate).transpose(0, 1)
    residual = torch.linalg.norm(values - fitted, dim=-1)
    clamped_res = torch.minimum(residual, 3.0 * noise[None, :])
    score = torch.sqrt(
        (weights * clamped_res * clamped_res).sum(dim=0) / weights.sum(dim=0)
    )
    if robust:
        for iter_idx in range(2):
            influence = torch.clamp(
                2.5 * noise[None, :] / residual.clamp(min=1e-12),
                max=1.0,
            )
            estimate = fit(weights * influence)
            if iter_idx == 0:
                fitted = torch.bmm(design_t, estimate).transpose(0, 1)
                residual = torch.linalg.norm(values - fitted, dim=-1)
    return estimate[:, 0], score


def _torch_smooth_local_motion(
    values_t, times_np, config, noise_floor, device, rotations=False
):
    """FP64 Torch equivalent of ``_smooth_local_motion`` with CPU searchsorted windows."""
    import torch

    noise = _torch_local_noise(
        values_t, times_np, noise_floor, config.noise_radius_seconds, rotations, device
    )
    widths = config.max_sigma_seconds * np.array([1.0, 0.7, 0.45, 0.275])
    out_t = values_t.clone()
    centers = np.arange(1, len(times_np) - 1)
    max_sigma = np.minimum(
        config.max_sigma_seconds,
        np.minimum(times_np[centers] - times_np[0], times_np[-1] - times_np[centers])
        / 3.5,
    )
    lo = np.searchsorted(times_np, times_np[centers] - 3.5 * max_sigma)
    hi = np.searchsorted(times_np, times_np[centers] + 3.5 * max_sigma, side="right")
    usable = hi - lo >= 3
    centers, max_sigma, lo, hi = (a[usable] for a in (centers, max_sigma, lo, hi))
    if not len(centers):
        return out_t.cpu().numpy()

    joints = values_t.shape[1]
    batch_size = max(1, min(1024, 262144 // (int(np.max(hi - lo)) * joints)))
    for start in range(0, len(centers), batch_size):
        stop = start + batch_size
        indices = centers[start:stop]
        local_widths = np.minimum(widths[None], max_sigma[start:stop, None])
        counts = hi[start:stop] - lo[start:stop]
        offsets = np.arange(int(counts.max()))
        valid_np = offsets[None] < counts[:, None]
        window_ids_np = lo[start:stop, None] + offsets[None]
        window_ids_np = np.where(valid_np, window_ids_np, indices[:, None])
        delta_np = times_np[window_ids_np] - times_np[indices, None]

        indices_t = torch.as_tensor(indices, dtype=torch.long, device=device)
        window_ids_t = torch.as_tensor(window_ids_np, dtype=torch.long, device=device)
        delta_t = torch.as_tensor(delta_np, dtype=torch.float64, device=device)
        valid_t = torch.as_tensor(valid_np, dtype=torch.bool, device=device)
        local_widths_t = torch.as_tensor(
            local_widths, dtype=torch.float64, device=device
        )

        window = values_t[window_ids_t]
        if rotations:
            relative = values_t[indices_t, None].transpose(-1, -2) @ window
            window = _torch_rotmat_to_rotvec(relative)

        num_offsets = len(offsets)
        window = window.permute(1, 0, 2, 3).reshape(num_offsets, -1, 3)
        delta_rep = delta_t.T.repeat_interleave(joints, dim=1)
        valid_rep = valid_t.T.repeat_interleave(joints, dim=1)
        local_noise = noise[indices_t].reshape(-1)
        candidate_widths = local_widths_t.repeat_interleave(joints, dim=0)

        num_traj = len(indices) * joints
        chosen = torch.zeros((num_traj, 3), dtype=torch.float64, device=device)
        pending = torch.arange(num_traj, device=device)
        previous_score = None
        previous_width = None
        for candidate in range(len(widths)):
            width = candidate_widths[pending, candidate]
            sigma = width.clone()
            _, score = _torch_quadratic_fit(
                window[:, pending],
                delta_rep[:, pending],
                sigma,
                local_noise[pending],
                valid=valid_rep[:, pending],
            )
            accepted = (score <= config.fit_tolerance * local_noise[pending]) | (
                width == candidate_widths[pending, -1]
            )
            if accepted.any():
                if previous_score is not None:
                    fraction = torch.clamp(
                        (config.fit_tolerance * local_noise[pending] - score)
                        / torch.clamp(previous_score - score, min=1e-12),
                        0.0,
                        1.0,
                    )
                    sigma = sigma * (previous_width / width) ** fraction
                selected = pending[accepted]
                estimate, _ = _torch_quadratic_fit(
                    window[:, selected],
                    delta_rep[:, selected],
                    sigma[accepted],
                    local_noise[selected],
                    robust=True,
                    valid=valid_rep[:, selected],
                )
                chosen[selected] = estimate
            pending = pending[~accepted]
            if pending.numel() == 0:
                break
            previous_score, previous_width = score[~accepted], width[~accepted]

        chosen = chosen.reshape(len(indices), joints, 3)
        if rotations:
            out_t[indices_t] = values_t[indices_t] @ _torch_rotvec_to_rotmat(chosen)
        else:
            out_t[indices_t] = chosen
    return out_t.cpu().numpy()


def _smooth_translation_torch(values, times, config, device):
    """FP64 Torch translation smoother; delegates short tracks (< 13) to CPU."""
    import torch

    values = np.asarray(values, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    if len(values) < 13:
        return _short_translation(values, times, config)
    values_t = torch.as_tensor(values[:, None], dtype=torch.float64, device=device)
    return _torch_smooth_local_motion(
        values_t, times, config, config.translation_noise_floor_m, device
    )[:, 0]


def _smooth_rotations_torch(values, times, config, device):
    """FP64 Torch SO(3) rotation smoother; delegates short tracks (< 13) to CPU."""
    import torch

    values = np.asarray(values, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    if not len(values):
        return values.copy()
    if len(values) < 13:
        return smooth_rotations(values, times, config)
    values_t = torch.as_tensor(values, dtype=torch.float64, device=device)
    values_t = _torch_project_so3(values_t)
    return _torch_smooth_local_motion(
        values_t,
        times,
        config,
        config.angular_noise_floor_rad,
        device,
        rotations=True,
    )


def _valid_geometry_parameters(result):
    """True when SOMA geometry decode inputs are finite (even if transl is NaN)."""
    if result is None:
        return False
    for key in ("poses", "identity_coeffs", "global_scale"):
        if result.get(key) is None or not np.isfinite(result[key]).all():
            return False
    scales = result.get("scale_params")
    return scales is None or np.isfinite(scales).all()


def _valid_parameters(result):
    if result is None:
        return False
    for key in ("poses", "transl", "identity_coeffs", "global_scale"):
        if result.get(key) is None or not np.isfinite(result[key]).all():
            return False
    scales = result.get("scale_params")
    return scales is None or np.isfinite(scales).all()


def _segments(hand_results, image_ids, times, config):
    segment = []
    for index, image_id in enumerate(image_ids):
        result = hand_results.get(image_id)
        valid = _valid_parameters(result)
        if segment:
            previous = hand_results[image_ids[segment[-1]]]
            same_schema = valid and all(
                np.shape(result.get(key)) == np.shape(previous.get(key))
                and (result.get(key) is None) == (previous.get(key) is None)
                for key in ("poses", "identity_coeffs", "scale_params")
            )
            if (
                not same_schema
                or times[index] - times[segment[-1]] > config.max_gap_seconds
            ):
                yield segment
                segment = []
        if valid:
            segment.append(index)
    if segment:
        yield segment


def _filter_parameters(records, segment_times, config, device=None):
    """Shared parameter update for full-geometry and parameters-only output."""
    use_cuda = False
    if device is not None:
        import torch

        use_cuda = torch.device(device).type == "cuda"
    if use_cuda:
        filtered = {
            "transl": _smooth_translation_torch(
                np.stack([r["transl"] for r in records]),
                segment_times,
                config,
                device,
            ),
            "poses": _smooth_rotations_torch(
                np.stack([r["poses"] for r in records]),
                segment_times,
                config,
                device,
            ),
        }
    else:
        filtered = {
            "transl": smooth_translation(
                np.stack([r["transl"] for r in records]), segment_times, config
            ),
            "poses": smooth_rotations(
                np.stack([r["poses"] for r in records]), segment_times, config
            ),
        }
    for key in ("identity_coeffs", "scale_params", "global_scale"):
        if records[0].get(key) is not None:
            filtered[key] = _smooth_shape(
                np.stack([r[key] for r in records]),
                segment_times,
                config.shape_sigma_seconds,
            )
    for i, result in enumerate(records):
        for key, values in filtered.items():
            result[key] = (
                float(values[i])
                if key == "global_scale"
                else values[i].astype(np.asarray(result[key]).dtype)
            )


def smooth_adaptive_hand_parameters(
    results_per_hand,
    image_ids,
    *,
    frame_times,
    config=None,
):
    """Smooth SOMA parameters in place without decoding joints or vertices.

    Uses exactly the same parameter filter as ``smooth_adaptive_hand_results``.
    The consumer can decode these parameters with the matching SOMA hand model
    to obtain the same smoothed joints. No GPU, model, camera or bbox is needed.
    Pose matrices are in the exported SOMA convention and translation is in
    camera coordinates (meters), as in the full-geometry entry point.

    Removes any cached ``pred_vertices``, ``pred_keypoints_3d``,
    ``pred_keypoints_2d`` and ``pred_projection_valid`` from every record so raw
    geometry cannot be mistaken for smoothed output. Other metadata is retained.
    Missing/non-finite parameters and timestamp gaps follow the full filter's
    segment rules. This remains an offline, whole-clip filter.
    """
    if config is None:
        config = AdaptiveSmoothingConfig()
    times = validate_frame_times(frame_times, len(image_ids))
    for hand_results in results_per_hand.values():
        for indices in _segments(hand_results, image_ids, times, config):
            records = [hand_results[image_ids[i]] for i in indices]
            _filter_parameters(records, times[indices], config)
        for result in hand_results.values():
            if result is None:
                continue
            for key in (
                "pred_vertices",
                "pred_keypoints_3d",
                "pred_keypoints_2d",
                "pred_projection_valid",
            ):
                result.pop(key, None)
    return results_per_hand


def _project_to_crop_frame(
    joints_3d,
    transl,
    K_fullimg,
    bbox_xys,
    *,
    min_depth: float = MIN_CAMERA_DEPTH,
):
    """Project smoothed joints and normalize into the source bbox frame.

    Projects through a pinhole ``K_fullimg`` or the source fisheye camera, then
    computes ``(pixel - bbox_center) / bbox_size``. Non-finite or non-positive-depth
    points are exposed as NaN together with an explicit validity mask, matching
    the unsmoothed inference path.
    """
    camera_points = (
        np.asarray(joints_3d, dtype=np.float64)
        + np.asarray(
            transl,
            dtype=np.float64,
        )[None, :]
    )
    projection_valid = np.isfinite(camera_points).all(axis=-1) & (
        camera_points[:, 2] > float(min_depth)
    )
    safe_camera_points = np.zeros_like(camera_points)
    safe_camera_points[:, 2] = 1.0
    safe_camera_points[projection_valid] = camera_points[projection_valid]
    if callable(getattr(K_fullimg, "project", None)):
        pixels = np.full((len(camera_points), 2), np.nan, dtype=np.float64)
        if projection_valid.any():
            pixels[projection_valid] = K_fullimg.project(
                camera_points[projection_valid]
            )
    else:
        normalized = safe_camera_points / safe_camera_points[:, 2:3]
        pixels = normalized @ np.asarray(K_fullimg, dtype=np.float64).T
    center = np.asarray(bbox_xys, dtype=np.float64)[:2]
    size = float(bbox_xys[2])
    keypoints_2d = (pixels[:, :2] - center[None, :]) / size
    projection_valid &= np.isfinite(keypoints_2d).all(axis=-1)
    keypoints_2d[~projection_valid] = np.nan
    return keypoints_2d, projection_valid


def _project_batch_to_crop_frame(
    joints_3d,
    transl,
    cameras,
    bboxes_xys,
    *,
    min_depth: float = MIN_CAMERA_DEPTH,
):
    """Vectorized crop-frame projection for a batch of frames.

    Groups camera objects exposing ``.project`` by ``id(camera)`` so distortion
    projection runs once per unique camera, and stacks 3x3 pinhole matrices for
    a single batched projection. Matches :func:`_project_to_crop_frame`
    element-for-element, including invalid/non-finite handling.

    Args:
        joints_3d: Array-like of shape ``(N, J, 3)`` in hand-local meters.
        transl: Array-like of shape ``(N, 3)`` camera translation in meters.
        cameras: Sequence of length ``N`` of camera objects or ``(3, 3)`` Ks.
        bboxes_xys: Array-like of shape ``(N, 3)`` as ``[cx, cy, size]``.
        min_depth: Minimum positive Z depth for a valid projection.

    Returns:
        ``(keypoints_2d, projection_valid)`` with shapes ``(N, J, 2)``
        (float64, NaN where invalid) and ``(N, J)`` (bool).
    """
    joints = np.asarray(joints_3d, dtype=np.float64)
    trans = np.asarray(transl, dtype=np.float64)
    bboxes = np.asarray(bboxes_xys, dtype=np.float64)
    n, num_joints = joints.shape[0], joints.shape[1]
    if n == 0:
        return (
            np.empty((0, num_joints, 2), dtype=np.float64),
            np.empty((0, num_joints), dtype=np.bool_),
        )

    camera_points = joints + trans[:, None, :]
    projection_valid = np.isfinite(camera_points).all(axis=-1) & (
        camera_points[:, :, 2] > float(min_depth)
    )
    pixels = np.full((n, num_joints, 2), np.nan, dtype=np.float64)

    camera_groups: dict[int, tuple[object, list[int]]] = {}
    pinhole_indices: list[int] = []
    for i, cam in enumerate(cameras):
        if callable(getattr(cam, "project", None)):
            cam_id = id(cam)
            if cam_id not in camera_groups:
                camera_groups[cam_id] = (cam, [i])
            else:
                camera_groups[cam_id][1].append(i)
        else:
            pinhole_indices.append(i)

    for cam, idx_list in camera_groups.values():
        idx = np.asarray(idx_list, dtype=np.intp)
        sub_valid = projection_valid[idx]
        if sub_valid.any():
            sub_pts = camera_points[idx]
            sub_pixels = np.full((len(idx), num_joints, 2), np.nan, dtype=np.float64)
            sub_pixels[sub_valid] = cam.project(sub_pts[sub_valid])
            pixels[idx] = sub_pixels

    if pinhole_indices:
        idx = np.asarray(pinhole_indices, dtype=np.intp)
        sub_pts = camera_points[idx]
        sub_valid = projection_valid[idx]
        safe_pts = np.zeros_like(sub_pts)
        safe_pts[:, :, 2] = 1.0
        safe_pts[sub_valid] = sub_pts[sub_valid]
        K_stack = np.stack(
            [np.asarray(cameras[i], dtype=np.float64) for i in pinhole_indices],
            axis=0,
        )
        normalized = safe_pts / safe_pts[:, :, 2:3]
        pixels[idx] = normalized @ K_stack[:, :2, :].swapaxes(-1, -2)

    centers = bboxes[:, None, :2]
    sizes = bboxes[:, None, 2:3]
    with np.errstate(divide="ignore", invalid="ignore"):
        keypoints_2d = (pixels - centers) / sizes
    projection_valid &= np.isfinite(keypoints_2d).all(axis=-1)
    keypoints_2d[~projection_valid] = np.nan
    return keypoints_2d, projection_valid


def _infer_hand_geometry_shapes(soma_hand, hand, sample_record, device):
    """Determine ``(num_verts, num_joints)`` for NaN-filling deferred invalid records."""
    import torch

    num_verts = None
    num_joints = None
    if sample_record.get("poses") is not None:
        num_joints = int(np.asarray(sample_record["poses"]).shape[0])

    layer = getattr(soma_hand, hand, None)
    if layer is not None:
        bind_shape = getattr(layer, "bind_shape", None)
        if bind_shape is not None:
            num_verts = int(bind_shape.shape[0])
        elif getattr(layer, "hand_vert_ids", None) is not None:
            num_verts = len(layer.hand_vert_ids)
        if num_joints is None:
            bind_pose_world = getattr(layer, "bind_pose_world", None)
            if bind_pose_world is not None:
                num_joints = int(bind_pose_world.shape[0])
            elif getattr(layer, "joint_parent_ids", None) is not None:
                num_joints = len(layer.joint_parent_ids)

    if num_verts is None:
        # Fallback for callable stubs that do not expose SOMAHandLayer buffers:
        # probe one neutral pose to discover exact output vertex/joint counts.
        probe_joints = num_joints if num_joints is not None else 25
        id_dim = (
            int(np.asarray(sample_record["identity_coeffs"]).shape[-1])
            if sample_record.get("identity_coeffs") is not None
            else 5
        )
        sp_raw = sample_record.get("scale_params")
        sp_tensor = (
            torch.zeros(
                (1, int(np.asarray(sp_raw).shape[-1])),
                dtype=torch.float32,
                device=device,
            )
            if sp_raw is not None
            else None
        )
        with (
            torch.no_grad(),
            torch.autocast(device_type=torch.device(device).type, enabled=False),
            torch.jit.optimized_execution(False),
        ):
            probed = soma_hand(
                poses=torch.eye(3, dtype=torch.float32, device=device)
                .reshape(1, 1, 3, 3)
                .expand(1, probe_joints, 3, 3)
                .contiguous(),
                identity_coeffs=torch.zeros(
                    (1, id_dim), dtype=torch.float32, device=device
                ),
                hand_type=hand,
                transl=None,
                pose2rot=False,
                global_scale=torch.ones((1,), dtype=torch.float32, device=device),
                scale_params=sp_tensor,
            )
        num_verts = int(probed["vertices"].shape[1])
        num_joints = int(probed["joints"].shape[1])

    if num_joints is None:
        num_joints = 25
    return num_verts, num_joints


def _decode_soma_batches(records, hand, soma_hand, device, batch_size):
    """Run batched ``soma_hand`` decode and populate ``pred_vertices`` / ``pred_keypoints_3d``."""
    import torch

    decoded_shapes = None
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]

        def tensor(key, batch=batch):
            return torch.as_tensor(
                np.stack([r[key] for r in batch]),
                dtype=torch.float32,
                device=device,
            )

        # Disable TorchScript's thread-local profiling/fusion optimizer around
        # SOMA MHR calls: smoothed tracks have variable segment lengths, so
        # shape-specialized JIT recompiles stall ~0.4-1.1 s per new length for
        # <1 ms steady-state savings.
        with (
            torch.no_grad(),
            torch.autocast(device_type=torch.device(device).type, enabled=False),
            torch.jit.optimized_execution(False),
        ):
            decoded = soma_hand(
                poses=tensor("poses"),
                identity_coeffs=tensor("identity_coeffs"),
                hand_type=hand,
                transl=None,
                pose2rot=False,
                global_scale=tensor("global_scale"),
                scale_params=tensor("scale_params")
                if batch[0].get("scale_params") is not None
                else None,
            )
        vertices = decoded["vertices"].detach().cpu().numpy()
        joints = decoded["joints"].detach().cpu().numpy()
        decoded_shapes = (int(vertices.shape[1]), int(joints.shape[1]))
        for j, result in enumerate(batch):
            verts_dtype = (
                result["pred_vertices"].dtype
                if result.get("pred_vertices") is not None
                else np.float32
            )
            kp3d_dtype = (
                result["pred_keypoints_3d"].dtype
                if result.get("pred_keypoints_3d") is not None
                else np.float32
            )
            result["pred_vertices"] = vertices[j].astype(verts_dtype)
            result["pred_keypoints_3d"] = joints[j].astype(kp3d_dtype)
    return decoded_shapes


def _project_records_to_crop_frame(
    records,
    record_image_ids,
    hand,
    bboxes_per_image,
    intrinsics_per_image,
    min_depth,
):
    """Project a list of decoded records in one vectorized call and update in place."""
    if not records:
        return
    cameras = []
    bboxes = []
    for image_id, result in zip(record_image_ids, records):
        camera = result["K_fullimg"]
        if camera is None:
            if intrinsics_per_image is None:
                raise ValueError("Fisheye smoothing requires intrinsics_per_image")
            camera = intrinsics_per_image[image_id]
        cameras.append(camera)
        bboxes.append(np.asarray(bboxes_per_image[image_id][hand], dtype=np.float64))

    kp2d_all, valid_all = _project_batch_to_crop_frame(
        np.stack([r["pred_keypoints_3d"] for r in records]),
        np.stack([r["transl"] for r in records]),
        cameras,
        np.stack(bboxes),
        min_depth=min_depth,
    )
    for j, result in enumerate(records):
        kp2d_dtype = (
            result["pred_keypoints_2d"].dtype
            if result.get("pred_keypoints_2d") is not None
            else np.float32
        )
        result["pred_keypoints_2d"] = kp2d_all[j].astype(kp2d_dtype)
        result["pred_projection_valid"] = valid_all[j]


def smooth_adaptive_hand_results(
    results_per_hand,
    image_ids,
    bboxes_per_image,
    *,
    frame_times,
    soma_hand,
    device,
    batch_size,
    intrinsics_per_image=None,
    min_depth=MIN_CAMERA_DEPTH,
    config=None,
):
    """Filter parameters in place, decode SOMA again, and refresh projection.

    ``soma_hand`` is the existing SomaHandWrapper. Calls must be serialized
    with inference because its hand layers cache mutable identity state.
    Missing/non-finite predictions remain untouched and split the filter, except
    when pre-smooth geometry was deferred (``None``): valid-geometry uncovered
    records are decoded via ``soma_hand`` and invalid-geometry records receive
    NaN arrays and a ``False`` projection mask so downstream writers never see
    ``None``.
    For perspective-cropped fisheye predictions, ``K_fullimg`` is None;
    supply their original camera objects in ``intrinsics_per_image``.
    """
    if config is None:
        config = AdaptiveSmoothingConfig()
    times = validate_frame_times(frame_times, len(image_ids))
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    for hand, hand_results in results_per_hand.items():
        covered_ids: set = set()
        known_shapes: tuple[int, int] | None = None
        for indices in _segments(hand_results, image_ids, times, config):
            seg_image_ids = [image_ids[i] for i in indices]
            records = [hand_results[image_id] for image_id in seg_image_ids]
            covered_ids.update(seg_image_ids)
            segment_times = times[indices]
            _filter_parameters(records, segment_times, config, device=device)

            decoded_shapes = _decode_soma_batches(
                records, hand, soma_hand, device, batch_size
            )
            if decoded_shapes is not None:
                known_shapes = decoded_shapes
            _project_records_to_crop_frame(
                records,
                seg_image_ids,
                hand,
                bboxes_per_image,
                intrinsics_per_image,
                min_depth,
            )

        # Populate any non-segment (uncovered) records whose pre-smooth geometry
        # was deferred (None), so save_hand_results_clip / save_results never
        # encounter None arrays.
        deferred_valid: list[tuple[str, dict]] = []
        deferred_invalid: list[dict] = []
        for image_id, result in hand_results.items():
            if result is None or image_id in covered_ids:
                continue
            needs_geometry = any(
                result.get(key) is None
                for key in (
                    "pred_vertices",
                    "pred_keypoints_3d",
                    "pred_keypoints_2d",
                    "pred_projection_valid",
                )
            )
            if not needs_geometry:
                if known_shapes is None and result.get("pred_vertices") is not None:
                    known_shapes = (
                        int(result["pred_vertices"].shape[0]),
                        int(result["pred_keypoints_3d"].shape[0]),
                    )
                continue
            if _valid_geometry_parameters(result):
                deferred_valid.append((image_id, result))
            else:
                deferred_invalid.append(result)

        if deferred_valid:
            # Group by parameter schema so np.stack inside _decode_soma_batches
            # always receives uniform shapes.
            by_schema: dict[tuple, list[tuple[str, dict]]] = {}
            for image_id, result in deferred_valid:
                schema = (
                    np.shape(result["poses"]),
                    np.shape(result["identity_coeffs"]),
                    None
                    if result.get("scale_params") is None
                    else np.shape(result["scale_params"]),
                )
                by_schema.setdefault(schema, []).append((image_id, result))

            for group in by_schema.values():
                grp_records = [result for _, result in group]
                decoded_shapes = _decode_soma_batches(
                    grp_records, hand, soma_hand, device, batch_size
                )
                if decoded_shapes is not None:
                    known_shapes = decoded_shapes
                proj_ids = []
                proj_records = []
                for image_id, result in group:
                    transl = result.get("transl")
                    has_transl = transl is not None and np.isfinite(transl).all()
                    bbox = (bboxes_per_image.get(image_id) or {}).get(hand)
                    camera = result.get("K_fullimg")
                    if camera is None and intrinsics_per_image is not None:
                        camera = intrinsics_per_image.get(image_id)
                    if has_transl and bbox is not None and camera is not None:
                        proj_ids.append(image_id)
                        proj_records.append(result)
                    else:
                        num_joints = int(result["pred_keypoints_3d"].shape[0])
                        kp2d_dtype = (
                            result["pred_keypoints_2d"].dtype
                            if result.get("pred_keypoints_2d") is not None
                            else np.float32
                        )
                        result["pred_keypoints_2d"] = np.full(
                            (num_joints, 2), np.nan, dtype=kp2d_dtype
                        )
                        result["pred_projection_valid"] = np.zeros(
                            (num_joints,), dtype=np.bool_
                        )
                if proj_records:
                    _project_records_to_crop_frame(
                        proj_records,
                        proj_ids,
                        hand,
                        bboxes_per_image,
                        intrinsics_per_image,
                        min_depth,
                    )

        if deferred_invalid:
            if known_shapes is None:
                known_shapes = _infer_hand_geometry_shapes(
                    soma_hand, hand, deferred_invalid[0], device
                )
            num_verts, num_joints = known_shapes
            for result in deferred_invalid:
                if result.get("pred_vertices") is None:
                    result["pred_vertices"] = np.full(
                        (num_verts, 3), np.nan, dtype=np.float32
                    )
                if result.get("pred_keypoints_3d") is None:
                    result["pred_keypoints_3d"] = np.full(
                        (num_joints, 3), np.nan, dtype=np.float32
                    )
                if result.get("pred_keypoints_2d") is None:
                    result["pred_keypoints_2d"] = np.full(
                        (num_joints, 2), np.nan, dtype=np.float32
                    )
                if result.get("pred_projection_valid") is None:
                    result["pred_projection_valid"] = np.zeros(
                        (num_joints,), dtype=np.bool_
                    )
    return results_per_hand
