# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resample raw pose streams that run on independent clocks onto one uniform time grid.

Translations interpolate linearly and rotations by spherical interpolation. An output row is only valid
when both samples that bracket it are valid and closer together than ``max_gap_s``.
"""

from __future__ import annotations

import numpy as np


def _quat_from_matrices(rot: np.ndarray) -> np.ndarray:
    """Unit quaternions (w, x, y, z) of rotation matrices (..., 3, 3), by the largest-diagonal branch."""
    m = rot.reshape(-1, 3, 3)
    trace = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    q = np.empty((m.shape[0], 4))
    for i in range(m.shape[0]):
        r = m[i]
        if trace[i] > 0:
            s = 2.0 * np.sqrt(trace[i] + 1.0)
            q[i] = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
        else:
            k = int(np.argmax(np.diag(r)))
            a, b = (k + 1) % 3, (k + 2) % 3
            s = 2.0 * np.sqrt(max(1.0 + r[k, k] - r[a, a] - r[b, b], 1e-18))
            v = np.empty(3)
            v[k], v[a], v[b] = 0.25 * s, (r[a, k] + r[k, a]) / s, (r[b, k] + r[k, b]) / s
            q[i] = [(r[b, a] - r[a, b]) / s, *v]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _matrices_from_quat(q: np.ndarray) -> np.ndarray:
    """Rotation matrices (N, 3, 3) of unit quaternions (N, 4) in (w, x, y, z) order."""
    w, x, y, z = q.T
    return np.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ],
        axis=1,
    ).reshape(-1, 3, 3)  # fmt: skip


def _slerp(q0: np.ndarray, q1: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Spherical interpolation along the shorter arc, falling back to a normalised lerp for near-equal inputs."""
    dot = np.sum(q0 * q1, axis=1)
    q1 = np.where((dot < 0)[:, None], -q1, q1)
    dot = np.abs(dot)
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    sin = np.sin(theta)
    near = sin < 1e-6
    a = np.where(near, 1 - t, np.sin((1 - t) * theta) / np.where(near, 1, sin))
    b = np.where(near, t, np.sin(t * theta) / np.where(near, 1, sin))
    out = a[:, None] * q0 + b[:, None] * q1
    return out / np.linalg.norm(out, axis=1, keepdims=True)


_EXACT_S = 1e-9


def uniform_grid(start: float, stop: float, fps: float) -> np.ndarray:
    """Instants from ``start`` to ``stop`` inclusive at ``fps``; empty when the interval is empty."""
    if not (stop > start) or fps <= 0:
        return np.empty(0)
    return start + np.arange(int(np.floor((stop - start) * fps + 1e-9)) + 1) / fps


def brackets(times: np.ndarray, grid: np.ndarray, max_gap_s: float) -> dict[str, np.ndarray]:
    """The source samples each grid instant was drawn from, as indices into ``times`` in its recorded order.

    ``lo``/``hi`` bracket the instant, ``frac`` is its position between them, ``gap_s`` their spacing, and
    ``kind`` is ``exact`` (an observed sample), ``interpolated`` or ``outside`` (beyond the recorded span or
    bracketed by samples further apart than ``max_gap_s``).
    """
    order = np.argsort(times, kind="stable")
    ts = times[order]
    hi = np.clip(np.searchsorted(ts, grid, side="left"), 1, max(ts.shape[0] - 1, 1))
    lo = hi - 1
    span = ts[hi] - ts[lo]
    frac = np.where(span > 0, (grid - ts[lo]) / np.where(span > 0, span, 1), 0.0)
    inside = (grid >= ts[0]) & (grid <= ts[-1]) & (span <= max_gap_s)
    hit_hi, hit_lo = np.abs(ts[hi] - grid) <= _EXACT_S, np.abs(ts[lo] - grid) <= _EXACT_S
    kind = np.where(hit_hi | hit_lo, "exact", np.where(inside, "interpolated", "outside"))
    return {"lo": order[lo], "hi": order[hi], "frac": frac, "gap_s": span, "kind": kind}


def resample_poses(
    times: np.ndarray, poses: np.ndarray, valid: np.ndarray, grid: np.ndarray, max_gap_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """Poses (T, ..., 4, 4) at ``times`` interpolated to ``grid``; returns (poses, valid), valid shaped (G, ...).

    ``valid`` has shape (T, ...) matching the pose batch dimensions. Invalid output rows hold zeros.
    """
    order = np.argsort(times, kind="stable")
    times, poses, valid = times[order], poses[order], valid[order]
    batch = poses.shape[1:-2]
    flat_p = poses.reshape(times.shape[0], -1, 4, 4)
    flat_v = valid.reshape(times.shape[0], -1)
    hi = np.clip(np.searchsorted(times, grid, side="left"), 1, max(times.shape[0] - 1, 1))
    lo = hi - 1
    span = times[hi] - times[lo]
    frac = np.where(span > 0, (grid - times[lo]) / np.where(span > 0, span, 1), 0.0)
    inside = (grid >= times[0]) & (grid <= times[-1]) & (span <= max_gap_s)
    exact = np.where(
        np.abs(times[hi] - grid) <= _EXACT_S, hi, np.where(np.abs(times[lo] - grid) <= _EXACT_S, lo, -1)
    )
    out = np.zeros((grid.shape[0], flat_p.shape[1], 4, 4))
    ok = np.zeros((grid.shape[0], flat_p.shape[1]), dtype=bool)
    for j in range(flat_p.shape[1]):
        # A grid instant that is an observed sample takes that sample as measured, whatever its neighbours.
        hit = exact >= 0
        measured = np.zeros(grid.shape[0], dtype=bool)
        measured[hit] = flat_v[exact[hit], j] & np.all(np.isfinite(flat_p[exact[hit], j]), axis=(1, 2))
        out[measured, j], ok[measured, j] = flat_p[exact[measured], j], True
        p0, p1 = flat_p[lo, j], flat_p[hi, j]
        good = inside & ~hit & flat_v[lo, j] & flat_v[hi, j]
        good &= np.all(np.isfinite(p0), axis=(1, 2)) & np.all(np.isfinite(p1), axis=(1, 2))
        if not good.any():
            continue
        g = np.flatnonzero(good)
        q = _slerp(_quat_from_matrices(p0[g, :3, :3]), _quat_from_matrices(p1[g, :3, :3]), frac[g])
        pose = np.tile(np.eye(4), (g.size, 1, 1))
        pose[:, :3, :3] = _matrices_from_quat(q)
        pose[:, :3, 3] = (1 - frac[g, None]) * p0[g, :3, 3] + frac[g, None] * p1[g, :3, 3]
        out[g, j], ok[g, j] = pose, True
    return out.reshape(grid.shape[0], *batch, 4, 4), ok.reshape(grid.shape[0], *batch)
