# SPDX-FileCopyrightText: Copyright (c) 2026 BrainCo. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mirror-symmetric anatomical skeleton fit from paired glove-angle and OpenXR hand tracking recordings.

The constants are fitted to reference trajectories, not to ground truth. The references come from OpenXR hand
tracking of the bare hand (the other hand, mirrored) performing guided calibration steps (flat hand, fist,
single-finger flexion, thumb circumduction, thumb pad pinches).

Pipeline:
1. Per-recording time alignment, intrinsic metacarpal palm desk-plane SVD calibration,
   and dual-hand synchronized pinch dwell detection.
2. Symmetric flat pose q* (10 mm plane tolerance) and the reference trajectories
   (constant adult bone lengths, coplanar flat_open, 8 mm pad-to-pad pinch IK).
3. Joint mirror-symmetric least-squares fit of the four fingers, thumb chain, and closed-form
   static LBS taxel bind offsets (take-balanced weighting).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import anatomical_model as am
import sdk
from sdk import T_CMP, T_CMR, T_DIP, T_PIP

# Chosen calibration constants (group 3 in README.md; not fitted).
STEP = 3  # ~25 Hz subsampling from ~75 Hz paired stream
TAXEL_COUNT = 241
PLANE_X_M = 0.0155  # common finger plane X in palm_link (metres)
FLAT_TIP_TOL_M = 0.010  # max |X_tip - plane_x| for a flat_open finger to enter q*
PINCH_CONTACT_M = 0.008  # target pad-to-pad thumb-to-fingertip distance during pinch
OPENXR_PINCH_FLOOR_M = 0.014  # minimum OpenXR fingertip proximity threshold
# Thumb metacarpal nominal length: both initial estimate and soft prior (sigma 3 mm, bounds 42-52 mm).
THUMB_METACARPAL_NOMINAL_M = 0.0462
OPENXR_LENGTH_BLEND = 0.35  # 35% scaled OpenXR ratios + 65% SDK link lengths
OPENXR_SPLAY_BLEND = 0.25  # 25% OpenXR flat splay + 75% neutral-abduction SDK splay
THUMB_ROM_MIN_DEG = -5.0
THUMB_ROM_WEIGHT = 3.0
GRIP_WEIGHT = 4.0
PROX_GRIP_WEIGHT = 6.0
PRIOR_LEN_M = 0.0015

FINGER_KEYPOINTS = [[5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]
OPENXR_FINGER_CHAINS = [
    (7, 8, 9, 10),
    (12, 13, 14, 15),
    (17, 18, 19, 20),
    (22, 23, 24, 25),
]
OPENXR_THUMB_CHAIN = (2, 3, 4, 5)
SIDES = ("left", "right")


@dataclass
class _Finger:
    theta: float
    lengths: list[float]
    tip_flat: list[float]
    r_flat: np.ndarray

    def d(self) -> np.ndarray:
        return np.array([0.0, np.sin(self.theta), np.cos(self.theta)])

    def root(self) -> np.ndarray:
        return np.asarray(self.tip_flat) - sum(self.lengths) * self.d()

    def pip_flat(self) -> np.ndarray:
        return (
            np.asarray(self.tip_flat) - (self.lengths[1] + self.lengths[2]) * self.d()
        )


@dataclass
class _Thumb:
    cmc: list[float]
    m_pip: list[float]
    ip_dip: list[float]
    tip_dip: list[float]
    l0: float
    p_cmp: np.ndarray
    offsets: list[np.ndarray]
    r_flat: np.ndarray
    dorsal: list[np.ndarray]


def _sgn(side: str) -> float:
    return -1.0 if side == "left" else 1.0


def _yaw(v: np.ndarray) -> float:
    return float(np.arctan2(v[1], v[2]))


def _chain_med_lens(pr: np.ndarray, chain: tuple[int, ...]) -> list[float]:
    return [
        float(np.median(np.linalg.norm(pr[:, chain[b + 1]] - pr[:, chain[b]], axis=-1)))
        for b in range(3)
    ]


def _finger_points(f: _Finger, links, rot: np.ndarray):
    d, rf = f.d(), f.r_flat
    rel = [rot[:, links[n]] @ rf[n].T for n in range(3)]
    v1 = f.pip_flat() - f.root()
    u = [am.unit(rel[0] @ v1)] + [rel[n] @ d for n in (1, 2)]
    p = [np.broadcast_to(f.root(), (len(rot), 3)), None, None, None]
    p[1] = p[0] + rel[0] @ v1
    p[2] = p[1] + f.lengths[1] * u[1]
    p[3] = p[2] + f.lengths[2] * u[2]
    return np.stack(p, 1), u


def _thumb_points(t: _Thumb, rot: np.ndarray):
    p = np.broadcast_to(t.p_cmp, (len(rot), 3))
    origin = {}
    for (a, b), o in zip(zip(am.THUMB_CHAIN[:-1], am.THUMB_CHAIN[1:]), t.offsets):
        p = p + rot[:, a] @ o
        origin[b] = p
    rf = t.r_flat
    cmc = np.broadcast_to(np.asarray(t.cmc), (len(rot), 3))
    me = origin[T_PIP] + rot[:, T_PIP] @ np.asarray(t.m_pip)
    ie = origin[T_DIP] + rot[:, T_DIP] @ np.asarray(t.ip_dip)
    te = origin[T_DIP] + rot[:, T_DIP] @ np.asarray(t.tip_dip)
    u0 = am.unit(me - cmc)
    mcp = cmc + t.l0 * u0
    k_pip = rf[1].T @ rf[2] @ np.asarray(t.ip_dip)
    ip = mcp + rot[:, T_PIP] @ (t.offsets[3] + k_pip - np.asarray(t.m_pip))
    tip = ip + (te - ie)
    return np.stack([cmc, mcp, ip, tip], 1), [u0, am.unit(ip - mcp), am.unit(tip - ip)]


def _bend_deg(u, v, nail):
    ef = -(nail - np.dot(nail, u) * u)
    ef /= np.linalg.norm(ef)
    el = np.cross(u, ef)
    return (
        np.degrees(np.arctan2(np.dot(v, ef), np.dot(v, u))),
        np.degrees(np.arctan2(np.dot(v, el), np.dot(v, u))),
    )


def _taxel_counts(side: str) -> dict[int, int]:
    links, _, _, _ = sdk.taxel_layout(side, count=TAXEL_COUNT)
    return dict(Counter(int(link) for link in links))


def _tax_terms(origins, lp, rot, r0, links, counts, weight, weights=None, frame_w=None):
    mean_c = np.mean(list(counts.values()))
    out, binds = [], {}
    for link, key in links:
        dR = rot[:, link] @ r0[link].T
        a_loc = np.einsum("mji,mj->mi", dR, origins[key] - lp[:, link])
        w = weights.get(link) if weights else None
        if frame_w is not None:
            wm = (frame_w**2) if w is None else (w * (frame_w**2))
            c = (a_loc * wm[:, None]).sum(0) / wm.sum()
            scale = frame_w[:, None]
        else:
            c = a_loc.mean(0) if w is None else (a_loc * w[:, None]).sum(0) / w.sum()
            scale = 1.0
        binds[link] = c
        mult = 1000 * weight * np.sqrt(counts.get(link, 0) / mean_c)
        out.append(((a_loc - c) * scale * mult).ravel())
    return out, binds


def _taxel_drift(fingers, thumb, bind, rot, lp, r0, counts) -> dict[str, list[float]]:
    drift = {}
    for k, f in enumerate(fingers):
        p = _finger_points(f, am.FINGER_LINKS[k], rot)[0]
        for b, link in enumerate(am.FINGER_LINKS[k]):
            drift[link] = p[:, b]
    p = _thumb_points(thumb, rot)[0]
    drift[T_PIP], drift[T_DIP] = p[:, 1], p[:, 2]
    res = {}
    for name, links in (
        ("fingers", [x for f in am.FINGER_LINKS for x in f]),
        ("thumb", [T_PIP, T_DIP]),
    ):
        vals, wts = [], []
        for link in links:
            if not counts.get(link, 0):
                continue
            dR = rot[:, link] @ r0[link].T
            d = (
                np.linalg.norm((drift[link] - lp[:, link]) - dR @ bind[link], axis=-1)
                * 1000
            )
            vals.append(d)
            wts.append(np.full(len(d), counts[link], float))
        v, w = np.concatenate(vals), np.concatenate(wts)
        order = np.argsort(v)
        v, w = v[order], np.cumsum(w[order]) / w.sum()
        res[name] = [round(float(v[np.searchsorted(w, q)]), 1) for q in (0.5, 0.95)] + [
            round(float(v[-1]), 1)
        ]
    return res


def _estimate_openxr_lag_ms(glove_t, glove_q, xr_t, xr_pos, side: str) -> int:
    g_idx = np.arange(0, len(glove_t), 10)
    glove_s = glove_t[g_idx]
    sdk_tips, xr_tips = [4, 8, 12, 16, 20], [5, 10, 15, 20, 25]
    g_ext = np.empty((len(g_idx), 5))
    for i, gi in enumerate(g_idx):
        kp = sdk.palm_keypoints(side, glove_q[gi])
        g_ext[i] = np.linalg.norm(kp[sdk_tips] - kp[0:1], axis=-1)
    xr_ext = np.linalg.norm(xr_pos[:, xr_tips] - xr_pos[:, 1:2], axis=-1)
    best_r, best_lag = -2.0, 0
    for lag_ms in range(-250, 55, 10):
        t_shift = xr_t + lag_ms * 1_000_000
        rm = float(
            np.mean(
                [
                    np.corrcoef(np.interp(t_shift, glove_s, g_ext[:, f]), xr_ext[:, f])[
                        0, 1
                    ]
                    for f in range(5)
                ]
            )
        )
        if rm > best_r:
            best_r, best_lag = rm, lag_ms
    return best_lag


def discover_recordings(calib_dir: Path) -> tuple[list[Path], list[Path]]:
    """Group paired calibration .npz recordings in @p calib_dir into (left_paths, right_paths)."""
    left_paths, right_paths = [], []
    for npz in sorted(Path(calib_dir).glob("*.npz")):
        mode = str(np.load(npz)["mode"])
        if "left_glove" in mode:
            left_paths.append(npz)
        elif "right_glove" in mode:
            right_paths.append(npz)
    return left_paths, right_paths


def load_paired_recording(npz_path: Path, side: str) -> dict:
    """Load time-aligned 21D glove angles and desk-calibrated intrinsic-palm OpenXR joint positions."""
    npz_path = Path(npz_path)
    z = np.load(npz_path)
    meta = json.loads(npz_path.with_suffix(".json").read_text(encoding="utf-8"))
    mode = str(z["mode"])

    glove_t, glove_q, glove_vm = (
        z[f"glove_{side}_t"],
        z[f"glove_{side}_q"],
        z[f"glove_{side}_valid"],
    )
    ok_g = (glove_vm == ((1 << 21) - 1)) & np.all(np.isfinite(glove_q), axis=1)
    glove_t, glove_q = glove_t[ok_g], glove_q[ok_g]

    xr_t = z["openxr_t"]
    mirror = ("mirror_right" in mode and side == "left") or (
        "mirror_left" in mode and side == "right"
    )
    src_side = ("right" if side == "left" else "left") if mirror else side
    xr_pos, xr_val = z[f"openxr_{src_side}_pos"], z[f"openxr_{src_side}_valid"]
    ok_xr = (
        np.all(xr_val, axis=1)
        & (xr_t >= glove_t[0])
        & (xr_t <= glove_t[-1])
        & np.all(np.isfinite(xr_pos[:, :, 0]), axis=1)
    )
    xr_t, pos = xr_t[ok_xr], xr_pos[ok_xr]

    lag_ms = _estimate_openxr_lag_ms(glove_t, glove_q, xr_t, pos, side)
    t_shift = xr_t + lag_ms * 1_000_000
    q_interp = np.column_stack(
        [np.interp(t_shift, glove_t, glove_q[:, j]) for j in range(21)]
    )

    # Intrinsic rigid metacarpal palm frame + 3D desk-plane SVD during flat_open.
    z_ax = am.unit(pos[:, 12] - pos[:, 11])
    raw_x = np.cross(z_ax, pos[:, 17] - pos[:, 7])
    x_ax = am.unit(-raw_x if src_side == "left" else raw_x)
    R_src_palm = np.stack([x_ax, np.cross(z_ax, x_ax), z_ax], axis=-1)
    p_tri = np.einsum("nji,nkj->nki", R_src_palm, pos - pos[:, 11:12])

    steps = {s["label"]: (s["start_ns"], s["end_ns"]) for s in meta["steps"]}
    s0, s1 = steps["flat_open"]
    m_flat = (xr_t >= s0 + int(2e9)) & (xr_t <= s1 - int(1e9))
    q_flat_raw = np.median(q_interp[m_flat], axis=0)

    flat_pts = np.median(p_tri[m_flat], axis=0)
    _, _, vh = np.linalg.svd(flat_pts[7:26] - flat_pts[7:26].mean(axis=0))
    desk_x = vh[-1] if vh[-1, 0] >= 0 else -vh[-1]
    v_mid = flat_pts[15] - flat_pts[12]
    desk_z = am.unit(v_mid - np.dot(v_mid, desk_x) * desk_x)
    R_calib = np.stack([desk_x, np.cross(desk_z, desk_x), desk_z], axis=0)

    p_palm_rel = p_tri @ R_calib.T
    if mirror:
        p_palm_rel[:, :, 1] *= -1.0

    # Dual-hand synchronized pinch dwell detection inside thumb_pad_pinches.
    m_zone = xr_t >= steps["thumb_pad_pinches"][0]
    zone_idx = np.where(m_zone)[0]
    dists = np.stack(
        [
            np.linalg.norm(p_palm_rel[:, 5] - p_palm_rel[:, ti], axis=-1)
            for ti in (10, 15, 20, 25)
        ],
        axis=1,
    )
    sdk_dists = np.full((len(xr_t), 4), np.inf)
    for zi in zone_idx:
        kp = sdk.palm_keypoints(side, q_interp[zi])
        sdk_dists[zi] = [np.linalg.norm(kp[4] - kp[ti]) for ti in (8, 12, 16, 20)]

    pinch = np.full(len(xr_t), -1, dtype=np.int32)
    xr_th = [
        max(
            OPENXR_PINCH_FLOOR_M,
            min(0.022, float(np.percentile(dists[zone_idx, k], 3)) + 0.0045),
        )
        for k in range(4)
    ]
    s_th = [float(np.percentile(sdk_dists[zone_idx, k], 3)) + 0.0055 for k in range(4)]
    for zi in zone_idx:
        bx, bs = int(np.argmin(dists[zi])), int(np.argmin(sdk_dists[zi]))
        if bx == bs and dists[zi, bx] <= xr_th[bx] and sdk_dists[zi, bs] <= s_th[bs]:
            pinch[zi] = bx
    for k in range(4):
        if (pinch == k).sum() < 20:
            pinch[
                m_zone
                & (pinch < 0)
                & (dists[:, k] <= xr_th[k])
                & (sdk_dists[:, k] <= s_th[k])
            ] = k

    f0, f1 = steps["sync_flex_fist"]
    return {
        "name": npz_path.stem,
        "lag_ms": lag_ms,
        "q_all": q_interp,
        "q_flat_raw": q_flat_raw,
        "m_flat_all": m_flat,
        "openxr_palm_rel_all": p_palm_rel,
        "pinch_all": pinch,
        "grip_all": ((xr_t >= f0) & (xr_t <= f1)) | (pinch >= 0),
    }


def _symmetric_q_flat(
    raws_by_side: dict[str, list[dict]], plane_x_m: float
) -> np.ndarray:
    q = np.empty(21, dtype=np.float64)
    for f_i, tip_k in enumerate((8, 12, 16, 20)):
        sl = slice(4 * f_i, 4 * f_i + 4)
        valid_sides, best_err, best_vec = [], float("inf"), None
        for side, raws in raws_by_side.items():
            valid = []
            for raw in raws:
                qf = raw["q_flat_raw"]
                err = abs(float(sdk.palm_keypoints(side, qf)[tip_k, 0]) - plane_x_m)
                if err < best_err:
                    best_err, best_vec = err, qf[sl]
                if err <= FLAT_TIP_TOL_M:
                    valid.append(qf[sl])
            if valid:
                valid_sides.append(np.mean(valid, axis=0))
        q[sl] = np.mean(valid_sides, axis=0) if valid_sides else best_vec
    q[16:] = 0.5 * sum(
        np.mean([r["q_flat_raw"][16:] for r in raws_by_side[s]], axis=0) for s in SIDES
    )
    return q


def _apply_thumb_pinch_ik(
    ref_all: np.ndarray, pinch: np.ndarray, cmc: np.ndarray, th_lens: np.ndarray
) -> None:
    """Analytic 2-bone thumb IK enforcing 8 mm pad-to-pad contact in synchronized pinch windows."""
    reach = th_lens[1] + th_lens[2]
    for k, tip_i in enumerate((10, 15, 20, 25)):
        sel = pinch == k
        if not sel.any():
            continue
        f_tip = ref_all[sel, tip_i]
        desired = f_tip + PINCH_CONTACT_M * am.unit(ref_all[sel, 5] - f_tip)
        mcp_p = ref_all[sel, 3].copy()
        d0 = np.linalg.norm(desired - mcp_p, axis=-1, keepdims=True)
        need = np.clip((d0 - 0.85 * reach) / (0.25 * reach + 1e-9), 0.0, 0.85)
        u0 = am.unit(
            (1.0 - need) * am.unit(mcp_p - cmc[None, :])
            + need * am.unit(desired - cmc[None, :])
        )
        mcp_p = cmc[None, :] + th_lens[0] * u0
        ref_all[sel, 3] = mcp_p

        v_mt = desired - mcp_p
        d_mt = np.linalg.norm(v_mt, axis=-1, keepdims=True)
        u_mt = v_mt / (d_mt + 1e-12)
        d_cl = np.minimum(d_mt, reach * 0.999)
        cos_a = np.clip(
            (th_lens[1] ** 2 + d_cl**2 - th_lens[2] ** 2)
            / (2.0 * th_lens[1] * d_cl + 1e-12),
            -1.0,
            1.0,
        )
        sin_a = np.sqrt(np.maximum(0.0, 1.0 - cos_a**2))
        v_obs = ref_all[sel, 4] - mcp_p
        perp = v_obs - np.sum(v_obs * u_mt, axis=-1, keepdims=True) * u_mt
        p_norm = np.linalg.norm(perp, axis=-1, keepdims=True)
        u_perp = np.where(
            p_norm > 1e-6, perp / (p_norm + 1e-12), np.array([[-1.0, 0.0, 0.0]])
        )
        ip = mcp_p + th_lens[1] * (cos_a * u_mt + sin_a * u_perp)
        ref_all[sel, 4] = ip
        ref_all[sel, 5] = ip + th_lens[2] * am.unit(desired - ip)


def adjust_reference_trajectories(
    raws_left: list[dict], raws_right: list[dict], plane_x_m: float = PLANE_X_M
) -> dict[str, dict]:
    """Adjust OpenXR hand tracking into mirror-symmetric reference trajectories (see the module docstring)."""
    raws_by_side = {"left": raws_left, "right": raws_right}
    q_fl = _symmetric_q_flat(raws_by_side, plane_x_m)

    sdk_f, xr_f, mcp_y, tip_z, s_th, xr_th, sdk_t, xr_thumb, sdk_cmc = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    R_yaw: dict[str, list[np.ndarray]] = {"left": [], "right": []}

    for side in SIDES:
        sgn = _sgn(side)
        k_sdk = sdk.palm_keypoints(side, q_fl)
        p_sdk, r_sdk = sdk.palm_points(side, q_fl)
        q0 = q_fl.copy()
        q0[[3, 7, 11, 15]] = 0.0
        k0 = sdk.palm_keypoints(side, q0)
        ang_s = _yaw(k0[12] - k0[9])

        sdk_f.append(
            [
                [
                    float(np.linalg.norm(p_sdk[links[1]] - p_sdk[links[0]])),
                    float(np.linalg.norm(k_sdk[keys[2]] - k_sdk[keys[1]])),
                    float(np.linalg.norm(k_sdk[keys[3]] - k_sdk[keys[2]])),
                ]
                for links, keys in zip(am.FINGER_LINKS, FINGER_KEYPOINTS)
            ]
        )
        mcp_y.append([sgn * float(k_sdk[keys[0], 1]) for keys in FINGER_KEYPOINTS])
        tip_z.append([float(k_sdk[keys[3], 2]) for keys in FINGER_KEYPOINTS])
        s_th.append(
            [sgn * _yaw(k0[keys[3]] - k0[keys[0]]) for keys in FINGER_KEYPOINTS]
        )

        xr_f_take, xr_dir_take, xr_thumb_take = [], [], []
        for raw in raws_by_side[side]:
            pr = raw["openxr_palm_rel_all"]
            xr_f_take.append(
                [_chain_med_lens(pr, xr_chain) for xr_chain in OPENXR_FINGER_CHAINS]
            )
            xr_thumb_take.append(_chain_med_lens(pr, OPENXR_THUMB_CHAIN))
            pr_fl = np.median(pr[raw["m_flat_all"]], axis=0)
            da = ang_s - _yaw(pr_fl[15] - pr_fl[12])
            ca, sa = float(np.cos(da)), float(np.sin(da))
            R3 = np.array([[1.0, 0.0, 0.0], [0.0, ca, sa], [0.0, -sa, ca]])
            R_yaw[side].append(R3)
            pr_rot = pr_fl @ R3.T
            xr_dir_take.append(
                [
                    sgn * _yaw(pr_rot[xr_chain[3]] - pr_rot[xr_chain[0]])
                    for xr_chain in OPENXR_FINGER_CHAINS
                ]
            )
        xr_f.append(np.mean(xr_f_take, axis=0))
        xr_th.append(np.mean(xr_dir_take, axis=0))
        xr_thumb.append(np.mean(xr_thumb_take, axis=0))

        cmc_k, mcp_k, ip_k, tip_k = k_sdk[1:5]
        sdk_t.append(
            [
                THUMB_METACARPAL_NOMINAL_M,
                float(np.linalg.norm(ip_k - mcp_k)),
                float(np.linalg.norm(tip_k - ip_k)),
            ]
        )
        dirs, _ = am.flat_thumb(cmc_k, mcp_k, r_sdk[T_DIP])
        cmc_nom = mcp_k - THUMB_METACARPAL_NOMINAL_M * dirs[0]
        sdk_cmc.append([cmc_nom[0], sgn * cmc_nom[1], cmc_nom[2]])

    sdk_f_sym, xr_f_sym = (
        0.5 * (np.array(sdk_f[0]) + np.array(sdk_f[1])),
        0.5 * (np.array(xr_f[0]) + np.array(xr_f[1])),
    )
    f_scale = sdk_f_sym.sum(axis=1, keepdims=True) / xr_f_sym.sum(axis=1, keepdims=True)
    ref_f_lens = (
        OPENXR_LENGTH_BLEND * (xr_f_sym * f_scale)
        + (1.0 - OPENXR_LENGTH_BLEND) * sdk_f_sym
    )

    theta_sym = OPENXR_SPLAY_BLEND * 0.5 * (np.array(xr_th[0]) + np.array(xr_th[1])) + (
        1.0 - OPENXR_SPLAY_BLEND
    ) * 0.5 * (np.array(s_th[0]) + np.array(s_th[1]))
    mcp_yz = np.column_stack(
        [
            0.5 * (np.array(mcp_y[0]) + np.array(mcp_y[1])),
            0.5 * (np.array(tip_z[0]) + np.array(tip_z[1]))
            - ref_f_lens.sum(axis=1) * np.cos(theta_sym),
        ]
    )

    sdk_t_sym, xr_thumb_sym = (
        0.5 * (np.array(sdk_t[0]) + np.array(sdk_t[1])),
        0.5 * (np.array(xr_thumb[0]) + np.array(xr_thumb[1])),
    )
    ref_t_lens = (
        OPENXR_LENGTH_BLEND
        * (xr_thumb_sym * float(sdk_t_sym.sum() / xr_thumb_sym.sum()))
        + (1.0 - OPENXR_LENGTH_BLEND) * sdk_t_sym
    )
    cmc_sym = 0.5 * (np.array(sdk_cmc[0]) + np.array(sdk_cmc[1]))

    adjusted = {}
    for side in SIDES:
        sgn = _sgn(side)
        wrist_sdk = sdk.palm_keypoints(side, q_fl)[am.KEY_WRIST]
        w_plane = np.array([plane_x_m, wrist_sdk[1], wrist_sdk[2]])
        _, r0 = sdk.palm_points(side, q_fl)
        raws = raws_by_side[side]
        n_takes = len(raws)
        buckets: dict[str, list] = {
            k: [] for k in ("q", "ref", "pinch", "grip", "sw", "tw", "rot", "lp")
        }
        ref_flats, take_infos = [], []

        for raw, R3 in zip(raws, R_yaw[side]):
            pr_all, m_flat = raw["openxr_palm_rel_all"] @ R3.T, raw["m_flat_all"]
            n_all = len(pr_all)
            ref_all = np.zeros((n_all, 26, 3))
            ref_all[:, 1, :] = wrist_sdk
            roots_side = []
            for k, xr_chain in enumerate(OPENXR_FINGER_CHAINS):
                root = np.array([plane_x_m, sgn * mcp_yz[k, 0], mcp_yz[k, 1]])
                roots_side.append(root)
                ref_all[:, am.METACARPAL[k], :] = root - am.META_LENGTHS[k] * am.unit(
                    root - w_plane
                )
                ref_all[:, xr_chain[0], :] = root
                th_k = sgn * theta_sym[k]
                d_tgt = np.array([0.0, np.sin(th_k), np.cos(th_k)])
                v_obs = np.median(
                    pr_all[m_flat, xr_chain[3]] - pr_all[m_flat, xr_chain[0]], axis=0
                )
                v_obs[0] = 0.0
                d_obs = am.unit(v_obs)
                ca, sa = (
                    float(np.clip(np.dot(d_obs, d_tgt), -1.0, 1.0)),
                    float(np.cross(d_obs, d_tgt)[0]),
                )
                Rf = np.array([[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]])
                at = np.broadcast_to(root, (n_all, 3)).copy()
                for b in range(3):
                    vec = (pr_all[:, xr_chain[b + 1]] - pr_all[:, xr_chain[b]]) @ Rf.T
                    if m_flat.any():
                        vec[m_flat, 0] = 0.0
                    at = at + ref_f_lens[k, b] * am.unit(vec)
                    ref_all[:, xr_chain[b + 1], :] = at
            mid_base = roots_side[1] - am.META_LENGTHS[1] * am.unit(
                roots_side[1] - w_plane
            )
            ref_all[:, 0, :] = 0.5 * (mid_base + roots_side[1])

            cmc = np.array([cmc_sym[0], sgn * cmc_sym[1], cmc_sym[2]])
            ref_all[:, 2, :] = cmc
            at = np.broadcast_to(cmc, (n_all, 3)).copy()
            for b in range(3):
                at = at + ref_t_lens[b] * am.unit(
                    pr_all[:, OPENXR_THUMB_CHAIN[b + 1]]
                    - pr_all[:, OPENXR_THUMB_CHAIN[b]]
                )
                ref_all[:, OPENXR_THUMB_CHAIN[b + 1], :] = at
            _apply_thumb_pinch_ik(ref_all, raw["pinch_all"], cmc, ref_t_lens)

            sel = np.arange(0, n_all, STEP)
            q_sub = raw["q_all"][sel]
            rot_t, lp_t = (
                np.empty((len(q_sub), 21, 3, 3)),
                np.empty((len(q_sub), 21, 3)),
            )
            for i, qi in enumerate(q_sub):
                pp, rr = sdk.palm_points(side, qi)
                lp_t[i], rot_t[i] = pp[:21], rr[:21]
            dq = np.linalg.norm(np.gradient(q_sub, axis=0), axis=1)
            buckets["q"].append(q_sub)
            buckets["ref"].append(ref_all[sel])
            buckets["pinch"].append(raw["pinch_all"][sel])
            buckets["grip"].append(raw["grip_all"][sel])
            buckets["sw"].append(1.0 / (1.0 + (dq / 0.08) ** 2))
            buckets["tw"].append(
                np.full(len(q_sub), 1.0 / np.sqrt(n_takes * len(q_sub)))
            )
            buckets["rot"].append(rot_t)
            buckets["lp"].append(lp_t)
            ref_flats.append(np.median(ref_all[m_flat], axis=0))
            take_infos.append(
                {"name": raw["name"], "frames": len(q_sub), "lag_ms": raw["lag_ms"]}
            )

        adjusted[side] = {
            "takes": take_infos,
            "n_takes": n_takes,
            "q_flat": q_fl.copy(),
            "ref_palm": np.concatenate(buckets["ref"], axis=0),
            "ref_flat": np.mean(ref_flats, axis=0),
            "ref_finger_lens": ref_f_lens,
            "ref_thumb_lens": ref_t_lens,
            "pinch": np.concatenate(buckets["pinch"], axis=0),
            "grip": np.concatenate(buckets["grip"], axis=0),
            "static_w": np.concatenate(buckets["sw"], axis=0),
            "take_w": np.concatenate(buckets["tw"], axis=0),
            "rot": np.concatenate(buckets["rot"], axis=0),
            "lp": np.concatenate(buckets["lp"], axis=0),
            "r0": r0,
            "counts": _taxel_counts(side),
        }
    return adjusted


def _initial_thumb(side: str, q_flat: np.ndarray) -> _Thumb:
    p, r = sdk.palm_points(side, q_flat)
    cmc_k, mcp_k, ip_k, tip_k = sdk.palm_keypoints(side, q_flat)[1:5]
    dirs, dorsal = am.flat_thumb(cmc_k, mcp_k, r[T_DIP])
    lens = [
        THUMB_METACARPAL_NOMINAL_M,
        float(np.linalg.norm(ip_k - mcp_k)),
        float(np.linalg.norm(tip_k - ip_k)),
    ]
    pts = [mcp_k - lens[0] * dirs[0]]
    for n in range(3):
        pts.append(pts[-1] + lens[n] * dirs[n])
    pf = np.stack(pts, 0)
    q2 = np.array(q_flat, float)
    q2[16] += 0.2
    _, r2 = sdk.palm_points(side, q2)
    h = r2[T_DIP] @ r[T_DIP].T
    axis = am.unit(np.array([h[2, 1] - h[1, 2], h[0, 2] - h[2, 0], h[1, 0] - h[0, 1]]))
    ip = p[T_DIP] + np.dot(pf[2] - p[T_DIP], axis) * axis
    return _Thumb(
        cmc=pf[0].tolist(),
        m_pip=(r[T_PIP].T @ (pf[1] - p[T_PIP])).tolist(),
        ip_dip=(r[T_DIP].T @ (ip - p[T_DIP])).tolist(),
        tip_dip=(r[T_DIP].T @ (pf[3] - p[T_DIP])).tolist(),
        l0=float(np.linalg.norm(pf[1] - pf[0])),
        p_cmp=p[T_CMP],
        offsets=[
            r[a].T @ (p[b] - p[a])
            for a, b in zip(am.THUMB_CHAIN[:-1], am.THUMB_CHAIN[1:])
        ],
        r_flat=r[[T_CMR, T_PIP, T_DIP]],
        dorsal=[dorsal[n] for n in range(3)],
    )


def _fit_fingers(
    adjusted: dict[str, dict], plane_x_m: float, finger_taxel_weight: float
) -> dict[str, list[_Finger]]:
    fingers: dict[str, list[_Finger]] = {"left": [], "right": []}
    for k, xr_chain in enumerate(OPENXR_FINGER_CHAINS):
        links = am.FINGER_LINKS[k]
        fl_l, fl_r = (
            adjusted["left"]["ref_flat"][list(xr_chain)],
            adjusted["right"]["ref_flat"][list(xr_chain)],
        )
        l_nom = adjusted["left"]["ref_finger_lens"][k].copy()
        th_nom = 0.5 * (-_yaw(fl_l[3] - fl_l[0]) + _yaw(fl_r[3] - fl_r[0]))
        ty_nom = 0.5 * (-float(fl_l[3, 1]) + float(fl_r[3, 1]))
        tz_nom = 0.5 * (float(fl_l[3, 2]) + float(fl_r[3, 2]))
        mcp_y_nom = ty_nom - float(l_nom.sum()) * float(np.sin(th_nom))
        x0 = np.array([th_nom, *l_nom, ty_nom, tz_nom])
        f_objs = {
            s: _Finger(
                _sgn(s) * th_nom,
                l_nom.tolist(),
                [plane_x_m, _sgn(s) * ty_nom, tz_nom],
                adjusted[s]["r0"][links],
            )
            for s in SIDES
        }

        def set_f(x, f_objs=f_objs):
            for s in SIDES:
                f_objs[s].theta = float(_sgn(s) * x[0])
                f_objs[s].lengths = [float(v) for v in x[1:4]]
                f_objs[s].tip_flat = [plane_x_m, float(_sgn(s) * x[4]), float(x[5])]

        def fres(
            x,
            xr_chain=xr_chain,
            links=links,
            x0=x0,
            mcp_y_nom=mcp_y_nom,
            f_objs=f_objs,
            set_f=set_f,
        ):
            set_f(x)
            out = []
            for s in SIDES:
                d, f = adjusted[s], f_objs[s]
                ref_c = d["ref_palm"][:, list(xr_chain)]
                p, _ = _finger_points(f, links, d["rot"])
                tw = d["take_w"]
                sw = (d["static_w"] * tw)[:, None]
                out.append(((p[:, 3] - ref_c[:, 3]) * 800.0 * sw).ravel())
                out.append(((p[:, :3] - ref_c[:, :3]) * 500.0 * sw[:, :, None]).ravel())
                if finger_taxel_weight > 0:
                    pw = np.where(d["grip"], PROX_GRIP_WEIGHT, 1.0)
                    gw = np.where(d["grip"], GRIP_WEIGHT, 1.0)
                    terms, _ = _tax_terms(
                        {b: p[:, b] for b in range(3)},
                        d["lp"],
                        d["rot"],
                        d["r0"],
                        [(links[b], b) for b in range(3)],
                        d["counts"],
                        finger_taxel_weight,
                        weights={links[0]: pw, links[1]: gw, links[2]: gw},
                        frame_w=tw,
                    )
                    out.extend(terms)
            mcp_y = float(x[4]) - float(np.sum(x[1:4])) * float(np.sin(x[0]))
            prior = (
                np.concatenate(
                    [
                        [(x[0] - x0[0]) / np.radians(1.5)],
                        (x[1:4] - x0[1:4]) / PRIOR_LEN_M * 2.5,
                        [(mcp_y - mcp_y_nom) / 0.0015],
                        [(x[5] - x0[5]) / 0.003 * 2.0],
                    ]
                )
                * 4.0
            )
            return np.concatenate(out + [prior])

        lo = np.concatenate([[x0[0] - np.radians(5)], x0[1:4] * 0.90, x0[4:6] - 0.010])
        hi = np.concatenate([[x0[0] + np.radians(5)], x0[1:4] * 1.10, x0[4:6] + 0.010])
        set_f(
            least_squares(
                fres, x0, method="trf", bounds=(lo, hi), loss="soft_l1", f_scale=5.0
            ).x
        )
        for s in SIDES:
            fingers[s].append(f_objs[s])
    return fingers


def _fit_thumb(
    adjusted: dict[str, dict],
    fingers: dict[str, list[_Finger]],
    plane_x_m: float,
    pinch_weight: float,
    pinch_contact_m: float,
    coplanar_weight: float,
    taxel_weight: float,
) -> dict[str, _Thumb]:
    thumbs, tip_tgts, ip_tgts, mcp_tgts, tip_w = {}, {}, {}, {}, {}
    dRs, nail_qs, nail0s, wls, c0s, m0s, tip0s, ip0s = {}, {}, {}, {}, {}, {}, {}, {}
    l_nom = adjusted["left"]["ref_thumb_lens"].copy()

    for s in SIDES:
        d = adjusted[s]
        t_kin = _initial_thumb(s, d["q_flat"])
        ref_th = d["ref_palm"][:, list(OPENXR_THUMB_CHAIN)]
        thumbs[s] = t_kin
        tgt = ref_th[:, 3].copy()
        w = 0.15 * d["static_w"] * d["take_w"]
        n_avg = len(d["rot"]) / max(1, d["n_takes"])
        for k, tip_i in enumerate((10, 15, 20, 25)):
            sel = d["pinch"] == k
            if sel.any():
                ft = _finger_points(fingers[s][k], am.FINGER_LINKS[k], d["rot"][sel])[
                    0
                ][:, 3]
                tgt[sel] = ft + pinch_contact_m * am.unit(
                    d["ref_palm"][sel, 5] - d["ref_palm"][sel, tip_i]
                )
                w[sel] = pinch_weight * np.sqrt(
                    60.0 / (max(10, int(sel.sum())) * n_avg)
                )
        tip_tgts[s], ip_tgts[s], mcp_tgts[s], tip_w[s] = (
            tgt,
            ref_th[:, 2].copy(),
            ref_th[:, 1].copy(),
            w,
        )
        mean_c = np.mean(list(d["counts"].values()))
        wls[s] = {
            lk: taxel_weight * np.sqrt(d["counts"].get(lk, 0) / mean_c)
            for lk in (T_PIP, T_DIP)
        }
        dRs[s] = {lk: d["rot"][:, lk] @ d["r0"][lk].T for lk in (T_PIP, T_DIP)}
        nail0 = np.asarray(t_kin.dorsal[1])
        nail0s[s] = nail0
        nail_qs[s] = (d["rot"][:, T_PIP] @ t_kin.r_flat[1].T) @ nail0
        c0s[s], m0s[s] = np.array(t_kin.cmc), np.array(t_kin.m_pip)
        tip0s[s], ip0s[s] = np.array(t_kin.tip_dip), np.array(t_kin.ip_dip)

    cx0 = 0.5 * (c0s["left"][0] + c0s["right"][0])
    cy0 = 0.5 * (-c0s["left"][1] + c0s["right"][1])
    cz0 = 0.5 * (c0s["left"][2] + c0s["right"][2])
    x0 = np.concatenate(
        [
            [cx0, cy0, cz0, l_nom[0]],
            m0s["left"],
            tip0s["left"],
            ip0s["left"],
            m0s["right"],
            tip0s["right"],
            ip0s["right"],
        ]
    )
    lo, hi = np.full_like(x0, -np.inf), np.full_like(x0, np.inf)
    lo[:4] = [plane_x_m - 0.002, 0.012, 0.036, 0.042]
    hi[:4] = [max(plane_x_m + 0.018, cx0 + 0.005), 0.032, 0.052, 0.052]

    def set_t(x):
        cx, cy, cz, l0 = x[:4]
        for idx, s in enumerate(SIDES):
            off = 4 + 9 * idx
            thumbs[s].cmc = [float(cx), float(_sgn(s) * cy), float(cz)]
            thumbs[s].l0 = float(l0)
            thumbs[s].m_pip = [float(v) for v in x[off : off + 3]]
            thumbs[s].tip_dip = [float(v) for v in x[off + 3 : off + 6]]
            thumbs[s].ip_dip = [float(v) for v in x[off + 6 : off + 9]]

    def tres(x):
        set_t(x)
        out, pfs, lens_lr = [], {}, {}
        for s in SIDES:
            d, tk = adjusted[s], thumbs[s]
            tw, tw2 = d["take_w"], d["take_w"] ** 2
            p, u = _thumb_points(tk, d["rot"])
            pf, uf = _thumb_points(tk, d["r0"][None, :21])
            pf, uf = pf[0], [v[0] for v in uf]
            pfs[s], lens_lr[s] = pf, np.linalg.norm(np.diff(pf, axis=0), axis=1)
            for lk, b in ((T_PIP, 1), (T_DIP, 2)):
                a_loc = np.einsum("mji,mj->mi", dRs[s][lk], p[:, b] - d["lp"][:, lk])
                c_loc = (a_loc * tw2[:, None]).sum(0) / tw2.sum()
                out.append(((a_loc - c_loc) * tw[:, None] * 1000 * wls[s][lk]).ravel())
            out.append(((p[:, 3] - tip_tgts[s]) * 1000 * tip_w[s][:, None]).ravel())
            np_w = ((d["pinch"] < 0) * d["static_w"] * tw)[:, None] * 150.0
            out.append(((p[:, 2] - ip_tgts[s]) * np_w).ravel())
            out.append(((p[:, 1] - mcp_tgts[s]) * np_w).ravel())
            out.append((pf[[1, 2, 3], 0] - plane_x_m) * 1000 * coplanar_weight)
            out.append((lens_lr[s] - l_nom) * 5000.0)
            f1, a1 = _bend_deg(uf[0], uf[1], nail0s[s])
            f2, a2 = _bend_deg(uf[1], uf[2], nail0s[s])
            out.append(np.array([f1 - 8.0, a1, f2 - 4.0, a2]) * 1.5)
            ef = -(nail_qs[s] - np.sum(nail_qs[s] * u[0], 1, keepdims=True) * u[0])
            ef /= np.linalg.norm(ef, axis=1, keepdims=True)
            flex = np.degrees(np.arctan2(np.sum(u[1] * ef, 1), np.sum(u[1] * u[0], 1)))
            out.append(
                np.maximum(0.0, THUMB_ROM_MIN_DEG - flex) * THUMB_ROM_WEIGHT * tw
            )
        out.append((lens_lr["left"] - lens_lr["right"]) * 20000.0)
        pf_mir = pfs["left"].copy()
        pf_mir[:, 1] *= -1.0
        out.append(((pf_mir - pfs["right"]) * 10000.0).ravel())
        out.append(
            np.array(
                [
                    (x[0] - cx0) / 0.008,
                    (x[1] - cy0) / 0.006,
                    (x[2] - cz0) / 0.006,
                    (x[3] - l_nom[0]) / 0.003,
                ]
            )
            * 5.0
        )
        for idx, s in enumerate(SIDES):
            off = 4 + 9 * idx
            out.append(
                np.concatenate(
                    [
                        (x[off : off + 3] - m0s[s]) / 0.006,
                        (x[off + 3 : off + 6] - tip0s[s]) / 0.006,
                        (x[off + 6 : off + 9] - ip0s[s]) / 0.005,
                    ]
                )
                * 4.0
            )
        return np.concatenate(out)

    set_t(least_squares(tres, x0, method="trf", bounds=(lo, hi)).x)
    return thumbs


def fit_symmetric(
    left_paths: list[Path],
    right_paths: list[Path],
    *,
    plane_x_m: float = PLANE_X_M,
    pinch_weight: float = 10.0,
    pinch_contact_m: float = PINCH_CONTACT_M,
    coplanar_weight: float = 3.0,
    taxel_weight: float = 2.0,
    finger_taxel_weight: float = 2.5,
) -> tuple[dict[str, dict], dict[str, dict]]:
    """Fit mirror-symmetric left/right anatomical constants from paired calibration recordings."""
    raws_l = [load_paired_recording(p, "left") for p in left_paths]
    raws_r = [load_paired_recording(p, "right") for p in right_paths]
    adjusted = adjust_reference_trajectories(raws_l, raws_r, plane_x_m=plane_x_m)
    fingers = _fit_fingers(adjusted, plane_x_m, finger_taxel_weight)
    thumbs = _fit_thumb(
        adjusted,
        fingers,
        plane_x_m,
        pinch_weight,
        pinch_contact_m,
        coplanar_weight,
        taxel_weight,
    )

    profiles, reports = {}, {}
    for side in SIDES:
        d, t = adjusted[side], thumbs[side]
        tw = d["take_w"]
        pw, gw = (
            np.where(d["grip"], PROX_GRIP_WEIGHT, 1.0),
            np.where(d["grip"], GRIP_WEIGHT, 1.0),
        )
        bind: dict[int, np.ndarray] = {}
        f_dicts, f_rep = [], {}
        for k, f in enumerate(fingers[side]):
            links = am.FINGER_LINKS[k]
            p = _finger_points(f, links, d["rot"])[0]
            bind.update(
                _tax_terms(
                    {b: p[:, b] for b in range(3)},
                    d["lp"],
                    d["rot"],
                    d["r0"],
                    [(links[b], b) for b in range(3)],
                    d["counts"],
                    taxel_weight,
                    weights={links[0]: pw, links[1]: gw, links[2]: gw},
                    frame_w=tw,
                )[1]
            )
            direction = [0.0, math.sin(f.theta), math.cos(f.theta)]
            length = 0.0
            for bone in f.lengths:
                length += bone
            root = [
                x - length * dr for x, dr in zip(f.tip_flat, direction, strict=True)
            ]
            f_dicts.append(
                {"root": root, "direction": direction, "lengths": list(f.lengths)}
            )
            f_rep[f"finger{k}"] = {
                "lengths_mm": [round(v * 1000, 1) for v in f.lengths]
            }

        p = _thumb_points(t, d["rot"])[0]
        pf = _thumb_points(t, d["r0"][None, :21])[0][0]
        bind.update(
            _tax_terms(
                {1: p[:, 1], 2: p[:, 2]},
                d["lp"],
                d["rot"],
                d["r0"],
                [(T_PIP, 1), (T_DIP, 2)],
                d["counts"],
                taxel_weight,
                frame_w=tw,
            )[1]
        )
        profiles[side] = {
            "side": side,
            "q_flat": [float(v) for v in d["q_flat"]],
            "plane_x": plane_x_m,
            "fingers": f_dicts,
            "thumb": {
                "cmc": t.cmc,
                "m_pip": t.m_pip,
                "ip_dip": t.ip_dip,
                "tip_dip": t.tip_dip,
                "l0": t.l0,
            },
            "taxel_bind": {int(lk): [float(v) for v in c] for lk, c in bind.items()},
        }
        reports[side] = {
            "takes": d["takes"],
            "frames": len(d["rot"]),
            "plane_x_mm": round(plane_x_m * 1000, 1),
            **f_rep,
            "taxel_drift_mm": _taxel_drift(
                fingers[side], t, bind, d["rot"], d["lp"], d["r0"], d["counts"]
            ),
            "thumb": {
                "lengths_mm": [
                    round(float(np.linalg.norm(pf[i + 1] - pf[i])) * 1000, 1)
                    for i in range(3)
                ],
                "cmc_mm": [round(v * 1000, 1) for v in t.cmc],
            },
        }
    return profiles, reports
