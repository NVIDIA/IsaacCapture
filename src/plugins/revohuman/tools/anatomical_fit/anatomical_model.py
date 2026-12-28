# SPDX-FileCopyrightText: Copyright (c) 2026 BrainCo. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reference implementation of the anatomical hand mapping, the one mapping of the plugin for PTV1 and P1.

A fixed human skeleton driven by the exo link rotations:

* Every bone turns with the exo link riding it, relative to the flat pose q*:
  dR_l = R_l(q) R_l(q*)^T (index..little: MCP / PIP / DIP link -> proximal / intermediate / distal;
  thumb: PIP / DIP link -> proximal / distal).
* The roots are fixed in the palm (four MCPs, the thumb CMC) and every bone length is a constant; nothing is placed
  by a point fixed on an exo link, so no bone length changes with the pose.
* Thumb metacarpal: from the fixed CMC towards the MCP point carried by the exo PIP link. The CMC is the functional
  centre of rotation around which that MCP point moves (the metacarpal is a rigid bone); the metacarpal is the bone
  of constant length pointing at it. Proximal phalanx rigid in the PIP link frame, distal in the DIP link frame.
* Taxels: static LBS, one joint per taxel (the joint of the bone its SDK link rides), bound at q*. Per-link static
  bind offsets c_l (``taxel_bind``) align the skeleton-bound taxels with the SDK exoskeleton taxels across motion;
  the residual is d_l(q) = (P_j(q) - p_l(q)) - dR_l(q) c_l, one vector per link.

Constants: the fitted constants are read directly from ``core/anatomical_calibration.inc`` (single source of truth),
written by ``calibrate_anatomical.py`` (README.md gives the generator, the recordings and the scope of each).
Everything else is read from the C SDK hand model at q* (``sdk_geometry``), exactly as the plugin does at start-up.
``export_fixture.py`` writes the C++ parity fixture from this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

import sdk
from sdk import (
    I_DIP, I_MCP, I_PIP, L_DIP, L_MCP, L_PIP, M_DIP, M_MCP, M_PIP, R_DIP, R_MCP, R_PIP,
    T_CMP, T_CMR, T_DIP, T_MCP, T_PIP,
)  # fmt: skip

HERE = Path(__file__).resolve().parent
CALIBRATION_INC = HERE.parents[1] / "core" / "anatomical_calibration.inc"
FINGER_LINKS = [
    [I_MCP, I_PIP, I_DIP],
    [M_MCP, M_PIP, M_DIP],
    [R_MCP, R_PIP, R_DIP],
    [L_MCP, L_PIP, L_DIP],
]
THUMB_CHAIN = [T_CMP, T_CMR, T_MCP, T_PIP, T_DIP]
TAXEL_LINKS = (2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, 17, 16)
FINGER_BASE = [7, 12, 17, 22]  # OpenXR PROXIMAL of index..little
METACARPAL = [6, 11, 16, 21]
THUMB_JOINTS = [2, 3, 4, 5]  # METACARPAL (CMC), PROXIMAL (MCP), DISTAL (IP), TIP
META_LENGTHS = [0.065, 0.062, 0.057, 0.052]
DORSAL = np.array([-1.0, 0.0, 0.0])
KEY_WRIST, KEY_THUMB_CMC, KEY_THUMB_MCP = 0, 1, 2  # rh_hand_keypoints order
# The flat thumb the dorsal directions are taken on: MCP and IP flexed this far toward the palm (fixed, not fitted).
THUMB_MCP_FLEXION, THUMB_IP_FLEXION = np.radians(10.0), np.radians(5.0)
WRIST_AXES = np.array([0, -1, 0, -1, 0, 0, 0, 0, -1], float).reshape(3, 3)
# SDK link -> OpenXR joint its taxels bind to (the joint at the base of the bone the link rides)
LINK_JOINT = {I_MCP: 7, I_PIP: 8, I_DIP: 9, M_MCP: 12, M_PIP: 13, M_DIP: 14, R_MCP: 17, R_PIP: 18, R_DIP: 19,
              L_MCP: 22, L_PIP: 23, L_DIP: 24, T_PIP: 3, T_DIP: 4}  # fmt: skip
SDK_THUMB_FIELDS = ("p_cmp", "offsets", "r_flat", "dorsal")

_NUM_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
_HASH_RE = re.compile(r'kCalibratedSdkModelHash\s*=\s*"([0-9a-fA-F]+)"')


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def frames_zy(z, y):
    """columns x, y, z with z along @p z and y the part of @p y orthogonal to it (plugin hand_math::frame)"""
    z = unit(z)
    y = unit(y - np.sum(y * z, -1, keepdims=True) * z)
    return np.stack([np.cross(y, z), y, z], -1)


def quaternions(m):
    """rotation matrices (..., 3, 3) -> quaternions (..., 4) xyzw, w >= 0"""
    m = np.asarray(m)
    flat = m.reshape(-1, 3, 3)
    out = np.empty((len(flat), 4))
    for n, r in enumerate(flat):
        t = np.trace(r)
        if t > 0:
            s = 2 * np.sqrt(t + 1)
            q = [
                (r[2, 1] - r[1, 2]) / s,
                (r[0, 2] - r[2, 0]) / s,
                (r[1, 0] - r[0, 1]) / s,
                s / 4,
            ]
        else:
            i = int(np.argmax(np.diag(r)))
            j, k = (i + 1) % 3, (i + 2) % 3
            s = 2 * np.sqrt(1 + r[i, i] - r[j, j] - r[k, k])
            q = [0.0] * 4
            q[i] = s / 4
            q[j] = (r[j, i] + r[i, j]) / s
            q[k] = (r[k, i] + r[i, k]) / s
            q[3] = (r[k, j] - r[j, k]) / s
        q = np.asarray(q)
        out[n] = q if q[3] >= 0 else -q
    return out.reshape(m.shape[:-2] + (4,))


def parse_calibration_inc(
    path: Path = CALIBRATION_INC,
) -> tuple[str, dict[str, dict]]:
    """Parse ``core/anatomical_calibration.inc`` into (calibrated_sdk_sha, {side: profile_dict})."""
    text = Path(path).read_text(encoding="utf-8")
    m_hash = _HASH_RE.search(text)
    if m_hash is None:
        raise ValueError(f"{path}: missing kCalibratedSdkModelHash")
    sdk_sha = m_hash.group(1)

    profiles: dict[str, dict] = {}
    for side in ("left", "right"):
        pat = re.compile(
            rf"constexpr\s+AnatomicalFit\s+kAnatomical{side.title()}\s*\{{(.*?)\n\}};",
            re.DOTALL,
        )
        match = pat.search(text)
        if match is None:
            raise ValueError(f"{path}: missing kAnatomical{side.title()}")
        nums = [float(x) for x in _NUM_RE.findall(match.group(1))]
        # 21 q_flat + 4*(3 root + 3 direction + 3 lengths) + 13 thumb + 1 plane_x + 14*(1 link + 3 offset)
        if len(nums) != 127:
            raise ValueError(
                f"{path}: expected 127 numbers in kAnatomical{side.title()}, got {len(nums)}"
            )
        fingers = []
        for k in range(4):
            off = 21 + 9 * k
            fingers.append(
                {
                    "root": nums[off : off + 3],
                    "direction": nums[off + 3 : off + 6],
                    "lengths": nums[off + 6 : off + 9],
                }
            )
        thumb = {
            "cmc": nums[57:60],
            "m_pip": nums[60:63],
            "ip_dip": nums[63:66],
            "tip_dip": nums[66:69],
            "l0": nums[69],
        }
        taxel_bind: dict[int, list[float]] = {}
        for i in range(14):
            off = 71 + 4 * i
            taxel_bind[round(nums[off])] = nums[off + 1 : off + 4]
        if sorted(taxel_bind) != sorted(TAXEL_LINKS):
            raise ValueError(
                f"{path}: unexpected taxel links in kAnatomical{side.title()}"
            )
        profiles[side] = {
            "side": side,
            "q_flat": nums[0:21],
            "plane_x": nums[70],
            "fingers": fingers,
            "thumb": thumb,
            "taxel_bind": taxel_bind,
        }
    return sdk_sha, profiles


@dataclass
class Model:
    side: str
    q_flat: np.ndarray
    plane_x: float
    wrist: np.ndarray
    fingers: list  # dicts: root, direction, lengths, r_flat (or theta, tip_flat, lengths, r_flat)
    thumb: dict  # cmc, m_pip, ip_dip, tip_dip, l0, p_cmp, offsets, r_flat, dorsal
    taxel_bind: dict  # {SDK link: c_l (3,)} palm_link at q*

    @staticmethod
    def from_profile(profile: dict) -> "Model":
        """Complete a fitted profile dictionary with the C SDK hand model geometry at q*."""
        side = profile["side"]
        q_flat = np.asarray(profile["q_flat"], float)
        geometry = sdk_geometry(side, q_flat)
        fingers = [
            {**f, "r_flat": r_flat}
            for f, r_flat in zip(
                profile["fingers"], geometry["finger_r_flat"], strict=True
            )
        ]
        thumb = {**profile["thumb"], **{k: geometry[k] for k in SDK_THUMB_FIELDS}}
        return Model(
            side,
            q_flat,
            float(profile["plane_x"]),
            geometry["wrist"],
            fingers,
            thumb,
            {int(k): np.asarray(v, float) for k, v in profile["taxel_bind"].items()},
        )

    @staticmethod
    def load_inc(side: str, path: Path = CALIBRATION_INC) -> "Model":
        """Load the fitted constants of @p side directly from ``core/anatomical_calibration.inc``."""
        _, profiles = parse_calibration_inc(path)
        return Model.from_profile(profiles[side])

    @staticmethod
    def default(side: str) -> "Model":
        return Model.load_inc(side, CALIBRATION_INC)


def flat_thumb(cmc, mcp, dip) -> tuple[np.ndarray, np.ndarray]:
    """the flat thumb at q*: bone directions (3,3) of metacarpal, proximal, distal (metacarpal along the CMC -> MCP
    keypoints, then THUMB_MCP_FLEXION and THUMB_IP_FLEXION toward the palm) and their dorsal (nail) directions (3,3),
    the nail of the SDK DIP link rotation @p dip made orthogonal to each bone"""
    d1 = unit(mcp - cmc)
    nail = dip @ DORSAL
    nail = unit(nail - np.dot(nail, d1) * d1)
    axis = unit(np.cross(d1, nail))

    def flexed(d, angle):
        return unit(
            d * np.cos(angle)
            + np.cross(axis, d) * np.sin(angle)
            + axis * np.dot(axis, d) * (1 - np.cos(angle))
        )

    # Positive flexion turns toward the palm.
    if np.dot(flexed(d1, THUMB_MCP_FLEXION) - d1, nail) > 0:
        axis = -axis
    d2 = flexed(d1, THUMB_MCP_FLEXION)
    d3 = flexed(d2, THUMB_IP_FLEXION)
    dirs = (d1, d2, d3)
    return np.stack(dirs), np.stack([unit(nail - np.dot(nail, d) * d) for d in dirs])


def sdk_geometry(side: str, q_flat) -> dict:
    """The SDK hand model geometry at q* that completes the fitted constants (plugin: anatomical.cpp complete()):
    finger link rotations, thumb link origins / offsets / rotations, thumb dorsal directions, the wrist keypoint."""
    p, r = sdk.palm_points(side, q_flat)
    k = sdk.palm_keypoints(side, q_flat)
    return {
        "finger_r_flat": [[r[link] for link in links] for links in FINGER_LINKS],
        "p_cmp": p[T_CMP],
        "offsets": [
            r[a].T @ (p[b] - p[a]) for a, b in zip(THUMB_CHAIN[:-1], THUMB_CHAIN[1:])
        ],
        "r_flat": [r[T_CMR], r[T_PIP], r[T_DIP]],
        "dorsal": flat_thumb(k[KEY_THUMB_CMC], k[KEY_THUMB_MCP], r[T_DIP])[1],
        "wrist": k[KEY_WRIST],
    }


def finger_root(f: dict) -> tuple[np.ndarray, np.ndarray]:
    if "root" in f and "direction" in f:
        return np.asarray(f["root"], float), np.asarray(f["direction"], float)
    d = np.array([0.0, np.sin(f["theta"]), np.cos(f["theta"])])
    length = 0.0
    for bone in f["lengths"]:
        length += bone
    return np.asarray(f["tip_flat"], float) - length * d, d


def thumb_chain(t: dict, r) -> tuple[np.ndarray, np.ndarray, list, list]:
    """thumb [CMC, MCP, IP, TIP] (4,3) palm_link, bone directions, dorsal directions; r: (21|27,3,3)"""
    p = np.asarray(t["p_cmp"], float)
    origin = {}
    for (a, b), o in zip(zip(THUMB_CHAIN[:-1], THUMB_CHAIN[1:]), t["offsets"]):
        p = p + r[a] @ np.asarray(o)
        origin[b] = p
    rf = np.asarray(t["r_flat"])  # CMR, PIP, DIP at q*
    cmc = np.asarray(t["cmc"], float)
    exo_mcp = origin[T_PIP] + r[T_PIP] @ np.asarray(t["m_pip"])
    u0 = unit(exo_mcp - cmc)
    mcp = cmc + t["l0"] * u0
    ip_in_pip = rf[1].T @ rf[2] @ np.asarray(t["ip_dip"])
    ip = mcp + r[T_PIP] @ (
        np.asarray(t["offsets"][3]) + ip_in_pip - np.asarray(t["m_pip"])
    )
    tip = ip + r[T_DIP] @ (np.asarray(t["tip_dip"]) - np.asarray(t["ip_dip"]))
    rel = [r[T_CMR] @ rf[0].T, r[T_PIP] @ rf[1].T, r[T_DIP] @ rf[2].T]
    dorsal = [rel[n] @ np.asarray(t["dorsal"][n]) for n in range(3)]
    return (
        np.stack([cmc, mcp, ip, tip]),
        exo_mcp,
        [u0, unit(ip - mcp), unit(tip - ip)],
        dorsal,
    )


def joints_palm(m: Model, r) -> tuple[np.ndarray, np.ndarray]:
    """26 OpenXR joint positions (26,3) and frames (26,3,3) in palm_link; r: SDK rotations in palm_link"""
    pos = np.zeros((26, 3))
    rot = np.tile(np.eye(3), (26, 1, 1))
    palm_axes = WRIST_AXES
    w_plane = np.array([m.plane_x, m.wrist[1], m.wrist[2]])
    pos[1], rot[1] = m.wrist, palm_axes
    roots = [finger_root(f) for f in m.fingers]
    mid_base = roots[1][0] - META_LENGTHS[1] * unit(roots[1][0] - w_plane)
    pos[0], rot[0] = 0.5 * (mid_base + roots[1][0]), palm_axes
    for k, (f, (root, d)) in enumerate(zip(m.fingers, roots)):
        base = root - META_LENGTHS[k] * unit(root - w_plane)
        pos[METACARPAL[k]], rot[METACARPAL[k]] = base, frames_zy(base - root, DORSAL)
        at = root
        for n in range(3):
            rel = r[FINGER_LINKS[k][n]] @ np.asarray(f["r_flat"][n]).T
            u = rel @ d
            frame = frames_zy(-u, rel @ DORSAL)
            pos[FINGER_BASE[k] + n], rot[FINGER_BASE[k] + n] = at, frame
            at = at + f["lengths"][n] * u
        pos[FINGER_BASE[k] + 3], rot[FINGER_BASE[k] + 3] = at, frame
    p, _, u, dorsal = thumb_chain(m.thumb, r)
    for j in range(4):
        bone = min(j, 2)
        pos[THUMB_JOINTS[j]], rot[THUMB_JOINTS[j]] = (
            p[j],
            frames_zy(-u[bone], dorsal[bone]),
        )
    return pos, rot


def to_wrist(m: Model, pos, rot=None):
    """palm_link -> the injected WRIST frame (origin m.wrist, axes WRIST_AXES)"""
    p = (np.asarray(pos) - m.wrist) @ WRIST_AXES
    return p if rot is None else (p, WRIST_AXES.T @ rot)


def joints(m: Model, q) -> tuple[np.ndarray, np.ndarray]:
    """glove angles (21,) -> OpenXR positions (26,3) and quaternions xyzw (26,4) in the WRIST frame"""
    _, r = sdk.palm_points(m.side, q)
    pos, rot = to_wrist(m, *joints_palm(m, r))
    return pos, quaternions(rot)


def taxels(m: Model, q, layout) -> np.ndarray:
    """skeleton-bound (LBS) taxel positions (n,3) in the WRIST frame; layout = (links, local positions)"""
    # Bound at q*: x_b = P_j(q*) + R_l(q*) t - c_l, so x(q) = P_j(q) + dR_l(q) (R_l(q*) t - c_l).
    links, local = layout
    _, r0 = sdk.palm_points(m.side, m.q_flat)
    _, rl = sdk.palm_points(m.side, q)
    pc, _ = joints_palm(m, rl)
    out = np.empty((len(links), 3))
    for i, (link, t) in enumerate(zip(links, local)):
        j = LINK_JOINT[int(link)]
        dR = rl[link] @ r0[link].T
        out[i] = pc[j] + dR @ (r0[link] @ t - m.taxel_bind[int(link)])
    return to_wrist(m, out)
