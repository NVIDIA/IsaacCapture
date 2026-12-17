# SPDX-FileCopyrightText: Copyright (c) 2026 BrainCo. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ctypes binding to the RevoHuman C SDK 0.1.3 hand FK (the library the IsaacCapture plugin installs)."""

from __future__ import annotations

import ctypes as C
import os

import numpy as np

from pathlib import Path

# Default: the C SDK the plugin installs (cmake --install build --component revohuman); override with REVOHUMAN_LIB.
_REPO = Path(__file__).resolve().parents[5]
LIB = os.environ.get(
    "REVOHUMAN_LIB", str(_REPO / "install/plugins/revohuman/librevohuman.so.0.1.3")
)
JOINTS = 21
POINTS = 27
KEYPOINTS = 22
LEFT, RIGHT = 1, 2
MODEL_DV1 = 1
POINTS_VERSION = 1  # RH_HAND_POINTS_VERSION the point order below is written for
KEYPOINTS_VERSION = 1  # RH_HAND_KEYPOINTS_VERSION
# rh_hand_points order (RH_HAND_POINTS_VERSION 1)
(
    I_DIP, I_PIP, I_MCP, I_MPR, M_DIP, M_PIP, M_MCP, M_MPR, R_DIP, R_PIP, R_MCP, R_MPR, L_DIP, L_PIP, L_MCP, L_MPR,
    T_DIP, T_PIP, T_MCP, T_CMR, T_CMP, I_TIP, M_TIP, R_TIP, L_TIP, T_TIP, PALM_LINK,
) = range(POINTS)  # fmt: skip


class LinkPose(C.Structure):
    _fields_ = [("p", C.c_double * 3), ("r", C.c_double * 9)]


class HandPoints(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("points_version", C.c_uint32),
        ("model", C.c_int32),
        ("hand", C.c_int32),
        ("seq", C.c_uint64),
        ("generation", C.c_uint32),
        ("position_valid_mask", C.c_uint32),
        ("orientation_valid_mask", C.c_uint32),
        ("frame_flags", C.c_uint32),
        ("sample_wall_ns", C.c_int64),
        ("sample_mono_ns", C.c_int64),
        ("points", LinkPose * POINTS),
    ]


class HandKeypoints(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("keypoints_version", C.c_uint32),
        ("model", C.c_int32),
        ("hand", C.c_int32),
        ("valid_mask", C.c_uint32),
        ("reserved", C.c_uint32),
        ("points", (C.c_double * 3) * KEYPOINTS),
        ("palm_r", C.c_double * 9),
    ]


class HandModelInfo(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("model", C.c_int32),
        ("name", C.c_char * 16),
        ("urdf_sha256", C.c_char * 65),
        ("version", C.c_uint32),
        ("tip_lengths", C.c_double * 5),
        ("tip_source", C.c_char * 48),
    ]


class Taxel(C.Structure):
    _fields_ = [
        ("p", C.c_double * 3),
        ("n", C.c_double * 3),
        ("link", C.c_uint32),
        ("reserved", C.c_uint32),
    ]


class TaxelLayout(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("layout_version", C.c_uint32),
        ("model", C.c_int32),
        ("hand", C.c_int32),
        ("count", C.c_uint32),
        ("source", C.c_char * 48),
        ("taxels", Taxel * 350),
    ]


_lib = C.CDLL(LIB)
_lib.rh_hand_points.argtypes = [
    C.c_int32,
    C.c_int32,
    C.POINTER(C.c_double),
    C.c_uint32,
    C.POINTER(HandPoints),
]
_lib.rh_hand_points.restype = C.c_int32
_lib.rh_hand_keypoints.argtypes = [
    C.c_int32,
    C.c_int32,
    C.POINTER(C.c_double),
    C.c_uint32,
    C.POINTER(HandKeypoints),
]
_lib.rh_hand_keypoints.restype = C.c_int32
_lib.rh_hand_model_info.argtypes = [C.c_int32, C.POINTER(HandModelInfo)]
_lib.rh_hand_model_info.restype = C.c_int32
_lib.rh_hand_model_taxel_layout.argtypes = [
    C.c_int32,
    C.c_int32,
    C.c_uint32,
    C.POINTER(TaxelLayout),
]
_lib.rh_hand_model_taxel_layout.restype = C.c_int32

_q = (C.c_double * JOINTS)()
_hp = HandPoints()
_hp.struct_size = C.sizeof(HandPoints)
_kp = HandKeypoints()
_kp.struct_size = C.sizeof(HandKeypoints)
ALL = (1 << JOINTS) - 1


def hand_code(side: str) -> int:
    return LEFT if side == "left" else RIGHT


def points(side: str, q) -> tuple[np.ndarray, np.ndarray]:
    """27 SDK points: positions (27,3) and rotations (27,3,3) in tracker_link."""
    for i in range(JOINTS):
        _q[i] = float(q[i])
    rc = _lib.rh_hand_points(MODEL_DV1, hand_code(side), _q, ALL, C.byref(_hp))
    if rc != 0 or _hp.points_version != POINTS_VERSION:
        raise RuntimeError(
            f"rh_hand_points rc={rc}, points_version={_hp.points_version}"
        )
    buf = np.ctypeslib.as_array(_hp.points).view(np.float64).reshape(POINTS, 12)
    return buf[:, :3].copy(), buf[:, 3:].reshape(POINTS, 3, 3).copy()


def keypoints(side: str, q) -> tuple[np.ndarray, np.ndarray]:
    """22 SDK nominal human keypoints (tracker_link) and the palm frame rotation."""
    for i in range(JOINTS):
        _q[i] = float(q[i])
    rc = _lib.rh_hand_keypoints(MODEL_DV1, hand_code(side), _q, ALL, C.byref(_kp))
    if rc != 0 or _kp.keypoints_version != KEYPOINTS_VERSION:
        raise RuntimeError(
            f"rh_hand_keypoints rc={rc}, keypoints_version={_kp.keypoints_version}"
        )
    pts = np.array([[_kp.points[i][j] for j in range(3)] for i in range(KEYPOINTS)])
    return pts, np.array(list(_kp.palm_r)).reshape(3, 3)


def palm_points(side: str, q) -> tuple[np.ndarray, np.ndarray]:
    """27 SDK points in palm_link: positions (27,3) and rotations (27,3,3)."""
    p, r = points(side, q)
    to_palm = r[PALM_LINK].T
    return (p - p[PALM_LINK]) @ to_palm.T, np.einsum("ij,njk->nik", to_palm, r)


def palm_keypoints(side: str, q) -> np.ndarray:
    """22 SDK keypoints (22,3) in palm_link."""
    p, r = points(side, q)
    k, _ = keypoints(side, q)
    return (k - p[PALM_LINK]) @ r[PALM_LINK]


def hand_model_info(model: int = MODEL_DV1) -> dict:
    """Query the C SDK hand model metadata, including its URDF SHA-256."""
    info = HandModelInfo()
    info.struct_size = C.sizeof(info)
    rc = _lib.rh_hand_model_info(model, C.byref(info))
    if rc != 0 or info.version != 1:
        raise RuntimeError(f"rh_hand_model_info rc={rc}, version={info.version}")
    return {
        "model": info.name.decode(),
        "urdf_sha256": info.urdf_sha256.decode(),
        "tip_lengths_m": list(info.tip_lengths),
        "tip_source": info.tip_source.decode(),
    }


def taxel_layout(
    side: str, count: int = 241, model: int = MODEL_DV1
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Return (links, positions, normals, source) for the SDK tactile layout."""
    layout = TaxelLayout()
    layout.struct_size = C.sizeof(layout)
    rc = _lib.rh_hand_model_taxel_layout(model, hand_code(side), count, C.byref(layout))
    if rc != 0:
        raise RuntimeError(f"rh_hand_model_taxel_layout rc={rc}")
    n = layout.count
    links = np.array([int(layout.taxels[i].link) for i in range(n)], dtype=int)
    pos = np.array([[layout.taxels[i].p[j] for j in range(3)] for i in range(n)])
    nrm = np.array([[layout.taxels[i].n[j] for j in range(3)] for i in range(n)])
    return links, pos, nrm, layout.source.decode()
