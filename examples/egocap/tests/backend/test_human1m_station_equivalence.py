# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The live controller-to-glove transform equals the converter's documented legacy formula.

The converter rebuilds ``inverse([R|t]) @ R_corr @ Rz(z_deg) @ Ry(flip)`` on controller poses conjugated into
forward-left-up axes. The live path works on recorded OpenXR poses, so its joints must equal the legacy joints
up to the one world-axis turn ``P`` (OpenXR from forward-left-up).
"""

import numpy as np
from scipy.spatial.transform import Rotation

from egocap.calibration.files import write_json
from egocap.calibration.frames import R_OPENXR_FROM_FLU, homogeneous, openxr_poses_to_flu
from egocap.calibration.wrist_offset import SIDES, WristOffset, offsets_record
from egocap_web.human1m_station import glove_offsets

#: The legacy joint frame the converter's delivery states: a quarter turn about Z per side, a half turn about Y.
Z_DEG = {"left": 90.0, "right": -90.0}
FLIP_DEG = (0.0, 180.0, 0.0)
P = homogeneous(R_OPENXR_FROM_FLU, np.zeros(3))


def _legacy(record: dict, side: str) -> np.ndarray:
    """The converter's formula (its ``_legacy_wrist_offsets``) for one side of a saved file."""
    entry = record[side]
    base = homogeneous(
        np.asarray(entry[f"hand_{side}_pico_rotation"]), np.asarray(entry[f"hand_{side}_pico_translation"])
    )
    correction = homogeneous(
        Rotation.from_euler("xyz", record[f"corr_{side}_deg"], degrees=True).as_matrix(), np.zeros(3)
    )
    joint = homogeneous(
        Rotation.from_euler("xyz", [0.0, 0.0, Z_DEG[side]], degrees=True).as_matrix()
        @ Rotation.from_euler("xyz", FLIP_DEG, degrees=True).as_matrix(),
        np.zeros(3),
    )
    return np.linalg.inv(base) @ correction @ joint


def _random_pose(rng) -> np.ndarray:
    return homogeneous(Rotation.random(random_state=rng).as_matrix(), rng.uniform(-1, 1, 3))


def test_live_glove_transform_matches_the_legacy_formula_up_to_the_world_axis_turn(tmp_path):
    rng = np.random.default_rng(3)
    offsets = {
        side: WristOffset(tuple(rng.uniform(-90, 90, 3)), tuple(rng.uniform(-0.05, 0.05, 3))) for side in SIDES
    }
    record = offsets_record(offsets, n_samples=10)
    path = tmp_path / "wrist_calibration_offsets.json"
    # The live reader takes the file as written, so the comparison goes through the saved bytes.
    write_json(path, record)
    live, _ = glove_offsets(path)
    for side in SIDES:
        legacy = _legacy(record, side)
        for _ in range(20):
            controller, local = _random_pose(rng), _random_pose(rng)
            via_live = controller @ live[side] @ local
            via_legacy = P @ (openxr_poses_to_flu(controller) @ legacy @ local)
            np.testing.assert_allclose(via_live[:3, :3], via_legacy[:3, :3], rtol=0, atol=1e-9)
            np.testing.assert_allclose(via_live[:3, 3], via_legacy[:3, 3], rtol=0, atol=1e-9)
