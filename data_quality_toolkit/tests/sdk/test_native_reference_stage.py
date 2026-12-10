# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A private reference native episode reproduces its stored stage-frame hand poses from its own calibration.

Skipped unless the episode directory exists (``DQT_NATIVE_REFERENCE`` overrides the default location).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

DEFAULT = Path("/home/gmorgan/github/backup/IsaacTeleop/tmp/calibration-data/yunju-episode-0")
REFERENCE = Path(os.environ.get("DQT_NATIVE_REFERENCE", DEFAULT))

pytestmark = pytest.mark.skipif(not REFERENCE.is_dir(), reason="private native reference episode not present")


@pytest.mark.parametrize("side", ["left", "right"])
def test_stage_joints_follow_the_recorded_chain(side):
    """T_stage_joint = T_stage_aim @ T_controller_manus @ T_coil_wrist @ T_wrist_joint, to numerical precision."""
    zarr = pytest.importorskip("zarr")
    episode = zarr.open_group(str(REFERENCE), mode="r")
    stage = episode["manus_glove"][f"{side}_hand_pose_stage"]
    attrs = dict(stage.attrs)
    aim = np.asarray(episode["pico_controller"][f"{side}_pose"][:])
    hand = np.asarray(episode["manus_glove"][f"{side}_hand_pose"][:])
    predicted = np.einsum(
        "nab,bc,cd,njde->njae",
        aim,
        np.asarray(attrs["T_controller_manus"]),
        np.asarray(attrs["T_coil_wrist"]),
        hand,
    )
    stored = np.asarray(stage[:])
    assert predicted.shape == stored.shape and predicted.shape[1] == 25
    assert np.abs(predicted - stored).max() < 1e-9
