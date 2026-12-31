# SPDX-FileCopyrightText: Copyright (c) 2026 mwang259. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys

import numpy as np
import pytest
from repo_paths import repo_root

sys.path.insert(0, str(repo_root() / "src/plugins"))

from dayanglove.receiver import load_frame_type  # noqa: E402


@pytest.fixture
def hand_joints():
    def make(bends=None):
        bends = np.zeros((5, 3)) if bends is None else np.asarray(bends)
        joints = np.zeros((21, 3))
        for finger, start in enumerate((1, 5, 9, 13, 17)):
            mcp = np.array(
                [
                    (0.045, 0.022, 0, -0.022, -0.044)[finger],
                    0.025 if finger == 0 else 0.06,
                    0,
                ]
            )
            joints[start] = mcp
            forward = mcp / np.linalg.norm(mcp)
            angle = 0.0
            for segment, length in enumerate((0.04, 0.025, 0.018)):
                angle += bends[finger, segment]
                direction = forward * np.cos(angle) + np.array([0, 0, 1]) * np.sin(
                    angle
                )
                joints[start + segment + 1] = (
                    joints[start + segment] + length * direction
                )
        return joints

    return make


@pytest.fixture
def make_frame(hand_joints):
    frame_type = load_frame_type()

    def make(sequence=1, hand=2, **changes):
        values = dict(
            schema_version=1,
            glove_id="R-TEST" if hand == 2 else "L-TEST",
            hand=hand,
            frame_number=sequence,
            output_sequence=sequence,
            session_id="session-a",
            mirror_x=hand == 1,
            pose_valid=True,
            mano_pose45=np.zeros(45),
            joints21_xyz_m=hand_joints().ravel(),
            palm_adc=np.arange(210),
            pose_source="model_replay",
            simulation=True,
            identity_source="recording",
            pose_id="open",
        )
        values.update(changes)
        return frame_type(**values)

    return make
