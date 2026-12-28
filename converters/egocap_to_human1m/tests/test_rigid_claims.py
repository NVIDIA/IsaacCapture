# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A joint the glove claims is tracked must carry a rigid pose."""

import numpy as np
import pytest

from egocap_to_human1m import rows


def _sample(scale: float = 1.0, claimed: bool = True):
    poses = np.broadcast_to(np.eye(4), (1, 25, 4, 4)).copy()
    poses[0, 3, 3, 3] = scale  # a non-unit homogeneous element
    valid = np.zeros((1, 25), dtype=bool)
    valid[0, 3] = claimed
    return poses, valid


def test_a_rigid_claimed_joint_passes():
    poses, valid = _sample()
    mats, ok = rows._claimed(poses, valid, 0, [3], "left")
    assert ok.all() and mats.shape == (1, 4, 4)


def test_a_non_rigid_claimed_joint_blocks():
    poses, valid = _sample(scale=2.0)
    with pytest.raises(rows.MissingEvidence, match="not a rigid pose"):
        rows._claimed(poses, valid, 0, [3], "left")


def test_a_joint_not_claimed_valid_is_not_inspected():
    poses, valid = _sample(scale=2.0, claimed=False)
    assert not rows._claimed(poses, valid, 0, [3], "left")[1].any()
