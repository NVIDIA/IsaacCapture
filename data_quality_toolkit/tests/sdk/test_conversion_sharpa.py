# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The public Sharpa hand backend: unavailable without its dependency, and hand angles that follow the fingers."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from data_quality_toolkit import sdk
from data_quality_toolkit.sdk.conversion import solvers
from data_quality_toolkit.sdk.conversion.targets import LANDMARK_NODES

HAVE_GROUNDING = importlib.util.find_spec("robotic_grounding") is not None and importlib.util.find_spec("pink")


def palm_hand(curl: float, toward: float) -> np.ndarray:
    """A 20-landmark hand in the palm frame, index at -z, fingers curling toward ``toward`` * y."""
    out = np.zeros((20, 3))
    for i in range(20):
        if i < 4:
            out[i] = [0.02 + 0.025 * i, toward * 0.01 * curl * i, -0.03 - 0.01 * i]
            continue
        finger, joint = (i - 4) // 4, (i - 4) % 4
        out[i] = [
            0.09 + sum(0.03 * np.cos(curl * m * 0.6) for m in range(joint)),
            toward * sum(0.03 * np.sin(curl * m * 0.6) for m in range(joint)),
            -0.035 + 0.017 * finger,
        ]
    return out


@pytest.mark.skipif(HAVE_GROUNDING, reason="dependency installed")
def test_missing_dependency_is_unavailable_not_a_bad_score():
    """Without robotic_grounding the solver reports the evidence as unavailable and names the extra."""
    with pytest.raises(sdk.EvidenceUnavailable, match="isaaccapture\\[grounding\\]"):
        solvers.make_solver("ic")


def test_landmark_layout_matches_the_adapter():
    """The adapter reorders exactly the 20 named landmarks the targets produce."""
    assert len(LANDMARK_NODES) == 20


@pytest.mark.skipif(not HAVE_GROUNDING, reason="robotic_grounding and pink are not installed")
@pytest.mark.parametrize("side,toward", [("right", 1.0), ("left", -1.0)])
def test_flexed_hand_differs_from_open_hand(side, toward):
    """Open and curled skeletons give different, finite, named angles on both hands."""
    from data_quality_toolkit.sdk.conversion.sharpa import SharpaHandSolver

    hand = SharpaHandSolver()
    assert len(hand.joint_names(side)) == 22
    opened, flexed = hand(palm_hand(0.0, toward), side), hand(palm_hand(1.2, toward), side)
    assert np.all(np.isfinite(opened)) and np.all(np.isfinite(flexed))
    assert int((np.abs(flexed - opened) > 1e-3).sum()) >= 10
    assert (flexed - opened).mean() > 0.1
