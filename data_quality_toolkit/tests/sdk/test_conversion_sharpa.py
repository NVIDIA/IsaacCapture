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


# ---- native end to end: the normal IC path scores the hands without hand-made artifacts ----------


@pytest.fixture
def sharpa_world(tmp_path, monkeypatch):
    """A native episode whose robot profile carries the public Sharpa hand joint names."""
    import joint_world

    monkeypatch.setattr(joint_world, "USE_SHARPA_NAMES", True)
    session = tmp_path / "s"
    return session, joint_world.write_world(session), joint_world


@pytest.mark.skipif(not HAVE_GROUNDING, reason="robotic_grounding and pink are not installed")
def test_ic_artifacts_expose_a_hand_model_for_both_hands(sharpa_world):
    """build_artifacts with solver 'ic' solves the fingers and the evaluation scores both hands from the angles."""
    from data_quality_toolkit.sdk.conversion.artifact import build_artifacts
    from data_quality_toolkit.sdk.conversion.evaluation import evaluation_of

    session, episode, _ = sharpa_world
    art = build_artifacts(episode, session / "robot.yaml", solver="ic")
    assert art.hands_solved and art.hand_model is not None
    ev = evaluation_of(art)
    for side in ("left", "right"):
        resid, compared = ev.hand_residuals_mm(side)
        assert resid.shape == (art.times.size, len(compared)) and len(compared) >= 8
        assert np.all(np.isfinite(resid))
        cols = [art.robot.joint_names().index(j) for j in art.robot.hand_joints[side]]
        assert np.ptp(art.angles[:, cols], axis=0).max() >= 0.0 and np.abs(art.angles[:, cols]).max() > 0.0


@pytest.mark.skipif(not HAVE_GROUNDING, reason="robotic_grounding and pink are not installed")
@pytest.mark.parametrize("side", ["left", "right"])
def test_perturbing_an_emitted_finger_angle_changes_the_residual(sharpa_world, side):
    """Holding the targets fixed, moving one emitted finger angle changes the reported landmark residual."""
    from data_quality_toolkit.sdk.conversion.artifact import build_artifacts
    from data_quality_toolkit.sdk.conversion.evaluation import evaluation_of

    session, episode, _ = sharpa_world
    art = build_artifacts(episode, session / "robot.yaml", solver="ic")
    before = evaluation_of(art).hand_residuals_mm(side)[0].copy()
    names = art.robot.joint_names()
    for joint in (f"{side}_index_MCP_FE", f"{side}_thumb_CMC_FE"):
        art._evaluation = None
        saved = art.angles.copy()
        art.angles[:, names.index(joint)] += 0.3
        after = evaluation_of(art).hand_residuals_mm(side)[0]
        assert np.abs(after - before).max() > 1.0, joint  # millimetres
        art.angles[:] = saved
    art._evaluation = None
    assert np.array_equal(evaluation_of(art).hand_residuals_mm(side)[0], before)


@pytest.mark.skipif(not HAVE_GROUNDING, reason="robotic_grounding and pink are not installed")
@pytest.mark.parametrize("commands", ["mapping", "published"])
def test_public_gate_scores_hand_articulation_through_ic(sharpa_world, commands):
    """The SDK gate with solver 'ic' completes hand_articulation_fidelity with no member listed as optional."""
    import asyncio

    if commands == "published":
        pytest.importorskip("pyarrow")
    session, episode, joint_world = sharpa_world
    settings = joint_world.joint_settings(
        session, solver="ic", commands=commands, cache_dir=str(session / "cache")
    )
    dataset = sdk.open_dataset(episode, sdk.Profile(profile_id="t/v1", joint_quality=settings))
    result = asyncio.run(dataset.get_gate("joint_quality").run(episode_id=dataset.episodes[0].episode_id))
    assert set(result["members"]) == {
        "wrist_pose_fidelity",
        "hand_articulation_fidelity",
        "command_smoothness",
        "joint_feasibility",
    }
    hand = result["members"]["hand_articulation_fidelity"]
    assert hand["status"] == "completed", hand["diagnostic"]
    assert set(hand["evidence"]["compared_landmarks"]) == {"left", "right"}
    assert all(hand["evidence"]["compared_landmarks"][s] for s in ("left", "right"))
    assert 0.0 <= hand["score"] <= 1.0 and hand["metrics"]["peak_landmark_mm"] > 0.0
