# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Joint Quality with the real hand IK; skipped where the optional grounding stack is not installed."""

from __future__ import annotations

import joint_quality_support as S
import pytest

pytest.importorskip("pinocchio")
pytest.importorskip("pink")
pytest.importorskip("robotic_grounding")

ROWS = 12


def gate(tmp_path, scale: float):
    """The gate on a flat open hand, scored at a 25 mm landmark limit with every finger scaled by ``scale``."""

    def edit(gate_file):
        gate_file["landmark_mm"] = 25.0
        gate_file["preprocessing"]["finger_scales"] = dict.fromkeys(
            ("thumb", "index", "middle", "ring", "pinky"), scale
        )

    rig = S.Rig(tmp_path, edit=edit)
    return rig.gate(rig.recording(n=ROWS))


def test_the_real_hand_solves_and_every_member_is_measured(tmp_path):
    result = gate(tmp_path, scale=1.6)
    assert {k: m["status"] for k, m in result["members"].items()} == dict.fromkeys(result["members"], "completed")
    for name in ("wrist_pose_fidelity", "hand_articulation_fidelity", "joint_feasibility"):
        assert result["members"][name]["level"] == 2, name
    hand = result["members"]["hand_articulation_fidelity"]
    assert 0 < hand["metrics"]["peak_landmark_mm"] < 25.0
    assert (
        len(hand["evidence"]["compared_landmarks"]) == 10 and "index_tip" in hand["evidence"]["compared_landmarks"]
    )


def test_a_hand_the_model_cannot_match_fails_articulation_alone(tmp_path):
    result = gate(tmp_path, scale=1.0)
    hand = result["members"]["hand_articulation_fidelity"]
    assert hand["level"] == 0 and hand["metrics"]["peak_landmark_mm"] > 25.0
    assert hand["evidence"]["failing_intervals"]
    for name in ("wrist_pose_fidelity", "joint_feasibility"):
        assert result["members"][name]["level"] == 2, name
    assert result["verdict"] == "Not Ready"
