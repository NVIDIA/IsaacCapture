# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A hand with only its position or only its rotation unavailable keeps every check its remaining data supports."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from support import calibration, metadata, timestamps, values

sys.path.insert(0, str(Path(__file__).parent / "validator"))
from vsupport import open_world  # noqa: E402

POS = "observation.state.hand_left_cam"
ROT = "observation.state.hand_left_cam_rotation"
LEVELS = ("integrity", "capture", "audit")
BAD_ROTATION = np.tile([2.0, 0.0, 0.0, 0.0], (21, 1))
FAR_POSITION = np.full((21, 3), 9.0)


def end_frame(world, unavailable, **override):
    """Write one frame with ``override`` values and end it; ``(accepted, codes)``."""
    episode = world.shard.begin_episode(metadata("ep-1"), calibration(), unavailable_fields=unavailable)
    with episode.begin_frame(0, timestamps(1)[0]) as frame:
        for name, value in {**values(0), **override}.items():
            if name not in unavailable:
                frame.write(name, value)
        accepted = frame.end()
    return accepted, world.rules(None), world


@pytest.mark.parametrize("level", LEVELS)
def test_bad_quaternions_are_refused_when_only_the_position_is_unavailable(tmp_path, level):
    accepted, codes, _ = end_frame(open_world(tmp_path, level), (POS,), **{ROT: BAD_ROTATION})
    assert accepted is False
    assert "observation.invalid" in codes


@pytest.mark.parametrize("level", LEVELS)
def test_bad_quaternions_are_refused_with_both_present(tmp_path, level):
    accepted, codes, _ = end_frame(open_world(tmp_path, level), (), **{ROT: BAD_ROTATION})
    assert accepted is False
    assert "observation.invalid" in codes


@pytest.mark.parametrize("level", LEVELS)
def test_a_far_joint_is_still_reported_when_only_the_rotation_is_unavailable(tmp_path, level):
    accepted, codes, _ = end_frame(open_world(tmp_path, level), (ROT,), **{POS: FAR_POSITION})
    assert accepted is True
    assert "hand.joint_far" in codes


@pytest.mark.parametrize("level", LEVELS)
def test_a_zero_confidence_hand_with_positions_is_refused_when_only_the_rotation_is_unavailable(tmp_path, level):
    accepted, codes, _ = end_frame(open_world(tmp_path, level), (ROT,), left_hand_confidence=0.0, left_hand_mask=0)
    assert accepted is False
    assert "observation.invalid" in codes


@pytest.mark.parametrize("level", LEVELS)
def test_nothing_is_checked_when_both_are_unavailable(tmp_path, level):
    accepted, codes, _ = end_frame(open_world(tmp_path, level), (POS, ROT))
    assert accepted is True
    assert "observation.invalid" not in codes
    assert "hand.joint_far" not in codes


def notices(world):
    return [f for f in world.findings if f.code == "validation.skipped" and f.source_id == "left_hand"]


def test_skipped_notices_name_only_the_checks_that_no_longer_run(tmp_path):
    cases = {
        (POS,): {"the hand rotation check": False, "the hand joint range check": True},
        (ROT,): {"the hand rotation check": True, "the hand joint range check": False},
    }
    for unavailable, expected in cases.items():
        _, _, world = end_frame(
            open_world(tmp_path, "capture", name=f"s{len(unavailable)}{unavailable[0][-3:]}"), unavailable
        )
        text = " ".join(f.message for f in notices(world))
        for check, skipped in expected.items():
            assert (check in text) is skipped, (unavailable, check, text)
        assert "flat hand pose" not in text


def test_both_unavailable_keeps_the_combined_skipped_notices(tmp_path):
    _, _, world = end_frame(open_world(tmp_path, "capture"), (POS, ROT))
    text = " ".join(f.message for f in notices(world))
    assert "the hand rotation and zero-confidence sentinel check was not evaluated" in text
    assert "the flat hand pose check" in text
    assert all(f.field == POS for f in notices(world))
