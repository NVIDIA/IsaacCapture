# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Robot-base wrist targets and palm-local finger targets from a hand-built ``Tracking``.

Every expected number is worked out by hand in the test, not by the target equation.
"""

from __future__ import annotations

from types import SimpleNamespace

import joint_quality_support as S
import numpy as np
import pytest
from data_quality_toolkit.sdk.retarget.tracking import LANDMARK_NAMES, compute_targets

IDENTITY = np.eye(4)
#: base_from_camera0 of the example benchmark: base x = camera z, base y = -camera x, base z = -camera y + 0.3.
EXAMPLE_ROTATION = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]])


def robot(base_from_camera0=IDENTITY, left=IDENTITY, right=IDENTITY):
    """What ``compute_targets`` reads of a robot: its placement and wrist conventions."""
    return SimpleNamespace(base_from_camera0=base_from_camera0, wrist_from_tool={"left": left, "right": right})


def hand(wrist_pose, tip=(0.17, 0.03, 0.01)):
    """21 joints in the camera frame for a hand whose wrist frame is ``wrist_pose``; only the index tip is chosen.

    In the wrist frame the MCPs sit at x = 0.09 spread along y and every other joint is at the wrist, so the palm
    frame is x forward, y = -z of the wrist frame (the knuckle-plane normal signed by index x ring), z = +y.
    """
    local = np.zeros((21, 3))
    for joint, y in zip((5, 9, 13, 17), (0.03, 0.01, -0.01, -0.03), strict=True):
        local[joint] = (0.09, y, 0.0)
    local[8] = tip
    return S.hand_in_camera(wrist_pose, local)


def make(pose_by_side, **fields):
    """A one-row-per-pose ``Tracking`` whose hands are ``hand(...)`` at the given camera-frame wrist poses."""
    n = len(next(iter(pose_by_side.values())))
    pos = {s: np.array([hand(p)[0] for p in poses]) for s, poses in pose_by_side.items()}
    rot = {s: np.array([hand(p)[1] for p in poses]) for s, poses in pose_by_side.items()}
    return S.tracking(n, hand_position=pos, hand_rotation=rot, **fields)


def test_a_hand_is_expressed_in_its_own_palm_frame():
    pose = S.trans(0.1, 0.2, 0.3) @ S.rot("z", np.pi / 2)
    out = compute_targets(make({"left": [pose], "right": [pose]}), robot())
    tip = out.landmarks["left"][0, LANDMARK_NAMES.index("index_tip")]
    # Index tip is (0.17, 0.03, 0.01) from the wrist: forward 0.17, normal -0.01, lateral 0.03, whatever the pose.
    assert tip == pytest.approx([0.17, -0.01, 0.03], abs=1e-6)
    assert out.landmarks["left"][0, LANDMARK_NAMES.index("index_mcp")] == pytest.approx(
        [0.09, 0.0, 0.03], abs=1e-6
    )
    assert out.hand_valid["left"].all()


def test_a_moving_camera_observing_a_stationary_hand_gives_one_base_target():
    # Camera 0 at the world origin, camera 1 at world (0.5, 0, 0) turned +90 degrees about z; the hand's wrist sits
    # at world (1, 2, 0) with the world axes. In camera 0 it is at (1, 2, 0); in camera 1, with x' = world y and
    # y' = -world x, it is at (2, -0.5, 0) turned -90 degrees.
    cam_rot = [quat for quat in ([0, 0, 0, 1], S.quat_xyzw(S.rot("z", np.pi / 2)))]
    tracking = make(
        {"left": [S.trans(1, 2, 0), S.trans(2, -0.5, 0) @ S.rot("z", -np.pi / 2)], "right": [IDENTITY, IDENTITY]},
        camera_position=np.array([[0, 0, 0], [0.5, 0, 0]], float),
        camera_rotation=np.array(cam_rot, float),
    )
    base = np.eye(4)
    base[:3, :3], base[2, 3] = EXAMPLE_ROTATION, 0.3
    out = compute_targets(tracking, robot(base_from_camera0=base))
    # The example placement sends camera (1, 2, 0) to base (0, -1, -1.7); the wrist's rotation is the placement's.
    for row in (0, 1):
        assert out.wrist["left"][row][:3, 3] == pytest.approx([0.0, -1.0, -1.7], abs=1e-6)
        assert out.wrist["left"][row][:3, :3] == pytest.approx(EXAMPLE_ROTATION, abs=1e-6)
    assert out.wrist_valid["left"].all()
    assert out.placement_available


def test_a_non_identity_wrist_convention_with_an_asymmetric_offset_is_applied_once():
    pose = S.trans(1, 2, 3) @ S.rot("x", np.pi / 2)
    convention = S.rot("z", np.pi / 2)
    convention[:3, 3] = (0.1, 0.2, 0.3)
    out = compute_targets(make({"left": [pose], "right": [pose]}), robot(left=convention))
    # The wrist's x stays x, y becomes base z and z becomes -y; the offset (0.1, 0.2, 0.3) reads (0.1, -0.3, 0.2).
    assert out.wrist["left"][0][:3, 3] == pytest.approx([1.1, 1.7, 3.2], abs=1e-9)
    assert out.wrist["left"][0][:3, :3] == pytest.approx(np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0.0]]), abs=1e-9)
    # The right side keeps its own convention (identity): the wrist pose itself.
    assert out.wrist["right"][0][:3, 3] == pytest.approx([1, 2, 3])


def test_the_sides_are_independent():
    tracking = make(
        {"left": [S.trans(1, 0, 0)] * 3, "right": [S.trans(0, 1, 0)] * 3},
        confidence={"left": np.array([0.9, 0.0, 0.9]), "right": np.array([0.9, 0.9, 0.0])},
    )
    out = compute_targets(tracking, robot())
    assert out.wrist["left"][0][:3, 3] == pytest.approx([1, 0, 0])
    assert out.wrist["right"][0][:3, 3] == pytest.approx([0, 1, 0])
    assert out.wrist_valid["left"].tolist() == [True, False, True]
    assert out.wrist_valid["right"].tolist() == [True, True, False]
    assert out.hand_valid["left"].tolist() == [True, False, True]


def test_the_zero_sentinel_hand_is_ineligible_everywhere():
    tracking = make({"left": [S.trans(1, 0, 0)] * 2, "right": [S.trans(0, 1, 0)] * 2})
    tracking.hand_position["left"][1] = 0.0
    tracking.hand_rotation["left"][1] = 0.0
    out = compute_targets(tracking, robot())
    assert out.wrist_valid["left"].tolist() == [True, False]
    assert out.hand_valid["left"].tolist() == [True, False]
    assert out.notes["left_sentinel_rows"] == 1 and out.notes["right_sentinel_rows"] == 0


def test_only_a_confidence_of_exactly_zero_discards_geometry():
    tracking = make({"left": [S.trans(1, 0, 0)] * 4, "right": [S.trans(0, 1, 0)] * 4})
    tracking.confidence = {"left": np.array([0.0, np.nan, 1e-9, 0.5]), "right": None}
    out = compute_targets(tracking, robot())
    # Exactly zero is out; a masked (NaN) value is unknown, so is an unrecorded column; a tiny value is a value.
    assert out.wrist_valid["left"].tolist() == [False, True, True, True]
    assert out.hand_valid["left"].tolist() == [False, True, True, True]
    assert out.wrist_valid["right"].all() and out.hand_valid["right"].all()


def test_masked_geometry_is_ineligible_and_a_masked_fingertip_keeps_the_wrist():
    tracking = make({"left": [S.trans(1, 0, 0)] * 3, "right": [S.trans(0, 1, 0)] * 3})
    tracking.hand_position["left"][0] = np.nan  # the whole hand masked
    tracking.hand_position["left"][1, 8] = np.nan  # only the index tip masked
    out = compute_targets(tracking, robot())
    assert out.hand_valid["left"].tolist() == [False, False, True]
    assert out.wrist_valid["left"].tolist() == [False, True, True]


def test_a_missing_hand_array_makes_the_side_ineligible():
    tracking = make({"left": [S.trans(1, 0, 0)] * 2, "right": [S.trans(0, 1, 0)] * 2})
    tracking.hand_position["right"] = tracking.hand_rotation["right"] = None
    out = compute_targets(tracking, robot())
    assert not out.hand_valid["right"].any() and not out.wrist_valid["right"].any()
    assert out.hand_valid["left"].all()


@pytest.mark.parametrize("bad", [[0, 0, 0, 2.0], [0, 0, 0, 0.0], [np.nan, 0, 0, 1.0], [np.inf, 0, 0, 1.0]])
def test_a_non_finite_or_non_unit_quaternion_is_rejected_not_normalised(bad):
    tracking = make({"left": [S.trans(1, 0, 0)] * 3, "right": [S.trans(0, 1, 0)] * 3})
    tracking.hand_rotation["left"][1, 0] = bad  # the wrist joint's rotation
    tracking.camera_rotation[2] = bad  # a later camera pose
    out = compute_targets(tracking, robot())
    # A bad wrist rotation costs that row's wrist; a bad camera rotation costs both sides' wrists on that row.
    assert out.wrist_valid["left"].tolist() == [True, False, False]
    assert out.wrist_valid["right"].tolist() == [True, True, False]
    assert out.hand_valid["left"].all(), "fingers need neither quaternion"


def test_a_quaternion_within_the_tolerance_band_is_accepted():
    tracking = make({"left": [S.trans(1, 0, 0)], "right": [S.trans(0, 1, 0)]})
    tracking.hand_rotation["left"][0, 0] = [0, 0, 0, 1.005]
    assert compute_targets(tracking, robot()).wrist_valid["left"].all()


def test_an_unusable_first_camera_pose_removes_the_placement_but_not_the_fingers():
    tracking = make({"left": [S.trans(1, 0, 0)] * 3, "right": [S.trans(0, 1, 0)] * 3})
    tracking.camera_rotation[0] = np.nan
    out = compute_targets(tracking, robot())
    assert not out.placement_available and "first camera pose" in out.placement_reason
    assert not out.wrist_valid["left"].any() and not out.wrist_valid["right"].any()
    assert out.hand_valid["left"].all() and out.hand_valid["right"].all()


def test_an_episode_with_no_camera_pose_reports_it():
    tracking = make({"left": [S.trans(1, 0, 0)], "right": [S.trans(0, 1, 0)]}, camera_position=None)
    out = compute_targets(tracking, robot())
    assert not out.placement_available and "no camera pose" in out.placement_reason
    assert out.hand_valid["left"].all()


def test_read_tracking_turns_declared_unavailable_fields_into_nan(tmp_path):
    left = S.recording(S.example_robot(), "ep", n=4)
    left.hand_pos["right"] = left.hand_rot["right"] = None
    left.confidence["left"] = None
    shard = S.write_shard(
        tmp_path / "s",
        [left],
        {"ep": (S.HAND["right"], S.HAND_ROT["right"], S.CONF["left"])},
    )
    tracking = S.read_tracking_of(shard, "ep")
    assert np.isnan(tracking.hand_position["right"]).all()
    assert np.isnan(tracking.confidence["left"]).all()
    assert np.isfinite(tracking.hand_position["left"]).all()
    assert tracking.hand_position["left"].shape == (4, 21, 3)
    out = compute_targets(tracking, robot())
    assert not out.hand_valid["right"].any() and out.hand_valid["left"].all()
