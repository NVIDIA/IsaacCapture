# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import json
import logging
import math
import re
import warnings
from datetime import datetime, timedelta, timezone
from importlib import metadata

import numpy as np
import pytest
from calibration_wrist_helpers import (
    FISHEYE_INTRINSICS,
    FRAME_WH,
    INTRINSICS,
    TRUTH,
    WORN_POSES,
    make_take,
    placed_sample,
    rotation_apart_deg,
    splayed_hand,
    translation_apart_m,
    true_clicks,
    worn_take,
)
from scipy.spatial.transform import Rotation

from egocap.calibration import wrist_offset
from egocap.calibration.camera_model import field_angle_deg, project
from egocap.calibration.files import (
    OPENXR_POSES,
    PINHOLE,
    POSE_SOURCE_KEY,
    WRIST_OFFSETS,
    CalibrationFileError,
    Intrinsics,
    pose_source_problem,
)
from egocap.calibration.frames import R_FLU_FROM_OPENXR, euler_pose, homogeneous, invert_pose
from egocap.calibration.wrist_offset import (
    AXIS_ALIGNED_ROTATIONS,
    BONES,
    CORR_DEG,
    FINGER_SLOTS,
    FINGERS,
    JOINT_COUNT,
    QUARTER_TURNS,
    SIDES,
    SKELETON_IN_WRIST,
    TIP_SLOTS,
    TRANSLATION_BOUND_M,
    FitResult,
    HandSample,
    OtherCorrection,
    WristOffset,
    export_offset,
    fingers_run_outward,
    joints_in_wrist,
    joints_px,
    nominal_start,
    offset_from_export,
    offset_from_wrist_in_controller,
    offsets_from_record,
    offsets_record,
    optimize,
    turned,
    wrist_in_controller,
)

ZERO = WristOffset()
CORR = euler_pose(*CORR_DEG)
OFFSETS = [
    ZERO,
    WristOffset(rot_deg=(25.0, -40.0, 100.0), trans_m=(0.02, -0.03, 0.08)),
    WristOffset(rot_deg=(-150.0, 20.0, -70.0), trans_m=(-0.01, 0.04, 0.06)),
    WristOffset(rot_deg=(5.0, 80.0, 175.0), trans_m=(0.1, 0.0, -0.12)),
]


@pytest.fixture(scope="module")
def samples():
    return make_take().samples(n_samples=8)


@pytest.fixture(scope="module")
def clicks(samples):
    return true_clicks(samples, noise_px=0.3)


def _moved(offset, turn_deg, shift_m):
    """An offset a known turn (applied at the wrist) and shift away from another."""
    turned = offset_from_wrist_in_controller(wrist_in_controller(offset) @ euler_pose(*turn_deg))
    return WristOffset(rot_deg=turned.rot_deg, trans_m=tuple(np.add(offset.trans_m, shift_m)))


def test_the_skeleton_is_a_wrist_and_five_fingers_whose_bones_reach_every_joint_once():
    assert FINGERS == ("thumb", "index", "middle", "ring", "little")
    assert TIP_SLOTS == (4, 9, 14, 19, 24) and JOINT_COUNT == 25
    # Every joint but the wrist hangs off exactly one bone, and each finger starts at the wrist.
    assert sorted(child for _, child in BONES) == list(range(1, 25))
    assert [bone for bone in BONES if bone[0] == 0] == [(0, 1), (0, 5), (0, 10), (0, 15), (0, 20)]
    assert all(child == parent + 1 for parent, child in BONES if parent != 0)


def test_the_left_attachment_undoes_the_recorders_reorientation_and_the_right_mirrors_it():
    # The recorder turns the OpenXR joint axes by a quarter turn about Z after a half turn about Y.
    recorded = (Rotation.from_rotvec([0, 0, np.pi / 2]) * Rotation.from_rotvec([0, np.pi, 0])).as_matrix()
    assert np.allclose(recorded @ [1, 2, 3], [-2, -1, -3])
    assert np.allclose(SKELETON_IN_WRIST["left"][:3, :3] @ recorded, np.eye(3))
    assert np.allclose(SKELETON_IN_WRIST["right"], euler_pose(0, 0, 180) @ SKELETON_IN_WRIST["left"])
    for side, thumb_side in (("left", [0, -1, 0]), ("right", [0, 1, 0])):
        # In the skeleton the fingers run along +Z; in the wrist frame they run along -Z, the thumb along +X.
        assert np.allclose(SKELETON_IN_WRIST[side][:3, :3] @ [0, 0, 1], [0, 0, -1])
        assert np.allclose(SKELETON_IN_WRIST[side][:3, :3] @ thumb_side, [1, 0, 0])


def test_a_zero_offset_is_the_controller_frame_turned_by_the_correction_alone():
    assert np.allclose(wrist_in_controller(ZERO), CORR)
    # The correction is a quarter turn that lays the wrist's X along the controller's Z.
    assert np.allclose(CORR[:3, :3] @ [1, 0, 0], [0, 0, 1]) and CORR_DEG == (0.0, -90.0, 0.0)


def test_the_translation_moves_the_wrist_origin_and_the_rotation_turns_the_hand_in_place():
    shifted = wrist_in_controller(WristOffset(trans_m=(0.01, 0.02, 0.03)))
    assert np.allclose(shifted[:3, 3], [-0.01, -0.02, -0.03]) and np.allclose(shifted[:3, :3], CORR[:3, :3])
    turned = wrist_in_controller(WristOffset(rot_deg=(10.0, 20.0, 30.0), trans_m=(0.01, 0.02, 0.03)))
    assert np.allclose(turned[:3, 3], shifted[:3, 3])
    assert np.allclose(turned[:3, :3], CORR[:3, :3] @ euler_pose(10.0, 20.0, 30.0)[:3, :3])


@pytest.mark.parametrize("offset", OFFSETS)
def test_the_exported_pair_rebuilds_the_wrist_through_the_readers_chain(offset):
    rotation, translation = export_offset(offset)
    controller = homogeneous(Rotation.from_euler("xyz", [40, -70, 15], degrees=True).as_matrix(), [0.3, -0.2, 1.1])
    rebuilt = controller @ np.linalg.inv(homogeneous(rotation, translation)) @ CORR
    assert np.allclose(rebuilt, controller @ wrist_in_controller(offset))
    # The pair is the inverse of the wrist frame with the correction taken back off.
    without_correction = wrist_in_controller(offset) @ np.linalg.inv(CORR)
    assert np.allclose(rotation, without_correction[:3, :3].T)
    assert np.allclose(translation, -rotation @ without_correction[:3, 3])


@pytest.mark.parametrize("offset", OFFSETS)
def test_an_offset_survives_export_and_its_inverse(offset):
    recovered = offset_from_export(*export_offset(offset))
    assert np.allclose(recovered.rot_deg, offset.rot_deg) and np.allclose(recovered.trans_m, offset.trans_m)
    assert all(type(value) is float for value in (*recovered.rot_deg, *recovered.trans_m))


def test_an_exported_pair_from_any_tool_survives_the_inverse_and_export():
    rotation = Rotation.from_euler("xyz", [-117, 64, 151], degrees=True).as_matrix()
    translation = np.array([0.013, 0.025, 0.097])
    again_rotation, again_translation = export_offset(offset_from_export(rotation, translation))
    assert np.allclose(again_rotation, rotation) and np.allclose(again_translation, translation)


def test_angles_past_a_quarter_turn_about_y_come_back_as_the_canonical_ones_for_the_same_wrist():
    offset = WristOffset(rot_deg=(10.0, 130.0, 20.0), trans_m=(0.01, 0.0, 0.05))
    recovered = offset_from_export(*export_offset(offset))
    assert not np.allclose(recovered.rot_deg, offset.rot_deg) and abs(recovered.rot_deg[1]) <= 90.0
    assert np.allclose(wrist_in_controller(recovered), wrist_in_controller(offset))


@pytest.mark.parametrize("quarter", [90.0, -90.0])
def test_a_quarter_turn_about_y_where_the_angles_are_not_unique_reads_back_as_the_same_wrist(quarter):
    offset = WristOffset(rot_deg=(35.0, quarter, -20.0), trans_m=(0.01, 0.0, 0.05))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        recovered = offset_from_export(*export_offset(offset))
    assert np.allclose(wrist_in_controller(recovered), wrist_in_controller(offset))
    assert np.isclose(recovered.rot_deg[1], quarter)


def test_joints_are_seated_in_the_wrist_frame_and_a_joint_the_recorder_zeroed_has_no_position():
    hand = splayed_hand("right")
    hand[7] = 0.0
    joints = joints_in_wrist("right", hand)
    assert joints.shape == (25, 3) and np.allclose(joints[0], 0.0) and np.isnan(joints[7]).all()
    # The fingers leave the wrist along -Z and the thumb sits on the +X side.
    assert joints[14, 2] < -0.15 and joints[4, 0] > joints[24, 0]
    assert np.isfinite(np.delete(joints, 7, axis=0)).all()


def test_joint_pixels_follow_the_chain_from_skeleton_to_camera():
    sample = placed_sample({"left": (-0.1, 0.0, 0.5), "right": (0.1, 0.05, 0.6)})
    offset = WristOffset(rot_deg=(15.0, -25.0, 60.0), trans_m=(0.02, -0.01, 0.03))
    for side in SIDES:
        joint_frame = sample.controller_world[side] @ wrist_in_controller(offset)
        joint_frame = joint_frame @ euler_pose(0, 0, 90 if side == "left" else -90) @ euler_pose(0, 180, 0)
        expected = project((joint_frame @ sample.hand_local[side])[:, :3, 3], sample.intrinsics)
        assert np.allclose(joints_px(sample, side, offset), expected)
    # The wrist joint is the wrist frame's origin, which a zero offset leaves at the controller.
    assert np.allclose(joints_px(sample, "left", ZERO)[0], project([[-0.1, 0.0, 0.5]], sample.intrinsics))


def test_the_axis_aligned_rotations_are_the_proper_ones_that_map_axes_onto_axes():
    assert len(AXIS_ALIGNED_ROTATIONS) == 24
    assert len({rotation.tobytes() for rotation in AXIS_ALIGNED_ROTATIONS}) == 24
    for rotation in AXIS_ALIGNED_ROTATIONS:
        assert np.isclose(np.linalg.det(rotation), 1.0) and np.allclose(rotation @ rotation.T, np.eye(3))
        assert sorted(np.abs(rotation).ravel()) == [0.0] * 6 + [1.0] * 3


@pytest.mark.parametrize("side", SIDES)
def test_a_first_fit_from_zero_with_many_starts_recovers_the_offset(samples, clicks, side):
    fit = optimize(samples, clicks, side, ZERO, multi_start=True)
    assert rotation_apart_deg(fit.offset, TRUTH[side]) < 1.0
    assert translation_apart_m(fit.offset, TRUTH[side]) < 0.003
    assert fit.rms_px < 1.5 and fit.n_clicks == sum(click[1] == side for click in clicks) >= 20
    # The solved angles are canonical ones inside the bounds a later fit starts from.
    assert all(abs(angle) <= 180.0 for angle in fit.offset.rot_deg)
    assert all(abs(shift) <= 0.20 for shift in fit.offset.trans_m)
    assert TRANSLATION_BOUND_M == 0.20 and fit.at_translation_limit is False


@pytest.mark.parametrize("axis", range(3))
def test_a_controller_mounted_well_up_the_forearm_is_fitted_inside_the_bound(axis):
    # A wrist 18 cm from the controller's origin along one axis: further than a bound of 15 cm would fit.
    shift = [0.02, -0.03, 0.02]
    shift[axis] = 0.18
    truth = {side: WristOffset(rot_deg=TRUTH[side].rot_deg, trans_m=tuple(shift)) for side in SIDES}
    samples = make_take(truth=truth).samples(n_samples=8)
    fit = optimize(samples, true_clicks(samples, truth, noise_px=0.3), "left", ZERO, multi_start=True)
    assert fit.at_translation_limit is False and translation_apart_m(fit.offset, truth["left"]) < 0.005
    assert rotation_apart_deg(fit.offset, truth["left"]) < 1.5 and fit.rms_px < 1.5


@pytest.mark.parametrize("side", SIDES)
def test_a_warm_start_near_the_answer_recovers_it_from_a_single_start(samples, clicks, side):
    near = _moved(TRUTH[side], (9.0, -8.0, 7.0), (0.01, -0.01, 0.015))
    assert rotation_apart_deg(near, TRUTH[side]) > 10.0
    fit = optimize(samples, clicks, side, near)
    assert rotation_apart_deg(fit.offset, TRUTH[side]) < 1.0
    assert translation_apart_m(fit.offset, TRUTH[side]) < 0.003 and fit.rms_px < 1.5
    assert fit.at_translation_limit is False


def test_a_start_half_a_turn_from_the_answer_is_lost_alone_and_found_with_many_starts(samples, clicks):
    far = WristOffset(rot_deg=(0.0, 180.0, 0.0))
    assert rotation_apart_deg(far, TRUTH["left"]) > 170.0
    alone = optimize(samples, clicks, "left", far)
    assert alone.rms_px > 20.0 and rotation_apart_deg(alone.offset, TRUTH["left"]) > 90.0
    together = optimize(samples, clicks, "left", far, multi_start=True)
    assert together.rms_px < 1.5 and rotation_apart_deg(together.offset, TRUTH["left"]) < 1.0


#: The error the labelling session takes for a good fit of a picture this wide, one percent of its longer side,
#: and what it takes a carefully placed click to be off by: four tenths of a percent.
GOOD_RMS_PX = 0.01 * max(FRAME_WH)
CLICK_ERROR_PX = 0.004 * max(FRAME_WH)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("angle", [90.0, 180.0, -90.0])
@pytest.mark.parametrize(
    "start",
    [nominal_start(), ZERO, WristOffset(rot_deg=(25.0, -40.0, 100.0))],
    ids=["from the nominal mounting", "from an untouched controller frame", "from a turned start"],
)
def test_a_wrist_a_quarter_or_half_turn_from_the_start_about_any_axis_is_fitted_as_well_as_one_near_it(
    side, axis, angle, start
):
    turn = [0.0, 0.0, 0.0]
    turn[axis] = angle
    far = offset_from_wrist_in_controller(wrist_in_controller(start) @ euler_pose(*turn))
    truth = {hand: WristOffset(rot_deg=far.rot_deg, trans_m=(0.02, -0.03, 0.08)) for hand in SIDES}
    assert rotation_apart_deg(start, truth[side]) > 89.0
    samples = make_take(truth=truth).samples(n_samples=8)
    # Clicks as an operator places them: three pixels off, each way, in a picture 1280 across.
    fit = optimize(
        samples,
        true_clicks(samples, truth, noise_px=3.0),
        side,
        start,
        multi_start=True,
        click_error_px=CLICK_ERROR_PX,
    )
    assert rotation_apart_deg(fit.offset, truth[side]) < 2.0
    assert translation_apart_m(fit.offset, truth[side]) < 0.005
    # Inside what the tool calls a good fit, and with nothing held against it.
    assert fit.rms_px < 0.5 * GOOD_RMS_PX and fit.ambiguous is False and fit.at_translation_limit is False


@pytest.mark.parametrize(("side", "frame"), [("left", 2), ("right", 1)])
def test_clicks_on_one_frame_can_fit_the_hand_turned_another_way_as_well_and_the_fit_says_so(
    samples, side, frame, caplog
):
    noisy = true_clicks(samples, noise_px=3.0)
    one_frame = [click for click in noisy if click[0] == frame]
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.wrist_offset"):
        fit = optimize(samples, one_frame, side, ZERO, multi_start=True, click_error_px=CLICK_ERROR_PX)
    # An error an operator would be pleased with, and the fit does not know which way round the hand is.
    assert fit.n_clicks == 5 and fit.rms_px < 0.5 * GOOD_RMS_PX and fit.ambiguous is True
    assert caplog.messages == [
        f"wrist offset fit, {side} hand: the clicks fit another orientation of the hand as well"
    ]
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.wrist_offset"):
        whole = optimize(samples, noisy, side, ZERO, multi_start=True, click_error_px=CLICK_ERROR_PX)
    assert whole.ambiguous is False and rotation_apart_deg(whole.offset, TRUTH[side]) < 2.0 and not caplog.messages


def test_a_second_answer_further_off_than_clicks_are_is_not_one_however_few_the_clicks(samples):
    # The right hand's five clicks on this frame leave every other orientation more than the clicks' own error
    # off. The fit says nothing against them; that five clicks on one frame are too few is the caller's rule.
    one_frame = [click for click in true_clicks(samples, noise_px=3.0) if click[0] == 2]
    fit = optimize(samples, one_frame, "right", ZERO, multi_start=True, click_error_px=CLICK_ERROR_PX)
    assert fit.n_clicks == 5 and fit.ambiguous is False
    # Held against the error a fit may have and still pass, the same clicks would be called undecided: the bar
    # is what clicks are off by, not what a fit is forgiven.
    lax = optimize(samples, one_frame, "right", ZERO, multi_start=True, click_error_px=GOOD_RMS_PX)
    assert lax.ambiguous is True and lax.offset == fit.offset


def test_a_second_answer_is_looked_for_only_among_many_starts_and_held_against_the_error_the_caller_names(
    samples,
):
    exact = [click for click in true_clicks(samples) if click[0] == 2]
    # One start has nothing to compare its answer with.
    assert optimize(samples, exact, "left", ZERO, click_error_px=CLICK_ERROR_PX).ambiguous is False
    # Clicks placed exactly leave the true answer no error at all, and the other one a few pixels: told
    # apart by their errors alone, and not once clicks are taken to be a few pixels off themselves.
    assert optimize(samples, exact, "left", ZERO, multi_start=True).ambiguous is False
    assert (
        optimize(samples, exact, "left", ZERO, multi_start=True, click_error_px=CLICK_ERROR_PX).ambiguous is True
    )


def test_another_answer_is_a_wrist_turned_well_away_that_leaves_the_clicks_as_good_an_error():
    sample = placed_sample({"left": (-0.1, 0.0, 0.5), "right": (0.1, 0.0, 0.5)})
    exact = [click for click in true_clicks([sample], {side: ZERO for side in SIDES}) if click[1] == "left"]
    scored = wrist_offset._click_set([sample], exact, "left", frozenset())
    chosen = wrist_in_controller(ZERO)
    near, away = chosen @ euler_pose(0.0, 0.0, 29.0), chosen @ euler_pose(0.0, 0.0, 31.0)
    assert np.isclose(wrist_offset._rotation_apart_deg(chosen, away), 31.0)
    assert np.isclose(wrist_offset._rotation_apart_deg(chosen, chosen), 0.0)
    error = scored.rms_px(away)
    assert error > 20.0

    def another(reached, chosen_rms_px, click_error_px=0.0):
        return wrist_offset._another_answer(scored, chosen, chosen_rms_px, reached, click_error_px)

    # As good an error is one within half as much again of the chosen answer's, or one the caller calls good.
    assert another([away], error / 1.49) is True and another([away], error / 1.51) is False
    assert another([away], 0.0, click_error_px=error + 0.01) is True
    assert another([away], 0.0, click_error_px=error - 0.01) is False
    # A start that stopped a little short of the same answer is not another one, however good its error.
    assert another([near, chosen], 1.0, click_error_px=1e6) is False
    assert another([near, away, chosen], 1.0, click_error_px=1e6) is True and another([], 1.0, 1e6) is False


@pytest.fixture(scope="module")
def worn_samples():
    return worn_take().samples(n_samples=40)


def _open_hand_tips(offset):
    """Where the offset puts an open hand's fingertips in the controller's axes."""
    pose = wrist_in_controller(offset)
    return wrist_offset._OPEN_HAND_TIPS_M @ pose[:3, :3].T + pose[:3, 3]


def _left_fit(samples, frames, fingers=range(5), noise_px=1.5, click_error_px=CLICK_ERROR_PX, seed=0):
    """The left hand fitted, from the true offset, to noisy clicks on some frames' fingertips."""
    clicks = [
        click
        for click in true_clicks(samples, noise_px=noise_px, seed=seed)
        if click[0] in frames and click[1] == "left" and click[2] in fingers
    ]
    return optimize(samples, clicks, "left", TRUTH["left"], click_error_px=click_error_px)


def test_the_fingertips_are_held_more_tightly_by_clicks_on_more_frames_and_on_frames_further_apart(worn_samples):
    spreads_mm = [
        1000.0 * _left_fit(worn_samples, frames).fingertip_sigma_m
        for frames in ([0], [0, 1, 2], [0, 13, 26], [0, 8, 16, 24, 32], range(0, 40, 3))
    ]
    # One frame leaves the hand free to slide along the line of sight; three neighbors hold it less than
    # three across the take's poses; every further frame tightens it.
    assert spreads_mm == sorted(spreads_mm, reverse=True)
    assert spreads_mm[0] > 15.0 and 3.5 < spreads_mm[1] < 7.0 and spreads_mm[2] < 3.5 and spreads_mm[-1] < 1.0


def test_a_hand_held_one_way_through_the_take_is_held_loosely_however_many_frames_are_clicked(worn_samples):
    one_pose = worn_take(poses=WORN_POSES[:1], wander_deg=0.0).samples(n_samples=40)
    for frames in ([0, 13, 26], [0, 8, 16, 24, 32]):
        still, varied = _left_fit(one_pose, frames), _left_fit(worn_samples, frames)
        # Both fits match their clicks as well; only the spread says that one of them is not pinned down.
        assert still.rms_px < 2.5 and varied.rms_px < 2.5
        assert still.fingertip_sigma_m > 3.0 * varied.fingertip_sigma_m
    assert _left_fit(one_pose, [0, 13, 26]).fingertip_sigma_m > 0.008


def test_clicks_on_two_neighboring_fingers_hold_the_hand_more_loosely_than_as_many_frames_of_all_five(
    worn_samples,
):
    frames = [0, 1, 2, 3]
    in_a_line = _left_fit(worn_samples, frames, fingers=(1, 2))
    spread_out = _left_fit(worn_samples, frames)
    assert in_a_line.n_clicks == 8 and in_a_line.rms_px < 2.5
    assert in_a_line.fingertip_sigma_m > 0.008 > 2.0 * spread_out.fingertip_sigma_m


@pytest.mark.parametrize(("frames", "noise_px"), [([0, 13, 26], 3.0), ([0, 1, 2], 3.0), ([0, 13, 26], 6.0)])
def test_the_spread_a_fit_states_is_how_far_its_fingertips_land_from_the_true_ones_over_many_clickings(
    worn_samples, frames, noise_px
):
    truly = _open_hand_tips(TRUTH["left"])
    fits = [
        _left_fit(worn_samples, frames, noise_px=noise_px, click_error_px=0.0, seed=seed) for seed in range(30)
    ]
    off_m = np.sqrt(np.mean([np.sum((_open_hand_tips(fit.offset) - truly) ** 2, axis=1) for fit in fits]))
    stated_m = np.median([fit.fingertip_sigma_m for fit in fits])
    assert 0.7 * off_m < stated_m < 1.4 * off_m


def test_a_fit_that_matches_its_clicks_better_than_they_were_placed_is_held_to_the_error_clicks_have(
    worn_samples,
):
    frames = [0, 13, 26]
    # Clicks placed exactly leave no error for the spread to come from.
    exact = _left_fit(worn_samples, frames, noise_px=0.0, click_error_px=0.0)
    assert exact.rms_px < 1e-3 and exact.fingertip_sigma_m < 1e-6
    # Told that clicks are some pixels off, the same fit states the spread those pixels give, in proportion.
    at_two, at_four = (
        _left_fit(worn_samples, frames, noise_px=0.0, click_error_px=error).fingertip_sigma_m
        for error in (2.0, 4.0)
    )
    assert at_two > 0.0005 and np.isclose(at_four, 2.0 * at_two, rtol=1e-3)
    # A fit whose own error is the larger is held to its own.
    noisy = _left_fit(worn_samples, frames, noise_px=6.0, click_error_px=2.0)
    assert noisy.rms_px > 2.0
    assert (
        noisy.fingertip_sigma_m
        == _left_fit(worn_samples, frames, noise_px=6.0, click_error_px=0.0).fingertip_sigma_m
    )


def test_clicks_that_leave_a_direction_free_give_a_spread_past_any_use_and_a_result_states_none_by_default():
    sample = placed_sample({"left": (-0.1, 0.0, 0.5), "right": (0.1, 0.0, 0.5)})
    clicks = [click for click in true_clicks([sample], {side: ZERO for side in SIDES}) if click[1] == "left"]
    scored = wrist_offset._click_set([sample], clicks, "left", frozenset())
    assert 0.0 < wrist_offset._fingertip_sigma_m(scored, wrist_in_controller(ZERO), 2.0, 0.0) < 1.0
    # A hand behind the camera has no pixel that moves with the wrist: nothing holds it.
    behind = homogeneous(CORR[:3, :3], [0.0, 0.0, -1.0])
    assert wrist_offset._fingertip_sigma_m(scored, behind, 2.0, 0.0) == wrist_offset.UNPINNED_M == 1.0
    # Two clicks give four equations for six unknowns.
    two = wrist_offset._click_set([sample], clicks[:2], "left", frozenset())
    assert wrist_offset._fingertip_sigma_m(two, wrist_in_controller(ZERO), 2.0, 0.0) == wrist_offset.UNPINNED_M
    assert FitResult(ZERO, rms_px=1.0, n_clicks=3).fingertip_sigma_m == 0.0


def test_frames_of_one_pose_show_the_hand_turned_a_few_degrees_and_frames_of_several_show_it_turned_far(
    worn_samples,
):
    one_pose = worn_take(poses=WORN_POSES[:1], wander_deg=3.0).samples(n_samples=40)
    frames = [0, 8, 16, 24, 32, 39]
    still, varied = _left_fit(one_pose, frames), _left_fit(worn_samples, frames)
    # Both match their clicks; what tells them apart is how differently their frames show the hand.
    assert still.rms_px < 2.5 and varied.rms_px < 2.5
    assert still.view_turn_deg < 8.0 and varied.view_turn_deg > 40.0
    assert 1.0 <= still.view_distance_ratio < 1.2 and varied.view_distance_ratio > 1.5
    # One frame differs from nothing, and a result states no spread by default.
    alone = _left_fit(worn_samples, [0])
    assert alone.view_turn_deg < 1e-9 and alone.view_distance_ratio == 1.0
    blank = FitResult(ZERO, rms_px=1.0, n_clicks=3)
    assert (blank.view_turn_deg, blank.view_distance_ratio) == (0.0, 1.0)


def test_a_wrist_at_the_camera_itself_gives_a_distance_ratio_that_is_a_number(worn_samples):
    clicks = [click for click in true_clicks(worn_samples) if click[1] == "left" and click[0] % 5 == 0]
    scored = wrist_offset._click_set(worn_samples, clicks, "left", frozenset())
    pose = wrist_in_controller(TRUTH["left"])
    in_view = wrist_offset._view_spread(scored, pose)
    # The first frame's controller placed so that the wrist lies exactly where the camera is.
    at_camera = scored.camera_from_controller.copy()
    at_camera[scored.frame == scored.frame[0]] = invert_pose(pose)
    turn, ratio = wrist_offset._view_spread(dataclasses.replace(scored, camera_from_controller=at_camera), pose)
    # Nothing a JSON reply cannot carry: the nearest distance counts as a millimeter, not as none.
    assert math.isfinite(turn) and math.isfinite(ratio) and ratio > 100.0
    farthest = np.linalg.norm((at_camera @ pose)[:, :3, 3], axis=1).max()
    assert np.isclose(ratio, farthest / 1e-3)
    # Every wrist at the camera: as far as one another.
    everywhere = np.broadcast_to(invert_pose(pose), at_camera.shape)
    all_there = dataclasses.replace(scored, camera_from_controller=everywhere)
    assert wrist_offset._view_spread(all_there, pose)[1] == 1.0
    # A hand in view is as it was.
    distance = np.linalg.norm((scored.camera_from_controller @ pose)[:, :3, 3], axis=1)
    assert np.isclose(in_view[1], distance.max() / distance.min())


def test_the_spread_of_the_views_is_the_hands_own_and_not_the_offsets(worn_samples):
    clicks = [click for click in true_clicks(worn_samples) if click[1] == "left" and click[0] % 5 == 0]
    scored = wrist_offset._click_set(worn_samples, clicks, "left", frozenset())
    turn, ratio = wrist_offset._view_spread(scored, wrist_in_controller(TRUTH["left"]))
    # Turned another way round at the wrist, the hand is turned as differently from frame to frame.
    other = wrist_in_controller(turned(TRUTH["left"], "roll"))
    assert np.isclose(wrist_offset._view_spread(scored, other)[0], turn)
    in_camera = [
        worn_samples[index].T_camera_world
        @ worn_samples[index].controller_world["left"]
        @ wrist_in_controller(TRUTH["left"])
        for index in sorted({click[0] for click in clicks})
    ]
    distances = [np.linalg.norm(pose[:3, 3]) for pose in in_camera]
    assert np.isclose(ratio, max(distances) / min(distances))


def test_a_fit_predicts_the_clicks_of_a_frame_left_out_of_it_and_names_the_frame_it_predicts_worst(worn_samples):
    frames = [0, 8, 16, 24, 32, 39]
    exact = _left_fit(worn_samples, frames, noise_px=0.0)
    assert exact.held_out_px < 0.01 and exact.held_out_frame in frames
    # Clicks a little off are predicted a little further off than the fit that was given them matches them.
    noisy = _left_fit(worn_samples, frames, noise_px=1.5)
    assert noisy.rms_px < noisy.held_out_px < 2.0 * noisy.rms_px
    # One frame's clicks placed elsewhere: the fit of all frames spreads the damage, and the frame named is the
    # one the others fit best without, though a sound frame is predicted worse by the fits it bends.
    clicks = [click for click in true_clicks(worn_samples) if click[0] in frames and click[1] == "left"]
    moved = [(*click[:3], click[3] + 40.0, click[4]) if click[0] == 16 else click for click in clicks]
    fit = optimize(worn_samples, moved, "left", TRUTH["left"])
    assert fit.rms_px < 16.0 and fit.held_out_px > 25.0 and fit.held_out_frame == 16


def test_clicks_on_one_frame_or_too_few_without_it_cannot_be_held_out(worn_samples):
    alone = _left_fit(worn_samples, [0])
    assert alone.held_out_px == wrist_offset.NOT_HELD_OUT_PX == float("inf") and alone.held_out_frame is None
    # Two frames of two clicks each: leaving either out leaves two clicks, which fix nothing.
    sparse = _left_fit(worn_samples, [0, 20], fingers=(0, 2))
    assert sparse.n_clicks == 4 and sparse.held_out_px == wrist_offset.NOT_HELD_OUT_PX
    assert sparse.held_out_frame is None
    blank = FitResult(ZERO, rms_px=1.0, n_clicks=3)
    assert blank.held_out_px == 0.0 and blank.held_out_frame is None


def test_frames_are_left_out_together_past_a_dozen_so_the_hold_out_costs_no_more_with_more_frames(
    worn_samples, monkeypatch
):
    clicks = [click for click in true_clicks(worn_samples, noise_px=1.5) if click[1] == "left"]
    scored = wrist_offset._click_set(worn_samples, clicks, "left", frozenset())
    assert len(np.unique(scored.frame)) == 40
    pose = wrist_in_controller(TRUTH["left"])
    solved = []
    solve = wrist_offset._solve

    def counted(given, base, translation):
        solved.append(sorted(set(np.unique(scored.frame)) - set(np.unique(given.frame))))
        return solve(given, base, translation)

    monkeypatch.setattr(wrist_offset, "_solve", counted)
    error, frame = wrist_offset._held_out(scored, pose)
    assert len(solved) == wrist_offset._MAX_HOLD_OUTS == 12
    # Every frame is left out exactly once, and those left out together are spread over the take.
    assert sorted(frame for left_out in solved for frame in left_out) == list(range(40))
    assert solved[0] == [0, 12, 24, 36]
    assert 1.0 < error < 6.0 and 0 <= frame < 40
    # With no more frames than that, each is left out alone.
    solved.clear()
    few = scored.rows(scored.frame < 5)
    wrist_offset._held_out(few, pose)
    assert solved == [[frame] + list(range(5, 40)) for frame in range(5)]


def test_a_cut_of_a_click_set_scores_its_own_clicks_as_the_whole_set_scored_them():
    as_fisheye = Intrinsics(FISHEYE_INTRINSICS.K, FISHEYE_INTRINSICS.dist, FRAME_WH, {}, "fisheye")
    samples = [
        placed_sample({"left": (-0.1, 0.0, 0.5), "right": (0.1, 0.0, 0.5)}),
        placed_sample({"left": (-0.2, 0.05, 0.6), "right": (0.1, 0.0, 0.5)}, as_fisheye),
        placed_sample({"left": (0.0, 0.1, 0.4), "right": (0.1, 0.0, 0.5)}),
    ]
    clicks = [click for click in true_clicks(samples, {side: ZERO for side in SIDES}) if click[1] == "left"]
    scored = wrist_offset._click_set(samples, clicks, "left", {clicks[0][:3]})
    assert list(scored.frame) == [click[0] for click in clicks] and len(scored.cameras) == 2
    pose = wrist_in_controller(WristOffset(rot_deg=(5.0, 0.0, 0.0)))
    for keep in (scored.frame != 1, scored.frame == 1, scored.frame > 0):
        cut = scored.rows(keep)
        # A camera none of whose clicks are kept is left out; the others' rows name the kept clicks.
        assert len(cut.cameras) == len({samples[frame].intrinsics.model for frame in cut.frame})
        assert np.array_equal(cut.pixels(pose), scored.pixels(pose)[keep])
        assert np.array_equal(cut.residuals(pose), scored.residuals(pose).reshape(-1, 2)[keep].ravel())
        assert np.array_equal(cut.sqrt_weight, scored.sqrt_weight[keep])


def test_a_warm_start_reaches_an_answer_on_the_other_side_of_a_half_turn():
    # As Euler angles these are 354 degrees apart; as rotations, six.
    truth = {side: WristOffset(rot_deg=(178.0, 5.0, 10.0), trans_m=(0.02, -0.03, 0.08)) for side in SIDES}
    start = WristOffset(rot_deg=(-176.0, 5.0, 10.0), trans_m=(0.02, -0.03, 0.08))
    samples = make_take(truth=truth).samples(n_samples=8)
    fit = optimize(samples, true_clicks(samples, truth), "left", start)
    assert rotation_apart_deg(fit.offset, truth["left"]) < 0.01 and fit.rms_px < 0.01


def test_a_start_translation_outside_the_bound_is_pulled_inside_it(samples, clicks):
    start = WristOffset(rot_deg=TRUTH["left"].rot_deg, trans_m=(0.4, -0.4, 0.4))
    fit = optimize(samples, clicks, "left", start)
    assert rotation_apart_deg(fit.offset, TRUTH["left"]) < 1.0 and fit.rms_px < 1.5
    # The clicks drew the fit off the bound its start was pulled onto, so nothing stopped it.
    assert fit.at_translation_limit is False


def _take_with_the_wrist_beyond_the_bound(axis, sign):
    """A take, its clicks and its true offsets, with the wrist 5 cm past the bound along one controller axis."""
    shift = [0.02, -0.03, 0.02]
    shift[axis] = sign * (TRANSLATION_BOUND_M + 0.05)
    truth = {side: WristOffset(rot_deg=TRUTH[side].rot_deg, trans_m=tuple(shift)) for side in SIDES}
    samples = make_take(truth=truth).samples(n_samples=8)
    return samples, true_clicks(samples, truth, noise_px=0.3), truth


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_wrist_further_from_the_controller_than_the_bound_gives_a_fit_that_says_the_bound_stopped_it(
    axis, sign, caplog
):
    samples, clicks, truth = _take_with_the_wrist_beyond_the_bound(axis, sign)
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.wrist_offset"):
        fit = optimize(samples, clicks, "left", ZERO, multi_start=True)
    assert fit.at_translation_limit is True
    assert np.isclose(fit.offset.trans_m[axis], sign * TRANSLATION_BOUND_M, atol=1e-9)
    # Nothing else gives it away: the fit is centimeters and degrees wrong at an RMS a careless fit also has.
    assert translation_apart_m(fit.offset, truth["left"]) > 0.04
    assert rotation_apart_deg(fit.offset, truth["left"]) > 10.0 and fit.rms_px < 30.0
    assert [record.getMessage() for record in caplog.records] == [
        "wrist offset fit, left hand: stopped on the 0.20 m translation bound"
    ]


def test_a_fit_inside_the_bound_logs_no_warning_and_a_result_is_not_at_the_limit_unless_said(
    samples, clicks, caplog
):
    with caplog.at_level(logging.INFO, logger="isaaccapture.egocap.wrist_offset"):
        optimize(samples, clicks, "left", TRUTH["left"])
    assert [record.levelname for record in caplog.records] == ["INFO"]
    assert FitResult(ZERO, rms_px=1.0, n_clicks=3).at_translation_limit is False
    assert FitResult(ZERO, rms_px=1.0, n_clicks=3).ambiguous is False


@pytest.mark.parametrize("side", SIDES)
def test_an_installed_start_beyond_the_bound_that_the_clicks_agree_with_is_reported_as_stopped_on_it(side):
    # Another tool's file can hold a wrist further out than this fit allows; the clicks then pull back out.
    samples, clicks, truth = _take_with_the_wrist_beyond_the_bound(2, 1.0)
    fit = optimize(samples, clicks, side, truth[side])
    assert fit.at_translation_limit is True and np.isclose(fit.offset.trans_m[2], TRANSLATION_BOUND_M, atol=1e-9)
    assert translation_apart_m(fit.offset, truth[side]) > 0.04


@pytest.mark.parametrize("side", SIDES)
def test_one_click_far_from_its_fingertip_is_discounted_and_pulls_no_harder_for_being_further_off(
    samples, clicks, side
):
    first = next(row for row, click in enumerate(clicks) if click[1] == side)

    def fit_with_the_first_click_off_by(miss_px):
        index, hand, finger, u, v = clicks[first]
        misplaced = [*clicks[:first], (index, hand, finger, u + miss_px, v), *clicks[first + 1 :]]
        return optimize(samples, misplaced, side, TRUTH[side])

    far, further = fit_with_the_first_click_off_by(300.0), fit_with_the_first_click_off_by(600.0)
    # A plain sum of squares is dragged several degrees and centimeters by one such click among forty.
    for fit in (far, further):
        assert fit.n_clicks == 40 and fit.rms_px > 40.0
        assert rotation_apart_deg(fit.offset, TRUTH[side]) < 2.0
        assert translation_apart_m(fit.offset, TRUTH[side]) < 0.008
    # Past the outlier scale a click's pull stops growing with its distance.
    assert rotation_apart_deg(far.offset, further.offset) < 0.1
    assert translation_apart_m(far.offset, further.offset) < 0.0005


def test_fewer_than_three_usable_clicks_is_no_fit(samples, clicks):
    left = [click for click in clicks if click[1] == "left"]
    assert optimize(samples, [], "left", ZERO) is None
    assert optimize(samples, left[:2], "left", ZERO) is None
    assert optimize(samples, left[:3], "left", ZERO).n_clicks == 3
    # The other hand's clicks do not count toward this hand's three.
    assert optimize(samples, left[:2] + [click for click in clicks if click[1] == "right"], "left", ZERO) is None


def test_clicks_on_a_hand_without_a_glove_pose_are_left_out(samples, clicks):
    left = [click for click in clicks if click[1] == "left"]
    first = left[0][0]
    ungloved = list(samples)
    ungloved[first] = dataclasses.replace(samples[first], hand_valid={"left": False, "right": True})
    fit = optimize(ungloved, left, "left", TRUTH["left"])
    assert fit.n_clicks == sum(click[0] != first for click in left) < len(left)


def test_clicks_on_fingertips_with_no_pixel_at_the_start_are_left_out():
    seen = placed_sample({"left": (-0.1, 0.0, 0.5), "right": (0.1, 0.0, 0.5)})
    behind = placed_sample({"left": (-0.1, 0.0, -0.5), "right": (0.1, 0.0, 0.5)})
    zeroed = placed_sample({"left": (0.0, 0.1, 0.6), "right": (0.1, 0.0, 0.5)})
    zeroed.hand_local["left"][TIP_SLOTS[1]] = 0.0
    samples = [seen, behind, zeroed]
    truth = {side: WristOffset(rot_deg=(4.0, -3.0, 5.0), trans_m=(0.005, 0.0, -0.005)) for side in SIDES}
    usable = true_clicks(samples, truth)
    assert {click[0] for click in usable if click[1] == "left"} == {0, 2}
    # A click on the hand behind the camera and one on the zeroed fingertip are offered as well.
    extra = [(1, "left", 0, 300.0, 300.0), (2, "left", 1, 300.0, 300.0)]
    fit = optimize(samples, usable + extra, "left", ZERO)
    assert fit.n_clicks == sum(click[1] == "left" for click in usable) == 9
    assert fit.rms_px < 0.01 and rotation_apart_deg(fit.offset, truth["left"]) < 0.05


def _hand_close_to_the_camera():
    """Three samples of a left hand 15 cm in front of the camera plane, its fingers across the picture under
    the zero offset, with a click on each of its true fingertips."""
    samples = [
        placed_sample({"left": point, "right": (0.1, 0.0, 0.5)})
        for point in ((-0.12, 0.0, 0.15), (-0.10, 0.04, 0.16), (-0.14, -0.03, 0.14))
    ]
    clicks = []
    for index, sample in enumerate(samples):
        for finger, (u, v) in enumerate(joints_px(sample, "left", ZERO)[list(TIP_SLOTS)]):
            clicks.append((index, "left", finger, float(u), float(v)))
    return samples, clicks


def test_which_clicks_a_fit_from_many_starts_uses_does_not_depend_on_where_the_hand_starts():
    samples, clicks = _hand_close_to_the_camera()
    # A start that points the fingers at the camera puts the long fingers' tips behind the camera plane.
    at_camera = WristOffset(rot_deg=(0.0, 90.0, 0.0))
    hidden = [
        np.isnan(joints_px(sample, "left", at_camera)[list(TIP_SLOTS)]).any(axis=1).sum() for sample in samples
    ]
    assert len(clicks) == 15 and min(hidden) >= 3
    # From that one start the fit takes only the clicks whose fingertip it can see there.
    alone = optimize(samples, clicks, "left", at_camera)
    assert alone is None or alone.n_clicks < 15
    # From many starts it takes every click, whichever start it was given, and finds the same answer.
    fits = [
        optimize(samples, clicks, "left", start, multi_start=True) for start in (at_camera, ZERO, nominal_start())
    ]
    for fit in fits:
        assert (fit.n_clicks, fit.n_frames) == (15, 3) and fit.rms_px < 0.01
        assert rotation_apart_deg(fit.offset, ZERO) < 0.05 and translation_apart_m(fit.offset, ZERO) < 1e-4


def test_a_fit_counts_the_frames_of_the_clicks_it_used_and_no_others():
    seen = placed_sample({"left": (-0.1, 0.0, 0.5), "right": (0.1, 0.0, 0.5)})
    ungloved = placed_sample(
        {"left": (0.0, 0.1, 0.6), "right": (0.1, 0.0, 0.5)}, valid={"left": False, "right": True}
    )
    zeroed = placed_sample({"left": (0.05, 0.05, 0.55), "right": (0.1, 0.0, 0.5)})
    zeroed.hand_local["left"][TIP_SLOTS[1]] = 0.0
    samples = [seen, ungloved, zeroed]
    clicks = [(index, "left", finger, 300.0 + 20.0 * finger, 300.0) for index in range(3) for finger in range(5)]
    fit = optimize(samples, clicks, "left", ZERO, multi_start=True)
    # Five clicks on the first frame, none on the frame without a glove pose, four on the frame whose index
    # fingertip the glove left out: two frames, not the three that were clicked on.
    assert (fit.n_clicks, fit.n_frames) == (9, 2)
    assert FitResult(ZERO, rms_px=1.0, n_clicks=3).n_frames == 0


def test_a_fingertip_pushed_behind_the_camera_costs_a_large_constant_not_a_nan():
    sample = placed_sample({"left": (-0.1, 0.0, 0.5), "right": (0.1, 0.0, 0.5)})
    clicks = [click for click in true_clicks([sample], {side: ZERO for side in SIDES}) if click[1] == "left"]
    scored = wrist_offset._click_set([sample], clicks, "left", frozenset())
    assert np.allclose(scored.residuals(wrist_in_controller(ZERO)), 0.0, atol=1e-9)
    assert scored.rms_px(wrist_in_controller(ZERO)) < 1e-9
    # A meter back along the controller's Z puts the whole hand behind the camera.
    behind = homogeneous(CORR[:3, :3], [0.0, 0.0, -1.0])
    assert np.array_equal(scored.residuals(behind), np.full(2 * len(clicks), 1e4))
    assert np.isclose(scored.rms_px(behind), 1e4 * np.sqrt(2.0))


def test_the_root_mean_square_is_the_unweighted_distance_per_fingertip():
    sample = placed_sample({"left": (-0.1, 0.0, 0.5), "right": (0.1, 0.0, 0.5)})
    exact = [click for click in true_clicks([sample], {side: ZERO for side in SIDES}) if click[1] == "left"]
    # Every click sits three pixels right and four down from its fingertip: five pixels away.
    shifted = [(index, side, finger, u + 3.0, v + 4.0) for index, side, finger, u, v in exact]
    earlier = {click[:3] for click in shifted[:1]}
    scored = wrist_offset._click_set([sample], shifted, "left", earlier)
    assert np.isclose(scored.rms_px(wrist_in_controller(ZERO)), 5.0)
    weighted = scored.residuals(wrist_in_controller(ZERO)).reshape(-1, 2)
    assert np.allclose(
        weighted / np.sqrt(wrist_offset._click_weights(np.array([True] + [False] * 4)))[:, None], [-3.0, -4.0]
    )


def test_samples_from_different_cameras_are_each_projected_with_their_own():
    wide = placed_sample({"left": (-0.1, 0.0, 0.5), "right": (0.1, 0.0, 0.5)})
    narrow = placed_sample(
        {"left": (0.0, 0.05, 0.6), "right": (0.1, 0.0, 0.5)},
        dataclasses.replace(INTRINSICS, K=INTRINSICS.K * [[1.5], [1.5], [1.0]]),
    )
    samples = [wide, narrow, wide]
    offset = WristOffset(rot_deg=(6.0, 4.0, -5.0), trans_m=(0.0, 0.01, 0.0))
    clicks = [click for click in true_clicks(samples, {side: offset for side in SIDES}) if click[1] == "left"]
    scored = wrist_offset._click_set(samples, clicks, "left", frozenset())
    assert len(scored.cameras) == 2 and sorted(len(rows) for _, rows in scored.cameras) == [5, 10]
    assert np.allclose(scored.pixels(wrist_in_controller(offset)), [click[3:] for click in clicks])
    fit = optimize(samples, clicks, "left", ZERO)
    assert fit.rms_px < 0.01 and rotation_apart_deg(fit.offset, offset) < 0.05


def test_earlier_and_new_clicks_each_share_half_the_weight_at_a_mean_of_one():
    weights = wrist_offset._click_weights(np.array([True] * 6 + [False] * 2))
    assert np.isclose(weights.mean(), 1.0)
    assert np.isclose(weights[:6].sum(), weights[6:].sum()) and np.allclose(weights[6:], 3.0 * weights[0])
    # With only one kind present there is nothing to balance.
    assert np.array_equal(wrist_offset._click_weights(np.array([True] * 4)), np.ones(4))
    assert np.array_equal(wrist_offset._click_weights(np.array([False] * 4)), np.ones(4))


def test_a_few_new_clicks_are_not_outvoted_by_the_many_earlier_ones(samples):
    # The earlier clicks say one thing and the newest sample's clicks another, two centimeters away.
    other = {"left": _moved(TRUTH["left"], (0.0, 0.0, 0.0), (0.02, 0.0, 0.0)), "right": TRUTH["right"]}
    old = [click for click in true_clicks(samples[:-1]) if click[1] == "left"]
    new = [click for click in true_clicks(samples, other) if click[1] == "left" and click[0] == len(samples) - 1]
    assert len(old) > 5 * len(new) > 0

    def error_on_new(fit):
        tips = joints_px(samples[-1], "left", fit.offset)[list(TIP_SLOTS)]
        return float(np.mean([np.hypot(*(tips[finger] - (u, v))) for _, _, finger, u, v in new]))

    balanced = optimize(samples, old + new, "left", TRUTH["left"], earlier={click[:3] for click in old})
    uniform = optimize(samples, old + new, "left", TRUTH["left"])
    assert error_on_new(balanced) < 0.7 * error_on_new(uniform)
    # Naming every click as earlier leaves nothing new to favour, which is the uniform fit again.
    all_earlier = optimize(samples, old + new, "left", TRUTH["left"], earlier={click[:3] for click in old + new})
    assert np.allclose(all_earlier.offset.rot_deg, uniform.offset.rot_deg, atol=1e-6)


def test_the_saved_record_has_the_shape_its_readers_depend_on():
    offsets = {"left": OFFSETS[1], "right": OFFSETS[2]}
    now = datetime(2026, 3, 4, 5, 6, 7, tzinfo=timezone(timedelta(hours=9)))
    record = json.loads(json.dumps(offsets_record(offsets, n_samples=40, now=now)))
    assert list(record) == [
        "calibrated_at",
        "pose_source",
        "note",
        "n_samples",
        "corr_left_deg",
        "corr_right_deg",
        "left",
        "right",
        # Added after every key readers outside this repository use, which are above and as they were.
        "schema_version",
        "provenance",
    ]
    assert record["schema_version"] == 1
    assert record["provenance"] == {
        "producer": {"software": "egocap", "version": metadata.version("egocap"), "tool": "wrist_offset_fit"},
        # A wrist-offset fit is not graded, and a caller that states no rule leaves none.
        "grade": None,
        "install_rule": None,
    }
    written = datetime.fromisoformat(record["calibrated_at"])
    assert written == now and written.utcoffset() is not None and written.microsecond == 0
    assert record["n_samples"] == 40 and record["corr_left_deg"] == record["corr_right_deg"] == [0, -90, 0]
    assert "T_world_wrist = T_world_controller @ inv([R|t]) @ R_corr" in record["note"]
    for side in SIDES:
        rotation, translation = export_offset(offsets[side])
        assert list(record[side]) == [
            "rot_about_origin_deg",
            "trans_offset_m",
            f"hand_{side}_pico_rotation",
            f"hand_{side}_pico_translation",
        ]
        assert record[side]["rot_about_origin_deg"] == list(offsets[side].rot_deg)
        assert record[side]["trans_offset_m"] == list(offsets[side].trans_m)
        assert np.allclose(record[side][f"hand_{side}_pico_rotation"], rotation)
        assert np.allclose(record[side][f"hand_{side}_pico_translation"], translation)


def test_the_saved_record_states_the_rule_its_install_was_held_to_and_what_it_was_held_against():
    offsets = {"left": OFFSETS[1], "right": OFFSETS[2]}
    fits = {"left": {"rms_px": 3.5, "clicks": 9, "frames": 4, "at_translation_limit": False}}
    record = json.loads(
        json.dumps(offsets_record(offsets, n_samples=4, install_rule="at least 8 clicks over 3 frames", fits=fits))
    )
    statement = record["provenance"]
    assert (statement["grade"], statement["install_rule"]) == (None, "at least 8 clicks over 3 frames")
    # A hand the caller names no fit for kept the offset it had: said as a null, never left out.
    assert statement["evidence"] == {"left": fits["left"], "right": None}
    # The offsets read back as they did before the file stated any of this.
    for side in SIDES:
        assert np.allclose(offsets_from_record(record)[side].trans_m, offsets[side].trans_m, atol=1e-9)
    without = {key: value for key, value in record.items() if key not in ("schema_version", "provenance")}
    for side in SIDES:
        assert np.allclose(offsets_from_record(without)[side].trans_m, offsets[side].trans_m, atol=1e-9)


def test_wrist_offsets_written_in_a_newer_layout_are_refused_and_an_older_or_unstated_one_is_read():
    record = offsets_record({"left": OFFSETS[1], "right": OFFSETS[2]}, n_samples=4)
    with pytest.raises(CalibrationFileError) as refused:
        offsets_from_record({**record, "schema_version": 2})
    assert str(refused.value) == (
        "wrist_calibration_offsets.json is written in layout 2, and this software reads up to layout 1: "
        "update the software, or calibrate again with this one"
    )
    # A newer layout is one however the number was written.
    for written in ("2", 2.0, "2.0"):
        with pytest.raises(CalibrationFileError, match="is written in layout 2"):
            offsets_from_record({**record, "schema_version": written})
    # A number of any length is refused in the sentence, and never raises.
    with pytest.raises(CalibrationFileError, match="^wrist_calibration_offsets.json is written in a layout far"):
        offsets_from_record({**record, "schema_version": "9" * 5000})
    for readable in (1, 0, "1", "two", None, True):
        assert set(offsets_from_record({**record, "schema_version": readable})) == set(SIDES)


def test_a_saved_record_says_its_poses_are_the_openxr_ones_and_one_without_the_stamp_is_another_sources():
    record = json.loads(json.dumps(offsets_record({"left": OFFSETS[1], "right": OFFSETS[2]}, n_samples=12)))
    assert record[POSE_SOURCE_KEY] == OPENXR_POSES == "openxr" and POSE_SOURCE_KEY == "pose_source"
    assert pose_source_problem(record, WRIST_OFFSETS) is None
    # Another tracking source's offsets have the same keys: they read, and only the stamp tells them apart.
    for foreign in (
        {},
        {POSE_SOURCE_KEY: "other tracking"},
        {POSE_SOURCE_KEY: None},
        {POSE_SOURCE_KEY: ["openxr"]},
    ):
        unstamped = {key: value for key, value in record.items() if key != POSE_SOURCE_KEY} | foreign
        assert set(offsets_from_record(unstamped)) == set(SIDES)
        # One that names no source cannot be told apart from one, and its sentence says only that.
        said = (
            "does not state its pose source: calibrate again to stamp it"
            if foreign.get(POSE_SOURCE_KEY) is None
            else "was made with another tracking source or another tool: calibrate again"
        )
        assert pose_source_problem(unstamped, WRIST_OFFSETS) == f"wrist_calibration_offsets.json {said}"


def test_a_reader_following_the_saved_note_from_the_pose_as_recorded_rebuilds_the_fitted_wrist():
    take = make_take()
    sample = take.samples(n_samples=8)[3]
    record = json.loads(json.dumps(offsets_record(TRUTH, n_samples=8)))
    note = record["note"]
    # The note says which axes the controller pose must be in and gives the change of axes that gets it there.
    assert "recorded controller aim pose" in note and "X-forward, Y-left, Z-up axes, in meters" in note
    assert "R_flu = C @ R_openxr @ C^T and t_flu = C @ t_openxr with C = " in note
    C = np.array(json.loads(re.search(r"with C = (\[\[[-0-9, \[\]]*\]\])", note).group(1)))
    assert np.array_equal(C, R_FLU_FROM_OPENXR)
    for side in SIDES:
        recorded, entry = take.controllers[side][sample.frame_index], record[side]
        exported = homogeneous(entry[f"hand_{side}_pico_rotation"], entry[f"hand_{side}_pico_translation"])
        after = np.linalg.inv(exported) @ euler_pose(*record[f"corr_{side}_deg"])
        fitted = sample.controller_world[side] @ wrist_in_controller(TRUTH[side])
        assert np.allclose(homogeneous(C @ recorded[:3, :3] @ C.T, C @ recorded[:3, 3]) @ after, fitted)
        # The same chain on the pose in the axes it was recorded in puts the wrist centimeters away.
        assert np.linalg.norm(C @ (recorded @ after)[:3, 3] - fitted[:3, 3]) > 0.05


def test_a_record_is_stamped_with_the_present_and_its_utc_offset_by_default():
    before = datetime.now().astimezone().replace(microsecond=0)
    written = datetime.fromisoformat(offsets_record({side: ZERO for side in SIDES}, n_samples=3)["calibrated_at"])
    assert written.utcoffset() is not None and before <= written <= datetime.now().astimezone()
    # A time given without a zone is the station's local time, and is written with the local offset.
    local = datetime(2026, 1, 2, 3, 4, 5)
    stamped = datetime.fromisoformat(
        offsets_record({side: ZERO for side in SIDES}, n_samples=3, now=local)["calibrated_at"]
    )
    assert stamped.utcoffset() is not None and stamped.replace(tzinfo=None) == local


def test_offsets_read_back_from_a_record_are_the_ones_saved():
    offsets = {"left": OFFSETS[1], "right": OFFSETS[2]}
    read = offsets_from_record(json.loads(json.dumps(offsets_record(offsets, n_samples=12))))
    assert set(read) == set(SIDES)
    for side in SIDES:
        assert np.allclose(read[side].rot_deg, offsets[side].rot_deg)
        assert np.allclose(read[side].trans_m, offsets[side].trans_m)


def test_a_record_is_read_through_its_exported_pair_and_nothing_else():
    offsets = {"left": OFFSETS[1], "right": OFFSETS[2]}
    record = offsets_record(offsets, n_samples=12)
    # Another tool's file carries angles relative to its own base, no timestamp and, from an older one, no
    # correction; the correction it does state is the same turn written with other angles.
    record["corr_left_deg"] = [180.0, -90.0, 180.0]
    del record["calibrated_at"], record["note"], record["n_samples"], record["corr_right_deg"]
    for side in SIDES:
        record[side]["rot_about_origin_deg"] = [1.0, 2.0, 3.0]
        del record[side]["trans_offset_m"]
    read = offsets_from_record(record)
    for side in SIDES:
        assert np.allclose(wrist_in_controller(read[side]), wrist_in_controller(offsets[side]))


@pytest.mark.parametrize("key", ["corr_left_deg", "corr_right_deg"])
@pytest.mark.parametrize(
    "stated, reason",
    [
        ([0.0, 0.0, 0.0], "is [0.0, 0.0, 0.0], and this software reads offsets made with [0.0, -90.0, 0.0]"),
        ([0.0, 90.0, 0.0], "is [0.0, 90.0, 0.0], and this software reads offsets made with [0.0, -90.0, 0.0]"),
        ([0.0, -90.0], "must hold 3 finite numbers"),
        ("quarter turn", "is not numeric"),
        (None, "must hold 3 finite numbers"),
    ],
)
def test_a_record_that_states_another_correction_than_this_softwares_is_refused(key, stated, reason):
    record = offsets_record({"left": OFFSETS[1], "right": OFFSETS[2]}, n_samples=12)
    record[key] = stated
    # The exported pair alone would read back as a wrist the file's own readers do not rebuild.
    with pytest.raises(CalibrationFileError) as refused:
        offsets_from_record(record)
    assert str(refused.value).startswith(f"{WRIST_OFFSETS}: {key} ") and reason in str(refused.value)
    # Another correction is said as such, apart from a correction that cannot be read at all.
    assert isinstance(refused.value, OtherCorrection) is (isinstance(stated, list) and len(stated) == 3)


@pytest.mark.parametrize("key", ["corr_left_deg", "corr_right_deg"])
@pytest.mark.parametrize(
    "stated", [[0.0, -89.99999, 0.0], [1e-5, -90.00001, -1e-5], [180.0, -90.0, 180.0], [0.004, -90.0, 0.0]]
)
def test_a_stated_correction_that_differs_by_what_a_written_file_rounds_away_is_this_softwares(key, stated):
    offsets = {"left": OFFSETS[1], "right": OFFSETS[2]}
    record = offsets_record(offsets, n_samples=12)
    record[key] = stated
    # Read as offsets made with this software's correction, which is what the stated one is.
    read = offsets_from_record(record)
    for side in SIDES:
        assert rotation_apart_deg(read[side], offsets[side]) < 1e-4


@pytest.mark.parametrize("stated", [[0.0, -89.9, 0.0], [0.05, -90.0, 0.0], [0.0, -90.0, 1.0]])
def test_a_stated_correction_a_fit_could_tell_from_this_softwares_is_another_one(stated):
    record = offsets_record({"left": OFFSETS[1], "right": OFFSETS[2]}, n_samples=12)
    record["corr_left_deg"] = stated
    with pytest.raises(OtherCorrection):
        offsets_from_record(record)


def _record_with(side, key, value):
    record = offsets_record({"left": OFFSETS[1], "right": OFFSETS[2]}, n_samples=12)
    record[side][key] = value
    return record


SKEWED = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.2], [0.0, 0.0, 1.0]]
MIRRORED = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]


@pytest.mark.parametrize(
    "record, reason",
    [
        ({"right": {}}, "the left hand's entry is missing"),
        ({"left": [1, 2, 3]}, "the left hand's entry is missing"),
        (
            _record_with("left", "hand_left_pico_rotation", None),
            "hand_left_pico_rotation must hold 3x3 finite numbers",
        ),
        (_record_with("left", "hand_left_pico_rotation", [[1, 0], [0, 1]]), "must hold 3x3 finite numbers"),
        (
            _record_with("left", "hand_left_pico_rotation", [[1, 0, 0], [0, 1], [0]]),
            "hand_left_pico_rotation is not numeric",
        ),
        (_record_with("left", "hand_left_pico_rotation", "identity"), "hand_left_pico_rotation is not numeric"),
        (
            _record_with("left", "hand_left_pico_rotation", SKEWED),
            "hand_left_pico_rotation is not a rotation matrix",
        ),
        (
            _record_with("left", "hand_left_pico_rotation", MIRRORED),
            "hand_left_pico_rotation is not a rotation matrix",
        ),
        (
            _record_with("right", "hand_right_pico_translation", [0.1, 0.2]),
            "hand_right_pico_translation must hold 3 finite",
        ),
        (
            _record_with("right", "hand_right_pico_translation", [0.1, float("nan"), 0.2]),
            "must hold 3 finite numbers",
        ),
        (
            _record_with("right", "hand_right_pico_translation", {"x": 1}),
            "hand_right_pico_translation is not numeric",
        ),
        # A whole number of four hundred digits, as a hand-edited file can hold: too large for any float.
        (
            _record_with("right", "hand_right_pico_translation", [10**400, 0.0, 0.0]),
            "hand_right_pico_translation is not numeric",
        ),
        (
            _record_with("left", "hand_left_pico_rotation", [[10**400, 0, 0], [0, 1, 0], [0, 0, 1]]),
            "hand_left_pico_rotation is not numeric",
        ),
    ],
)
def test_a_malformed_record_is_refused_naming_the_file(record, reason):
    with pytest.raises(CalibrationFileError) as refused:
        offsets_from_record(record)
    assert str(refused.value).startswith(f"{WRIST_OFFSETS}: ") and reason in str(refused.value)
    with pytest.raises(CalibrationFileError, match="^station_copy.json: "):
        offsets_from_record(record, "station_copy.json")


def test_a_file_with_a_number_too_large_for_a_float_is_refused_as_read_from_its_json():
    record = offsets_record({"left": OFFSETS[1], "right": OFFSETS[2]}, n_samples=12)
    text = json.dumps(record).replace(
        json.dumps(record["left"]["hand_left_pico_translation"][0]), "1" + "0" * 400, 1
    )
    with pytest.raises(CalibrationFileError) as refused:
        offsets_from_record(json.loads(text))
    assert str(refused.value) == f"{WRIST_OFFSETS}: hand_left_pico_translation is not numeric"


# --- how a controller is taken to be worn before any fit ---------------------------------------------------------

NOMINAL = nominal_start()
#: The default transform from a controller's aim pose to the wrist joint that this repository's glove plugin
#: ships for another headset's controller on the glove maker's mount, as XYZW quaternions in OpenXR axes:
#: ``kLeftHandOffset`` and ``kRightHandOffset`` in
#: ``src/plugins/manus/core/inc/manus/manus_hand_tracking_plugin.hpp``.
PLUGIN_AIM_TO_WRIST_XYZW = {"left": (-0.744, -0.445, -0.282, 0.411), "right": (-0.744, 0.445, 0.282, 0.411)}


def _plugin_wrist_in_controller(side):
    """The plugin's default mounting as this module writes one: the wrist frame in the controller's
    forward-left-up axes. The wrist joint has the OpenXR hand axes, which a left wrist frame keeps and a
    right one turns half round its length (see ``SKELETON_IN_WRIST``)."""
    joint_in_aim = Rotation.from_quat(PLUGIN_AIM_TO_WRIST_XYZW[side]).as_matrix()
    return R_FLU_FROM_OPENXR @ joint_in_aim @ euler_pose(0.0, 0.0, 0.0 if side == "left" else 180.0)[:3, :3]


def _apart_deg(first, second):
    return float(np.degrees(np.arccos(np.clip((np.trace(first.T @ second) - 1.0) / 2.0, -1.0, 1.0))))


def test_the_nominal_mounting_is_the_untouched_frame_turned_half_round_the_back_of_hand_normal():
    assert NOMINAL == WristOffset(rot_deg=(0.0, 180.0, 0.0), trans_m=(0.0, 0.0, 0.0))
    assert wrist_offset.NOMINAL_START_ROT_DEG == (0.0, 180.0, 0.0) and nominal_start() == NOMINAL
    nominal, untouched = wrist_in_controller(NOMINAL), wrist_in_controller(ZERO)
    # The wrist's Y is the back-of-hand normal: it stays where the untouched frame has it, and the fingers
    # and the thumb side are both reversed. The origin is where it was.
    assert np.allclose(nominal, untouched @ np.diag([-1.0, 1.0, -1.0, 1.0]))
    assert np.isclose(rotation_apart_deg(ZERO, NOMINAL), 180.0)
    # In the OpenXR aim pose's axes (X right, Y up, -Z along the pointing ray): the fingers run back along
    # the pointing ray, the thumb side lies below the controller, so its top faces the little-finger side.
    in_aim = R_FLU_FROM_OPENXR.T @ nominal[:3, :3]
    fingers, thumb, wrist_y = in_aim @ [0.0, 0.0, -1.0], in_aim @ [1.0, 0.0, 0.0], in_aim @ [0.0, 1.0, 0.0]
    assert np.allclose(fingers, [0.0, 0.0, 1.0]) and np.allclose(thumb, [0.0, -1.0, 0.0])
    assert np.allclose(wrist_y, [-1.0, 0.0, 0.0])


def test_the_nominal_mounting_holds_the_two_hands_as_mirror_images():
    nominal = wrist_in_controller(NOMINAL)[:3, :3]
    across = np.diag([1.0, -1.0, 1.0])
    # A mirror across the body turns a left wrist frame into a right one: X and Z mirrored, Y mirrored and
    # reversed, since a right wrist's Y leaves the palm where a left one's leaves the back of the hand.
    assert np.allclose(across @ nominal @ across, nominal)
    # So the back of the left hand faces its controller's left and the back of the right hand its right.
    back_of_hand = {"left": nominal @ [0.0, 1.0, 0.0], "right": nominal @ [0.0, -1.0, 0.0]}
    assert np.allclose(back_of_hand["left"], [0.0, 1.0, 0.0]) and np.allclose(
        back_of_hand["right"], [0.0, -1.0, 0.0]
    )
    # The skeletons seated in those frames are mirror images too: the fingers of both run back along the
    # pointing ray, and their palms face opposite sides of the controller.
    for side, palm in (("left", [0.0, -1.0, 0.0]), ("right", [0.0, 1.0, 0.0])):
        seated = nominal @ SKELETON_IN_WRIST[side][:3, :3]
        assert np.allclose(seated @ [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]) and np.allclose(
            seated @ [1.0, 0.0, 0.0], palm
        )


@pytest.mark.parametrize("side", SIDES)
def test_the_nominal_mounting_is_not_the_glove_plugins_default_which_is_for_another_headsets_mount(side):
    # The plugin's default is for a controller of another headset on the glove maker's mount for it. The
    # nominal here is for a controller strapped on pointing back along the forearm: most of a half turn away.
    plugin = _plugin_wrist_in_controller(side)
    assert 150.0 < _apart_deg(wrist_in_controller(NOMINAL)[:3, :3], plugin) < 160.0
    # Neither is near the untouched frame, the hand of someone holding the controller.
    assert _apart_deg(wrist_in_controller(ZERO)[:3, :3], plugin) > 165.0


def _seen_from_above(side, mount_tilt_deg=(0.0, 0.0, 0.0)):
    """A hand held palm down in front of its wearer, fingers pointing away, seen by a camera looking straight
    down with the wearer at the bottom of the picture; its controller is strapped on pointing back along the
    forearm with its top toward the little-finger side, tilted from that by ``mount_tilt_deg``."""
    away, up = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    # The left hand is on the wearer's left, and either thumb points to the body's middle.
    to_own_side = np.array([0.0, 1.0, 0.0]) if side == "left" else np.array([0.0, -1.0, 0.0])
    # The controller's axes, forward-left-up: pointing back at the wearer, its top to the little-finger side.
    forward, top = -away, to_own_side
    controller = homogeneous(
        np.column_stack([forward, np.cross(top, forward), top]), 0.4 * away + 0.15 * to_own_side
    )
    controller = controller @ euler_pose(*mount_tilt_deg)
    # The camera's optical axes in the world: X to the wearer's right, Y toward the wearer, Z straight down.
    world_camera = homogeneous(np.column_stack([[0.0, -1.0, 0.0], -away, -up]), 0.5 * up + 0.4 * away)
    return HandSample(
        frame_index=0,
        intrinsics=INTRINSICS,
        T_camera_world=np.linalg.inv(world_camera),
        controller_world={hand: controller for hand in SIDES},
        hand_local={hand: splayed_hand(hand, curl_deg=0.0) for hand in SIDES},
        hand_valid={hand: True for hand in SIDES},
    )


def _drawn(sample, side, offset):
    """Where a hand is drawn in the picture: how far its middle fingertip lies above its wrist, and how far
    its thumb tip lies toward the body's middle from its little fingertip, in pixels."""
    joints = joints_px(sample, side, offset)
    wrist, thumb, middle, little = joints[0], joints[TIP_SLOTS[0]], joints[TIP_SLOTS[2]], joints[TIP_SLOTS[4]]
    # The wearer is at the bottom of the picture and the left hand on its left: the middle is to the right of
    # a left hand and to the left of a right one.
    toward_middle = 1.0 if side == "left" else -1.0
    return wrist[1] - middle[1], toward_middle * (thumb[0] - little[0])


@pytest.mark.parametrize("side", SIDES)
def test_a_palm_down_hand_seen_from_above_is_drawn_the_right_way_round_from_the_nominal_and_not_from_untouched(
    side,
):
    sample = _seen_from_above(side)
    # The mount in words is the nominal in numbers: the hand is drawn where it is, back of the hand up.
    wrist = sample.controller_world[side] @ wrist_in_controller(NOMINAL)
    fingers, thumb_side, wrist_y = wrist[:3, :3] @ [0.0, 0.0, -1.0], wrist[:3, 0], wrist[:3, 1]
    inward = [0.0, -1.0, 0.0] if side == "left" else [0.0, 1.0, 0.0]
    assert np.allclose(fingers, [1.0, 0.0, 0.0]) and np.allclose(thumb_side, inward)
    assert np.allclose(wrist_y, [0.0, 0.0, 1.0] if side == "left" else [0.0, 0.0, -1.0])
    fingers_up, thumb_inside = _drawn(sample, side, NOMINAL)
    # Fingers away from the wearer, up the picture, and the thumb on the inner side: as the real hand is.
    assert fingers_up > 100.0 and thumb_inside > 50.0
    # From the untouched frame both are reversed: fingers toward the wearer, thumb on the outer side.
    fingers_up, thumb_inside = _drawn(sample, side, ZERO)
    assert fingers_up < -100.0 and thumb_inside < -50.0


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("tilt", [-35.0, 35.0])
def test_a_mount_tilted_some_tens_of_degrees_from_the_nominal_is_still_drawn_the_right_way_round(side, axis, tilt):
    turn = [0.0, 0.0, 0.0]
    turn[axis] = tilt
    # The start is the right way round, not exact: the drawn hand is tilted by what the mount is, and its
    # fingers still point up the picture with the thumb on the inner side.
    fingers_up, thumb_inside = _drawn(_seen_from_above(side, tuple(turn)), side, NOMINAL)
    assert fingers_up > 50.0 and thumb_inside > 20.0


#: A mount a few tens of degrees from the nominal one, and some centimeters through the back of the hand.
NEAR_NOMINAL = {
    side: WristOffset(
        rot_deg=offset_from_wrist_in_controller(
            wrist_in_controller(NOMINAL) @ euler_pose(20.0, -25.0, 15.0)
        ).rot_deg,
        trans_m=(0.0, 0.06 if side == "left" else -0.06, 0.01),
    )
    for side in SIDES
}


@pytest.mark.parametrize("side", SIDES)
def test_a_wearers_hand_is_first_drawn_within_a_quarter_turn_of_where_it_is_for_a_mount_near_the_nominal(side):
    samples = worn_take(NEAR_NOMINAL).samples(n_samples=40)
    assert 30.0 < rotation_apart_deg(NOMINAL, NEAR_NOMINAL[side]) < 45.0
    assert rotation_apart_deg(ZERO, NEAR_NOMINAL[side]) > 135.0

    def fingers_px(sample, offset):
        """Which way the middle finger is drawn in the picture, from the wrist to its tip."""
        joints = joints_px(sample, side, offset)
        along = joints[TIP_SLOTS[2]] - joints[0]
        return along / np.linalg.norm(along)

    first = samples[0]
    truly, nominally, untouched = (fingers_px(first, offset) for offset in (NEAR_NOMINAL[side], NOMINAL, ZERO))
    # In the first frame the drawn fingers point within a quarter turn of the real ones, and from an untouched
    # controller frame they do not.
    assert truly @ nominally > 0.0 and truly @ untouched < 0.0


def test_a_quarter_turn_turns_the_hand_in_place_and_two_kinds_reach_every_way_round():
    offset = WristOffset(rot_deg=(25.0, -40.0, 100.0), trans_m=(0.02, -0.03, 0.08))
    assert set(QUARTER_TURNS) == {"roll", "swing"}
    rolled, swung = turned(offset, "roll"), turned(offset, "swing")
    for after in (rolled, swung):
        assert np.isclose(rotation_apart_deg(after, offset), 90.0) and np.allclose(after.trans_m, offset.trans_m)
    # A roll is about the hand's length, which the fingers lie along: they keep pointing where they did.
    fingers = [0.0, 0.0, -1.0]
    assert np.allclose(
        wrist_in_controller(rolled)[:3, :3] @ fingers, wrist_in_controller(offset)[:3, :3] @ fingers
    )
    # A swing tips them a quarter turn over, and two of them point them the other way.
    twice = wrist_in_controller(turned(swung, "swing"))[:3, :3] @ fingers
    assert np.allclose(twice, -(wrist_in_controller(offset)[:3, :3] @ fingers))
    back = offset
    for _ in range(4):
        back = turned(back, "roll")
    assert np.allclose(wrist_in_controller(back), wrist_in_controller(offset))
    # Rolls and swings between them reach each of the 24 ways a hand can lie along the axes.
    reached, frontier = [wrist_in_controller(ZERO)[:3, :3]], [ZERO]
    while frontier:
        current = frontier.pop()
        for about in QUARTER_TURNS:
            after = turned(current, about)
            pose = wrist_in_controller(after)[:3, :3]
            if not any(np.allclose(pose, seen, atol=1e-9) for seen in reached):
                reached.append(pose)
                frontier.append(after)
    assert len(reached) == 24


# --- a head camera with a fisheye lens --------------------------------------------------------------------------

#: A fisheye whose radial curve turns back 60.4 degrees off the axis: it places nothing further out.
FOLDING_FISHEYE = dataclasses.replace(FISHEYE_INTRINSICS, dist=np.array([-0.3, 0.0, 0.0, 0.0]))


@pytest.fixture(scope="module")
def fisheye_samples():
    return make_take().samples(FISHEYE_INTRINSICS, n_samples=8)


def test_a_fisheye_sample_carries_its_lens_model_and_puts_the_hand_where_that_lens_does(fisheye_samples, samples):
    seen, flat = fisheye_samples[3], samples[3]
    assert seen.intrinsics.model == "fisheye" and seen.intrinsics.dist.shape == (4,)
    assert flat.intrinsics.model == PINHOLE and seen.frame_index == flat.frame_index
    # The same hand in the same frame: each camera puts its joints where its own lens does.
    through_fisheye, through_pinhole = (
        joints_px(seen, "left", TRUTH["left"]),
        joints_px(flat, "left", TRUTH["left"]),
    )
    assert np.isfinite(through_fisheye).all() and np.isfinite(through_pinhole).all()
    assert np.linalg.norm(through_fisheye - through_pinhole, axis=1).max() > 30.0
    wrist = seen.T_camera_world @ seen.controller_world["left"] @ wrist_in_controller(TRUTH["left"])
    assert np.allclose(through_fisheye[0], project([wrist[:3, 3]], FISHEYE_INTRINSICS)[0])


@pytest.mark.parametrize("side", SIDES)
def test_a_first_fit_through_a_fisheye_head_camera_recovers_the_offset(fisheye_samples, side):
    clicks = true_clicks(fisheye_samples, noise_px=0.3)
    fit = optimize(fisheye_samples, clicks, side, ZERO, multi_start=True)
    assert rotation_apart_deg(fit.offset, TRUTH[side]) < 1.0
    assert translation_apart_m(fit.offset, TRUTH[side]) < 0.003
    assert fit.rms_px < 1.5 and fit.n_clicks == sum(click[1] == side for click in clicks) >= 20
    assert fit.at_translation_limit is False


def test_clicks_made_through_a_fisheye_lens_are_not_explained_by_the_same_numbers_read_as_a_pinhole(
    fisheye_samples,
):
    clicks = [click for click in true_clicks(fisheye_samples) if click[1] == "left"]
    right_lens = optimize(fisheye_samples, clicks, "left", TRUTH["left"])
    assert right_lens.rms_px < 0.01
    # The camera's matrix kept and its lens taken for a plain one: the fingertips no longer line up.
    misread = Intrinsics(FISHEYE_INTRINSICS.K, np.zeros(5), FRAME_WH, {}, PINHOLE)
    as_pinhole = [dataclasses.replace(sample, intrinsics=misread) for sample in fisheye_samples]
    wrong_lens = optimize(as_pinhole, clicks, "left", TRUTH["left"])
    assert wrong_lens.rms_px > 3.0 and translation_apart_m(wrong_lens.offset, TRUTH["left"]) > 0.005


def test_samples_whose_cameras_differ_in_lens_model_alone_are_each_projected_with_their_own():
    # The same matrix and the same four coefficients, under one model and under the other.
    numbers = np.array([-0.03, 0.004, -0.001, 0.0002])
    as_pinhole = Intrinsics(FISHEYE_INTRINSICS.K, numbers, FRAME_WH, {}, PINHOLE)
    as_fisheye = Intrinsics(FISHEYE_INTRINSICS.K, numbers, FRAME_WH, {}, "fisheye")
    samples = [
        placed_sample({"left": (-0.25, 0.0, 0.5), "right": (0.1, 0.0, 0.5)}, as_pinhole),
        # The second hand is held well to the side, its fingertips 43 to 49 degrees off the axis, where the
        # two lenses put the same point tens of pixels apart.
        placed_sample({"left": (-0.75, 0.05, 0.6), "right": (0.1, 0.0, 0.5)}, as_fisheye),
    ]
    offset = WristOffset(rot_deg=(6.0, 4.0, -5.0), trans_m=(0.0, 0.01, 0.0))
    clicks = [click for click in true_clicks(samples, {side: offset for side in SIDES}) if click[1] == "left"]
    scored = wrist_offset._click_set(samples, clicks, "left", frozenset())
    assert sorted(camera.model for camera, _ in scored.cameras) == ["fisheye", PINHOLE]
    assert np.allclose(scored.pixels(wrist_in_controller(offset)), [click[3:] for click in clicks])
    # Projected with one camera for both, the second sample's fingertips land elsewhere.
    one_camera = wrist_offset._click_set(
        [samples[0], dataclasses.replace(samples[1], intrinsics=as_pinhole)], clicks, "left", frozenset()
    )
    assert len(one_camera.cameras) == 1 and one_camera.rms_px(wrist_in_controller(offset)) > 40.0


def test_a_fingertip_pushed_past_the_lens_models_reach_costs_the_same_constant_as_one_behind_the_camera():
    sample = placed_sample({"left": (-0.1, 0.0, 0.5), "right": (0.1, 0.0, 0.5)}, FOLDING_FISHEYE)
    clicks = [click for click in true_clicks([sample], {side: ZERO for side in SIDES}) if click[1] == "left"]
    scored = wrist_offset._click_set([sample], clicks, "left", frozenset())
    assert len(clicks) == 5 and np.allclose(scored.residuals(wrist_in_controller(ZERO)), 0.0, atol=1e-9)
    # Two meters to the side at half a meter's depth the whole hand is 75 degrees off the axis, in front of
    # the camera and beyond where this lens's curve turns: left to itself the model would fold it back in.
    aside = homogeneous(CORR[:3, :3], [1.9, 0.0, 0.0])
    in_camera = (sample.controller_world["left"] @ aside)[:3, 3]
    assert in_camera[2] > 0.4 and np.degrees(np.arctan2(abs(in_camera[0]), in_camera[2])) > 70.0
    assert np.array_equal(scored.residuals(aside), np.full(2 * len(clicks), 1e4))
    # Through the lens that reaches that far, the same hand has pixels and an ordinary error.
    reaching = placed_sample({"left": (-0.1, 0.0, 0.5), "right": (0.1, 0.0, 0.5)}, FISHEYE_INTRINSICS)
    seen = wrist_offset._click_set([reaching], clicks, "left", frozenset())
    assert np.abs(seen.residuals(aside)).max() < 5000.0
    assert field_angle_deg(seen.pixels(aside), FISHEYE_INTRINSICS).min() > 70.0


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("curl_deg", [0.0, 10.0, 25.0])
def test_the_fingers_of_an_open_or_relaxed_hand_run_outward_from_the_wrist(side, curl_deg):
    assert fingers_run_outward(splayed_hand(side, curl_deg)) is True


def test_a_finger_curled_back_on_itself_does_not_run_outward_though_its_skeleton_is_sound():
    # A fist: every bone bent further than the last, until the tip comes back toward the wrist.
    assert fingers_run_outward(splayed_hand("left", 70.0)) is False


@pytest.mark.parametrize("side", SIDES)
def test_a_skeleton_delivered_in_another_joint_order_does_not_run_outward_in_any_pose(side):
    for curl_deg in (0.0, 10.0, 25.0):
        hand = splayed_hand(side, curl_deg)
        # One slot late, as from software that lists a joint before the wrist's fingers: each finger's first
        # slot then holds the fingertip before it.
        late = hand.copy()
        late[2:] = hand[1:-1]
        assert fingers_run_outward(late) is False
        # Each finger listed from its tip inward.
        inward = hand.copy()
        for slots in FINGER_SLOTS.values():
            inward[list(slots)] = hand[list(reversed(slots))]
        assert fingers_run_outward(inward) is False


def test_two_joints_at_the_same_distance_do_not_run_outward():
    hand = splayed_hand("right")
    hand[8] = hand[7]
    assert fingers_run_outward(hand) is False


def test_a_skeleton_with_a_joint_the_recorder_zeroed_cannot_be_judged():
    hand = splayed_hand("right")
    hand[7] = 0.0
    assert fingers_run_outward(hand) is None
    assert fingers_run_outward(np.zeros((JOINT_COUNT, 4, 4))) is None


def test_the_hands_a_shared_file_holds_this_tools_offsets_for_are_those_with_an_exported_key_or_no_object():
    ours = offsets_record({side: nominal_start() for side in wrist_offset.SIDES}, n_samples=3)
    other = {"left_wrist_T_tracker": [[1.0, 0, 0, 0]] * 4}
    assert wrist_offset.hands_with_offsets(ours) == ["left", "right"]
    # Another tool's keys alone, at the top level or inside a hand's entry, are no offset of this tool.
    assert wrist_offset.hands_with_offsets({"made_by": "another tool"}) == []
    assert wrist_offset.hands_with_offsets({"left": other, "right": {}}) == []
    assert wrist_offset.hands_with_offsets({"left": other, "right": ours["right"]}) == ["right"]
    # One exported key alone, or something that is no object, is this tool's and for its reader to refuse.
    assert wrist_offset.hands_with_offsets({"left": {"hand_left_pico_translation": "x"}, "right": None}) == [
        "left",
        "right",
    ]


def test_a_record_takes_over_the_keys_of_the_installed_file_it_does_not_write_itself_and_none_it_does():
    ours = offsets_record({side: nominal_start() for side in wrist_offset.SIDES}, n_samples=3)
    installed = {
        "made_by": {"tool": "another", "at": [1, 2.5e-07]},
        "n_samples": 99,
        "left": {"left_wrist_T_tracker": [[0.1, -0.0, 2**60, 1 / 3]] * 4, "hand_left_pico_translation": [9, 9, 9]},
        # Something that is no object under a hand's name has no key to keep.
        "right": [1, 2],
    }
    kept_as_it_was = json.dumps(installed, sort_keys=True)
    merged = wrist_offset.with_other_keys(ours, installed)
    assert json.dumps(merged["made_by"]) == json.dumps(installed["made_by"])
    assert json.dumps(merged["left"]["left_wrist_T_tracker"]) == json.dumps(
        installed["left"]["left_wrist_T_tracker"]
    )
    # What this tool writes is this tool's, whatever the file held under the same key.
    assert merged["n_samples"] == 3 and merged["right"] == ours["right"]
    assert {key: merged["left"][key] for key in ours["left"]} == ours["left"]
    assert set(merged) == set(ours) | {"made_by"}
    # Neither record is changed by it, and a file with nothing of another tool's gives the record back.
    assert json.dumps(installed, sort_keys=True) == kept_as_it_was
    assert wrist_offset.with_other_keys(ours, {}) == ours
    assert wrist_offset.with_other_keys(ours, ours) == ours
