# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import json
import logging

import numpy as np
import pytest
from calibration_synthetic import fisheye_project
from calibration_wrist_helpers import (
    FISHEYE_INTRINSICS,
    FRAME_WH,
    INTRINSICS,
    T_HEADSET_CAMERA,
    TRUTH,
    make_take,
    placed_controller,
    placed_sample,
    placed_take,
    splayed_hand,
)

from egocap.calibration import rectify
from egocap.calibration.camera_model import normalised_rays, project, project_world, resampled_K
from egocap.calibration.files import FISHEYE, PINHOLE, Intrinsics
from egocap.calibration.frames import invert_pose, openxr_poses_to_flu
from egocap.calibration.hand_view import (
    EDGE_MARGIN_S,
    EDGE_MARGIN_SHARE,
    JOINT_ORDER_PROBLEM,
    HandViewError,
    HandViewGuide,
    build_samples,
    joint_order_problems,
    overlay,
    scale_K,
)
from egocap.calibration.wrist_offset import (
    FINGER_SLOTS,
    SIDES,
    TIP_SLOTS,
    WristOffset,
    joints_px,
    wrist_in_controller,
)

# Points in the camera's optical frame: on its axis, just past the right edge of the image, far outside
# the image, and behind the camera.
CENTER = (0.0, 0.0, 0.5)
EDGE = (0.6, 0.0, 0.5)
OUTSIDE = (1.5, 0.0, 0.5)
BEHIND = (0.0, 0.0, -0.5)
ZERO = {side: WristOffset() for side in SIDES}
HALF_WH = (FRAME_WH[0] // 2, FRAME_WH[1] // 2)
HALF_SIZE_INTRINSICS = Intrinsics(
    K=scale_K(INTRINSICS.K, FRAME_WH, HALF_WH), dist=INTRINSICS.dist, image_size_wh=HALF_WH, record={}
)


def _pixel(point):
    return project([point], INTRINSICS)[0]


def _halved(pixel):
    """Where a pixel of the full picture lies in the picture at half the size."""
    return (np.asarray(pixel) + 0.5) / 2.0 - 0.5


def test_the_edge_point_is_outside_the_image_but_within_the_default_margin():
    assert FRAME_WH[0] < _pixel(EDGE)[0] < FRAME_WH[0] + 200.0 and _pixel(OUTSIDE)[0] > FRAME_WH[0] + 200.0
    assert np.allclose(_pixel(CENTER), [640.0, 400.0]) and np.isnan(_pixel(BEHIND)).all()


SKEWED_K = np.array([[700.0, 2.0, 640.0], [0.0, 710.0, 400.0], [0.0, 0.0, 1.0]])


def _refusal(from_wh, to_wh):
    return (
        f"The head camera's installed intrinsics are for a {from_wh[0]}x{from_wh[1]} image but its picture is "
        f"{to_wh[0]}x{to_wh[1]}, which is not that image at another scale. "
        "Calibrate the headset again at this size."
    )


def test_a_camera_matrix_is_scaled_with_the_image_it_describes():
    scaled = scale_K(SKEWED_K, (1280, 800), (320, 200))
    # A quarter of the pixels each way: the principal point's pixel centre moves three eighths of a pixel
    # short of a quarter of where it was, since the corner of the picture and not its first centre stays put.
    assert np.allclose(scaled, [[175.0, 0.5, 159.625], [0.0, 177.5, 99.625], [0.0, 0.0, 1.0]])
    assert np.array_equal(scale_K(SKEWED_K, (1280, 800), (1280, 800)), SKEWED_K) and SKEWED_K[0, 0] == 700.0


def test_the_shared_rule_for_a_resampled_picture_keeps_its_corner_and_is_undone_by_its_inverse():
    doubled = resampled_K(SKEWED_K, 2.0, 3.0)
    assert np.allclose(doubled, [[1400.0, 4.0, 1280.5], [0.0, 2130.0, 1201.0], [0.0, 0.0, 1.0]])
    # The corner of the picture, half a pixel before its first centre, is the corner at any scale.
    corner = np.linalg.inv(SKEWED_K) @ [-0.5, -0.5, 1.0]
    assert np.allclose(doubled @ corner, [-0.5, -0.5, 1.0])
    assert np.allclose(resampled_K(doubled, 0.5, 1.0 / 3.0), SKEWED_K)


def test_a_picture_halved_by_a_box_filter_is_scaled_as_the_corrected_pictures_tables_scale_it():
    halved = scale_K(SKEWED_K, (1280, 800), (640, 400))
    # The principal point alone, scaled, would sit a quarter of a pixel off.
    assert np.allclose(halved[:2, 2], [319.75, 199.75])
    assert np.allclose(rectify._before_box_filter(halved, 2), SKEWED_K)
    # A point of the scene lands on the same spot of the picture at either size: the centre of the halved
    # picture's pixel (i, j) is the middle of the block of four it is the mean of.
    point = np.array([0.1, -0.05, 1.0])
    full, small = SKEWED_K @ point, halved @ point
    assert np.allclose(full[:2] / full[2], 2.0 * (small[:2] / small[2]) + 0.5)


@pytest.mark.parametrize(
    "from_wh, to_wh",
    [
        # A resize rounds each side to whole pixels, so the two ratios need not be equal to the last digit.
        ((1280, 720), (854, 480)),
        ((854, 480), (1280, 720)),
        ((1280, 720), (1280, 721)),
        # The pixel is one of the coarser picture, whichever of the two that is.
        ((427, 240), (3840, 2160)),
        ((3840, 2160), (427, 240)),
        ((240, 427), (2160, 3840)),
    ],
)
def test_a_size_within_a_pixel_of_the_same_shape_is_the_same_picture_and_each_side_takes_its_own_ratio(
    from_wh, to_wh
):
    across, down = to_wh[0] / from_wh[0], to_wh[1] / from_wh[1]
    assert across != down
    expected = [
        [700.0 * across, 2.0 * across, 640.5 * across - 0.5],
        [0.0, 710.0 * down, 400.5 * down - 0.5],
        [0.0, 0.0, 1.0],
    ]
    assert np.allclose(scale_K(SKEWED_K, from_wh, to_wh), expected)


@pytest.mark.parametrize(
    "from_wh, to_wh",
    [
        # A 16:9 calibration and a 4:3 picture, either way round: one is a crop of the other.
        ((1280, 720), (640, 480)),
        ((640, 480), (1280, 720)),
        ((1280, 800), (640, 200)),
        ((1280, 800), (1280, 720)),
        ((800, 1280), (720, 1280)),
        # Two pixels off is past what a resize rounds away.
        ((1280, 720), (1280, 722)),
        ((1280, 720), (850, 480)),
        ((427, 240), (3840, 2180)),
    ],
)
def test_a_size_of_another_shape_is_refused_in_words_for_the_operator_and_never_stretched_to_fit(from_wh, to_wh):
    with pytest.raises(HandViewError) as refused:
        scale_K(SKEWED_K, from_wh, to_wh)
    assert str(refused.value) == _refusal(from_wh, to_wh)


def test_samples_are_spread_evenly_over_a_take_that_shows_the_hands_throughout():
    take = make_take(60)
    samples = take.samples(n_samples=8)
    assert [sample.frame_index for sample in samples] == [0, 8, 17, 25, 34, 42, 51, 59]
    assert all(sample.hand_valid == {"left": True, "right": True} for sample in samples)
    # A take with fewer frames than asked for, but enough of them, is used whole.
    assert [sample.frame_index for sample in make_take(25).samples()] == list(range(25))


def test_a_sample_carries_the_frames_tracking_in_forward_left_up_world_axes():
    take = make_take(60)
    sample = take.samples(n_samples=8)[3]
    frame = sample.frame_index
    world_camera = openxr_poses_to_flu(take.head[frame]) @ T_HEADSET_CAMERA
    assert np.allclose(sample.T_camera_world, invert_pose(world_camera))
    camera = sample.intrinsics
    assert np.array_equal(camera.K, INTRINSICS.K) and np.array_equal(camera.dist, INTRINSICS.dist)
    assert camera.model == PINHOLE and camera.image_size_wh == FRAME_WH
    for side in SIDES:
        assert np.allclose(sample.controller_world[side], openxr_poses_to_flu(take.controllers[side][frame]))
        assert np.array_equal(sample.hand_local[side], take.hands[side][frame])
        # The take was built around the true wrists, so under the true offset the hand is in the image.
        wrist = joints_px(sample, side, TRUTH[side])[0]
        assert 0 <= wrist[0] < FRAME_WH[0] and 0 <= wrist[1] < FRAME_WH[1]


def test_only_frames_with_tracking_and_a_gloved_hand_near_the_image_are_sampled():
    # The left hand comes into view at frame 10; the right is seen only in frame 3.
    take = placed_take(left=[OUTSIDE] * 10 + [CENTER] * 20, right=[BEHIND] * 3 + [CENTER] + [OUTSIDE] * 26)
    take.frame_valid[10:15] = False
    take.hands_valid["left"][15:17] = False
    take.hands_valid["right"][20:] = False
    samples = take.samples(n_samples=14)
    assert [sample.frame_index for sample in samples] == [3, *range(17, 30)]
    assert samples[0].hand_valid == {"left": True, "right": True}
    assert samples[4].hand_valid == {"left": True, "right": False}
    spread = take.samples(n_samples=6)
    assert [sample.frame_index for sample in spread] == [3, 19, 21, 24, 26, 29]


def test_the_first_and_last_seconds_of_a_take_are_not_sampled():
    take = make_take(60)
    # Thirty seconds at two frames a second: the three seconds at either end are six frames each.
    samples = take.samples(n_samples=8, frame_times=take.over(29.5))
    assert EDGE_MARGIN_S == 3.0
    assert [sample.frame_index for sample in samples] == [6, 13, 19, 26, 33, 40, 46, 53]
    # Without the frames' times there are no ends to tell, and the whole take is chosen from.
    assert [sample.frame_index for sample in take.samples(n_samples=8)][::7] == [0, 59]
    # A margin of the caller's own: a second and a half is three frames.
    wider = take.samples(n_samples=60, frame_times=take.over(29.5), edge_margin_s=1.5)
    assert [sample.frame_index for sample in wider] == list(range(3, 57))


def test_a_short_take_gives_up_a_share_of_its_length_at_either_end_and_keeps_its_middle():
    take = make_take(61)
    # Four seconds: 15 percent of them is 0.6 s, nine frames of a fifteenth of a second.
    samples = take.samples(n_samples=61, frame_times=take.over(4.0))
    assert EDGE_MARGIN_SHARE == 0.15
    assert [sample.frame_index for sample in samples] == list(range(9, 52))
    # A sixty-second take gives up the three seconds and no more.
    long = take.samples(n_samples=61, frame_times=take.over(60.0))
    assert [sample.frame_index for sample in long] == list(range(3, 58))


def test_a_take_whose_ends_are_bad_is_sampled_from_its_good_middle_only():
    take = make_take(60)
    times = take.over(29.5)
    # Recording starts before the headset tracks and the gloves send; the hands come up while the first
    # seconds run. At the end a hand goes down to stop the take, and its glove's last rows are missing.
    take.frame_valid[:3] = False
    take.hands_valid["left"][:5] = False
    take.hands_valid["right"][56:] = False
    samples = take.samples(n_samples=60, frame_times=times)
    assert [sample.frame_index for sample in samples] == list(range(6, 54))
    assert all(sample.hand_valid == {"left": True, "right": True} for sample in samples)


def test_frames_whose_time_is_not_a_number_are_left_out_with_the_ends_and_a_take_without_times_has_none():
    take = make_take(20)
    times = take.over(1.9)
    times[[4, 11]] = np.nan
    samples = take.samples(n_samples=20, frame_times=times)
    # Fifteen percent of 1.9 s is 0.285 s: two frames at either end.
    assert [sample.frame_index for sample in samples] == [3, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16]
    with pytest.raises(HandViewError, match="Only 0 head-camera frames"):
        take.samples(n_samples=20, frame_times=np.full(20, np.nan))


def test_frames_that_show_both_hands_are_chosen_from_when_there_are_enough_of_them():
    # The left hand is in view throughout; the right comes into view for frames 10 to 29.
    take = placed_take(left=[CENTER] * 40, right=[OUTSIDE] * 10 + [CENTER] * 20 + [OUTSIDE] * 10)
    samples = take.samples(n_samples=8)
    assert [sample.frame_index for sample in samples] == [10, 13, 15, 18, 21, 24, 26, 29]
    # A glove that sent no pose does not show its hand, wherever the controller is.
    take.hands_valid["right"][10:20] = False
    assert [sample.frame_index for sample in take.samples(n_samples=8)][::7] == [20, 29]


def test_frames_that_show_either_hand_are_fallen_back_on_and_say_which_hand_gave_a_pose(caplog):
    # Both hands show in three frames only, one fewer than eight samples need to fit from.
    take = placed_take(left=[CENTER] * 40, right=[OUTSIDE] * 10 + [CENTER] * 3 + [OUTSIDE] * 27)
    take.hands_valid["right"][20:] = False
    with caplog.at_level(logging.INFO, logger="isaaccapture.egocap.hand_view"):
        samples = take.samples(n_samples=8)
    assert [sample.frame_index for sample in samples] == [0, 6, 11, 17, 22, 28, 33, 39]
    assert [sample.hand_valid["right"] for sample in samples] == [True] * 4 + [False] * 4
    assert all(sample.hand_valid["left"] for sample in samples)
    assert caplog.messages == [
        "wrist offset sampling: of 40 frames away from the take's ends, 3 show both gloved hands and 40 "
        "either; choosing among those that show either"
    ]


def test_a_wrist_just_outside_the_image_counts_within_the_margin_only():
    take = placed_take(left=[EDGE] * 10, right=[OUTSIDE] * 10)
    assert len(take.samples(n_samples=6)) == 6
    with pytest.raises(HandViewError):
        take.samples(n_samples=6, margin_px=0.0)


def test_the_wrist_is_placed_by_the_start_offsets_when_they_are_given():
    take = placed_take(left=[EDGE] * 10, right=[OUTSIDE] * 10)
    # The controller's axes are the camera's here, so this offset brings the wrist 0.3 m back toward the axis.
    start = {"left": WristOffset(trans_m=(0.3, 0.0, 0.0)), "right": WristOffset()}
    assert len(take.samples(n_samples=6, margin_px=0.0, start_offsets=start)) == 6
    with pytest.raises(HandViewError):
        take.samples(n_samples=6, margin_px=0.0, start_offsets=ZERO)


@pytest.mark.parametrize("n_samples, needed", [(4, 3), (40, 20), (41, 20)])
def test_a_take_showing_too_little_of_the_hands_is_refused_in_words_for_the_operator(n_samples, needed):
    take = placed_take(left=[CENTER] * 2 + [OUTSIDE] * 8, right=[BEHIND] * 10)
    with pytest.raises(HandViewError) as refused:
        take.samples(n_samples=n_samples)
    assert str(refused.value) == (
        f"Only 2 head-camera frames show a gloved hand and the fit needs at least {needed}. "
        "Record a take with both hands held where the head camera can see them."
    )


def test_a_take_with_no_tracked_frames_is_refused_too():
    take = placed_take(left=[CENTER] * 5, right=[CENTER] * 5)
    take.frame_valid[:] = False
    with pytest.raises(HandViewError, match="Only 0 head-camera frames"):
        take.samples(n_samples=4)


def test_intrinsics_solved_at_another_size_are_scaled_to_the_video():
    take = make_take(60)
    samples = build_samples(
        take.frame_valid,
        take.head,
        take.controllers,
        take.hands,
        take.hands_valid,
        HALF_SIZE_INTRINSICS,
        T_HEADSET_CAMERA,
        FRAME_WH,
        n_samples=8,
    )
    assert [sample.frame_index for sample in samples] == [0, 8, 17, 25, 34, 42, 51, 59]
    # The camera a sample carries is the one that delivered its frame: the matrix at the video's size, and
    # the coefficients as they were, since they act on directions and not on pixels.
    camera = samples[0].intrinsics
    assert np.allclose(camera.K, INTRINSICS.K) and camera.image_size_wh == FRAME_WH
    assert np.array_equal(camera.dist, HALF_SIZE_INTRINSICS.dist) and camera.model == PINHOLE


def test_a_take_of_another_shape_than_the_calibrated_picture_is_refused_whatever_it_shows():
    take = make_take(60)
    # Calibrated at 16:9; the take's video is the 16:10 picture of the same width, which shows both hands.
    calibrated = Intrinsics(K=INTRINSICS.K, dist=INTRINSICS.dist, image_size_wh=(1280, 720), record={})
    with pytest.raises(HandViewError) as refused:
        build_samples(
            take.frame_valid,
            take.head,
            take.controllers,
            take.hands,
            take.hands_valid,
            calibrated,
            T_HEADSET_CAMERA,
            FRAME_WH,
            n_samples=8,
        )
    assert str(refused.value) == _refusal((1280, 720), FRAME_WH)


def test_the_overlay_gives_each_hand_its_joints_fingertips_and_two_frames_in_pixels():
    sample = make_take(60).samples(n_samples=8)[2]
    drawn = overlay(sample, TRUTH)
    assert set(drawn) == set(SIDES) and drawn == json.loads(json.dumps(drawn, allow_nan=False))
    for side in SIDES:
        hand = drawn[side]
        assert set(hand) == {"valid", "joints_px", "tips_px", "wrist_axes_px", "controller_axes_px"}
        assert hand["valid"] is True and len(hand["joints_px"]) == 25
        assert np.allclose(hand["joints_px"], joints_px(sample, side, TRUTH[side]))
        assert hand["tips_px"] == [hand["joints_px"][slot] for slot in TIP_SLOTS]
        # The wrist joint sits at the origin of the calibrated wrist frame.
        assert list(hand["wrist_axes_px"]) == list(hand["controller_axes_px"]) == ["origin", "x", "y", "z"]
        assert np.allclose(hand["wrist_axes_px"]["origin"], hand["joints_px"][0])
        wrist = sample.controller_world[side] @ wrist_in_controller(TRUTH[side])
        for frame, axes, length in (
            (wrist, "wrist_axes_px", 0.08),
            (sample.controller_world[side], "controller_axes_px", 0.04),
        ):
            for column, axis in enumerate("xyz"):
                end = frame[:3, 3] + length * frame[:3, column]
                expected = project_world(end, sample.T_camera_world, sample.intrinsics)[0]
                assert np.allclose(hand[axes][axis], expected)


def test_the_overlays_axis_length_can_be_chosen_and_the_controller_is_drawn_at_half_of_it():
    sample = placed_sample({"left": CENTER, "right": (0.1, 0.0, 0.5)})
    drawn = overlay(sample, ZERO, axis_length_m=0.2)["left"]
    # The controller's axes are the camera's here: its X end is 0.1 m to the right at half a meter.
    assert np.allclose(drawn["controller_axes_px"]["x"], _pixel((0.1, 0.0, 0.5)))
    # A zero offset turns the wrist's Z onto the controller's -X.
    assert np.allclose(drawn["wrist_axes_px"]["z"], _pixel((-0.2, 0.0, 0.5)))


def test_a_hand_without_a_glove_pose_is_drawn_as_frames_only():
    sample = placed_sample({"left": CENTER, "right": (0.1, 0.0, 0.5)}, valid={"left": False, "right": True})
    drawn = overlay(sample, ZERO)
    assert drawn["left"]["valid"] is False and drawn["right"]["valid"] is True
    assert drawn["left"]["joints_px"] == [None] * 25 and drawn["left"]["tips_px"] == [None] * 5
    assert np.allclose(drawn["left"]["controller_axes_px"]["origin"], [640.0, 400.0])
    assert None not in drawn["right"]["joints_px"]


def test_points_with_no_pixel_are_null_in_the_overlay():
    sample = placed_sample({"left": BEHIND, "right": (0.1, 0.0, 0.5)})
    sample.hand_local["right"][7] = 0.0
    drawn = overlay(sample, ZERO)
    assert drawn["left"]["joints_px"] == [None] * 25 and drawn["left"]["valid"] is True
    assert drawn["left"]["wrist_axes_px"] == {"origin": None, "x": None, "y": None, "z": None}
    # A joint the glove left out is missing by itself; the rest of the hand is drawn.
    missing = [slot for slot, pixel in enumerate(drawn["right"]["joints_px"]) if pixel is None]
    assert missing == [7] and json.dumps(drawn, allow_nan=False)


def _guide(**options):
    return HandViewGuide(INTRINSICS, T_HEADSET_CAMERA, FRAME_WH, **{"needed": 3, **options})


def _observe(guide, now, head=True, left=CENTER, right=CENTER, gloves=(True, True)):
    controllers = {
        side: None if point is None else placed_controller(point) for side, point in zip(SIDES, (left, right))
    }
    return guide.observe(np.eye(4) if head else None, controllers, dict(zip(SIDES, gloves)), now)


def _point_seen_at(pixel, depth_m=0.5):
    """A point in the camera's optical frame that the pinhole test camera puts on a pixel."""
    across, down = normalised_rays([pixel], INTRINSICS)[0]
    return (depth_m * across, depth_m * down, depth_m)


@pytest.mark.parametrize(
    "pixel, in_view",
    [
        # The picture's first pixel reaches half a pixel before its centre, and its last half a pixel past it.
        ((-0.4, 400.0), True),
        ((-0.6, 400.0), False),
        ((FRAME_WH[0] - 0.6, 400.0), True),
        ((FRAME_WH[0] - 0.4, 400.0), False),
        ((640.0, -0.4), True),
        ((640.0, FRAME_WH[1] - 0.4), False),
    ],
)
def test_a_controller_is_in_view_as_far_as_the_pictures_edge_which_is_half_a_pixel_past_its_outer_centres(
    pixel, in_view
):
    left = _observe(_guide(), 10.0, left=_point_seen_at(pixel))["hands"]["left"]
    assert np.allclose(left["pixel"], pixel, atol=1e-6) and left["in_view"] is in_view


def test_the_guide_reports_both_hands_in_view_and_asks_for_movement_while_collecting():
    report = _observe(_guide(), 10.0, left=(0.1, 0.05, 0.5))
    assert report == json.loads(json.dumps(report, allow_nan=False))
    assert report["head_tracked"] is True and report["ready"] is False and report["needed"] == 3
    assert report["hints"] == [HandViewGuide.MOVE_HINT]
    left = report["hands"]["left"]
    assert left["controller_tracked"] is True and left["glove_present"] is True and left["in_view"] is True
    assert left["observations"] == 1 and type(left["observations"]) is int
    assert np.allclose(left["pixel"], _pixel((0.1, 0.05, 0.5)))
    assert np.allclose(report["hands"]["right"]["pixel"], [640.0, 400.0])


def test_a_hand_is_counted_at_most_once_per_gap_and_the_take_is_ready_when_both_have_enough():
    guide = _guide(min_gap_s=0.5)
    counts = [_observe(guide, now)["hands"]["left"]["observations"] for now in (0.0, 0.3, 0.5, 0.9)]
    assert counts == [1, 1, 2, 2]
    done = _observe(guide, 1.0)
    assert done["hands"]["left"]["observations"] == done["hands"]["right"]["observations"] == 3
    assert done["ready"] is True and done["hints"] == [HandViewGuide.DONE_HINT]


def test_by_default_the_guide_wants_forty_sightings_of_each_hand_half_a_second_apart():
    guide = HandViewGuide(INTRINSICS, T_HEADSET_CAMERA, FRAME_WH)
    reports = [_observe(guide, 0.25 * step) for step in range(79)]
    assert reports[-1]["needed"] == 40 and reports[-1]["hands"]["left"]["observations"] == 40
    assert [report["ready"] for report in reports[-3:]] == [False, False, True]


def test_one_hand_alone_does_not_make_the_take_ready():
    guide = _guide()
    for now in (0.0, 1.0, 2.0, 3.0):
        report = _observe(guide, now, right=OUTSIDE)
    assert report["hands"]["left"]["observations"] == 4 and report["hands"]["right"]["observations"] == 0
    assert report["ready"] is False and report["hints"] == [HandViewGuide.VIEW_HINT]


def test_without_the_headset_nothing_is_seen_and_that_is_the_first_hint():
    report = _observe(_guide(), 0.0, head=False)
    assert report["head_tracked"] is False and report["hints"] == [HandViewGuide.HEADSET_HINT]
    for side in SIDES:
        hand = report["hands"][side]
        assert hand["controller_tracked"] is True and hand["in_view"] is False
        assert hand["pixel"] is None and hand["observations"] == 0


def test_a_controller_that_is_not_tracked_is_named_and_the_other_hand_still_counts():
    report = _observe(_guide(), 0.0, left=None)
    assert report["hints"] == ["The left controller is not being tracked."]
    assert report["hands"]["left"] == {
        "controller_tracked": False,
        "glove_present": True,
        "in_view": False,
        "pixel": None,
        "observations": 0,
    }
    assert report["hands"]["right"]["observations"] == 1
    both = _observe(_guide(), 0.0, head=False, left=None, right=None)
    assert both["hints"] == [
        HandViewGuide.HEADSET_HINT,
        "The left controller is not being tracked.",
        "The right controller is not being tracked.",
    ]


def test_a_glove_that_sends_no_joints_is_named_and_its_hand_is_not_counted():
    report = _observe(_guide(), 0.0, gloves=(False, True))
    assert report["hints"] == [HandViewGuide.GLOVE_HINT.format(side="left")] and "left glove" in report["hints"][0]
    assert report["hands"]["left"]["in_view"] is True and report["hands"]["left"]["glove_present"] is False
    assert report["hands"]["left"]["observations"] == 0 and report["hands"]["right"]["observations"] == 1
    neither = _observe(_guide(), 0.0, left=OUTSIDE, gloves=(False, False))
    assert neither["hints"] == [
        HandViewGuide.GLOVE_HINT.format(side="left"),
        HandViewGuide.GLOVE_HINT.format(side="right"),
        HandViewGuide.VIEW_HINT,
    ]


def test_a_hand_out_of_view_is_asked_back_and_its_controller_dot_is_still_reported():
    report = _observe(_guide(), 0.0, left=EDGE, right=BEHIND)
    assert report["hints"] == [HandViewGuide.VIEW_HINT]
    left, right = report["hands"]["left"], report["hands"]["right"]
    assert left["in_view"] is False and np.allclose(left["pixel"], _pixel(EDGE)) and left["observations"] == 0
    assert right["in_view"] is False and right["pixel"] is None and right["observations"] == 0


def test_once_enough_is_collected_the_guide_says_so_after_whatever_is_wrong_now():
    guide = _guide()
    for now in (0.0, 1.0, 2.0):
        _observe(guide, now)
    lost = _observe(guide, 3.0, head=False)
    assert lost["ready"] is True and lost["hints"] == [HandViewGuide.HEADSET_HINT, HandViewGuide.DONE_HINT]
    away = _observe(guide, 4.0, left=OUTSIDE)
    assert away["ready"] is True and away["hints"] == [HandViewGuide.VIEW_HINT, HandViewGuide.DONE_HINT]


def test_the_guide_scales_intrinsics_solved_at_another_size_to_the_live_image():
    guide = HandViewGuide(HALF_SIZE_INTRINSICS, T_HEADSET_CAMERA, FRAME_WH)
    report = _observe(guide, 0.0, left=(0.1, 0.05, 0.5))
    assert np.allclose(report["hands"]["left"]["pixel"], _pixel((0.1, 0.05, 0.5)))
    # At the size the intrinsics were solved for it is the same view at half the pixels: what is in view
    # at one size is in view at the other.
    small = HandViewGuide(HALF_SIZE_INTRINSICS, T_HEADSET_CAMERA, HALF_WH)
    halved = _observe(small, 0.0, left=(0.1, 0.05, 0.5), right=EDGE)["hands"]
    # The same spot of the picture at half the pixels: a pixel's centre is a quarter of a pixel short of half.
    assert np.allclose(halved["left"]["pixel"], _halved(_pixel((0.1, 0.05, 0.5))))
    assert halved["left"]["in_view"] is True and halved["right"]["in_view"] is False
    assert HALF_WH[0] < halved["right"]["pixel"][0] < FRAME_WH[0]


def test_the_guide_refuses_a_live_image_of_another_shape_than_the_calibrated_picture():
    with pytest.raises(HandViewError) as refused:
        HandViewGuide(INTRINSICS, T_HEADSET_CAMERA, (640, 480))
    assert str(refused.value) == _refusal(FRAME_WH, (640, 480))


def test_sample_overlay_and_guide_agree_on_where_a_controller_is():
    take = make_take(60)
    sample = take.samples(n_samples=8)[5]
    frame = sample.frame_index
    guide = _guide()
    report = guide.observe(
        take.head[frame],
        {side: take.controllers[side][frame] for side in SIDES},
        {side: True for side in SIDES},
        0.0,
    )
    drawn = overlay(dataclasses.replace(sample), TRUTH)
    for side in SIDES:
        assert np.allclose(report["hands"][side]["pixel"], drawn[side]["controller_axes_px"]["origin"])


# --- a head camera with a fisheye lens --------------------------------------------------------------------------

#: A point 60 degrees off the axis: inside the fisheye picture, and far outside the picture a plain camera
#: with the same matrix would make of it.
WIDE = (0.866, 0.0, 0.5)
HALF_SIZE_FISHEYE = Intrinsics(
    K=scale_K(FISHEYE_INTRINSICS.K, FRAME_WH, HALF_WH),
    dist=FISHEYE_INTRINSICS.dist,
    image_size_wh=HALF_WH,
    record={},
    model=FISHEYE,
)


def _fisheye_pixel(point):
    """Where the fisheye head camera puts a point, by the model written out in the synthetic helpers."""
    return fisheye_project([point], FISHEYE_INTRINSICS.K, FISHEYE_INTRINSICS.dist)[0]


def test_the_wide_point_is_in_the_fisheye_picture_and_outside_a_plain_one_with_the_same_matrix():
    seen = _fisheye_pixel(WIDE)
    assert 0 <= seen[0] < FRAME_WH[0] and 0 <= seen[1] < FRAME_WH[1]
    plain = Intrinsics(FISHEYE_INTRINSICS.K, np.zeros(5), FRAME_WH, {}, PINHOLE)
    assert project([WIDE], plain)[0][0] > FRAME_WH[0] + 200.0


def test_samples_through_a_fisheye_head_camera_carry_that_camera_and_are_drawn_through_its_lens():
    take = make_take(60)
    samples = take.samples(FISHEYE_INTRINSICS, n_samples=8)
    assert [sample.frame_index for sample in samples] == [0, 8, 17, 25, 34, 42, 51, 59]
    sample = samples[2]
    assert sample.intrinsics.model == FISHEYE and np.array_equal(sample.intrinsics.dist, FISHEYE_INTRINSICS.dist)
    drawn = overlay(sample, TRUTH)
    assert drawn == json.loads(json.dumps(drawn, allow_nan=False))
    for side in SIDES:
        wrist = sample.T_camera_world @ sample.controller_world[side] @ wrist_in_controller(TRUTH[side])
        assert np.allclose(drawn[side]["wrist_axes_px"]["origin"], _fisheye_pixel(wrist[:3, 3]), atol=1e-6)
        controller = (sample.T_camera_world @ sample.controller_world[side])[:3, 3]
        assert np.allclose(drawn[side]["controller_axes_px"]["origin"], _fisheye_pixel(controller), atol=1e-6)
        assert np.allclose(drawn[side]["joints_px"], joints_px(sample, side, TRUTH[side]))


def test_a_hand_far_to_the_side_is_sampled_through_a_fisheye_lens_and_not_through_a_plain_one():
    take = placed_take(left=[WIDE] * 10, right=[BEHIND] * 10)
    # No margin is needed: the wrist itself lands in the fisheye picture.
    assert len(take.samples(FISHEYE_INTRINSICS, n_samples=6, margin_px=0.0)) == 6
    plain = Intrinsics(FISHEYE_INTRINSICS.K, np.zeros(5), FRAME_WH, {}, PINHOLE)
    with pytest.raises(HandViewError, match="Only 0 head-camera frames show a gloved hand"):
        take.samples(plain, n_samples=6)


def test_fisheye_intrinsics_solved_at_another_size_are_scaled_to_the_video_with_their_coefficients_kept():
    take = make_take(60)
    samples = take.samples(HALF_SIZE_FISHEYE, n_samples=8)
    camera = samples[0].intrinsics
    assert np.allclose(camera.K, FISHEYE_INTRINSICS.K) and camera.image_size_wh == FRAME_WH
    assert camera.model == FISHEYE and np.array_equal(camera.dist, FISHEYE_INTRINSICS.dist)
    full = take.samples(FISHEYE_INTRINSICS, n_samples=8)
    assert np.allclose(joints_px(samples[4], "left", TRUTH["left"]), joints_px(full[4], "left", TRUTH["left"]))


def test_the_guide_sees_a_controller_far_to_the_side_through_a_fisheye_lens():
    guide = HandViewGuide(FISHEYE_INTRINSICS, T_HEADSET_CAMERA, FRAME_WH, needed=2)
    reports = [_observe(guide, now, left=WIDE, right=CENTER) for now in (0.0, 1.0)]
    left = reports[-1]["hands"]["left"]
    assert left["in_view"] is True and left["observations"] == 2 and reports[-1]["ready"] is True
    assert np.allclose(left["pixel"], _fisheye_pixel(WIDE), atol=1e-6)
    assert np.allclose(reports[-1]["hands"]["right"]["pixel"], FISHEYE_INTRINSICS.K[:2, 2])
    # Through a plain lens with the same matrix the same controller is off the picture, and is asked back.
    plain = Intrinsics(FISHEYE_INTRINSICS.K, np.zeros(5), FRAME_WH, {}, PINHOLE)
    away = _observe(HandViewGuide(plain, T_HEADSET_CAMERA, FRAME_WH, needed=2), 0.0, left=WIDE)
    assert away["hands"]["left"]["in_view"] is False and away["hints"] == [HandViewGuide.VIEW_HINT]
    # A controller behind the camera has no pixel under the fisheye model either.
    behind = _observe(guide, 2.0, left=BEHIND)["hands"]["left"]
    assert behind["pixel"] is None and behind["in_view"] is False


def test_the_fisheye_guide_scales_its_matrix_to_the_live_image_and_keeps_the_lens():
    small = HandViewGuide(FISHEYE_INTRINSICS, T_HEADSET_CAMERA, HALF_WH, needed=2)
    halved = _observe(small, 0.0, left=WIDE, right=(0.1, 0.05, 0.5))["hands"]
    assert np.allclose(halved["left"]["pixel"], _halved(_fisheye_pixel(WIDE)), atol=1e-6)
    assert np.allclose(halved["right"]["pixel"], _halved(_fisheye_pixel((0.1, 0.05, 0.5))), atol=1e-6)
    assert halved["left"]["in_view"] is True
    with pytest.raises(HandViewError):
        HandViewGuide(FISHEYE_INTRINSICS, T_HEADSET_CAMERA, (640, 480))


def _tips_first(hand):
    """A skeleton whose fingers are each listed from the tip inward: sound joints in another order."""
    reordered = hand.copy()
    for slots in FINGER_SLOTS.values():
        reordered[list(slots)] = hand[list(reversed(slots))]
    return reordered


def _samples_with(hands, valid=None):
    """One sample per given pair of skeletons, as ``(left, right)``."""
    made = []
    for left, right in hands:
        sample = placed_sample({"left": CENTER, "right": CENTER}, valid=valid)
        made.append(dataclasses.replace(sample, hand_local={"left": left, "right": right}))
    return made


def test_a_take_of_sound_gloves_has_no_joint_order_problem(caplog):
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.hand_view"):
        assert joint_order_problems(make_take().samples(n_samples=8)) == {}
    assert joint_order_problems([]) == {} and not caplog.records


def test_a_glove_whose_joints_arrive_in_another_order_is_named_before_any_click(caplog):
    take = make_take()
    take.hands["left"] = np.array([_tips_first(hand) for hand in take.hands["left"]])
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.hand_view"):
        problems = joint_order_problems(take.samples(n_samples=8))
    assert problems == {
        "left": "The left glove's skeleton is not in the expected joint order: in most frames its fingers' joints "
        "do not lie successively further from the wrist. Do not click on it: offsets fitted to this skeleton "
        "would be wrong."
    }
    assert problems["left"] == JOINT_ORDER_PROBLEM.format(side="left")
    assert [record.getMessage() for record in caplog.records] == [
        "the left glove's fingers run outward in 0 of 8 frames"
    ]


def test_both_gloves_in_another_order_are_each_named():
    take = make_take()
    for side in SIDES:
        take.hands[side] = np.array([_tips_first(hand) for hand in take.hands[side]])
    problems = joint_order_problems(take.samples(n_samples=8))
    assert problems == {side: JOINT_ORDER_PROBLEM.format(side=side) for side in SIDES}
    assert problems["right"].startswith("The right glove's skeleton is not in the expected joint order: ")


def test_a_fist_in_a_few_frames_is_not_taken_for_another_joint_order_and_one_in_most_frames_is():
    open_hand, fist = {side: splayed_hand(side) for side in SIDES}, splayed_hand("left", 70.0)
    right = open_hand["right"]
    # A sound skeleton breaks the order only while a finger is curled back on itself.
    half = _samples_with([(fist, right), (open_hand["left"], right)])
    assert joint_order_problems(half) == {}
    most = _samples_with([(fist, right), (fist, right), (open_hand["left"], right)])
    assert set(joint_order_problems(most)) == {"left"}


def test_frames_without_a_glove_pose_or_with_a_joint_missing_are_not_judged():
    wrong = {side: _tips_first(splayed_hand(side)) for side in SIDES}
    # A frame the glove gave no pose for holds whatever was there, and says nothing of the skeleton.
    unseen = _samples_with([(wrong["left"], wrong["right"])], valid={"left": False, "right": True})
    assert set(joint_order_problems(unseen)) == {"right"}
    holed = wrong["left"].copy()
    holed[7] = 0.0
    assert joint_order_problems(_samples_with([(holed, splayed_hand("right"))])) == {}
    # One judgeable frame among them decides.
    mixed = _samples_with([(holed, splayed_hand("right")), (wrong["left"], splayed_hand("right"))])
    assert set(joint_order_problems(mixed)) == {"left"}
