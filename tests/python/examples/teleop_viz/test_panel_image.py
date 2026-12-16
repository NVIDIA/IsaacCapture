# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The picture of a scene that the headset panel shows, drawn with no GPU."""

from dataclasses import replace

import numpy as np
import pytest

import session_support as support
from isaaccapture_examples.teleop_viz.pipelines.hand import HandView
from isaaccapture_examples.teleop_viz.render.panel_image import (
    BACKGROUND,
    PANEL_SIZE,
    Camera,
    Eye,
    FollowCamera,
    fit,
    label_box,
    render_scene,
    scene_box,
)
from isaaccapture_examples.teleop_viz.scene import Frame, PointSet, Scene, SegmentSet

SIZE = (400, 300)
RED, GREEN, BLUE, WHITE = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1, 1, 1)
# Straight on from behind the operator: +X runs right and +Y runs up.
FRONT = Camera(target=(0.0, 1.0, 0.0), height=2.0, yaw=0.0, elevation=0.0)


def dot(position, color=WHITE, size=0.01) -> Scene:
    return Scene(points=(PointSet("dot", np.float32([position]), color, size),))


def painted(image: np.ndarray) -> np.ndarray:
    """Which pixels are not background, as (height, width) bool."""
    return (image[..., :3] != BACKGROUND).any(axis=-1)


def centroid(mask: np.ndarray) -> tuple[float, float]:
    """Mean (x, y) of the pixel centres in ``mask``."""
    ys, xs = np.nonzero(mask)
    return float(xs.mean() + 0.5), float(ys.mean() + 0.5)


def scene_centre_and_scale(camera: Camera) -> tuple[float, float, float]:
    """Centre of the scene area in pixels, and its pixels per metre."""
    left, top, right, bottom = scene_box(SIZE)
    return (left + right) / 2, (top + bottom) / 2, (bottom - top) / camera.height


def inside(mask: np.ndarray, box) -> bool:
    left, top, right, bottom = box
    outside = mask.copy()
    outside[top:bottom, left:right] = False
    return not outside.any()


def hand_scene(offset=(0.0, 0.0, 0.0)) -> Scene:
    """What the hand view draws for one tracked hand, without its labels."""
    result = support.hand_result(left=support.hand(support.hand_positions(offset)))
    scene = HandView(input_name="optical", plugins=[]).step(result, 0.0).scene
    return replace(scene, labels=())


@pytest.mark.parametrize("size", [PANEL_SIZE, SIZE, (640, 480)])
def test_picture_is_opaque_rgba_of_the_asked_size(size):
    image = render_scene(hand_scene(), fit(hand_scene(), size), size)

    assert image.shape == (size[1], size[0], 4)
    assert image.dtype == np.uint8
    assert image.flags["C_CONTIGUOUS"]
    assert (image[..., 3] == 255).all()


def test_default_size_is_the_panel_size():
    assert render_scene(Scene(), FRONT).shape == (PANEL_SIZE[1], PANEL_SIZE[0], 4)


def test_empty_scene_is_background_only():
    image = render_scene(Scene(), FRONT, SIZE)

    assert not painted(image).any()
    assert (image[..., 3] == 255).all()


def test_scene_and_label_areas_split_the_picture_top_and_bottom():
    width, height = SIZE
    left, top, right, split = scene_box(SIZE)

    assert (left, top, right) == (0, 0, width)
    assert label_box(SIZE) == (0, split, width, height)
    assert height / 2 < split < height


@pytest.mark.parametrize(
    "camera, position, right_m, up_m",
    [
        # Depth along the view direction does not move the dot.
        (FRONT, (0.5, 1.25, 0.3), 0.5, 0.25),
        # From the operator's right, what is ahead of them (-Z) is on the right.
        (
            Camera((0.0, 1.0, 0.0), 2.0, yaw=90.0, elevation=0.0),
            (0.2, 1.0, -0.5),
            0.5,
            0,
        ),
        # From straight above, what is ahead of them is at the top.
        (
            Camera((0.0, 1.0, 0.0), 2.0, yaw=0.0, elevation=90.0),
            (0.25, 3.0, -0.5),
            0.25,
            0.5,
        ),
    ],
)
def test_point_lands_where_the_camera_projects_it(camera, position, right_m, up_m):
    centre_x, centre_y, scale = scene_centre_and_scale(camera)

    image = render_scene(dot(position, RED), camera, SIZE)

    assert centroid(painted(image)) == pytest.approx(
        (centre_x + right_m * scale, centre_y - up_m * scale), abs=1.0
    )
    assert set(map(tuple, image[painted(image)][:, :3])) == {(255, 0, 0)}


def test_point_at_the_target_is_at_the_centre_of_the_scene_area():
    centre_x, centre_y, _ = scene_centre_and_scale(FRONT)

    image = render_scene(dot(FRONT.target), FRONT, SIZE)

    assert centroid(painted(image)) == pytest.approx((centre_x, centre_y), abs=1.0)


def test_camera_height_sets_the_scale():
    """Halving the height the camera shows doubles a dot's distance from the centre."""
    centre_x, _, scale = scene_centre_and_scale(FRONT)
    near = Camera(FRONT.target, FRONT.height / 2, yaw=0.0, elevation=0.0)

    image = render_scene(dot((0.25, 1.0, 0.0)), near, SIZE)

    assert centroid(painted(image))[0] == pytest.approx(
        centre_x + 0.25 * 2 * scale, abs=1.0
    )


def test_segment_is_a_line_between_its_projected_ends():
    centre_x, centre_y, scale = scene_centre_and_scale(FRONT)
    ends = np.float32([[[-0.5, 1.0, 0.0], [0.5, 1.5, 0.0]]])
    scene = Scene(segments=(SegmentSet("bone", ends, GREEN, 8.0),))

    image = render_scene(scene, FRONT, SIZE)

    for along in (0.05, 0.5, 0.95):
        x = centre_x + (along - 0.5) * scale
        y = centre_y - along * 0.5 * scale
        assert tuple(image[int(y), int(x), :3]) == (0, 255, 0)
    assert not painted(image)[int(centre_y + 0.25 * scale), int(centre_x)]


def axis_centroids(orientation_xyzw) -> dict[str, tuple[float, float]]:
    """Where each axis of a frame at the camera target is drawn, by its colour."""
    frame = Frame("pose", np.float32(FRONT.target), np.float32(orientation_xyzw), 0.5)
    rgb = render_scene(Scene(frames=(frame,)), FRONT, SIZE)[..., :3].astype(int)
    strongest = rgb.argmax(axis=-1)
    return {
        name: centroid(painted(rgb) & (strongest == channel))
        for channel, name in enumerate("xyz")
        if (painted(rgb) & (strongest == channel)).any()
    }


def test_frame_axes_are_red_x_green_y():
    centre_x, centre_y, scale = scene_centre_and_scale(FRONT)

    drawn = axis_centroids(support.IDENTITY_XYZW)

    # Each axis is 0.5 m long, so its middle is 0.25 m from the origin. Z points
    # at the camera and has no length on the picture.
    assert drawn["x"] == pytest.approx((centre_x + 0.25 * scale, centre_y), abs=2.5)
    assert drawn["y"] == pytest.approx((centre_x, centre_y - 0.25 * scale), abs=2.5)


def test_frame_axes_turn_with_its_orientation():
    centre_x, centre_y, scale = scene_centre_and_scale(FRONT)
    quarter_turn_about_z = (0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4))

    drawn = axis_centroids(quarter_turn_about_z)

    # A quarter turn about +Z takes X to +Y and Y to -X.
    assert drawn["x"] == pytest.approx((centre_x, centre_y - 0.25 * scale), abs=2.5)
    assert drawn["y"] == pytest.approx((centre_x - 0.25 * scale, centre_y), abs=2.5)


def test_labels_are_drawn_in_the_label_area_only():
    plain = hand_scene()
    labelled = replace(plain, labels=("trigger 0.42",))
    camera = fit(plain, SIZE)

    changed = (
        render_scene(labelled, camera, SIZE) != render_scene(plain, camera, SIZE)
    ).any(axis=-1)

    assert changed.any()
    assert inside(changed, label_box(SIZE))


def test_each_label_is_its_own_line():
    one = painted(render_scene(Scene(labels=("grip",)), FRONT, SIZE))
    two = painted(render_scene(Scene(labels=("grip", "grip")), FRONT, SIZE))
    rows_one, rows_two = np.nonzero(one.any(axis=1))[0], np.nonzero(two.any(axis=1))[0]

    assert rows_two.max() > rows_one.max()
    assert two.sum() > 1.5 * one.sum()


def test_more_labels_than_fit_stay_in_the_label_area():
    labels = tuple(f"line {index}" for index in range(40))

    image = render_scene(Scene(labels=labels), FRONT, SIZE)

    assert painted(image).any()
    assert inside(painted(image), label_box(SIZE))


def test_scene_content_stops_at_the_label_area():
    """A dot that straddles the boundary is cut off there."""
    _, _, scale = scene_centre_and_scale(FRONT)
    boundary_y = FRONT.target[1] - FRONT.height / 2
    assert 0.25 * scale > 10

    drawn = painted(render_scene(dot((0.0, boundary_y, 0.0), size=0.5), FRONT, SIZE))

    assert drawn.any()
    assert inside(drawn, scene_box(SIZE))


def test_same_scene_and_camera_give_the_same_picture():
    scene, camera = hand_scene(), fit(hand_scene(), SIZE)

    assert np.array_equal(
        render_scene(scene, camera, SIZE), render_scene(scene, camera, SIZE)
    )


def box_corners(centre) -> Scene:
    """Dots on the corners of a 0.4 x 0.3 x 0.2 m box."""
    signs = np.array(np.meshgrid(*[(-0.5, 0.5)] * 3)).reshape(3, -1).T
    corners = np.float32(centre) + signs * np.float32([0.4, 0.3, 0.2])
    return Scene(points=(PointSet("box", np.float32(corners), WHITE, 0.01),))


@pytest.mark.parametrize("centre", [(0.0, 1.0, -0.4), (3.0, -2.0, 5.0)])
def test_fitted_camera_frames_the_scene(centre):
    scene = box_corners(centre)
    left, top, right, bottom = scene_box(SIZE)

    drawn = painted(render_scene(scene, fit(scene, SIZE), SIZE))

    assert inside(drawn, (left + 1, top + 1, right - 1, bottom - 1))
    ys, xs = np.nonzero(drawn)
    width_share = (xs.max() - xs.min()) / (right - left)
    height_share = (ys.max() - ys.min()) / (bottom - top)
    assert max(width_share, height_share) > 0.6


def test_fit_does_not_blow_a_tiny_scene_up_to_fill_the_picture():
    pair = np.float32([[0.0, 1.0, 0.0], [0.01, 1.0, 0.0]])
    scene = Scene(points=(PointSet("pair", pair, WHITE, 0.001),))
    left, _, right, _ = scene_box(SIZE)

    drawn = painted(render_scene(scene, fit(scene, SIZE), SIZE))

    xs = np.nonzero(drawn)[1]
    assert (xs.max() - xs.min()) < 0.2 * (right - left)


def test_fit_frames_the_skeleton_and_not_a_distant_pose_marker():
    """The head's axes over a pair of hands do not shrink the hands."""
    hands = box_corners((0.0, 1.0, -0.4))
    head = Frame("head", np.float32([0, 3, 0]), np.float32(support.IDENTITY_XYZW), 0.1)

    assert fit(Scene(points=hands.points, frames=(head,)), SIZE) == fit(hands, SIZE)
    assert fit(Scene(frames=(head,)), SIZE) is not None


def test_fit_has_nothing_to_frame_in_an_empty_scene():
    assert fit(Scene(labels=("idle",)), SIZE) is None


def test_follow_camera_starts_on_the_fit_then_eases_toward_a_new_one():
    here = box_corners((0.0, 1.0, -0.4))
    wide = np.float32([[2.0, 0.0, 0.0], [5.0, 2.0, 0.0]])
    there = Scene(points=(PointSet("wide", wide, WHITE, 0.01),))
    start, goal = fit(here, SIZE), fit(there, SIZE)
    camera = FollowCamera(SIZE)

    assert camera.follow(here) == start
    first = camera.follow(there)
    assert start.target[0] < first.target[0] < goal.target[0]
    assert start.height < first.height < goal.height
    second = camera.follow(there)
    assert first.target[0] < second.target[0] < goal.target[0]
    assert first.height < second.height < goal.height
    for _ in range(200):
        settled = camera.follow(there)
    assert settled.target == pytest.approx(goal.target, abs=1e-3)
    assert settled.height == pytest.approx(goal.height, abs=1e-3)


def test_follow_camera_holds_still_while_the_scene_is_empty():
    camera = FollowCamera(SIZE)
    last = camera.follow(hand_scene())

    assert camera.follow(Scene()) == last


HEAD = (0.0, 1.6, 0.0)


def turned(points: np.ndarray, degrees: float) -> np.ndarray:
    """``points`` turned about +Y, the way an operator turns from facing -Z."""
    angle = np.radians(degrees)
    cos, sin = np.cos(angle), np.sin(angle)
    return points @ np.float32([[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]]).T


def three_dots(points: np.ndarray, **scene) -> Scene:
    sets = zip(("red", "green", "blue"), points, (RED, GREEN, BLUE))
    return Scene(
        points=tuple(
            PointSet(name, np.float32([position]), color, 0.02)
            for name, position, color in sets
        ),
        **scene,
    )


def dot_centres(image: np.ndarray) -> list[tuple[float, float]]:
    """Where the red, green and blue dots were drawn, in pixels."""
    return [
        centroid((image[..., :3] == np.uint8(255 * np.float32(color))).all(axis=-1))
        for color in (RED, GREEN, BLUE)
    ]


def seen(scene: Scene, eye: Eye | None) -> np.ndarray:
    """The picture a fresh camera draws for this operator."""
    return render_scene(scene, FollowCamera(SIZE).follow(scene, eye), SIZE)


def test_scene_is_seen_from_the_head_as_the_operator_sees_it():
    # Red is near, green is further ahead, blue is to the right.
    hands = np.float32([[-0.15, 1.1, -0.3], [-0.15, 1.1, -0.6], [0.3, 1.1, -0.45]])

    red, green, blue = dot_centres(seen(three_dots(hands), Eye(HEAD, 0.0)))

    assert green[1] < red[1], "further ahead is higher in the picture"
    assert green[0] == pytest.approx(red[0], abs=1.0)
    assert blue[0] > red[0], "the operator's right is on the right"


@pytest.mark.parametrize("from_head", [True, False])
@pytest.mark.parametrize("heading", [90.0, 180.0, -135.0])
def test_operator_who_turns_around_sees_the_same_picture(heading, from_head):
    ahead = np.float32([[-0.2, 1.0, -0.4], [0.1, 1.2, -0.5], [0.3, 0.9, -0.3]])
    forward = three_dots(ahead, from_head=from_head)
    away = three_dots(turned(ahead, heading), from_head=from_head)

    facing_forward = dot_centres(seen(forward, Eye(HEAD, 0.0)))
    facing_away = dot_centres(seen(away, Eye(HEAD, heading)))

    for before, after in zip(facing_forward, facing_away):
        assert after == pytest.approx(before, abs=1.0)


def test_turning_the_head_alone_leaves_the_view_from_the_head_as_it_was():
    scene = hand_scene((0.0, 1.0, -0.4))

    ahead, aside = seen(scene, Eye(HEAD, 0.0)), seen(scene, Eye(HEAD, 70.0))

    assert np.array_equal(aside, ahead)


def test_scene_that_shows_the_operator_is_seen_from_behind_them():
    scene = three_dots(
        np.float32([[0.0, 1.0, 0.0], [0.0, 1.0, -0.5], [0.4, 1.0, 0.0]]),
        from_head=False,
    )

    here, ahead, right = dot_centres(seen(scene, Eye(HEAD, 0.0)))

    assert ahead[1] < here[1], "what is ahead of the operator is further up"
    assert right[0] > here[0]
    assert not np.array_equal(seen(scene, Eye(HEAD, 0.0)), seen(scene, Eye(HEAD, 90.0)))


def test_subject_straight_below_the_head_is_drawn_with_ahead_at_the_top():
    # Centred under the head: red is behind, green is ahead, blue is to the right.
    below = np.float32([[-0.1, 0.8, 0.1], [-0.1, 0.8, -0.1], [0.2, 0.8, 0.0]])

    under, ahead, right = dot_centres(seen(three_dots(below), Eye(HEAD, 0.0)))

    assert ahead[1] < under[1]
    assert right[0] > under[0]


def test_camera_with_no_eye_keeps_the_direction_it_has():
    scene, camera = hand_scene((0.0, 1.0, -0.4)), FollowCamera(SIZE)

    assert camera.follow(scene) == fit(scene, SIZE)
    from_head = camera.follow(scene, Eye(HEAD, 0.0))
    assert from_head != fit(scene, SIZE)
    assert camera.follow(scene) == from_head
    assert camera.follow(scene, Eye(HEAD, None)) == from_head


def test_follow_camera_eases_to_a_new_direction_the_short_way_round():
    scene = three_dots(
        np.float32([[0, 1, 0], [0, 1, -0.5], [0.4, 1, 0]]), from_head=False
    )
    camera = FollowCamera(SIZE)
    start = camera.follow(scene, Eye(HEAD, 170.0)).yaw

    first = camera.follow(scene, Eye(HEAD, -170.0)).yaw
    assert start < first < start + 20.0
    for _ in range(200):
        settled = camera.follow(scene, Eye(HEAD, -170.0)).yaw
    assert settled == pytest.approx(start + 20.0, abs=1e-3)


def test_subject_stays_in_the_middle_while_the_operator_walks_around_it():
    scene, camera = dot((0.0, 1.0, 0.0)), FollowCamera(SIZE)
    first = camera.follow(scene, Eye((0.0, 1.6, 1.0), 0.0))
    centre_x, centre_y, _ = scene_centre_and_scale(first)

    for step in range(1, 61):
        angle = np.radians(3.0 * step)
        eye = Eye((float(np.sin(angle)), 1.6, float(np.cos(angle))), 3.0 * step)
        x, y = centroid(painted(render_scene(scene, camera.follow(scene, eye), SIZE)))
        assert (x, y) == pytest.approx((centre_x, centre_y), abs=2.0)
