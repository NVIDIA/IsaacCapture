# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the viser renderer asks of the server for a sequence of scenes."""

import numpy as np
import pytest

import session_support as support
from isaaccapture_examples.teleop_viz.render.viser_view import ViserView
from isaaccapture_examples.teleop_viz.scene import (
    Frame,
    PointSet,
    Scene,
    SegmentSet,
    merge,
    skeleton,
)

GREEN = (0.0, 1.0, 0.0)


def points(name: str, *rows) -> PointSet:
    return PointSet(name, np.float32(rows), GREEN, size=0.01)


def segments(name: str, *pairs) -> SegmentSet:
    return SegmentSet(name, np.float32(pairs), GREEN, width=2.0)


def test_items_are_drawn_under_their_names():
    server = support.RecordingServer()
    view = ViserView(server)

    view.update(
        Scene(
            points=(points("a/joints", (1, 2, 3)),),
            segments=(segments("a/bones", ((0, 0, 0), (1, 2, 3))),),
            frames=(
                Frame("head", np.float32([0, 1.6, 0]), np.float32([0, 0, 0, 1]), 0.1),
            ),
        )
    )

    np.testing.assert_array_equal(server.nodes["/a/joints"].points, [[1, 2, 3]])
    np.testing.assert_array_equal(
        server.nodes["/a/bones"].points, [[[0, 0, 0], [1, 2, 3]]]
    )
    np.testing.assert_allclose(server.nodes["/head/axes"].position, [0, 1.6, 0])
    assert server.nodes["/head/axes"].wxyz == (1.0, 0.0, 0.0, 0.0)
    assert {"/a/joints", "/a/bones", "/head/axes"} <= server.visible()


def test_a_name_absent_from_the_next_scene_is_hidden():
    server = support.RecordingServer()
    view = ViserView(server)
    both = Scene(points=(points("left", (1, 0, 0)), points("right", (2, 0, 0))))

    view.update(both)
    view.update(Scene(points=(points("left", (1, 1, 0)),)))

    assert server.nodes["/left"].visible
    assert not server.nodes["/right"].visible
    np.testing.assert_array_equal(server.nodes["/left"].points, [[1, 1, 0]])


def test_a_hidden_name_comes_back_with_its_new_data():
    server = support.RecordingServer()
    view = ViserView(server)

    view.update(Scene(points=(points("right", (2, 0, 0)),)))
    view.update(Scene())
    view.update(Scene(points=(points("right", (5, 5, 5), (6, 6, 6)),)))

    assert server.nodes["/right"].visible
    np.testing.assert_array_equal(server.nodes["/right"].points, [[5, 5, 5], [6, 6, 6]])


def test_a_joint_dropping_out_redraws_the_set_at_its_new_size():
    server = support.RecordingServer()
    view = ViserView(server)

    view.update(Scene(points=(points("hand", (1, 0, 0), (2, 0, 0)),)))
    view.update(Scene(points=(points("hand", (3, 0, 0), (4, 0, 0)),)))
    assert server.added.count("/hand") == 1, "same size: moved in place"

    view.update(Scene(points=(points("hand", (5, 0, 0)),)))
    np.testing.assert_array_equal(server.nodes["/hand"].points, [[5, 0, 0]])
    assert server.nodes["/hand"].visible


def test_a_new_colour_is_drawn():
    server = support.RecordingServer()
    view = ViserView(server)
    red = PointSet("tip", np.float32([(0, 0, 0)]), (1.0, 0.0, 0.0), size=0.01)

    view.update(Scene(points=(points("tip", (0, 0, 0)),)))
    view.update(Scene(points=(red,)))

    assert server.nodes["/tip"].colors == (1.0, 0.0, 0.0)


def test_labels_are_shown_as_lines():
    server = support.RecordingServer()
    view = ViserView(server)

    view.update(Scene(labels=("left hand: 26 joints", "trigger 0.42")))
    assert server.labels.content.split("\n") == [
        "left hand: 26 joints  ",
        "trigger 0.42",
    ]

    view.update(Scene())
    assert server.labels.content == ""


def test_grid_lies_on_the_ground_and_follows_a_known_floor():
    server = support.RecordingServer()
    view = ViserView(server)
    assert server.nodes["/grid"].plane == "xz"

    view.update(Scene(floor_y=-1.4))
    assert server.nodes["/grid"].position == (0.0, -1.4, 0.0)

    view.update(Scene())
    assert server.nodes["/grid"].position == (0.0, -1.4, 0.0)


@pytest.mark.parametrize("initial_camera", [True, False], ids=["viser1", "viser0.2"])
def test_a_browser_starts_looking_at_the_scene_from_the_front(initial_camera):
    server = support.RecordingServer(initial_camera)
    ViserView(server)

    camera = server.connect_client().camera

    assert camera.position == (0.0, 1.5, 2.5)
    assert camera.look_at == (0.0, 0.9, 0.0)


@pytest.mark.parametrize("initial_camera", [True, False], ids=["viser1", "viser0.2"])
def test_camera_is_aimed_once_at_the_first_thing_drawn(initial_camera):
    server = support.RecordingServer(initial_camera)
    view = ViserView(server)
    open_page = server.connect_client()

    view.update(Scene(labels=("nothing to frame yet",)))
    assert open_page.camera.position == (0.0, 1.5, 2.5)

    # Bounds (-1, 0, -2)..(1, 2, 0): centre (0, 1, -1), half diagonal sqrt(3),
    # and the camera 2.5 half diagonals behind it, raised by 0.3 of that.
    subject = points("subject", (-1, 0, -2), (1, 2, 0))
    view.update(Scene(points=(subject,)))

    distance = 2.5 * np.sqrt(3)
    behind = pytest.approx((0.0, 1.0 + 0.3 * distance, -1.0 + distance))
    assert open_page.camera.position == behind
    assert open_page.camera.look_at == pytest.approx((0.0, 1.0, -1.0))
    assert server.connect_client().camera.position == behind

    open_page.camera.position = (4.0, 4.0, 4.0)
    view.update(Scene(points=(points("subject", (0, 0, -2), (2, 2, 0)),)))
    assert open_page.camera.position == (4.0, 4.0, 4.0), "the mouse keeps the camera"


@pytest.mark.parametrize("initial_camera", [True, False], ids=["viser1", "viser0.2"])
def test_camera_finds_a_subject_that_left_the_spot_it_was_aimed_at(initial_camera):
    server = support.RecordingServer(initial_camera)
    view = ViserView(server)
    open_page = server.connect_client()
    # A glove before its wrist pose is known: at the origin, on the floor.
    view.update(Scene(points=(points("hand", (0, 0, 0)),)))
    assert open_page.camera.look_at == pytest.approx((0.0, 0.0, 0.0))

    view.update(Scene(points=(points("hand", (0.2, 1.3, -0.4)),)))

    assert open_page.camera.look_at == pytest.approx((0.2, 1.3, -0.4))
    assert open_page.camera.position == pytest.approx((0.2, 1.3 + 0.3 * 0.75, 0.35))
    assert server.connect_client().camera.look_at == pytest.approx((0.2, 1.3, -0.4))

    open_page.camera.position = (4.0, 4.0, 4.0)
    view.update(Scene(points=(points("hand", (0.0, 1.0, -0.2)),)))
    assert open_page.camera.position == (4.0, 4.0, 4.0), "the hand is still in sight"


def test_a_small_subject_is_not_framed_closer_than_a_hand_span():
    server = support.RecordingServer()
    view = ViserView(server)

    view.update(Scene(points=(points("tip", (0, 1, 0)),)))

    camera = server.connect_client().camera
    assert camera.look_at == pytest.approx((0.0, 1.0, 0.0))
    assert camera.position == pytest.approx((0.0, 1.0 + 0.3 * 0.75, 0.75))


def test_skeleton_keeps_valid_joints_and_bones_between_them():
    positions = np.float32([(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)])
    drawn = skeleton(
        "arm",
        positions,
        valid=[True, True, False, True],
        bones=[(0, 1), (1, 2), (2, 3)],
        color=GREEN,
        point_size=0.01,
        line_width=2.0,
    )

    (joints,), (bones,) = drawn.points, drawn.segments
    assert (joints.name, bones.name) == ("arm/joints", "arm/bones")
    np.testing.assert_array_equal(joints.positions, [(0, 0, 0), (1, 0, 0), (3, 0, 0)])
    np.testing.assert_array_equal(bones.segments, [[(0, 0, 0), (1, 0, 0)]])


def test_merge_keeps_everything_in_order():
    first = Scene(points=(points("a", (0, 0, 0)),), labels=("one",))
    second = Scene(points=(points("b", (1, 1, 1)),), labels=("two",), floor_y=0.2)

    merged = merge(first, second)

    assert [item.name for item in merged.points] == ["a", "b"]
    assert merged.labels == ("one", "two")
    assert merged.floor_y == 0.2


def test_a_frame_is_a_leaf_beside_the_items_of_its_group():
    server = support.RecordingServer()
    view = ViserView(server)
    wire = SegmentSet("gripper/wire", np.zeros((1, 2, 3), np.float32), (1, 1, 1), 2.0)
    frame = Frame("gripper", np.float32([1, 2, 3]), np.float32([0, 0, 0, 1]), 0.1)

    view.update(Scene(segments=(wire,), frames=(frame,)))

    # viser applies a node's pose and visibility to every node below it.
    paths = set(server.nodes)
    assert not any(other.startswith(f"{path}/") for path in paths for other in paths), (
        paths
    )


def test_nested_item_names_are_refused():
    view = ViserView(support.RecordingServer())
    upper = PointSet("arm", np.zeros((1, 3), np.float32), (1, 1, 1), 0.01)
    lower = PointSet("arm/tip", np.zeros((1, 3), np.float32), (1, 1, 1), 0.01)

    with pytest.raises(ValueError, match="nest"):
        view.update(Scene(points=(upper, lower)))
