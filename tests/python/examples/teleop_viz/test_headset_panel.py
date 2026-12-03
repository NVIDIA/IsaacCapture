# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The headset panel against a stand-in for isaaccapture.viz: no GPU, no headset."""

import logging
import math
import sys

import numpy as np
import pytest

from fake_viz import OXR_HANDLES, FakeViz, GpuArray
from isaaccapture_examples.teleop_viz.render.headset_panel import (
    HeadsetPanel,
    HeadsetUnavailable,
    PanelConfig,
    PanelError,
    cupy_upload,
    load_viz,
)
from isaaccapture_examples.teleop_viz.render.panel_image import (
    Eye,
    FollowCamera,
    fit,
    render_scene,
)
from isaaccapture_examples.teleop_viz.scene import PointSet, Scene

SIZE = (320, 240)
IDENTITY = (1.0, 0.0, 0.0, 0.0)
QUARTER = math.sqrt(0.5)
FACING_LEFT = (QUARTER, 0.0, QUARTER, 0.0)  # a quarter turn about +Y: -Z goes to -X
LOOKING_DOWN_45 = (math.cos(math.pi / 8), -math.sin(math.pi / 8), 0.0, 0.0)
LOOKING_STRAIGHT_DOWN = (QUARTER, -QUARTER, 0.0, 0.0)


def picture(value: int = 0) -> np.ndarray:
    return np.full((SIZE[1], SIZE[0], 4), value, dtype=np.uint8)


def make_panel(viz: FakeViz, *, head_locked=True, sleep=None, mode=None, **config):
    settings = {"distance": 0.9, "width": 0.6, "xr_wait": 60, "size": SIZE, **config}
    return HeadsetPanel(
        PanelConfig(head_locked=head_locked, **settings),
        viz=viz,
        upload=GpuArray,
        sleep=sleep or (lambda seconds: None),
        mode=mode,
    )


def started(viz: FakeViz, **options) -> HeadsetPanel:
    panel = make_panel(viz, **options)
    panel.session_factory([])
    return panel


def placements(viz: FakeViz) -> list[tuple]:
    """(position, orientation) the panel had on each submitted frame."""
    return [
        (frame.placement.pose.position, frame.placement.pose.orientation)
        for frame in viz.layer.submitted
    ]


def test_session_factory_opens_an_xr_session_with_the_required_extensions():
    viz = FakeViz()
    panel = make_panel(viz, xr_wait=45)

    handles = panel.session_factory(["XR_EXT_hand_tracking", "XR_NV_example"])

    (session,) = viz.sessions
    assert session.config.mode == FakeViz.DisplayMode.kXr
    assert session.config.required_extensions == [
        "XR_EXT_hand_tracking",
        "XR_NV_example",
    ]
    assert session.config.xr_system_wait_seconds == 45
    assert (
        handles.instance,
        handles.session,
        handles.space,
        handles.proc_addr,
    ) == OXR_HANDLES


def test_panel_layer_is_an_opaque_mono_quad_of_the_picture_size():
    viz = FakeViz()

    started(viz)

    config = viz.layer.config
    assert config.resolution == SIZE
    assert config.format == FakeViz.PixelFormat.kRGBA8
    assert config.alpha_blend is False
    assert config.stereo is False


def test_every_frame_is_submitted_with_a_placement_and_the_layer_shape():
    viz = FakeViz(head_poses=[None])
    panel = started(viz)
    first, second = picture(1), picture(2)

    panel.present(first)
    panel.present(second)

    frames = viz.layer.submitted
    assert [frame.array.shape for frame in frames] == [(SIZE[1], SIZE[0], 4)] * 2
    assert frames[0].array.host is first and frames[1].array.host is second
    assert all(frame.placement is not None for frame in frames)
    assert viz.events == ["viz.create", "submit", "render", "submit", "render"]


def test_panel_waits_straight_ahead_of_the_origin_until_a_head_pose_exists():
    viz = FakeViz(head_poses=[None])
    panel = started(viz, distance=1.2, width=0.8)

    panel.present(picture())

    (frame,) = viz.layer.submitted
    assert frame.placement.pose.position == (0.0, 0.0, -1.2)
    assert frame.placement.pose.orientation == IDENTITY
    assert frame.placement.size_meters == pytest.approx((0.8, 0.8 * 240 / 320))


def test_head_locked_panel_stays_ahead_of_the_head_every_frame():
    poses = [((1.0, 1.5, 2.0), IDENTITY), ((1.0, 1.5, 2.0), FACING_LEFT)]
    viz = FakeViz(head_poses=poses)
    panel = started(viz, distance=0.9)

    panel.present(picture())
    panel.present(picture())

    (ahead, ahead_turn), (left, left_turn) = placements(viz)
    assert ahead == pytest.approx((1.0, 1.5, 2.0 - 0.9))
    assert ahead_turn == pytest.approx(IDENTITY)
    assert left == pytest.approx((1.0 - 0.9, 1.5, 2.0))
    assert left_turn == pytest.approx(FACING_LEFT)


def test_head_locked_panel_tilts_with_the_head():
    viz = FakeViz(head_poses=[((0.0, 1.6, 0.0), LOOKING_DOWN_45)])
    panel = started(viz, distance=1.0)

    panel.present(picture())

    ((position, orientation),) = placements(viz)
    assert position == pytest.approx((0.0, 1.6 - QUARTER, -QUARTER))
    assert orientation == pytest.approx(LOOKING_DOWN_45)


def test_world_panel_settles_once_the_head_is_seen_to_move():
    # With no headset connected the runtime repeats one placeholder pose.
    placeholder = ((0.0, 0.0, 0.0), IDENTITY)
    poses = [
        placeholder,
        placeholder,
        ((0.0, 1.6, 0.0), LOOKING_DOWN_45),
        ((5.0, 1.0, 5.0), FACING_LEFT),
    ]
    viz = FakeViz(head_poses=poses)
    panel = started(viz, head_locked=False, distance=1.0)

    for _ in poses:
        panel.present(picture())

    waiting, still_waiting, settled, later = placements(viz)
    assert waiting[0] == pytest.approx((0.0, 0.0, -1.0))
    assert still_waiting == waiting
    # Level with the head and upright, though the head looked down.
    assert settled[0] == pytest.approx((0.0, 1.6, -1.0))
    assert settled[1] == pytest.approx(IDENTITY)
    assert later == settled


def test_world_panel_faces_the_way_the_head_first_faced():
    viz = FakeViz(head_poses=[((0.0, 1.6, 0.0), FACING_LEFT)])
    panel = started(viz, head_locked=False, distance=1.0)

    panel.present(picture())

    ((position, orientation),) = placements(viz)
    assert position == pytest.approx((-1.0, 1.6, 0.0))
    assert orientation == pytest.approx(FACING_LEFT)


def test_world_panel_waits_for_a_gaze_that_has_a_heading():
    poses = [((0.0, 1.6, 0.0), LOOKING_STRAIGHT_DOWN), ((0.0, 1.6, 0.0), IDENTITY)]
    viz = FakeViz(head_poses=poses)
    panel = started(viz, head_locked=False, distance=1.0)

    panel.present(picture())
    panel.present(picture())

    waiting, placed = placements(viz)
    assert waiting[0] == (0.0, 0.0, -1.0)
    assert placed[0] == pytest.approx((0.0, 1.6, -1.0))


def test_panel_sleeps_only_while_the_headset_shows_nothing():
    naps = []
    viz = FakeViz(should_render=[False, False, True])
    panel = started(viz, sleep=naps.append)

    panel.present(picture())
    panel.present(picture())
    assert len(naps) == 2 and all(0 < nap <= 0.05 for nap in naps)

    panel.present(picture())
    assert len(naps) == 2


def test_show_presents_the_picture_of_the_scene():
    dots = np.float32([[0.0, 1.0, -0.3], [0.2, 1.1, -0.4]])
    scene = Scene(points=(PointSet("dots", dots, (1.0, 0.5, 0.0), 0.02),))
    viz = FakeViz()
    panel = started(viz)

    panel.show(scene)

    (frame,) = viz.layer.submitted
    assert np.array_equal(frame.array.host, render_scene(scene, fit(scene, SIZE), SIZE))


def shown(viz: FakeViz) -> np.ndarray:
    """The picture of the last submitted frame."""
    return viz.layer.submitted[-1].array.host


def drawn_at(image: np.ndarray) -> tuple[float, float, float, float]:
    """The box around everything that is not background, in pixels."""
    ys, xs = np.nonzero((image[..., :3] != image[0, 0, :3]).any(axis=-1))
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def dots_scene(dots) -> Scene:
    return Scene(points=(PointSet("dots", np.float32(dots), (1.0, 0.5, 0.0), 0.02),))


@pytest.mark.parametrize("head_locked", [True, False])
def test_panel_shows_the_scene_from_the_head(head_locked):
    scene = dots_scene([[0.0, 1.0, -0.3], [0.2, 1.1, -0.4]])
    head = (0.0, 1.6, 0.0)
    viz = FakeViz(head_poses=[(head, IDENTITY)])
    panel = started(viz, head_locked=head_locked)

    panel.show(scene)  # the head is read as this frame is presented
    panel.show(scene)

    from_the_head = FollowCamera(SIZE).follow(scene, Eye(head, 0.0))
    assert from_the_head != fit(scene, SIZE)
    assert np.array_equal(shown(viz), render_scene(scene, from_the_head, SIZE))


@pytest.mark.parametrize("head_locked", [True, False])
def test_operator_who_turns_around_sees_the_same_picture_on_the_panel(head_locked):
    ahead = [[0.0, 1.0, -0.3], [0.2, 1.1, -0.4]]
    to_the_left = [[-0.3, 1.0, 0.0], [-0.4, 1.1, -0.2]]  # a quarter turn about +Y
    head = (0.0, 1.6, 0.0)
    # The head moves between the first two frames, so a panel in the room settles.
    start = ((0.0, 1.5, 0.0), IDENTITY)
    forward = FakeViz(head_poses=[start, (head, IDENTITY)])
    left = FakeViz(head_poses=[start, (head, FACING_LEFT)])

    for viz, dots in ((forward, ahead), (left, to_the_left)):
        panel = started(viz, head_locked=head_locked)
        for _ in range(200):
            panel.show(dots_scene(dots))

    assert drawn_at(shown(left)) == pytest.approx(drawn_at(shown(forward)), abs=1.0)


def test_offscreen_panel_presents_without_a_head_pose():
    viz = FakeViz()
    panel = make_panel(viz, mode=FakeViz.DisplayMode.kOffscreen)
    panel.start()

    panel.present(picture())

    (session,) = viz.sessions
    assert session.config.mode == FakeViz.DisplayMode.kOffscreen
    assert (session.config.window_width, session.config.window_height) == SIZE
    assert len(viz.layer.submitted) == 1


def test_no_headset_within_the_wait_is_a_panel_error():
    panel = make_panel(FakeViz(create_fails=True))

    with pytest.raises(PanelError, match="no headset"):
        panel.session_factory([])

    panel.destroy()


def test_render_failure_is_logged_once_and_raised(caplog):
    viz = FakeViz(render_fails_on=2)
    panel = started(viz)
    panel.present(picture())

    with caplog.at_level(logging.WARNING, logger="isaaccapture"):
        with pytest.raises(PanelError, match="device lost"):
            panel.present(picture())

    (record,) = caplog.records
    assert record.name == "isaaccapture.examples.teleop_viz.headset_panel"
    assert record.levelno == logging.WARNING
    assert "device lost" in record.getMessage()


def test_picture_of_the_wrong_size_is_a_panel_error():
    panel = started(FakeViz())

    with pytest.raises(PanelError):
        panel.present(np.zeros((10, 10, 4), dtype=np.uint8))


def test_ctrl_c_while_presenting_is_not_a_panel_error():
    def interrupted(image):
        raise KeyboardInterrupt

    viz = FakeViz()
    panel = HeadsetPanel(
        PanelConfig(True, 0.9, 0.6, 60, SIZE), viz=viz, upload=interrupted
    )
    panel.session_factory([])

    with pytest.raises(KeyboardInterrupt):
        panel.present(picture())


def test_should_close_follows_the_display_session():
    viz = FakeViz(closes_after=2)
    panel = started(viz)

    panel.present(picture())
    assert not panel.should_close()
    panel.present(picture())
    assert panel.should_close()


def test_destroy_closes_the_session_once_and_is_safe_at_any_time():
    viz = FakeViz()
    panel = make_panel(viz)
    panel.destroy()
    panel.session_factory([])

    panel.destroy()
    panel.destroy()

    (session,) = viz.sessions
    assert session.destroyed == 1


def test_cupy_upload_names_the_fix_when_cupy_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", None)

    with pytest.raises(HeadsetUnavailable, match=r"pip install cupy-cuda12x"):
        cupy_upload()


def test_load_viz_names_the_fix_when_viz_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "isaaccapture.viz", None)

    with pytest.raises(HeadsetUnavailable, match=r"BUILD_VIZ=ON"):
        load_viz()
