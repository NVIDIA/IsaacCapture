# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The operator's live changes to the view: actions and axes, applied to
the picture's placement and layer."""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace

import numpy as np
import pytest

from isaaccapture_examples.televiz import cameras
from isaaccapture_examples.televiz.pipeline.actions import (
    ACTIONS,
    SOURCE_CONTROLLER,
    Action,
    ActionStream,
    Axis,
    AxisValues,
)
from isaaccapture_examples.televiz.pipeline.config import (
    ConfigError,
    ControlsConfig,
    PlacementConfig,
)
from isaaccapture_examples.televiz.pipeline.config import ViewpointConfig
from isaaccapture_examples.televiz.pipeline.mailbox import Mailbox
from isaaccapture_examples.televiz.pipeline.messages import (
    CameraModel,
    PoseFlags,
    PoseSample,
    StereoFrame,
)
from isaaccapture_examples.televiz.render.placement import (
    CameraPlacement,
    placement_config,
)
from isaaccapture_examples.televiz.render import quad_stage
from isaaccapture_examples.televiz.render.quad_stage import QuadRenderStage
from isaaccapture_examples.televiz.render.recenter import COORDINATOR
from isaaccapture_examples.televiz.render.view_controls import ViewControls
from isaaccapture_examples.televiz.render.viewpoint import Viewpoint

camera_package_controls = cameras.controls()  # the camera package's own

MODEL = CameraModel(1280, 720, 800.0, 800.0, 639.5, 359.5)  # 3.2 m x 1.8 m at 2 m
IPD_MM = 63.0


class Layer:
    """The quad layer's part the controls use."""

    def __init__(self) -> None:
        self.gaps_mm = []

    def set_stereo_baseline_mm(self, gap_mm: float) -> None:
        self.gaps_mm.append(round(gap_mm, 6))


def rig(stereo=True, **settings):
    """The controls over one seated picture, with a clock the test turns."""
    section = PlacementConfig(**settings)
    placement = CameraPlacement(section.lock_mode, placement_config(section, MODEL))
    now = [0.0]
    stream, axes = ActionStream(), AxisValues(clock=lambda: now[0])
    controls = ViewControls(
        section,
        ControlsConfig(),
        stereo=stereo,
        actions=stream,
        axes=axes,
        clock=lambda: now[0],
    )
    out = SimpleNamespace(
        controls=controls,
        placement=placement,
        layer=Layer(),
        axes=axes,
        now=now,
        pushed={},  # where the sticks stand, as the controllers are read
    )
    out.press = lambda action: stream.post(action, SOURCE_CONTROLLER)
    out.push = out.pushed.__setitem__
    controls.placed_for(placement.config)  # as the stage does, per camera model
    frame(out)  # the first frame: there is a picture, and no time has passed
    return out


def frame(r, dt=0.0, read=True):
    """One frame ``dt`` after the last. ``read``: the controllers are read
    in it, which sets every axis anew."""
    r.now[0] += dt
    if read:
        for axis, value in r.pushed.items():
            r.axes.set(axis, value)
    r.controls.step(r.placement, r.layer, ipd_mm=IPD_MM)


def hold(r, seconds, fps=20):
    """Frames at ``fps`` for ``seconds``, with the sticks where they stand."""
    for _ in range(round(seconds * fps)):
        frame(r, 1.0 / fps)


def test_the_lock_mode_action_goes_round_the_modes_from_the_config_s():
    r = rig(lock_mode="gimbal")
    seen = []
    for _ in range(4):
        r.press(Action.LOCK_MODE)
        frame(r)
        seen.append(r.placement.lock_mode)
    assert seen == ["lazy", "world", "head", "gimbal"]
    assert r.controls.last_event == "lock mode: gimbal"


def test_two_presses_between_two_frames_are_two_steps():
    r = rig(lock_mode="world")
    r.press(Action.LOCK_MODE)
    r.press(Action.LOCK_MODE)
    frame(r)
    assert r.placement.lock_mode == "gimbal"


def test_mono_shows_both_eyes_one_image_and_closes_the_gap():
    r = rig(stereo_plane_distance_cm=2.0)
    assert not r.controls.mono and r.layer.gaps_mm == [20.0]
    r.press(Action.MONO_STEREO)
    frame(r)
    assert r.controls.mono and r.layer.gaps_mm == [20.0, 0.0]
    r.press(Action.MONO_STEREO)
    frame(r)
    assert not r.controls.mono and r.layer.gaps_mm == [20.0, 0.0, 20.0]


def test_a_picture_of_one_image_has_no_mono_to_switch_to():
    r = rig(stereo=False, stereo_plane_distance_cm=2.0)
    r.press(Action.MONO_STEREO)
    r.push(Axis.STEREO_GAP, 1.0)
    hold(r, 1.0)
    assert not r.controls.mono
    assert r.layer.gaps_mm == []  # and no second plane to move
    assert r.controls.last_event == "mono/stereo: the picture has one image"


def test_the_size_axis_scales_the_picture_and_keeps_its_shape():
    r = rig()
    r.push(Axis.SIZE, 1.0)
    hold(r, 1.0)  # a second at the camera package's 0.5 m/s
    width, height = r.placement.config.size_meters
    assert (width, height) == pytest.approx((3.7, 3.7 * 1.8 / 3.2))
    r.push(Axis.SIZE, -1.0)
    hold(r, 10.0)
    assert r.placement.config.size_meters[0] == pytest.approx(0.2)  # its floor


def test_the_height_axis_moves_the_picture_up_and_down():
    r = rig()
    r.push(Axis.HEIGHT, -0.5)
    hold(r, 2.0)
    assert r.placement.config.offset_y == pytest.approx(-0.5)
    assert r.controls.last_event == "height: -0.50 m"


def test_a_stick_at_rest_changes_nothing():
    r = rig()
    before = r.placement.config
    hold(r, 5.0)
    assert r.placement.config is before and r.layer.gaps_mm == [0.0]


def test_the_gap_axis_widens_the_gap_in_steps_up_to_what_the_eyes_can_take():
    r = rig()
    r.push(Axis.STEREO_GAP, 1.0)
    hold(r, 0.5)  # half a second at 2 cm/s
    assert r.layer.gaps_mm[-1] == pytest.approx(10.0)
    handed = len(r.layer.gaps_mm)
    frame(r, 0.02)  # less than a step of 0.1 cm: the layer is left alone
    assert len(r.layer.gaps_mm) == handed
    hold(r, 10.0)
    # Nine tenths of the eyes' own distance, in whole steps.
    limit_cm = camera_package_controls.stereo.max_gap_cm(IPD_MM, 10.0)
    assert r.layer.gaps_mm[-1] == pytest.approx(
        10.0 * camera_package_controls.stereo.step(limit_cm)
    )
    assert r.layer.gaps_mm[-1] < IPD_MM


def test_the_gap_axis_does_nothing_while_mono():
    r = rig()
    r.press(Action.MONO_STEREO)
    r.push(Axis.STEREO_GAP, 1.0)
    hold(r, 1.0)
    assert r.layer.gaps_mm == [0.0]


def test_reset_puts_back_what_the_config_said():
    r = rig(lock_mode="world", stereo_plane_distance_cm=1.0, offset_y=0.2)
    first = r.placement.config
    r.press(Action.LOCK_MODE)
    r.press(Action.MONO_STEREO)
    for axis in Axis:
        r.push(axis, 1.0)
    hold(r, 1.0)
    assert r.placement.config != first and r.placement.lock_mode != "world"
    for axis in Axis:
        r.push(axis, 0.0)
    r.press(Action.RESET)
    frame(r)
    assert r.placement.config == first and r.placement.lock_mode == "world"
    assert not r.controls.mono and r.layer.gaps_mm[-1] == 10.0


def test_the_stabilization_action_switches_it_off_and_on_again():
    r = rig()
    assert r.placement.stabilized
    r.press(Action.STABILIZATION)
    frame(r)
    assert not r.placement.stabilized
    assert r.controls.last_event == "stabilization: off"
    r.press(Action.STABILIZATION)
    frame(r)
    assert r.placement.stabilized
    assert r.controls.last_event == "stabilization: on"


def test_a_recenter_says_to_keep_the_camera_still():
    r = rig()
    r.press(Action.RECENTER)
    frame(r)
    assert r.controls.last_event == "recenter: keep the camera still"


def test_stabilization_back_on_asks_for_a_recenter():
    """The camera may have turned away while the picture did not follow."""
    r = rig()
    asked = COORDINATOR.generation
    r.press(Action.STABILIZATION)
    frame(r)
    assert COORDINATOR.generation == asked  # off: the head seats the picture
    r.press(Action.STABILIZATION)
    frame(r)
    assert COORDINATOR.generation == asked + 1


def test_reset_switches_the_stabilization_back_on():
    r = rig()
    asked = COORDINATOR.generation
    r.press(Action.RESET)
    frame(r)
    assert COORDINATOR.generation == asked  # it was on: nothing to bring back
    r.press(Action.STABILIZATION)
    frame(r)
    r.press(Action.RESET)
    frame(r)
    assert r.placement.stabilized and COORDINATOR.generation == asked + 1


def test_presses_made_before_there_is_a_picture_are_dropped():
    stream = ActionStream()
    section = PlacementConfig()
    controls = ViewControls(section, actions=stream, axes=AxisValues())
    stream.post(Action.LOCK_MODE, SOURCE_CONTROLLER)
    controls.step(None, None)
    placement = CameraPlacement("gimbal", placement_config(section, MODEL))
    controls.step(placement, Layer())
    assert placement.lock_mode == "gimbal"


def test_a_layer_that_cannot_take_a_gap_is_said_once_and_left_alone(caplog):
    r = rig(stereo_plane_distance_cm=2.0)
    r.layer = object()  # of an isaaccapture older than the setter
    with caplog.at_level(logging.WARNING):
        frame(r)
        frame(r)
    assert caplog.text.count("no Layer.set_stereo_baseline_mm") == 1


def test_a_rebuilt_layer_is_handed_the_gap_again():
    r = rig(stereo_plane_distance_cm=2.0)
    r.layer = Layer()  # the camera's resolution changed
    frame(r)
    assert r.layer.gaps_mm == [20.0]


def test_a_layer_built_anew_is_handed_the_gap_as_the_same_object_too():
    """The session can hand a new layer back as the Python object of the one
    it replaces."""
    r = rig(stereo_plane_distance_cm=2.0)
    r.controls.new_layer()
    frame(r)
    assert r.layer.gaps_mm == [20.0, 20.0]


def test_a_gap_wider_than_the_eyes_can_take_is_not_handed_on():
    r = rig(stereo_plane_distance_cm=9.0)
    limit_cm = camera_package_controls.stereo.max_gap_cm(IPD_MM, 10.0)
    assert r.layer.gaps_mm == [
        pytest.approx(10.0 * camera_package_controls.stereo.step(limit_cm))
    ]


def test_a_gap_that_is_held_back_is_said_once(caplog):
    with caplog.at_level(logging.INFO):
        r = rig(stereo_plane_distance_cm=9.0)
        frame(r)
    limit_cm = camera_package_controls.stereo.max_gap_cm(IPD_MM, 10.0)
    said = f"held at {limit_cm:.1f} cm of the 9.0 cm asked for"
    assert caplog.text.count(said) == 1


def test_a_reading_of_the_eyes_that_barely_moved_leaves_the_gap_alone():
    """Each frame's reading would flicker a gap that sits at its limit."""
    r = rig(stereo_plane_distance_cm=9.0)
    eyes_mm = 62.78  # the limit is then at the edge of a 0.1 cm step
    r.controls.step(r.placement, r.layer, ipd_mm=eyes_mm)
    settled = list(r.layer.gaps_mm)
    for wobble in (0.03, -0.03) * 10:
        r.controls.step(r.placement, r.layer, ipd_mm=eyes_mm + wobble)
    assert r.layer.gaps_mm == settled


def test_a_gap_closed_for_eyes_read_closer_stays_closed():
    """Eyes read farther apart again do not widen it with no one asking."""
    r = rig(stereo_plane_distance_cm=5.0)
    r.controls.step(r.placement, r.layer, ipd_mm=50.0)
    r.controls.step(r.placement, r.layer, ipd_mm=IPD_MM)
    assert r.layer.gaps_mm == [50.0, 45.0]


def test_reset_seats_a_picture_the_operator_walked_away_from():
    r = rig(lock_mode="world")
    eye, level = np.array([0.2, 1.6, -0.3]), np.eye(3)
    ahead = np.array([0.0, 0.0, -2.0])
    r.placement.update(eye, level, level)
    there = eye + np.array([3.0, 0.0, 0.0])
    left_behind = r.placement.update(there, level, level)
    np.testing.assert_allclose(left_behind.centre, eye + ahead, atol=1e-9)
    r.press(Action.RESET)
    frame(r)
    back = r.placement.update(there, level, level)
    np.testing.assert_allclose(back.centre, there + ahead, atol=1e-9)


def test_a_stick_nobody_reads_any_more_is_at_rest():
    """The headset is taken off with the stick pushed: the frames go on
    without the controllers being read."""
    now = [0.0]
    axes = AxisValues(clock=lambda: now[0])
    axes.set(Axis.SIZE, 1.0)
    assert axes.get(Axis.SIZE) == 1.0
    now[0] += 1.0
    assert axes.get(Axis.SIZE) == 0.0
    axes.set(Axis.SIZE, 1.0)  # read again
    assert axes.get(Axis.SIZE) == 1.0


def test_a_stick_the_controls_stop_hearing_of_stops_changing_the_picture():
    r = rig()
    r.push(Axis.SIZE, 1.0)
    hold(r, 1.0)
    grown = r.placement.config.size_meters[0]
    for _ in range(10):  # half a second in which no controller is read
        frame(r, 0.05, read=False)
    ran_on = r.placement.config.size_meters[0] - grown
    assert 0.0 < ran_on <= 0.5 * 0.25 + 1e-9  # while the value was fresh
    for _ in range(40):
        frame(r, 0.05, read=False)
    assert r.placement.config.size_meters[0] == pytest.approx(grown + ran_on)


def test_a_frame_loop_that_stood_still_is_one_short_step():
    r = rig()
    r.push(Axis.SIZE, 1.0)
    frame(r, 30.0)
    assert r.placement.config.size_meters[0] == pytest.approx(3.2 + 0.5 * 0.1)


def test_reset_after_another_camera_goes_back_to_that_camera_s_size():
    r = rig()
    other = CameraModel(640, 480, 300.0, 300.0, 319.5, 239.5)
    tuning = placement_config(PlacementConfig(), other)
    r.placement.retune(tuning)
    r.controls.placed_for(tuning)  # as the stage does for another model
    r.push(Axis.SIZE, 1.0)
    hold(r, 1.0)
    r.push(Axis.SIZE, 0.0)
    r.press(Action.RESET)
    frame(r)
    assert r.placement.config == tuning


def test_the_sticks_limits_make_room_for_a_picture_larger_than_their_own():
    r = rig(distance=6.0)  # 9.6 m of picture, past the camera package's 8 m
    assert r.placement.config.size_meters[0] == pytest.approx(9.6)
    r.push(Axis.SIZE, -1.0)
    frame(r, 0.05)
    assert r.placement.config.size_meters[0] == pytest.approx(9.6 - 0.5 * 0.05)


class Hud:
    """The camera package's panel, as the controls use it."""

    def __init__(self) -> None:
        self.shown, self.steps, self.hidden = [], [], 0

    def show(self, lines) -> None:
        self.shown.append(list(lines))

    def hide(self) -> None:
        self.hidden += 1

    def step(self, dt, head_pose) -> None:
        self.steps.append((dt, head_pose))


def test_a_change_is_shown_on_the_panel_in_the_headset(monkeypatch):
    hud = Hud()
    monkeypatch.setattr(camera_package_controls, "make_hud", lambda session, on: hud)
    r = rig()
    assert r.controls.wants_hud
    r.controls.attach_hud(session=object())
    r.press(Action.LOCK_MODE)
    r.now[0] += 0.1
    r.controls.step(r.placement, r.layer, head_pose="the head")
    assert hud.shown == [["lock mode: lazy"]]
    assert hud.steps == [(pytest.approx(0.1), "the head")]


def test_a_panel_that_cannot_be_made_leaves_the_view_running(monkeypatch, caplog):
    def no_panel(session, on):
        raise RuntimeError("no layer to be had")

    monkeypatch.setattr(camera_package_controls, "make_hud", no_panel)
    r = rig()
    with caplog.at_level(logging.WARNING):
        r.controls.attach_hud(session=object())
    assert "no readout in the headset: no layer to be had" in caplog.text
    r.press(Action.LOCK_MODE)
    frame(r)
    assert r.placement.lock_mode == "lazy"


@pytest.mark.parametrize("failing", ["show", "step"])
def test_a_panel_that_fails_is_given_up_and_the_view_runs_on(
    monkeypatch, caplog, failing
):
    def fail(*args):
        raise RuntimeError("the layer is gone")

    hud = Hud()
    setattr(hud, failing, fail)
    monkeypatch.setattr(camera_package_controls, "make_hud", lambda session, on: hud)
    r = rig()
    r.controls.attach_hud(session=object())
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            r.press(Action.LOCK_MODE)
            frame(r)
    assert r.placement.lock_mode == "world"  # both presses were applied
    assert hud.hidden == 1  # not left on display with its last message
    assert caplog.text.count("the readout in the headset failed") == 1
    assert not r.controls.wants_hud  # and a rebuilt layer gets no new panel


def test_a_message_that_stays_up_is_shown_again_until_it_is_taken_down(
    monkeypatch, caplog
):
    """The panel hides what it shows after a while."""
    hud = Hud()
    monkeypatch.setattr(camera_package_controls, "make_hud", lambda session, on: hud)
    stream, now = ActionStream(), [0.0]
    controls = ViewControls(
        PlacementConfig(), actions=stream, axes=AxisValues(), clock=lambda: now[0]
    )
    controls.attach_hud(session=object())
    message = ["starting: keep the camera still"]
    with caplog.at_level(logging.INFO, logger="isaaccapture.televiz"):
        for at in (0.0, 0.0, 0.5, 1.0, 1.5, 2.0):
            now[0] = at
            controls.keep_saying("starting: keep the camera still")
            # Before there is a picture: the panel is all there is to show.
            controls.step(None, None, head_pose="the head")
        assert hud.shown == [message] * 3  # at 0 s, 1 s and 2 s
        assert len(hud.steps) == 6  # and held in front of the head meanwhile
        controls.keep_saying(None)
        assert hud.hidden == 1
        now[0] = 4.0
        controls.step(None, None, head_pose="the head")
    assert hud.shown == [message] * 3
    assert caplog.text.count("view: starting: keep the camera still") == 1


def test_a_message_that_stays_up_waits_for_the_head_it_is_placed_by(monkeypatch):
    hud = Hud()
    monkeypatch.setattr(camera_package_controls, "make_hud", lambda session, on: hud)
    controls = ViewControls(
        PlacementConfig(), actions=ActionStream(), axes=AxisValues()
    )
    controls.attach_hud(session=object())
    controls.keep_saying("starting: keep the camera still")
    controls.step(None, None)
    assert hud.shown == []
    controls.step(None, None, head_pose="the head")
    assert hud.shown == [["starting: keep the camera still"]]


def test_a_new_panel_gets_the_message_that_stays_up(monkeypatch):
    panels = []

    def make_hud(session, on):
        panels.append(Hud())
        panels[-1].remove = lambda session: None
        return panels[-1]

    monkeypatch.setattr(camera_package_controls, "make_hud", make_hud)
    controls = ViewControls(
        PlacementConfig(), actions=ActionStream(), axes=AxisValues()
    )
    controls.attach_hud(session=object())
    controls.keep_saying("starting: keep the camera still")
    controls.step(None, None, head_pose="the head")
    controls.attach_hud(session=object())  # the picture's layer was rebuilt
    controls.step(None, None, head_pose="the head")
    assert [len(panel.shown) for panel in panels] == [1, 1]


def test_without_a_panel_a_message_that_stays_up_is_only_logged(caplog):
    controls = ViewControls(
        PlacementConfig(),
        ControlsConfig(hud=False),
        actions=ActionStream(),
        axes=AxisValues(),
    )
    with caplog.at_level(logging.INFO, logger="isaaccapture.televiz"):
        controls.keep_saying("starting: keep the camera still")
        controls.step(None, None, head_pose="the head")
        controls.keep_saying(None)
    assert caplog.text.count("view: starting: keep the camera still") == 1
    assert controls.last_event == "starting: keep the camera still"


def test_the_panel_can_be_switched_off_in_the_config():
    controls = ViewControls(PlacementConfig(), ControlsConfig(hud=False))
    assert not controls.wants_hud


@pytest.mark.parametrize(
    "section, complaint",
    [
        ({"deadzone": 1.0}, r"controls\.deadzone must be 0 or above and below 1"),
        ({"deadzone": -0.1}, r"controls\.deadzone must be 0 or above and below 1"),
        ({"size_rate_m_per_s": 0.0}, r"controls\.size_rate_m_per_s must be above 0"),
    ],
)
def test_controls_the_sticks_cannot_work_with_are_refused(section, complaint):
    with pytest.raises(ConfigError, match=complaint):
        ControlsConfig(**section)


# -- in the headset view stage -------------------------------------------------

GIVE_UP_S = 5.0


class StageLayer(Layer):
    """The quad layer the stage adds to the session."""

    def __init__(self) -> None:
        super().__init__()
        self.submitted, self.placements = [], []
        self.gap_at_submit = []  # the gap each image was sent with, in mm
        self.visible = True  # as the session makes a layer

    def set_visible(self, visible: bool) -> None:
        self.visible = bool(visible)

    def submit(self, left, right=None, stream=0) -> None:
        self.submitted.append((left, right))
        self.gap_at_submit.append(self.gaps_mm[-1] if self.gaps_mm else None)

    def set_placement(self, placement) -> None:
        self.placements.append(placement)


class Headset:
    """In place of the display session: a worn headset that grants every
    frame, with its eyes 64 mm apart."""

    def __init__(self) -> None:
        self.layer = None
        self.removed = []
        self.walked = 0.0  # metres to the right of where the head began

    def is_xr_mode(self) -> bool:
        return True

    def begin_frame(self):
        time.sleep(0.002)
        level = (1.0, 0.0, 0.0, 0.0)
        eyes = [
            SimpleNamespace(
                pose=SimpleNamespace(
                    position=(self.walked + x, 1.5, 0.0), orientation=level
                )
            )
            for x in (-0.032, 0.032)
        ]
        return SimpleNamespace(should_render=True, views=eyes)

    def end_frame(self) -> None:
        pass

    def should_close(self) -> bool:
        return False

    def add_quad_layer(self, config):
        self.layer = StageLayer()
        return self.layer

    def remove_layer(self, layer) -> None:
        self.removed.append(layer)


class OneObjectHeadset(Headset):
    """A session that hands every layer back as one Python object, as the
    real one can for a layer built where the removed one was."""

    def add_quad_layer(self, config):
        if self.layer is None:
            self.layer = StageLayer()
        return self.layer


def publish(
    frames,
    poses,
    model=MODEL,
    timestamp_ns=7,
    pose=None,
    flags=PoseFlags.TRACKING_OK,
    restarts=0,
):
    """Publish one stereo frame with its pose."""
    height, width = model.height, model.width
    frames.publish(
        StereoFrame(
            left=None,
            right=None,
            timestamp_ns=timestamp_ns,
            seq=0,
            left_model=model,
            baseline_m=0.063,
            color=np.zeros((height, width, 4), np.uint8),
            color_right=np.ones((height, width, 4), np.uint8),
        )
    )
    poses.publish(
        PoseSample(
            timestamp_ns=timestamp_ns,
            seq=0,
            T_map_from_cam=np.eye(4) if pose is None else pose,
            flags=flags,
            restarts=restarts,
        )
    )


def show(stage, session, frames, poses, **what):
    """Publish one stereo frame with its pose and step until it is shown."""
    publish(frames, poses, **what)
    shown = 0 if session.layer is None else len(session.layer.submitted)
    layer, began = session.layer, time.monotonic()
    while session.layer is layer and (layer is None or len(layer.submitted) == shown):
        assert time.monotonic() - began < GIVE_UP_S, "the frame was never shown"
        stage.step()
    while not session.layer.submitted:
        assert time.monotonic() - began < GIVE_UP_S, "the frame was never shown"
        stage.step()


@pytest.fixture
def headset_view():
    """A headset view stage over a stand-in session: make(controls) ->
    (stage, session, frames, poses)."""
    pytest.importorskip("isaaccapture.viz", reason="needs isaaccapture")
    stages = []

    def make(controls, composition="openxr", session=None, lock_mode="gimbal"):
        frames, poses = Mailbox("frames"), Mailbox("poses", history_size=16)
        session = Headset() if session is None else session
        stage = QuadRenderStage(
            session,
            frames,
            poses,
            Viewpoint(ViewpointConfig(), pose_in=poses),
            placement=PlacementConfig(
                stereo_plane_distance_cm=1.5, lock_mode=lock_mode
            ),
            controls=controls,
            stereo=True,
            composition=composition,
        )
        stage.setup()
        stages.append(stage)
        return stage, session, frames, poses

    yield make
    for stage in stages:
        stage.teardown()


@pytest.fixture
def view(headset_view):
    """A headset view stage that shows one stereo frame: (stage, layer, press)."""
    stage, session, frames, poses = headset_view(ControlsConfig(hud=False))
    show(stage, session, frames, poses)
    return stage, session.layer, lambda action: ACTIONS.post(action, SOURCE_CONTROLLER)


def test_the_stage_gives_the_layer_the_config_s_gap_and_both_images(view):
    stage, layer, _ = view
    assert layer.gap_at_submit[0] == 15.0  # the first image already has it
    stage.step()
    assert layer.gaps_mm == [15.0]
    left, right = layer.submitted[-1]
    assert left is not right


def test_mono_in_the_stage_sends_the_left_image_to_both_eyes(view):
    stage, layer, press = view
    stage.step()
    sent = len(layer.submitted)
    press(Action.MONO_STEREO)
    stage.step()  # no new image: the one on display is sent again
    assert len(layer.submitted) == sent + 1
    left, right = layer.submitted[-1]
    assert left is right and layer.gaps_mm == [15.0, 0.0]
    press(Action.MONO_STEREO)
    stage.step()
    left, right = layer.submitted[-1]
    assert left is not right and layer.gaps_mm == [15.0, 0.0, 15.0]


def test_a_lock_mode_press_changes_the_stage_s_placement(view):
    stage, layer, press = view
    placed = len(layer.placements)
    press(Action.LOCK_MODE)
    stage.step()
    assert stage._camera_placement.lock_mode == "lazy"
    assert len(layer.placements) == placed + 1  # the plane is placed every frame


def test_the_panel_is_made_after_the_picture_s_layer_and_again_after_a_rebuild(
    headset_view, monkeypatch
):
    """A layer added later is drawn over the earlier ones."""
    made = []

    def make_hud(session, on):
        made.append(session.layer)  # the picture's layer when the panel is made
        name = f"panel {len(made)}"
        return SimpleNamespace(
            remove=lambda session: session.remove_layer(name),
            show=lambda lines: None,
            step=lambda *a: None,
        )

    monkeypatch.setattr(camera_package_controls, "make_hud", make_hud)
    stage, session, frames, poses = headset_view(ControlsConfig(hud=True))
    show(stage, session, frames, poses)
    first = session.layer
    assert made == [first]
    smaller = CameraModel(640, 480, 300.0, 300.0, 319.5, 239.5)
    show(stage, session, frames, poses, model=smaller, timestamp_ns=8)
    assert session.layer is not first and made == [first, session.layer]
    assert session.removed == [first, "panel 1"]  # the panel after its picture
    stage.step()
    assert session.layer.gaps_mm == [15.0]  # and the new layer has the gap


def test_a_layer_rebuilt_as_the_same_object_is_handed_the_gap_again(headset_view):
    stage, session, frames, poses = headset_view(
        ControlsConfig(hud=False), session=OneObjectHeadset()
    )
    show(stage, session, frames, poses)
    stage.step()
    assert session.layer.gaps_mm == [15.0]
    smaller = CameraModel(640, 480, 300.0, 300.0, 319.5, 239.5)
    show(stage, session, frames, poses, model=smaller, timestamp_ns=8)
    stage.step()
    assert session.removed == [session.layer]  # rebuilt for the new resolution
    assert session.layer.gaps_mm == [15.0, 15.0]


def test_built_in_composition_has_no_panel(headset_view, monkeypatch, caplog):
    """The panel is a quad the runtime composites."""
    made = []
    monkeypatch.setattr(
        camera_package_controls, "make_hud", lambda session, on: made.append(session)
    )
    stage, session, frames, poses = headset_view(
        ControlsConfig(hud=True), composition="builtin"
    )
    with caplog.at_level(logging.INFO):
        show(stage, session, frames, poses)
    assert not made
    assert "no readout in the headset with render.composition builtin" in caplog.text


def test_a_recenter_seats_the_picture_anew_about_the_eye(headset_view):
    stage, session, frames, poses = headset_view(
        ControlsConfig(hud=False), lock_mode="world"
    )
    show(stage, session, frames, poses)

    def centre():
        stage.step()
        return np.array(session.layer.placements[-1].pose.position)

    seated = centre()
    for _ in range(60):  # a walk, slower than the jump a headset's recenter is
        session.walked += 1.0 / 60.0
        stage.step()
    np.testing.assert_allclose(centre(), seated, atol=1e-6)  # world: it stays
    ACTIONS.post(Action.RECENTER, SOURCE_CONTROLLER)
    stage.step()
    np.testing.assert_allclose(centre(), seated + [1.0, 0.0, 0.0], atol=1e-6)


def turned(deg: float) -> np.ndarray:
    """A camera pose turned by ``deg`` about its vertical, in optical axes."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    pose = np.eye(4)
    pose[:3, :3] = [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
    return pose


def test_without_stabilization_the_stage_s_picture_stays_as_the_camera_turns(
    headset_view,
):
    stage, session, frames, poses = headset_view(ControlsConfig(hud=False))
    show(stage, session, frames, poses)

    def centre():
        stage.step()
        return np.array(session.layer.placements[-1].pose.position)

    def press():
        ACTIONS.post(Action.STABILIZATION, SOURCE_CONTROLLER)
        stage.step()

    seated = centre()
    press()  # off
    show(stage, session, frames, poses, timestamp_ns=8, pose=turned(30.0))
    np.testing.assert_allclose(centre(), seated, atol=1e-6)
    press()  # on again: recentered, so still in front of the head
    np.testing.assert_allclose(centre(), seated, atol=1e-6)
    show(stage, session, frames, poses, timestamp_ns=9, pose=turned(60.0))
    assert np.linalg.norm(centre() - seated) > 0.5  # and it turns with the camera


def test_before_the_first_tracked_pose_the_headset_shows_a_message_and_no_picture(
    headset_view, monkeypatch
):
    """Nothing says yet which way the camera looks: a picture shown now
    would jump when the tracker has measured the up direction."""
    hud = Hud()
    hud.remove = lambda session: None
    monkeypatch.setattr(camera_package_controls, "make_hud", lambda session, on: hud)
    stage, session, frames, poses = headset_view(ControlsConfig(hud=True))
    for timestamp_ns in (7, 8):
        publish(frames, poses, timestamp_ns=timestamp_ns, flags=PoseFlags.NONE)
        began = time.monotonic()
        while stage._pending is None or stage._pending[0].timestamp_ns != timestamp_ns:
            assert time.monotonic() - began < GIVE_UP_S, "the frame never joined"
            stage.step()
        stage.step()
    layer = session.layer
    assert not layer.visible and layer.submitted == [] and layer.placements == []
    assert hud.shown == [["starting: keep the camera still"]] and hud.hidden == 0
    show(stage, session, frames, poses, timestamp_ns=9)
    assert layer.visible and len(layer.submitted) == 1
    stage.step()
    assert hud.hidden == 1  # the picture takes its place
    # Tracking lost later: the picture stays, and this message does not return.
    show(stage, session, frames, poses, timestamp_ns=10, flags=PoseFlags.NONE)
    stage.step()
    assert layer.visible and len(layer.submitted) == 2
    assert len(hud.shown) == 1


@pytest.fixture
def paneled_view(headset_view, monkeypatch):
    """A headset view with a panel, showing one tracked frame:
    (stage, session, hud, feed), where feed(timestamp_ns, flags) shows one
    more frame and lets the stage take a step after it."""
    hud = Hud()
    hud.remove = lambda session: None
    monkeypatch.setattr(camera_package_controls, "make_hud", lambda session, on: hud)
    stage, session, frames, poses = headset_view(ControlsConfig(hud=True))
    show(stage, session, frames, poses)

    def feed(timestamp_ns, flags=PoseFlags.TRACKING_OK):
        show(stage, session, frames, poses, timestamp_ns=timestamp_ns, flags=flags)
        stage.step()

    return stage, session, hud, feed


def test_a_loss_of_tracking_is_said_in_the_headset_once_it_has_lasted(
    paneled_view, monkeypatch
):
    stage, session, hud, feed = paneled_view
    monkeypatch.setattr(quad_stage, "LOST_SAID_AFTER_S", 3600.0)
    feed(8, PoseFlags.NONE)
    assert hud.shown == []  # a frame or two without a pose is not said
    monkeypatch.setattr(quad_stage, "LOST_SAID_AFTER_S", 0.0)
    stage.step()
    assert hud.shown == [["tracking lost"]]
    assert len(session.layer.submitted) == 2  # the picture stays live
    feed(9)
    assert hud.hidden == 1 and len(hud.shown) == 1  # taken down when it is back


def test_measuring_the_up_direction_again_is_not_a_loss_of_tracking(
    paneled_view, monkeypatch
):
    """As after a recenter, which says its own."""
    stage, _, hud, feed = paneled_view
    monkeypatch.setattr(quad_stage, "LOST_SAID_AFTER_S", 0.0)
    feed(8, PoseFlags.UP_PENDING)
    stage.step()
    assert hud.shown == []
    feed(9, PoseFlags.NONE)
    assert hud.shown == [["tracking lost"]]
    # The tracker has a pose again, though not yet one to publish.
    feed(10, PoseFlags.UP_PENDING)
    assert hud.hidden == 1


def test_a_tracked_first_pose_is_shown_without_the_message(headset_view, monkeypatch):
    hud = Hud()
    hud.remove = lambda session: None
    monkeypatch.setattr(camera_package_controls, "make_hud", lambda session, on: hud)
    stage, session, frames, poses = headset_view(ControlsConfig(hud=True))
    show(stage, session, frames, poses)
    stage.step()
    assert session.layer.visible and hud.shown == []


def test_a_rebuilt_layer_is_off_display_until_its_first_image(headset_view):
    stage, session, frames, poses = headset_view(ControlsConfig(hud=False))
    show(stage, session, frames, poses)
    first = session.layer
    seen = []
    submit = StageLayer.submit

    def submit_and_note(self, left, right=None, stream=0):
        seen.append((self is first, self.visible))
        submit(self, left, right, stream)

    StageLayer.submit = submit_and_note
    try:
        smaller = CameraModel(640, 480, 300.0, 300.0, 319.5, 239.5)
        show(stage, session, frames, poses, model=smaller, timestamp_ns=8)
    finally:
        StageLayer.submit = submit
    assert session.layer is not first
    assert seen == [(False, False)]  # its image went in before it was shown
    assert session.layer.visible


def test_an_image_the_tracker_had_no_pose_for_is_shown_all_the_same(headset_view):
    """Its sample repeats the pose last published, without TRACKING_OK."""
    stage, session, frames, poses = headset_view(ControlsConfig(hud=False))
    show(stage, session, frames, poses)
    seated = np.array(session.layer.placements[-1].pose.position)
    show(stage, session, frames, poses, timestamp_ns=8, flags=PoseFlags.NONE)
    assert len(session.layer.submitted) == 2
    np.testing.assert_allclose(
        session.layer.placements[-1].pose.position, seated, atol=1e-6
    )


def test_after_a_recenter_the_new_map_s_first_pose_is_seated_in_front_again(
    headset_view,
):
    """The recenter starts the tracker over. Its new map begins where the
    camera is, so under the old seat that pose would swing the picture back
    by what the camera had turned."""
    stage, session, frames, poses = headset_view(ControlsConfig(hud=False))
    show(stage, session, frames, poses)

    def centre():
        stage.step()
        return np.array(session.layer.placements[-1].pose.position)

    seated = centre()
    show(stage, session, frames, poses, timestamp_ns=8, pose=turned(40.0))
    assert np.linalg.norm(centre() - seated) > 0.5
    ACTIONS.post(Action.RECENTER, SOURCE_CONTROLLER)
    np.testing.assert_allclose(centre(), seated, atol=1e-6)  # at once
    # Held under the old map's last pose while the tracker starts over.
    show(
        stage,
        session,
        frames,
        poses,
        timestamp_ns=9,
        pose=turned(40.0),
        flags=PoseFlags.NONE,
    )
    np.testing.assert_allclose(centre(), seated, atol=1e-6)
    # The new map's first pose says that a recenter asked for it.
    asked = PoseFlags.TRACKING_OK | PoseFlags.RECENTERED
    show(stage, session, frames, poses, timestamp_ns=10, restarts=1, flags=asked)
    np.testing.assert_allclose(centre(), seated, atol=1e-6)


# --- the join of frames and poses ---------------------------------------------


def _frame_alone(frames, timestamp_ns, stage):
    """Publish a frame whose pose has not come, and wait until the join
    holds it: the frame mailbox keeps the newest frame only."""
    frames.publish(
        StereoFrame(
            left=None,
            right=None,
            timestamp_ns=timestamp_ns,
            seq=0,
            left_model=MODEL,
            baseline_m=0.063,
            color=np.zeros((MODEL.height, MODEL.width, 4), np.uint8),
            color_right=np.ones((MODEL.height, MODEL.width, 4), np.uint8),
        )
    )
    _until(
        lambda: timestamp_ns in stage._pending_frames, "the join never took the frame"
    )


def _pose_alone(poses, timestamp_ns):
    poses.publish(
        PoseSample(
            timestamp_ns=timestamp_ns,
            seq=0,
            T_map_from_cam=np.eye(4),
            flags=PoseFlags.TRACKING_OK,
        )
    )


def _until(condition, what):
    began = time.monotonic()
    while not condition():
        assert time.monotonic() - began < GIVE_UP_S, what
        time.sleep(0.001)


def test_a_pose_that_comes_three_frames_late_still_finds_its_frame(headset_view):
    stage, session, frames, poses = headset_view(ControlsConfig(hud=False))
    show(stage, session, frames, poses)  # timestamp 7: the join has seen a pose
    for timestamp_ns in (8, 9, 10, 11):
        _frame_alone(frames, timestamp_ns, stage)
    joins = stage._joins
    _pose_alone(poses, 8)  # three frames have come since its own
    _until(lambda: stage._joins == joins + 1, "the late pose was not joined")
    assert stage._orphan_poses == 0 and stage._evicted == 0
    # The later frames wait on for their own poses.
    assert sorted(stage._pending_frames) == [9, 10, 11]
    shown = len(session.layer.submitted)
    _until(
        lambda: stage.step() and len(session.layer.submitted) > shown,
        "the joined frame was never shown",
    )


def test_the_seventeenth_waiting_frame_evicts_the_oldest(headset_view):
    stage, session, frames, poses = headset_view(ControlsConfig(hud=False))
    show(stage, session, frames, poses)  # timestamp 7: evictions count from here
    waiting = quad_stage.MAX_PENDING_FRAMES
    for timestamp_ns in range(8, 8 + waiting):
        _frame_alone(frames, timestamp_ns, stage)
    assert len(stage._pending_frames) == waiting and stage._evicted == 0
    _frame_alone(frames, 8 + waiting, stage)  # one more than can wait
    _until(lambda: stage._evicted == 1, "nothing was evicted")
    assert len(stage._pending_frames) == waiting
    assert min(stage._pending_frames) == 9  # the oldest went
    # Its pose finds no frame, and is counted so.
    _pose_alone(poses, 8)
    _until(lambda: stage._orphan_poses == 1, "the pose was not counted as an orphan")
