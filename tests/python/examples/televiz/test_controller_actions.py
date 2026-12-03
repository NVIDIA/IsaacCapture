# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""XR controller input (render/controller_actions.py): which presses become
which actions, through the bindings table.

The tracker and its session are stand-ins, but each controller reading is
the real ``ControllerSnapshot`` of isaaccapture when it is installed, so a
change in the binding's shape fails here instead of going unnoticed.
"""

import dataclasses
import logging
import sys
import types
from types import SimpleNamespace

import pytest

from isaaccapture_examples.televiz import app as televiz
from _app import SETUP_IDS, SETUPS, stand_in_session
from isaaccapture_examples.televiz.pipeline.actions import (
    CONTROLLER_INPUTS,
    SOURCE_CONTROLLER,
    Action,
    ActionEvent,
    ActionStream,
    Axis,
    AxisValues,
)
from isaaccapture_examples.televiz.pipeline.config import AppConfig, BindingsConfig
from isaaccapture_examples.televiz.render import controller_actions
from isaaccapture_examples.televiz.render.controller_actions import ControllerActions

try:
    import isaaccapture.schema as schema
except ModuleNotFoundError as exc:
    # Not installed on this machine. An installed one that fails to
    # import must fail here, not pass on stand-ins.
    if exc.name not in ("isaaccapture", "isaaccapture.schema"):
        raise
    schema = None

RECENTER = [ActionEvent(Action.RECENTER, SOURCE_CONTROLLER)]
LOCK_MODE = [ActionEvent(Action.LOCK_MODE, SOURCE_CONTROLLER)]
FIELDS = ("primary_click", "secondary_click", "thumbstick_click", "menu_click",
          "thumbstick_x", "thumbstick_y", "squeeze_value", "trigger_value")  # fmt: skip


def snapshot(**held):
    """One controller's reading with the named inputs down. Analog inputs
    take a value (``squeeze_value=0.9``), buttons take True."""
    state = {
        name: (0.0 if name.endswith(("_x", "_y", "_value")) else False)
        for name in FIELDS
    }
    assert set(held) <= set(state), held
    state.update(held)
    if schema is None:
        return SimpleNamespace(inputs=SimpleNamespace(**state))
    return schema.ControllerSnapshot(inputs=schema.ControllerInputState(**state))


class Tracker:
    """Stands in for deviceio's ControllerTracker and its session: returns
    what the test put in ``left`` / ``right`` (None = controller inactive)."""

    def __init__(self):
        self.left = self.right = None
        self.updates, self.closed, self.fail = 0, False, None

    # the session's half
    def update(self):
        self.updates += 1
        if self.fail is not None:
            raise self.fail

    def close(self):
        self.closed = True

    # the tracker's half
    def get_left_controller(self, session):
        return self.left

    def get_right_controller(self, session):
        return self.right


@pytest.fixture()
def tracker(monkeypatch):
    """Replaces isaaccapture.deviceio with one whose tracker is ``tracker``."""
    tracker = Tracker()
    deviceio = types.ModuleType("isaaccapture.deviceio")
    deviceio.ControllerTracker = lambda: tracker
    deviceio.OpenXRSessionHandles = lambda *handles: handles
    deviceio.DeviceIOSession = SimpleNamespace(run=lambda trackers, handles: tracker)
    package = types.ModuleType("isaaccapture")
    package.deviceio = deviceio
    monkeypatch.setitem(sys.modules, "isaaccapture", package)
    monkeypatch.setitem(sys.modules, "isaaccapture.deviceio", deviceio)
    return tracker


SESSION = SimpleNamespace(get_oxr_handles=lambda: (1, 2, 3))

#: A rig with hand-held controllers.
HAND_HELD = dict(
    hold="left_squeeze", recenter="right_primary", lock_mode="left_primary"
)


def controller(stream, **bindings):
    """Controller input with HAND_HELD's bindings, changed by ``bindings``."""
    return ControllerActions(
        SESSION, BindingsConfig(**{**HAND_HELD, **bindings}), stream
    )


def frame(controller, tracker, reader, left=None, right=None):
    """One XR frame with these controller readings; the actions it posted."""
    tracker.left, tracker.right = left, right
    controller.update()
    return reader.poll()


@pytest.fixture()
def rig(tracker):
    """HAND_HELD's bindings on a fresh stream: (controller, tracker, reader)."""
    stream = ActionStream()
    return controller(stream), tracker, stream.reader()


HOLD = dict(squeeze_value=0.9)  # the left squeeze, past the threshold


# -- a press, while the hold input is held --------------------------------------


def test_recenter_fires_on_its_button_while_the_hold_is_held(rig):
    """Left squeeze + right primary."""
    assert (
        frame(*rig, left=snapshot(**HOLD), right=snapshot(primary_click=True))
        == RECENTER
    )


def test_a_second_action_fires_on_its_own_button_while_the_hold_is_held(rig):
    assert (
        frame(*rig, left=snapshot(primary_click=True, **HOLD), right=snapshot())
        == LOCK_MODE
    )


def test_a_held_button_fires_once_and_again_after_a_release(rig):
    pressed = dict(left=snapshot(**HOLD), right=snapshot(primary_click=True))
    released = dict(left=snapshot(**HOLD), right=snapshot())
    assert frame(*rig, **pressed) == RECENTER
    assert frame(*rig, **pressed) == []  # still down: not a new press
    assert frame(*rig, **pressed) == []
    assert frame(*rig, **released) == []
    assert frame(*rig, **pressed) == RECENTER


def test_a_press_without_the_hold_does_nothing(rig):
    assert frame(*rig, left=snapshot(), right=snapshot(primary_click=True)) == []
    assert frame(*rig, left=snapshot(primary_click=True), right=snapshot()) == []


def test_squeezing_after_the_button_is_already_down_does_nothing(rig):
    """The press has to happen while holding: a button that was down before
    the squeeze is not a new press."""
    assert frame(*rig, left=snapshot(), right=snapshot(primary_click=True)) == []
    assert frame(*rig, left=snapshot(**HOLD), right=snapshot(primary_click=True)) == []


@pytest.mark.parametrize(
    "squeeze, fires", [(0.0, False), (0.49, False), (0.51, True), (1.0, True)]
)
def test_the_hold_counts_past_fifty_percent(rig, squeeze, fires):
    """A firm but not full grip. At 0.7 a normal squeeze on a Pico 4 grip
    can read as not held."""
    got = frame(
        *rig, left=snapshot(squeeze_value=squeeze), right=snapshot(primary_click=True)
    )
    assert got == (RECENTER if fires else [])


def test_once_held_the_hold_stays_held_down_to_forty_percent(rig):
    """A squeeze resting near 0.5 must not flicker between held and not."""
    up = dict(right=snapshot())
    press = dict(right=snapshot(primary_click=True))
    assert frame(*rig, left=snapshot(squeeze_value=0.55), **up) == []
    assert (
        frame(*rig, left=snapshot(squeeze_value=0.45), **press) == RECENTER
    )  # eased off, still held
    assert frame(*rig, left=snapshot(squeeze_value=0.45), **up) == []
    assert frame(*rig, left=snapshot(squeeze_value=0.39), **press) == []  # let go
    assert frame(*rig, left=snapshot(squeeze_value=0.45), **up) == []
    assert (
        frame(*rig, left=snapshot(squeeze_value=0.45), **press) == []
    )  # 0.45 alone does not re-hold


def test_a_noisy_pull_of_an_analog_button_is_one_press(tracker):
    stream = ActionStream()
    rig = (
        controller(stream, recenter="right_trigger", lock_mode="none"),
        tracker,
        stream.reader(),
    )
    fired = []
    for pull in (
        0.52,
        0.49,
        0.51,
        0.48,
        0.53,
    ):  # one pull, wobbling around the threshold
        fired += frame(*rig, left=snapshot(**HOLD), right=snapshot(trigger_value=pull))
    assert fired == RECENTER
    assert (
        frame(*rig, left=snapshot(**HOLD), right=snapshot(trigger_value=0.3)) == []
    )  # released
    assert (
        frame(*rig, left=snapshot(**HOLD), right=snapshot(trigger_value=0.8))
        == RECENTER
    )


def test_a_controller_going_inactive_forgets_a_held_analog_input(rig):
    assert frame(*rig, left=snapshot(squeeze_value=0.9), right=snapshot()) == []
    assert frame(*rig, left=None, right=snapshot()) == []
    # Back at 0.45: below the press threshold, so not held (it was not "still held").
    assert (
        frame(
            *rig, left=snapshot(squeeze_value=0.45), right=snapshot(primary_click=True)
        )
        == []
    )


def test_two_actions_pressed_in_one_frame_both_fire(rig):
    got = frame(
        *rig,
        left=snapshot(primary_click=True, **HOLD),
        right=snapshot(primary_click=True),
    )
    assert sorted(e.action.value for e in got) == ["lock_mode", "recenter"]


def test_buttons_with_no_binding_do_nothing(rig):
    everything_else = dict(
        secondary_click=True, thumbstick_click=True, menu_click=True, trigger_value=1.0
    )
    assert (
        frame(
            *rig,
            left=snapshot(**HOLD, **everything_else),
            right=snapshot(**everything_else),
        )
        == []
    )


# -- the bindings table decides -------------------------------------------------


def reading(name, down=True):
    """(hand, snapshot) with exactly the controller input ``name`` down."""
    hand, field = CONTROLLER_INPUTS[name]
    return hand, {field: (1.0 if field.endswith("_value") else True)} if down else {}


@pytest.mark.parametrize("button", sorted(CONTROLLER_INPUTS))
def test_any_input_can_be_an_actions_button(tracker, button):
    hold = "right_squeeze" if button == "left_squeeze" else "left_squeeze"
    stream = ActionStream()
    rig = (
        controller(stream, hold=hold, recenter=button, lock_mode="none"),
        tracker,
        stream.reader(),
    )
    held = {"left": {}, "right": {}}
    hold_hand, hold_fields = reading(hold)
    held[hold_hand].update(hold_fields)
    assert (
        frame(*rig, left=snapshot(**held["left"]), right=snapshot(**held["right"]))
        == []
    )
    button_hand, button_fields = reading(button)
    held[button_hand].update(button_fields)
    assert (
        frame(*rig, left=snapshot(**held["left"]), right=snapshot(**held["right"]))
        == RECENTER
    )


@pytest.mark.parametrize("hold", sorted(CONTROLLER_INPUTS))
def test_any_input_can_be_the_hold(tracker, hold):
    button = "right_secondary" if hold == "right_primary" else "right_primary"
    stream = ActionStream()
    rig = (
        controller(stream, hold=hold, recenter=button, lock_mode="none"),
        tracker,
        stream.reader(),
    )
    pressed = {"left": {}, "right": {}}
    button_hand, button_fields = reading(button)
    pressed[button_hand].update(button_fields)
    assert (
        frame(
            *rig, left=snapshot(**pressed["left"]), right=snapshot(**pressed["right"])
        )
        == []
    )
    assert frame(*rig, left=snapshot(), right=snapshot()) == []  # released
    hold_hand, hold_fields = reading(hold)
    pressed[hold_hand].update(hold_fields)
    assert (
        frame(
            *rig, left=snapshot(**pressed["left"]), right=snapshot(**pressed["right"])
        )
        == RECENTER
    )


def test_an_unbound_action_never_fires(tracker):
    stream = ActionStream()
    rig = controller(stream, lock_mode="none"), tracker, stream.reader()
    assert (
        frame(*rig, left=snapshot(primary_click=True, **HOLD), right=snapshot()) == []
    )
    assert (
        frame(*rig, left=snapshot(**HOLD), right=snapshot(primary_click=True))
        == RECENTER
    )


EVERYTHING = dict(primary_click=True, secondary_click=True, thumbstick_click=True,
                  menu_click=True, squeeze_value=1.0, trigger_value=1.0)  # fmt: skip


def test_a_config_without_bindings_makes_every_button_do_nothing(tracker, caplog):
    """On a robot the controllers are worn for tracking and their buttons
    belong to the teleop stack. Whatever is pressed, televiz posts nothing
    and writes nothing to the log."""
    stream = ActionStream()
    unbound = ControllerActions(SESSION, BindingsConfig(), stream)
    rig = unbound, tracker, stream.reader()
    with caplog.at_level(
        logging.DEBUG, logger="isaaccapture.televiz.render.controller_actions"
    ):
        caplog.clear()
        for _ in range(3):
            assert (
                frame(*rig, left=snapshot(**EVERYTHING), right=snapshot(**EVERYTHING))
                == []
            )
            assert frame(*rig, left=snapshot(), right=snapshot()) == []
    assert [r.message for r in caplog.records] == [
        "controller input: first controller data (left=True right=True)"
    ]


def test_only_an_action_that_fires_is_logged_at_info(rig, caplog):
    with caplog.at_level(
        logging.INFO, logger="isaaccapture.televiz.render.controller_actions"
    ):
        frame(*rig, left=snapshot(), right=snapshot())  # the first-data line
        caplog.clear()
        frame(
            *rig, left=snapshot(), right=snapshot(primary_click=True)
        )  # no hold: nothing fires
        frame(*rig, left=snapshot(), right=snapshot())
        frame(*rig, left=snapshot(squeeze_value=0.51), right=snapshot())  # hold alone
        frame(*rig, left=snapshot(squeeze_value=0.39), right=snapshot())
        assert caplog.records == []
        frame(*rig, left=snapshot(**HOLD), right=snapshot(primary_click=True))
    assert [r.message for r in caplog.records] == [
        "controller input: right_primary pressed while holding left_squeeze = recenter"
    ]


@pytest.mark.parametrize("setup", SETUPS, ids=SETUP_IDS)
def test_the_app_gives_the_controller_the_configs_bindings(tracker, monkeypatch, setup):
    """Built the way the app builds it, on a session that has controllers."""
    built = []
    real = controller_actions.ControllerActions

    def spy(session, bindings, **options):
        built.append(bindings)
        assert options == {"deadzone": shipped.controls.deadzone}
        return real(session, bindings, **options)

    monkeypatch.setattr(controller_actions, "ControllerActions", spy)
    session = stand_in_session()
    session.get_oxr_handles = lambda: (1, 2, 3)
    shipped = AppConfig.load(setup.path)
    pipeline = televiz.build_pipeline(shipped, session=session)
    # A config that binds nothing opens no controller: nothing is synced.
    assert built == ([shipped.bindings] if shipped.bindings.any_bound else [])
    if not built:
        (display,) = [s for s in pipeline.stages if hasattr(s, "_viewpoint")]
        assert display._viewpoint._controller is None

    rebound = BindingsConfig(hold="right_squeeze", recenter="left_secondary")
    config = dataclasses.replace(shipped, bindings=rebound)
    pipeline = televiz.build_pipeline(config, session=session)
    assert built[-1:] == [rebound]
    # ... and the stage that draws the views reads that controller each frame.
    (display,) = [stage for stage in pipeline.stages if hasattr(stage, "_viewpoint")]
    assert isinstance(display._viewpoint._controller, real)


# -- controllers that are absent, or misbehave ----------------------------------


def test_inactive_controllers_do_nothing(rig):
    assert frame(*rig, left=None, right=None) == []
    assert (
        frame(*rig, left=snapshot(**HOLD), right=None) == []
    )  # the button's hand is off
    assert (
        frame(*rig, left=None, right=snapshot(primary_click=True)) == []
    )  # the hold's hand is off


def test_a_controller_that_comes_back_with_its_button_down_counts_as_a_press(rig):
    """There is no memory of what the button did while away."""
    assert frame(*rig, left=snapshot(**HOLD), right=None) == []
    assert (
        frame(*rig, left=snapshot(**HOLD), right=snapshot(primary_click=True))
        == RECENTER
    )


def test_a_tracker_error_is_reported_once_and_input_resumes(rig, caplog):
    _, tracker, _ = rig
    tracker.fail = RuntimeError("runtime went away")
    with caplog.at_level(logging.ERROR):
        assert (
            frame(*rig, left=snapshot(**HOLD), right=snapshot(primary_click=True)) == []
        )
        assert (
            frame(*rig, left=snapshot(**HOLD), right=snapshot(primary_click=True)) == []
        )
    assert [r.message for r in caplog.records].count(
        "controller input: update failed (disabled until fixed)"
    ) == 1
    tracker.fail = None
    assert (
        frame(*rig, left=snapshot(**HOLD), right=snapshot(primary_click=True))
        == RECENTER
    )


def test_a_button_held_through_a_tracker_error_does_not_fire_again(rig):
    """Nothing was read during the error, so the button never went up."""
    _, tracker, _ = rig
    held = dict(left=snapshot(**HOLD), right=snapshot(primary_click=True))
    assert frame(*rig, **held) == RECENTER
    tracker.fail = RuntimeError("runtime went away")
    assert frame(*rig, **held) == []
    tracker.fail = None
    assert frame(*rig, **held) == []
    # Released and pressed again, it fires again.
    assert frame(*rig, left=snapshot(**HOLD), right=snapshot()) == []
    assert frame(*rig, **held) == RECENTER


def test_a_reading_of_an_unknown_shape_is_reported_not_read_as_nothing(rig, caplog):
    """The binding returns the snapshot itself. A reading without
    ``inputs`` must show up in the log: read as "no buttons" it would
    switch every action off without a word."""
    old_wrapper = SimpleNamespace(
        data=SimpleNamespace(inputs=snapshot(primary_click=True).inputs)
    )
    with caplog.at_level(logging.ERROR):
        assert frame(*rig, left=snapshot(**HOLD), right=old_wrapper) == []
    assert "controller input: update failed" in caplog.text


@pytest.mark.skipif(schema is None, reason="needs isaaccapture")
def test_the_snapshot_has_every_field_a_binding_can_name():
    inputs = ControllerActions._inputs(snapshot())
    for _hand, field in CONTROLLER_INPUTS.values():
        assert hasattr(inputs, field), field
    assert not hasattr(snapshot(), "data")  # the snapshot is not wrapped


# -- lifetime -------------------------------------------------------------------


def test_each_frame_syncs_the_session_once_and_close_releases_it(rig):
    controller, tracker, _ = rig
    frame(*rig)
    frame(*rig)
    assert tracker.updates == 2
    controller.close()
    assert tracker.closed


def test_a_failing_close_does_not_raise(rig):
    controller, tracker, _ = rig
    tracker.close = lambda: (_ for _ in ()).throw(RuntimeError("already gone"))
    controller.close()


def test_without_deviceio_the_app_asks_for_no_extensions(monkeypatch):
    monkeypatch.setitem(sys.modules, "isaaccapture", None)  # makes the import fail
    monkeypatch.setitem(sys.modules, "isaaccapture.deviceio", None)
    assert controller_actions.required_extensions_for_controllers() == []


# -- no hold, and the sticks ---------------------------------------------------


def test_without_a_hold_a_press_fires_on_its_own(tracker):
    stream = ActionStream()
    rig = controller(stream, hold="none"), tracker, stream.reader()
    assert frame(*rig, left=snapshot(), right=snapshot(primary_click=True)) == RECENTER
    assert frame(*rig, left=snapshot(primary_click=True), right=snapshot()) == LOCK_MODE


def sticks(tracker, **bindings):
    """Controller input whose sticks set the axes: (controller, axes)."""
    axes = AxisValues(clock=lambda: 0.0)  # read the moment it is set
    table = BindingsConfig(
        **{
            "size": "left_thumbstick_x",
            "height": "left_thumbstick_y",
            "stereo_gap": "right_thumbstick_x",
            **bindings,
        }
    )
    return ControllerActions(SESSION, table, ActionStream(), axes, deadzone=0.2), axes


def read(control, tracker, left=None, right=None):
    tracker.left, tracker.right = left, right
    control.update()


def test_a_stick_sets_its_axis_from_the_edge_of_the_deadzone(tracker):
    control, axes = sticks(tracker)
    read(control, tracker, snapshot(thumbstick_x=0.1, thumbstick_y=-0.6), snapshot())
    assert axes.get(Axis.SIZE) == 0.0  # at rest inside the deadzone
    assert axes.get(Axis.HEIGHT) == pytest.approx(-0.5)  # (0.6 - 0.2) / 0.8
    read(control, tracker, snapshot(thumbstick_x=1.0), snapshot(thumbstick_x=-1.0))
    assert (axes.get(Axis.SIZE), axes.get(Axis.STEREO_GAP)) == (1.0, -1.0)
    assert axes.get(Axis.HEIGHT) == 0.0  # let go


def test_a_stick_whose_controller_is_asleep_is_at_rest(tracker):
    control, axes = sticks(tracker)
    read(control, tracker, snapshot(thumbstick_x=1.0), snapshot())
    read(control, tracker, None, snapshot())
    assert axes.get(Axis.SIZE) == 0.0


def test_with_a_hold_a_stick_moves_its_axis_only_while_it_is_held(tracker):
    control, axes = sticks(tracker, hold="right_squeeze")
    read(control, tracker, snapshot(thumbstick_x=1.0), snapshot())
    assert axes.get(Axis.SIZE) == 0.0
    read(control, tracker, snapshot(thumbstick_x=1.0), snapshot(squeeze_value=0.9))
    assert axes.get(Axis.SIZE) == 1.0


def test_an_unbound_axis_is_left_alone(tracker):
    control, axes = sticks(tracker, size="none")
    axes.set(Axis.SIZE, 0.7)  # another input path's
    read(control, tracker, snapshot(thumbstick_x=1.0), snapshot())
    assert axes.get(Axis.SIZE) == 0.7


def test_a_failed_read_puts_the_sticks_at_rest(tracker):
    control, axes = sticks(tracker)
    read(control, tracker, snapshot(thumbstick_x=1.0), snapshot())
    tracker.fail = RuntimeError("xrSyncActions failed")
    control.update()
    assert axes.get(Axis.SIZE) == 0.0
