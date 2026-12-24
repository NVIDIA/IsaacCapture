# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the gripper view shows for what its inputs report."""

import json
import math
import os
import pty
import termios
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import gripper_support as given
from isaaccapture import oxr
from isaaccapture.deviceio_trackers import EvdevKeyCode
from isaaccapture.teleop_session_manager import TeleopSession
from isaaccapture_examples.teleop_viz.gripper_state import DEFAULT_WORKSPACE, Box
from isaaccapture_examples.teleop_viz.inputs import terminal_keys
from isaaccapture_examples.teleop_viz.inputs.terminal_keys import TerminalKeySource
from isaaccapture_examples.teleop_viz.pipelines.gripper import GripperView
from isaaccapture_examples.teleop_viz.scene.gripper import FINGER_LENGTH, OPEN_WIDTH
from isaaccapture_examples.teleop_viz.session import build_config

HOME = DEFAULT_WORKSPACE.center
GRIP = (0.2, 1.0, -0.3)
# Rates the retargeters command at full deflection, from their default configs.
LINEAR_RATE = 0.4  # metres per second
ANGULAR_RATE = 0.8  # radians per second
# OpenXR directions of the robot base frame the retargeters command in.
FORWARD, LEFT, UP = (
    np.float64([0, 0, -1]),
    np.float64([-1, 0, 0]),
    np.float64([0, 1, 0]),
)


def view(*inputs: str, **options) -> GripperView:
    return GripperView(inputs=inputs or ("controller",), plugins=[], **options)


def named(items) -> dict:
    return {item.name: item for item in items}


def target(frame) -> dict:
    return frame.status["target"]


def same_rotation(actual_xyzw, expected_xyzw, atol=1e-6) -> None:
    np.testing.assert_allclose(
        Rotation.from_quat(actual_xyzw).as_matrix(),
        Rotation.from_quat(expected_xyzw).as_matrix(),
        atol=atol,
    )


def wire(frame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The palm bar and the two fingers of the drawn gripper, each (2, 3)."""
    return tuple(named(frame.scene.segments)["gripper/wire"].segments)


def test_controller_puts_the_gripper_at_its_grip_pose():
    orientation = given.quat("y", 90)
    frame = given.step(
        view(), deviceio_controller_right=given.controller(GRIP, orientation)
    )

    (axes,) = frame.scene.frames
    assert axes.name == "gripper"
    np.testing.assert_allclose(axes.position, GRIP, atol=1e-6)
    same_rotation(axes.orientation_xyzw, orientation)
    assert frame.status["mode"] == "controller"
    assert frame.status["modes"] == ["controller"]
    assert frame.status["input_active"] is True
    np.testing.assert_allclose(target(frame)["position"], GRIP, atol=1e-4)
    same_rotation(target(frame)["orientation_xyzw"], orientation, atol=1e-3)
    assert target(frame)["opening"] == 1.0

    # Turned 90 degrees about +Y, the gripper's X is world -Z and its fingers,
    # along its -Z, point to world -X.
    palm, finger_a, finger_b = wire(frame)
    half = OPEN_WIDTH / 2
    np.testing.assert_allclose(
        palm, [np.add(GRIP, (0, 0, half)), np.add(GRIP, (0, 0, -half))], atol=1e-6
    )
    np.testing.assert_allclose(finger_a[0], np.add(GRIP, (0, 0, half)), atol=1e-6)
    np.testing.assert_allclose(finger_b[0], np.add(GRIP, (0, 0, -half)), atol=1e-6)
    for finger in (finger_a, finger_b):
        np.testing.assert_allclose(
            finger[1] - finger[0], [-FINGER_LENGTH, 0, 0], atol=1e-6
        )


def test_trigger_closes_the_gripper():
    shown = view()
    released = given.step(
        shown, deviceio_controller_right=given.controller(GRIP, trigger=0.4)
    )
    pulled = given.step(
        shown, deviceio_controller_right=given.controller(GRIP, trigger=0.9)
    )

    assert target(released)["opening"] == 1.0
    assert target(pulled)["opening"] == 0.0
    _palm, finger_a, finger_b = wire(released)
    np.testing.assert_allclose(finger_b[0] - finger_a[0], [OPEN_WIDTH, 0, 0], atol=1e-6)
    _palm, finger_a, finger_b = wire(pulled)
    np.testing.assert_allclose(finger_a, finger_b, atol=1e-6)
    np.testing.assert_allclose(finger_a[0], GRIP, atol=1e-6)


def test_controller_is_drawn_next_to_the_gripper():
    frame = given.step(
        view(), deviceio_controller_right=given.controller(GRIP, trigger=0.25)
    )

    np.testing.assert_allclose(
        named(frame.scene.points)["controller_right/grip"].positions, [GRIP], atol=1e-6
    )
    assert any("trigger 0.25" in label for label in frame.scene.labels)


def test_labels_name_the_input_the_position_and_the_opening():
    frame = given.step(
        view(), deviceio_controller_right=given.controller(GRIP, trigger=0.9)
    )

    text = "\n".join(frame.scene.labels)
    assert "input: controller" in text
    assert "+0.200 +1.000 -0.300" in text
    assert "opening: 0.00" in text


def test_side_picks_the_controller():
    frame = given.step(
        view(side="left"),
        deviceio_controller_left=given.controller((-0.2, 1.1, -0.3)),
        deviceio_controller_right=given.controller(GRIP),
    )

    np.testing.assert_allclose(frame.scene.frames[0].position, (-0.2, 1.1, -0.3))
    assert "controller_left/grip" in named(frame.scene.points)


@pytest.mark.parametrize(
    "payloads",
    [{}, {"deviceio_controller_right": given.controller(GRIP, grip_valid=False)}],
    ids=["absent", "untracked"],
)
def test_gripper_waits_at_home_for_its_input(payloads):
    frame = given.step(view(), **payloads)

    np.testing.assert_allclose(frame.scene.frames[0].position, HOME)
    assert frame.status["input_active"] is False
    assert "input: controller (no data)" in frame.scene.labels
    assert frame.scene.points == ()


def test_gripper_stays_where_the_input_left_it():
    shown = view()
    given.step(shown, deviceio_controller_right=given.controller(GRIP, trigger=0.9))

    frame = given.step(shown)

    np.testing.assert_allclose(frame.scene.frames[0].position, GRIP, atol=1e-6)
    assert target(frame)["opening"] == 0.0
    assert frame.status["input_active"] is False


def test_hand_puts_the_gripper_at_the_wrist_and_a_pinch_closes_it():
    shown = view("hand")
    wrist, orientation = (0.1, 1.2, -0.4), given.quat("z", 45)

    spread = given.step(
        shown, deviceio_hand_right=given.hand(wrist, orientation, pinch=0.10)
    )
    pinched = given.step(
        shown, deviceio_hand_right=given.hand(wrist, orientation, pinch=0.01)
    )

    np.testing.assert_allclose(spread.scene.frames[0].position, wrist, atol=1e-6)
    same_rotation(spread.scene.frames[0].orientation_xyzw, orientation)
    assert spread.status["mode"] == "hand"
    assert target(spread)["opening"] == 1.0
    assert target(pinched)["opening"] == 0.0
    assert "hand_right/joints" in named(pinched.scene.points)


def test_hand_without_a_valid_wrist_does_not_move_the_gripper():
    frame = given.step(
        view("hand"),
        deviceio_hand_right=given.hand((0.1, 1.2, -0.4), wrist_valid=False),
    )

    np.testing.assert_allclose(frame.scene.frames[0].position, HOME)
    assert frame.status["input_active"] is False


@pytest.mark.parametrize("name", ["vive-tracker", "controller-se3"])
def test_se3_tracker_puts_the_gripper_at_its_pose(name):
    shown = view(name)
    orientation = given.quat("x", 30)

    frame = given.step(shown, deviceio_se3=given.se3((0.3, 0.8, -0.6), orientation))

    np.testing.assert_allclose(frame.scene.frames[0].position, (0.3, 0.8, -0.6))
    same_rotation(frame.scene.frames[0].orientation_xyzw, orientation)
    assert frame.status["input_active"] is True
    assert target(frame)["opening"] == 1.0

    for lost in (given.se3((9, 9, 9), valid=False), None):
        frame = given.step(shown, deviceio_se3=lost)
        np.testing.assert_allclose(frame.scene.frames[0].position, (0.3, 0.8, -0.6))
        assert frame.status["input_active"] is False


def test_vive_tracker_is_labelled_with_its_frame():
    frame = given.step(view("vive-tracker"), deviceio_se3=given.se3((0.3, 0.8, -0.6)))

    assert any("VIVEHub frame" in label for label in frame.scene.labels)


def test_se3_tracker_keeps_the_opening_it_found():
    shown = view("controller", "controller-se3")
    given.step(shown, deviceio_controller_right=given.controller(GRIP, trigger=0.9))

    shown.switch("controller-se3")
    frame = given.step(shown, deviceio_se3=given.se3((0.3, 0.8, -0.6)))

    assert frame.status["mode"] == "controller-se3"
    assert target(frame)["opening"] == 0.0


def test_gamepad_moves_turns_and_grips():
    shown = view("gamepad")

    # Left stick up is forward; half a second of it.
    frame = given.step(
        shown, 0.5, deviceio_gamepad=given.gamepad(thumbstick_left_y=1.0)
    )
    np.testing.assert_allclose(
        frame.scene.frames[0].position, HOME + 0.5 * LINEAR_RATE * FORWARD, atol=1e-6
    )
    # Left stick right moves the target to the operator's right, +X.
    shown = view("gamepad")
    frame = given.step(
        shown, 0.5, deviceio_gamepad=given.gamepad(thumbstick_left_x=1.0)
    )
    np.testing.assert_allclose(
        frame.scene.frames[0].position,
        HOME + 0.5 * LINEAR_RATE * np.array([1.0, 0.0, 0.0]),
        atol=1e-6,
    )
    # Right stick right turns the target to the right: clockwise seen from above.
    shown = view("gamepad")
    frame = given.step(
        shown, 0.5, deviceio_gamepad=given.gamepad(thumbstick_right_x=1.0)
    )
    same_rotation(
        frame.scene.frames[0].orientation_xyzw,
        Rotation.from_rotvec(-0.5 * ANGULAR_RATE * UP).as_quat(),
    )
    assert target(frame)["opening"] == 1.0

    # The west button toggles on each press, not while held.
    openings = [
        target(given.step(shown, deviceio_gamepad=given.gamepad(west_click=held)))[
            "opening"
        ]
        for held in (True, True, False, True)
    ]
    assert openings == [0.0, 0.0, 0.0, 1.0]


def test_gamepad_that_is_not_plugged_in_leaves_the_gripper_alone():
    frame = given.step(view("gamepad"), 0.5)

    np.testing.assert_allclose(frame.scene.frames[0].position, HOME)
    assert frame.status["input_active"] is False


def test_spacemouse_moves_turns_and_grips():
    shown = view("spacemouse")

    # The cap pushed along its y, x and z: forward, left and down.
    for translation, direction in (
        ((0, 1, 0), FORWARD),
        ((1, 0, 0), LEFT),
        ((0, 0, 1), -UP),
    ):
        before = shown.step(given.run_pipeline(shown), 0.0).scene.frames[0].position
        frame = given.step(
            shown, 0.25, deviceio_spacemouse=given.spacemouse(translation)
        )
        np.testing.assert_allclose(
            frame.scene.frames[0].position - before,
            0.25 * LINEAR_RATE * direction,
            atol=1e-6,
        )
    assert frame.status["input_active"] is True

    # Twisting about its z turns the gripper about down.
    frame = given.step(
        shown, 0.5, deviceio_spacemouse=given.spacemouse(rotation=(0, 0, 1))
    )
    same_rotation(
        frame.scene.frames[0].orientation_xyzw,
        Rotation.from_rotvec(0.5 * ANGULAR_RATE * -UP).as_quat(),
    )

    openings = [
        target(
            given.step(shown, deviceio_spacemouse=given.spacemouse(buttons=buttons))
        )["opening"]
        for buttons in ((1,), (1,), (), (1,))
    ]
    assert openings == [0.0, 0.0, 0.0, 1.0]


def test_incremental_input_stops_at_the_workspace_box():
    box = Box(low=(-0.5, 0.5, -0.5), high=(0.5, 1.5, -0.3))
    shown = view("gamepad", workspace=box)

    # Forward at 0.4 m/s for two seconds from the centre, 0.1 m from the face.
    for _ in range(4):
        frame = given.step(
            shown, 0.5, deviceio_gamepad=given.gamepad(thumbstick_left_y=1.0)
        )

    np.testing.assert_allclose(frame.scene.frames[0].position, (0.0, 1.0, -0.5))


def test_workspace_is_drawn_as_the_edges_of_its_box():
    box = Box(low=(-0.5, 0.5, -0.9), high=(0.5, 1.5, -0.3))
    frame = given.step(view(workspace=box))

    edges = named(frame.scene.segments)["workspace"].segments
    assert edges.shape == (12, 2, 3)
    corners = {tuple(point) for point in edges.reshape(-1, 3).tolist()}
    assert corners == {
        (x, y, z)
        for x in (-0.5, 0.5)
        for y in (0.5, 1.5)
        for z in (np.float32(-0.9).item(), np.float32(-0.3).item())
    }
    # Every edge runs along one axis.
    assert (np.count_nonzero(edges[:, 1] - edges[:, 0], axis=1) == 1).all()


def test_status_is_json():
    frame = given.step(view(), deviceio_controller_right=given.controller(GRIP))

    assert json.loads(json.dumps(frame.status)) == frame.status


# --- switching input ---------------------------------------------------------


def test_switch_hands_the_gripper_over_where_it_is():
    shown = view("controller", "gamepad")
    given.step(shown, deviceio_controller_right=given.controller(GRIP))

    shown.switch("gamepad")
    frame = given.step(shown, 0.5, deviceio_controller_right=given.controller(GRIP))

    assert frame.status["mode"] == "gamepad"
    assert frame.status["modes"] == ["controller", "gamepad"]
    np.testing.assert_allclose(frame.scene.frames[0].position, GRIP, atol=1e-6)
    assert frame.scene.points == (), "the controller no longer drives, so is not drawn"

    frame = given.step(
        shown, 0.5, deviceio_gamepad=given.gamepad(thumbstick_left_y=1.0)
    )
    np.testing.assert_allclose(
        frame.scene.frames[0].position,
        np.float64(GRIP) + 0.5 * LINEAR_RATE * FORWARD,
        atol=1e-6,
    )


def test_switch_back_to_the_controller_does_not_jump():
    shown = view("controller", "gamepad")
    given.step(shown, deviceio_controller_right=given.controller(GRIP))
    shown.switch("gamepad")
    given.step(shown, 0.5, deviceio_gamepad=given.gamepad(thumbstick_left_y=1.0))
    moved = np.float64(GRIP) + 0.5 * LINEAR_RATE * FORWARD

    # The controller is somewhere else by now.
    elsewhere = np.float64([-0.3, 1.4, -0.1])
    shown.switch("controller")
    frame = given.step(shown, deviceio_controller_right=given.controller(elsewhere))

    assert frame.status["mode"] == "controller"
    np.testing.assert_allclose(frame.scene.frames[0].position, moved, atol=1e-6)

    # From there the gripper moves as the controller does.
    frame = given.step(
        shown,
        deviceio_controller_right=given.controller(elsewhere + [0.0, 0.05, 0.0]),
    )
    np.testing.assert_allclose(
        frame.scene.frames[0].position, moved + [0.0, 0.05, 0.0], atol=1e-6
    )


def test_switch_to_an_input_that_is_not_listed_is_rejected():
    shown = view("controller", "gamepad")

    with pytest.raises(ValueError, match=r"no input 'keyboard'.*controller, gamepad"):
        shown.switch("keyboard")


class Dropdown:
    """Stands in for a viser dropdown, which runs its callbacks on every change
    of value, whoever makes it."""

    def __init__(self, label, options, initial_value) -> None:
        self.label, self.options, self._value = label, options, initial_value
        self._callbacks = []

    def on_update(self, callback):
        self._callbacks.append(callback)
        return callback

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, value) -> None:
        self._value = value
        for callback in self._callbacks:
            callback(SimpleNamespace(target=self))


def gui_server() -> SimpleNamespace:
    server = SimpleNamespace(dropdowns=[])

    def add_dropdown(label, options, initial_value=None):
        server.dropdowns.append(Dropdown(label, options, initial_value))
        return server.dropdowns[-1]

    server.gui = SimpleNamespace(add_dropdown=add_dropdown)
    return server


def test_gui_control_switches_the_input():
    shown, server = view("controller", "gamepad"), gui_server()
    shown.setup_gui(server)

    (dropdown,) = server.dropdowns
    assert dropdown.options == ["controller", "gamepad"]
    assert dropdown.value == "controller"

    dropdown.value = "gamepad"  # the user picks it in the browser
    assert given.step(shown).status["mode"] == "gamepad"
    assert given.step(shown).status["mode"] == "gamepad"


def test_single_input_has_no_gui_control():
    server = gui_server()

    view("controller").setup_gui(server)

    assert server.dropdowns == []


# --- keyboard: scripted keys through a live session ---------------------------


@pytest.fixture
def no_headset(monkeypatch):
    """A live session with no OpenXR runtime behind it."""
    monkeypatch.setattr(oxr, "OpenXRSession", given.PlaceholderOpenXRSession)


def test_keys_move_and_turn_the_gripper_and_k_grips(no_headset):
    keys = given.FakeKeys()
    shown = view("keyboard", keys=keys)

    with shown, TeleopSession(build_config(shown)) as session:
        # Whatever starts with the session may still be asking on the terminal.
        assert not keys.opened

        def frame(dt: float = 0.0):
            return shown.step(session.step(), dt)

        frame()
        assert keys.opened
        assert frame().status["input_active"] is True
        position = HOME
        # W forward, A left, Q up: each held for half a second, then released.
        for key, direction in (("KeyW", FORWARD), ("KeyA", LEFT), ("KeyQ", UP)):
            keys.press(key)
            shown_frame = frame(0.5)
            position = position + 0.5 * LINEAR_RATE * direction
            np.testing.assert_allclose(
                shown_frame.scene.frames[0].position, position, atol=1e-6
            )
            keys.release(key)
        np.testing.assert_allclose(frame(0.5).scene.frames[0].position, position)

        # S, D and E go back the way W, A and Q came.
        for key in ("KeyS", "KeyD", "KeyE"):
            keys.press(key)
            frame(0.5)
            keys.release(key)
        np.testing.assert_allclose(frame().scene.frames[0].position, HOME, atol=1e-6)

        # C is +yaw: a turn about up.
        keys.press("KeyC")
        turned = frame(0.5)
        keys.release("KeyC")
        same_rotation(
            turned.scene.frames[0].orientation_xyzw,
            Rotation.from_rotvec(0.5 * ANGULAR_RATE * UP).as_quat(),
        )

        assert target(frame())["opening"] == 1.0
        keys.tap("KeyK")
        assert target(frame())["opening"] == 0.0
        assert target(frame())["opening"] == 0.0
        keys.tap("KeyK")
        assert target(frame())["opening"] == 1.0
        assert keys.polls > 0

    assert not keys.opened
    assert keys.listener_count == 0


def test_tab_switches_to_the_next_input():
    shown, server = view("keyboard", "gamepad"), gui_server()
    shown.setup_gui(server)
    tab = given.keyboard(pressed=[EvdevKeyCode.Tab])

    def mode(keys) -> str:
        return given.step(shown, deviceio_keyboard=keys).status["mode"]

    assert mode(given.keyboard()) == "keyboard"
    assert mode(tab) == "gamepad"
    assert server.dropdowns[0].value == "gamepad"
    assert mode(given.keyboard()) == "gamepad"
    assert mode(tab) == "keyboard"
    assert server.dropdowns[0].value == "keyboard"


def test_keys_typed_into_a_plain_terminal_move_the_gripper(no_headset, monkeypatch):
    # A pseudo-terminal answers no query, as a terminal without the kitty
    # protocol does not.
    master, slave = pty.openpty()
    before = termios.tcgetattr(slave)
    shown = view("keyboard", keys=TerminalKeySource(fd=slave))

    with shown, TeleopSession(build_config(shown)) as session:

        def frame(dt: float = 0.0):
            return shown.step(session.step(), dt)

        frame()
        clock = [0.0]
        monkeypatch.setattr(terminal_keys.time, "monotonic", lambda: clock[0])
        os.write(master, b"w")
        frame()  # reads the key; the session sees it held from the next frame on
        moved = frame(0.5)
        np.testing.assert_allclose(
            moved.scene.frames[0].position,
            HOME + 0.5 * LINEAR_RATE * FORWARD,
            atol=1e-6,
        )

        clock[0] = 1.0  # no repeat arrived: the key was let go
        frame()
        np.testing.assert_allclose(
            frame(0.5).scene.frames[0].position, moved.scene.frames[0].position
        )

        os.write(master, b"k")
        frame()
        assert target(frame())["opening"] == 0.0

    assert termios.tcgetattr(slave) == before
    os.close(master)
    os.close(slave)


def test_keyboard_with_no_key_surface_is_inactive(no_headset):
    shown = view("keyboard")

    with shown, TeleopSession(build_config(shown)) as session:
        frame = shown.step(session.step(), 0.5)

    assert frame.status["input_active"] is False
    np.testing.assert_allclose(frame.scene.frames[0].position, HOME)


def test_rates_are_the_retargeters_defaults():
    from isaaccapture.retargeters import (
        GamepadToSe3RelRetargeterConfig,
        KeyboardToSe3RelRetargeterConfig,
        SpaceMouseToSe3RelRetargeterConfig,
    )

    for config in (
        KeyboardToSe3RelRetargeterConfig(),
        GamepadToSe3RelRetargeterConfig(),
        SpaceMouseToSe3RelRetargeterConfig(),
    ):
        assert math.isclose(config.pos_sensitivity, LINEAR_RATE)
        assert math.isclose(config.rot_sensitivity, ANGULAR_RATE)


def test_entering_the_view_again_starts_from_the_first_state():
    shown = view("gamepad", "controller")
    with shown:
        given.step(shown, 0.5, deviceio_gamepad=given.gamepad(thumbstick_left_y=1.0))
        shown.switch("controller")
        moved = given.step(shown, deviceio_gamepad=given.gamepad())
    assert moved.status["mode"] == "controller"

    with shown:
        frame = given.step(shown, deviceio_gamepad=given.gamepad())

    assert frame.status["mode"] == "gamepad"
    np.testing.assert_allclose(frame.scene.frames[0].position, HOME, atol=1e-6)
