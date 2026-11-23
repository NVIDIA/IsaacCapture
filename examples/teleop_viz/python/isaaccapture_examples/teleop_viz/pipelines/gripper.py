# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``--view gripper``: one gripper target, placed by the inputs ``--input`` lists.

An absolute input (controller, hand, SE3 tracker) puts the target where the
device is. An incremental one (keyboard, SpaceMouse, gamepad) moves it at the
rate its retargeter commands. The run starts on the first input listed and
switches between them without moving the target.
"""

import argparse
import contextlib
import logging
import queue
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from isaaccapture.deviceio_trackers import EvdevKeyCode
from isaaccapture.retargeters import (
    GamepadGripperRetargeter,
    GamepadToSe3RelRetargeter,
    GamepadToSe3RelRetargeterConfig,
    GripperRetargeter,
    GripperRetargeterConfig,
    KeyboardGripperRetargeter,
    KeyboardToSe3RelRetargeter,
    KeyboardToSe3RelRetargeterConfig,
    Se3AbsRetargeter,
    Se3RetargeterConfig,
    SpaceMouseGripperRetargeter,
    SpaceMouseToSe3RelRetargeter,
    SpaceMouseToSe3RelRetargeterConfig,
)
from isaaccapture.retargeting_engine.deviceio_source_nodes import (
    ControllersSource,
    GamepadSource,
    HandsSource,
    KeyboardSource,
    SpaceMouseSource,
)
from isaaccapture.retargeting_engine.interface import OutputCombiner
from isaaccapture.retargeting_engine.interface.retargeter_core_types import (
    OutputSelector,
    RetargeterIO,
)
from isaaccapture.retargeting_engine.tensor_types.indices import (
    ControllerInputIndex,
    HandInputIndex,
    HandJointIndex,
)
from isaaccapture.teleop_session_manager import PluginConfig

from ..gripper_state import DEFAULT_WORKSPACE, HEADSET_WORKSPACE, Box, GripperState
from ..inputs.gripper import DEFAULT_SE3_COLLECTION, GRIPPER_INPUTS
from ..inputs.plugins import InputSpec, plugin_configs, plugin_search_paths
from ..inputs.se3_tracker import Se3TrackerSource
from ..inputs.terminal_keys import PolledKeySource, TerminalKeySource
from ..scene import Color, Frame, Scene, merge
from ..scene.gripper import box_wireframe, gripper_wireframe
from ..view import View, ViewFrame
from . import hand as hand_view

logger = logging.getLogger("isaaccapture.examples.teleop_viz.pipelines.gripper")

INPUTS = GRIPPER_INPUTS
# --input takes a comma-separated list for this view; the first one starts.
SEVERAL_INPUTS = True

_SE3_TRACKER_INPUTS = ("vive-tracker", "controller-se3")
_SWITCH_KEY = EvdevKeyCode.Tab  # no keyboard retargeter binds it

_CLOSED_COLOR = (0.95, 0.3, 0.25)
_OPEN_COLOR = (0.3, 0.85, 0.4)
_WORKSPACE_COLOR = (0.45, 0.45, 0.45)

# ee_delta is a command in a robot base frame: X forward, Y left, Z up. In the
# viewer's OpenXR axes forward is -Z, left is -X and up is +Y.
_BASE_TO_OPENXR = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
_SAME = np.ones(6)
# The gamepad retargeter sends stick-right as +Y and as +yaw, where the keyboard
# retargeter sends its left keys. Flipped here, so right on the stick is right
# on the screen.
_GAMEPAD_SIGNS = np.array([1.0, -1.0, 1.0, 1.0, 1.0, -1.0])


@dataclass(frozen=True)
class _Reading:
    """What one input says this frame. None: it has nothing to say about that."""

    active: bool
    pose: np.ndarray | None = None  # absolute: [x, y, z, qx, qy, qz, qw]
    delta: np.ndarray | None = None  # incremental: ee_delta in the base frame
    command: float | None = None  # gripper command, -1 closed .. +1 open
    device: Scene = field(default_factory=Scene)  # the device itself, for context


@dataclass(frozen=True)
class _Driver:
    """One input wired into the pipeline."""

    outputs: dict[str, OutputSelector]  # what it adds to the pipeline's outputs
    read: Callable[[RetargeterIO], _Reading]
    keyboard: KeyboardSource | None = None  # the source that needs a key surface


def _draw_side(side: str):
    return next(drawn for drawn in hand_view.SIDES if drawn.name == side)


def _follow_device(input_device: str) -> Se3RetargeterConfig:
    """ee_pose is the device's own pose: no offset, no levelling, the wrist."""
    return Se3RetargeterConfig(
        input_device=input_device,
        zero_out_xy_rotation=False,
        use_wrist_rotation=True,
        use_wrist_position=True,
        target_offset_roll=0.0,
    )


def _tracked_device(
    name: str,
    side: str,
    device: OutputSelector,
    tracked: Callable[[Any], bool],
    draw: Callable[[Any], Scene],
) -> _Driver:
    """A controller or a hand: ``tracked`` says whether a present one has a pose."""
    key = device.output_name
    pose = Se3AbsRetargeter(_follow_device(key), name=f"{name}_pose")
    grip = GripperRetargeter(GripperRetargeterConfig(hand_side=side), f"{name}_grip")

    def read(result: RetargeterIO) -> _Reading:
        group = result[f"{name}/device"]
        scene = draw(group)
        if group.is_none or not tracked(group):
            return _Reading(active=False, device=scene)
        return _Reading(
            active=True,
            pose=np.asarray(result[f"{name}/pose"][0]),
            command=float(result[f"{name}/grip"][0]),
            device=scene,
        )

    return _Driver(
        {
            f"{name}/device": device,
            f"{name}/pose": pose.connect({key: device}).output("ee_pose"),
            f"{name}/grip": grip.connect({key: device}).output("gripper_command"),
        },
        read,
    )


def _controller(name: str, side: str, collection_id: str) -> _Driver:
    drawn = _draw_side(side)
    return _tracked_device(
        name,
        side,
        # Source names are the MCAP channel prefixes a recording is read back by.
        ControllersSource(name="controllers").output(f"controller_{side}"),
        tracked=lambda group: bool(group[ControllerInputIndex.GRIP_IS_VALID]),
        draw=lambda group: hand_view.controller_scene(group, drawn)[0],
    )


def _hand(name: str, side: str, collection_id: str) -> _Driver:
    drawn = _draw_side(side)
    return _tracked_device(
        name,
        side,
        HandsSource(name="hands").output(f"hand_{side}"),
        # Without a valid wrist the retargeter reports the origin, not a pose.
        tracked=lambda group: bool(
            np.asarray(group[HandInputIndex.JOINT_VALID])[HandJointIndex.WRIST]
        ),
        draw=lambda group: hand_view.hand_scene(group, drawn, upright_frame=False)[0],
    )


def _se3_tracker(name: str, side: str, collection_id: str) -> _Driver:
    # Named after the collection, as the SE3 recorder in mcap_record_replay
    # names its channels, so either one's recording replays in the other.
    source = Se3TrackerSource(name=collection_id, collection_id=collection_id)

    def read(result: RetargeterIO) -> _Reading:
        pose = result[f"{name}/pose"]
        if pose.is_none:
            return _Reading(active=False)
        return _Reading(active=True, pose=np.asarray(pose[0]))

    return _Driver({f"{name}/pose": source.output(Se3TrackerSource.OUTPUT)}, read)


def _incremental(
    name: str, device: str, signs: np.ndarray = _SAME
) -> Callable[[RetargeterIO], _Reading]:
    """Reads ``<name>/delta`` and ``<name>/grip``; active while ``device`` is present.

    ``signs`` turns the device's ``ee_delta`` into the base frame, per component.
    """

    def read(result: RetargeterIO) -> _Reading:
        active = not result[device].is_none
        return _Reading(
            active=active,
            delta=signs * np.asarray(result[f"{name}/delta"][0]),
            # A toggle keeps answering while its device is away.
            command=float(result[f"{name}/grip"][0]) if active else None,
        )

    return read


def _keyboard(name: str, side: str, collection_id: str) -> _Driver:
    source = KeyboardSource(name="keyboard")
    held = {"keyboard_held": source.output("keyboard_held")}
    pressed = {"keyboard_pressed": source.output("keyboard_pressed")}
    delta = KeyboardToSe3RelRetargeter(
        KeyboardToSe3RelRetargeterConfig(), name=f"{name}_delta"
    )
    grip = KeyboardGripperRetargeter(name=f"{name}_grip")
    return _Driver(
        {
            f"{name}/pressed": pressed["keyboard_pressed"],
            f"{name}/delta": delta.connect(held).output("ee_delta"),
            f"{name}/grip": grip.connect(pressed).output("gripper_command"),
        },
        _incremental(name, f"{name}/pressed"),
        keyboard=source,
    )


def _spacemouse(name: str, side: str, collection_id: str) -> _Driver:
    source = SpaceMouseSource(name="spacemouse")
    axes = {
        key: source.output(key)
        for key in ("spacemouse_translation", "spacemouse_rotation")
    }
    buttons = {"spacemouse_buttons": source.output("spacemouse_buttons")}
    delta = SpaceMouseToSe3RelRetargeter(
        SpaceMouseToSe3RelRetargeterConfig(), name=f"{name}_delta"
    )
    grip = SpaceMouseGripperRetargeter(name=f"{name}_grip")
    return _Driver(
        {
            f"{name}/device": axes["spacemouse_translation"],
            f"{name}/delta": delta.connect(axes).output("ee_delta"),
            f"{name}/grip": grip.connect(buttons).output("gripper_command"),
        },
        _incremental(name, f"{name}/device"),
    )


def _gamepad(name: str, side: str, collection_id: str) -> _Driver:
    pad = {"gamepad": GamepadSource(name="gamepad").output("gamepad")}
    delta = GamepadToSe3RelRetargeter(
        GamepadToSe3RelRetargeterConfig(), name=f"{name}_delta"
    )
    grip = GamepadGripperRetargeter(name=f"{name}_grip")
    return _Driver(
        {
            f"{name}/device": pad["gamepad"],
            f"{name}/delta": delta.connect(pad).output("ee_delta"),
            f"{name}/grip": grip.connect(pad).output("gripper_command"),
        },
        _incremental(name, f"{name}/device", _GAMEPAD_SIGNS),
    )


# --input name -> how it is wired, called with (name, side, collection id).
_DRIVERS: dict[str, Callable[[str, str, str], _Driver]] = {
    "controller": _controller,
    "hand": _hand,
    "vive-tracker": _se3_tracker,
    "controller-se3": _se3_tracker,
    "keyboard": _keyboard,
    "spacemouse": _spacemouse,
    "gamepad": _gamepad,
}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--side",
        choices=("left", "right"),
        default="right",
        help=(
            "gripper view: the controller or hand that places the target "
            "(default: right)"
        ),
    )
    parser.add_argument(
        "--collection-id",
        metavar="ID",
        help=(
            "gripper view: the collection an SE3 tracker input reads, and the "
            "channel name its recording replays by (controller-se3 default: "
            f"{DEFAULT_SE3_COLLECTION}; vive-tracker: vive_tracker_<serial>)"
        ),
    )
    parser.add_argument(
        "--workspace",
        nargs=6,
        type=float,
        metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"),
        help=(
            "gripper view: the box, in metres and OpenXR axes, an incremental "
            "input keeps the target in; the target starts at its centre "
            "(default: {}, measured from the floor; with --headset: {}, "
            "measured from the head)".format(
                _box_text(DEFAULT_WORKSPACE), _box_text(HEADSET_WORKSPACE)
            )
        ),
    )


def check_arguments(args: argparse.Namespace) -> str | None:
    """What is wrong with the gripper flags, in words for a usage error."""
    names = args.input.split(",")
    if len(set(names)) != len(names):
        return f"--input {args.input} lists an input twice"
    trackers = [name for name in names if name in _SE3_TRACKER_INPUTS]
    if len(trackers) > 1:
        return (
            f"--input takes one SE3 tracker per run, not {' and '.join(trackers)}: "
            "they share --collection-id"
        )
    if "vive-tracker" in names and args.collection_id is None:
        return (
            "--input vive-tracker needs --collection-id vive_tracker_<serial>; the "
            "plugin lists the live ones in $XDG_RUNTIME_DIR/vive_se3_collections.txt"
        )
    try:
        _workspace(args)
    except ValueError:
        return "--workspace: each minimum must be below its maximum"
    return None


def _box_text(box: Box) -> str:
    return " ".join(f"{value:g}" for value in (*box.low, *box.high))


def _workspace(args: argparse.Namespace) -> Box:
    if args.workspace is None:
        return HEADSET_WORKSPACE if args.headset else DEFAULT_WORKSPACE
    return Box(args.workspace[:3], args.workspace[3:])


def _started_spec(name: str, side: str, collection_id: str) -> InputSpec:
    """The input's row, with the arguments its plugin takes for this run."""
    spec = INPUTS[name]
    if name == "controller-se3":
        return replace(spec, plugin=replace(spec.plugin, args=(side, collection_id)))
    return spec


def build(args: argparse.Namespace, *, replay: bool) -> View:
    names = args.input.split(",")
    collection_id = args.collection_id or DEFAULT_SE3_COLLECTION
    plugins: list[PluginConfig] = []
    keys = None
    if not replay:
        search_paths = plugin_search_paths(args.plugin_dir)
        for name in names:
            spec = _started_spec(name, args.side, collection_id)
            plugins += plugin_configs(spec, search_paths)
        if "keyboard" in names:
            if sys.stdin is not None and sys.stdin.isatty():
                keys = TerminalKeySource()
            else:
                logger.warning(
                    "--input keyboard reads keys from the terminal this runs in, "
                    "and stdin is not a terminal: the keyboard stays inactive"
                )
    return GripperView(
        inputs=names,
        plugins=plugins,
        side=args.side,
        collection_id=collection_id,
        workspace=_workspace(args),
        keys=keys,
    )


def _in_openxr(ee_delta: np.ndarray) -> np.ndarray:
    delta = np.asarray(ee_delta, dtype=np.float64)
    return np.concatenate((_BASE_TO_OPENXR @ delta[:3], _BASE_TO_OPENXR @ delta[3:]))


def _opening_color(opening: float) -> Color:
    """Red closed, green open: readable where the fingers are a few pixels apart."""
    mixed = (1.0 - opening) * np.array(_CLOSED_COLOR) + opening * np.array(_OPEN_COLOR)
    return tuple(float(channel) for channel in mixed)


def _target_scene(state: GripperState, labels: tuple[str, ...]) -> Scene:
    position, orientation = state.position, state.orientation_xyzw
    return Scene(
        segments=(
            gripper_wireframe(
                "gripper/wire",
                position,
                orientation,
                state.opening,
                color=_opening_color(state.opening),
                width=5.0,
            ),
            box_wireframe(
                "workspace",
                state.workspace.low,
                state.workspace.high,
                color=_WORKSPACE_COLOR,
                width=1.0,
            ),
        ),
        frames=(
            Frame(
                "gripper",
                position.astype(np.float32),
                orientation.astype(np.float32),
                axes_length=0.1,
            ),
        ),
        labels=labels,
    )


def _status(state: GripperState, input_active: bool) -> dict[str, Any]:
    def rounded(values: np.ndarray) -> list[float]:
        return [round(float(value), 4) for value in values]

    return {
        "mode": state.mode,
        "modes": list(state.modes),
        "target": {
            "position": rounded(state.position),
            "orientation_xyzw": rounded(state.orientation_xyzw),
            "opening": state.opening,
        },
        "input_active": input_active,
    }


class GripperView(View):
    """One gripper target and the inputs that may place it.

    ``keys`` feeds the keyboard input. It is opened on the first frame, once
    whatever prompts on the terminal while the session starts is done with it,
    polled every frame after, and closed when the view exits.
    """

    name = "gripper"

    def __init__(
        self,
        *,
        inputs: Sequence[str],
        plugins: list[PluginConfig],
        side: str = "right",
        collection_id: str = DEFAULT_SE3_COLLECTION,
        workspace: Box = DEFAULT_WORKSPACE,
        keys: PolledKeySource | None = None,
    ) -> None:
        self.input_name = ",".join(inputs)
        self.plugins = plugins
        self._drivers = {
            name: _DRIVERS[name](name, side, collection_id) for name in inputs
        }
        self.pipeline = OutputCombiner(
            {
                key: output
                for driver in self._drivers.values()
                for key, output in driver.outputs.items()
            }
        )
        self._state = GripperState(inputs, workspace)
        self._keys = keys if "keyboard" in self._drivers else None
        self._keys_open: contextlib.ExitStack | None = None  # None: not yet
        # The GUI runs on viser's thread: a switch waits here for the next frame.
        self._switches: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._selector: Any = None

    def switch(self, mode: str) -> None:
        """Hand the target to another listed input, from the next frame on."""
        if mode not in self._state.modes:
            raise ValueError(
                f"no input {mode!r} in this run; choose from: "
                f"{', '.join(self._state.modes)}"
            )
        self._switches.put(mode)

    def setup_gui(self, server: Any) -> None:
        modes = self._state.modes
        if len(modes) < 2:
            return
        self._selector = server.gui.add_dropdown(
            "Input", options=list(modes), initial_value=self._state.mode
        )
        self._selector.on_update(lambda _event: self.switch(self._selector.value))

    def __enter__(self) -> "GripperView":
        self._state = GripperState(self._state.modes, self._state.workspace)
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self._keys_open is not None:
            self._keys_open.close()
            self._keys_open = None

    def _poll_keys(self) -> None:
        if self._keys is None:
            return
        if self._keys_open is None:
            source = self._drivers["keyboard"].keyboard
            with contextlib.ExitStack() as stack:
                stack.enter_context(self._keys)
                stack.enter_context(source.attach(self._keys))
                self._keys_open = stack.pop_all()
        self._keys.poll()

    def _switch_key_pressed(self, result: RetargeterIO) -> bool:
        if "keyboard" not in self._drivers:
            return False
        pressed = result["keyboard/pressed"]
        return not pressed.is_none and bool(np.asarray(pressed[0])[_SWITCH_KEY])

    def step(self, result: RetargeterIO, dt: float) -> ViewFrame:
        state = self._state
        self._poll_keys()
        while not self._switches.empty():
            state.switch(self._switches.get())
        if self._switch_key_pressed(result):
            state.cycle()
        # Setting the value runs the GUI callback, which asks for the mode the
        # state is already in.
        if self._selector is not None and self._selector.value != state.mode:
            self._selector.value = state.mode

        reading = self._drivers[state.mode].read(result)
        if reading.pose is not None:
            state.follow(reading.pose[:3], reading.pose[3:])
        if reading.delta is not None:
            state.integrate(_in_openxr(reading.delta), dt)
        if reading.command is not None:
            state.command(reading.command)

        x, y, z = state.position
        labels = [
            f"input: {state.mode}" + ("" if reading.active else " (no data)"),
            f"target: {x:+.3f} {y:+.3f} {z:+.3f} m",
            f"opening: {state.opening:.2f}",
            INPUTS[state.mode].summary,
        ]
        if len(state.modes) > 1:
            keys = "Tab or " if "keyboard" in self._drivers else ""
            labels.append(
                f"{keys}the Input control switches input: {', '.join(state.modes)}"
            )
        scene = merge(_target_scene(state, tuple(labels)), reading.device)
        return ViewFrame(scene, _status(state, reading.active))
