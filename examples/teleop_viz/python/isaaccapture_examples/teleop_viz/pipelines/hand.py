# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``--view hand``: both hands, with the head and controllers for context."""

import argparse
from dataclasses import dataclass

import numpy as np

from isaaccapture.retargeting_engine.deviceio_source_nodes import (
    ControllersSource,
    HandsSource,
    HeadSource,
)
from isaaccapture.retargeting_engine.interface import OutputCombiner
from isaaccapture.retargeting_engine.interface.retargeter_core_types import (
    RetargeterIO,
)
from isaaccapture.retargeting_engine.tensor_types.indices import (
    ControllerInputIndex,
    HandInputIndex,
    HandJointIndex,
    HeadInputIndex,
)
from isaaccapture.teleop_session_manager import PluginConfig

from ..inputs.hands import HAND_INPUTS
from ..inputs.plugins import plugin_configs, plugin_search_paths
from ..scene import (
    OPENXR_HAND_BONES,
    Color,
    Frame,
    PointSet,
    Scene,
    merge,
    skeleton,
)
from ..view import View, ViewFrame

INPUTS = HAND_INPUTS


@dataclass(frozen=True)
class Side:
    name: str
    color: Color
    upright_origin: np.ndarray  # where --hand-frame upright puts the wrist
    upright_turn: np.ndarray  # extra rotation applied there


# Upright hands sit side by side at chest height, both palms toward the default
# camera: the left one needs a half turn about +Y for that.
SIDES = (
    Side(
        "left",
        (0.25, 0.85, 0.35),
        np.array([-0.15, 1.0, 0.0]),
        np.diag([-1.0, 1.0, -1.0]),
    ),
    Side("right", (0.35, 0.55, 0.95), np.array([0.15, 1.0, 0.0]), np.eye(3)),
)

_ANCHOR_JOINTS = (
    HandJointIndex.WRIST,
    HandJointIndex.PALM,
    HandJointIndex.MIDDLE_METACARPAL,
    HandJointIndex.INDEX_METACARPAL,
)
# Which way the hand points, from the wrist. Knuckles first: they stay put when
# the fingers curl, so a closing hand closes instead of turning.
_FINGER_JOINTS = (
    HandJointIndex.MIDDLE_PROXIMAL,
    HandJointIndex.MIDDLE_METACARPAL,
    HandJointIndex.INDEX_PROXIMAL,
    HandJointIndex.INDEX_METACARPAL,
    HandJointIndex.MIDDLE_TIP,
    HandJointIndex.INDEX_TIP,
)
_MIN_LENGTH = 1e-4  # metres; shorter than this, a direction is noise


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--hand-frame",
        choices=("world", "upright"),
        default="world",
        help=(
            "world: draw hands where the device reports them. upright: re-centre "
            "each hand on its wrist, fingers up, left and right side by side, for "
            "gloves that report no wrist pose in the world (default: world)"
        ),
    )


def build(args: argparse.Namespace, *, replay: bool) -> View:
    spec = INPUTS[args.input]
    plugins = (
        [] if replay else plugin_configs(spec, plugin_search_paths(args.plugin_dir))
    )
    return HandView(
        input_name=None if replay else spec.name,
        plugins=plugins,
        upright=args.hand_frame == "upright",
    )


def _first_valid(positions: np.ndarray, valid: np.ndarray, joints) -> np.ndarray | None:
    return next((positions[joint] for joint in joints if valid[joint]), None)


def _upright_rotation(centered: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Rotation taking wrist-to-knuckle to +Y and little-to-index to +X."""
    finger = _first_valid(centered, valid, _FINGER_JOINTS)
    if finger is None or np.linalg.norm(finger) < _MIN_LENGTH:
        return np.eye(3)
    up = finger / np.linalg.norm(finger)
    # The knuckle line when it is known, else a world axis: X and Z cannot both
    # be parallel to `up`, so one of them always yields a direction.
    references = [np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])]
    index, little = HandJointIndex.INDEX_METACARPAL, HandJointIndex.LITTLE_METACARPAL
    if valid[index] and valid[little]:
        references.insert(0, centered[index] - centered[little])
    for reference in references:
        across = reference - (reference @ up) * up
        if np.linalg.norm(across) >= _MIN_LENGTH:
            break
    across = across / np.linalg.norm(across)
    return np.stack((across, up, np.cross(across, up)))


def _upright(positions: np.ndarray, valid: np.ndarray, side: Side) -> np.ndarray:
    """``positions`` re-centred on the wrist, fingers up, at the side's display spot.

    Only valid joints are read; at least one must be valid.
    """
    anchor = _first_valid(positions, valid, _ANCHOR_JOINTS)
    if anchor is None:
        anchor = positions[np.argmax(valid)]
    centered = positions.astype(np.float64) - anchor
    rotation = side.upright_turn @ _upright_rotation(centered, valid)
    return (centered @ rotation.T + side.upright_origin).astype(np.float32)


def hand_scene(group, side: Side, *, upright_frame: bool) -> tuple[Scene, dict]:
    if group.is_none:
        return Scene(), {"active": False, "joints_valid": 0}
    positions = np.asarray(group[HandInputIndex.JOINT_POSITIONS], dtype=np.float32)
    valid = np.asarray(group[HandInputIndex.JOINT_VALID], dtype=bool)
    count = int(np.count_nonzero(valid))
    if count == 0:
        return Scene(), {"active": True, "joints_valid": 0}
    if upright_frame:
        positions = _upright(positions, valid, side)
    drawn = skeleton(
        f"hand_{side.name}",
        positions,
        valid,
        OPENXR_HAND_BONES,
        color=side.color,
        point_size=0.008,
        line_width=2.0,
    )
    labels = Scene(labels=(f"{side.name} hand: {count} joints",))
    return merge(drawn, labels), {"active": True, "joints_valid": count}


def head_scene(group) -> tuple[Scene, bool]:
    # A runtime with no headset attached reports a readable placeholder pose
    # that is not tracked.
    if group.is_none or not (
        bool(group[HeadInputIndex.IS_VALID]) and bool(group[HeadInputIndex.IS_TRACKED])
    ):
        return Scene(), False
    frame = Frame(
        "head",
        np.asarray(group[HeadInputIndex.POSITION], dtype=np.float32),
        np.asarray(group[HeadInputIndex.ORIENTATION], dtype=np.float32),
        axes_length=0.12,
    )
    return Scene(frames=(frame,)), True


# Source names are the MCAP channel prefixes a recording is read back by.
def hand_outputs() -> dict:
    """Pipeline outputs ``hands_scene`` reads."""
    hands = HandsSource(name="hands")
    return {
        "hand_left": hands.output(HandsSource.LEFT),
        "hand_right": hands.output(HandsSource.RIGHT),
    }


def head_output() -> dict:
    """Pipeline output ``head_scene`` reads."""
    return {"head": HeadSource(name="head").output("head")}


def hands_scene(result: RetargeterIO, *, upright: bool = False) -> tuple[Scene, dict]:
    """Both hands of ``result``, with a ``hand_left`` and ``hand_right`` status each."""
    parts: list[Scene] = []
    status: dict = {}
    for side in SIDES:
        key = f"hand_{side.name}"
        scene, status[key] = hand_scene(result[key], side, upright_frame=upright)
        parts.append(scene)
    return merge(*parts), status


def controller_scene(group, side: Side) -> tuple[Scene, bool]:
    if group.is_none:
        return Scene(), False
    points = tuple(
        PointSet(
            f"controller_{side.name}/{pose}",
            np.asarray(group[position], dtype=np.float32).reshape(1, 3),
            side.color,
            size=0.015,
        )
        for pose, position, is_valid in (
            (
                "grip",
                ControllerInputIndex.GRIP_POSITION,
                ControllerInputIndex.GRIP_IS_VALID,
            ),
            (
                "aim",
                ControllerInputIndex.AIM_POSITION,
                ControllerInputIndex.AIM_IS_VALID,
            ),
        )
        if bool(group[is_valid])
    )
    if not points:
        return Scene(), False
    label = (
        f"{side.name} controller: "
        f"trigger {float(group[ControllerInputIndex.TRIGGER_VALUE]):.2f} "
        f"squeeze {float(group[ControllerInputIndex.SQUEEZE_VALUE]):.2f}"
    )
    return Scene(points=points, labels=(label,)), True


class HandView(View):
    name = "hand"

    def __init__(
        self,
        *,
        input_name: str | None,
        plugins: list[PluginConfig],
        upright: bool = False,
    ) -> None:
        self.input_name = input_name
        self.plugins = plugins
        self._upright = upright
        controllers = ControllersSource(name="controllers")
        self.pipeline = OutputCombiner(
            {
                **hand_outputs(),
                **head_output(),
                "controller_left": controllers.output(ControllersSource.LEFT),
                "controller_right": controllers.output(ControllersSource.RIGHT),
            }
        )

    def step(self, result: RetargeterIO, dt: float) -> ViewFrame:
        hands, status = hands_scene(result, upright=self._upright)
        head, status["head"] = head_scene(result["head"])
        parts = [hands, head]
        for side in SIDES:
            key = f"controller_{side.name}"
            scene, status[key] = controller_scene(result[key], side)
            parts.append(scene)
        return ViewFrame(merge(*parts), status)
