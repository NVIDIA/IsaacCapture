# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tracker payloads for the gripper view, and its pipeline run on them with no session."""

from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from isaaccapture import oxr, schema
from isaaccapture.retargeting_engine.deviceio_source_nodes import FakeKeyEventSource
from isaaccapture.retargeting_engine.interface.tensor_group import TensorGroup

IDENTITY_XYZW = (0.0, 0.0, 0.0, 1.0)


def quat(axis: str, degrees: float) -> np.ndarray:
    """The rotation by ``degrees`` about the ``axis`` named "x", "y" or "z", as xyzw."""
    return Rotation.from_euler(axis, degrees, degrees=True).as_quat()


def pose(position, orientation=IDENTITY_XYZW) -> schema.Pose:
    return schema.Pose(
        schema.Point(*(float(value) for value in position)),
        schema.Quaternion(*(float(value) for value in orientation)),
    )


def controller(position, orientation=IDENTITY_XYZW, trigger=0.0, grip_valid=True):
    """A controller whose grip is at ``position`` and ``orientation``."""
    return schema.ControllerSnapshot(
        schema.ControllerPose(pose(position, orientation), grip_valid),
        schema.ControllerPose(pose(position, orientation), grip_valid),
        schema.ControllerInputState(False, False, False, False, 0.0, 0.0, 0.0, trigger),
    )


def hand(wrist, orientation=IDENTITY_XYZW, pinch=0.1, wrist_valid=True):
    """A hand at ``wrist`` whose thumb and index tips are ``pinch`` metres apart."""
    joints = schema.HandJoints()
    joints.positions[:] = wrist
    joints.orientations[:] = orientation
    joints.radii[:] = 0.008
    joints.is_valid[:] = True
    joints.is_valid[1] = wrist_valid
    joints.positions[5] = np.add(wrist, (-pinch / 2, 0.0, -0.1))  # thumb tip
    joints.positions[10] = np.add(wrist, (pinch / 2, 0.0, -0.1))  # index tip
    return schema.HandPose(joints)


def se3(position, orientation=IDENTITY_XYZW, valid=True) -> schema.Se3TrackerPose:
    return schema.Se3TrackerPose(pose(position, orientation), valid)


def gamepad(**inputs) -> schema.GamepadSnapshot:
    """An open gamepad; ``inputs`` are GamepadInputState fields."""
    return schema.GamepadSnapshot(schema.GamepadInputState(**inputs))


def spacemouse(translation=(0, 0, 0), rotation=(0, 0, 0), buttons=()):
    """A connected SpaceMouse; ``buttons`` holds 1 for each held button, from the first."""
    return schema.SpaceMouseOutput(
        schema.Point(*translation), schema.Point(*rotation), list(buttons), True
    )


def keyboard(pressed=(), held=()) -> schema.KeyboardOutput:
    """A keyboard with a key surface attached; keys are evdev codes."""
    events = [schema.KeyEvent(0, int(code), schema.KeyAction.PRESS) for code in pressed]
    return schema.KeyboardOutput([int(code) for code in held], events)


def run_pipeline(view, **payloads) -> dict:
    """One frame of the view's real sources and retargeters on tracker payloads.

    ``payloads`` maps a source input, such as ``deviceio_controller_right``, to
    what its tracker reports. Every other tracker reports None: device inactive.
    """
    inputs = {}
    for leaf in view.pipeline.get_leaf_nodes():
        inputs[leaf.name] = {}
        for name, group_type in leaf.input_spec().items():
            group = TensorGroup(group_type)
            group[0] = payloads.pop(name, None)
            inputs[leaf.name][name] = group
    assert not payloads, f"the view has no source input {sorted(payloads)}"
    return view.pipeline.execute_pipeline(inputs)


def step(view, dt: float = 0.0, **payloads):
    """Run the pipeline on ``payloads`` and hand the result to the view."""
    return view.step(run_pipeline(view, **payloads), dt)


class FakeKeys(FakeKeyEventSource):
    """A scripted key surface with the terminal source's lifecycle."""

    def __init__(self) -> None:
        super().__init__()
        self.opened = False
        self.polls = 0

    def __enter__(self) -> "FakeKeys":
        self.opened = True
        return self

    def __exit__(self, *exc_info) -> None:
        self.opened = False

    def poll(self) -> None:
        self.polls += 1


class PlaceholderOpenXRSession:
    """Stands in for an OpenXR runtime in a live session of in-process trackers,
    which never dereference its handles."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def get_handles(self):
        return oxr.OpenXRSessionHandles(1, 1, 1, 1)

    def get_provider_snapshot(self):
        return SimpleNamespace(
            state="AVAILABLE",
            headset_state="CONNECTED",
            reason="NONE",
            result_code=None,
            error="",
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc_info) -> bool:
        return False
