# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for GripperRetargeter's pinch and trigger commands across frames with no tracked input."""

import numpy as np
import pytest

from isaaccapture.retargeters import GripperRetargeter, GripperRetargeterConfig
from isaaccapture.retargeting_engine.interface import (
    ComputeContext,
    ExecutionEvents,
    ExecutionState,
    OptionalTensorGroup,
    TensorGroup,
)
from isaaccapture.retargeting_engine.interface.retargeter_core_types import GraphTime
from isaaccapture.retargeting_engine.tensor_types import (
    ControllerInputIndex,
    HandInputIndex,
    HandJointIndex,
)

_OPEN = 1.0
_CLOSED = -1.0
_NUM_HAND_JOINTS = len(HandJointIndex)

# Thumb-to-index distances around the default 0.03 m close / 0.05 m open thresholds.
_PINCHED = 0.01
_BETWEEN_THRESHOLDS = 0.04
_SPREAD = 0.08


class _Gripper:
    """A right-hand GripperRetargeter driven one frame at a time."""

    def __init__(self):
        self._retargeter = GripperRetargeter(
            GripperRetargeterConfig(hand_side="right"), name="gripper"
        )
        self._inputs = {
            key: OptionalTensorGroup(spec)
            for key, spec in self._retargeter.input_spec().items()
        }
        self._outputs = {
            "gripper_command": TensorGroup(
                self._retargeter.output_spec()["gripper_command"]
            )
        }

    def step(self, *, pinch=None, trigger=None, reset=False):
        """Command for one frame.

        ``pinch`` is the thumb-to-index distance in metres and ``trigger`` the controller
        trigger value; ``None`` means that device is not tracked this frame.
        """
        hand = self._inputs["hand_right"]
        if pinch is None:
            hand.set_none()
        else:
            positions = np.zeros((_NUM_HAND_JOINTS, 3), dtype=np.float32)
            positions[HandJointIndex.INDEX_TIP] = (pinch, 0.0, 0.0)
            orientations = np.tile(
                np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (_NUM_HAND_JOINTS, 1)
            )
            hand[HandInputIndex.JOINT_POSITIONS] = positions
            hand[HandInputIndex.JOINT_ORIENTATIONS] = orientations
            hand[HandInputIndex.JOINT_RADII] = np.zeros(
                _NUM_HAND_JOINTS, dtype=np.float32
            )
            hand[HandInputIndex.JOINT_VALID] = np.ones(_NUM_HAND_JOINTS, dtype=np.uint8)

        controller = self._inputs["controller_right"]
        if trigger is None:
            controller.set_none()
        else:
            controller[ControllerInputIndex.TRIGGER_VALUE] = float(trigger)

        context = ComputeContext(
            graph_time=GraphTime(sim_time_ns=0, real_time_ns=0),
            execution_events=ExecutionEvents(
                reset=reset, execution_state=ExecutionState.RUNNING
            ),
        )
        self._retargeter.compute(self._inputs, self._outputs, context)
        return float(self._outputs["gripper_command"][0])


class TestPinch:
    def test_pinch_closes_and_spread_opens(self):
        gripper = _Gripper()

        assert gripper.step(pinch=_PINCHED) == _CLOSED
        assert gripper.step(pinch=_SPREAD) == _OPEN

    @pytest.mark.parametrize(
        ("first", "command"), [(_PINCHED, _CLOSED), (_SPREAD, _OPEN)]
    )
    def test_distance_between_the_thresholds_keeps_the_command(self, first, command):
        gripper = _Gripper()
        gripper.step(pinch=first)

        assert gripper.step(pinch=_BETWEEN_THRESHOLDS) == command


class TestNoTrackedInput:
    """A frame with neither a hand nor a controller holds the last command."""

    def test_is_open_before_any_input(self):
        assert _Gripper().step() == _OPEN

    def test_closed_by_pinch_stays_closed(self):
        gripper = _Gripper()
        gripper.step(pinch=_PINCHED)

        assert gripper.step() == _CLOSED

    def test_closed_by_trigger_stays_closed(self):
        gripper = _Gripper()
        gripper.step(trigger=1.0)

        assert gripper.step() == _CLOSED

    def test_opened_by_spread_stays_open(self):
        gripper = _Gripper()
        gripper.step(pinch=_PINCHED)
        gripper.step(pinch=_SPREAD)

        assert gripper.step() == _OPEN

    def test_reset_reopens_a_closed_gripper(self):
        gripper = _Gripper()
        gripper.step(pinch=_PINCHED)

        assert gripper.step(reset=True) == _OPEN
        assert gripper.step() == _OPEN
