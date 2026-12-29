# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for FootPedalRootCmdRetargeter's horizontal and vertical pedal modes."""

import numpy as np
import pytest

from isaaccapture.retargeters import (
    FootPedalRootCmdRetargeter,
    FootPedalRootCmdRetargeterConfig,
)
from isaaccapture.retargeting_engine.interface import (
    ComputeContext,
    ExecutionEvents,
    ExecutionState,
    OptionalTensorGroup,
    TensorGroup,
)
from isaaccapture.retargeting_engine.interface.retargeter_core_types import GraphTime
from isaaccapture.retargeting_engine.tensor_types import Generic3AxisPedalInputIndex


def _root_command(mode, *, left=0.0, right=0.0, rudder=0.0):
    """Root command [vel_x, vel_y, rot_vel_z, hip_height] for one pedal sample."""
    retargeter = FootPedalRootCmdRetargeter(
        FootPedalRootCmdRetargeterConfig(mode=mode), name="foot_pedal"
    )
    pedals = OptionalTensorGroup(retargeter.input_spec()["pedals"])
    pedals[Generic3AxisPedalInputIndex.LEFT_PEDAL] = left
    pedals[Generic3AxisPedalInputIndex.RIGHT_PEDAL] = right
    pedals[Generic3AxisPedalInputIndex.RUDDER] = rudder
    outputs = {"root_command": TensorGroup(retargeter.output_spec()["root_command"])}
    context = ComputeContext(
        graph_time=GraphTime(sim_time_ns=0, real_time_ns=0),
        execution_events=ExecutionEvents(
            reset=False, execution_state=ExecutionState.RUNNING
        ),
    )
    retargeter.compute({"pedals": pedals}, outputs, context)
    return np.asarray(outputs["root_command"][0])


class TestHorizontalMode:
    def test_right_pedal_drives_forward(self):
        cmd = _root_command("horizontal", right=0.8)

        assert cmd == pytest.approx([0.8, 0.0, 0.0, 0.72])

    def test_rudder_strafes_while_a_pedal_is_pressed(self):
        cmd = _root_command("horizontal", right=0.8, rudder=0.5)

        assert cmd == pytest.approx([0.0, 0.4, 0.0, 0.72])

    def test_rudder_yaws_with_no_pedal_pressed(self):
        cmd = _root_command("horizontal", rudder=0.5)

        assert cmd == pytest.approx([0.0, 0.0, 0.5, 0.72])


class TestVerticalMode:
    def test_left_pedal_lowers_hip_height(self):
        cmd = _root_command("vertical", left=0.5)

        assert cmd == pytest.approx([0.0, 0.0, 0.0, 0.56])

    def test_rudder_yaws_with_no_pedal_pressed(self):
        cmd = _root_command("vertical", rudder=0.5)

        assert cmd == pytest.approx([0.0, 0.0, 0.5, 0.72])

    @pytest.mark.parametrize(
        ("pedals", "hip_height"),
        [({"left": 0.5}, 0.56), ({"right": 0.8}, 0.72)],
    )
    def test_rudder_does_not_strafe_while_a_pedal_is_pressed(self, pedals, hip_height):
        cmd = _root_command("vertical", rudder=0.5, **pedals)

        # Vertical mode has no linear motion: only the hip height may change.
        assert cmd == pytest.approx([0.0, 0.0, 0.0, hip_height])
