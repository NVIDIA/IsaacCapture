<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Retargeters: SO-101 (5-DOF arm)

The SO-101 is a low-cost 5-DOF arm with a single-jaw gripper. The controller is meant to feel
like holding the **leader arm**: the gripper follows the controller's movement from the point
where you engage, with translation scaled by `position_scale`. A
full SE3 pose is commanded and a single differential IK solves all 5 arm joints, tracking
position exactly and orientation best-effort (a 5-DOF arm is over-determined by one DOF on a
6-DOF pose). These retargeters provide the pieces for comfortable XR controller
teleoperation of the arm (used by the Isaac Lab `Isaac-Stack-Cube-SO101-IK-Abs-v0`
cube-stacking task):

* `SO101ClutchRetargeter` -- absolute EE **pose** (position +
  orientation) clutched as a *full pose*: both the home position and the home orientation are
  re-latched on every engage, so there is no teleport when the operator engages.
* `SO101GripperRetargeter` -- proportional (analog) jaw
  closedness from the controller trigger.

Together they flatten (via [`TensorReorderer`](../TensorReorderer.md)) into an 8-D action
`[pos_x, pos_y, pos_z, quat_x, quat_y, quat_z, quat_w, gripper]`.

See the [SO-101 overview](https://nvidia.github.io/IsaacCapture/main/references/retargeting/so101.html)
for clutch engagement and reset.

## At a glance

| Retargeter | Output | What it does |
| --- | --- | --- |
| [`SO101ClutchRetargeter`](SO101ClutchRetargeter.md) | 7-D `ee_pose` (xyz + xyzw quat) | Same output contract as `Se3AbsRetargeter`, but clutches the **full pose**: re-latches both the home position and the home orientation on every engage, composing the orientation delta on the **left** (base frame) with no fixed offset. Engages on `RUNNING` **and** `squeeze > squeeze_threshold`, and only latches on a frame the owner permits. |
| [`SO101GripperRetargeter`](SO101GripperRetargeter.md) | 1 float `gripper_command` `c` in `[0, 1]` | Trigger -> jaw closedness (`0` = open, `1` = closed), with a released-end deadzone. |

## Use it from Python

```python
import numpy as np

from isaaccapture.retargeters import (
    SO101ClutchRetargeter,
    SO101GripperRetargeter,
    TensorReorderer,
)
from isaaccapture.retargeting_engine.deviceio_source_nodes import ControllersSource
from isaaccapture.retargeting_engine.interface import OutputCombiner, ValueInput
from isaaccapture.retargeting_engine.tensor_types import TransformMatrix

def build_so101_stack_pipeline(base_T_gripper_home: np.ndarray):
    controllers = ControllersSource(name="controllers")
    world_T_anchor = ValueInput("world_T_anchor", TransformMatrix())
    # The clutch requires a base-frame controller stream; rebase it upstream.
    xformed = controllers.transformed(world_T_anchor.output(ValueInput.VALUE))

    # home_base_T_ee is REQUIRED and both blocks are used. Pass the arm's pose at the reset
    # pose, or a placeholder plus a set_home_base_T_ee() call before the first RUNNING frame.
    clutch = SO101ClutchRetargeter(
        name="ee_pose",
        home_base_T_ee=base_T_gripper_home,
        input_device=ControllersSource.RIGHT,
    )
    # MEASURED_BASE_T_EE_INPUT is optional and deliberately left unwired here: the owning task
    # slews the arm to base_T_gripper_home, so the last-commanded home fallback is correct.
    connected_clutch = clutch.connect({
        ControllersSource.RIGHT: xformed.output(ControllersSource.RIGHT),
    })

    gripper = SO101GripperRetargeter(name="gripper", input_device=ControllersSource.RIGHT)
    connected_gripper = gripper.connect(
        {ControllersSource.RIGHT: xformed.output(ControllersSource.RIGHT)}
    )

    # Keep all 7 pose names and pass the full pose (xyz + quat) plus gripper through.
    ee_elements = ["pos_x", "pos_y", "pos_z", "quat_x", "quat_y", "quat_z", "quat_w"]
    reorderer = TensorReorderer(
        input_config={
            "ee_pose": ee_elements,
            "gripper_command": ["gripper_value"],
        },
        output_order=ee_elements + ["gripper_value"],
        name="action_reorderer",
        input_types={"ee_pose": "array", "gripper_command": "scalar"},
    )
    connected = reorderer.connect({
        "ee_pose": connected_clutch.output("ee_pose"),
        "gripper_command": connected_gripper.output("gripper_command"),
    })
    return OutputCombiner({"action": connected.output("output")})
```

See [Build a Retargeting Pipeline](https://nvidia.github.io/IsaacCapture/main/references/retargeting/index.html#isaac-teleop-pipeline-builder) for the general pipeline-builder pattern and
[Retargeting Interface](https://nvidia.github.io/IsaacCapture/main/references/retargeting/index.html) for the full retargeting interface.

## Validate

The retargeters ship with sim-free unit tests (trigger/clutch math plus per-frame
`compute` behavior):

```console
$ ctest --test-dir build -R retargeting_test_so101_retargeters --output-on-failure
```
