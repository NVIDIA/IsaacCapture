<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# JointStateRetargeter

## Joint and end-effector modes

`JointStateRetargeter` maps a name-keyed joint-state input from
[`JointStateSource`](https://nvidia.github.io/IsaacCapture/main/device/joint_space/index.html)
to an Isaac Lab action for a leader arm, exoskeleton or other joint-encoder device.
The SO-101 leader arm is the reference instance. The device guide covers
the schema, `JointStateTracker`, the SO-101 plugin and MCAP record/replay.
There are two modes, chosen with the constructor's `mode` argument.

> [!NOTE]
> `device_joints` lists the device DOF names in the order the `joints` input
> is read. The upstream source's `joint_names` must list the same names in the
> same order. `connect()` checks the joint count and tensor types. It does not check
> joint names or their order. Match the source order to `device_joints` because values
> are read by position.

### `joint` mode

Use this lossless leader-to-follower mirror for same-kinematics teleoperation.
It needs no extra dependencies. `joint_targets` contains one float per target
joint, filled from a device joint by name. Defaults are an identity mirror.

* `target_joints` — robot joint names to emit (defaults to `device_joints`).
* `joint_map` — `{device_name: target_name}` overrides.
* `scale`, `offset` and `sign` — optional per-target affine `offset + sign * scale * value`.

### `ee_pose` mode

For task-space or cross-embodiment teleoperation, forward kinematics through a
URDF produces a 7-D end-effector pose `ee_pose` (`[x,y,z,qx,qy,qz,qw]`) and
a gripper command `gripper_command`. Configure `urdf_path`, `ee_link` and
`gripper_joint`. When the optional `gripper_open` and `gripper_close` are both
set and differ, the command is normalized closedness in `[0, 1]`. Otherwise it
is the raw value.

* FK uses `pinocchio` (imported lazily). Install via
  `pip install 'isaaccapture[retargeters]'`.
* Assumes a fixed-base model of single-DOF joints (the common leader-arm / exoskeleton case).
* The schema's device `ee_pose` field is **not** consumed yet -- FK is always computed from the
  joint positions.
* `clutch=True` rebases the EE position around an origin captured on the first `RUNNING` frame
  with a joint sample. If the optional `robot_ee_pos` input (the live `world_T_ee`) also has a
  sample on that frame, the latched home is the robot's current end-effector position, so the
  position does not jump. Otherwise the home is the FK position, so the output stays at the
  absolute FK position and can jump. Orientation is not rebased. It always comes from FK and
  can jump on engagement in either case.

## Use it from Python

A pipeline builder returns an `OutputCombiner` with a single `"action"` key (the layout your
environment's action space expects):

```python
from isaaccapture.retargeting_engine.deviceio_source_nodes import JointStateSource
from isaaccapture.retargeting_engine.interface import OutputCombiner
from isaaccapture.retargeters import (
    JointStateRetargeter,
    JointStateRetargeterConfig,
    TensorReorderer,
)

SO101_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

def build_so101_joint_pipeline():
    source = JointStateSource(name="leader", collection_id="so101_leader", joint_names=SO101_JOINTS)
    retargeter = JointStateRetargeter(
        name="leader",
        mode="joint",
        config=JointStateRetargeterConfig(device_joints=SO101_JOINTS, target_joints=SO101_JOINTS),
    )
    head = retargeter.connect({JointStateRetargeter.JOINTS: source.output(JointStateSource.JOINTS)})
    reorderer = TensorReorderer(
        input_config={"joint_targets": SO101_JOINTS},
        output_order=SO101_JOINTS,
        name="action_reorderer",
        input_types={"joint_targets": "scalar"},
    )
    connected = reorderer.connect({"joint_targets": head.output("joint_targets")})
    return OutputCombiner({"action": connected.output("output")})
```

For `ee_pose` mode, build the retargeter with `mode="ee_pose"` + a `urdf_path` / `ee_link`
and flatten `ee_pose` + `gripper_command` into the env's task-space action layout.

See [Joint space](https://nvidia.github.io/IsaacCapture/main/references/retargeting/joint_space.html)
for installation and the SO-101 example.

## Validate

Sim-free unit tests cover both modes (joint affine/remap/hold/reset, EE forward kinematics, clutch
rebasing, and the flattened action width/order):

```console
$ ctest --test-dir build -R 'retargeting_test_joint_state' --output-on-failure
```
