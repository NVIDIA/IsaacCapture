<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dVRK Patient Side Manipulator

The da Vinci Research Kit (dVRK) fills a role in surgical robotics similar to
the [SO-101](https://nvidia.github.io/IsaacCapture/main/getting_started/lerobot/index.html) in general manipulation: it
provides a shared research embodiment built from repurposed first-generation
da Vinci hardware, with open controllers and software.  The patient-side
architecture combines an Endoscopic Camera Manipulator (ECM) with up to three
Patient Side Manipulators (PSMs), which carry instruments such as needle drivers
and forceps.

Physical dVRK systems are scarce and are primarily available to eligible
non-profit education and research institutions as non-clinical research
platforms.  Simulation broadens access to the PSM embodiment for teleoperation,
demonstration collection, policy development, and reproducible evaluation.
dVRK research setups are typically bimanual, with two PSMs coordinating in a
shared workspace.  Collaborative manipulation tasks therefore abound,
including passing a needle from one instrument to the other, as shown in the
[dVRK overview](https://nvidia.github.io/IsaacCapture/main/references/retargeting/dvrk.html).
See the [Intuitive Foundation dVRK programme](https://www.intuitive-foundation.org/dvrk/),
the [dVRK Research Wiki](https://research.intusurg.com/index.php/Main_Page), and the
[JHU dVRK software wiki](https://github.com/jhu-dvrk/sawIntuitiveResearchKit/wiki) for
the hardware, software, and research community.

## At a glance

The retargeters map XR controllers to one or two simulated PSMs. The simulator
integration owns the per-arm differential IK solve and can use its live
articulation Jacobian and joint state.

| Retargeter | Output |
| --- | --- |
| [`DVRKPSMClutchRetargeter`](DVRKPSMClutchRetargeter.md) | Absolute tool pose `ee_pose`, 7-D `[x, y, z, qx, qy, qz, qw]` |
| [`DVRKPSMGripperRetargeter`](DVRKPSMGripperRetargeter.md) | Mirrored `jaw_targets`, 2-D `[jaw_1, jaw_2]` in radians |

## Controller mapping

OpenXR's *grip pose* is the tracked controller-handle transform.  It is not the
side grip button, which is called `squeeze` in the input packet.  The pose and
squeeze control tool motion; the index trigger controls the jaws.

For each PSM:

```text
controller grip pose in shared reference frame
    -> squeeze deadman + origin-rebased absolute tool pose
    -> six-DOF DLS IK at psm_tool_tip_link

controller trigger
    -> [psm_tool_gripper1_joint, psm_tool_gripper2_joint]
```

These retargeters do not consume face buttons, thumbsticks, thumbstick clicks,
or menu buttons.  A task or hosting XR application may bind those inputs
separately.

The squeeze threshold defaults to `0.5` and must be finite and in `[0, 1)`.
Both retargeters engage only when squeeze strictly exceeds the threshold.
Squeeze at or below the threshold holds the last target, including zero squeeze
with a zero threshold. An inactive teleoperation session holds both pose and jaw targets.

## Use the retargeters from Python

```python
import numpy as np

from isaaccapture.retargeting_engine.deviceio_source_nodes import ControllersSource
from isaaccapture.retargeting_engine.interface import OutputCombiner
from isaaccapture.retargeters import (
    DVRKPSMClutchConfig,
    DVRKPSMClutchRetargeter,
    DVRKPSMGripperConfig,
    DVRKPSMGripperRetargeter,
)

def build_right_psm_pipeline() -> OutputCombiner:
    controllers = ControllersSource(name="controllers")

    # The home transform, raw controller grip pose, and workspace are all
    # expressed in this example's shared tracking reference frame.
    home_reference_T_ee = np.eye(4, dtype=np.float64)
    home_reference_T_ee[:3, 3] = (0.0, 0.0, 0.18)

    pose = DVRKPSMClutchRetargeter(
        DVRKPSMClutchConfig(
            input_device=ControllersSource.RIGHT,
            home_reference_T_ee=home_reference_T_ee,
            workspace_lower=(-0.16, -0.14, 0.06),
            workspace_upper=(0.16, 0.14, 0.28),
            clutch_threshold=0.5,
        ),
        name="right_psm_pose",
    )
    jaws = DVRKPSMGripperRetargeter(
        DVRKPSMGripperConfig(input_device=ControllersSource.RIGHT),
        name="right_psm_jaws",
    )

    right_controller = controllers.output(ControllersSource.RIGHT)
    connected_pose = pose.connect(
        {ControllersSource.RIGHT: right_controller}
    )
    connected_jaws = jaws.connect(
        {ControllersSource.RIGHT: right_controller}
    )

    return OutputCombiner(
        {
            "ee_pose": connected_pose.output(
                DVRKPSMClutchRetargeter.OUTPUT_POSE
            ),
            "jaw_targets": connected_jaws.output(
                DVRKPSMGripperRetargeter.OUTPUT_JAW_TARGETS
            ),
        }
    )


pipeline = build_right_psm_pipeline()
```

Create one pose retargeter and one jaw retargeter for each PSM.  Each instance
publishes an independent named output; the downstream consumer chooses any
packing and ordering required by its own action contract.  Use
`DVRKPSMClutchRetargeter.OUTPUT_POSE` and
`DVRKPSMGripperRetargeter.OUTPUT_JAW_TARGETS` when wiring those output ports.
These names are part of the public retargeter API, so callers do not need to
import implementation modules.

## Validate

Tests that do not require Isaac Sim cover jaw endpoints, time-based opening
intent, jaw hold across clutch release and re-engagement, Cartesian clutch
behaviour, continuous motion, workspace bounds, invalid tracking, and malformed
samples.  Fixed-trace tests also compare the public retargeter wrappers with the
shared NumPy kernels:

```console
$ ctest --test-dir build -R retargeting_test_dvrk_psm_retargeters --output-on-failure
```
