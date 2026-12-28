<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dVRK Patient Side Manipulator

Simulated dVRK Patient Side Manipulator teleoperation primitives.

* [`DVRKPSMClutchRetargeter`](DVRKPSMClutchRetargeter.md) maps controller grip pose to a tool target.
* [`DVRKPSMGripperRetargeter`](DVRKPSMGripperRetargeter.md) maps the trigger to jaw targets.

The simulator integration owns the per-arm IK solve. See [dVRK](https://nvidia.github.io/IsaacCapture/main/references/retargeting/dvrk.html) for the controller, frame, and
safety contracts.
