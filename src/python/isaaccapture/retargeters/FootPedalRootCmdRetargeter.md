<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# FootPedalRootCmdRetargeter

## Pedal modes and configuration

Maps 3-axis foot pedal input to the same 4D root command `[vel_x, vel_y, rot_vel_z, hip_height]`
as [`LocomotionRootCmdRetargeter`](LocomotionRootCmdRetargeter.md).
Uses `Generic3AxisPedalSource`. Two modes (`FootPedalRootCmdRetargeterConfig.mode`):
`"horizontal"` (right/left pedals = forward/back, rudder = yaw or strafe when pedal pressed)
and `"vertical"` (left pedal drives hip height, rudder = yaw). Config includes velocity
limits, squat range, deadzone and rudder thresholds.
