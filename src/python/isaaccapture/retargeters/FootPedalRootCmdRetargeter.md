<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# FootPedalRootCmdRetargeter

## Pedal modes and configuration

Maps 3-axis foot pedal input to the same 4D root command `[vel_x, vel_y, rot_vel_z, hip_height]`
as [`LocomotionRootCmdRetargeter`](LocomotionRootCmdRetargeter.md).
Uses `Generic3AxisPedalSource`. Two modes (`FootPedalRootCmdRetargeterConfig.mode`):
In `"horizontal"` mode the right and left pedals drive forward and backward motion. In
`"vertical"` mode the left pedal controls hip height and there is no forward or backward
motion. In both modes, the rudder controls yaw unless either pedal, after the deadzone, exceeds
`strafe_pedal_pressed_threshold`. Above that pedal threshold it controls strafing. Each
action has its own rudder threshold. Active strafing sets forward velocity to zero and
scales lateral speed by the larger pedal input after the deadzone. Config includes velocity
limits, squat range, deadzone and rudder thresholds.
