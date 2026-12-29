<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# LocomotionRootCmdRetargeter

## Thumbstick mapping and configuration

Maps controller thumbsticks to a 4D locomotion command:
`[vel_x, vel_y, rot_vel_z, hip_height]`. Left thumbstick: linear velocity (X, Y). Right
thumbstick X: angular velocity (Z). Right thumbstick Y: hip height adjustment.
`LocomotionRootCmdRetargeterConfig` includes `initial_hip_height`, `movement_scale`,
`rotation_scale`, and `dt` (time step for height integration).
