<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GripperRetargeter

## Output and configuration

Outputs a single float (-1.0 closed, 1.0 open). Uses controller trigger (priority) or
thumb-index pinch distance from hand tracking. `GripperRetargeterConfig` includes
`hand_side` (`"left"` or `"right"`), `gripper_close_meters`, `gripper_open_meters`,
and `controller_threshold` for trigger-based closing.
