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

On a frame with neither a tracked controller nor a tracked hand, the last command is held
(open until the first input), so a closed gripper stays closed through a tracking dropout.
