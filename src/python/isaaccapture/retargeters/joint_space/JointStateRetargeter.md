<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# JointStateRetargeter

## Joint and end-effector modes

Maps a name-keyed joint-state input (from `JointStateSource`) to an action for a generic
joint-space device -- leader arm, exoskeleton, etc. Two modes via `JointStateRetargeterConfig`:
`"joint"` (lossless leader -> follower mirror with optional per-joint affine; no extra deps)
and `"ee_pose"` (URDF forward kinematics -> 7D EE pose + gripper, requires `pinocchio`).
See [Joint space](https://nvidia.github.io/IsaacCapture/main/references/retargeting/joint_space.html) for the full setup, modes, and the SO-101 example.
