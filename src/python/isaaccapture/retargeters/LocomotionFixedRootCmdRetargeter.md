<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# LocomotionFixedRootCmdRetargeter

## Fixed command and configuration

Outputs a fixed 4D root command `[0, 0, 0, hip_height]` (no velocity). Use when standing
still or when controllers are not available but the pipeline expects locomotion commands.
`LocomotionFixedRootCmdRetargeterConfig` has `hip_height` only; no inputs required.
