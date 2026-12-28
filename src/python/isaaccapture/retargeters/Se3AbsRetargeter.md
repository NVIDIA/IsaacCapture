<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Se3AbsRetargeter

## Absolute pose and live tuning

`Se3AbsRetargeter` outputs a 7D absolute pose (position + quaternion).

`Se3AbsRetargeter` supports live-tunable parameters via `ParameterState` (rotation and
position offsets, and the options in [SE3 configuration](README.md#se3-configuration)).
