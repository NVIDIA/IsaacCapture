<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Se3RelRetargeter

## Delta pose and configuration

`Se3RelRetargeter` outputs a 6D delta (position delta + rotation vector).
In addition to the [SE3 configuration](README.md#se3-configuration), `Se3RelRetargeter` also uses
`delta_pos_scale_factor`, `delta_rot_scale_factor`, `alpha_pos`, `alpha_rot`.
