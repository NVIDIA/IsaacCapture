<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# TensorReorderer

## Action tensor order

Utility that flattens and reorders outputs from multiple retargeters into a single 1D action
tensor. The `output_order` must match the action space expected by the environment.
