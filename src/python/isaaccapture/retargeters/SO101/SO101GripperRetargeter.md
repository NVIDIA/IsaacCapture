<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SO101GripperRetargeter

## Gripper

`SO101GripperRetargeter` maps the analog trigger to a jaw **closedness** `c` in `[0, 1]`
(`0` = open, `1` = closed) with a small released-end deadzone, so a half-pressed trigger
commands a roughly half-closed jaw (`c` ≈ 0.47). Downstream, an order-locked
`JointPositionActionCfg` applies the
affine `joint = offset + scale * c` mapping `c` onto the open/close joint angles. This is
deliberately independent of the shared [`GripperRetargeter`](../GripperRetargeter.md)'s
binary `+1 = open` / `-1 = closed` sign.

See [SO-101 setup](README.md#use-it-from-python) for the Python pipeline and validation.
