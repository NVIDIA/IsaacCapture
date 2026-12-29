<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SharpaBiManualRetargeter

## Bimanual control

For bimanual control, instantiate two [`SharpaHandRetargeter`](SharpaHandRetargeter.md)
instances and wrap them with `SharpaBiManualRetargeter`. This thin combiner
interleaves left and right outputs into a single vector in your target joint
order for downstream control.

See [Manus to Sharpa](https://nvidia.github.io/IsaacCapture/main/references/retargeting/sharpa.html)
for installation and the bimanual demo.
