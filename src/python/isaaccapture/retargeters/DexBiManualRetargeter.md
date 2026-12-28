<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# DexBiManualRetargeter

## Combining two hands

Combines the `hand_joints` outputs of a left and a right
[`DexHandRetargeter`](DexHandRetargeter.md) into one `hand_joints` vector ordered by `target_joint_names`.
Create one `DexHandRetargeter` per hand, pass each hand's joint names to
`DexBiManualRetargeter`, and connect its `left_hand_joints` and `right_hand_joints`
inputs:

```python
from isaaccapture.retargeting_engine.deviceio_source_nodes import HandsSource
from isaaccapture.retargeters import (
    DexBiManualRetargeter,
    DexHandRetargeter,
    DexHandRetargeterConfig,
)

left_hand_joints = [
    "L_thumb_proximal_yaw_joint",
    "L_thumb_proximal_pitch_joint",
    "L_index_proximal_joint",
    "L_middle_proximal_joint",
    "L_ring_proximal_joint",
    "L_pinky_proximal_joint",
]
right_hand_joints = [name.replace("L_", "R_", 1) for name in left_hand_joints]

left_config = DexHandRetargeterConfig(
    hand_joint_names=left_hand_joints,
    hand_retargeting_config="/path/to/left_hand_config.yml",
    hand_urdf="/path/to/left_hand.urdf",
    hand_side="left",
)

right_config = DexHandRetargeterConfig(
    hand_joint_names=right_hand_joints,
    hand_retargeting_config="/path/to/right_hand_config.yml",
    hand_urdf="/path/to/right_hand.urdf",
    hand_side="right",
)

hands = HandsSource(name="hands")
left = DexHandRetargeter(left_config, name="dex_hand_left").connect(
    {HandsSource.LEFT: hands.output(HandsSource.LEFT)}
)
right = DexHandRetargeter(right_config, name="dex_hand_right").connect(
    {HandsSource.RIGHT: hands.output(HandsSource.RIGHT)}
)

bimanual_retargeter = DexBiManualRetargeter(
    left_joint_names=left_hand_joints,
    right_joint_names=right_hand_joints,
    target_joint_names=left_hand_joints + right_hand_joints,
    name="dex_bimanual",
)
bimanual = bimanual_retargeter.connect({
    "left_hand_joints": left.output("hand_joints"),
    "right_hand_joints": right.output("hand_joints"),
})
```

See also [Hand retargeting examples](README.md#hand-retargeting-examples).
