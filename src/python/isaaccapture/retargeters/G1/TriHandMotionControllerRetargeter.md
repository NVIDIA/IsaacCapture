<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# TriHandMotionControllerRetargeter

Simple VR controller-based hand control. Maps trigger and squeeze inputs to G1 TriHand finger
joint angles (7 DOF per hand). The base `isaaccapture` package is sufficient.

## Mapping

Trigger → index finger, squeeze → middle finger. Either input curls the thumb:
proximal and distal curl magnitudes follow `max(trigger, squeeze)`. Output thumb rotation is
`0.5 * (squeeze - trigger)` for both hands. Equal inputs cancel rotation; equal nonzero
inputs still curl the thumb. Zero inputs produce zero joint angles.
The example prints thumb proximal curl as `T=`.
Good for quick prototyping and testing.

## Configuration

```python
from isaaccapture.retargeters import (
    TriHandMotionControllerRetargeter,
    TriHandMotionControllerConfig,
)

config = TriHandMotionControllerConfig(
    hand_joint_names=[
        "thumb_rotation",
        "thumb_proximal",
        "thumb_distal",
        "index_proximal",
        "index_distal",
        "middle_proximal",
        "middle_distal",
    ],
    controller_side="left",  # or "right"
)

controller = TriHandMotionControllerRetargeter(config, name="trihand_motion_left")
```

## Output DOF mapping (7 DOF)

| Index | Joint | Control |
| --- | --- | --- |
| 0 | Thumb rotation | `(squeeze - trigger) * 0.5` |
| 1 | Thumb proximal | `-max(trigger, squeeze) * 0.4` |
| 2 | Thumb distal | `-max(trigger, squeeze) * 0.7` |
| 3 | Index proximal | `trigger` |
| 4 | Index distal | `trigger` |
| 5 | Middle proximal | `squeeze` |
| 6 | Middle distal | `squeeze` |

The table shows final right-hand output angles. For the left hand, negate the curl
angles at indices 1–6; thumb rotation at index 0 is the same for both hands.

See also [Hand retargeting examples](../README.md#hand-retargeting-examples).
