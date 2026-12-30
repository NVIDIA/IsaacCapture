<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# DexHandRetargeter

Accurate hand tracking retargeter using the `dex-retargeting` library. It maps full hand
tracking (26 joints) to robot-specific hand joint angles.

## Features

* Optimization-based retargeting for accurate joint angle estimation
* Custom robot hands via URDF and YAML configuration
* OpenXR hand tracking data (26 joints) → robot-specific joint angles
* Configurable coordinate frame transformations

## Requirements

* The `retargeters` extra: `pip install 'isaaccapture[retargeters]'`
* Robot hand URDF file
* dex_retargeting YAML configuration file

> [!WARNING]
> The links used for retargeting must be defined at the actual fingertips, not in the middle
> of the fingers, to ensure accurate optimization.

## Configuration (DexHandRetargeter)

```python
from isaaccapture.retargeters import (
    DexHandRetargeter,
    DexHandRetargeterConfig,
)

config = DexHandRetargeterConfig(
    hand_joint_names=[
        "thumb_proximal_yaw_joint",
        "thumb_proximal_pitch_joint",
        "index_proximal_joint",
        "middle_proximal_joint",
        "ring_proximal_joint",
        "pinky_proximal_joint",
    ],
    hand_retargeting_config="/path/to/hand_config.yml",
    hand_urdf="/path/to/robot_hand.urdf",
    handtracking_to_baselink_frame_transform=(0, 0, 1, 1, 0, 0, 0, 1, 0),  # 3x3 matrix flattened
    hand_side="left",  # or "right"
)

retargeter = DexHandRetargeter(config, name="dex_hand_left")
```

## YAML configuration example

A typical dex_retargeting config includes finger tip link names, low-pass filter, scaling,
target joint names, type (e.g. `DexPilot`), `urdf_path`, and `wrist_link_name`:

```yaml
retargeting:
  finger_tip_link_names:
  - thumb_tip
  - index_tip
  - middle_tip
  - ring_tip
  - pinky_tip
  low_pass_alpha: 0.2
  scaling_factor: 1.2
  target_joint_names:
  - thumb_proximal_yaw_joint
  - thumb_proximal_pitch_joint
  - index_proximal_joint
  - middle_proximal_joint
  - ring_proximal_joint
  - pinky_proximal_joint
  type: DexPilot
  urdf_path: /path/to/robot_hand.urdf
  wrist_link_name: hand_base_link
```

## Coordinate frame

The `handtracking_to_baselink_frame_transform` parameter is a 3x3
rotation matrix flattened to 9 elements. Applied as
`target_pos = joint_pos @ wrist_rotation @ transform_matrix`. Config default is **Identity**
`(1, 0, 0, 0, 1, 0, 0, 0, 1)`. Common value for **G1/Inspire**: `(0, 0, 1, 1, 0, 0, 0, 1, 0)`.
For this matrix, a wrist-local row vector `[x, y, z]` maps to `[y, z, x]`.

See also [`DexBiManualRetargeter`](DexBiManualRetargeter.md) and [Hand retargeting examples](README.md#hand-retargeting-examples).
