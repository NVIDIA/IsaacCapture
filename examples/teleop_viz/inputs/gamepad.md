<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Gamepad (`--view gripper --input gamepad`)

The `gamepad` plugin reads a gamepad through SDL3. No headset is needed.

## What it needs

- Linux and a gamepad that SDL knows. The
  [gamepad page](https://nvidia.github.io/IsaacCapture/main/device/gamepad.html) lists the supported pads.
- The CloudXR runtime, for the live session.
- On a desktop session, no setup. Without a local seat, such as over SSH,
  add your user to the `input` group.
- Nothing to build. The plugin is in the `isaaccapture` wheel.

## Run it

```bash
python -m isaaccapture_examples.teleop_viz --view gripper --input gamepad
```

Started with no headset attached and no pad plugged in, started the plugin,
ran 30 frames, and exited 0 (2026-11-22 at `b88939098`). Not verified with a
gamepad.

## What to expect

| Control | Effect |
| --- | --- |
| Left stick | Forward, back, left, right |
| Right stick | Up, down, yaw |
| D-pad | Roll, pitch |
| West button, X on an Xbox pad, Square on a PlayStation pad | Close or open the gripper |

`input_active` is true while a pad is connected. The target starts at the
centre of the workspace box and stops at its faces.
