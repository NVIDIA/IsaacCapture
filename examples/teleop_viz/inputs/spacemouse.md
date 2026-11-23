<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SpaceMouse (`--view gripper --input spacemouse`)

The `spacemouse` plugin reads a 3Dconnexion SpaceMouse from `/dev/hidraw*`.
The cap moves and turns the gripper target, and the left button closes or
opens the gripper. No headset is needed.

## What it needs

- Linux and a SpaceMouse. The
  [SpaceMouse page](https://nvidia.github.io/IsaacCapture/main/device/spatial_controllers/spacemouse.html) lists the
  validated models.
- The CloudXR runtime, for the live session.
- Nothing to build. The plugin is in the `isaaccapture` wheel.
- A udev rule, because `/dev/hidraw*` is root-only by default. Install it
  once on the host, then unplug and replug the device:

```bash
./src/plugins/spacemouse/install_udev_rules.sh
```

Not run while writing this page. It needs root.

## Run it

```bash
python -m isaaccapture_examples.teleop_viz --view gripper --input spacemouse
```

Started with no headset attached and no device plugged in, started the
plugin, ran 30 frames, and exited 0 (2026-11-22 at `cf68d3d20`). Not
verified with a SpaceMouse.

## What to expect

`input_active` is true while a SpaceMouse is connected. The target starts at
the centre of the workspace box and stops at its faces.
