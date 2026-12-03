<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Hands synthesized from the controllers (`--view hand --input synthetic`)

The `controller_synthetic_hands` plugin reads the grip pose and the aim pose
of each controller, generates hand joints from them, and injects the joints
into the OpenXR hand layer. Use it to see hands on a headset that has
controllers and no hand tracking.

## What it needs

- An XR headset with controllers, connected to the CloudXR runtime.
- The plugin, which is not in the wheel. A source build with
  `-DBUILD_PLUGINS=ON`, the default, builds it, and `cmake --install build`
  puts it in `install/plugins`.

## Run it

```bash
python -m isaaccapture_examples.teleop_viz --view hand --input synthetic
```

Started with no headset attached, started the plugin, ran 30 frames, and
exited 0 (2026-11-22 at `b88939098`). With a PICO 4 Ultra worn and a
controller in each hand, both hands showed at 26 joints on the `--headset`
panel (2026-11-23 at `def637849`).

## What to expect

- The status line shows the hands as `hand_left=Y/26` and the controllers as
  `controller_left=Y` while the controllers are tracked.
- The browser draws each hand at its controller, together with the grip
  point and the aim point of the controller.

The plugin is described in
[its README](../../../src/plugins/controller_synthetic_hands/README.md).
