<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Controller as an SE3 tracker (`--view gripper --input controller-se3`)

The `controller_se3_tracker` plugin republishes the grip pose of a
controller as a generic SE3 tracker, in the OpenXR session space. Use it to
check the SE3 tracker path with no extra hardware.

## What it needs

- An XR headset with controllers, connected to the CloudXR runtime.
- The plugin, which is not in the wheel. A source build with
  `-DBUILD_PLUGINS=ON`, the default, builds it, and `cmake --install build`
  puts it in `install/plugins`.

## Run it

```bash
python -m isaaccapture_examples.teleop_viz --view gripper --input controller-se3
```

Started with no headset attached, started the plugin, ran 30 frames, and
exited 0 (2026-11-22 at `cf68d3d20`). Not verified with a worn headset.

The example passes `--side` and `--collection-id` to the plugin. The
defaults are `right` and `se3_tracker`. A run takes one SE3 tracker input,
so do not list `controller-se3` together with `vive-tracker`.

## What to expect

- `input_active` is true while the plugin reports a valid pose, and
  `target.position` follows the controller.
- An SE3 tracker carries a pose and no gripper command, so
  `target.opening` keeps its value.
- The generated gripper recording holds an SE3 channel, so
  `--input controller-se3 --replay ~/Downloads/teleop_viz/generated_gripper.mcap`
  shows this input with no device (ran 2026-11-22 at `cf68d3d20`).
