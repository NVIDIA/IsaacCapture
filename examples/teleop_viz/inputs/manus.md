<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Manus gloves (`--view hand --input manus`)

The `manus_hand_plugin` plugin reads the gloves through the Manus SDK and
injects the joints into the OpenXR hand layer. The example starts it with
`--datasets=human`, the skeleton only.

## What it needs

- Linux, x86_64 or aarch64, with the Manus gloves and their dongle.
- A connected headset. The plugin takes the wrist pose from the headset's
  optical hand tracking, or from a controller on the Manus Universal Mount.
- The plugin and the Manus SDK, which are not in the wheel:

```bash
./src/plugins/manus/install_udev_rules.sh   # once, on the host, then replug the dongle
./src/plugins/manus/install_manus.sh        # downloads the SDK and builds the plugin
cmake --install build
```

The first step needs root and ran on 2026-11-23. Without it the plugin logs
`LIBUSB_ERROR_ACCESS` and then `No license found`, and no glove connects.
`install_manus.sh` was not run: the SDK was already on the test machine, and
`cmake -B build -DMANUS_SDK_ROOT=<sdk>` followed by `cmake --build build` and
`cmake --install build` built the plugin against it (2026-11-23 at `def637849`). The
steps come from the
[Manus device page](https://nvidia.github.io/IsaacCapture/main/device/hand_tracking/manus.html).

## Run it

```bash
python -m isaaccapture_examples.teleop_viz --view hand --input manus
```

With a PICO 4 Ultra and two Metaglove Pro Haptics worn, the fingers on the
`--headset` panel matched the gloves and both hands showed at 26 joints
(2026-11-23 at `def637849`). With the plugin not built, the command exits with status
2 and names the plugin (2026-11-22 at `b88939098`).

## What to expect

The status line shows a glove with data as `hand_left=Y/26`, and the browser
draws the hand at the wrist pose that the plugin chose.
