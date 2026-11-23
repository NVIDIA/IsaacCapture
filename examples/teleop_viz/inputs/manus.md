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

Not run while writing this page. The first step needs root. The steps come
from the [Manus device page](https://nvidia.github.io/IsaacCapture/main/device/hand_tracking/manus.html).

## Run it

```bash
python -m isaaccapture_examples.teleop_viz --view hand --input manus
```

Not verified. The plugin was not built on the test machine, where this
command exits with status 2 and names the plugin (2026-11-22 at
`b88939098`).

## What to expect

The status line shows a glove with data as `hand_left=Y/26`, and the browser
draws the hand at the wrist pose that the plugin chose.
