<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Wuji glove (`--view hand --input wuji`)

The `wuji_glove_plugin` plugin reads the glove through the wuji SDK and
injects the joints into the OpenXR hand layer.

## What it needs

- Linux, x86_64 or aarch64, with the Wuji data glove.
- A connected headset. The glove reports joints relative to the wrist, and
  the plugin places them at a wrist pose from optical hand tracking or from
  a controller. `WUJI_GLOVE_WRIST_SOURCE` picks the source.
- The plugin and the wuji SDK, which are not in the wheel:

```bash
./src/plugins/wuji_glove/install.sh   # downloads the SDK, builds and installs the plugin
```

Not run while writing this page. A manual build passes
`-DBUILD_PLUGIN_WUJI_GLOVE=ON` and ends with `cmake --install build`. See the
[Wuji glove device page](https://nvidia.github.io/IsaacCapture/main/device/hand_tracking/wuji_glove.html).

## Run it

```bash
python -m isaaccapture_examples.teleop_viz --view hand --input wuji
```

Not verified. The plugin was not built on the test machine, where this
command exits with status 2 and names the plugin (2026-11-22 at
`cf68d3d20`).

## What to expect

The status line shows a glove with data as `hand_left=Y/26`, and the browser
draws the hand at the wrist pose that the plugin chose.
