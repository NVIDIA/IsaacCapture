<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Haptikos gloves (`--view hand --input haptikos`)

The `haptikos_hands_plugin` plugin combines the hand data of the Haptikos
Core App with the controller poses and injects the joints into the OpenXR
hand layer.

## What it needs

- Linux, the Haptikos exoskeletons, and the Haptikos Core App running.
- A connected headset whose controllers sit in the mounts on the
  exoskeletons. The vendor tested Meta Quest headsets.
- The plugin and the Haptikos API, which are not in the wheel. Copy the
  `HaptikosCpp_API_Shared` folder of the Haptikos API into
  `src/plugins/haptikos/` so that CMake finds `HaptikosAPI`, then:

```bash
cmake -B build -DENABLE_CLANG_FORMAT_CHECK=OFF
cmake --build build --parallel 4
cmake --install build
```

Not run while writing this page. The steps come from the
[Haptikos device page](https://nvidia.github.io/IsaacCapture/main/device/hand_tracking/haptikos.html).

## Run it

```bash
python -m isaaccapture_examples.teleop_viz --view hand --input haptikos
```

Not verified. The plugin was not built on the test machine, where this
command exits with status 2 and names the plugin (2026-11-22 at
`cf68d3d20`).

The status line shows a glove with data as `hand_left=Y/26`. The gloves, the
Core App, and the controllers must all be active for data to flow.
