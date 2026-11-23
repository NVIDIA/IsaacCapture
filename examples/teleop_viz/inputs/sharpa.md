<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sharpa AvatarExo glove (`--view hand --input sharpa`)

The `avatar_hand_plugin` plugin reads the gloves through avatar-sdk and
injects the joints into the OpenXR hand layer. The example starts it with
`--datasets=human`.

## What it needs

- Linux x86_64 and the gloves, connected through their USB dongle.
- The plugin and avatar-sdk, which are not in the wheel:

```bash
./src/plugins/sharpa_avatar/install_avatar_sdk.sh
cmake -B build -DBUILD_PLUGIN_SHARPA_AVATAR=ON -DAVATAR_SDK_ROOT=/opt/avatar-sdk
cmake --build build --parallel
cmake --install build
```

Not run while writing this page. The steps come from the
[plugin README](../../../src/plugins/sharpa_avatar/README.md).

## Run it

```bash
python -m isaaccapture_examples.teleop_viz --view hand --input sharpa --hand-frame upright
```

Not verified. The plugin was not built on the test machine, where this
command exits with status 2 and names the plugin (2026-11-22 at
`b88939098`).

## What to expect

The gloves report no wrist pose in the world. `--hand-frame upright` draws
each hand on its wrist with the fingers up, the left hand beside the right.
The status line shows a glove with data as `hand_left=Y/26`.
