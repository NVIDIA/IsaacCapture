<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Noitom mocap suit (`--view body --input noitom`)

The `noitom_mocap` plugin reads the suit from Axis Studio or the Noitom Data
Server through MocapApi and publishes the body in the 24-joint layout.

## What it needs

- A Noitom suit, with Axis Studio or the Noitom Data Server running.
- The CloudXR runtime. The body data does not come from the headset.
- The plugin, which is not in the wheel. Set `--host` and `--port` in
  `src/plugins/noitom_mocap/plugin.yaml` to the TCP endpoint of the data
  server, then:

```bash
cmake -B build -DBUILD_PLUGIN_NOITOM_MOCAP=ON   # downloads the MocapApi SDK
cmake --build build --target noitom_mocap_plugin --parallel
cmake --install build
```

Not run while writing this page. The steps come from the
[plugin README](../../../src/plugins/noitom_mocap/README.md).

## Run it

```bash
python -m isaaccapture_examples.teleop_viz --view body --input noitom --hand-input none
```

Not verified. The plugin was not built on the test machine, where this
command exits with status 2 and names the plugin (2026-11-22 at
`cf68d3d20`).

## What to expect

The status line shows a body with data as `body=Y/24`. Drop
`--hand-input none` to also draw hands from the headset's hand tracking.
