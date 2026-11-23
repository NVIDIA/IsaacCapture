<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Xsens MVN suit (`--view body --input xsens`)

MVN Studio streams the body over UDP in the 24-joint layout, and the
`xsens_full_body` plugin republishes it. The plugin needs no vendor SDK.

## What it needs

- An Xsens suit and MVN Studio. In MVN Studio, open the network streamer,
  pick the "Isaac Teleop" preset, and tick the destination row.
- The stream must reach this machine on UDP port 9764 at 127.0.0.1. The
  installed `plugin.yaml` binds the plugin to loopback. For a suit that
  streams from another host, change `--address` in
  `src/plugins/xsens_full_body/plugin.yaml` and install again.
- The CloudXR runtime. The body data does not come from the headset.
- The plugin, which is not in the wheel. A source build on Linux with
  `-DBUILD_PLUGINS=ON`, the default, builds it, and `cmake --install build`
  puts it in `install/plugins`.

## Run it

```bash
python -m isaaccapture_examples.teleop_viz --view body --input xsens --hand-input none
```

Started with no headset attached and no suit, started the plugin, ran 30
frames, and exited 0 (2026-11-22 at `cf68d3d20`). Not verified with a suit.

## What to expect

The status line shows a body with data as `body=Y/22`. MVN has no finger
tracking, so the two hand joints are invalid and 22 of 24 is correct. The
[plugin README](../../../src/plugins/xsens_full_body/README.md) explains the
stream and its failure modes.
