<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Wuji glove (`--view hand --input wuji`)

The `wuji_glove_plugin` plugin reads the glove through the wuji SDK and
injects the joints into the OpenXR hand layer.

## What it needs

- Linux, x86_64 or aarch64, with the Wuji data glove on the same LAN as
  the host. The glove's adapter has an Ethernet port, and the glove keeps a
  static address and takes none from DHCP. The host port it is cabled to
  needs a static address in the glove's subnet, and a host firewall has to
  let UDP from that subnet in. See "Network" below.
- A connected headset. The glove reports joints relative to the wrist, and
  the plugin places them at a wrist pose from optical hand tracking or from
  a controller. `WUJI_GLOVE_WRIST_SOURCE` picks the source.
- The plugin and the wuji SDK, which are not in the wheel:

```bash
./src/plugins/wuji_glove/install.sh   # downloads the SDK, builds and installs the plugin
```

Ran 2026-11-23 at `def637849` with `WUJI_SDK_C_DIR` set to an SDK that was already
downloaded and extracted, so the script's own download did not run. A manual
build passes `-DBUILD_PLUGIN_WUJI_GLOVE=ON` and ends with
`cmake --install build`. See the
[Wuji glove device page](https://nvidia.github.io/IsaacCapture/main/device/hand_tracking/wuji_glove.html).

## Run it

```bash
python -m isaaccapture_examples.teleop_viz --view hand --input wuji
```

Ran 2026-11-25 with `--headset` on a PICO 4 Ultra and one right glove. At
`212f6cf25` the fingers on the panel followed the glove, the loop ran at
52 Hz, and the recording replayed to `eof`. At `d2d1bda27` the browser and
the panel showed the hand together. Without `--headset`, at `04a9e4f01`, the
hand in the browser followed the glove at 60 Hz, and the glove connected
before the headset was worn. With the plugin not built, the command
exits with status 2 and names the plugin (2026-11-22 at `b88939098`).

## Network

On the test machine the right glove answered at `192.168.1.101`, and the
host port had `192.168.1.50/24` with no gateway. The plugin finds a glove by
a scan. With `ufw` on, the scan found nothing until this rule was added,
where `eno2np1` is the port the glove is on:

```bash
sudo ufw allow in on eno2np1 proto udp from 192.168.1.0/24
```

Until the plugin logs `connected <serial> (left|right)`, the run draws the
headset's own hand tracking (2026-11-23 at `def637849`, with the glove
unreachable).

## What to expect

The status line shows a glove with data as `hand_right=21/26`: the glove
reports 21 joints. The browser draws the hand at the wrist pose that the
plugin chose. A glove that connects before the headset is worn has no wrist
pose yet and is drawn at the origin of the tracking space, then moves to
the wrist.
