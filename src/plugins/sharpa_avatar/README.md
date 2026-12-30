<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 Avatar SDK contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sharpa AvatarExo Glove

C++ plugin that connects Sharpa AvatarExo Gloves to Isaac Capture. It publishes
OpenXR hand poses and glove joint state, and consumes inbound haptic commands.

The plugin talks to the gloves directly, so do not run `avatar-backend` or
Avatar Desktop at the same time.

```text
gloves -> avatar_hand_plugin -> OpenXR / DeviceIO
```

The visualization example is separate:
[`examples/devices/sharpa_avatar`](../../../examples/devices/sharpa_avatar/README.md).

## Prerequisites

- Linux x86_64 (Ubuntu 22.04)
- A built Isaac Capture checkout
- Sharpa AvatarExo Gloves connected wirelessly through the USB dongle

`install_avatar_sdk.sh` retrieves a pinned production `avatar-sdk` version from Sharpa's
signed production APT repository, without selecting the `avatar-sdk-dev` or
`avatar-sdk-beta` channels. To move to another release, bump
`production_version` in `install_avatar_sdk.sh`. The SDK remains external; its
headers, libraries, and data are not copied into this repository or the plugin
installation.

## Install

Install the pinned SDK dependency first if it is not already present:

```bash
./src/plugins/sharpa_avatar/install_avatar_sdk.sh
```

Then use the canonical top-level CMake workflow from the Isaac Capture root.
With a custom SDK location, replace `/opt/avatar-sdk` below:

```bash
cmake -B build \
  -DBUILD_PLUGIN_SHARPA_AVATAR=ON \
  -DAVATAR_SDK_ROOT=/opt/avatar-sdk
cmake --build build --parallel
cmake --install build
```

If a development or beta SDK is already installed, the dependency installer
stops instead of replacing it implicitly. Remove that package explicitly before
installing production. CMake verifies the SDK by calling
`install_avatar_sdk.sh --check`: the default root must hold the pinned
production package, while a custom root is checked for a complete tree and only
warns on a non-production build.

CMake is Linux-only for this plugin. The SDK root comes from
`-DAVATAR_SDK_ROOT`, then `$AVATAR_SDK_ROOT`, then `/opt/avatar-sdk`.
`-DBUILD_PLUGIN_SHARPA_AVATAR=ON` without a usable SDK under the selected root
skips the plugin and the rest of Isaac Capture still configures.

Install the device rules once on the host, then unplug and reconnect the glove
or dongle:

```bash
./src/plugins/sharpa_avatar/install_udev_rules.sh
```

udev does not run inside containers, so this command must run on the host.
The plugin follows the Sharpa host application layout and uses the SDK,
configuration, and runtime assets directly from the selected SDK root
(`AVATAR_SDK_ROOT`, default `/opt/avatar-sdk`). The supported workflow uses the
USB dongle for a wireless glove connection. This plugin does not accept a
`--transport` option and must not run concurrently with `avatar-backend` or
Avatar Desktop.

## Run

`TeleopSession` launches the installed binary through `plugin.yaml`. To start
it yourself after CloudXR is up, load the runtime environment in the same
shell first:

```bash
source ~/.cloudxr/run/cloudxr.env
./install/plugins/sharpa_avatar/avatar_hand_plugin
```

## Published data

| Device or collection | Contents |
|---|---|
| `/hand/left`, `/hand/right` | OpenXR 26-joint hand poses from Avatar HUMAN data |
| `avatar_raw_left`, `avatar_raw_right` | RAW 22-DoF joint state |
| `avatar_robot_left`, `avatar_robot_right` | ROBOT 22-DoF joint state |
| `avatar_glove_haptic` | Per-finger vibration commands |

The gloves do not provide a world-space wrist pose. Downstream consumers that
need a display frame (the example) place both skeletons locally; a headset
wrist source is used when one is available.

## Health reporting

When launched by `TeleopSession`, the plugin reports three independent layers:

- `/transport/dongle`: physical USB enumeration combined with the Avatar SDK
  transport connection state.
- `/glove/{left,right}`: SDK inventory, current ingress, firmware diagnostics,
  and haptic command errors for each physical glove.
- The HUMAN, RAW, and ROBOT manifest paths: per-dataset sample freshness and
  `fetch_data()` errors.

A failed SDK inventory refresh makes glove and dataset health unknown; cached
rows are not republished as newly healthy. A successfully refreshed inventory
row remains the same physical glove while `online=false`, allowing the SDK's
short reconnect path to recover it. Outputs are withdrawn after three seconds
without ingress and recreated on the next fresh sample. The timeout uses
`std::chrono::steady_clock` and is unaffected by wall-clock adjustments.

## Troubleshooting

| Symptom | Resolution |
|---|---|
| Avatar SDK installation fails | Check access to Sharpa's production APT endpoint and rerun `install_avatar_sdk.sh` |
| CMake skipped the Sharpa AE Glove plugin | The SDK is missing; run `install_avatar_sdk.sh` and reconfigure with `-DBUILD_PLUGIN_SHARPA_AVATAR=ON` |
| CMake rejected the Avatar SDK | Install the pinned production package with `install_avatar_sdk.sh`, or point `AVATAR_SDK_ROOT` at a complete SDK tree |
| USB dongle is not detected | Run `install_udev_rules.sh` on the host, then unplug and reconnect the dongle |
| CMake 3.24 or newer is required | Install a newer CMake in the Isaac Capture environment and rerun the configure/build/install commands above |
| Plugin binary is not found | Build and install the plugin through the top-level CMake workflow above |
| Hand and joint streams stay offline | Power on the gloves and stop any other process using the Avatar SDK |
| No vibration | Keep `haptic` in `--datasets` and close a fingertip toward the thumb |
