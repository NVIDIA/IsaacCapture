<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

<a id="remote-device-bridge"></a>

# Remote Device Bridge

The **remote device bridge** lets a device plugin run on a different machine
than the Isaac Capture session. `remote_device_bridge` pushes the plugin’s
data into the session on its behalf, so the session reads it as if the plugin
were local.

On this page the *Isaac Capture session* is the application that reads device
data, for example one built on [Teleop Session](../teleop/teleop_session.md), together with
the runtime it uses. The *workstation* runs the Isaac Capture session, and the
*device machine* is the machine the device is attached to. *Schema samples*
are the FlatBuffer samples a plugin pushes through its session’s schema
channel; device data other than hand joints travels this way.

[![Two device plugins started with --remote, each on its own device machine, each opening one connection to remote_device_bridge on the workstation, which runs one child process per plugin. Each child process pushes its plugin's data into the Isaac Capture session, as a plugin in local mode would.](../_images/remote-device-bridge-overview.svg)](../_static/remote-device-bridge-overview.svg)

Each device plugin runs with `--remote=<host>` on its device machine and
opens one connection to `remote_device_bridge`, which you start on the
workstation (`<host>`). The bridge runs one child process per plugin; the
child pushes that plugin’s data into the Isaac Capture session, as the
plugin would itself in local mode (dashed box). Each connection carries hand
joints and schema samples to the bridge and, for a plugin that asks for
them, wrist poses back.

<a id="architecture"></a>

## Architecture

| Role                                    | Software                                                                                                                                   | What it does                                                                                               |
|-----------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------|
| **Device plugin** (device machine)      | A plugin started with `--remote`, such as `manus_hand_plugin`                                                                              | Reads the device, sends its samples to the bridge, and receives wrist<br/>poses back.                      |
| **Bridge** (workstation)                | `remote_device_bridge`                                                                                                                     | Listens for plugins and starts one bridge child process per plugin.                                        |
| **Isaac Capture session** (workstation) | An OpenXR application, for example one built on<br/>[Teleop Session](../teleop/teleop_session.md), and the runtime it uses | Receives the pushed samples, provides the wrist poses, and reads the<br/>data as if the plugin were local. |

The bridge is a standalone executable, not a device plugin: start it by hand,
or from your own service, before the plugins.

A plugin offers the bridge through its `--remote` option; see
[Supported devices](#supported-devices) for the plugins that have it and
[Add --remote to a plugin](#remote-device-bridge-add-remote) to add it to yours.

#### NOTE
The transport is plain TCP, meant for a local network and for testing; it
has no authentication or encryption, so use it on a network you trust. The
transport sits behind an interface in the code, so it can be replaced, on
both the bridge and the plugin side, with one that meets a deployment’s
performance and security needs.

> ##### On this page
> 
> * [Remote Device Bridge](#remote-device-bridge)
>   * [Architecture](#architecture)
>   * [Build and install](#build-and-install)
>   * [Quick start](#quick-start)
>   * [Supported devices](#supported-devices)
>   * [Add `--remote` to a plugin](#add-remote-to-a-plugin)
>   * [Troubleshooting](#troubleshooting)

<a id="build-and-install"></a>

## Build and install

Build both machines from the same source, as both ends need the same protocol
version. The bridge and `--remote` are built on Linux only. The CMake option
`BUILD_PLUGIN_REMOTE_DEVICE_BRIDGE` (default `ON`) builds the bridge, the
library behind a plugin’s `--remote` option, and
`remote_hand_sender_synthetic`. See [Build from Source](../development/build_from_source/index.md)
for the prerequisites.

On the workstation, from the repository root:

```bash
cmake -S . -B build
cmake --build build --target remote_device_bridge remote_hand_sender_synthetic -j
cmake --install build --component remote_device_bridge
```

The bridge lands in
`install/plugins/remote_device_bridge/`; `remote_hand_sender_synthetic`
stays in `build/bin/`.

On the device machine, build and install the plugin as its device page
describes. For MANUS, `cmake --install build --component manus` installs
`install/plugins/manus/manus_hand_plugin`. The default build includes
`--remote`.

<a id="quick-start"></a>

## Quick start

**Step 1 — Start the bridge on the workstation**

Start the runtime as described on the [CloudXR Service](cloudxr.md#dedicated-cloudxr-runtime) page, and source its `cloudxr.env` in the
bridge’s shell as described in [Load CloudXR environment variables](cloudxr.md#load-cloudxr-environment-variables). The
bridge reads no environment variables of its own, but the OpenXR session it
opens for each plugin needs the ones `cloudxr.env` sets. From the repository
root:

```bash
./install/plugins/remote_device_bridge/remote_device_bridge
```

The bridge listens on port 47500 on all IPv4 interfaces. Run
`remote_device_bridge --help` for its options;
[src/plugins/remote_device_bridge/README.md](https://github.com/NVIDIA/IsaacCapture/blob/main/src/plugins/remote_device_bridge/README.md) also gives their limits
and the address format.

**Step 2 (optional) — Check the bridge without hardware**

`remote_hand_sender_synthetic` stands in for a hand plugin and connects to
`127.0.0.1:47500` by default. Run it in a second terminal on the
workstation while the bridge keeps running; no headset is needed:

```bash
./build/bin/remote_hand_sender_synthetic --duration-s=30
```

The status line appears in the bridge’s terminal; see **What healthy looks
like**.

**Step 3 — Start the plugin on the device machine**

Give `--remote` the workstation’s address (`192.0.2.10` here):

```bash
./install/plugins/manus/manus_hand_plugin --remote=192.0.2.10:47500
```

Write `--remote=<address>`: a space-separated value is not recognized.

**What healthy looks like**

Every 5 s the bridge logs one status line per plugin. With
`remote_hand_sender_synthetic` (two hands at 90 Hz, no headset) a line
reads as follows, without the usual prefix of time, level, logger and process
ID:

```text
[bridge c1] 5s: rx hand=900 schema=0 | applied=900 coalesced=0 stale=0 queue_max=2 | tx wrist=900 | age_ms p50=0.1 p99=0.4 max=3.3 | rtt_ms min=0.0 last=0.0 | offset_ms=0.001 clock=two-way
```

Trouble shows as a `stale` count above 0 on line after line, or as
`clock=one-way` while the bridge runs with the default `--clock-source`.
[src/plugins/remote_device_bridge/README.md](https://github.com/NVIDIA/IsaacCapture/blob/main/src/plugins/remote_device_bridge/README.md) explains every field.

<a id="supported-devices"></a>

## Supported devices

| Device                                                      | Plugin              | What is carried                         | Notes                                                                |
|-------------------------------------------------------------|---------------------|-----------------------------------------|----------------------------------------------------------------------|
| [MANUS Gloves](../device/hand_tracking/manus.md) | `manus_hand_plugin` | Hand joints and sensor (schema) samples | Wrist poses come from the headset or controllers on the workstation. |

Known limitations:

- Remote mode carries no haptic feedback.
- A left or right hand is accepted from one plugin at a time.
- The plugin does not reconnect after the bridge stops; restart it.
- The bridge and `--remote` run on Linux only.

<a id="remote-device-bridge-add-remote"></a>

<a id="add-remote-to-a-plugin"></a>

## Add `--remote` to a plugin

This section is for plugin authors who want to give their own plugin a
`--remote` option. These steps follow the MANUS plugin;
[src/plugins/remote_device_bridge/README.md](https://github.com/NVIDIA/IsaacCapture/blob/main/src/plugins/remote_device_bridge/README.md) lists the build
limits.

1. Create the plugin’s session through a `core::PluginSessionFactory`
   instead of constructing `core::OpenXRSession` directly, as
   [src/plugins/manus/core/manus_hand_tracking_plugin.cpp](https://github.com/NVIDIA/IsaacCapture/blob/main/src/plugins/manus/core/manus_hand_tracking_plugin.cpp) does.
2. In the executable’s `main.cpp` ([src/plugins/manus/app/main.cpp](https://github.com/NVIDIA/IsaacCapture/blob/main/src/plugins/manus/app/main.cpp)),
   accept `--remote=<host>[:<port>]`, parse it with
   `remote_plugin_session::parse_remote` before the plugin starts, and pass
   `remote_plugin_session::make_remote_plugin_session_factory` instead of the
   local factory.
3. In the executable’s `CMakeLists.txt`
   ([src/plugins/manus/app/CMakeLists.txt](https://github.com/NVIDIA/IsaacCapture/blob/main/src/plugins/manus/app/CMakeLists.txt)), link
   `Teleop::remote_plugin_session` and define a compile flag only when that
   target exists. Put the code of step 2 under that flag, and stop with an
   error when `--remote` is given without it.

The remote session carries hand-tracking pushes, schema pushes and wrist
poses. Its pull channel exposes no trackers, so a plugin that reads trackers of
the workstation cannot use them over the bridge.

<a id="troubleshooting"></a>

## Troubleshooting

Quoted messages are the identifying part of each log line.

| Symptom                                                                                                                                           | Resolution                                                                                                                                                                                                                                                                                                      |
|---------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| The plugin logs `ignoring unknown argument '--remote'` and<br/>`ignoring unknown argument '192.0.2.10:47500'`; the bridge logs no<br/>connection. | `--remote` was given with a space. The plugin ignores it and runs in<br/>local mode. Use `--remote=192.0.2.10:47500`.                                                                                                                                                                                           |
| The application shows no hand movement, while the bridge’s status<br/>line shows `applied` above 0.                                               | The runtime has no wrist pose, so the MANUS plugin marks the joints as<br/>not tracked (see Wrist poses in<br/>[src/plugins/remote_device_bridge/README.md](https://github.com/NVIDIA/IsaacCapture/blob/main/src/plugins/remote_device_bridge/README.md)). Connect a<br/>headset or controllers to the runtime. |
| `stale` stays above 0 on every bridge status line.                                                                                                | Samples reach the bridge, or wait for a push, longer than<br/>`--max-sample-age-ms`; `age_ms` shows how long. Use a faster or<br/>less loaded link, or raise `--max-sample-age-ms`.                                                                                                                             |
| The plugin logs `RemotePluginSession: the session with the bridge is lost: <reason>`<br/>and exits.                                               | The bridge stopped or the link failed. The plugin does not reconnect:<br/>start the bridge, then restart the plugin.                                                                                                                                                                                            |
| The plugin logs `bridge rejected the session: plugin session creation failed: Environment variable NV_CXR_RUNTIME_DIR is not set`.                | The bridge’s shell did not source `cloudxr.env`. Source it, restart<br/>the bridge, then restart the plugin.                                                                                                                                                                                                    |
| The plugin logs `bridge rejected the session: plugin session creation failed: Failed to create OpenXR instance: -51`.                             | The runtime that `cloudxr.env` points to is not running. Start it<br/>as in Quick start, then restart the plugin.                                                                                                                                                                                               |
| The plugin logs `bridge rejected the session: bridge full`.                                                                                       | `--max-clients` plugins are already connected. Stop one, or restart<br/>the bridge with a larger `--max-clients`; then restart the refused<br/>plugin.                                                                                                                                                          |
| The plugin logs `TcpSocket::connect(192.0.2.10:47500) failed: connect timed out`.                                                                 | A firewall on the workstation drops the bridge port, or the address<br/>reaches no machine. Allow `47500/tcp`, or the `--listen` port, as in<br/>[4. Whitelist ports for Firewall](../teleop/quick_start.md#whitelist-firewall-ports), then restart the plugin.                              |
| The plugin logs `TcpSocket::connect(192.0.2.10:47500) failed: connect: Connection refused`.                                                       | No bridge listens on that address and port. Start the bridge, then<br/>restart the plugin with the port in the bridge’s `listening on`<br/>line.                                                                                                                                                                |
| The plugin logs `peer speaks protocol version`.                                                                                                   | The plugin and the bridge come from different source versions. Rebuild<br/>both from the same source.                                                                                                                                                                                                           |
| The bridge logs `channel <id> refused: schema '<id>' sample size <n> bytes exceeds bridge cap <cap> bytes; channel refused`.                      | The plugin’s schema samples are larger than `--max-schema-bytes`.<br/>Reduce the plugin’s maximum sample size; samples above the default<br/>are not known to work.                                                                                                                                             |
| The plugin stops with `ManusHandPlugin: --remote requires a build with BUILD_PLUGIN_REMOTE_DEVICE_BRIDGE=ON`.                                     | The plugin was built without the bridge library. Configure with<br/>`-DBUILD_PLUGIN_REMOTE_DEVICE_BRIDGE=ON` on Linux and rebuild.                                                                                                                                                                              |
| The bridge logs `channel <id> refused: hand <side> is already owned by`.                                                                          | Another plugin, through the bridge or locally on the workstation,<br/>already pushes that hand. Stop it, then restart this plugin.                                                                                                                                                                              |
| The plugin stops with `ManusHandPlugin: --remote cannot be combined with the 'haptic' data set; use --datasets=human,sensors`.                    | Leave out `--datasets`, or use `--datasets=human,sensors`.                                                                                                                                                                                                                                                      |
| The bridge stops with `TcpSocket::listen(0.0.0.0:47500) failed: bind: Address already in use`.                                                    | Another bridge or program holds the port. Stop it, or pick another<br/>port with `--listen`.                                                                                                                                                                                                                    |
