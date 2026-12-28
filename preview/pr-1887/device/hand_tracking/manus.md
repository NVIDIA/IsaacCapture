<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

<a id="manus-gloves"></a>

# MANUS Gloves

A Linux-only plugin for integrating [MANUS](https://www.manus-meta.com/) gloves
into the Isaac Capture framework. It provides full hand-joint tracking via the
Manus SDK and injects the resulting poses into the OpenXR hand-tracking layer so
any downstream retargeter can consume them transparently. Optionally it also
publishes Manus flex-sensor (RawDeviceData) tip poses as `JointSe3PoseOutput`
tensors and consumes inbound haptic commands for vibration gloves.

> ##### On this page
> 
> * [Components](#components)
> * [Prerequisites](#prerequisites)
> * [Installation](#installation)
>   * [Step 1: grant the host access to the Manus dongle (one-time)](#step-1-grant-the-host-access-to-the-manus-dongle-one-time)
>   * [Step 2: build the SDK and plugin](#step-2-build-the-sdk-and-plugin)
>   * [Manual installation (fallback only)](#manual-installation-fallback-only)
> * [Running the Plugin](#running-the-plugin)
>   * [1. Start the CloudXR runtime and load its environment](#start-the-cloudxr-runtime-and-load-its-environment)
>   * [2. Verify with the CLI tool](#verify-with-the-cli-tool)
>   * [3. Run the plugin](#run-the-plugin)
>   * [4. Load glove calibration files (optional)](#load-glove-calibration-files-optional)
> * [Data paths](#data-paths)
>   * [Human (OpenXR hand injection)](#human-openxr-hand-injection)
>   * [Sensors (flex tips via SchemaPusher)](#sensors-flex-tips-via-schemapusher)
>   * [Haptic (inbound vibration)](#haptic-inbound-vibration)
> * [Wrist Positioning — Controllers vs Optical Hand Tracking](#wrist-positioning-controllers-vs-optical-hand-tracking)
>   * [Controller offsets](#controller-offsets)
> * [Troubleshooting](#troubleshooting)
> * [License](#license)

<a id="components"></a>

## Components

- **Core library** (`manus_plugin_core`) — wraps the Manus SDK
  (`libIsaacTeleopPluginsManus.so`) and exposes per-joint tracking data.
- **Plugin executable** (`manus_hand_plugin`) — the main plugin binary that
  integrates with the Teleop system via CloudXR / OpenXR.
- **CLI tool** (`manus_hand_tracker_printer`) — a standalone diagnostic tool
  that prints tracked joint data to the terminal and opens a real-time
  **MANUS Data Visualizer** window showing the hand skeleton from two orthographic
  views per hand.
- **Calibration worker** (`manus_glove_calibrator`) — runs the Manus SDK glove
  calibration for the browser calibration example and exports MCAL files.

<a id="prerequisites"></a>

## Prerequisites

- **Linux** — x86_64 or aarch64 (tested on Ubuntu 22.04 / 24.04).
- **Manus SDK** for Linux — downloaded automatically by the install script.
- **System dependencies** — the install script installs required packages automatically.

<a id="installation"></a>

## Installation

MANUS access has two halves: **device permissions** (kernel/udev, lives on the
host) and **SDK + plugin build** (lives wherever you build, typically a
container). The two scripts below split along that line.

<a id="step-1-grant-the-host-access-to-the-manus-dongle-one-time"></a>

### Step 1: grant the host access to the Manus dongle (one-time)

Run this **on the host machine**, not inside a container. udev rules are
processed by `systemd-udevd`, which does not run inside Docker — so
installing rules from a container has no effect. From the repository root:

```bash
./src/plugins/manus/install_udev_rules.sh
# then unplug + replug the Manus dongle
```

If you’re using the Isaac ROS dev container (`isaac_ros run_dev`), it
bind-mounts `/dev/bus/usb` from the host, so once the host has the rules
applied the container will see the dongle with the right permissions.

<a id="step-2-build-the-sdk-and-plugin"></a>

### Step 2: build the SDK and plugin

Run this from the repository root wherever you build Isaac Capture: on a host
that has the [source-build prerequisites](../../development/build_from_source/index.md),
or inside a build container such as the Isaac ROS dev container:

```bash
./src/plugins/manus/install_manus.sh
```

Pass `--build-dir <path>` to reuse a non-default top-level CMake build
directory.

The script will:

1. Install the required system packages for MANUS Core Integrated.
2. Download MANUS SDK v3.2.1.
3. Extract and place the SDK for the host architecture in the correct location.
4. Build the plugin and the diagnostic tool.

When run inside a container, `install_manus.sh` skips the udev step and
reminds you to run `install_udev_rules.sh` on the host. Pass `--container`
when the build environment does not expose standard container markers, such as
during a Docker BuildKit build.

<a id="manual-installation-fallback-only"></a>

### Manual installation (fallback only)

Steps 1 and 2 above are the supported path — most users should never need
this section. Only follow it if `install_manus.sh` fails (for example, the
SDK download is unreachable from your network) and you need to place the SDK
by hand.

1. Download the MANUS Core SDK from
   [MANUS Downloads](https://docs.manus-meta.com/3.2.1/Resources/).
2. From `C++/SDKClient/ManusSDK` in the archive, place `include/` and the
   library for your architecture (`lib/amd64/libManusSDK-amd64.so` or
   `lib/aarch64/libManusSDK-aarch64.so`, renamed to `lib/libManusSDK.so`)
   into a `ManusSDK` folder inside `src/plugins/manus/`, or point CMake at a
   different path by setting `MANUS_SDK_ROOT`.
3. Follow the
   [MANUS Getting Started guide for Linux](https://docs.manus-meta.com/3.2.1/Plugins/SDK/Linux/)
   to install the dependencies and configure device permissions.

Expected directory layout after placing the SDK:

```text
src/plugins/manus/
  app/
    main.cpp
  core/
    manus_hand_tracking_plugin.cpp
    inc/
      manus/
        manus_glove_collection.hpp
        manus_hand_tracking_plugin.hpp
  tools/
    manus_hand_tracker_printer.cpp
  ManusSDK/        <-- placed here
    include/
    lib/
      libManusSDK.so
```

Then, after the [source-build prerequisites](../../development/build_from_source/index.md),
build from the root:

```bash
cmake -S . -B build
cmake --build build --target manus_hand_plugin manus_hand_tracker_printer manus_glove_calibrator -j
cmake --install build --component manus
```

<a id="running-the-plugin"></a>

## Running the Plugin

<a id="start-the-cloudxr-runtime-and-load-its-environment"></a>

### 1. Start the CloudXR runtime and load its environment

The MANUS plugin connects to the Teleop session through the CloudXR / OpenXR
runtime, so the runtime must be running and its environment sourced in the
shell that launches the plugin.

Start the CloudXR runtime. It runs as a background service that outlives
this shell, until you stop it with `python -m isaaccapture.cloudxr.service stop`:

```bash
python -m isaaccapture.cloudxr.service start --accept-eula
```

In the shell you will use to run the plugin, source the environment file
that the runtime writes on startup. This points the OpenXR loader at CloudXR:

```bash
source ~/.cloudxr/run/cloudxr.env
```

See [CloudXR Service](../../references/cloudxr.md#dedicated-cloudxr-runtime) for the full CloudXR service setup,
including EULA acceptance, and [4. Whitelist ports for Firewall](../../teleop/quick_start.md#whitelist-firewall-ports) in the Quick
Start for firewall configuration.

<a id="verify-with-the-cli-tool"></a>

### 2. Verify with the CLI tool

Verify that the gloves are working using the CLI tool. It runs from the build
tree, while the plugin in the next step runs from the install tree; both come
from the same build:

```bash
./build/bin/manus_hand_tracker_printer
```

The tool prints joint positions to the terminal and opens a **MANUS Data
Visualizer** window showing a top-down and side view of each hand.

<a id="run-the-plugin"></a>

### 3. Run the plugin

The plugin is installed to the `install` directory. Ensure the CLI tool is
not running when you launch the plugin — only one process can hold the Manus
SDK connection at a time.

```bash
./install/plugins/manus/manus_hand_plugin
```

By default the plugin enables human hand injection, flex-sensor push, and
haptic read. Restrict datasets with `--datasets=` (comma-separated):

```bash
./install/plugins/manus/manus_hand_plugin --datasets=human,sensors,haptic
./install/plugins/manus/manus_hand_plugin --datasets=human          # skeleton only
./install/plugins/manus/manus_hand_plugin --datasets=sensors        # flex sensors only
```

`--remote=<host>[:<port>]` sends the glove data over TCP to a
`remote_device_bridge` on the machine with the OpenXR runtime, instead of
pushing to a runtime on this machine; without `:port` the plugin dials the
bridge’s default port. `--remote` is part of the default build on Linux; on
other systems, or with `BUILD_PLUGIN_REMOTE_DEVICE_BRIDGE` off, the plugin
stops when it is given. In that mode only the `human` and `sensors`
datasets are available, and they are the default; `--datasets=` naming
`haptic` is rejected. The plugin treats the bridge as it treats a local
runtime: if the session cannot start (no bridge answers, or the bridge
refuses it), it logs a warning and keeps running without pushing (started by
TeleopSession, with `--plugin-root-id`, it stops instead). If the bridge
goes away later, the plugin logs `the session with the bridge is lost:
<reason>` and exits with status 1 at its next hand or sensor push; as with a
lost local runtime, while it has no glove data to push it keeps running.
See [Remote Device Bridge](../../references/remote_device_bridge.md) for building, starting and running
the bridge.

<a id="load-glove-calibration-files-optional"></a>

### 4. Load glove calibration files (optional)

The plugin can apply a Manus glove calibration (MCAL) file to each glove when
MANUS Core reports that glove. Pass each file with `=`; the plugin ignores
the space-separated form:

```bash
./install/plugins/manus/manus_hand_plugin \
   --left-calibration=/path/to/left.mcal \
   --right-calibration=/path/to/right.mcal
```

Either flag can be used alone. A file that cannot be read stops the plugin at
startup with `Failed to open Manus calibration file: <path>`. A file that
MANUS Core rejects is logged as `Failed to apply <side> glove calibration file`
and that glove is reported as calibration failed.

To record MCAL files, run the browser calibration page in
[examples/manus_calibration/README.md](https://github.com/NVIDIA/IsaacCapture/blob/main/examples/manus_calibration/README.md). Its worker,
`manus_glove_calibrator`, is installed next to the plugin in
`./install/plugins/manus/`.

<a id="data-paths"></a>

## Data paths

<a id="human-openxr-hand-injection"></a>

### Human (OpenXR hand injection)

The Manus raw skeleton stream is mapped to 26 OpenXR hand joints and pushed
through `HandInjector` (requires `XR_NVX1_device_interface_base`). Downstream
hosts consume hands via `HandsSource` as with any other hand-tracking plugin.

<a id="sensors-flex-tips-via-schemapusher"></a>

### Sensors (flex tips via SchemaPusher)

When gloves report at least five RawDeviceData flex sensors, the plugin pushes
a `JointSe3PoseOutput` (tensor id `joint_se3_pose`) on:

- `manus_sensors_left`
- `manus_sensors_right`

Each frame is stamped `type = JointType.HAND_RAW` and carries the five
fingertips keyed by `JointName`
(`HAND_RAW_THUMB_TIP` .. `HAND_RAW_LITTLE_TIP`), position in meters and
orientation as an xyzw quaternion, in the Manus SDK frame after the plugin’s
VUH coordinate setup. A joint absent from a frame is not tracked. Poses are raw
Manus flex transforms; hosts that mask against a re-framed skeleton must apply
their own sensor-pose processing.

This path requires CloudXR tensor **push** extensions
(`XR_NVX1_push_tensor` and `XR_NVX1_tensor_data`).

Host-side consumption example:

```python
from isaaccapture.deviceio_trackers import JointSe3PoseTracker
from isaaccapture.schema import JointName, JointType

left = JointSe3PoseTracker("manus_sensors_left")
# ... register with a DeviceIOSession, then each tick:
data = left.get_data(session)  # None until the plugin pushes a frame
assert data is None or data.type == JointType.HAND_RAW
thumb = data.lookup(JointName.HAND_RAW_THUMB_TIP) if data else None
if thumb is not None:
    position, orientation = thumb.pose.position, thumb.pose.orientation
```

See [examples/mcap_record_replay/python/isaaccapture_examples/mcap_record_replay/record_joint_se3_pose.py](https://github.com/NVIDIA/IsaacCapture/blob/main/examples/mcap_record_replay/python/isaaccapture_examples/mcap_record_replay/record_joint_se3_pose.py) for a
runnable recorder. Run `python -m isaaccapture_examples.mcap_record_replay.replay_joint_se3_pose`
to play one back without hardware.

<a id="haptic-inbound-vibration"></a>

### Haptic (inbound vibration)

The plugin reads `HapticCommand` on collection `manus_glove_haptic`
(`XR_NVX1_tensor_data`) and drives five finger motors via the Manus SDK.
See the haptic feedback example and
`isaaccapture.haptic_devices.glove.haptic_glove_device`.

<a id="wrist-positioning-controllers-vs-optical-hand-tracking"></a>

## Wrist Positioning — Controllers vs Optical Hand Tracking

Two sources are available for positioning the MANUS gloves in 3D space:

- **Controller adapters** — attach Quest 3 controllers to the MANUS Universal
  Mount on the back of the glove. The controller pose drives wrist placement.
- **Optical hand tracking** — use the HMD’s built-in optical hand tracking to
  position the hands. No physical controller adapter required.

The plugin selects the source automatically at runtime: optical hand tracking is
preferred when `XR_MNDX_xdev_space` is supported and the runtime reports an
actively tracked wrist pose; otherwise it falls back to the controller pose.

#### NOTE
When using controller adapters it is advisable to disable the HMD’s automatic
hand-tracking–to–controller switching to avoid unexpected source changes
mid-session.

<a id="controller-offsets"></a>

### Controller offsets

When the wrist pose comes from a controller, the plugin places the hand at the
controller pose combined with a fixed per-hand offset. The offset depends on
the controller model and on how the controller is mounted on the glove, so it
has to match your hardware.

The built-in offsets are tuned for Meta Quest 3 controllers in the official
MANUS Meta Quest 3 mount. For any other controller or mount, supply your own.

<a id="what-the-values-represent"></a>

#### What the values represent

Each offset is the pose of the wrist relative to the controller: a rigid
transform from the controller’s aim pose to the wrist joint. The plugin
computes the wrist as:

```text
T_world_wrist = T_world_aim * T_aim_to_wrist
```

The translation is therefore measured along the axes of the aim frame, and the
rotation turns the aim frame into the wrist frame.

- **Aim frame** — the controller’s OpenXR aim pose. By OpenXR convention
  its −Z axis points forward along the pointing ray.
- **Wrist frame** — the OpenXR wrist joint (`XR_HAND_JOINT_WRIST_EXT`), at
  the pivot point of the wrist. Its +Z axis points away from the fingertips and
  its +Y axis out of the back of the hand.

<a id="setting-the-offsets"></a>

#### Setting the offsets

Pass a value for one or both hands to replace the built-in offsets:

```bash
./install/plugins/manus/manus_hand_plugin \
    --left-aim-to-wrist=px,py,pz,qx,qy,qz,qw \
    --right-aim-to-wrist=px,py,pz,qx,qy,qz,qw
```

- `px,py,pz` is the translation in meters. `qx,qy,qz,qw` is the rotation
  as a quaternion in `(x, y, z, w)` order.
- Either flag can be given alone; the other hand keeps its built-in offset.
- For mirror-image mounts, the left value is the right one with `px`, `qy`
  and `qz` negated.

When `TeleopSession` starts the plugin, add the same flags to
`PluginConfig.plugin_args`. The plugin logs each offset it applies and exits
with an error on a value it cannot use.

<a id="troubleshooting"></a>

## Troubleshooting

| Symptom                                                                                    | Resolution                                                                                                                                                                                                                                                                          |
|--------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| SDK download fails                                                                         | Check your internet connection and re-run the install script.                                                                                                                                                                                                                       |
| `uv not found. Please install uv: ...`                                                     | Install uv and re-run: `curl -LsSf https://astral.sh/uv/install.sh | sh`.<br/>It installs to `~/.local/bin`, so also add that to `PATH` for the<br/>current shell (and `~/.bashrc`, to make it stick):<br/>`export PATH="$HOME/.local/bin:$PATH"`.                                  |
| `Missing build tools: ... patchelf ...`                                                    | CMake’s dependency preflight lists every missing tool and the exact<br/>install command in the same message, e.g.<br/>`sudo apt-get install -y patchelf`. Run the printed command and<br/>re-run the install script.                                                                |
| Manus SDK not found at build time                                                          | With manual installation, ensure `ManusSDK` is inside<br/>`src/plugins/manus/` or set `MANUS_SDK_ROOT` to your installation path.                                                                                                                                                   |
| Manus SDK not found at runtime                                                             | The build configures RPATH automatically. If you moved the SDK after<br/>building, set `LD_LIBRARY_PATH` to its `lib/` directory.                                                                                                                                                   |
| No data received                                                                           | Ensure MANUS Core is running and the gloves are connected and calibrated.<br/>The plugin logs `Left glove connected (ID <n>); start streaming.` (or<br/>`Right ...`) when MANUS Core reports a glove; without that line it has<br/>no glove to stream.                              |
| CloudXR runtime errors                                                                     | Check that a runtime is serving with `python -m isaaccapture.cloudxr.service status`,<br/>and that `~/.cloudxr/run/cloudxr.env` has been sourced in the same<br/>terminal as the plugin.                                                                                            |
| Permission denied for USB devices                                                          | udev rules must be installed on the host. Run `./src/plugins/manus/install_udev_rules.sh`<br/>from the host (not inside a container), then unplug and replug the<br/>MANUS dongle. Verify on the host with `ls -l /dev/hidraw*` — entries for the<br/>dongle should be mode `0666`. |
| `udevadm control --reload-rules` fails with “No such file or directory”                    | You’re inside a container. `systemd-udevd` doesn’t run in containers,<br/>so this command can never succeed there. Run `install_udev_rules.sh`<br/>on the host instead.                                                                                                             |
| Dongle not visible inside the Isaac ROS container (`lsusb` doesn’t<br/>show vendor `3325`) | The container needs `/dev/bus/usb` bind-mounted from the host. The<br/>Isaac ROS dev container does this automatically; for a custom<br/>`docker run`, add `-v /dev/bus/usb:/dev/bus/usb` (or<br/>`--device=/dev/hidraw<N>` for a specific device).                                 |

<a id="license"></a>

## License

Source files are covered by their stated licenses (Apache-2.0). The Manus SDK is
proprietary to MANUS and is subject to its own license; it is **not** redistributed
by this project.
