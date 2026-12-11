<!--
SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Orbbec EGO Camera Plugin

The C++ plugin writes EGO ColorLeft and ColorRight video and publishes frame
metadata, optional IMU samples, calibration, and device diagnostics through
CloudXR. The Isaac Capture host session records selected trackers into MCAP.

Use `install.sh` to build the plugin and `orbbec_ego.sh` to diagnose the setup
or inspect the connected device.

## Features

- Record MJPEG, H.264, or H.265 video as elementary streams.
- Capture accelerometer and gyroscope data.
- Publish structured data for recording alongside other TeleopSession trackers.
- Inspect device profiles, configure controls, and preview stereo video.
- Recover the same physical camera after a disconnect.

The plugin does not provide depth, IR, D2C, point clouds, or YUYV streams.

## Install and Build

### One-command Installation

On Linux x86_64, complete the [source-build prerequisites](https://nvidia.github.io/IsaacCapture/main/development/build_from_source/index.html)
first, then run from the Isaac Capture repository root:

```bash
./src/plugins/orbbec_ego/install.sh --install-prefix "$PWD/install"
```

The installer downloads the EGO SDK specified in [`sdk-release.env`](sdk-release.env)
and verifies the archive's SHA-256 checksum. It installs the EGO system
dependencies, runs the SDK's udev installer on the host, and builds the plugin
with CMake.
Reconnect the camera after installation.
Repeated runs reuse the verified download. Add `--preview` for SDL preview.

After reconnecting, inspect the camera with the native executable:

```bash
export ORBBEC_EGO_PLUGIN="$PWD/install/plugins/orbbec_ego/orbbec_ego_camera_plugin"
"$ORBBEC_EGO_PLUGIN" --list-capabilities
```

For an already extracted SDK, use `--sdk-root /path/to/OrbbecSDK` or set
`ORBBEC_SDK_ROOT`. Use `--skip-deps` or `--skip-udev` on a prepared host.
Containers skip udev setup; install the rules on the host and reconnect the
camera before running in a container. Use `--container` when container
detection is unavailable. Run `install.sh --help` for other build options.

### Manual Prerequisites

<!-- SDK source links with a commit hash go stale when sdk-release.env changes. -->
Download the Linux x86_64 archive named `SDK_NAME.tar.gz` from the
[`OrbbecSDK_v2-EGO` release](https://github.com/orbbec/OrbbecSDK_v2-EGO/releases)
tagged `SDK_RELEASE` in [`sdk-release.env`](sdk-release.env). General OrbbecSDK
v2 releases lack the required EGO APIs.

With the archive in your Downloads directory, run from the Isaac Capture
repository root to verify and extract it:

```bash
source ./src/plugins/orbbec_ego/sdk-release.env
archive="$HOME/Downloads/$SDK_NAME.tar.gz"
printf '%s  %s\n' "$SDK_SHA256" "$archive" | sha256sum --check &&
    tar -xzf "$archive" &&
    export ORBBEC_SDK="$PWD/$SDK_NAME"
```

The extracted SDK root must contain:

```text
include/libobsensor/ObSensor.hpp
lib/OrbbecSDKConfig.cmake
lib/libOrbbecSDK.so.2
lib/extensions/
```

Follow the
[source-build prerequisites](https://nvidia.github.io/IsaacCapture/main/development/build_from_source/index.html)
for the general toolchain. [`install.sh`](install.sh) maintains the additional
EGO package lists for both standard and preview builds.

EGO uses USB VID `0x2bc5`, PID `0x1201`. The SDK's
`shared/99-obsensor-libusb.rules` includes this rule:

```udev
SUBSYSTEMS=="usb", ATTRS{idVendor}=="2bc5", ATTRS{idProduct}=="1201", MODE:="0666", OWNER:="root", GROUP:="video", SYMLINK+="Ego"
```

On the host, run the installer from the same SDK package and reconnect the
camera for non-root access.

```bash
sudo "$ORBBEC_SDK/shared/install_udev_rules.sh"
```

For optional SDL preview, pass `--preview` to `install.sh` to install the
development dependencies and enable preview in the build.

### Manual Configure and Build

Run from the Isaac Capture repository root, keeping `ORBBEC_SDK` set to the
extracted SDK path above:

```bash
cmake -S . -B build-orbbec-ego-py3.11 \
  -DISAAC_TELEOP_PYTHON_VERSION=3.11 \
  -DBUILD_VIZ=OFF -DBUILD_PLUGIN_ORBBEC_EGO_CAMERA=ON \
  -DORBBEC_SDK_ROOT="$ORBBEC_SDK"
cmake --build build-orbbec-ego-py3.11 \
  --target orbbec_ego_camera_plugin --parallel

cmake --install build-orbbec-ego-py3.11 --prefix "$PWD/install" --component orbbec_ego
export ORBBEC_EGO_PLUGIN="$PWD/install/plugins/orbbec_ego/orbbec_ego_camera_plugin"
"$ORBBEC_EGO_PLUGIN" --help
```

Add `-DORBBEC_EGO_ENABLE_PREVIEW=ON` to the configure command for SDL preview.
Recording alone does not require SDL2 or FFmpeg development packages.
For a different install prefix, update `ORBBEC_EGO_PLUGIN` to point to
`plugins/orbbec_ego/orbbec_ego_camera_plugin` under that prefix.

## Usage

### Inspect the Camera

Before recording, inspect the connected device and its supported profiles:

```bash
"$ORBBEC_EGO_PLUGIN" --list-capabilities
```

This lists firmware, SDK identity, serial/UID, connection, sensor profiles, and
property ranges. Profiles are advertised per sensor; starting capture checks
the exact simultaneous combination. Unsupported combinations fail without a
fallback. H.264/H.265 profiles above 30 FPS are rejected, including profiles
resolved through `fps=0`.

### Select a Profile or Device

Set `--device-uid=UID` in `PluginConfig.plugin_args` to select an enumerated
device. Stereo recording requires two `--add-stream` entries, one for `ColorLeft`
and one for `ColorRight`, with separate output paths. Stream fields override
global dimensions and frame rate. Match the output extension to the requested format
(`.mjpg`, `.h264`, or `.h265`).

### Optional IMU and Preview

Add these flags to a recording command as needed:

| Option | Effect |
|---|---|
| `--enable-imu --imu-rate=400` | Request available accelerometer and gyroscope streams. Include the IMU trackers in the host recording to retain their records. |
| `--preview` | Show SDL side-by-side preview; requires a preview-enabled build and desktop session. |

The SDL preview decodes on the CPU and may drop stale display frames without
changing the recording.

### TeleopSession: one MCAP with other trackers

Capture requires the CloudXR runtime and its environment variables. The plugin
waits for the runtime's OpenXR system before it opens the camera. Complete the
full build and install it to `install/` for the host Python bindings. See the
[CloudXR guide](https://nvidia.github.io/IsaacCapture/main/references/cloudxr.html).

```bash
cmake --build build-orbbec-ego-py3.11 --parallel
cmake --install build-orbbec-ego-py3.11 --prefix "$PWD/install"
```

Then install the `isaaccapture` wheel from `install/wheels/` into a Python 3.11
environment
([Build from source, step 4](https://nvidia.github.io/IsaacCapture/main/development/build_from_source/index.html#install-the-isaaccapture-pip-package)).

This extends an existing live `TeleopSessionConfig` named `config`, with its
pipeline and other devices already configured, but no EGO plugin or trackers
added yet. It requests stereo RGB and IMU and preserves existing manual recording entries:

```python
from datetime import datetime
from pathlib import Path

import isaaccapture.deviceio_trackers as dt
from isaaccapture.deviceio_session import McapRecordingConfig
from isaaccapture.teleop_session_manager import PluginConfig, TeleopSession

run = Path("recordings", datetime.now().strftime("ego_%Y%m%d_%H%M%S")).resolve()
(run / "raw").mkdir(parents=True)
ego_entries = [
    *((dt.OrbbecEgoFrameMetadataTracker(f"ego/{stream}"), f"orbbec_ego_metadata_{stream.lower()}")
      for stream in ("ColorLeft", "ColorRight")),
    *((dt.OrbbecEgoImuTracker(f"ego/{sensor}"), f"orbbec_ego_imu_{sensor.lower()}")
      for sensor in ("Accel", "Gyro")),
    (dt.OrbbecEgoDeviceStateTracker("ego/DeviceState"), "orbbec_ego_device"),
]
existing = config.mcap_config.get_tracker_names() if config.mcap_config else []
config.trackers.extend(tracker for tracker, _ in ego_entries)
config.mcap_config = McapRecordingConfig(str(run / "metadata.mcap"), existing + ego_entries)
config.plugins.append(PluginConfig(
    plugin_name="orbbec_ego_camera",
    plugin_root_id="ego_camera",
    search_paths=[Path("install/plugins").resolve()],
    required=True,
    plugin_args=[
        "--collection-prefix=ego", "--width=1600", "--height=1300", "--fps=30",
        f"--add-stream=camera=ColorLeft,output={run}/raw/ColorLeft.h264,format=h264",
        f"--add-stream=camera=ColorRight,output={run}/raw/ColorRight.h264,format=h264",
        "--enable-imu",
    ],
))
with TeleopSession(config) as session:
    try:
        while True:
            session.step()
    except KeyboardInterrupt:
        pass
```

Point `search_paths` to the installed `plugins` directory and use absolute
output paths in `plugin_args`. The host closes the MCAP on session exit. The
plugin's manifest allows 15 seconds for plugin shutdown and video finalization.
Keep the MCAP source names shown above for structured replay.

Query current availability through
`session.get_device_status("ego_camera/camera/ego")` after `session.step()`;
`OrbbecEgoDeviceStateTracker` carries historical diagnostic events.

## Configuration

### Native CLI Options

These entries describe the native executable, not wrapper presets:

| Option | Native default | Purpose |
|---|---|---|
| `--add-stream=camera=...,output=...[,format=...,width=...,height=...,fps=...]` | Required for both eyes | Configure `ColorLeft` and `ColorRight` with separate output paths. The default format is `mjpg`. |
| `--width=N --height=N --fps=N` | `0` | Global profile fields; zero selects an SDK default. Nonzero stream fields take precedence. |
| `--device-uid=UID` | Automatic selection | Select a device reported by `--list-capabilities`. |
| `--enable-imu --imu-rate=400\|1000` | Off; rate `400` | Enable available IMU. Setting rate alone does not enable it. |
| `--accel-full-scale=N --gyro-full-scale=N` | `24` g / `2000` dps | Requested IMU ranges, subject to advertised support. |
| `--preview` | Off | Open SDL preview. |
| `--collection-prefix=PREFIX` | Required for capture | Publish under this prefix. Use matching collection IDs for host trackers. |
| `--bitrate=N --dynamic-bitrate=on\|off` | Leave device values unchanged | Set SDK bitrate properties; inspect the advertised range. |
| `--reconnect-timeout=N` | `30` seconds | Wait for the same physical camera; `0` disables recovery. |
| `--reconnect-interval-ms=N` | `1000` | Re-enumeration interval; must be positive. |
| `--persist-controls` | Off | Keep modified camera properties after stopping. |

### Device Controls

Inspect `--list-capabilities` before requesting exposure, gain, white balance,
brightness, sharpness, saturation, contrast, or power-frequency values. For example,
after confirming the property ranges for the intended profile:

```python
config.plugins[-1].plugin_args.extend([
    "--set-property=OB_PROP_COLOR_AUTO_EXPOSURE_BOOL=0",
    "--exposure=1000",
    "--gain=100",
])
```

Controls are validated against the active profile and restored after capture
stops. Use `--persist-controls` only when device changes should remain.
`--set-property=SDK_PROPERTY_NAME=VALUE` supports other writable SDK properties.
EGO has no `--quality` option; bitrate values are SDK property values, not OAK's units.

To omit diagnostic events from MCAP, leave `orbbec_ego_device` out of
`McapRecordingConfig` and keep `OrbbecEgoDeviceStateTracker` out of pipeline
sources, which TeleopSession records automatically. Live device monitoring
continues through `session.get_device_status()`.

## Architecture

```text
EGO camera -> OrbbecSDK -> orbbec_ego_camera_plugin
                          |-> video sidecars
                          `-> OpenXR publication -> DeviceIO trackers -> session MCAP
```

## Output and Verification

### Recording Files

The TeleopSession example produces:

```text
recordings/ego_<timestamp>/
├── raw/ColorLeft.h264
├── raw/ColorRight.h264
└── metadata.mcap
```

Schema and tracker types use `OrbbecEgo*`; the logical plugin name is
`orbbec_ego_camera`.

Canonical structured topics are `orbbec_ego_metadata_colorleft/FrameMetadata`,
`orbbec_ego_metadata_colorright/FrameMetadata`, `orbbec_ego_imu_accel/Imu`,
`orbbec_ego_imu_gyro/Imu`, and
`orbbec_ego_device/DeviceState`. Host recordings carry a `_tracked` channel
beside each one. The plugin creates the `Accel` and `Gyro` collections only
with `--enable-imu`. A host can omit the diagnostics tracker from its recording.

For diagnostics, `record.timestamp.sample_time_local_common_clock`
is the observation time in nanoseconds. These host observations have no raw
device time. In MCAP the OpenXR transport represents that absence with zero.
A device snapshot exposes named `OrbbecEgoPropertyId` values in `readings`.
An unrecognized property carries its numeric ID and the name reported by the SDK.

### Calibration Data

Both camera trackers expose the same stereo calibration through
`tracker.get_metadata(session)` during live capture and replay. It contains
both eyes' intrinsics, the left-to-right transform and both IMU-to-left-camera
transforms. Each recorded camera tracker stores this table once under its
`orbbec_ego_camera_metadata` channel. Use `tracker.get_data(session)` for frames.

Each eye's intrinsics include the calibration image dimensions, a named `model`,
and `coefficients.k1` through `k6`, `p1`, and `p2`. The `pose` in each transform
uses meters and an `(x, y, z, w)` quaternion. `left_to_right` maps left camera
coordinates to the right camera. `accel_to_left` and `gyro_to_left` map the
respective IMU sensor to the left camera.

Each set of intrinsics and each transform has its own `source`. The plugin uses
`Sdk` values when available. It reads the device's alignment YAML only for missing
stereo fields (`AlignmentYaml`) and its IMU YAML only for missing IMU transforms
(`ImuYaml`, `cam0.T_cam_imu`). Only the resulting values and their sources are
recorded. For YAML intrinsics, use the image dimensions in the calibration
table. The plugin does not derive new intrinsics for other video resolutions.

SDK warnings about unavailable profile calibration can remain when the fallback
has supplied all fields. Unsupported or invalid calibration remains missing and
is reported.

Dropped frames and sequence gaps are logged. H.264 and H.265 resume at the
next IDR. On reconnect, the plugin verifies the geometry published at startup
before accepting frames in a new `capture_epoch`. A missing value is retried
within the reconnect timeout. A changed value requires a new session.
The original sources and any missing fields stay fixed for the recording.
Frames and IMU batches identify their epoch. To track the connection UID and
the time recovery completed, record `DeviceState`.

### Verify a Recording

Use FFmpeg to check that both H.264 streams decode and inspect the actual profile.

```bash
ffmpeg -v error -xerror -f h264 -i "$RUN/raw/ColorLeft.h264" -f null -
ffmpeg -v error -xerror -f h264 -i "$RUN/raw/ColorRight.h264" -f null -
ffprobe -v error -select_streams v:0 \
  -show_entries stream=codec_name,width,height -of default=noprint_wrappers=1 \
  "$RUN/raw/ColorLeft.h264"
```

### Play Media

Elementary streams are not MP4 files. To play or remux H.264 sidecars:

```bash
ffplay -f h264 -framerate 30 "$RUN/raw/ColorLeft.h264"
ffmpeg -f h264 -framerate 30 -i "$RUN/raw/ColorLeft.h264" -c:v copy "$RUN/ColorLeft.mp4"
```

For H.265, use `-f hevc` and the `.h265` file. For MJPEG, use `-f mjpeg` and
transcode with `-c:v libx264 -pix_fmt yuv420p`.

### Structured Replay

With the installed Python package, inspect a recording using:

```bash
uv pip install -e ./examples/orbbec_ego
python -m isaaccapture_examples.orbbec_ego.replay \
  /absolute/path/to/recording/metadata.mcap
```

The example reads each eye's static calibration and frame records. It also reads
IMU and device diagnostics when their channels are present.

## Troubleshooting

| Symptom | What to check |
|---|---|
| No camera or permission denied | Install the selected SDK's udev rules, reconnect, and run `--list-capabilities`. |
| Requested profile rejected | Choose advertised profiles for each eye; the simultaneous combination must also start successfully. H.264/H.265 are limited to 30 FPS. |
| `--preview` rejected | Reconfigure with `-DORBBEC_EGO_ENABLE_PREVIEW=ON`, install SDL/FFmpeg development packages, and use a desktop session. |
| Camera busy or preview cannot open | Stop other processes using that EGO. |
| Recording waits after disconnect | Reconnect the same physical camera within `--reconnect-timeout`; UID may change after USB re-enumeration. |
| Capture or host recording fails | Preserve the files and logs. Check publisher queue errors, video and MCAP I/O, reconnect timeout, and control restoration. |
| Warnings about dropped video frame sets or sequence gaps | Check the capture log and diagnostic summary for missing frames. Reduce host CPU or disk load, or lower the bitrate if the warnings recur. |
| Video does not open in a desktop player | Decode it with FFmpeg, then remux/transcode to MP4. Keep other SEI data intact when diagnosing decode errors. |
| Live plugin waits at `waiting for a system...` | The runtime has no OpenXR system yet. See `XR_ERROR_FORM_FACTOR_UNAVAILABLE` in the [CloudXR guide](https://nvidia.github.io/IsaacCapture/main/references/cloudxr.html#cloudxr-form-factor-unavailable). Press Ctrl-C to cancel startup while the plugin is waiting. |
| TeleopSession cannot publish EGO data | Check the CloudXR environment, installed Python bindings, plugin search path, and collection prefix. |

For SDK API background, consult the [Orbbec SDK v2 API guide](https://orbbec.github.io/docs/OrbbecSDKv2_API_User_Guide/)
and [timestamp guide](https://orbbec.github.io/OrbbecSDK_v2/docs/tutorial/timestamp.html).
These describe SDK behavior; EGO profiles and control ranges must be checked on the connected camera.
