<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

<a id="oak-cameras"></a>

# OAK cameras

Two plugins use a Luxonis OAK device, each for a different purpose. `camera_oak` publishes
pixels through the [camera interface](index.md): the stereo pair of a device or its
colour sensor, read by any number of readers with `CameraReader`. The `oak` plugin
records the H.264 video the device encodes on board, with per-frame metadata for MCAP. The
two are built by different options and do not share a device at the same time.

**Read frames**

- **Plugin:** `camera_oak`
- **Gives:** the stereo pair in `gray8` or the colour sensor in `nv12`, as pixels
- **For:** viewers, encoders, recorders and models that read frames

camera_oak

[Read frames: camera_oak](#oak-camera-oak)

**Record H.264**

- **Plugin:** `oak`
- **Gives:** raw H.264 files, encoded on the device, and frame metadata
- **For:** recording a session to disk

The OAK recorder

[Record H.264: the OAK recorder](#oak-recorder)

<a id="oak-camera-oak"></a>

<a id="read-frames-camera-oak"></a>

## Read frames: camera_oak

A camera is the stereo pair of a device, whose two images are captured together and
published as one frame set, or the device’s colour sensor. One device can serve both, as
two cameras.

| Backend name       | `oak`                                                                                             |
|--------------------|---------------------------------------------------------------------------------------------------|
| Executable, socket | `camera_oak_plugin`, `camera-oak.sock`                                                            |
| Needs              | [DepthAI](https://github.com/luxonis/depthai-core) 3                                              |
| Source             | [src/plugins/camera_oak](https://github.com/NVIDIA/IsaacCapture/tree/main/src/plugins/camera_oak) |

**Install DepthAI.** The plugin needs `depthai-core`, DepthAI’s C++ library, installed as a
CMake package; the `depthai` Python package does not provide it. Build and install it once,
as its README’s “Installation and Integration” section describes. The steps leave out
DepthAI’s OpenCV support and dynamic calibration, which the plugin does not use, and the
firmware of RVC4 (OAK 4) devices, whose build needs a Qualcomm SDK; the build serves RVC2
devices such as the OAK-D. Version 3.13.0 is the one tested with the plugin:

```bash
git clone --recursive --branch v3.13.0 https://github.com/luxonis/depthai-core.git
cmake -S depthai-core -B depthai-core/build -DBUILD_SHARED_LIBS=ON \
    -DDEPTHAI_OPENCV_SUPPORT=OFF -DDEPTHAI_DYNAMIC_CALIBRATION_SUPPORT=OFF \
    -DDEPTHAI_ENABLE_DEVICE_RVC4_FW=OFF -DCMAKE_INSTALL_PREFIX=$HOME/depthai
cmake --build depthai-core/build --target install --parallel
```

**Build.** Point `CMAKE_PREFIX_PATH` at the install prefix, which also holds the packages
DepthAI depends on. Without it, the plugin is skipped with the warning “DepthAI 3 was not
found”.

```bash
cmake -B build -DBUILD_PLUGIN_CAMERA_OAK=ON -DCMAKE_PREFIX_PATH=$HOME/depthai
cmake --build build --target camera_oak_plugin --parallel
```

**Configure.**

```yaml
# ~/.config/isaaccapture/cameras.yaml
cameras:
  head:
    backend: oak          # the stereo pair: head/left and head/right
  face:
    backend: oak
    sensor: color         # the same device's colour sensor: face/color
```

| Option            | Default                                            | Takes                                                                            |
|-------------------|----------------------------------------------------|----------------------------------------------------------------------------------|
| `device`          | the first device found, kept while the plugin runs | The device’s id, as DepthAI prints it                                            |
| `sensor`          | `stereo`                                           | `stereo` for the left and right sensor as a pair, `color` for the colour sensor  |
| `width`, `height` | 640, 400                                           | 64 to 1280, 64 to 800. The defaults are the size at which the device is fastest. |
| `fps`             | 60                                                 | 1 to 60                                                                          |
| `memory`          | `host`                                             | `host`, or `gpu` for frames on a GPU, on the device `gpu` names                  |
| `imu`             | 0                                                  | 0 for no inertial samples, or how many a second, up to 500                       |

**Run.** With `--auto`, or with no configuration file and no `--camera`, the plugin
serves the stereo pair of every device that is plugged in and free, each as
`oak-<device id>`.

```bash
./build/src/plugins/camera_oak/app/camera_oak_plugin
```

<a id="what-a-camera-publishes"></a>

### What a camera publishes

- **The pair** (`sensor: stereo`): `head/left` and `head/right`, `gray8`. Two
  images are a frame set only when the device gave them the same sequence number. An image
  whose partner does not come is dropped and counted.
- **The colour sensor** (`sensor: color`): `face/color`, `nv12`, the device’s own
  output.
- **Memory.** The device sends its images over USB, so they arrive in host memory and are
  copied once: into shared host memory, or with `memory: gpu` to the GPU, once for all
  readers.
- **Parameters.** The images are not rectified. Each stream has the pinhole of the image as
  published and the lens’s distortion, in OpenCV’s model or its fisheye model. The
  reference frame is the left sensor’s. `shutter` is global for the OV9282, OV9782,
  OV7251 and AR0234, rolling for the IMX378, IMX214, IMX462, IMX477, IMX577, IMX582 and
  IMX586, and unknown for other sensors.
- **Times.** `capture_ns` is DepthAI’s time for the image, the end of its exposure, on the
  host’s monotonic clock. `device_frame_id` is the device’s sequence number.

### When a device is not there

- A device that is not plugged in, or is used by another process, is logged once. The
  plugin serves its other cameras and looks again every two seconds.
- A device that goes away is let go of with every camera on it, and connected to again
  when it is back. Readers stay connected and see `generation` go up.
- The plugin sets `DEPTHAI_CRASHDUMP_TIMEOUT=0` in its own process unless the variable
  is set already, so that DepthAI does not hold a lost device.
- A camera that names no `device` stays on the device it was first opened on.

Every detail is in [src/plugins/camera_oak/README.md](https://github.com/NVIDIA/IsaacCapture/blob/main/src/plugins/camera_oak/README.md), and the plugin’s rules in
[src/plugins/camera_oak/AGENTS.md](https://github.com/NVIDIA/IsaacCapture/blob/main/src/plugins/camera_oak/AGENTS.md).

<a id="oak-recorder"></a>

<a id="record-h-264-the-oak-recorder"></a>

## Record H.264: the OAK recorder

The `oak` plugin captures H.264 video from an OAK device and saves it to raw H.264 files.
Source and plugin README: [src/plugins/oak/README.md](https://github.com/NVIDIA/IsaacCapture/blob/main/src/plugins/oak/README.md).

- **Hardware H.264 encoding** on the device’s built-in video encoder
- **Raw H.264 recording**: NAL units written directly to a file, with no container
- **OpenXR integration**: optional CloudXR runtime integration
- **Self-contained build**: DepthAI is built automatically through CMake

<a id="build"></a>

### Build

DepthAI v3.x is fetched and built automatically via FetchContent. Its transitive
dependencies are managed by **vcpkg**: rather than tracking our own `vcpkg.json`, the
build downloads **DepthAI’s own vcpkg manifest** for the pinned tag at configure time (see
`cmake/DepthAIVcpkgManifest.cmake`) and enables its `usb` feature for libusb. The first
build takes about 10 to 15 minutes; later builds are fast.

Complete the [source-build prerequisites](../../development/build_from_source/index.md) first,
then install the OAK-specific dependencies:

```bash
# Install build tools for vcpkg to build libusb (Linux)
sudo apt install libudev-dev autoconf automake libtool pkg-config

# Install vcpkg (one-time)
git clone https://github.com/microsoft/vcpkg ~/.vcpkg
~/.vcpkg/bootstrap-vcpkg.sh
echo 'export VCPKG_ROOT=~/.vcpkg' >> ~/.bashrc && source ~/.bashrc
```

#### WARNING
`CMAKE_TOOLCHAIN_FILE` is a CMake constraint: it is only read on the **first**
configure of a build tree and is silently ignored on any re-configure. **If** `build/`
**already exists, delete it before running the commands below**, otherwise the vcpkg
toolchain will not be picked up and configure will fail.

```bash
cd IsaacCapture

rm -rf build/   # required if build/ already exists
cmake -B build -DBUILD_PLUGIN_OAK_CAMERA=ON \
    -DCMAKE_TOOLCHAIN_FILE=$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake
cmake --build build --target camera_plugin_oak --parallel
```

<a id="usage"></a>

### Usage

```bash
# Record a single color stream
./build/src/plugins/oak/camera_plugin_oak --add-stream=camera=Color,output=./color.h264

# Record multiple streams
./build/src/plugins/oak/camera_plugin_oak \
  --add-stream=camera=Color,output=./color.h264 \
  --add-stream=camera=MonoLeft,output=./left.h264 \
  --add-stream=camera=MonoRight,output=./right.h264

# Record with a live preview window
./build/src/plugins/oak/camera_plugin_oak \
  --add-stream=camera=Color,output=./color.h264 --preview

# Show help
./build/src/plugins/oak/camera_plugin_oak --help
```

Press `Ctrl+C` to stop recording.

| Option                                     | Default                 | Description                                                                                |
|--------------------------------------------|-------------------------|--------------------------------------------------------------------------------------------|
| `--add-stream=camera=<name>,output=<path>` | (at least one required) | Add a capture stream. `camera` is one of `Color`, `MonoLeft`, `MonoRight`.<br/>Repeatable. |
| `--fps=N`                                  | 30                      | Frame rate for all streams                                                                 |
| `--bitrate=N`                              | 8000000                 | H.264 bitrate (bps)                                                                        |
| `--quality=N`                              | 80                      | H.264 quality (1–100)                                                                      |
| `--device-id=ID`                           | first available         | OAK device MxId                                                                            |
| `--preview`                                | off                     | Open a live SDL2 window showing the color camera feed                                      |
| `--collection-prefix=PREFIX`               |                         | Push per-frame metadata via OpenXR tensor extensions                                       |
| `--mcap-filename=PATH`                     |                         | Record per-frame metadata to an MCAP file                                                  |

<a id="record-camera-metadata-in-mcap"></a>

### Record camera metadata in MCAP

Each captured frame emits metadata (sequence number, timestamps) as FlatBuffer
`FrameMetadataOak` messages. There are two ways to record it, and
`--collection-prefix` and `--mcap-filename` are **mutually exclusive**.

**Local MCAP file** (`--mcap-filename`). The plugin writes per-stream metadata directly
to an MCAP file. No host-side tracker or TeleopSession is required.

```bash
./build/src/plugins/oak/camera_plugin_oak \
  --add-stream=camera=Color,output=./color.h264 \
  --add-stream=camera=MonoLeft,output=./left.h264 \
  --mcap-filename=./metadata.mcap
```

**TeleopSession** (multi-device recording). Record camera metadata in the same MCAP file as
other teleop data (hands, head, controllers, etc.):

1. **Plugin**: launch `oak_camera` via PluginManager or
   [TeleopSession](../../teleop/teleop_session.md)’s `PluginConfig`, passing
   `--collection-prefix` so the plugin pushes metadata via OpenXR `SchemaPusher`.
2. **Host trackers**: create one `FrameMetadataTrackerOak` **per stream**, each with
   collection id `{collection_prefix}/{StreamName}` using the **same** prefix the plugin
   was given (see [Spatial Trackers and Device Data](../trackers.md)). TeleopSession’s DeviceIO layer uses the live tracker
   implementation to read the pushed tensors and write MCAP channels.
3. **MCAP config**: add every tracker to both `TeleopSessionConfig.trackers` and
   `McapRecordingConfig.tracker_names`, each under its own base name. See also
   [MCAP Recording & Replay](../../references/mcap_record_replay.md).

```python
from pathlib import Path

from isaaccapture.deviceio import FrameMetadataTrackerOak, McapRecordingConfig
from isaaccapture.teleop_session_manager import PluginConfig, TeleopSession, TeleopSessionConfig

PLUGIN_ROOT = Path("install/plugins")  # after a full build and cmake --install build
COLLECTION_PREFIX = "oak_camera"
STREAM_NAMES = ["Color", "MonoLeft"]

# One tracker per stream, each on the collection the plugin publishes it under.
oak_trackers = {
    name: FrameMetadataTrackerOak(f"{COLLECTION_PREFIX}/{name}")
    for name in STREAM_NAMES
}

config = TeleopSessionConfig(
    app_name="OakTeleop",
    pipeline=pipeline,  # your retargeting pipeline
    trackers=list(oak_trackers.values()),
    mcap_config=McapRecordingConfig(
        "recording.mcap",
        [(tracker, f"oak_metadata_{name.lower()}") for name, tracker in oak_trackers.items()],
    ),
    plugins=[
        PluginConfig(
            plugin_name="oak_camera",
            plugin_root_id="oak_camera",
            search_paths=[PLUGIN_ROOT],
            plugin_args=[
                "--add-stream=camera=Color,output=./color.h264",
                "--add-stream=camera=MonoLeft,output=./left.h264",
                f"--collection-prefix={COLLECTION_PREFIX}",
            ],
        ),
    ],
)

with TeleopSession(config) as session:
    while True:
        session.step()  # metadata is recorded each update
```

The test script [tests/python/xr_runtime/test_oak_camera.py](https://github.com/NVIDIA/IsaacCapture/blob/main/tests/python/xr_runtime/test_oak_camera.py) runs the same
SchemaPusher flow with `PluginManager` and `DeviceIOSession` directly. It loads the
plugin from `install/plugins`, so it needs a full build and install of the tree configured
above, not only `camera_plugin_oak`. With `isaaccapture` installed in the active
environment (step 4 of [Build from Source](../../development/build_from_source/index.md)), start the CloudXR
service and load its environment (see [Load CloudXR environment variables](../../references/cloudxr.md#load-cloudxr-environment-variables)), then run
from the repository root:

```bash
cmake --build build --parallel
cmake --install build
python -m isaaccapture.cloudxr.service start --accept-eula
source ~/.cloudxr/run/cloudxr.env
python tests/python/xr_runtime/test_oak_camera.py --mode schema-pusher
```

<a id="output-format"></a>

### Output format

The plugin writes raw H.264 NAL units (Annex B format) to `.h264` files. To play or
convert:

```bash
# Play with ffplay
ffplay -f h264 recording.h264

# Convert to MP4
ffmpeg -f h264 -i recording.h264 -c copy output.mp4

# Convert with specific framerate
ffmpeg -f h264 -framerate 30 -i recording.h264 -c copy output.mp4
```

### How the recorder is built

`OakCamera` encodes H.264 on the device. A `FrameSink` hands each frame to a
`RawDataWriter`, which writes the `.h264` file, and to a `MetadataPusher`, which
pushes the frame’s metadata as an OpenXR tensor. All of them are in the plugin’s
`core/`.

Transitive dependencies come through **vcpkg**, DepthAI and SDL2 through FetchContent:

- **DepthAI v3.x**: the OAK camera interface (FetchContent)
- **SDL2**: the live preview window (FetchContent, used by `--preview`)
- **vcpkg**: DepthAI’s transitive dependencies (nlohmann-json, spdlog, libusb,
  libarchive, etc.), resolved from DepthAI’s own auto-downloaded manifest, with the
  `usb` feature enabled for libusb

<a id="troubleshooting"></a>

## Troubleshooting

```bash
# Check that the OAK device is connected
lsusb | grep 03e7
```

For more connection troubleshooting, see the
[OAK USB deployment guide](https://docs.luxonis.com/hardware/platform/deploy/usb-deployment-guide).

To inspect a recording:

```bash
# Verify recording (convert to MP4 first)
ffmpeg -f h264 -i recording.h264 -c copy recording.mp4
ffprobe recording.mp4

# Check frame count
ffprobe -show_entries stream=nb_frames recording.mp4
```
