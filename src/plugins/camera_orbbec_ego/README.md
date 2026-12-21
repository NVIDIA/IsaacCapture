<!--
SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Orbbec EGO camera plugin

`camera_orbbec_ego_plugin` publishes the EGO's left and right colour images as one
frame set, with optional inertial samples. A viewer and a recorder can each open a
[`CameraReader`](https://nvidia.github.io/IsaacCapture/main/device/cameras/index.html#read-frames)
and read the same images.

## Quick start

After [installing the plugin](#build-and-install), run it from the Isaac Capture
repository root to serve the camera as `head` with the IMU at 400 Hz.

```bash
./install/plugins/camera_orbbec_ego/camera_orbbec_ego_plugin --camera=head:imu=400
```

Leave the plugin running and [read a stereo pair in Python](https://nvidia.github.io/IsaacCapture/main/device/cameras/orbbec_ego.html#read-stereo-images-and-imu-samples)
or [measure the frame rate](#measurements) in another terminal.

## Build and install

### Prerequisites

On Linux, complete the prerequisites and one-time setup in
[Build from Source](https://nvidia.github.io/IsaacCapture/main/development/build_from_source/index.html).
Use the EGO edition of OrbbecSDK v2. The general SDK can have the same package
name but lack support for the EGO's stereo sensors or calibration.

For direct decoding into shared host memory, install libyuv with JPEG support
(`libyuv-dev` on Ubuntu) before configuring. CMake enables `ORBBEC_EGO_HAS_LIBYUV`
when it can link `MJPGToNV12`. A dynamically linked build needs the libyuv
shared library at run time, including when using GPU output.

### Install the EGO SDK

Extract the Linux package for your architecture from the
[OrbbecSDK v2 EGO release tested with this plugin](https://github.com/orbbec/OrbbecSDK_v2-EGO/releases/tag/v2.10.6-EGO-20261019)
outside the checkout. Set `ORBBEC_SDK_ROOT` to the directory containing
`include/libobsensor`, `lib/OrbbecSDKConfig.cmake` and `lib/extensions`.

```bash
export ORBBEC_SDK_ROOT=/path/to/extracted/OrbbecSDK
```

If you need permission to access the camera over USB, install the SDK's udev rules
on the host and reconnect the camera.

```bash
sudo "$ORBBEC_SDK_ROOT/shared/install_udev_rules.sh"
```

### Build the plugin

The plugin is off by default. From the repository root, build and install it under
`install/plugins/camera_orbbec_ego/`. Keep the SDK and its extensions in place at run time.

```bash
cmake -S . -B build/camera-orbbec-ego -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_PLUGIN_CAMERA_ORBBEC_EGO=ON -DORBBEC_SDK_ROOT="$ORBBEC_SDK_ROOT" \
    -DBUILD_VIZ=OFF -DBUILD_PYTHON_BINDINGS=OFF -DBUILD_EXAMPLES=OFF
cmake --build build/camera-orbbec-ego --target camera_orbbec_ego_plugin --parallel
cmake --install build/camera-orbbec-ego --component camera_orbbec_ego
```

The plugin runs without Python. For the Python example,
[install the Isaac Capture Python package](https://nvidia.github.io/IsaacCapture/main/development/build_from_source/index.html#build-from-source-install-package)
from a build with Python bindings enabled.

## Run the plugin

Readers open the id after `--camera=`. In the [quick start](#quick-start), `head`
gives readers both `head/left` and `head/right`. To save the settings, use
[the EGO configuration example](https://nvidia.github.io/IsaacCapture/main/device/cameras/orbbec_ego.html#configure-and-run)
and start the plugin without arguments.

**Select a device.** To keep the same assignments across runs, replace `SERIAL_A`
and `SERIAL_B` with your cameras' serial numbers.

```bash
./install/plugins/camera_orbbec_ego/camera_orbbec_ego_plugin \
    --camera=head:device=SERIAL_A,imu=400 --camera=wrist:device=SERIAL_B
```

**Discover cameras.** Use `--auto` to serve each EGO as `ego-<serial>`, including
cameras connected later. For a device without a serial number, the plugin uses
the SDK's USB UID in its place.

**Publish both eyes on a GPU.** Build the plugin and readers with the CUDA Toolkit
available to CMake. Both processes need access to the same NVIDIA GPU at run time.
For GPU-assisted decoding, install the Toolkit's static nvJPEG, NPP and CUDA
runtime libraries before configuring. CMake checks for the required APIs with
`ORBBEC_EGO_HAS_NVJPEG`. Host output does not require CUDA.

```bash
./install/plugins/camera_orbbec_ego/camera_orbbec_ego_plugin \
    --camera=head:memory=gpu,gpu=0,imu=400
```

See [Run a camera plugin](https://nvidia.github.io/IsaacCapture/main/device/cameras/index.html#run-a-camera-plugin)
for the arguments and configuration file shared by all camera plugins.

## Camera options

Use these names as keys under the camera in `cameras.yaml` or as `key=value` pairs
after `--camera=head:`.

### Video and IMU

| Option | Default | Takes |
| --- | --- | --- |
| `device` | First available EGO | Serial number, or the SDK UID for a device without a serial number |
| `width`, `height` | 1600, 1300 | Even dimensions in pixels, each from 2 to 8192 |
| `fps` | 30 | 1 to 30 frames per second per eye |
| `memory` | `host` | `host` for shared host memory or `gpu` for shared CUDA memory |
| `gpu` | 0 | CUDA device index visible to the plugin (0 to 255), only with `memory=gpu` |
| `imu` | 0 | `0` for off, `400` or `1000` for the sample rate in Hz |

These ranges describe what the plugin accepts in the configuration. Both eyes must
also offer the exact size and frame rate together as an MJPEG profile.
The tested EGO offered stereo MJPEG at 1600 × 1300 and 1600 × 1200, both at
30 fps only. Its 60 fps profiles at 1600 × 1200 use H.264 or H.265, which the
plugin does not decode.

### Image controls

The plugin leaves controls you omit unchanged, except when a manual value selects
manual mode. Numeric values must fit the range and step of the active video profile.

| Option | Takes |
| --- | --- |
| `auto_exposure` | `true` or `false`. Setting `exposure` or `gain` selects `false`. |
| `exposure`, `gain` | Non-negative integers in the SDK's units |
| `auto_white_balance` | `true` or `false`. Setting `white_balance` selects `false`. |
| `white_balance` | Colour temperature in kelvin, as a whole number |
| `brightness`, `contrast`, `saturation`, `sharpness` | Non-negative integers |
| `power_frequency` | Anti-flicker mode. `0` for off, `1` for 50 Hz, `2` for 60 Hz or `3` for automatic detection |

The EGO can reset image controls when video starts. If you set any controls,
the plugin waits up to five seconds for the first SDK video frame set before
validating and applying them. It skips this wait if you omit all image controls.

At startup and on reconnection, the plugin opens cameras one at a time. These
waits can add up and delay detection of another camera's disconnection.

The plugin checks read and write access and reads back each change. On shutdown or
partial setup failure it tries to restore the original values and modes while the
device is still connected.

### Control examples

To lock exposure, gain and white balance, use
`--camera=head:imu=400,exposure=1000,gain=1200,white_balance=4500` with values your
camera supports. Setting the corresponding automatic mode to `true` at the same
time is an error.

For 50 Hz lighting, `--camera=head:brightness=11,power_frequency=1` adjusts brightness
and suppresses flicker while leaving exposure and white balance modes unchanged.

## What the camera publishes

### Stereo images

Each frame set contains a complete pair, left first. The plugin decodes the two
MJPEG images in parallel and publishes the pair when both NV12 buffers are ready.
Plane 0 holds full-resolution luma (Y). Plane 1 holds interleaved U and V at
half the width and height.

- With `memory=host`, libyuv decodes each eye directly into its shared NV12
  buffer. Builds without libyuv use one SDK converter per eye and copy each
  result into shared memory. The SDK converter allocates its own output frame.
- With `memory=gpu`, each eye uses nvJPEG's GPU hybrid decoder for supported
  4:2:2 images. NPP converts the result to NV12 in the shared CUDA buffer.
  If the build lacks the decoder, initialization fails or the JPEG profile is
  unsupported, the plugin decodes with the SDK and uploads the NV12 image.
  GPU and CPU decoding can produce slightly different pixel values.

All readers share the same read-only buffers. For GPU output, use
`image.cuda_plane(0)` for Y and `image.cuda_plane(1)` for UV. Keep the frame set
until the GPU finishes reading it. See [Frames on a GPU](https://nvidia.github.io/IsaacCapture/main/device/cameras/index.html#frames-on-a-gpu).

### Frame pairing and timestamps

The plugin pairs images whose `device_time_ns` values on the camera's clock differ
by at most half a frame period (about 16.67 ms at 30 fps), even if they arrive
separately. The SDK numbers each eye independently. Use `frames.sequence` to identify
a published pair within the group's session. The two `device_frame_id` values can differ.

After the first complete pair, the plugin counts and reports discarded unpaired
images. If either eye runs out of free buffers, the plugin drops the whole pair.

`frames.timeline.sdk_ready_ns` marks when the plugin had both images, before decoding,
on the host's monotonic clock. The exposure time on that clock is unknown.

### Inertial samples

Each sample in `frames.imu` pairs acceleration in m/s² with angular velocity in rad/s
at the same `device_time_ns`. Both vectors are in the IMU's frame. `time_ns` gives
the host receipt time.

### Calibration

The left optical frame is the reference for the right camera and IMU poses, with
translations in metres. The plugin reads each eye's fisheye intrinsics independently.
If one eye lacks intrinsics, the other eye's intrinsics and the stereo baseline
can still be available.

For 1600 × 1200 with the IMU, use `--camera=head:height=1200,imu=400`.
The plugin uses the SDK's intrinsics for the selected profile when available.
Otherwise it reads the calibration stored on the camera. On an EGO calibrated
at 1600 × 1300, the [1600 × 1200 mode](https://github.com/orbbec/OrbbecSDK_v2-EGO/blob/d49af1694a05f533502e4697c5c7a7861e408973/3rdparty/cameraparamsadaptive/src/configs/EGO-2/DCD111-311/DCD111-311_convert_config.json#L51-L66)
crops 50 rows from the top and bottom. The plugin subtracts 50 pixels from
`cy` and keeps the focal lengths, `cx` and distortion coefficients unchanged.
No separate calibration file is needed for this crop.

If neither source provides intrinsics for the output image, `stream.intrinsics`
is `None` and images still arrive. An optional
[calibration file](https://nvidia.github.io/IsaacCapture/main/device/cameras/calibration.html)
overrides only the intrinsics and poses you specify for `left` and `right`.
Use the output image size for file intrinsics. The IMU pose still comes from the device.

## Reconnection and troubleshooting

The plugin waits for the same device after a disconnect and reapplies the requested
controls when it returns. Readers stay connected and see `frames.generation` increase.
Even new readers get the calibration published when the camera first opened, including
file overrides. Restart the plugin after recalibrating or editing the file.

| Symptom | What to check |
| --- | --- |
| CMake skips the plugin | Check that `ORBBEC_SDK_ROOT` points to the extracted [EGO SDK](#install-the-ego-sdk) and configure again. |
| The plugin rejects `memory=gpu` | Check CUDA support in the build, the NVIDIA driver and the device index. To use host memory, omit both `memory` and `gpu`. |
| GPU output still uses the CPU for decoding | Check the startup log for each eye. It reports nvJPEG initialization and when the plugin uses the SDK to decode and upload. |
| The plugin runs but `head` is absent | Check `lsusb -d 2bc5:1201`, USB permissions and whether another program owns the EGO. Try `--camera=head` to use the default profile. |
| A control is out of range | Use the range and step in the log for the selected profile. Correct the value and restart the plugin. |
| The camera stays offline after reconnection | Check that the device still has the same serial number or UID. A USB UID can change after unplugging. Restart with the new UID if necessary. |
| An eye's `device_frame_id` jumps while `frames.skipped` is zero | Check the log for unpaired images or a full buffer pool. `skipped` counts only published pairs the reader missed. |
| Fewer IMU samples than `frames.imu_count` | Read `frames.imu` sooner. The IMU ring has overwritten the oldest samples. |

## Measurements

Start the plugin with [host](#quick-start) or [GPU](#run-the-plugin) output.
Run [`camera_bench`](../camera_synthetic/README.md#measuring) in another terminal.

```bash
cmake --build build/camera-orbbec-ego --target camera_bench --parallel
./build/camera-orbbec-ego/src/plugins/camera_synthetic/tools/camera_bench --group=head --frames=600
```

The tested EGO (`2bc5:1201`, USB 2.0) offered YUYV only at 640 × 480 and no NV12.
At 1600 × 1300 per eye, the plugin decodes both MJPEG images in parallel.
`SDK ready → published` measures the time from receiving both images to
publishing the NV12 pair, excluding camera encoding and USB transfer.

| Output | Decoder | Pairs/s | p50 | p99 |
| --- | --- | ---: | ---: | ---: |
| Host | libyuv | 30.1 | 13.80 ms | 15.71 ms |
| GPU | nvJPEG + NPP | 30.0 | 9.32 ms | 11.59 ms |

With SDK decoding, p50 was 15.42 ms for host memory and 15.59 ms including
upload to the GPU.

Results are medians of three runs, each with 60 warm-up pairs and 600 measured
pairs (December 2026, 30 fps, 400 Hz IMU, SDK 2.10.6, Core i7-13700, RTX 3050).

## Tests

From the repository root, run the tests that need no camera.

```bash
cmake --build build/camera-orbbec-ego --target camera_orbbec_ego_tests --parallel
ctest --test-dir build/camera-orbbec-ego -L camera_orbbec_ego -LE device --output-on-failure
```

For device tests, replace `-LE device` with `-L device`. Stop other programs
using the EGO first. The tests temporarily change image controls and require
stereo calibration at 1600 × 1300, a 1600 × 1200 profile and a calibrated IMU
supporting 400 and 1000 Hz.
