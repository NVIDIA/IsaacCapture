<!--
SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Orbbec EGO camera plugin

`camera_orbbec_ego_plugin` publishes each stereo pair as two NV12 images in
one frame set, with optional IMU samples. For USB setup, camera options, sample
code, calibration and troubleshooting, see
[Orbbec EGO cameras](https://nvidia.github.io/IsaacCapture/main/device/cameras/orbbec_ego.html).

## Build and install

### Supported SDK

This plugin supports the Linux release of
[OrbbecSDK v2.10.6 EGO (v2.10.6-EGO-20261019)](https://github.com/orbbec/OrbbecSDK_v2-EGO/releases/tag/v2.10.6-EGO-20261019).
The general-purpose SDK can have the same package name but lack the EGO's
stereo sensors or calibration APIs.

Extract the package for your architecture outside the checkout. Set
`ORBBEC_SDK_ROOT` to the directory containing `include/libobsensor`,
`lib/OrbbecSDKConfig.cmake` and `lib/extensions`. Keep the SDK and extensions
in place at run time.

```bash
export ORBBEC_SDK_ROOT=/path/to/extracted/OrbbecSDK
```

### Prerequisites

Complete the Linux setup in
[Build from Source](https://nvidia.github.io/IsaacCapture/main/development/build_from_source/index.html).
Choose the decoding libraries before configuring the build.

- **Host memory.** Install libyuv with JPEG support (`libyuv-dev` on Ubuntu)
  for direct decoding into shared memory. A build linked to the shared
  libyuv library needs it at run time, even for GPU output.
- **CUDA memory.** Make the CUDA Toolkit available to CMake when building
  the plugin and readers. For GPU decoding, include the static nvJPEG, NPP
  and CUDA runtime libraries. A host-only build needs no CUDA Toolkit.

### Build the plugin

The plugin is off by default. Run these commands from the repository root
to install it under `install/plugins/camera_orbbec_ego/` without building
the Python bindings.

```bash
cmake -S . -B build/camera-orbbec-ego -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_PLUGIN_CAMERA_ORBBEC_EGO=ON -DORBBEC_SDK_ROOT="$ORBBEC_SDK_ROOT" \
    -DBUILD_VIZ=OFF -DBUILD_PYTHON_BINDINGS=OFF -DBUILD_EXAMPLES=OFF
cmake --build build/camera-orbbec-ego --target camera_orbbec_ego_plugin --parallel
cmake --install build/camera-orbbec-ego --component camera_orbbec_ego
```

CMake records the results of its compile and link checks in
`build/camera-orbbec-ego/CMakeCache.txt`. A value of `1` indicates success.

| Check | What it enables |
| --- | --- |
| `ORBBEC_SDK_HAS_EGO` | The plugin, with access to both colour sensors and the calibration files |
| `ORBBEC_EGO_HAS_LIBYUV` | Direct host decoding with `MJPGToNV12` |
| `ORBBEC_EGO_HAS_NVJPEG` | GPU decoding with nvJPEG and NV12 conversion with NPP |

## Capture and decoding

### Startup

The EGO can reset image controls when video starts. If you set any controls,
the plugin waits up to five seconds for the first SDK video frame set before
validating and applying them. It skips this wait if you omit all image controls.

At startup and on reconnection, the plugin opens cameras one at a time. These
waits can add up and delay detection of another camera's disconnection.

### Stereo pairing

The video thread pairs images by device timestamp, even when the SDK delivers
the eyes in separate frame sets. The maximum difference is half a frame period
(about 16.67 ms at 30 fps). After the first complete pair, the plugin counts
and reports discarded unpaired images.

The plugin reserves one output slot per eye. If either pool has no free slot,
it drops the whole pair. The video thread decodes the left eye while a worker
decodes the right, each with its own decoder. Both slots must be ready before
the plugin publishes the pair.

### Host and GPU decoding

- With `memory=host`, libyuv decodes each eye directly into its shared NV12
  slot. Without libyuv, each eye's SDK converter allocates its own output
  frame and the plugin copies the result into the slot.
- With `memory=gpu`, the nvJPEG GPU hybrid decoder handles supported 4:2:2
  JPEG images. NPP converts the decoded planes to NV12 in the shared CUDA
  slot. If the build lacks the decoder, initialisation fails or the JPEG
  profile is unsupported, the plugin decodes with the SDK and uploads NV12.
  GPU and CPU decoding can produce slightly different pixel values.

## Measurements

`SDK ready → published` measures the time from matching both eyes to publishing
the NV12 pair. It excludes on-camera MJPEG encoding, USB transfer and the wait
for the second eye. End-to-end camera latency is therefore higher.

<!-- Recheck capture_ns on SDK upgrades, even without new benchmarks. -->
The SDK does not yet support global timestamps for the EGO, so `capture_ns`
remains `TIME_UNKNOWN`.

| Output | Decoder | Pairs/s | p50 | p99 |
| --- | --- | ---: | ---: | ---: |
| Host | libyuv | 30.1 | 13.80 ms | 15.71 ms |
| GPU | nvJPEG + NPP | 30.0 | 9.32 ms | 11.59 ms |

With SDK decoding, p50 was 15.42 ms for host memory and 15.59 ms including
upload to the GPU.

The EGO used here (`2bc5:1201`, USB 2.0) offered YUYV only at 640 × 480 and
no NV12. Both eyes delivered MJPEG at 1600 × 1300 and 30 fps with the IMU at
400 Hz. The measurements used a Release build on a Core i7-13700 and an
RTX 3050 with SDK 2.10.6 (December 2026).

### Reproduce the measurements

Check the [CMake results](#build-the-plugin) for the decoder you want to
measure. From the repository root, start one plugin instance per run.
For libyuv, use the default host output.

```bash
./install/plugins/camera_orbbec_ego/camera_orbbec_ego_plugin --camera=head:imu=400
```

To measure nvJPEG and NPP on GPU 0, start the plugin with CUDA output.

```bash
./install/plugins/camera_orbbec_ego/camera_orbbec_ego_plugin --camera=head:memory=gpu,gpu=0,imu=400
```

Wait for `head` to appear. For GPU runs, check that both eyes log nvJPEG
initialisation. If either eye reports SDK decoding and upload during the run,
exclude that run from the nvJPEG results.

In another terminal, build `camera_bench`, warm up with 60 pairs and read
600 pairs for the measurement.

```bash
cmake --build build/camera-orbbec-ego --target camera_bench --parallel
bench=./build/camera-orbbec-ego/src/plugins/camera_synthetic/tools/camera_bench
"$bench" --group=head --frames=60
"$bench" --group=head --frames=600
```

Read the `sdk ready -> published` row from the second invocation. It reports
`published_ns - sdk_ready_ns` in microseconds. The table shows milliseconds
and gives the median of three runs per output. Restart the plugin between runs.

## Tests

Build the test executable from the repository root with `BUILD_TESTING=ON`
(the default). Check the CTest summary for skipped cases. Device tests skip
when no EGO is attached and GPU tests skip when CUDA is unavailable.

```bash
cmake --build build/camera-orbbec-ego --target camera_orbbec_ego_tests --parallel
```

### Without a camera

The unit tests cover option validation, pairing, decoding and calibration.
The integration tests start the plugin in a separate process to check an
absent device and invalid options.

```bash
ctest --test-dir build/camera-orbbec-ego -L camera_orbbec_ego -LE device --output-on-failure
```

### With an EGO

Stop other programs using the camera. The device tests temporarily change
image controls and require stereo calibration at 1600 × 1300, a 1600 × 1200
profile and a calibrated IMU supporting 400 and 1000 Hz.

```bash
ctest --test-dir build/camera-orbbec-ego -L camera_orbbec_ego -L device --output-on-failure
```

The device tests share a CTest resource lock so they take turns using the
camera. They check stereo and IMU delivery across processes, calibration,
image controls and reopening the device while a reader stays connected.
