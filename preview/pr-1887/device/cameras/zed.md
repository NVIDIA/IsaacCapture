<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

<a id="zed-cameras"></a>

# ZED cameras

`camera_zed` is the camera plugin for Stereolabs ZED stereo cameras, through the ZED SDK.
A camera publishes its left and right image as one frame set. By default the frames stay on
the GPU: the SDK writes each image straight into a buffer of the plugin’s pool, and readers
in other processes look at that buffer, so nothing is copied on the way. A camera can also
publish into host memory, at the cost of one download per image.

| Backend name       | `zed`                                                                                                                                       |
|--------------------|---------------------------------------------------------------------------------------------------------------------------------------------|
| Executable, socket | `camera_zed_plugin`, `camera-zed.sock`                                                                                                      |
| Needs              | [ZED SDK](https://www.stereolabs.com/developers/release), CUDA Toolkit, and an<br/>NVIDIA GPU at run time, also for a camera in host memory |
| Source             | [src/plugins/camera_zed](https://github.com/NVIDIA/IsaacCapture/tree/main/src/plugins/camera_zed)                                           |

<a id="build"></a>

## Build

```bash
cmake -B build -DBUILD_PLUGIN_CAMERA_ZED=ON
cmake --build build --target camera_zed_plugin --parallel
```

The SDK is looked for under `ZED_SDK_ROOT` (a CMake or an environment variable) and then
in `/usr/local/zed`, where its installer puts it. Without it the plugin is skipped with a
warning.

<a id="configure"></a>

## Configure

```yaml
# ~/.config/isaaccapture/cameras.yaml
cameras:
  head:
    backend: zed
    resolution: hd720
    fps: 60
```

| Option       | Default                                            | Takes                                                                                                                      |
|--------------|----------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------|
| `serial`     | the first camera found, kept while the plugin runs | The camera’s serial number                                                                                                 |
| `resolution` | `auto`                                             | `auto`, `hd2k`, `hd1536`, `hd1200`, `hd1080`, `hd720`, `svga`, `vga`.<br/>`auto` is the SDK’s choice for the camera model. |
| `fps`        | the highest rate the resolution has                | 1 to 120. The SDK takes the closest rate the resolution has.                                                               |
| `memory`     | `gpu`                                              | `gpu` for frames on the GPU, `host` for frames in host memory                                                              |
| `gpu`        | 0                                                  | The GPU the SDK works on and the frames are on, by its index in the plugin’s process                                       |
| `imu`        | `off`                                              | `on` to publish the samples of the camera’s inertial sensor, if it has one                                                 |

An option the plugin does not know is an error.

<a id="run"></a>

## Run

```bash
./build/src/plugins/camera_zed/app/camera_zed_plugin
```

With `--auto`, or with no configuration file and no `--camera`, the plugin serves every
ZED camera the SDK lists as free, each as a camera called `zed-<serial>`.

<a id="what-a-camera-publishes"></a>

## What a camera publishes

- **Streams.** `head/left` and `head/right`: the SDK’s rectified views, `bgra8`, at
  the resolution’s size.
- **On the GPU** (the default) a reader gets the image on the device:
  `frames.image(0).cuda_array()` in Python, `cuda_plane(0)` in C++. The plugin publishes
  a frame set once the device has finished writing it.
- **Parameters.** Each stream is an ideal pinhole, `fx`, `fy`, `cx`, `cy` for the
  resolution that is published, with no distortion. The reference frame is the left eye’s,
  and the right eye is the baseline to its right. `shutter` is rolling for the ZED, ZED
  Mini, ZED 2 and ZED 2i, global for the ZED X and ZED X Mini, and unknown for other models.
- **Times.** `capture_ns` is the SDK’s time for the image, which is one or two frame
  times after the exposure, so `capture_moment` is unknown. `sdk_ready_ns` is when the
  SDK handed the frame over.
- **Inertial samples**, with `imu: on`, arrive within a few milliseconds of their time, in
  SI units, in the sensor’s frame.

### A frame the SDK is not sure of

The SDK checks every image and says so when one looks corrupted; a covered lens is
enough. Such a frame set is still published, with `IMAGE_FLAG_SDK_WARNING` on both
images, and the plugin logs when that starts and when it ends.

### When a camera is not there

- A camera the SDK cannot open is logged once with the SDK’s reason. The plugin serves
  its other cameras and looks again every two seconds.
- A camera that is unplugged is opened again when it is back. Readers stay connected and
  see `generation` go up.
- A camera that names no `serial` stays the camera it was first opened as. To put
  another in its place, start the plugin again.

<a id="reference"></a>

## Reference

Every detail and the tests are in [src/plugins/camera_zed/README.md](https://github.com/NVIDIA/IsaacCapture/blob/main/src/plugins/camera_zed/README.md), and the
plugin’s rules in [src/plugins/camera_zed/AGENTS.md](https://github.com/NVIDIA/IsaacCapture/blob/main/src/plugins/camera_zed/AGENTS.md).
