<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# ZED camera plugin

A camera plugin for Stereolabs stereo cameras, through the ZED SDK. A camera publishes its
left and its right image as one frame set, and by default the frames stay on the GPU: the
SDK writes each image straight into the buffer that readers in other processes look at.

Like every camera plugin it is one process that owns its cameras and serves their frames to
any number of readers, which read its buffers in place through a
[`CameraReader`](../../core/camera/README.md#reading-cameras).

```yaml
# ~/.config/isaaccapture/cameras.yaml
cameras:
  head:
    backend: zed
```

```bash
camera_zed_plugin
```

```cpp
CameraReader reader = CameraReader::open("head");
while (auto frames = reader.next(std::chrono::seconds(1)))
{
    const ImageView left = frames->image(0); // head/left, on the GPU: left.cuda_plane(0)
}
```

## Building it

The plugin is built with `-DBUILD_PLUGIN_CAMERA_ZED=ON`, on Linux, where the
[ZED SDK](https://www.stereolabs.com/developers/release) and the CUDA Toolkit are installed.
The SDK is looked for under `ZED_SDK_ROOT` (a CMake or an environment variable) and then in
`/usr/local/zed`, where its installer puts it; without it the plugin is skipped with a
warning. The SDK needs an NVIDIA GPU at run time, also for a camera in host memory.

## Running it

The arguments are those of every camera plugin
([Running a plugin](../../core/camera/README.md#running-a-plugin)): `--camera`, `--config`,
`--auto`, `--instance`, `--endpoint`, `--slots`. The plugin's name for the plugin manager is
`camera_zed`, and it listens on `camera-zed.sock` unless it is told otherwise.

With `--auto`, or with no configuration file and no `--camera`, the plugin serves every ZED
camera the SDK lists as free, each as a camera called `zed-<serial>`.

## Options of a ZED camera

| Option | Default | Takes |
|---|---|---|
| `serial` | the first camera the SDK finds, kept while the plugin runs | the camera's serial number |
| `resolution` | `auto` | `auto`, `hd2k`, `hd1536`, `hd1200`, `hd1080`, `hd720`, `svga`, `vga`; `auto` is the SDK's choice for the camera model, `hd720` for the USB cameras |
| `fps` | the highest rate the resolution has | 1 to 120; the SDK takes the closest rate the resolution has |
| `memory` | `gpu` | `gpu` for frames on the GPU, `host` for frames in host memory |
| `gpu` | 0 | the GPU the SDK works on, and with `memory=gpu` the one the frames are on, by its index in the plugin's process |
| `imu` | `off` | `on` to publish the samples of the camera's inertial sensor, if it has one |

An option the plugin does not know is an error.

## What a camera publishes

A camera `head` publishes the group `head` with the streams `head/left` and `head/right`:
the SDK's rectified left and right views, `bgra8`, at the resolution's size. The frame rate
in the description is the rate the camera runs at, which is the closest the resolution has
to what was asked for.

- **On the GPU** (`memory=gpu`): the SDK is given the device's primary context and writes
  each image into a slot of the plugin's pool, so the plugin copies nothing and a reader
  gets the image on the device
  ([A camera on a GPU](../../core/camera/README.md#a-camera-on-a-gpu)). The plugin publishes
  a frame set once the device has finished writing it.
- **In host memory** (`memory=host`): the SDK writes each image into a slot of shared host
  memory, which costs the download from the GPU once per image.
- **Times.** `timeline.sdk_ready_ns` is when the SDK handed the frame over.
  `timeline.capture_ns` is the SDK's time for the image, which it gives on the wall clock,
  moved to the monotonic clock; it is left unknown when that time lies in the future or more
  than two seconds back. The SDK says of it that it is when the whole image was in the host's
  memory, one or two frame times after the exposure, so it marks no moment of the exposure
  and a stream's `capture_moment` is unknown. `device_time_ns` is the SDK's time as it gave
  it, on the wall clock, and `device_frame_id` counts the frames the SDK delivered since the
  plugin opened the camera.
- **A frame the SDK is not sure of** is published with `IMAGE_FLAG_SDK_WARNING` on both
  images. The SDK checks every image and says so when one looks corrupted; a lens that is
  covered is enough. The plugin logs when that starts and when it ends.
- **Camera parameters**
  ([Camera parameters and inertial samples](../../core/camera/README.md#camera-parameters-and-inertial-samples)).
  The views are rectified, so each stream is an ideal pinhole: `fx`, `fy`, `cx`, `cy` for
  the resolution that is published, and no distortion. The camera's reference frame is the
  left eye's; the right eye is the baseline to its right and looks the same way. A stream
  states its sensor's shutter: rolling for the ZED, the ZED Mini, the ZED 2 and the ZED 2i,
  global for the ZED X and the ZED X Mini, and unknown for any other model. The SDK
  refines its calibration each time it opens a camera, so the numbers differ a little from
  one run of the plugin to the next.
- **Inertial samples**, with `imu=on`, from a camera that has the sensor (every model but
  the first ZED):
  acceleration and angular velocity in the sensor's frame, whose place in the left eye's
  frame is in the description (`group.imu.pose`). A sample's `device_time_ns` is the SDK's
  time for it, on the wall clock, and `time_ns` the same moment on the monotonic clock. The
  plugin asks the SDK for its newest sample twice in a sample's time, so a reader has a
  sample within a few milliseconds of its time. The rate in the description is the sensor's
  nominal one; what arrives is what the SDK delivers, about 508 a second from a ZED Mini
  whose sensor is described with 800. The SDK's batch of a frame's samples
  (`getSensorsDataBatch`) holds them a frame or two later, and with them the rare one that
  asking missed, fewer than one in ten thousand: see [Measuring](#measuring).

## A camera that is not there, or stops

As for every camera plugin
([Running a plugin](../../core/camera/README.md#running-a-plugin)):

- A camera the SDK cannot open (not plugged in, used by another process) is logged with the
  SDK's reason, once. The plugin serves its other cameras, or none, and looks for the camera
  again every two seconds.
- A camera that goes away while the plugin runs is let go of and opened again when it is
  back; its readers stay connected and see a new generation, and its inertial samples go on
  in the numbering they had. It counts as gone when the SDK
  says so (the camera is not detected, is rebooting, or the grab fails outright), or when ten
  grabs in a row give no frame. A grab that fails less often is waited out: the camera is
  not opened again, so the frames after it stay in the generation the camera had, and the
  gap shows in their capture times.
- A camera that names no `serial` is opened again by the serial it was first opened with.
  Another camera that is free meanwhile is not taken for it: its readers have the first
  one's parameters. To put another camera in its place, start the plugin again.
- Measured with a USB reset of a ZED Mini: the SDK reports the loss after three seconds, and
  frames reach the reader again a little over five seconds after the reset.

## Measuring

`camera_bench` reads any camera plugin
([Measuring](../camera_synthetic/README.md#measuring)). A ZED Mini, read by `camera_bench` in
another process on a workstation with a discrete NVIDIA GPU (November 2026, medians):

| Camera | SDK hands over -> published | sent -> reader | capture -> reader |
|---|---|---|---|
| `hd720`, 60 fps, on the GPU | 60 us | 39 us | 16.0 ms |
| `hd720`, 60 fps, host memory | 970 us | 26 us | 16.9 ms |
| `hd1080`, 30 fps, on the GPU | 139 us | 40 us | 35.4 ms |

Nearly all of `capture -> reader` is the time the camera and the SDK take before the plugin
has the frame.

Inertial samples: asking the SDK for its newest sample, as the plugin does, against the
SDK's batch of the samples since the grab before (`getSensorsDataBatch`), both in one run (a
ZED Mini at `hd720` and 60 fps, SDK 5.1.2, December 2026). In ten runs of 10 to 60 seconds
the batches held 167,712 samples, 508 a second. Asking had all of them but 11, with the same
values, and none the batches did not have. By its own time a sample was 0.2 to 2.3 ms old
when asking had it (the medians of three runs; 5.7 ms at most) and 24 ms old when the batch
had it (34 ms at most). With every processor of the machine busy, asking missed 59 of 9534
samples, and 153 of 9238 with twice as many busy loops as processors.

## Tests

`ctest -L camera_zed` (`tests/cpp/plugins/camera_zed`):

- **Unit**: the options the backend refuses, checked before it opens a camera.
- **Device**: the cases that need a ZED camera, skipped where none is plugged in. They start
  the plugin as a process and read it from the test's: both eyes on the GPU and in host
  memory, with the times and numbers of every frame set, that what arrives is a picture,
  that a frame set which is held stays as it is while the camera writes its pool round, a
  camera found with `--auto`, and a plugin that runs without a camera that is not there.
  The description has a pinhole for each eye and the right eye a baseline from the left;
  the inertial samples come with the frame sets, in the order of their times, measure
  gravity in SI units, and are not published unless asked for.
  They take the camera one at a time (a CTest resource lock).
