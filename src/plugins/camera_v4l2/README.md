<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# V4L2 camera plugin

A camera plugin for the cameras the Linux kernel has a video capture driver for, read
through V4L2: USB cameras, and any other device that shows up as `/dev/video*`. It needs no
SDK. A colour or a grey camera publishes one image per capture, and a stereo camera that
delivers its left and right image in one frame publishes both as one frame set.

Like every camera plugin it is one process that owns its cameras and serves their frames to
any number of readers, which read its buffers in place through a
[`CameraReader`](../../core/camera/README.md#reading-cameras).

```yaml
# ~/.config/isaaccapture/cameras.yaml
cameras:
  head:
    backend: v4l2
    device: /dev/video2
```

```bash
camera_v4l2_plugin
```

```cpp
CameraReader reader = CameraReader::open("head");
while (auto frames = reader.next(std::chrono::seconds(1)))
{
    const ImageView left = frames->image(0); // head/left of a stereo camera, head/0 of any other
}
```

## Building it

The plugin is built whenever plugins are (`BUILD_PLUGINS`, on by default), on Linux. It
needs the kernel's headers and nothing else, so it has no build option of its own.

```bash
cmake --build build --target camera_v4l2_plugin --parallel
```

The `isaaccapture` Python package bundles the executable and its `plugin.yaml` under
`plugins/camera_v4l2`, so an application that installed the wheel starts the plugin through
the plugin manager, with `BUNDLED_PLUGINS_DIR` (from `isaaccapture.teleop_session_manager`)
as the search path.

The user that runs the plugin needs to be allowed to open the device, which on most
distributions means being in the `video` group.

## Running it

The arguments are those of every camera plugin
([Running a plugin](../../core/camera/README.md#running-a-plugin)): `--camera`, `--config`,
`--auto`, `--instance`, `--endpoint`, `--slots`. The plugin's name for the plugin manager is
`camera_v4l2`, and it listens on `camera-v4l2.sock` unless it is told otherwise.

With `--auto`, or with no configuration file and no `--camera`, the plugin serves every
video node that captures in a format it reads, each as a camera named after its node:
`/dev/video2` is `v4l2-video2`. Such a camera is tied to the port it was found on, not to
the node's number: unplugged and plugged in again there, it is the same camera, whatever
number the kernel gives it.

## Options of a V4L2 camera

| Option | Default | Takes |
|---|---|---|
| `device` | `/dev/video0` when the camera is first opened, and that device from then on | the camera's video node |
| `format` | the first of `y8i`, `yuyv` and `grey` that the device has | `grey`, `yuyv` or `y8i`, the driver's names for the formats (`v4l2-ctl --list-formats`), in either case |
| `width`, `height` | the largest size the device has in the format | a size the device has in the format; they go together |
| `fps` | the highest rate the size has | 1 to 1000; the driver takes the closest rate the size has, and a device that refuses to set a rate leaves the camera out |

An option the plugin does not know is an error. `v4l2-ctl --list-formats-ext -d <device>`
lists the formats, sizes and rates of a device.

The number in `/dev/videoN` follows the order in which the kernel found the devices, and can
change with a reboot or when a camera is plugged in again. The links under `/dev/v4l/by-path`
name a camera by the port it is plugged into and stay the same; `device` takes those as well.
A `device` that is given is opened as it is written, also when the camera comes back: with
`/dev/video2` that is whichever device has the number then.

A camera with several sensors usually has several video nodes, one per kind of image, and
some nodes carry no images at all. Each node is a camera of its own for the plugin.

## What a camera publishes

| `format` | Streams | Pixels |
|---|---|---|
| `grey` | `<camera>/0` | `gray8` |
| `yuyv` | `<camera>/0` | `yuyv`: luma for every pixel and chroma for every two, as the camera sends it |
| `y8i` | `<camera>/left`, `<camera>/right` | `gray8`, both of the same size |

A camera's compressed formats, such as MJPEG, are not read: a camera plugin publishes
pixels and does not decode.

The frames are in host memory. The driver fills a buffer of its own, and the plugin copies
each frame once from there into the buffer readers look at; for a stereo camera that one
copy is also what takes the two images apart.

- **Frame number.** `device_frame_id` is the driver's count of the frames it captured. A
  frame the driver dropped, or one the plugin did not publish, leaves a gap.
- **Times.** `capture_ns` is the driver's time for the frame, where the driver gives it on
  the host's monotonic clock, which nearly every driver does. For a USB camera that is when
  the frame began to arrive at the host, a little after the exposure, so `capture_moment`
  is unknown. `device_time_ns` is the same time as the driver gave it. `sdk_ready_ns` is
  when the driver handed the frame over.
- **Parameters.** A driver does not say where a lens looks or how the sensor exposes an
  image, so a stream has no intrinsics and no pose, and its `shutter` is unknown. A
  calibration file gives a camera its lens and pose (`calibration=FILE`, "A camera's
  calibration file" in the [camera library's README](../../core/camera/README.md)).
- **Colour.** A `yuyv` stream's `color_range` and `color_matrix` are what the driver says of
  the camera's colour space, and unknown when it names none.
- **Controls stay as the device has them.** The plugin sets the format, the size and the
  rate, and no control: exposure, gain, or a depth camera's projector are as they were last
  set, for example with `v4l2-ctl --set-ctrl` before the plugin starts or while it runs.
- **A frame the driver flags.** A frame the driver marks as possibly damaged is published
  with `IMAGE_FLAG_SDK_WARNING`. A frame that arrives with fewer bytes than an image has is
  dropped, and logged the first time.

## Stereo cameras

Two images belong together when the sensors exposed them at the same moment, and the camera
is what makes that so: its sensors share a trigger. What is left to the host is to know
which two images came from one trigger. V4L2 cameras do that in one of two ways.

**One device, both images in one frame.** The camera puts the left and the right image into
the same frame, and the host gets them in one buffer with one frame number and one time.
The images cannot be taken apart wrongly, whatever the host drops. `y8i` is such a format:
every pixel is two bytes, the left image's and the right image's, as the infrared pair of an
Intel RealSense D400 camera delivers them. The plugin publishes the two as `<camera>/left`
and `<camera>/right` of one frame set. This is the way to read a stereo camera when the
camera offers it.

**Two devices, one per sensor.** Each sensor is a video node of its own, and the host pairs
the frames by their times. The pairing is as good as the cameras' common trigger and the
drivers' times, and a frame that one device drops leaves the other's without a partner. The
plugin does not pair two devices: each is a camera of its own, with its own frame sets.

## A camera that is not there, or stops

- **A device that cannot be opened** leaves that camera out: a node that is missing, that
  another program streams from, that is no capture device, or that has no format, size or
  rate the camera asked for. The plugin logs the reason once, serves its other cameras, and
  looks again every two seconds.
- **A camera that is unplugged**, or that streams and delivers no frame for two seconds, is
  let go of and opened again when it is back. Readers stay connected and see `generation`
  go up. So a camera that waits for an outside trigger is opened again whenever the trigger
  is idle for that long.
- **Only an option the backend does not accept stops the plugin**, and it is checked before
  a device is touched: a format the plugin does not read, a `width` without a `height`.

## Measuring

`camera_bench` reads the camera like any other reader and prints where each frame set was
at each step ([Measuring](../camera_synthetic/README.md#measuring)). `sdk ready -> published`
is the plugin's copy. For a stereo pair of an Intel RealSense D415 on USB 3, read on a
workstation, its median was 0.08 ms at 848x480 and 90 frames a second, 0.18 ms at 1280x720
and 30, and 0.40 ms at 1920x1080 and 25; `published -> reader` stayed under 0.1 ms. For the
same camera's colour sensor in `yuyv` at 1920x1080 and 30 it was 0.50 ms.

## Layout

- `core/`: the capture code, the plugin's backend. A static library, so that the tests open
  cameras without the plugin's process.
- `app/`: the `camera_v4l2_plugin` executable: a `main` that hands the backend to
  `run_camera_plugin`.
- `plugin.yaml`: the manifest the plugin manager reads.

## Tests

`tests/cpp/plugins/camera_v4l2`, run with `ctest -L camera_v4l2`.

- **Unit** (`ctest -L unit`), which need no camera: the options the backend refuses, before
  it opens a device; a device that is missing or is no camera leaves the camera out with the
  reason; an image of pixel pairs is split into its left and right image.
- **Device** (`ctest -L device`), each skipped where no camera with the format is plugged
  in: a grey camera, a colour camera and a stereo camera are read from another process, and
  what holds for the frame sets of every camera holds for theirs; the plugin serves what it finds with
  `--auto`, leaves out a camera that is not there, and runs with none.
