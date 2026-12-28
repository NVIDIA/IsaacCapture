<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# OAK camera plugin

A camera plugin for Luxonis OAK cameras, through DepthAI. A camera is the stereo pair of a
device, whose two images are captured together and published as one frame set, or the
device's colour sensor. One device can serve both, as two cameras.

Like every camera plugin it is one process that owns its cameras and serves their frames to
any number of readers, which read its buffers in place through a
[`CameraReader`](../../core/camera/README.md#reading-cameras).

```yaml
# ~/.config/isaaccapture/cameras.yaml
cameras:
  head:
    backend: oak          # the stereo pair: head/left and head/right
  face:
    backend: oak
    sensor: color         # the same device's colour sensor: face/color
```

```bash
camera_oak_plugin
```

```cpp
CameraReader reader = CameraReader::open("head");
while (auto frames = reader.next(std::chrono::seconds(1)))
{
    const ImageView left = frames->image(0); // head/left, gray8
}
```

This plugin publishes pixels. `src/plugins/oak` is another plugin for the same cameras, which
records the video the device encodes itself; the two are built by different options and do
not share a device at the same time.

## Building it

The plugin is built with `-DBUILD_PLUGIN_CAMERA_OAK=ON`, on Linux, where
[DepthAI](https://github.com/luxonis/depthai-core) 3 is installed: its C++ library, not the
Python package. It is found as a CMake package; point `CMAKE_PREFIX_PATH` at its install
prefix when it is not in a default place. Without it the plugin is skipped with a warning.
Installing it is described on the
[OAK camera page](../../../docs/source/device/cameras/oak.rst#read-frames-camera_oak).

## Running it

The arguments are those of every camera plugin
([Running a plugin](../../core/camera/README.md#running-a-plugin)): `--camera`, `--config`,
`--auto`, `--instance`, `--endpoint`, `--slots`. The plugin's name for the plugin manager is
`camera_oak`, and it listens on `camera-oak.sock` unless it is told otherwise.

With `--auto`, or with no configuration file and no `--camera`, the plugin serves the stereo
pair of every device that is plugged in and free, each as a camera called `oak-<device id>`.

## Options of an OAK camera

| Option | Default | Takes |
|---|---|---|
| `device` | the first device that is found, kept while the plugin runs | the device's id, as DepthAI prints it |
| `sensor` | `stereo` | `stereo` for the left and right sensor as a pair, `color` for the colour sensor |
| `width` | 640 | 64 to 1280 |
| `height` | 400 | 64 to 800 |
| `fps` | 60 | 1 to 60 |
| `memory` | `host` | `host` for frames in host memory, `gpu` for frames on a GPU |
| `gpu` | 0 | with `memory=gpu`: the device, by its index in the plugin's process |
| `imu` | 0 | 0 for no inertial samples, or how many a second, up to 500; the device takes the closest rate its sensor has |

An option the plugin does not know is an error. Two cameras may name the same device when
they ask for different sensors; a sensor is one camera's, and so is the device's inertial
sensor.

The defaults are the size at which the device is fastest, not its largest: see
[Measuring](#measuring). The device scales its sensor's image to the size asked for and
crops it when the shape differs.

## What a camera publishes

- **`sensor: stereo`**: the group `head` with the streams `head/left` and `head/right`,
  `gray8`. The two sensors are synchronised, and the device gives the images of one capture
  the same sequence number: the plugin publishes two images as a frame set only when their
  numbers are equal. An image whose partner does not come within two frame periods, or came
  and was replaced, is dropped; the plugin logs how many, at most every ten seconds.
- **`sensor: color`**: the group `face` with the one stream `face/color`, `nv12`, which is
  what the device's image processor produces without a further conversion.
- **Memory.** The device sends its images over USB, so they arrive in host memory and are
  copied once: into shared host memory, or with `memory=gpu` to the GPU, where a reader
  gets them on the device ([A camera on a GPU](../../core/camera/README.md#a-camera-on-a-gpu)).
  The upload is then done once, in the plugin, for all readers.
- **Camera parameters**
  ([Camera parameters and inertial samples](../../core/camera/README.md#camera-parameters-and-inertial-samples)).
  The images are as the sensors see them, not rectified, so each stream has the lens's
  distortion as the device was calibrated with it: OpenCV's model with its fourteen
  coefficients, or the fisheye model with four. The pinhole is that of the image as it is
  published, which the device crops and scales from the sensor's; the plugin takes it from
  each sensor's first image, because only the image says how it was cropped. A shorter list
  of coefficients is filled up with zeros to a length OpenCV takes, and a stream whose image
  gives no usable lens, as on a device that was never calibrated, is published without one.
  The reference
  frame of a device's cameras is its left sensor's: the right sensor and the colour sensor
  are where the device's calibration puts them from there. A stream states its sensor's
  shutter, by the name the device gives the sensor: global for the OV9282, OV9782, OV7251
  and AR0234, rolling for the IMX378, IMX214, IMX462, IMX477, IMX577, IMX582 and IMX586, and
  unknown for any other.
- **Inertial samples**, with `imu=RATE`, from the one camera of a device that asks: the
  accelerometer's and the gyroscope's reports as the device pairs them, uncalibrated, at the
  gyroscope's time, which DepthAI gives on the host's monotonic clock. The rate in the
  description is the one asked for. Where the sensor is comes from the device's
  calibration, which on some devices was not measured and is close to zero.
- **Times.** `timeline.capture_ns` is DepthAI's time for the image, which marks the end of
  its exposure, as each stream's `capture_moment` says, and which DepthAI gives on the
  host's monotonic clock; for the pair it is the left image's, and the two are exposed
  together. `timeline.sdk_ready_ns` is when the images
  of the frame set were all there. `device_time_ns` is the same moment on the device's own
  clock, which is not synchronised to the host, and `device_frame_id` is the device's
  sequence number for the image. The pair and the colour sensor of one device are two
  cameras, and nothing says which colour image belongs to which pair: their `capture_ns`
  are on one clock, so a reader takes the colour image whose capture time is nearest.
  Whether the three were exposed at the same moment depends on the device.

## A device that is not there, or stops

As for every camera plugin
([Running a plugin](../../core/camera/README.md#running-a-plugin)):

- A device that is not plugged in, or is used by another process, is logged once. The plugin
  serves its other cameras, or none, and looks for the device again every two seconds.
- A device that goes away while the plugin runs is let go of, with every camera on it, and
  connected to again when it is back; the readers of its cameras stay connected and see a new
  generation. It counts as gone when DepthAI says its connection is lost, or when a camera
  on it sends no frame set for two seconds (four frame periods, if that is longer).
- DepthAI would connect again by itself, and after a device went away it waits for it to
  fetch a crash report. Both hold the device just when the plugin wants it back, so the
  plugin turns them off: it sets `DEPTHAI_CRASHDUMP_TIMEOUT=0` in its own process unless
  that variable is set already.
- The plugin closes the connection to a device that is gone before it closes the device.
  Closing the connection resets the link: a device that still listens restarts at once,
  and DepthAI ends the two threads it has for the link and lets go of the USB device.
  DepthAI then logs "Device crashed. Crash dump retrieval disabled." for the device.
- Measured with USB resets of an OAK-D W on DepthAI 3.1.0 (December 2026), two cameras and
  the inertial sensor of one device with a reader on each camera. A reset fails the transfer
  in flight and leaves the device on the bus: DepthAI gives up every read that was waiting
  for it, so some streams of the device stop while it goes on sending. Frames reached the
  readers again 6.0 to 7.7 seconds after a reset in 70 runs of one reset each, and 5.4 to
  8.3 seconds after it in four runs of six resets. The readers stayed connected, the
  plugin had the threads after each return that it had before the reset, and every plugin
  stopped cleanly; the same in eight runs with DepthAI's own log at debug
  (`DEPTHAI_LEVEL=debug`). Two more resets stopped no stream: the pair lost three images
  and went on.
- What the order and the reset are for, measured on the same device and day. Closed without
  the reset, the device runs on until its own watchdog restarts it, and frames are back 5 to
  20 seconds after a USB reset. After 22 of 41 losses a thread of DepthAI stayed, looping on
  a read that fails and keeping a processor busy: up to five of them in a plugin that had
  lost the device six times, and each of the three such plugins crashed when it was
  stopped. With DepthAI's log at debug the close did not return in four runs of eight.
  Closed with the reset but the device before its connection, three plugins of 24 crashed
  in the close.
- A camera that names no `device` is opened again on the device it was first opened on.
  Another device that is free meanwhile is not taken for it: its readers have the first
  one's parameters. To put another device in its place, start the plugin again.
- A camera that asks for a sensor another camera of the plugin has is left out, with a
  warning that names the other camera.
- A camera whose sensor sends no first image within five seconds is left out too. While
  another camera of its device runs it cannot join: a device takes its cameras before it
  begins to send. It is opened with the others the next time the device is, after the
  device went away or with the plugin.
- A device that is not on a USB 3 port and cable is served with a warning: it will be late
  or drop frames.

## Measuring

`camera_bench` reads any camera plugin
([Measuring](../camera_synthetic/README.md#measuring)). An OAK-D W on USB 3, read by
`camera_bench` in another process (November 2026, medians):

| Camera | images there -> published | sent -> reader | capture -> reader |
|---|---|---|---|
| stereo, 640x400, 60 fps | 49 us | 50 us | 11.8 ms |
| stereo, 640x400, 60 fps, `memory=gpu` | 97 us | 58 us | 11.9 ms |
| stereo, 640x400, 60 fps, `imu=400` | 26 us | 41 us | 13.6 ms |
| stereo, 1280x800, 30 fps | 201 us | 61 us | 27.9 ms |
| stereo, 1280x800, 60 fps | 175 us | 46 us | 32.6 ms |
| colour, 640x400, 60 fps | 31 us | 57 us | 15.2 ms |
| colour, 1280x800, 30 fps | 145 us | 57 us | 19.5 ms |

Nearly all of `capture -> reader` is the device's own time and the USB transfer. The pair
at 1280x800 and 60 fps is at the device's limit: one frame set in a hundred is more than
70 ms old. With the inertial sensor on, the images take about two milliseconds longer to
arrive from the device.

## Tests

`ctest -L camera_oak` (`tests/cpp/plugins/camera_oak`):

- **Unit**: the options the backend refuses, checked before it looks for a device.
- **Device**: the cases that need an OAK camera, skipped where none is plugged in and free.
  They start the plugin as a process and read it from the test's: the stereo pair in host
  memory and on a GPU, with the times and numbers of every frame set, both eyes carrying
  one sequence number, that what arrives is a picture, and that a frame set which is held
  stays as it is while the camera writes its pool round; the colour sensor beside the pair
  from one device; a second camera refused the same sensor, and the same inertial sensor; a
  device found with `--auto`; and a plugin that runs without a device that is not there.
  Each stream has a lens with its distortion and a place on the device, and the inertial
  samples come with the frame sets of the camera that asked, in the order of their times,
  and measure gravity in SI units. They take the device one at a time (a CTest resource
  lock).
