<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

<a id="cameras"></a>

# Cameras

A teleoperation or data-capture setup uses cameras for the operator’s view of the robot,
for the images a model runs on, and for the video that is recorded with a demonstration.
Isaac Capture’s camera interface gives an application one way to read all of them, whether
the frames come from a stereo camera on a workstation, the sensors of a Jetson, or a test
pattern with no camera attached.

The interface has two sides. A **camera plugin** is a small program that owns the cameras of
one vendor’s SDK or of one camera framework, such as Argus or SIPL on a Jetson, and
publishes their images. Your application is a **reader**: with `CameraReader`, in C++ or
Python, it names the camera it wants and receives the images of each capture together, as a
**frame set**. The application never touches a camera SDK or framework, several applications
can read one camera at the same time, and changing the camera means changing a
configuration file.

Reading through a plugin adds almost no latency. The SDK or framework writes each image into
memory that the plugin shares, and a reader is handed that same memory to look at in place:
in host memory, on a GPU, or on a Jetson in a hardware buffer that also goes straight to the
encoder. What passes between the plugin and a reader is a short message, never the pixels.

![A camera feeds a camera plugin, one per vendor or SDK, in which a backend writes
into shared buffers. Readers, any number of them, read from those buffers.](../../_images/camera-interface.svg)

A reader runs on the machine its camera plugin runs on. To send a camera’s images to another
machine or to a headset, see [Televiz](../../references/televiz.md) and
[Camera Streaming](../../references/camera_streaming.md).

This page lists the supported cameras, gets you a first frame, and then covers how an
application reads frames and how a camera plugin is run.

<a id="supported-cameras"></a>

## Supported cameras

**V4L2 cameras**

USB and other cameras with a Linux driver. Colour, grey, or a stereo pair from one
device. No SDK.

`camera_v4l2`

[V4L2 cameras](v4l2.md)

**Jetson cameras**

CSI and GMSL cameras. `nv12` in the board’s hardware buffers.

`camera_argus` · `camera_sipl`

[Jetson cameras](jetson.md)

**ZED cameras**

Stereolabs stereo cameras. Rectified left and right images, on the GPU.

`camera_zed`

[ZED cameras](zed.md)

**OAK cameras**

Luxonis OAK devices. The stereo pair or the colour sensor, as pixels.

`camera_oak`

[OAK cameras](oak.md)

Without a camera, `camera_synthetic` publishes a test pattern whose every byte follows
from the frame number. It needs no SDK and ships in the Python package, and the
[quick start](#cameras-quick-start) below uses it. For a camera that has no plugin yet,
see [Add a New Camera](add_camera.md).

<a id="cameras-quick-start"></a>

<a id="quick-start"></a>

## Quick start

These four steps run on any Linux machine. With a real camera, the plugin’s name and the
camera’s options differ, and a camera that publishes on a GPU, as a ZED camera does by
default, is read as [Frames on a GPU](#cameras-frames-on-a-gpu) shows.

**1. Name the camera.** One file names the cameras of every camera plugin of a user: an id,
the `backend` that serves it, and that backend’s options.

```yaml
# ~/.config/isaaccapture/cameras.yaml
cameras:
  head:                  # the id readers ask for
    backend: synthetic   # the plugin that serves it
    width: 1280          # an option of that plugin
```

**2. Start the plugin.** It serves the cameras of that file whose `backend` is its own.

### From Python

```python
from isaaccapture.plugin_manager import PluginManager
from isaaccapture.teleop_session_manager import BUNDLED_PLUGINS_DIR

manager = PluginManager([str(BUNDLED_PLUGINS_DIR)])
plugin = manager.start("camera_synthetic", "camera")
input("The plugin runs. Press Enter to stop it.\n")
plugin.stop()
```

### By hand

```bash
./build/src/plugins/camera_synthetic/app/camera_synthetic_plugin
```

**3. Read the frames** from any other process. The reader finds the plugin that publishes
`head`; neither side is told where the other is.

### Python

```python
from isaaccapture.camera import CameraReader

with CameraReader.open("head") as reader:
    for frames in reader:                # the newest frame set
        left = frames.image(0).array()   # the plugin's buffer, no copy
```

### C++

```cpp
// CMake target camera::camera, namespace core::camera
#include <camera/camera_reader.hpp>

CameraReader reader = CameraReader::open("head");
while (auto frames = reader.next(std::chrono::seconds(1)))
{
    const ImageView left = frames->image(0);
    process(left.plane(0), left.stream->width, left.stream->height,
            left.stream->planes[0].stride_bytes);
}
```

**4. Check it.** `camera_bench` is a reader that lists what is published and prints where
each frame set spent its time. It is built beside the synthetic plugin, in
`build/src/plugins/camera_synthetic/tools`.

```bash
camera_bench                             # what this user's plugins publish
camera_bench --group=head --frames=600   # each step's time, per frame set
```

### Options of the synthetic camera

| Option            | Default   | Takes                                                           |
|-------------------|-----------|-----------------------------------------------------------------|
| `width`, `height` | 1280, 720 | 16 to 8192                                                      |
| `fps`             | 60        | 1 to 1000                                                       |
| `streams`         | 2         | 1 to 8, captured together as one frame set                      |
| `format`          | `bgra8`   | `bgra8`, `rgba8`, `gray8`, `nv12`, `yuyv`                       |
| `memory`          | `host`    | `host`, or `gpu` for frames on a GPU, on the device `gpu` names |
| `imu`             | 0         | 0 for no inertial sensor, or its samples per second, up to 2000 |

A camera `head` with two streams publishes `head/left` and `head/right`. Frame
`n` of stream `s` starts with `n` as eight little-endian bytes, and every other
byte is `(n + 17 * s) & 0xff`; `camera_bench --check-synthetic` checks every byte.
The plugin is [src/plugins/camera_synthetic](https://github.com/NVIDIA/IsaacCapture/tree/main/src/plugins/camera_synthetic).

<a id="read-frames"></a>

## Read frames

`CameraReader` is the same in C++ and in Python (`isaaccapture.camera`). Its full
reference is “Reading cameras” in [src/core/camera/README.md](https://github.com/NVIDIA/IsaacCapture/blob/main/src/core/camera/README.md).

<a id="open-a-camera"></a>

### Open a camera

`open` takes the camera’s id. It asks the camera plugins of this user which one publishes
the camera, and reads from that one. A reader never starts a plugin, and one reader reads
one camera.

### Python

```python
from isaaccapture.camera import CameraGroupNotPublished, CameraReader

# The newest frame set each time: a viewer, a live encoder, a model.
with CameraReader.open("head") as reader:
    ...

# Every frame set in order, three held at a time: a recorder.
with CameraReader.open("head", order="in_order", window=3) as recorder:
    ...

# From one plugin, by its instance name.
with CameraReader.open("head", instance="zed") as reader:
    ...

# No running plugin publishes "head" yet: open again later.
try:
    reader = CameraReader.open("head")
except CameraGroupNotPublished:
    ...
```

### C++

```cpp
// The newest frame set each time: a viewer, a live encoder, a model.
CameraReader reader = CameraReader::open("head");

// Or every frame set in order, three held at a time: a recorder.
ReaderOptions every_frame;
every_frame.order = DeliveryOrder::IN_ORDER;
every_frame.window = 3;
CameraReader recorder = CameraReader::open("head", every_frame);
```

| Error                     | Meaning                                                                                                                                                  | What to do                  |
|---------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------|
| `CameraGroupNotPublished` | No plugin that answers publishes the camera.                                                                                                             | Open again later.           |
| `CameraReaderError`       | The camera cannot be read as asked: two plugins publish it, the reader does not fit<br/>the plugin’s pool, or this build cannot map the camera’s memory. | Fix what the message names. |
| `CameraDisconnected`      | The plugin is gone.                                                                                                                                      | Open again once it runs.    |
| `CameraWindowExhausted`   | The reader already holds as many frame sets as its window.                                                                                               | Give one back first.        |

<a id="choose-the-order"></a>

### Choose the order

| Order              | For                               | What the reader gets                                                                                                                                                                                                                                                                                                           |
|--------------------|-----------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `newest` (default) | A viewer, a live encoder, a model | The newest frame set at the moment it asks. Nothing waits for a busy reader, so it<br/>never gets an old frame, and `skipped` says how many it passed over.                                                                                                                                                                    |
| `in_order`         | A recorder                        | Every frame set, in sequence, for as long as it keeps up. Give it a **window**, the<br/>number of frame sets it holds at once, large enough for its slowest step. A reader<br/>that falls further behind than that sees it in `skipped`. The pool has to hold<br/>twice the window: see “How many slots a camera needs” below. |

<a id="hold-a-frame-set-only-while-you-use-it"></a>

### Hold a frame set only while you use it

A frame set is a hold on its buffers. The pixels stay as they are until it is given back,
and the plugin cannot reuse those buffers meanwhile. In C++ it is given back when the
`FrameSet` goes out of scope. In Python an array keeps its frame set held for as long as
the array exists, and `for frames in reader` lets go of the previous one at each step.

Give a frame set back only when nothing reads it any more. A read that was queued on a GPU,
or an encoder that was handed the buffer, may still be at work after the call returns.

<a id="when-no-frame-comes"></a>

### When no frame comes

| What happened                                 | What the reader sees                                         | What to do                                                                                |
|-----------------------------------------------|--------------------------------------------------------------|-------------------------------------------------------------------------------------------|
| No frame set within the timeout               | `next` returns nothing                                       | Call it again. The reader decides how long is too long.                                   |
| The camera was unplugged                      | Timeouts, then frame sets again with `generation` one higher | Keep the reader. Nothing has to be opened again.                                          |
| The plugin stopped                            | `CameraDisconnected`                                         | Open again once the plugin runs.                                                          |
| The reader was slower than the camera         | `skipped` above zero, and a gap in `sequence`                | Nothing, for a live reader. A recorder opens `in_order`.                                  |
| A capture was dropped before it was published | A gap in an image’s `device_frame_id`                        | If the plugin’s log says its pool was full, hold fewer frame sets or raise<br/>`--slots`. |

<a id="know-how-old-a-frame-is"></a>

### Know how old a frame is

Every frame set carries a `timeline` on the host’s monotonic clock.

| Time           | When                                                                                                                                                                                 |
|----------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `capture_ns`   | The frame’s capture time. The stream’s `capture_moment` says which moment of the<br/>exposure it marks, and is unknown where the camera’s SDK does not say, as for a ZED<br/>camera. |
| `sdk_ready_ns` | The SDK or framework handed the image to the plugin.                                                                                                                                 |
| `published_ns` | The plugin published the frame set.                                                                                                                                                  |
| `sent_ns`      | The frame set was sent to this reader.                                                                                                                                               |

Each image of a frame set also carries `device_time_ns`, the time on its sensor’s own
clock, and `device_frame_id`, the number of its capture.

<a id="cameras-frames-on-a-gpu"></a>

<a id="frames-on-a-gpu"></a>

### Frames on a GPU

A camera may publish on a GPU, and `stream.on_gpu` says so. The reader then gets the image
on the device, still without a copy.

### Python

```python
plane = frames.image(0).cuda_array()   # on the device plane.device
with cupy.cuda.Device(plane.device):
    left = cupy.asarray(plane)
# or: left = torch.as_tensor(plane, device=f"cuda:{plane.device}")
```

### C++

```cpp
const ImageView left = frames->image(0);
if (left.stream->on_gpu())
{
    process_on_gpu(left.cuda_plane(0), left.cuda_device_index,
                   left.stream->planes[0].stride_bytes);
}
```

### Jetson encoder

```cpp
const ImageView left = frames->image(0);
encoder.queue(left.dmabuf);   // the image's buffer, as a DMA-BUF
// keep `frames` until the encoder has read it
```

- The memory is read-only. An operation in place needs a copy first.
- Keep the frame set until the device has finished reading it.
- On a workstation, a hardware encoder needs the image copied into memory of its own
  first. On a Jetson the encoder takes `dmabuf` as it is.

### Camera parameters and inertial samples

What a camera knows of itself is in the group’s description. What it does not know is
empty, not zero.

```python
lens = reader.group.streams[0].intrinsics   # None when the camera has none
flat = cv2.undistort(pixels, lens.matrix, np.array(lens.distortion))
turned = frames.imu["angular_velocity"]     # (samples, 3), in rad/s
```

- `intrinsics`: a pinhole in pixels and the lens’s distortion, in OpenCV’s order.
- `pose`: where the sensor is in the camera’s reference frame, in metres.
- A camera that has neither gets them from a calibration file: see [Add a Camera’s Calibration](calibration.md).
- `shutter`, `capture_moment`, `color_range`, `color_matrix`: how the sensor
  exposes, and how a luma and chroma image is to be read.
- `frames.imu`: the inertial samples since the frame set before, in SI units, on the
  same clock as the timeline.

<a id="run-a-camera-plugin"></a>

## Run a camera plugin

Every camera plugin takes the same arguments and reads the same file, because all of that
is the camera library. What differs is a camera’s options, which each plugin’s page lists.

<a id="name-the-cameras"></a>

### Name the cameras

One file serves all the camera plugins of a user. Each plugin takes the cameras whose
`backend` is its own and leaves the others to their plugins.

```yaml
# ~/.config/isaaccapture/cameras.yaml
cameras:
  head:
    backend: zed          # served by camera_zed_plugin
    resolution: hd720
  wrist:
    backend: oak          # served by camera_oak_plugin
    sensor: color
    calibration: wrist.yaml   # optional: the camera's lens and pose
slots: 8                  # frames kept per stream
```

A camera’s `calibration` names a file with the lens and the pose of its streams, for a
camera that has none of its own; see [Add a Camera’s Calibration](calibration.md).

A plugin takes its cameras from the first of these that is given:

1. `--camera=ID[:KEY=VALUE,...]` on the command line, once per camera.
2. `--config=FILE`, or the file above when it exists.
3. Whatever it finds plugged in, for a plugin that can look. `--auto` asks for this
   outright.

<a id="start-it"></a>

### Start it

An application starts a camera plugin through the plugin manager, like every Isaac Capture
plugin, and the handle it gets stops the plugin again. A plugin can also be run by hand or
as a service. `SIGINT` and `SIGTERM` stop it cleanly.

### Python

```python
from isaaccapture.plugin_manager import PluginManager

manager = PluginManager(["install/plugins"])
plugin = manager.start("camera_zed", "camera")
...
plugin.stop()
```

### C++

```cpp
core::PluginManager manager({ "install/plugins" });
std::unique_ptr<core::Plugin> plugin =
    manager.start("camera_zed", "camera", { "--camera=head" });
```

### By hand

```bash
./install/plugins/camera_zed/camera_zed_plugin --camera=head
```

<a id="arguments"></a>

### Arguments

| Argument                      | What it does                                                                                                                                                                                  |
|-------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--camera=ID[:KEY=VALUE,...]` | One camera: the id readers ask for, and its options. Once per camera.                                                                                                                         |
| `--config=FILE`               | The cameras to serve, instead of `~/.config/isaaccapture/cameras.yaml`.                                                                                                                       |
| `--auto`                      | Serve what is found plugged in, whatever a file says.                                                                                                                                         |
| `--instance=NAME`             | Listen on `camera-NAME.sock`, for a second plugin of the same kind with cameras of<br/>its own. Otherwise a plugin listens on `camera-<backend>.sock` in<br/>`$XDG_RUNTIME_DIR/isaaccapture`. |
| `--endpoint=PATH`             | Listen on this socket file. A reader is then told the path.                                                                                                                                   |
| `--slots=N`                   | Frames kept per stream, 8 by default.                                                                                                                                                         |

#### IMPORTANT
**A camera that is not there does not stop the plugin.** The plugin runs with whichever
of its cameras are there, looks for the others every two seconds, and opens a camera
again that was unplugged. Its readers stay connected. Only a mistake in the
configuration stops it: an option it does not know, or a file without a camera for it.

### How many slots a camera needs

A stream’s pool holds the newest frame set, what the camera’s SDK or framework needs in
hand to go on capturing, and the windows of all its readers. A reader that does not fit
is refused when it opens the camera, with the numbers. When readers want every frame in
order, the frame sets waiting for them are kept in place of the newest one: as many as
the largest of their windows. An in-order reader with a window of three therefore needs
six slots, and what the SDK or framework keeps in hand. A Python reader’s window is two
unless it asks for another, a C++ reader’s one. Readers that are open at the same time
add up, so raise `--slots` for readers that hold more.

<a id="let-an-agent-do-it"></a>

## Let an agent do it

The repository carries its rules for coding agents beside the code, as `AGENTS.md`
files. To add camera input to an application, paste this into a coding agent:

```text
Add camera input to my application with Isaac Capture's CameraReader.
Follow "Reading cameras" in
https://github.com/NVIDIA/IsaacCapture/blob/main/src/core/camera/README.md
Do not link a camera SDK, and do not start the plugin from the reader.
Keep a frame set only while its pixels are in use.
Check the result with camera_bench.

My camera's id, its plugin, and what reads the frames: <fill in>
```
