<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Argus camera plugin

A camera plugin for the cameras on a Jetson's CSI ports, through Argus. A camera is one
sensor, or a pair of sensors that are triggered together and published as one frame set.

Like every camera plugin it is one process that owns its cameras and serves their frames to
any number of readers, which read its buffers in place through a
[`CameraReader`](../../core/camera/README.md#reading-cameras). Argus writes each image
into a hardware buffer of the camera's pool, and that buffer is what a reader gets: nothing
is copied between the sensor and a reader, or a reader's encoder.

```yaml
# ~/.config/isaaccapture/cameras.yaml
cameras:
  head:
    backend: argus
    left: 0               # the pair: head/left and head/right
    right: 1
  wrist:
    backend: argus
    device: 4             # one sensor: wrist/0
    layout: blocks        # only encoded: the encoder's own layout
```

```bash
camera_argus_plugin
```

```cpp
CameraReader reader = CameraReader::open("head");
while (auto frames = reader.next(std::chrono::seconds(1)))
{
    const ImageView left = frames->image(0);           // head/left, nv12, on the GPU
    process_on_gpu(left.cuda_plane(0), left.cuda_plane(1), left.stream->planes[0].stride_bytes);
    encoder.queue(left.dmabuf);                        // and a buffer the encoder takes as it is
}
```

The images are the plugin's buffers, and they stay as they are for as long as `frames`
exists. An encoder that was handed `dmabuf`, or a CUDA stream with a read queued on it, may
still be reading when the call returns: keep the frame set until it has finished
([A camera on a GPU](../../core/camera/README.md#a-camera-on-a-gpu)).

## Building it

The plugin is built with `-DBUILD_PLUGIN_CAMERA_ARGUS=ON`, on a Jetson with the Jetson
Multimedia API installed (`nvidia-l4t-jetson-multimedia-api`), which brings the Argus
headers; the libraries are the board's own. Without them the plugin is skipped with a
warning. The camera library is then built with dmabuf memory, the board's hardware buffers
([A camera on a GPU](../../core/camera/README.md#a-camera-on-a-gpu)), which this plugin
needs, and for which it also needs the CUDA Toolkit.

The plugin supports JetPack 6.x and 7.x. It is built for the JetPack the board runs: the
board's buffer structures differ between JetPack 6 and JetPack 7.

Argus runs in the plugin's process, which then owns the board's cameras: `nvargus-daemon`, which
a Jetson runs by default, has to be stopped, and no other camera program runs beside the
plugin.

```bash
sudo systemctl stop nvargus-daemon      # and `disable`, on a board that is the plugin's
```

`-DCAMERA_ARGUS_USE_DAEMON=ON` builds the plugin as a client of that daemon instead, beside
the board's other camera programs. Everything the plugin asks Argus about an image is then
a call to the daemon, which costs about 0.13 ms a frame set ([Measuring](#measuring)).

## Running it

The arguments are those of every camera plugin
([Running a plugin](../../core/camera/README.md#running-a-plugin)): `--camera`, `--config`,
`--instance`, `--endpoint`, `--slots`. The plugin's name for the plugin manager is
`camera_argus`, and it listens on `camera-argus.sock` unless it is told otherwise.

The plugin does not look for cameras. The sensors on a board's CSI ports are the ones its
device tree names, and which two of them are a pair is for the configuration to say, so a
camera is always named: in the configuration file, or with `--camera`.

```bash
camera_argus_plugin --camera=head:left=0,right=1 --camera=wrist:device=4,layout=blocks
```

## Options of an Argus camera

| Option | Default | Takes |
|---|---|---|
| `device` | 0 | one sensor, by its index in Argus's list of camera devices |
| `left`, `right` | none | the two sensors of a pair, by the same index; given together, and instead of `device` |
| `mode` | 0 | the sensor mode, by its index in the sensor's list of modes; it sets the image's size |
| `fps` | the mode's fastest | images per second, held: a rate the mode does not have leaves the camera out |
| `layout` | `rows` | `rows` for buffers CUDA has addresses for, `blocks` for the encoder's own layout |
| `exposure_us` | automatic | fixed exposure in positive whole microseconds, within the sensor mode and frame duration |
| `analog_gain` | automatic | fixed positive gain multiplier supported by the sensor mode |
| `digital_gain` | automatic | fixed positive ISP gain multiplier supported by the camera |

An option the plugin does not know is an error. A sensor belongs to one camera.

Fixed controls are optional and apply to both eyes of a pair. Omit a control to leave
it under Argus control; zero is not an automatic-mode sentinel. Unsupported hardware
values leave that camera unavailable with a reason; malformed values stop configuration
before Argus is opened. Restart the plugin to apply configuration changes.

For a controlled S56 latency experiment, add these settings to the camera entry:

```yaml
cameras:
  head:
    backend: argus
    left: 0
    right: 1
    mode: 0
    fps: 30
    layout: blocks
    exposure_us: 9000
    analog_gain: 1.3
    digital_gain: 1.0
```

Verify the mode and supported ranges on your camera. When any fixed control is requested,
the plugin logs the exposure and gains reported by Argus for each sensor's first capture,
including after recovery. Sensor quantization can make applied values differ slightly
from requested values. There are no additional per-frame metadata queries after that log.
White balance remains automatic. Fixed controls can reduce brightness pumping in a
flashing scene, but may underexpose or overexpose a changing scene; they are not the default.
Exposure also affects optical latency outside SDK-ready-to-viewer timing.

## What a camera publishes

- **One sensor**: the group `wrist` with the one stream `wrist/0`. **A pair**: the group
  `head` with the streams `head/left` and `head/right`. The images are `nv12`, at the size
  of the sensor's mode, as the board's image processor makes them from the sensor's data.
- **Memory.** The images are in dmabuf memory, the board's hardware buffers, which are on
  the GPU: `stream->on_gpu()` holds, `cuda_plane()` gives a plane's address, and `dmabuf` is
  the image's buffer for the board's encoder and image hardware. A buffer's rows are longer
  than the image is wide for most sizes; `planes[i].stride_bytes` says how long.
- **`layout`.** In `rows`, the default, an image can be read through CUDA and encoded. In
  `blocks` it can only be encoded, or converted by the board's image hardware: it has a
  `dmabuf` and no address. Blocks are the encoder's own layout and save it converting every
  image, so a camera that is only streamed or recorded is configured for blocks, and one
  that anything else reads for rows.
- **A pair.** Each sensor has an Argus session of its own, and the two images of a frame
  set are the ones whose frames began together: Argus stamps each image with the sensor's
  start of frame, and two images less than half a frame apart are of one moment. An image
  whose partner does not come is dropped, and its buffer goes straight back to Argus; the
  plugin logs how many, at most every ten seconds. Sensors that are not triggered together
  still pair, by the start of frame nearest to each other's. With the first pair of a start
  the plugin logs how far apart the two sensors begin their frames, and each image carries
  its own start of frame in `device_time_ns`, so a reader can hold a pair to a limit of its
  own. A pair whose sensors deliver and whose images are never of one moment publishes
  nothing: after the silence that ends a camera it is reported lost and opened again.
- **An image Argus says nothing of is dropped.** After a capture error Argus can hand over
  an image without its metadata, and with it without its number and its start of frame.
  The plugin gives the buffer back, goes on, and logs how many; readers see the gap in the
  sensor's capture numbers.
- **The rate is held.** The plugin fixes the frame duration, at `fps` or at the mode's
  fastest. Left free, Argus stretches the exposure, and the frame with it, in dim light.
  Antibanding is off. Exposure and gain are automatic unless fixed controls are supplied;
  white balance remains automatic.
- **Times.** `device_time_ns` is the sensor's start of frame on the board's counter, in
  nanoseconds, as Argus gives it. `timeline.capture_ns` is the same moment on the host's
  monotonic clock, for a pair the left sensor's; it marks the end of the first row's
  exposure, as each stream's `capture_moment` says. The two clocks are read together for
  it, and a reading that was interrupted is not used: the last good one stands, for a
  second. A frame set goes out without a capture time when the counter cannot be read, when
  no reading was good for a second, or when the result is not a time in the last second, and
  the plugin warns how many did. `timeline.sdk_ready_ns` is when Argus
  handed the image over, for a pair the later of the two. `device_frame_id` is Argus's
  count of the sensor's captures, those it makes for itself included, which each sensor
  counts by itself: the two images of a pair's frame set carry different numbers, and a gap
  in one sensor's numbers is what that sensor lost before publication, a frame Argus had no
  buffer for among them.
- **Colour.** An image's luma is in full range (`color_range`): measured on an AGX Orin with
  a stereo pair, it spans 0 to 255, and three to four values in a hundred are outside 16 to
  235.
  The board calls the buffer Argus writes into limited range, so a program that hands the
  buffer to the board's encoder or image hardware says the range itself. Argus does not say
  which matrix its chroma is in, and the plugin states none (`color_matrix` is unknown).
- **No lens and no pose.** Argus does not give them for these sensors, so a stream has
  neither, and its `shutter` is unknown. The plugin publishes no inertial sensor.

- **Slow to start.** Argus takes two to three seconds to deliver a sensor's first image, and
  about five for a pair at 1920x1080. Until then `next` returns nothing, which ends a loop
  like the one above: a reader that starts with the plugin gives its first `next` that long,
  or calls it again.

## Slots

A stream has the plugin's `--slots` buffers, eight unless it is told otherwise. Argus needs
four of them in hand to keep capturing, so four are for the newest frame set and what
readers hold: enough for a viewer and an encoder that holds one frame set, and `--slots`
is raised for readers that hold more. A reader that would leave Argus short is refused
when it opens the camera, with the reason.

## A camera that is not there

A sensor that Argus does not list, a mode it does not have, or Argus itself not starting
leaves that camera out with the reason in the log, and the plugin serves its other cameras
and looks for it again every two seconds. A camera that stops delivering, because its cable
is pulled or its sensor stops, is noticed after a second without a new image (four frames
at a rate under four a second), ten seconds for the first one; the plugin lets go of it and
opens it again when it is back, and its readers stay connected and see a restart.

Argus lists the board's sensors when the plugin opens its first camera, and keeps that list
while any of the plugin's cameras is open. A sensor whose driver is loaded after that is
found once the plugin's other cameras are closed, or when the plugin starts again.

A sensor is one camera's: a configuration that names a sensor in two cameras stops the
plugin. Give a sensor to one program as well. With Argus in the plugin's process nothing
says that a sensor is taken: a second plugin opens the camera, gets no image from it, and
lets go of it and opens it again like a camera that stopped, so it delivers some seconds
after the first has let go. Built as a client of `nvargus-daemon`, the plugin is told that
the sensor is taken and leaves the camera out until it is free.

Stop the plugin with `SIGINT` or `SIGTERM`, which is what the plugin manager sends. Built
as a client of `nvargus-daemon`, a plugin that is killed while it captures takes the daemon
down with it for some seconds, and every other program's cameras with it.

## Measuring

`camera_bench --group=head` reads a camera from another process and prints where each frame
set spent its time; the camera's part is from `capture` to `sdk ready`.

On a Jetson AGX Orin (JetPack 6.2, clocks locked as below) with a pair of sensors that a rig
triggers 30 times a second, from the sensor's start of frame, medians:

| Camera | Argus hands the image over | Published | With a reader in another process |
|---|---|---|---|
| one sensor, 1920x1080 | 13.68 ms | 13.68 ms | 13.71 ms |
| pair, 1920x1080 | 14.89 ms | 14.89 ms | 14.94 ms |
| pair, 2560x1984 | 30.81 ms | 30.81 ms | 30.87 ms |

The time is the sensor's readout and the board's image processor: Argus by itself, set up
in the same way, hands the images over at the same times, and one sensor of a pair about a
millisecond after the other. The plugin adds 2 to 5 microseconds between Argus handing an
image over and the frame set being published, and a reader that sleeps until a frame set
comes is awake 20 to 60 microseconds later. Built as a client of the daemon, the plugin's
part is 0.13 ms: three questions about the image, each answered by the daemon.

**Several cameras at once.** Images that start at the same instant are finished by the
board's image processor one after the other. With a pair and two single cameras on one
trigger, at 2560x1984 and 30 a second, a sensor by itself is handed over 29 ms after its
start of frame, and of the four the first after 29 ms and each next one about 2.5 ms later,
the last after 36 to 38 ms. Argus by itself hands them over at the same times. The plugin's
own part does not grow with the cameras, and its process takes about a sixth of one
processor for each sensor, as Argus by itself does. A pair's frame set is handed over with
the later of its two images, and the first frame set of four sensors comes after five
seconds. These were taken with the image hardware's clocks locked and without
`jetson_clocks`.

A reader that encodes with the board's encoder hands it `dmabuf`, the buffer Argus wrote. At
1920x1080 the encoder takes 2.4 ms for an image in blocks and 3.4 ms for one in rows.

**Lock the board's clocks.** A Jetson scales the clocks of its camera, image and encoder
hardware with the load, and at a camera's pace they sit low: the same encoder then takes
ten to twenty milliseconds an image. `jetson_clocks`, and the clocks of the image hardware
and the encoder held at their highest, are what the numbers above were taken with.
