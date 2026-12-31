<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SIPL camera plugin

A camera plugin for the cameras on a Jetson's GMSL links, through SIPL. A camera is one
sensor, or a pair of sensors that are triggered together and published as one frame set.

Like every camera plugin it is one process that owns its cameras and serves their frames to
any number of readers, which read its buffers in place through a
[`CameraReader`](../../core/camera/README.md#reading-cameras). SIPL's image processor writes
each image into a hardware buffer, and that buffer is what a reader gets: nothing is copied
between the sensor and a reader, or a reader's encoder.

```yaml
# ~/.config/isaaccapture/cameras.yaml
cameras:
  head:
    backend: sipl
    platform_config_json: /etc/cameras/platform.json   # the board's platform file
    platform_config_name: STEREO                       # the configuration in it
    left: 0               # the pair: head/left and head/right
    right: 1
```

```bash
camera_sipl_plugin
```

```cpp
CameraReader reader = CameraReader::open("head");
while (auto frames = reader.next(std::chrono::seconds(1)))
{
    const ImageView left = frames->image(0);           // head/left, nv12, on the GPU
    process_on_gpu(left.cuda_plane(0), left.cuda_plane(1), left.stream->planes[0].stride_bytes);
    encoder.queue(left.dmabuf);                        // and a buffer the encoder takes as it is
}   // the frame set goes back here: not before both have finished reading
```

The images are the plugin's buffers, and they stay as they are for as long as `frames`
exists. An encoder that was handed `dmabuf`, or a CUDA stream with a read queued on it, may
still be reading when the call returns: keep the frame set until it has finished
([A camera on a GPU](../../core/camera/README.md#a-camera-on-a-gpu)).

## Building it

The plugin is built with `-DBUILD_PLUGIN_CAMERA_SIPL=ON`, on a Jetson with the Jetson SIPL
API installed (`/usr/src/jetson_sipl_api`, or where `CAMERA_SIPL_ROOT` says), which brings
the headers of SIPL and NvSci; the libraries are the board's own. Without them the plugin is
skipped with a warning. The camera library is then built with dmabuf memory, the board's
hardware buffers ([A camera on a GPU](../../core/camera/README.md#a-camera-on-a-gpu)), which
this plugin needs, and for which it also needs the CUDA Toolkit.

The plugin supports JetPack 7.2 and later: it uses the Jetson SIPL API of JetPack 7.2, a
major release of that API, and does not build against the API of JetPack 7.0 or 7.1.

The plugin has run on a Jetson AGX Thor with JetPack 7.2, with sensors at 30 frames a
second, and on no other board yet.

What SIPL itself needs is the board's and the camera vendor's: the drivers of the camera
modules and of the adapter they are plugged into, the platform file that describes them, and
a tuning file for each camera module.

## Running it

The arguments are those of every camera plugin
([Running a plugin](../../core/camera/README.md#running-a-plugin)): `--camera`, `--config`,
`--instance`, `--endpoint`, `--slots`. The plugin's name for the plugin manager is
`camera_sipl`, and it listens on `camera-sipl.sock` unless it is told otherwise.

The plugin does not look for cameras. Which sensors a board has is what its platform file
says, and which two of them are a pair is for the configuration to say, so a camera is always
named: in the configuration file, or with `--camera`.

```bash
camera_sipl_plugin --camera=head:platform_config_json=/etc/cameras/platform.json,platform_config_name=STEREO,left=0,right=1
```

SIPL has the cameras for one process: no other program that uses SIPL runs beside the plugin.
`nvargus-daemon` does not have to be stopped while no program captures through it.

The plugin needs no root. Its user is in the groups that own the devices SIPL opens, which
on JetPack 7.2 are `video` for the capture and image processor devices, `i2c` for the
deserializers' buses and `gpio`.

## Options of a SIPL camera

| Option | Default | Takes |
|---|---|---|
| `platform_config_json` | none, and needed | the board's platform file: the deserializers, the camera modules and their sensors |
| `platform_config_name` | none, and needed | the configuration in that file whose sensors the cameras are |
| `device` | 0 | one sensor, by its pipeline index |
| `left`, `right` | none | the two sensors of a pair, by the same index; given together, and instead of `device` |
| `layout` | `rows` | `rows` for buffers CUDA has addresses for, `blocks` for the encoder's own layout |
| `nito_dir` | `/var/nvidia/nvcam/settings/sipl` | where the tuning file of each camera module is, `<module>.nito` |

An option the plugin does not know is an error. A sensor belongs to one camera.

**A sensor's pipeline index is the sensor id SIPL gives it in the configuration**: unique
and sequential within a configuration, from 0. Where a configuration sets no ids of its own,
as the ones this has run with, the sensors are numbered over the configuration's camera
modules in the order the platform file lists them. It is not the number of the link the
module is on, nor the `id` in a camera module's own `sensorInfo`. A camera that names an
index the configuration does not have is refused with the list of the ones it has.
The plugin opens the sensors its cameras name and no others: it works out SIPL's link masks
from them.

**The cameras of one plugin are sensors of one configuration.** SIPL opens one configuration
in a process, so the plugin's cameras name the same platform file, configuration, tuning
directory and layout; cameras of another configuration are another plugin's, on another
board.

**A camera module's tuning file is named after the module**: `<module>.nito` in `nito_dir`,
by the name the configuration gives the module. JetPack 7.2 lets a configuration give a
module another driver name (`moduleDriverName`), which SIPL's interface does not tell the
plugin: where the two differ, the tuning file has to be there under the module's own name.

## What a camera publishes

- **One sensor**: the group `wrist` with the one stream `wrist/0`. **A pair**: the group
  `head` with the streams `head/left` and `head/right`. The images are `nv12`, at the size
  and rate the platform file gives the sensor, as the board's image processor makes them
  from the sensor's data.
- **Memory.** The images are in dmabuf memory, the board's hardware buffers, which are on
  the GPU: `stream->on_gpu()` holds, `cuda_plane()` gives a plane's address, and `dmabuf` is
  the image's buffer for the board's encoder and image hardware. SIPL fills only buffers
  that were allocated for it, so the buffers are the plugin's own and not the camera
  library's; a reader sees no difference.
- **`layout`.** In `rows`, the default, an image can be read through CUDA and encoded. In
  `blocks` it can only be encoded, or converted by the board's image hardware: it has a
  `dmabuf` and no address. Blocks are the encoder's own layout, so a camera that is only
  streamed or recorded is configured for blocks, and one that anything else reads for rows.
  Whether the image processor gives rows is the board's: an AGX Thor with JetPack 7.2 does.
  On a board that gives none the plugin says so and does not run, and the cameras are
  configured for blocks.
- **A pair.** The two images of a frame set are the ones whose frames began together: SIPL
  stamps each image with the sensor's start of frame, and two images less than half a frame
  apart are of one moment. An image whose partner does not come is dropped, and its buffer
  goes straight back to SIPL; the plugin logs how many, at most every ten seconds. SIPL
  starts the sensors one after the other, so the first one's first few images have no
  partner. Sensors that a deserializer triggers together also take a few frames to fall in
  with the trigger when they start, so the plugin logs how far apart the two begin their
  frames once, a second after the start, and each image carries its own start of frame in
  `device_time_ns`.
- **Times.** `device_time_ns` is the sensor's start of frame on the board's counter, in
  nanoseconds. `timeline.capture_ns` is the same moment on the host's monotonic clock, for a
  pair the left sensor's; it marks the end of the first row's exposure, as each stream's
  `capture_moment` says. A frame set goes out without a capture time when the counter cannot
  be placed on the host's clock, and the plugin warns how many did. `timeline.sdk_ready_ns`
  is when the image processor had finished the image, for a pair the later of the two.
  `device_frame_id` is the sensor's own number of the frame where the sensor sends one with
  its image, and otherwise the count of the images SIPL handed over; each sensor counts by
  itself, so the two images of a pair's frame set carry different numbers, and a gap in one
  sensor's numbers is what was lost before publication.
- **Colour.** The image processor writes BT.709 over the whole of 0 to 255, and the streams
  say so (`color_range` full, `color_matrix` BT.709).
- **No lens and no pose.** SIPL does not give them, so a stream has neither unless the
  camera is given a calibration file (`calibration=FILE`, "A camera's calibration file" in
  the [camera library's README](../../core/camera/README.md)). Its `shutter` is unknown.
  The plugin publishes no inertial sensor.
- **Slow to start.** SIPL takes five to six seconds to bring the cameras up, and the plugin
  answers readers after that.

## Slots

A stream has the plugin's `--slots` buffers, eight unless it is told otherwise. SIPL keeps
two of them in hand to go on capturing, so six are for the newest frame set and what readers
hold, and `--slots` is raised for readers that hold more. A reader that would leave SIPL
short is refused when it opens the camera, with the reason.

Cameras that come back after a loss have fewer buffers until they are next opened: the ones
readers held at that moment stay out ([A camera that is not there](#a-camera-that-is-not-there)).
Readers that fill the pool to its last buffer can then leave SIPL without one, which drops
frames and, when it lasts a second, opens the cameras again. Where that matters, give
`--slots` a reader's window more than the readers need.

## A camera that is not there

SIPL brings up all the sensors of the plugin's cameras together, and stops them together. So
when it cannot bring them up, because a camera is not connected or has no power, or another
program has them, none of the plugin's cameras is served: the reason is in the log, and the
plugin tries again every two seconds, for as long as an attempt takes.

A camera that stops delivering, because its cable is pulled or its sensor stops, is noticed
when SIPL reports the failure, or after a second without a new image (four frames at a rate
under four a second), ten seconds for the first one. The plugin then lets go of all its
cameras and opens them again when they are back; their readers stay connected and see a
restart. The cameras come back into the buffers they left with, which readers still read. A
buffer that a reader holds at that moment is left out until the cameras are next opened.

A platform file that cannot be read, a configuration or a sensor it does not have, a camera
module without a tuning file, and a layout the board's image processor does not give are
faults of the configuration as written: the plugin says which, and does not run.

A frame that SIPL drops, because readers hold so many frame sets that it has no buffer to
capture into, is counted and logged at most every ten seconds, and shows as a gap in the
sensor's frame numbers.

SIPL says why it failed only in its own messages, which the plugin puts into its log at
debug level (`ISAACCAPTURE_LOG_LEVEL=debug`). At that level the plugin also says, every ten
seconds, the exposure time and the gain each sensor reports: an image that is too dark or
too bright is the auto-exposure's doing and the tuning file's, and does not show in the
frame rate.

The failures the plugin acts on, by opening the cameras again, are those of the cameras'
link (the deserializer, the serializer, the sensor) and the ones for which NVIDIA's
documentation of SIPL's notifications has the pipeline stopped: a capture that fails or is
cut short, embedded data that cannot be read, a failure of the image processor or of the
automatic exposure, a sensor that does not take its settings, an authenticated image that
arrives out of order, a power switch that fails, and an internal failure. Any other warning
or error that SIPL reports of a sensor is logged once, with its number.

Stop the plugin with `SIGINT` or `SIGTERM`, which is what the plugin manager sends.

## Measuring

`camera_bench --group=head` reads a camera from another process and prints where each frame
set spent its time; the camera's part is from `capture` to `sdk ready`.

On a Jetson AGX Thor (JetPack 7.2, its 120 W power mode, clocks not locked) with a pair of
2560x1984 sensors that their deserializer triggers 30 times a second, from the sensor's
start of frame, medians of 600 frame sets:

| Camera | The image is complete | Published | With a reader in another process |
|---|---|---|---|
| one sensor, rows | 30.85 ms | 30.85 ms | 30.87 ms |
| pair, rows | 31.62 ms | 31.63 ms | 31.66 ms |
| pair, blocks | 31.47 ms | 31.48 ms | 31.52 ms |

The time is the sensor's and the image processor's. The sensor takes 30.3 ms from the start
of a frame to its end. The image processor works in slices while the frame still arrives,
and has finished the image about half a millisecond after the frame's end for one sensor,
and 1.3 ms after it for the later image of a pair. With SIPL's slices turned off the image
is complete 3 ms later, 34.7 ms after the start of frame for the pair.

The plugin adds 4 to 8 microseconds between an image being complete and the frame set being
published. A reader that sleeps until a frame set comes is awake 20 to 40 microseconds after
that at the median, and 0.2 ms after it in one case of a hundred. The worst of the 600 frame
sets of the pair reached its reader 32.08 ms after the start of frame. A pair's frame set
goes out with the later of its two images. No frame set was skipped, and SIPL dropped none.

A reader in another process that encodes both images of the pair with the board's encoder
hands it `dmabuf`, the buffer the image processor wrote. At 2560x1984 the encoder takes 8.3
to 8.7 ms for an image in rows and 8.1 to 8.5 ms for one in blocks; a reader that encodes
the two images one after the other has both about 17 ms after the frame set is complete.
