<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

<a id="jetson-cameras"></a>

# Jetson cameras

Two plugins serve the cameras of a Jetson, one for each of the board’s camera frameworks:
`camera_argus` drives Argus and `camera_sipl` drives SIPL. NVIDIA documents both in the
[Camera Development](https://docs.nvidia.com/jetson/archives/r39.2/DeveloperGuide/SD/CameraDevelopment.html) section of the Jetson Linux Developer Guide. There, SIPL is the
primary camera software starting with Jetson Thor, and Argus stays supported without new
features.

The two differ in the framework, not in the connector. Argus serves MIPI CSI cameras, and
GMSL cameras that have a V4L2 sensor driver. SIPL serves GMSL cameras that have a SIPL
driver, and Camera-over-Ethernet cameras, which `camera_sipl` has not been run with. Which
plugin a camera needs is therefore decided by the driver its vendor ships for the board, and
a GMSL camera may come with either.

A reader sees no difference between the two. Either framework writes each image into one of
the board’s hardware buffers, and that buffer is what the reader gets: an `nv12` image as
a DMA-BUF that the hardware encoder takes as it is, and in the default layout with a CUDA
address for each plane.

<a id="pick-your-plugin"></a>

## Pick your plugin

**camera_argus**

- **For:** MIPI CSI cameras, and GMSL cameras that have a V4L2 sensor driver
- **Framework:** Argus (libargus), from the Jetson Multimedia API
- **Cameras:** opened one by one; a camera that is missing leaves the others running
- **JetPack:** 6.x and 7.x

Set up camera_argus

[camera_argus](#jetson-camera-argus)

**camera_sipl**

- **For:** GMSL cameras that have a SIPL (UDDF) driver, a SIPL query JSON file and
  NITO tuning files
- **Framework:** SIPL, from the Jetson SIPL API package
- **Cameras:** brought up together; all of the plugin’s cameras wait for a missing one
- **JetPack:** 7.2 and later

Set up camera_sipl

[camera_sipl](#jetson-camera-sipl)

<a id="what-a-reader-gets"></a>

## What a reader gets

Both plugins publish the same thing.

```cpp
CameraReader reader = CameraReader::open("head");
// The first image takes seconds, so the wait is a long one.
while (auto frames = reader.next(std::chrono::seconds(10)))
{
    const ImageView left = frames->image(0);   // head/left, nv12
    process_on_gpu(left.cuda_plane(0), left.cuda_plane(1),
                   left.stream->planes[0].stride_bytes);
    encoder.queue(left.dmabuf);                // the same buffer
    wait_until_read(gpu, encoder);             // both have finished with it
}   // the frame set goes back here
```

- **Streams.** One sensor is `<camera>/0`. A pair is `<camera>/left` and
  `<camera>/right`, two sensors whose images are published as one frame set. The images
  are `nv12`.
- **A pair is put together by time.** The framework stamps each image with its sensor’s
  start of frame, and two images less than half a frame apart are of one moment, whether or
  not the sensors share a trigger. Each image carries its own start of frame in
  `device_time_ns`. An image whose partner does not come is dropped and counted.
- **Times.** `capture_ns` is the sensor’s start of frame, read on the board’s counter and
  placed on the host’s monotonic clock. A gap in a sensor’s `device_frame_id` is a frame
  that was lost before publication.
- **No lens and no pose.** Neither framework gives them. A calibration file gives a camera
  both: see [Add a Camera’s Calibration](calibration.md). Neither plugin publishes an inertial sensor.

| `layout`         | A reader can                                             | Use it for                                                                                                   |
|------------------|----------------------------------------------------------|--------------------------------------------------------------------------------------------------------------|
| `rows` (default) | Read the image through CUDA, and encode it               | A camera that anything but an encoder reads                                                                  |
| `blocks`         | Encode it, or convert it with the board’s image hardware | A camera that is only streamed or recorded. Blocks are the encoder’s own layout, so<br/>it converts nothing. |

In the board’s terms, `rows` is a pitch-linear buffer and `blocks` a block-linear one.

<a id="jetson-camera-argus"></a>

<a id="camera-argus"></a>

## camera_argus

| Backend name       | `argus`                                                                                               |
|--------------------|-------------------------------------------------------------------------------------------------------|
| Executable, socket | `camera_argus_plugin`, `camera-argus.sock`                                                            |
| Needs              | JetPack 6.x or 7.x, Jetson Multimedia API (`nvidia-l4t-jetson-multimedia-api`),<br/>CUDA Toolkit      |
| Source             | [src/plugins/camera_argus](https://github.com/NVIDIA/IsaacCapture/tree/main/src/plugins/camera_argus) |

**Build** on the board:

```bash
cmake -B build -DBUILD_PLUGIN_CAMERA_ARGUS=ON
cmake --build build --target camera_argus_plugin --parallel
```

**Configure.** The plugin does not look for cameras. Which sensors are a pair is for the
configuration to say, so a camera is always named.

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
    layout: blocks        # only encoded
```

| Option          | Default            | Takes                                                                                          |
|-----------------|--------------------|------------------------------------------------------------------------------------------------|
| `device`        | 0                  | One sensor, by its index in Argus’s list of camera devices                                     |
| `left`, `right` | none               | The two sensors of a pair, by the same index. Given together, and instead of<br/>`device`.     |
| `mode`          | 0                  | The sensor mode, by its index in the sensor’s list of modes. It sets the image’s<br/>size.     |
| `fps`           | the mode’s fastest | Images per second. The rate is held, and one the mode does not have leaves the<br/>camera out. |
| `layout`        | `rows`             | `rows` or `blocks`, as above                                                                   |

**Run.** By default the plugin hosts Argus in its own process, and then owns the board’s
cameras. Stop `nvargus-daemon` first, the camera server that Argus applications otherwise
go through, and run no other camera program beside the plugin.

```bash
sudo systemctl stop nvargus-daemon
./build/src/plugins/camera_argus/app/camera_argus_plugin
```

### Run beside other camera programs

`-DCAMERA_ARGUS_USE_DAEMON=ON` builds the plugin as a client of `nvargus-daemon`
instead, beside the board’s other camera programs, at a small cost per frame set. Stop
such a plugin with `SIGINT` or `SIGTERM`: one that is killed while it captures
takes the daemon down for some seconds.

### Good to know

- **Slots.** Argus needs four buffers in hand to keep capturing. Of a stream’s eight
  slots, four are for the newest frame set and what readers hold. Raise `--slots` for
  readers that hold more.
- **Slow to start.** Argus takes a few seconds to deliver a sensor’s first image. Give a
  reader’s first `next` that long.
- **The rate is held.** The frame duration is fixed, so the exposure does not stretch
  the frame in dim light.
- **Colour.** Luma is in full range. Argus does not say which matrix its chroma is in.
- **Frame numbers.** `device_frame_id` is Argus’s count of the sensor’s captures.

<a id="jetson-camera-sipl"></a>

<a id="camera-sipl"></a>

## camera_sipl

| Backend name       | `sipl`                                                                                                                                                                                                                                                                                          |
|--------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Executable, socket | `camera_sipl_plugin`, `camera-sipl.sock`                                                                                                                                                                                                                                                        |
| Needs              | JetPack 7.2 or later, the Jetson SIPL API package of the board’s release<br/>(`/usr/src/jetson_sipl_api`, or where `CAMERA_SIPL_ROOT` says), CUDA Toolkit, and<br/>from the camera’s vendor: its SIPL (UDDF) drivers, a SIPL query JSON file, and a NITO<br/>tuning file for each camera module |
| Source             | [src/plugins/camera_sipl](https://github.com/NVIDIA/IsaacCapture/tree/main/src/plugins/camera_sipl)                                                                                                                                                                                             |

**Build** on the board:

```bash
cmake -B build -DBUILD_PLUGIN_CAMERA_SIPL=ON
cmake --build build --target camera_sipl_plugin --parallel
```

**Configure.** The plugin does not look for cameras. Which sensors a board has is what its
SIPL query JSON file says, so a camera is always named. NVIDIA’s [SIPL Query JSON Guide](https://docs.nvidia.com/jetson/archives/r39.2/DeveloperGuide/SD/CameraDevelopment/SIPLFramework/SIPL-for-L4T/SIPL-JSON-Query-Guide.html)
describes that file.

```yaml
# ~/.config/isaaccapture/cameras.yaml
cameras:
  head:
    backend: sipl
    platform_config_json: /etc/cameras/platform.json   # the platform file
    platform_config_name: STEREO                       # its configuration
    left: 0                                            # the pair: head/left
    right: 1                                           # and head/right
```

| Option                 | Default                           | Takes                                                                                                           |
|------------------------|-----------------------------------|-----------------------------------------------------------------------------------------------------------------|
| `platform_config_json` | none, and needed                  | The SIPL query JSON file of the board and its cameras: the transports, the camera<br/>modules and their sensors |
| `platform_config_name` | none, and needed                  | The camera configuration in that file whose sensors the cameras are                                             |
| `device`               | 0                                 | One sensor, by its sensor id                                                                                    |
| `left`, `right`        | none                              | The two sensors of a pair, by the same index. Given together, and instead of<br/>`device`.                      |
| `layout`               | `rows`                            | `rows` or `blocks`, as above                                                                                    |
| `nito_dir`             | `/var/nvidia/nvcam/settings/sipl` | Where the tuning file of each camera module is, `<module>.nito`                                                 |

#### IMPORTANT
**A sensor is named by its sensor id in the configuration**, the index SIPL gives each
sensor: unique and sequential within a configuration, starting at 0. In the
configurations the plugin has run with, which set no ids of their own, the sensors are
numbered in the order the configuration lists its camera modules. The id is not the
number of the GMSL link, and not the `id` in a camera module’s own `sensorInfo`. A
camera that names an id the configuration does not have is refused with the list of the
ones it has.

**Run.** The plugin needs no root: its user is in the groups that own the devices SIPL
opens, which on JetPack 7.2 are `video`, `i2c` and `gpio`.

```bash
./build/src/plugins/camera_sipl/app/camera_sipl_plugin
```

### Good to know

- **One configuration, one process.** The cameras of one plugin name the same JSON
  file, configuration, tuning directory and layout. No other program that uses SIPL runs
  beside the plugin. `nvargus-daemon` does not have to be stopped while no program
  captures through it.
- **Slots.** SIPL keeps two buffers in hand to go on capturing. Of a stream’s eight
  slots, six are for the newest frame set and what readers hold. Raise `--slots` for
  readers that hold more.
- **Slow to start.** SIPL takes a few seconds to bring the cameras up, and the plugin
  answers readers after that.
- **Colour.** BT.709 over the whole of 0 to 255, and the streams say so.
- **Frame numbers.** `device_frame_id` is the sensor’s own frame number.
- **Not run with:** Camera-over-Ethernet cameras, which SIPL also serves, and SIPL’s
  stereo modules, where one module has two sensors in a `sensorGroup`. The plugin
  pairs two sensors itself, by their start of frame.
- **Why SIPL failed** is in its own messages, which the plugin logs at debug level
  (`ISAACCAPTURE_LOG_LEVEL=debug`).

<a id="when-a-camera-is-not-there"></a>

## When a camera is not there

Neither plugin stops, and readers stay connected and see `generation` go up when the
camera is back. The two differ in how much one camera takes with it.

| What happened                              | `camera_argus`                                                              | `camera_sipl`                                                                                                          |
|--------------------------------------------|-----------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------|
| A camera is missing when the plugin starts | That camera is left out, with the reason in the log. The others are served. | None of the plugin’s cameras is served until all of them are there: SIPL brings<br/>them up together.                  |
| A camera stops delivering                  | Noticed after a second without a new image. That camera is opened again.    | Noticed when SIPL reports it, or after a second without a new image. All of the<br/>plugin’s cameras are opened again. |
| The configuration is wrong                 | The plugin stops and says why: an unknown option, a sensor named twice.     | The plugin stops and says why: a JSON file that cannot be read, a sensor or a tuning<br/>file that is not there.       |

Both look again every two seconds.

<a id="reference"></a>

## Reference

NVIDIA’s documentation of the two frameworks is the [Camera Development](https://docs.nvidia.com/jetson/archives/r39.2/DeveloperGuide/SD/CameraDevelopment.html) section of the
Jetson Linux Developer Guide: the [Camera Support Matrix](https://docs.nvidia.com/jetson/archives/r39.2/DeveloperGuide/SD/CameraDevelopment/CameraDevelopmentSupportMatrix.html), the [Argus Framework](https://docs.nvidia.com/jetson/archives/r39.2/DeveloperGuide/SD/CameraDevelopment/ArgusFramework/ArgusFramework.html) and the
[SIPL Framework](https://docs.nvidia.com/jetson/archives/r39.2/DeveloperGuide/SD/CameraDevelopment/SIPLFramework/SIPLFramework.html).

Every detail of the plugins and their tests are in
[src/plugins/camera_argus/README.md](https://github.com/NVIDIA/IsaacCapture/blob/main/src/plugins/camera_argus/README.md) and
[src/plugins/camera_sipl/README.md](https://github.com/NVIDIA/IsaacCapture/blob/main/src/plugins/camera_sipl/README.md). Each plugin’s rules are in the `AGENTS.md`
beside it.
