<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Replay camera plugin

A camera plugin that plays recorded video files as cameras, so that a viewer, a tracker or
any other reader runs without camera hardware. A recording is a raw H.264 or HEVC stream. A
camera plays one recording, or the left and the right recording of a pair, whose frames of
the same index are published as one frame set.

Like every camera plugin it is one process that owns its cameras and serves their frames to
any number of readers, which read its buffers in place through a
[`CameraReader`](../../core/camera/README.md#reading-cameras).

```yaml
# ~/.config/isaaccapture/cameras.yaml
cameras:
  head:
    backend: replay
    left: /data/recordings/left.h264
    right: /data/recordings/right.h264
```

```bash
camera_replay_plugin
```

```cpp
CameraReader reader = CameraReader::open("head");
while (auto frames = reader.next(std::chrono::seconds(1)))
{
    const ImageView left = frames->image(0); // head/left, nv12, on the GPU: left.cuda_plane(0)
}
```

## Building it

The plugin is built with `-DBUILD_PLUGIN_CAMERA_REPLAY=ON`, on Linux with the CUDA Toolkit;
without the toolkit it is skipped with a warning. The option turns on the repository's
hardware video decoder ([`media_codec`](../../core/media_codec/README.md)), which decides
what the build needs:

- **A workstation** decodes with NVDEC. The build needs the headers of the NVIDIA Video
  Codec SDK, which the configure step downloads unless `MEDIA_CODEC_SDK_ROOT` names a
  directory that has them.
- **A Jetson** decodes with NVDEC where the board's driver has it, and with the board's V4L2
  decoder otherwise, which is built from the Jetson Multimedia API (`JETSON_MMAPI_ROOT`).
  This path is untested.

The executable links the NVIDIA driver's CUDA library (`libcuda.so.1`) and does not start
without it. With a linker that keeps libraries nothing refers to, it also needs the CUDA
runtime library (`libcudart`) at run time; Ubuntu's linker drops it. The plugin is not part
of the `isaaccapture` Python package.

## Running it

The arguments are those of every camera plugin
([Running a plugin](../../core/camera/README.md#running-a-plugin)): `--camera`, `--config`,
`--instance`, `--endpoint`, `--slots`. The plugin's name for the plugin manager is
`camera_replay`, and it listens on `camera-replay.sock` unless it is told otherwise.

- The plugin does not look for recordings. With `--auto` it finds no camera and stops with
  an error.
- A relative path is taken from the plugin's working directory. Started by the plugin
  manager, that is the folder of the plugin's `plugin.yaml`, so name recordings by absolute
  paths. A camera's `calibration` is different: in the configuration file it is looked for
  beside that file.
- A path with a comma in it is named in the configuration file: in `--camera` a comma ends
  the option.
- The decoder works on the first GPU the plugin's process sees, and the frames are there.
  `CUDA_VISIBLE_DEVICES` chooses another.
- Playback starts when the camera is opened, with the plugin. A reader that needs a
  recording from its first frame to its last reads in order with `loop=on` and takes the
  frames of one generation that begins with `device_time_ns` 0. A reader that falls behind
  its window skips frame sets, which `skipped` counts.

## Options of a replay camera

| Option | Default | Takes |
|---|---|---|
| `file` | none | one recording, for a camera of one stream |
| `left`, `right` | none | the two recordings of a pair, with the same number of frames; given together, and instead of `file` |
| `fps` | 30 | 1 to 1000, a whole number: the frames played each second |
| `loop` | `on` | what follows the last frame: `on` starts again as a new `generation`, `seamless` starts again in the same one, `off` ends the camera |

An option the plugin does not know is an error. A recording's name says what it is, in
either case: `.h264` or `.264` for H.264, and `.h265`, `.hevc` or `.265` for HEVC.

## What a camera publishes

| Options | Streams | Pixels |
|---|---|---|
| `file` | `<camera>/0` | `nv12` |
| `left`, `right` | `<camera>/left`, `<camera>/right` | `nv12` |

The frames are on the GPU, and a reader gets them on the device
([A camera on a GPU](../../core/camera/README.md#a-camera-on-a-gpu)). The decoder copies
each picture from its own surface into the buffer readers look at; nothing passes through
host memory, and there is no option for frames in host memory.

- **Size and color** are the recording's: the plugin decodes its first frame when the
  camera is opened and describes the stream from it. `color_range` and `color_matrix` are
  the limited range and BT.601 for a recording that names none. `frame_rate` is `fps`.
- **Frame number.** `device_frame_id` counts the frames the camera played since it was
  opened, across loops. A frame set that was not published, because a stream had no free
  slot, leaves a gap.
- **Times.** Frame n is due n frame periods after the first, on the host's monotonic clock,
  and `timeline.capture_ns` is that time. `timeline.sdk_ready_ns` is when the frame set's
  images were decoded. `device_time_ns` is the frame's index in the recording times the
  frame period, 0 again at every loop; with `loop=seamless` it goes on counting.
- **`loop=on` is a restart:** the frame sets go on in the next `generation`, so a reader
  that follows motion from frame to frame, such as a tracker, starts again and is not
  shown a jump. A recording of one frame is a still picture and does not restart.
- **`loop=seamless` is for a recording that ends where it starts,** such as a rendered
  scene whose camera moves in a closed path. The generation stays, so any other recording
  shows a tracker a jump.
- **Parameters.** A stream has no intrinsics and no pose, and its `shutter` and
  `capture_moment` are unknown. A calibration file gives the camera its lens and pose
  (`calibration=FILE`, "A camera's calibration file" in the
  [camera library's README](../../core/camera/README.md)), measured at the recording's size.

## Making a recording

A recording is the video alone, as a raw Annex-B stream: 8-bit 4:2:0 progressive video of
even width and height, without B-frames, in one layer, with a keyframe as its first frame.
The FFmpeg commands that encode one, and that cut a side-by-side stereo video into a pair,
are on the
[replay camera page](../../../docs/source/device/cameras/replay.rst#make-a-recording). An
H.264 video in an MP4 that already has no B-frames needs no encoding again:

```bash
ffmpeg -i input.mp4 -an -c:v copy -bsf:v h264_mp4toannexb -f h264 head.h264
```

- `fps` is a whole number: 29.97 is refused, and 30 plays such a video a thousandth faster.
- A recording is mapped, not copied. Do not shorten or overwrite one while it plays: when
  the plugin reaches a part of the file that is no longer there, the kernel ends the whole
  process with `SIGBUS`. Write the new one beside it and start the plugin again.

## A recording that cannot be played, or ends

- **What is wrong as written stops the plugin** when it starts, with the file's name: an
  option the backend does not accept; a recording that is missing, empty, named as neither
  format, no Annex-B stream, without a keyframe at its start, or layered (MVC, SVC,
  MV-HEVC); a pair whose recordings differ in their number of frames; and a recording whose
  first frame the decoder does not take, such as one with B-frames, 10-bit or interlaced
  video.
- **A device that fails leaves the camera out:** no usable GPU, a driver without the
  decoder, or a CUDA error on the first frame, as a GPU without free memory or a free
  decoder session gives. The plugin logs the reason once, serves its other cameras, and
  looks again every two seconds. A video the GPU cannot decode at all can end here too,
  under a CUDA error such as `CUDA_ERROR_NOT_SUPPORTED`, and is then retried for good.
- **With `loop=off` the last frame ends the camera.** The plugin logs "played its recording
  to the end", and the camera library logs two warnings ("is gone", "is not served: its
  recording has played to the end"). Readers stay connected and get no further frame set.
  The plugin keeps running, with its other cameras; start it again to play the recording
  again.
- **A recording that fails while it plays** stops its camera at that frame, with the frame
  and the reason in the log: a frame the decoder refuses or gives no image for, the image
  of another frame (a stream with B-frames whose first frame decoded), or a size that
  changes. The camera is not opened again; the plugin's other cameras go on.
- **Playback that falls behind** by more than a second does not catch up: the schedule
  starts again from that moment. The plugin logs it the first time.

## Measuring

`camera_bench` reads the camera like any other reader and prints where each frame set was
at each step ([Measuring](../camera_synthetic/README.md#measuring)). `capture -> sdk ready`
is the decoding. On a workstation with an RTX 6000 Ada (December 2026), its median was
0.71 ms for one H.264 stream at 1280x720 and 30 frames a second, 0.50 ms for one HEVC
stream at 1280x720 and 60, 1.54 ms for an H.264 pair at 1280x720 and 30, and 2.70 ms for
an H.264 pair at 1920x1080 and 30. The rate read was the camera's `fps` in each.

## Layout

- `recording/`: what a camera plays, without the decoder: its options, its recordings as
  mapped files, and `annexb`, which splits a stream into the access units the decoder
  takes. A static library that links no CUDA, so its tests run without the NVIDIA driver.
- `core/`: the plugin's backend, which decodes and publishes. A static library, so that
  the tests play a recording without the plugin's process.
- `app/`: the `camera_replay_plugin` executable: a `main` that hands the backend to
  `run_camera_plugin`.
- `plugin.yaml`: the manifest the plugin manager reads.

## Tests

`ctest -L camera_replay` runs both executables.

- **Unit** (`camera_replay_recording_tests`, `tests/cpp/plugins/camera_replay_recording`),
  which need no GPU and no NVIDIA driver: a stream is split into its access units; a
  stream no camera can play is refused with the reason; the options and recordings the
  backend refuses.
- **GPU** (`camera_replay_tests`, `tests/cpp/plugins/camera_replay`), skipped where there
  is no CUDA device: a recorded pair is decoded and read, every frame at its place on the
  schedule; each `loop` setting does what it says; a recording the decoder does not take
  is refused or stops its camera. One case starts the plugin as a process and checks every
  image against its frame number across several loops.
