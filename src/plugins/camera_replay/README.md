<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Replay camera plugin

A camera plugin that plays recorded video files as cameras, so that a viewer, a tracker or
any other reader runs without camera hardware and gets the same frames in the same order,
from wherever in the recording it joins. A recording is a raw H.264 or HEVC stream. A camera plays one recording, or the left and the
right recording of a pair, whose frames of the same index are published as one frame set.

Like every camera plugin it is one process that owns its cameras and serves their frames to
any number of readers, which read its buffers in place through a
[`CameraReader`](../../core/camera/README.md#reading-cameras).

```yaml
# ~/.config/isaaccapture/cameras.yaml
cameras:
  head:
    backend: replay
    left: /data/recordings/left.h264     # the pair: head/left and head/right
    right: /data/recordings/right.h264
  wrist:
    backend: replay
    file: /data/recordings/wrist.h265    # one recording: wrist/0
    fps: 60
```

```bash
./build/src/plugins/camera_replay/app/camera_replay_plugin
```

```cpp
CameraReader reader = CameraReader::open("head");
while (auto frames = reader.next(std::chrono::seconds(1)))
{
    const ImageView left = frames->image(0); // head/left, nv12, on the GPU
    process_on_gpu(left.cuda_plane(0), left.cuda_plane(1), left.stream->planes[0].stride_bytes);
}
```

## Building it

The plugin is built with `-DBUILD_PLUGIN_CAMERA_REPLAY=ON`, on Linux with the CUDA Toolkit;
without the toolkit it is skipped with a warning. The option turns on the repository's
hardware video decoder ([`media_codec`](../../core/media_codec/README.md)), which is what
the plugin decodes with and what decides the build's needs:

- **A workstation** decodes with NVDEC. The build needs the headers of the NVIDIA Video
  Codec SDK, which the configure step downloads unless `MEDIA_CODEC_SDK_ROOT` names a
  directory that has them. The plugin needs the NVIDIA driver and a GPU that decodes the
  recording's format.
- **A Jetson** decodes with NVDEC where the board's driver has it (`libnvcuvid.so.1`), and
  with the board's V4L2 decoder otherwise, which is built from the Jetson Multimedia API
  (`JETSON_MMAPI_ROOT`).

Tested on x86_64 with NVDEC; the Jetson decoder path is untested.

```bash
cmake -B build -DBUILD_PLUGIN_CAMERA_REPLAY=ON
cmake --build build --target camera_replay_plugin camera_bench --parallel
```

There is no software decoder and no option for frames in host memory: the decoder writes
CUDA memory. The executable links the NVIDIA driver's CUDA library (`libcuda.so.1`) and
does not start without it. `media_codec` also asks for the CUDA runtime library
(`libcudart`): a linker that drops libraries nothing refers to, as Ubuntu's does, leaves it
out, and with another the plugin needs it at run time too. With the driver and no usable GPU, the plugin runs, leaves its cameras out and
logs why. The plugin is not part of the `isaaccapture` Python package.

## Running it

The arguments are those of every camera plugin
([Running a plugin](../../core/camera/README.md#running-a-plugin)): `--camera`, `--config`,
`--instance`, `--endpoint`, `--slots`. The plugin's name for the plugin manager is
`camera_replay`, and it listens on `camera-replay.sock` unless it is told otherwise.

```bash
./build/src/plugins/camera_replay/app/camera_replay_plugin \
    --camera=head:left=/data/recordings/left.h264,right=/data/recordings/right.h264
```

- The plugin does not look for recordings: it serves the cameras it is told. With `--auto`
  it finds no camera and stops with an error.
- **Name recordings by absolute paths.** A relative path is taken from the plugin's working
  directory, also in the configuration file. Started by the plugin manager, that is the
  folder of the plugin's `plugin.yaml`, not the application's. A camera's `calibration` in
  the same configuration file is different: it is looked for beside that file.
- A path with a comma in it is named in the configuration file: in `--camera` a comma ends
  the option.
- Playback starts when the camera is opened, with the plugin, not when a reader connects.
  A reader that needs a recording from its first frame to its last opens the camera in
  order with `loop=on` and takes the frames of one generation that begins with
  `device_time_ns` 0. That is a complete pass only for a reader that keeps up: one that
  falls behind its window skips frame sets, which `skipped` counts.
- The decoder works on the first GPU the plugin's process sees, and the frames are there.
  `CUDA_VISIBLE_DEVICES` chooses another.

## Options of a replay camera

| Option | Default | Takes |
|---|---|---|
| `file` | none | one recording, for a camera of one stream |
| `left`, `right` | none | the two recordings of a pair; given together, and instead of `file` |
| `fps` | 30 | 1 to 1000, a whole number: the frames played each second |
| `loop` | `on` | what follows the last frame: `on` starts again and tells readers the camera restarted, `seamless` starts again without telling them, `off` ends the camera |

An option the plugin does not know is an error. A recording's name says what it is, in
either case: `.h264` or `.264` for H.264, and `.h265`, `.hevc` or `.265` for HEVC.

## What a camera publishes

| Options | Streams | Pixels |
|---|---|---|
| `file` | `<camera>/0` | `nv12` |
| `left`, `right` | `<camera>/left`, `<camera>/right` | `nv12` |

The frames are on the GPU, in the memory of a CUDA device, and a reader gets them on the
device ([A camera on a GPU](../../core/camera/README.md#a-camera-on-a-gpu)). The decoder
copies each picture from its own surface into the buffer readers look at, on the GPU:
nothing passes through host memory, and the plugin converts nothing. There is no option
for frames in host memory.

- **Size and layout** are the recording's: the plugin decodes its first frame when the
  camera is opened and describes the stream from it. `frame_rate` is `fps`.
- **A pair** is published frame by frame: frame n of `left` and frame n of `right` are one
  frame set. The two recordings have the same number of frames.
- **Frame number.** `device_frame_id` counts the frames the camera played since it was
  opened, across loops. A frame that was not published, because a stream had no free slot,
  leaves a gap.
- **Times.** Frame n of a camera is due n frame periods after its first, on the host's
  monotonic clock, and `timeline.capture_ns` is that time: a schedule, so that the rate
  holds however long the camera plays. `timeline.sdk_ready_ns` is when the frame set's
  images were decoded. `device_time_ns` is the recording's own clock: the frame's index in
  the recording times the frame period, 0 again at every loop; with `loop=seamless` it
  goes on counting.
- **`loop=on` is a restart,** except for a recording of one frame, a still picture, which
  does not restart. The recording's first frame does not follow its last, so the
  frame sets go on in the next `generation`: a reader that follows what moves from frame to
  frame, such as a tracker, sees a camera that restarted and not a jump, and starts again.
- **`loop=seamless` is for a recording that ends where it starts,** such as a rendered
  scene whose camera moves in a closed path. The first frame is published as the one after
  the last: the generation stays, and nothing kept for readers is dropped. A reader such as
  a tracker then sees continuous motion. A recording that does not end where it starts
  shows such a reader a jump.
- **Parameters.** A recording says nothing of its lens, so a stream has no intrinsics and
  no pose, and its `shutter` and `capture_moment` are unknown. A calibration file gives the
  camera its lens and pose (`calibration=FILE`, "A camera's calibration file" in the
  [camera library's README](../../core/camera/README.md)), measured at the recording's size.
- **Color.** A stream's `color_range` and `color_matrix` are what the recording's video
  signal information says, and the limited range and BT.601 for a recording that has none.

## Making a recording

A recording is the video alone, as a raw Annex-B stream: not an MP4 or another container.
The decoder takes 8-bit 4:2:0 progressive video of even width and height, with every frame
in the order it is shown, which means without B-frames, and the first frame is a keyframe.
With FFmpeg:

```bash
# Any video file, as H.264 or as HEVC.
ffmpeg -i input.mp4 -an -c:v libx264 -bf 0 -g 30 -pix_fmt yuv420p -f h264 head.h264
ffmpeg -i input.mp4 -an -c:v libx265 -x265-params bframes=0:keyint=30 -pix_fmt yuv420p -f hevc head.h265

# A stereo video with the two eyes side by side, as the two recordings of a pair.
ffmpeg -i stereo.mp4 -an -vf "crop=iw/2:ih:0:0" -c:v libx264 -bf 0 -g 30 -pix_fmt yuv420p -f h264 left.h264
ffmpeg -i stereo.mp4 -an -vf "crop=iw/2:ih:iw/2:0" -c:v libx264 -bf 0 -g 30 -pix_fmt yuv420p -f h264 right.h264

# A test pattern with a frame counter, ten seconds of it.
ffmpeg -f lavfi -i testsrc2=size=1280x720:rate=30 -t 10 -c:v libx264 -bf 0 -g 30 -pix_fmt yuv420p -f h264 head.h264
```

`-bf 0` leaves B-frames out, and `-g 30` makes every thirtieth frame a keyframe. An H.264
video in an MP4 that already has no B-frames needs no encoding again:
`ffmpeg -i input.mp4 -an -c:v copy -bsf:v h264_mp4toannexb -f h264 head.h264`. A raw stream
has no times, so the rate is the camera's `fps`: give the rate the video was recorded at,
as a whole number (29.97 is refused; 30 plays such a video a thousandth faster).

A recording is mapped, not copied: the plugin reads the file once when the camera is
opened, to find its frames, and the kernel keeps its pages only while there is room for
them. Do not shorten or overwrite a recording while it plays: when the plugin reaches a
part of the file that is no longer there, the kernel ends the whole process with `SIGBUS`,
and every camera of the plugin with it. Write the new one beside it and start the plugin
again.

## A recording that cannot be played, or ends

- **What is wrong as written stops the plugin** when it starts, with the file's name: an
  option the backend does not accept; a recording that is missing, empty, named as neither
  format, no Annex-B stream, without a keyframe at its start, or with further layers or
  views (MVC, SVC, MV-HEVC, the format of spatial video); a pair whose recordings differ in
  their number of frames; and a recording whose first frame the decoder does not take,
  such as one with B-frames, 10-bit or interlaced video.
- **A device that fails leaves the camera out:** no usable GPU, a driver without the
  decoder, or a CUDA error while the decoder sets itself up for the first frame, as a GPU
  without free memory or a free decoder session gives. The plugin logs the reason once,
  serves its other cameras, and looks again every two seconds. The decoder has one kind of
  error, so the plugin goes by its text: one that names a CUDA error is the device's, any
  other the recording's. A video the GPU cannot decode at all can therefore be retried
  for good under a CUDA error such as `CUDA_ERROR_NOT_SUPPORTED`.
- **With `loop=off` the last frame ends the camera.** The plugin logs "played its recording
  to the end" and lets go of the camera as it does of one that was unplugged, which the
  camera library logs as two warnings ("is gone", "is not served: its recording has played
  to the end"). Readers stay connected and get no further frame set (`next` returns
  nothing), and neither does a reader that opens the camera afterwards. Nothing else says
  that playback finished: the plugin keeps running, with its other cameras, until it is
  stopped. Start it again to play the recording again.
- **A recording that fails while it plays** stops its camera at that frame, with the frame
  and the reason in the log: a frame the decoder refuses or gives no image for, the image
  of another frame (a stream with B-frames whose first frame decoded), or a size that
  changes. The camera is not opened again, since the recording would fail again; the
  plugin's other cameras go on.
- **Playback that falls behind** by more than a second, with a decoder slower than `fps` or
  a process that was stopped, does not catch up: the next frame is due at once, and the
  schedule goes on from there. The plugin logs it the first time.

## Measuring

`camera_bench` reads the camera like any other reader and prints where each frame set was
at each step ([Measuring](../camera_synthetic/README.md#measuring)). `capture -> sdk ready`
is the decoding. On a workstation with an RTX 6000 Ada, read by `camera_bench` in another
process for twenty seconds, two loops of the recording or more (December 2026):

| Camera | `capture -> sdk ready`, median | 99th percentile | longest |
|---|---|---|---|
| one stream, H.264, 1280x720, 30 fps | 0.71 ms | 1.26 ms | 1.48 ms |
| one stream, HEVC, 1280x720, 60 fps | 0.50 ms | 1.14 ms | 1.39 ms |
| a pair, H.264, 1280x720, 30 fps | 1.54 ms | 2.03 ms | 2.27 ms |
| a pair, H.264, 1920x1080, 30 fps | 2.70 ms | 3.39 ms | 3.65 ms |

The rate read was the camera's `fps` in each, with no frame set skipped, and what the
plugin and the process boundary add (`published -> sent`, `sent -> reader`) stayed under a
millisecond.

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
  which need no GPU and no NVIDIA driver: a stream is split into its access units, H.264
  and HEVC, with start codes of three and of four bytes, with and without delimiters, with
  several slices to a picture, and a keyframe is told; a stream no camera can play is
  refused with the reason, one with further layers among them; the options a camera takes,
  and the options and recordings the backend refuses.
- **GPU** (`camera_replay_tests`, `tests/cpp/plugins/camera_replay`), skipped where there
  is no CUDA device. The recordings are copied beside the executable, so the cases run on
  a machine the binaries were copied to. A recorded pair is decoded and read through a
  host in the test's process, with what it describes, both eyes of every frame set from
  one frame, every frame at its place on the schedule, and a new generation at each loop;
  a seamless loop keeps the generation and the recording's clock; a recording that is not
  looped gives every frame once and ends its camera, which stays away; a recording whose
  first frame the decoder does not take is refused, and one with a frame that gives no
  image stops its camera at that frame.
- **Integration** (in `camera_replay_tests`): the plugin as a process of its own, read on
  the device by a newest-order reader in the test's process, every image checked against
  its frame number across several loops.
