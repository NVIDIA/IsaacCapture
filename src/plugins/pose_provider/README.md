<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Pose Provider

Pose Provider turns stereo camera images, and optionally IMU samples, into a 6-DoF pose
stream through an interchangeable pose estimation engine.

To build, run and troubleshoot it with a camera, follow the user guide,
[Pose Provider](https://nvidia.github.io/IsaacCapture/main/references/pose_provider.html).
This README is its developer reference.

- **Engine:** the pose estimation software, for example a SLAM or VIO system.
- **Engine library:** the library built and linked for an engine. Its license governs
  distribution.
- **Engine adapter:** the `IPoseEngine` implementation for one engine library.
  `make_pose_engine()` creates it.

| Path | Target | Contents |
| --- | --- | --- |
| `engine_api/` | `pose_provider::pose_engine_api` | Header-only engine interface: `IPoseEngine`, its records and `ResolvedPoseSetup`; standard library only |
| `camera_input/` | `pose_provider::pose_camera_input` | Header-only camera input interface: `ICameraInput`, its events and `StereoFrame`, for one stereo camera source read without blocking |
| `camera_reader/` | `pose_provider::pose_camera_reader` | The camera input over the camera interface's `CameraReader`: one camera group's left and right streams, in host memory or copied there from a GPU |
| `undistort/` | `pose_provider::pose_undistort` | Undistortion of one camera image to a distortion-free pinhole of the same size and optical frame: the widest valid output calibration, the lens check, its map and bilinear `Gray8` resampling |
| `engines/stub/` | `pose_provider::pose_engine_stub` | Adapter of the full contract with no engine library behind it |
| `engines/cuvslam/` | `pose_provider::pose_engine_cuvslam` | In-process cuVSLAM adapter: stereo visual odometry, optionally with SLAM; user-built only |
| `engines/cuvslam/trust/` | `pose_provider::pose_engine_cuvslam_trust` | Header-only settings, trust rules, map-correction check and SlamWorld anchoring of the cuVSLAM adapter, on plain values; needs no cuVSLAM SDK, so every build has it |
| `core/` | `pose_provider::pose_provider_core` | `PoseProvider`: one run's lifecycle, camera input, setup resolution, input preparation, pose output, run log, status and failure handling around one engine adapter; links no adapter |
| `app/` | `pose_provider_plugin` | The plugin executable; links the adapter that `POSE_ENGINE_TARGET` names and the `CameraReader` camera input. Its manifest is [`plugin.yaml`](plugin.yaml) |

## External materials

The engine download scripts retrieve engine libraries from their upstream projects. Each
engine library keeps its own license; the Apache-2.0 license of Isaac Capture does not apply to
it.

**NOTICE AND DISCLAIMER:** This software automatically retrieves, accesses, or interacts with
external materials. These materials are not distributed with the software and are governed by
their own terms, conditions, and licenses. You are solely responsible for identifying,
reviewing, and complying with those requirements, and for verifying the security, integrity,
and suitability of the materials for your use case.

This software is provided "AS IS", without warranty of any kind. The author makes no
representations or warranties regarding external materials and assumes no liability for any
losses, damages, liabilities, or legal consequences arising from your use of, or inability to
use, the software or those materials. Use the software and external materials at your own risk.

## Build

The `BUILD_PLUGIN_POSE_PROVIDER` option is off by default and needs `BUILD_PLUGINS`:

```bash
cmake -B build -DBUILD_PLUGIN_POSE_PROVIDER=ON
cmake --build build --target pose_provider_plugin pose_provider_tests
ctest --test-dir build -L pose_provider
```

To use an engine adapter instead of the stub, also pass
`-DPOSE_ENGINE_<NAME>=ON -D<NAME>_ROOT=<engine library directory>`.

`POSE_ENGINE_TARGET` names the adapter that `pose_provider_plugin` links: the one enabled
adapter, or the stub. `pose_provider_tests` checks the stub against the engine contract, a
scripted camera input and the `CameraReader` input against the camera input contract, the
latter against a `Publisher` and an `Endpoint` in the test process, the undistortion on
synthetic lenses and the cuVSLAM adapter's settings, trust rules and map-correction check on
hand-written text, poses, covariances and landmark counts, and runs `PoseProvider` on a
scripted camera input with the stub and with a scripted engine, with an output that records
what it would publish and a run log it reads back; the `pose_engine_*` tests check adapter
registration. `pose_provider_tests` also runs `pose_provider_plugin` to check its
command-line options, so building it builds the plugin too. The build places
`pose_provider_plugin` beside a copy of `plugin.yaml` in `build/src/plugins/pose_provider/`,
so `build/src/plugins` works as a `PluginManager` search path. No target here has install
rules, and a pip build with `BUILD_PLUGIN_POSE_PROVIDER` on stops at configuration.

The `gpu` cases of `pose_provider_tests`, which read a camera in CUDA memory, are skipped in
a build without the CUDA Toolkit or where no CUDA device is visible, as in CI; run them with
the toolkit and a GPU before pushing a change to the `CameraReader` input.

## Run

`pose_provider_plugin` runs the linked engine adapter through one run: Preparing, Ready,
Running, Draining and Finished. It issues its own start request at launch, so the run starts
as soon as the engine is ready; an application cannot start it separately.

| Option | Meaning |
| --- | --- |
| `--camera-source=<source>` | Required. The camera group to read and its left and right streams. See [Camera input](#camera-input) |
| `--output-collection=<id>` | Required. The `se3_tracker` collection that receives the poses, 1 to 255 bytes; use a new one for each run. See [Output](#output) |
| `--episode-dir=<dir>` | An existing directory, as an absolute path, in which the run creates its run log; use a new one for each run. See [Run log](#run-log) |
| `--downscale=<factor>` | 1 (default), 2, 3 or 4: each stream reaches the engine with every factor x factor pixel block averaged into one, and its lens scaled to match. See [Camera input](#camera-input), which also gives its cost |
| `--engine-settings=<text>` | Passed to the engine adapter unchanged; empty by default. See the adapter's settings, such as the [cuVSLAM adapter's](#cuvslam-adapter) |
| `--startup-timeout=<seconds>` | Time allowed from launch (30 s by default) for the camera input to become ready and the run to start; engine initialization is not interrupted, but a camera source description or initialization that completes after it fails the run |
| `--drain-timeout=<seconds>` | Time allowed from a finish request until the camera input has ended and the engine has processed its accepted input |
| `--plugin-root-id=<id>` | Set by the plugin launcher; the plugin's device status is published under it |

`--help` lists the options and prints the defaults. SIGINT or SIGTERM finishes the run:
a running engine drains, and a run that has not started ends at once. The exit status is 0
when the run finished, 1 when it failed (the log gives the reason) and 2 for a usage error.
Nothing restarts a run that fails: the plugin exits, and the application that launched it starts a new run.

After its SIGINT, `PluginManager` waits `shutdown_timeout_seconds` from
[`plugin.yaml`](plugin.yaml) and then sends SIGKILL. Keep that value above the longest
finish: `--drain-timeout` plus the engine's stop time, the camera input's release, the
output's close and the run log's close, plus the rest of engine initialization and start if
a stop can arrive while the engine initializes. The camera input's release takes under a
millisecond once it is subscribed. Before that, it waits for the camera interface call in
progress: up to 2 s for each answer it waits for, a named camera plugin's listing and then its
subscription, and with none named, 0.5 s for each camera plugin of this user that does not
answer. When `PluginManager` stops the plugin itself, it reports the plugin as stopped and
drops its exit status; the plugin's last log line still gives the outcome.

## Camera input

The plugin reads one stereo pair from a camera plugin through the camera interface's
`CameraReader` ([`src/core/camera`](../../core/camera/README.md)); it does not open the
camera itself. `--camera-source` selects the pair:

```text
--camera-source=GROUP[:OPTION,...]
```

`GROUP` is the camera group, which the camera plugin names after the camera.
`left=STREAM` and `right=STREAM` name its left and right streams, by default `GROUP/left`
and `GROUP/right`. `instance=NAME` reads only from the camera plugin of that instance name,
by default `oak` for an OAK-D and `zed` for a ZED.
`endpoint=PATH` names the plugin by its socket path. Without either, Pose Provider asks every
camera plugin of this user. The options come in any order. No value contains `,`, and
the group contains no `:`.

- **Start order:** either plugin may start first, and a camera plugin may open its camera
  later. Pose Provider keeps trying to subscribe within `--startup-timeout` and logs what it
  waits for: a camera plugin that is not running yet, or a group that no camera plugin
  publishes yet. Once subscribed, it waits within the same timeout for the group's first frame
  set, which a camera that is still starting or is away can delay. If the timeout ends the
  wait, a warning gives the last reason, or says that no frame set came. Any other failure to
  subscribe fails the run at once, such as a named camera plugin that does not answer, a group
  that two camera plugins publish, or a published group without the configured streams.
- **Stop order:** stop Pose Provider first. Before a finish request, a camera plugin that
  stops, a camera restart, or no frame set for ten frame periods of the left stream, within
  1 s to 60 s, from the first frame set on, fails the run with `CameraInput`. A camera plugin
  that stops cleanly looks the same as one that crashed.
- **Frame numbers:** a frame's number is its left image's capture number, one more for each
  capture: the camera SDK's where it counts that way, otherwise the camera plugin's own count.
  Captures missing between two frames are reported as lost before the later one, whether the
  camera plugin dropped them before publishing or Pose Provider skipped them.
- **Times:** both eyes' common-clock time is the frame set's capture time; each eye's
  device-clock time is its image's camera SDK timestamp, in a clock that each camera
  plugin's README names. A frame set without a capture time is skipped, and its capture is
  reported as lost before the next frame; skipped frame sets do not hold off the stall limit,
  and the failure at that limit says they have no capture time.
- **Suspect images:** a frame set with an image that its camera SDK flags as suspect
  (`IMAGE_FLAG_SDK_WARNING`) is skipped too, and its capture is reported as lost before the
  next frame; a warning marks where a run of them starts. Like other skipped frame sets, it
  does not hold off the stall limit, so a camera whose SDK flags every frame set fails the run
  with `CameraInput`, and the reason says that the camera SDK flags its frame sets as suspect.
- **Shutter, timed event, lens and pose:** each stream's shutter, timed event, lens and pose
  are taken as its camera plugin states them: the timed event is its capture moment, and the
  pose is in the camera's reference frame, which is the rig. At setup, OpenCV's lens model
  with 4 or 5 coefficients is `RadTan5`, with k3 = 0 for 4; with 8, 12 or 14 it is
  `Rational8`, `ThinPrism12` or `Tilted14`. Coefficients are kept as stated. The fisheye
  model and a model the camera interface does not name fail the run with `Setup`.
  A camera that states its lens and pose, as the profile below takes them, reaches Ready; a
  stream without a lens or pose fails the run with `Setup`.
- **Memory:** a frame of streams in host memory reads the camera plugin's slots and holds
  them until its release. A stream on a GPU, such as one a camera plugin publishes with
  `memory=gpu`, is copied to host memory for each frame, into a buffer per eye that the input
  owns, on the thread that updates Pose Provider. With both eyes on a GPU, the frame set then
  goes back to the camera plugin; the input takes no further frame set until the frame is
  released. The `Subscribed` log line names each copied eye, and the run log's `setup` record
  gives each stream's memory and whether it was staged to host. Pose Provider must see the GPU
  that the frames are on: a `CUDA_VISIBLE_DEVICES` that hides it, or a build without the CUDA
  Toolkit, fails the run with `CameraInput` as it subscribes. So does a stream in a dmabuf in
  blocks, which CUDA has no address to copy from. Tested with CUDA memory on x86_64; dmabuf
  memory (Jetson) is untested.
- **Not supported:** formats other than `GRAY8`, `RGBA8` and `BGRA8`, such as `NV12`, more
  than one camera, and IMU input.

The built-in camera profile takes `GRAY8`, `RGBA8` or `BGRA8` stereo with any shutter and any
timed event, unknown ones included; the run log and the Ready line record both as stated. No
engine adapter is told the shutter, so a rolling-shutter stream reaches the engine as a
global-shutter one would. Each stream is prepared in this order:

1. `RGBA8` and `BGRA8` become `Gray8` as integer BT.601 luma:
   Y = (77 R + 150 G + 29 B + 128) >> 8.
2. With `--downscale=K`, each K x K pixel block becomes one pixel, its mean rounded half up,
   and the image floor(W/K) x floor(H/K); columns and rows past the last whole block are
   dropped. The lens becomes fx/K, fy/K, cx' = (cx + 0.5)/K - 0.5 and likewise cy; the
   distortion model and coefficients are kept.
3. A stream with no distortion is copied, and so is a stream whose distortion model the
   engine lists, with its lens; any other stream is undistorted to a distortion-free pinhole
   of the same size.

On one core of an x86 desktop (g++ 11, 2026-12), these steps take about as long for a copied
stereo pair without `--downscale` as with `--downscale=2`: 0.39 and 0.36 ms for `GRAY8`
2560x1984, 0.34 and 0.36 ms for `BGRA8` 1280x720, and 2.5 and 2.2 ms for `BGRA8` 2208x1242.
Undistortion runs at the prepared size, so downscaling shortens it.

### Camera events

A camera input delivers its source description first, then frames and loss reports in
delivery order, and ends with exactly one `InputEnded` or `InputFailed`, which may also come
first:

```mermaid
stateDiagram-v2
    [*] --> Subscribing
    Subscribing --> Described: SourceDescription
    Subscribing --> Ended: InputEnded or InputFailed
    Described --> Described: StereoFrame or FrameLoss
    Described --> Ended: InputEnded or InputFailed
    Ended --> [*]
```

| Event | Preparing or Ready | Running | Draining |
| --- | --- | --- | --- |
| First `SourceDescription` | Kept as the source; Preparing resolves the setup from it, or, once the startup timeout has passed, the run fails with `CameraInput` | — | — |
| Later `SourceDescription` | The run fails with `CameraInput` | The run fails with `CameraInput` | Ignored |
| `StereoFrame` | Released unread | Prepared and offered to the engine; dropped when prepared storage is full | Released unread, and counted among the frames released after the finish request |
| `FrameLoss` | Ignored | Counted as lost; none before the first frame | Ignored |
| `InputEnded` or `InputFailed` | The run fails with `CameraInput` | The run fails with `CameraInput` | The engine's input is finished, unless the drain timeout has passed, which fails the run with `CameraInput`; its reason is logged unless it is the requested end |

Each update takes at most 16 events and leaves the rest to the next one; Draining begins
with `detach()`, so the input's last event is normally the requested `InputEnded`.

## Output

The plugin opens an OpenXR session at launch, so the runtime must already have an OpenXR
system (see below). Once the engine is initialized, it publishes each estimate as an
`se3_tracker` sample on the `--output-collection` collection. A frame that the run skips or
drops gets no sample.

With `--plugin-root-id`, the plugin also reports its device, `/se3_tracker/pose_provider` in
[`plugin.yaml`](plugin.yaml), in the plugin device status: `UNKNOWN` (`NO_CURRENT_DATA`)
while it prepares and once it has finished, `CONNECTED` from Ready until the run ends, and
`FAILED` (`DEVICE_ERROR`) with the failing component and reason. Over OpenXR, an application
receives only the poses and this device status. The process exits right after its last
report, so a reader may see the exit first; the log and the exit status keep the outcome.

Configure the OpenXR runtime as for the other OpenXR plugins, and start the plugin once the
runtime has a system, as `TeleopSession` does by creating its own session first. A system
needs no connected headset: with CloudXR, a fixed device profile such as the default
`Quest3` has one before any headset connects, while an `auto-*` profile has none until one
does. If the session or a collection cannot open, which includes a missing runtime or one
without a system, or if a pose cannot be published, the run fails with `Output`. A device
status that cannot be published is logged once and no longer sent, without failing the run.

### Reading the poses

Read the poses live with an `Se3Tracker` on the same collection ID, in C++ as
[`se3_printer`](../../../examples/schemaio/se3_printer.cpp) does, or in Python:

```python
import time

from isaaccapture.deviceio_session import DeviceIOSession
from isaaccapture.deviceio_trackers import Se3Tracker
from isaaccapture.oxr import OpenXRSession

tracker = Se3Tracker("pose_run1")
extensions = DeviceIOSession.get_required_extensions([tracker])
with OpenXRSession("PoseReader", extensions) as oxr_session:
    with DeviceIOSession.run([tracker], oxr_session.get_handles()) as session:
        while True:
            session.update()
            sample = tracker.get_data(session)
            if sample is not None and sample.is_valid:
                position = sample.pose.position
                print(position.x, position.y, position.z)
            time.sleep(1 / 30)
```

Each `update()` keeps only the newest sample, without its time, and `get_data()` returns it
until a newer one arrives. A live reader therefore sees the latest pose, some repeated and some
skipped, and cannot match a pose to its frame. A recording of the collection keeps every sample
with its time, so match poses to frames there. See
[MCAP recording and replay](https://nvidia.github.io/IsaacCapture/main/references/mcap_record_replay.html).

What a sample means:

- **The pose** is the camera's `Body` frame, its left optical frame (+X right, +Y down, +Z forward),
  in the run's map frame, in meters. It is not the OpenXR session space.
- **The map frame** has the origin and axes documented by the engine adapter. With the
  [cuVSLAM adapter](#cuvslam-adapter), it is the left optical frame at the first tracked pose,
  so a run starts at the origin. It is not leveled with gravity: a camera that is tilted at
  that moment tilts the map.
- **Validity:** `is_valid` is true only while the engine reports that it tracks. Other samples
  carry an identity pose. A valid pose can still be wrong, for example after a gap in the
  frames during a fast turn, even one too short to end the run, or on a dark, noisy image.
  The poses can stay off for the rest of the run. An application that must catch this needs
  its own check on the poses.
- **Time:** a recorded sample's time is its left image's capture time as the camera gives it.
  The left stream's capture moment, in the `Ready:` log line and the run log, says which
  moment of the exposure that is. A camera may leave it unknown. For the OAK-D that is
  the end of exposure, and the `Ready:` line says capture moment
  `EXPOSURE_END`. For the ZED Mini it is the SDK's time for the image, which the ZED camera
  plugin does not tie to a moment of the exposure, so the `Ready:` line says capture moment
  `UNKNOWN`.

Unless the engine closes loops, the pose drifts with the distance traveled. An engine that
corrects its map, such as the cuVSLAM adapter with `mode=slam`, can move the pose within the
map frame in one step that the camera did not make. A sample does not mark such a step;
the run log's `estimate` record gives its size.

## Run log

With `--episode-dir=<dir>`, the plugin creates the run log `pose_metadata.mcap` in that
directory as it starts, before it opens its OpenXR session. The directory must exist and
must not hold a run log already. The path must be absolute, because the plugin launcher
starts the plugin in its own directory. Without the option, no file is written.

The run log is an MCAP file of JSON messages, one topic per kind of record. It holds
metadata only, including the camera's calibration, with no images or poses. A recorded
pose matches its `estimate` record by the output collection and its device-clock time.

| Topic | Written | Contents |
| --- | --- | --- |
| `setup` | Once, when the run becomes Ready | The camera source as `--camera-source` gave it, and the camera's description as the camera interface gives it, with its field names and enum spellings: session, and each stream's id, size, pixel format, memory, frame rate, shutter, capture moment, intrinsics and pose. The setup the engine receives: its engine settings, and each stream's prepared size, applied calibration, whether it was staged to host memory (`staged_to_host`, true for a stream on a GPU), gray conversion (`None`, or `Bt601Luma` for `RGBA8` and `BGRA8`) and preparation (`Copy` or `Undistort`), its undistortion factor and its field of view (null for a lens with distortion). The settings the engine reports running with once initialized, `engine_resolved_settings`: each value that changes how it runs, defaults and queue capacities included, but no seed, environment or build identity, in the adapter's own text, or the engine settings unchanged from an adapter that reports none. The engine's identity and capabilities, the prepared storage size, the downscale factor, the output collection and the timeouts |
| `frame` | For each frame taken while running, before the engine sees it | Capture number; both streams' common-clock and device-clock times, `null` when absent; the captures lost just before it; its image group and fusion time, `null` when prepared storage was full |
| `admission` | After each image group is offered | The group and the engine's answer |
| `loss` | For each loss report taken while running | The missing capture numbers, and how many of them count as lost: none before the first frame |
| `estimate` | After each published estimate | The group, tracking state, both anchor times and the publication time; how far a map correction moved the pose since the previous `Tracking` estimate, in meters and degrees, or `null` when none did |
| `summary` | Once, at the end | `finished` or `failed` with the failing component and reason; whether a finish was requested; the number of published estimates, how many a map correction moved, and the last published estimate's times; the frame counts; the next capture number after the frames taken; the frames released unread after the finish request; the engine's health |

A frame or loss report that fails its checks gets no record; the run fails with
`InputPreparation`, and the `summary` gives the reason. Each message's sequence number
orders the records across topics, and its log time is the common clock when it was written.
A topic without records does not appear. Any MCAP reader opens the file, for example the
`mcap` Python package with `json.loads` on each message.

If the run log cannot be created, written or closed, the run fails with `RunLog`; poses
already published stand. A failure at the close comes after the summary is written, so the
summary cannot report it; the log and the exit status do. A file without its `summary`
record is from a run that did not finish writing it, such as one that was killed, and holds
no records if the run was killed before its first chunk of records was written.

## Write an adapter

1. Copy `engines/stub/` to `engines/<name>/`. It defines `make_pose_engine()`. Rename its
   targets, and create them only when the adapter's option is on.
2. Register the adapter in its `CMakeLists.txt`. `DISTRIBUTION` is `redistributable` when
   the adapter and its engine library may be installed and packaged, and
   `user-built-only` when they are built only locally: such an adapter adds no install
   rules, and a pip build with it fails. With
   [`PoseEngine.cmake`](../../../cmake/PoseEngine.cmake), paths are relative to
   `<NAME>_ROOT`:

   ```cmake
   pose_engine_add(FOO
       TARGET pose_provider::pose_engine_foo
       DISTRIBUTION user-built-only
       SCRIPT build_foo.sh
       INCLUDE_DIRS include
       LIBRARIES lib/libfoo.so
   )
   if(POSE_ENGINE_FOO)
       add_library(pose_engine_foo STATIC foo_engine.cpp)
       target_include_directories(pose_engine_foo PRIVATE ${POSE_ENGINE_FOO_INCLUDE_DIRS})
       target_link_libraries(pose_engine_foo
           PUBLIC pose_provider::pose_engine_api
           PRIVATE ${POSE_ENGINE_FOO_LIBRARIES})
       add_library(pose_provider::pose_engine_foo ALIAS pose_engine_foo)
   endif()
   ```

   Without the helper, register the target yourself so that the one-adapter check sees it:

   ```cmake
   option(POSE_ENGINE_FOO "Build the FOO engine adapter" OFF)
   set(FOO_ROOT "" CACHE PATH "Directory of the FOO engine library")
   if(POSE_ENGINE_FOO)
       add_library(pose_engine_foo STATIC foo_engine.cpp)
       # Find and link the engine library under ${FOO_ROOT} here.
       add_library(pose_provider::pose_engine_foo ALIAS pose_engine_foo)
       pose_engine_register(pose_provider::pose_engine_foo DISTRIBUTION user-built-only)
   endif()
   ```

   In this directory's `CMakeLists.txt`, add the adapter directory before
   `pose_engine_select()`.
3. Implement the obligations documented on each declaration in the
   [`engine_api` headers](engine_api/inc/pose_engine_api/), starting with
   [`pose_engine.hpp`](engine_api/inc/pose_engine_api/pose_engine.hpp).
   Geometry and calibration come from `ResolvedPoseSetup`; engine-specific settings come
   from its opaque `engine_settings`, and `resolved_settings()` can state for the run log
   the defaults, queue capacities and fixed values that change how the engine runs, but no
   seeds, environment or build identity. Prepared image storage is a fixed set
   (`ProviderStatus::prepared_image_groups`): release each hold after the image's last
   read, and copy any image kept longer. While the engine holds every group, the provider
   drops new frames and counts them in `frames_dropped`. Give `wait_fd()` a descriptor, as
   the stub does: the provider polls an engine without one, which delays each estimate by up
   to the poll period.
4. Start the adapter's tests from the stub's test,
   [`test_stub_contract.cpp`](../../../tests/cpp/plugins/pose_provider/test_stub_contract.cpp).
   Keep the cases that apply to the engine, and add cases for its own settings and modes.
5. Confirm that the engine library's license permits the intended distribution.

## cuVSLAM adapter

`engines/cuvslam/` is the worked in-process adapter. It runs
[cuVSLAM](https://github.com/nvidia-isaac/cuVSLAM) stereo visual odometry, optionally with SLAM,
on the caller's host images. It is `user-built-only`: build it locally; nothing installs or
packages it. It runs on x86_64 only, the platform that `build_cuvslam.sh` fetches the SDK for.
Pose Provider reads frames from a camera plugin on its own host, so the camera must be
connected to that host.

```bash
src/plugins/pose_provider/engines/cuvslam/build_cuvslam.sh --accept-license --prefix=$HOME/cuvslam
cmake -B build -DBUILD_PLUGIN_POSE_PROVIDER=ON -DPOSE_ENGINE_CUVSLAM=ON -DCUVSLAM_ROOT=$HOME/cuvslam
cmake --build build --target pose_provider_plugin
```

The script downloads the cuVSLAM
[17.0.1](https://github.com/nvidia-isaac/cuVSLAM/releases/tag/v17.0.1) C++ SDK release and
checks its SHA-256. The SDK is licensed under the
[NVIDIA Community License](https://github.com/nvidia-isaac/cuVSLAM/blob/v17.0.1/LICENSE), dated
February 25, 2026, which includes a restriction to NVIDIA Platforms; `--accept-license` accepts
it. This adapter's Apache-2.0 license does not apply to the SDK. Read
[External materials](#external-materials) before running the script. The plugin loads the CUDA runtime, cuBLAS,
cuSOLVER and cuSPARSE libraries whose sonames `libcuvslam.so` names, from the CUDA toolkit that
CMake finds (`CUDAToolkit_ROOT` selects one); their majors can differ. Without a toolkit, set
`CUVSLAM_CUDA_LIBRARY_DIR` to a directory holding those libraries, such as the `nvidia/cu13/lib`
directory that NVIDIA's CUDA 13 Python wheels install. `CUDA_VISIBLE_DEVICES` selects the GPU.

With the adapter, the build also has `pose_provider_cuvslam_tests`: cases that run `PoseProvider`
with cuVSLAM on a scripted camera input of synthetic stereo images, which need a GPU. Build it with
`cmake --build build --target pose_provider_cuvslam_tests`.
`ctest --test-dir build -L pose_provider` runs it with the plugin's other tests, and `-L gpu`
selects the GPU cases.

- **Input:** Stereo mode without IMU, packed `Gray8` (stride equal to width), distortion
  `none`; the plugin undistorts a stream with any other lens to `none`.
- **Frames:** Body is cuVSLAM's rig frame, and SlamWorld is the run's
  [map frame](#reading-the-poses). With `mode=slam`, SLAM's map corrections move later poses
  within it.
- **Start-up:** cuVSLAM can return a pose for a view it cannot track, such as covered lenses,
  so the adapter reports `Initializing` until 15 consecutive image groups have at least one
  landmark and a finite pose whose covariance diagonal is finite and non-negative and whose x, y
  and z variances sum to at most 25 square meters, half a second at 30 Hz. An all-zero diagonal
  after a fresh odometry's first group fails this check, and a group that fails it restarts
  cuVSLAM's odometry, and with `mode=slam` its SLAM, for the next group. Each restart builds them
  on the adapter's worker thread. Under load that can take longer than a frame period, and a
  group that arrives while `image_capacity` groups are pending is dropped, so the 15 consecutive
  groups are the ones the adapter accepted and can span more than 15 frames.
  A start with covered lenses can still reach `Tracking` before they are uncovered when cuVSLAM
  finds a few landmarks in the covered images; in replays the checks under Lost tracking then
  ended the run within about a second.
- **Lost tracking:** after the first `Tracking` pose, the run fails on a group without a pose, with
  a pose that is not finite, with a negative or non-finite variance on its covariance diagonal, or
  with an all-zero diagonal, which cuVSLAM reports when its map is empty; cuVSLAM odometry may then
  continue in a new world frame. A pose with no landmarks fails the run too: cuVSLAM can return a
  pose, often the previous one unchanged, for a view in which it finds nothing to track, as can
  happen with covered lenses, a blank surface or an over-exposed image, so one such frame ends the
  run. The adapter turns on cuVSLAM's landmark export to count them; in replays the export left the
  poses unchanged and added a median of 0.03 to 0.17 ms per group. The run also fails on a pose that
  moved faster than 7 m/s or turned faster than 1000 degrees per second since the previous one, a
  step under 5 ms counting as 5 ms: measured hand-held motion stays well under
  that, and every jump seen was above. A group that is captured more than 125 ms after the previous
  one also fails the run as lost tracking, whatever left the gap: lost or skipped captures, or
  dropped frames or image groups. Across a longer gap cuVSLAM can miss the turn made in it and keep
  reporting `Tracking`, off by that turn for the rest of the run. The limit passes two lost frames
  in a row at 30 Hz and six at 60 Hz; a camera at 8 Hz or slower cannot be tracked by this adapter.
  With `mode=slam`, these rules judge the odometry's pose, so no map correction fails the run; a
  SLAM pose that is not finite does, and so does SLAM having no keyframe by the first `Tracking`
  pose.
- **SLAM:** with `mode=slam`, the adapter also runs cuVSLAM's SLAM on the odometry's results and
  publishes its pose: the odometry's, moved by the map corrections that SLAM makes when it closes
  a loop. Its world is the odometry's, and the start-up check and the lost-tracking rules judge
  the odometry's pose, which SLAM's follows between corrections. SLAM closes loops on its own
  thread, at most one a second, and keeps a map of at most 40 keyframes in memory; nothing is
  saved or loaded. In cuVSLAM 17.0.1, tracking waits while SLAM optimizes its map after a loop
  closure, and a group that arrives while `image_capacity` groups are pending is dropped: one in
  about 10,000 in a 5-minute hand-held OAK-D walk at 1280x800 and 30 Hz (December 2026), where a
  larger `image_capacity` leaves more room. A correction moves the pose in one step; the run log
  records each one that moved it by more than 1 mm or 0.01 degrees, which float rounding stays far
  below. A false loop closure that cuVSLAM accepts moves the pose like a true one, and loop
  closures depend on the SLAM thread's timing, so two runs on the same images can differ. SLAM's
  host memory grows with the run's length, by about 40 MB a minute in that walk, while the
  odometry's stays flat.
- **`engine_settings`:** `mode=odometry` (default) or `mode=slam`, `image_capacity=<n>` (default 2:
  one group in flight, one waiting) and `pose_capacity=<n>` (default 16), separated by `;` or
  newlines, set with `--engine-settings`, for example `--engine-settings='mode=slam'`; without it
  the defaults apply. The run log's `engine_resolved_settings` gives the mode and the queue
  capacities in effect, defaults included, and with `mode=slam` also SLAM's fixed configuration:
  `mode=odometry;image_capacity=2;pose_capacity=16` by default, and
  `mode=slam;image_capacity=2;pose_capacity=16;slam_execution=async;max_map_size=40;throttling_time_ms=1000`
  with `--engine-settings='mode=slam'`.
