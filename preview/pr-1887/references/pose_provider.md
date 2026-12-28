<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

<a id="pose-provider"></a>

# Pose Provider

Pose Provider is a plugin that tracks a stereo camera: it reads the camera’s images and publishes
the camera’s 6-DoF pose for each frame the engine tracks, for any Isaac Capture application to
read. The pose comes from a pose estimation engine, which Pose Provider runs through an adapter, so
any engine works once it has one. The supported engine is [cuVSLAM](https://github.com/nvidia-isaac/cuVSLAM): its adapter comes with the
plugin, and this guide uses it.

Use it for a camera on something that moves, such as a headset, a robot’s head or a hand-held
rig, when you need to know where that camera was for each frame.

This page shows how to set it up and try it with an OAK-D or a ZED Mini. The plugin lives at
[src/plugins/pose_provider/](https://github.com/NVIDIA/IsaacCapture/tree/main/src/plugins/pose_provider); its
[README](https://github.com/NVIDIA/IsaacCapture/blob/main/src/plugins/pose_provider/README.md) has every option, the run log’s fields,
the engine interface and how to add another engine.

<a id="how-it-fits-together"></a>

## How it fits together

![A camera plugin serves stereo frames to Pose Provider and to other readers. Pose Provider runs a pose engine through its adapter and publishes poses on an se3_tracker collection over OpenXR, optionally writing a run log. Applications, se3_printer and MCAP recordings read the poses.](../_images/pose-provider-flow.svg)
- A **camera plugin** owns the camera and serves its frames to several readers on the same
  machine, so another application can show or record the camera while Pose Provider tracks it.
- **Pose Provider** prepares each stereo pair for the engine, runs the engine through its adapter,
  and publishes each pose as an `se3_tracker` sample on a collection that you name.
- An application reads the poses with an `Se3Tracker` on that collection, like any other
  [spatial tracker](../device/trackers/index.md).

One launch of the plugin is one **run**: it waits for the camera, starts the engine, tracks until
you stop it, and exits. Each run has its own map.

<a id="requirements"></a>

## Requirements

- Ubuntu 22.04 or 24.04 on x86_64 with an NVIDIA GPU and the CUDA Toolkit 12 or 13; see the
  [system requirements](requirements.md). The cuVSLAM SDK that setup downloads
  exists for those platforms only.
- The tools and prerequisites for a source build of Isaac Capture, listed in
  [Build from Source](../development/build_from_source/index.md). The plugin is not part of the `isaaccapture`
  wheel.
- An **OAK-D** stereo camera on USB 3 with DepthAI 3 installed as
  [the OAK camera page](../device/cameras/oak.md#oak-camera-oak) describes, or a **ZED Mini** with the [ZED SDK](https://www.stereolabs.com/developers/release)
  installed, attached to the machine that runs Pose Provider.
- An **OpenXR runtime** for the poses to go through. This guide uses the
  [CloudXR service](cloudxr.md). No headset is needed.

<a id="setup"></a>

## Setup

Run every command from the repository root.

1. **Isaac Capture.** Build it from source and install its wheel into `.venv`, following
   [Build from Source](../development/build_from_source/index.md) through
   [step 4](../development/build_from_source/index.md#build-from-source-install-package). The wheel gives you the CloudXR service.
2. **The pose engine.** Install cuVSLAM, the engine whose adapter comes with Pose Provider. It is
   not part of Isaac Capture and is not distributed with it. This command downloads its C++ SDK
   release, checks its SHA-256 and unpacks it into `--prefix`, a directory outside this checkout;
   on a machine with the CUDA 12 Toolkit, add `--cuda=12`:
   ```bash
   src/plugins/pose_provider/engines/cuvslam/build_cuvslam.sh \
       --accept-license --prefix=$HOME/cuvslam
   ```

   cuVSLAM is licensed under the
   [NVIDIA Community License](https://github.com/nvidia-isaac/cuVSLAM/blob/v17.0.1/LICENSE),
   which `--accept-license` accepts; the Apache-2.0 license of Isaac Capture does not apply to
   it. Read “External materials” in the
   [README](https://github.com/NVIDIA/IsaacCapture/blob/main/src/plugins/pose_provider/README.md) before running the script.
3. **The plugins.** Build Pose Provider with the cuVSLAM adapter, the OAK-D camera plugin and the
   pose printer:
   ```bash
   cmake -B build -DBUILD_PLUGIN_POSE_PROVIDER=ON \
       -DPOSE_ENGINE_CUVSLAM=ON -DCUVSLAM_ROOT=$HOME/cuvslam \
       -DBUILD_PLUGIN_CAMERA_OAK=ON -DCMAKE_PREFIX_PATH=$HOME/depthai
   cmake --build build \
       --target pose_provider_plugin camera_oak_plugin se3_printer
   ```

   For a ZED Mini, use `-DBUILD_PLUGIN_CAMERA_ZED=ON` and the target `camera_zed_plugin` in
   place of the OAK-D’s options and target, or add them to build both; CMake finds the ZED SDK
   under `ZED_SDK_ROOT` or in `/usr/local/zed`, and skips the plugin with a warning without it.
4. **The OAK-D udev rule.** Without it, DepthAI cannot open the device. Install it once, then
   unplug and reconnect the camera:
   ```bash
   echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' \
       | sudo tee /etc/udev/rules.d/80-movidius.rules
   sudo udevadm control --reload-rules && sudo udevadm trigger
   ```

<a id="tracking-an-oak-d"></a>

## Tracking an OAK-D

Use three terminals, each with `.venv` active.

**Terminal 1 — the OpenXR runtime and the camera.** Start the CloudXR service, which keeps running
in the background (`--accept-eula` is needed on the first start only), load its environment, and
start the camera plugin with a camera called `head`:

```bash
python -m isaaccapture.cloudxr.service start --accept-eula
source ~/.cloudxr/run/cloudxr.env
./build/src/plugins/camera_oak/app/camera_oak_plugin \
    --camera=head:width=1280,height=800,fps=30
```

The service’s default device profile, `Quest3`, gives the runtime an OpenXR system with no
headset connected, which is all Pose Provider needs. The camera plugin warns when the OAK-D is not
on USB 3, where it drops frames.

**Terminal 2 — Pose Provider.** Load the CloudXR environment and track the camera group `head`,
here with a run log:

```bash
source ~/.cloudxr/run/cloudxr.env
mkdir -p $HOME/pose_runs/run1
./build/src/plugins/pose_provider/pose_provider_plugin \
    --camera-source=head:instance=oak --output-collection=pose_run1 \
    --episode-dir=$HOME/pose_runs/run1
```

Aim the camera at a textured scene and hold it still for about a second while the engine starts.
**You should see** the plugin subscribe to the camera, become ready and start running:

```text
Subscribed to camera group 'head', session ...: left eye 'head/left', right eye ...
Ready: ... left eye 'head/left' (GLOBAL shutter, capture moment EXPOSURE_END) as stream 0:
undistorted by factor ..., field of view ...
Running
```

**Terminal 3 — the poses.** Read the collection:

```bash
source ~/.cloudxr/run/cloudxr.env
./build/examples/schemaio/se3_printer pose_run1
```

**You should see** about 30 lines a second, one per check for the newest pose, with positions in
meters once the engine tracks; a printer that starts before then shows `[tracking lost]` first.
Move the camera and watch them change:

```text
Sample 429 pos=[-0.001, -0.000, -0.001] quat(xyzw)=[0.001, -0.000, 0.001, 1.000]
```

Stop in this order with `Ctrl+C`: the printer (it also stops by itself after 1000 lines), then
Pose Provider, then the camera plugin. **You should see** Pose Provider drain and exit with 0,
ending with `Finished; frames lost 0, frames dropped 0; ...`. A failed run logs
`Run failed (COMPONENT): REASON` and exits with 1; see [Troubleshooting](#troubleshooting).

The CloudXR service keeps running for the next run; `python -m isaaccapture.cloudxr.service stop`
stops it.

**No camera?** The synthetic camera plugin checks the setup without hardware. Build the target
`camera_synthetic_plugin`, start it in place of the OAK-D, and track `--camera-source=head`:

```bash
./build/src/plugins/camera_synthetic/app/camera_synthetic_plugin --camera=head:fps=30
```

Its frames are a fixed pattern that the engine cannot track, so every sample shows
`[tracking lost]`.

<a id="tracking-a-zed-mini"></a>

## Tracking a ZED Mini

The steps are those of [Tracking an OAK-D](#tracking-an-oak-d), with the ZED camera plugin in place of the OAK-D’s.

**Terminal 1.** Start the CloudXR service and load its environment as for the OAK-D, then start
the ZED camera plugin with a camera called `head` at 1280x720 and 60 frames a second:

```bash
./build/src/plugins/camera_zed/app/camera_zed_plugin \
    --camera=head:resolution=hd720,fps=60
```

The frames stay on the GPU, the plugin’s default, and Pose Provider copies each one to host
memory, so it must see that GPU: give both plugins the same `CUDA_VISIBLE_DEVICES`, or none.
Set it on the plugin commands only: the CloudXR service can fail to start with it set.

**Terminal 2.** Track the group `head` of the `zed` camera plugin:

```bash
source ~/.cloudxr/run/cloudxr.env
mkdir -p $HOME/pose_runs/zed1
./build/src/plugins/pose_provider/pose_provider_plugin \
    --camera-source=head:instance=zed \
    --output-collection=pose_zed1 --episode-dir=$HOME/pose_runs/zed1
```

**You should see** both eyes copied from the GPU, and the ZED Mini’s rolling shutter with an
unknown capture moment:

```text
Subscribed to camera group 'head', session ...: left eye 'head/left' (on a GPU, copied to host
memory for each frame), right eye ...
Ready: ... left eye 'head/left' (ROLLING shutter, capture moment UNKNOWN) as stream 0:
BT.601 luma from BGRA8, copied, field of view ...
Running
```

**Terminal 3** and stopping are as for the OAK-D, with the collection `pose_zed1`.

<a id="options"></a>

## Options

| Option                               | Effect                                                                                                                                                                                                                                                                                                                                                                                              |
|--------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--camera-source=GROUP[:OPTION,...]` | Required. The camera group to track, which the camera plugin names after the camera.<br/>`instance=NAME` reads only from the camera plugin of that instance name, by default<br/>`oak` for an OAK-D and `zed` for a ZED; without it, Pose Provider asks every camera<br/>plugin of this user.<br/>`left=STREAM` and `right=STREAM` name the streams, by default `GROUP/left` and<br/>`GROUP/right`. |
| `--output-collection=ID`             | Required. The collection that receives the poses. Use a new one for each run.                                                                                                                                                                                                                                                                                                                       |
| `--episode-dir=DIR`                  | Write the run log into `DIR`, an existing directory given as an absolute path. Use a new<br/>one for each run.                                                                                                                                                                                                                                                                                      |

`--help` lists the rest, such as `--downscale`, which gives the engine smaller images. Either
plugin may start first: Pose Provider waits for the camera within `--startup-timeout`, 30 s by
default, and logs what it is waiting for. Stop Pose Provider before the camera plugin; a camera
plugin that stops or restarts fails the run.

Pose Provider takes `gray8`, `rgba8` and `bgra8` streams, and copies a stream on a GPU to
host memory for each frame. It does not take `nv12`, IMU samples, or more than one camera.

<a id="reading-the-poses"></a>

## Reading the poses

Pose Provider publishes one `se3_tracker` sample for each pose the engine returns on the
`--output-collection` collection; a frame that the run skips or drops gets no sample. Read it
live with an `Se3Tracker` on the same collection ID, in C++ as
[se3_printer](https://github.com/NVIDIA/IsaacCapture/blob/main/examples/schemaio/se3_printer.cpp) does, or in Python:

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
with its time, so match poses to frames there; see [MCAP Recording & Replay](mcap_record_replay.md).

What a sample means:

- **The pose** is the camera’s left optical frame (+X right, +Y down, +Z forward) in the run’s
  map frame, in meters. It is not the OpenXR session space.
- **The map frame** is the left optical frame at the first tracked pose, so a run starts at the
  origin. It is not leveled with gravity: a camera that is tilted at that moment tilts the map.
- **Validity:** `is_valid` is true only while the engine reports that it tracks. Other samples
  carry an identity pose. A valid pose can still be wrong; see [Tracking](#tracking).
- **Time:** a recorded sample’s time is its left image’s capture time as the camera gives it. For
  the OAK-D that is the end of exposure, and the `Ready:` line says capture moment
  `EXPOSURE_END`. For the ZED Mini it is the SDK’s time for the image, which the ZED camera
  plugin does not tie to a moment of the exposure, so the `Ready:` line says capture moment
  `UNKNOWN`.

<a id="tracking"></a>

## Tracking

How well a run tracks depends on the engine and on what the camera sees.

- **Start-up.** Samples are not valid until the engine reports that it tracks. Hold the camera
  still and aim it at a textured, well-lit scene while it starts.
- **Lost tracking can end the run.** The run fails on an engine error, and on whatever else the
  adapter treats as one; the cuVSLAM adapter fails it when tracking is lost, when a pose jumps
  faster than a camera moves, and when a frame is captured more than 125 ms after the previous
  one, since its odometry can miss a turn made in a longer gap. A camera at 8 frames per second
  or slower therefore cannot be tracked with it. A single frame in which the engine finds nothing
  to track, as can happen with covered lenses, a blank surface or an over-exposed image, also ends
  the run. Nothing restarts a run; start a new one, which starts a new map.
- **A valid pose can still be wrong.** An engine can keep reporting that it tracks when its poses
  are off, for example after a gap in the frames during a fast turn, even one too short to end the
  run, or on a dark, noisy image, and they can stay off for the rest of the run. An application
  that must catch this needs its own check on the poses.
- **Drift.** Unless the engine closes loops, the pose drifts with the distance traveled. Move
  steadily: a blurred image tracks poorly. The cuVSLAM adapter closes loops with
  `--engine-settings='mode=slam'`; each loop closure then moves the pose in one step, which,
  however large, does not end the run.

With `--episode-dir`, the run also writes `pose_metadata.mcap`, a record of what the camera
stated, what the engine received and what happened to each frame, ending with a summary of the
run. It holds no images and no poses, but it does hold the camera’s calibration. The
[README](https://github.com/NVIDIA/IsaacCapture/blob/main/src/plugins/pose_provider/README.md) describes its fields.

<a id="troubleshooting"></a>

## Troubleshooting

A failed run logs `Run failed (COMPONENT): REASON`; the reason says what to fix. The common ones:

- **“Waiting for camera group ‘head’: …”**, then **“Run failed (CameraInput): no camera source
  description within the startup timeout”** — start the camera plugin, and check that the group
  and `instance=` in `--camera-source` match it.
- **“Environment variable NV_CXR_RUNTIME_DIR is not set”**, from Pose Provider or the printer —
  load `~/.cloudxr/run/cloudxr.env` in that terminal.
- **“Run failed (Output): … XR_ERROR_FORM_FACTOR_UNAVAILABLE”** — the runtime has no OpenXR
  system yet. Right after `service start` it may still be starting: run the plugin again. A
  device profile named `auto-*` has no system until a headset connects; use a fixed one, such as
  the default `Quest3`.
- **The printer shows only “[tracking lost]”**, or **“Run failed (Engine): … lost tracking”** —
  see [Tracking](#tracking): aim at a textured, well-lit scene, hold still at start, and start a new run. If
  the reason says an image group came too long after the previous one, frames were missing or the
  camera runs at 8 frames per second or slower. The `Finished` line that follows counts the
  frames lost and dropped, but not captures the camera skipped without numbering them. If the
  reason says the engine found no landmarks, the view had nothing to track: uncover the lenses, or
  aim away from a blank surface or a bright light.
- **“Run failed (Engine): … jumped farther from the previous one than a camera can move in
  that time”** — this often happens when a lens is covered while the engine tracks. Uncover the
  lenses and start a new run.
- **camera_oak_plugin fails to start with “symbol lookup error: … undefined symbol: …”** — a
  ROS 2 setup sourced in that terminal puts a DepthAI installed with ROS on `LD_LIBRARY_PATH`,
  ahead of the one the plugin was built with. Start the camera plugin in a terminal without ROS
  sourced.
