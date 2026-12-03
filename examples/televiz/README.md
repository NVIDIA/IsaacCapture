<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# televiz

A stereo camera view for an XR headset that stays where the camera is
looking. The camera's orientation is tracked with
[cuVSLAM](https://github.com/nvidia-isaac/cuVSLAM), and the picture is shown on
a flat plane that turns with the camera and moves with your head. When a
robot turns its head, the picture moves to where the robot now looks; when
you turn your own head, it stays put.

Use it for a camera on something that moves on its own, such as a robot's
head. For a feed that is simply placed in front of you, see
[camera_viz](../camera_viz).

## Requirements

- Ubuntu 22.04 or 24.04 on x86_64, an NVIDIA GPU and the CUDA Toolkit 12 or 13.
- git, a C++ compiler, CMake and make
  (`sudo apt install git build-essential cmake`).
- A stereo camera from the table under [Cameras](#cameras), or none:
  `synthetic.yaml` draws one.
- For the headset view, an XR headset that connects through CloudXR.

## Setup

Run every command from the repository root.

1. **Isaac Capture.** Build it from source, with the viz module (`BUILD_VIZ`),
   and install its wheel into `.venv`, as
   [Running an example](../README.md#running-an-example) describes. Activate
   that environment in every terminal you install or run from:

   ```bash
   source .venv/bin/activate
   ```

2. **The examples.** The camera is opened by the code of
   [camera_viz](../camera_viz), so install both. The `oakd` extra adds
   depthai, which an OAK-D needs:

   ```bash
   uv pip install -e "./examples/camera_viz[oakd]" --no-sources
   uv pip install -e ./examples/televiz --no-sources
   ```

3. **CuPy for CUDA 13.** Only on a machine with the CUDA 13 Toolkit: the
   steps above install CuPy for CUDA 12, so swap it, and again whenever you
   reinstall the wheel or camera_viz.

   ```bash
   uv pip uninstall cupy-cuda12x
   uv pip install --reinstall-package cupy-cuda13x cupy-cuda13x
   ```

4. **cuVSLAM.** It is not part of Isaac Capture; read [cuVSLAM](#cuvslam)
   first, which says what this command does and under which license.

   ```bash
   python -m isaaccapture_examples.televiz.fetch_cuvslam --accept-license
   ```

5. **Check the install.** This needs no camera and no headset:

   ```bash
   python -m isaaccapture_examples.televiz examples/televiz/configs/synthetic.yaml --mode none --max-runtime 10 --stats 5
   ```

   It prints the rates of a drawn camera and of the tracker, both about 60 Hz.

6. **Your camera.** A ZED needs its SDK's Python API and an OAK-D a udev
   rule: see [Cameras](#cameras).

## Run

```bash
python -m isaaccapture_examples.televiz examples/televiz/configs/synthetic.yaml
```

That is the drawn room. For a camera, name its config instead;
[Cameras](#cameras) lists them.

An image plane appears 2 m in front of you. Turn your head and it stays where
it is; rotate the camera and it turns with the camera. Lean and it follows
you, with no parallax: the view is stabilized in orientation only.

| Mode | What it does |
|---|---|
| headset (the default) | Starts the CloudXR runtime, unless one is already serving, and waits for the headset. The quick start's [headset step](https://nvidia.github.io/IsaacCapture/main/teleop/quick_start.html#connect-xr-headset) says how to connect one. |
| `--mode window` | Shows the plane in a desktop window, from outside, with a floor grid and a marker for the headset. Left-drag orbits, right-drag pans, scroll zooms, and R or the middle button resets. |
| `--mode none` | Runs without a display and prints the camera's and the tracker's rates. |

Other options:

- `--check` resolves the config and prints the pipeline without starting
  anything.
- `--stats S` prints each stage's rate and latency every S seconds.
- `--max-runtime S` stops the run after S seconds.
- `--verbose` turns on debug logging.
- `--xr-wait S` gives up after S seconds without a headset, and
  `--no-launch-cloudxr-runtime` leaves starting the runtime to you; `--help`
  lists the launcher's other options.

A camera that stops delivering ends the run with an error: three seconds
without an image, or fifteen at start.

When the tracker loses tracking, the picture holds its last pose and the log
says so, and again when tracking is back.

## Recenter

Recentering puts the picture back in front of you. Two inputs do it:

- space, in the terminal the app runs in or in the window of `--mode window`;
- a controller button, when the config binds one. Nothing is bound by
  default. `configs/synthetic.yaml` binds the left primary button (X) while
  the left grip is held: copy its `bindings` section into your own config.
  `BindingsConfig` in `pipeline/config.py` names the inputs.

## Cameras

The tracker needs both eyes of one capture and a stereo calibration. Each
camera has a config in `configs/` to start from.

| Camera | Config | Notes |
|---|---|---|
| A ZED stereo camera on USB | `zed.yaml` | Needs the ZED SDK, which also gives the calibration and the IMU. |
| An OAK-D on USB 3 | `oakd.yaml` | A model ending in 97, whose colour camera is frame-synced with the stereo pair. The picture is the colour camera's, mono, at 45 fps. |
| A side-by-side stereo recording | `replay.yaml` | No recording is shipped: name your own, with its calibration file. |
| None: a drawn room | `synthetic.yaml` | Checks the install, the tracker and the display without hardware. |

**OAK-D.** The machine needs the Luxonis udev rule; the Camera Streaming
guide gives it under
[OAK-D USB permissions](https://nvidia.github.io/IsaacCapture/main/references/camera_streaming.html#oak-d-usb-permissions).

**ZED.** Install the ZED SDK on the machine, then its Python API into the
environment. The SDK's `get_python_api.py` downloads the wheel but installs
it with `pip`, which a uv environment lacks, so from a directory outside this
repository:

```bash
uv pip install requests
python /usr/local/zed/get_python_api.py
uv pip install ./pyzed-*.whl
```

The ZED SDK is not part of Isaac Capture either and has its own license; see
[External materials](#external-materials).

**A recording.** One video with the left and the right eye of each capture
side by side, as captured. Set `source.camera.path` to it and
`source.calibration` to its calibration file; a config whose recording is
missing is refused. `configs/calibrations/example_stereo_calib.yaml` shows the
format: `K1`, `D1`, `K2`, `D2`, `R` and `T` in OpenCV's conventions, `T` in
metres, and one eye's `image_width` and `image_height`. Two frame-aligned
recordings, one per eye, become one with
`ffmpeg -i left.mp4 -i right.mp4 -filter_complex hstack sbs.mp4`.
When a looped recording starts over, tracking starts over with it and the
picture returns to where it was at the start.

**The camera entry.** `source.camera` is one entry of camera_viz's `cameras:`
list, passed on as it is, so the keys of its
[Camera Streaming guide](https://nvidia.github.io/IsaacCapture/main/references/camera_streaming.html)
work here. An entry that does not give both eyes of one capture is refused:
a single camera, a camera received over RTP, a single-view recording. View
those with [camera_viz](../camera_viz). One camera is shown at a time.

Every other section of a config refuses a key it does not know. The keys
inside `source.camera` are not checked: camera_viz ignores one it does not
know, so a misspelt key there is not reported.

## cuVSLAM

The command in [Setup](#setup) installs cuVSLAM
[17.0.1](https://github.com/nvidia-isaac/cuVSLAM/releases/tag/v17.0.1).

Where that release has a wheel for your Python and system, the command
downloads the wheel, checks its SHA-256 and installs it. Today that is Python
3.12 on Ubuntu 24.04.

Otherwise it downloads the release's C++ SDK archive and checks its SHA-256,
clones [cuVSLAM](https://github.com/nvidia-isaac/cuVSLAM) at tag `v17.0.1` and
checks the commit, then builds cuVSLAM's Python package against the SDK and
installs it. The build takes about 15 seconds and fetches its build tools,
nanobind and scikit-build-core, at pinned versions from your package index.
`--build` does this where there is a wheel too.

What it downloads is kept in `~/cuvslam` (`--prefix` names another directory,
outside this checkout): the wheel, or the SDK with cuVSLAM's `LICENSE` file
and the clone. It matches the CUDA version of the installed CuPy (`--cuda 12`
or `--cuda 13` overrides that).

cuVSLAM is not part of Isaac Capture and is not distributed with it. It is
licensed under the
[NVIDIA Community License](https://github.com/nvidia-isaac/cuVSLAM/blob/v17.0.1/LICENSE),
dated February 25, 2026, which includes a restriction to NVIDIA Platforms;
`--accept-license` accepts it. This example's Apache-2.0 license does not
apply to cuVSLAM. Read [External materials](#external-materials) before
running the script.

## Configuration

A config has these sections; `pipeline/config.py` documents every key.

| Section | What it sets |
|---|---|
| `display` | `xr`, `window` for a desktop window (with its size and field of view), or `none` for no display. |
| `source` | The camera, its calibration file and the rectification. |
| `pose` | The tracker: odometry only (`vo`) or with loop closure (`slam`). |
| `corrections` | What is done to the tracked pose before it is used. Today: aligning the world's vertical with gravity from the camera's IMU. |
| `render` | The plane's distance, stereo or mono, and who composites it. |
| `viewpoint` | Recenter and lazy-lock behaviour. |
| `bindings` | Which controller button triggers which action. |
| `pipeline` | The statistics interval, a run-time limit and the stop budget. |

A relative path in a config is resolved against the config file's directory.

## External materials

The cuVSLAM script and the ZED SDK's `get_python_api.py` retrieve software
from their own projects. Each keeps its own license; the Apache-2.0 license of
Isaac Capture does not apply to it.

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or
interacts with external materials. Those retrieved materials are not
distributed with this software and are governed solely by separate terms,
conditions and licenses. You are solely responsible for finding, reviewing and
complying with all applicable terms, conditions, and licenses, and for
verifying the security, integrity and suitability of any retrieved materials
for your specific use case. This software is provided "AS IS", without warranty
of any kind. The author makes no representations or warranties regarding any
retrieved materials, and assumes no liability for any losses, damages,
liabilities or legal consequences from your use or inability to use this
software or any retrieved materials. Use this software and the retrieved
materials at your own risk.

## Tests

`tests/python/examples/televiz` runs without a GPU, a camera or a headset.
After a source build:

```bash
ctest --test-dir build -L televiz --output-on-failure
```
