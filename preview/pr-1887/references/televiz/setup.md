<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

<a id="setup"></a>

# Setup

One environment runs both views of [Televiz](../televiz.md). The base install runs
the [fixed view](fixed_view.md); the [stabilized view](stabilized_view.md) adds cuVSLAM.

<a id="requirements"></a>

## Requirements

- Ubuntu 22.04 or 24.04 on x86_64 with an NVIDIA GPU and the CUDA Toolkit 12 or 13; see the
  [system requirements](../requirements.md).
- Or a Jetson; see [On a Jetson](#televiz-jetson):
  - **Orin:** [JetPack 6.2.x](https://developer.nvidia.com/embedded/jetpack-sdk-62) or
    [7.2.1](https://docs.nvidia.com/jetson/agx-orin-devkit/user-guide/latest/setup_jetpack.html).
    cuVSLAM’s release has files for an Orin with JetPack 6 only; with JetPack 7 the stabilized
    view needs a cuVSLAM you build ([how](#televiz-cuvslam-from-source)).
  - **Thor:** [JetPack 7.x](https://developer.nvidia.com/embedded/jetpack)
  - A camera’s own SDK can narrow this: check which JetPack releases the vendor’s SDK
    supports for your camera.
- **CUDA development components:** the runtime, NVRTC and the headers of your toolkit. On a
  Jetson see [Jetson CUDA prerequisites](#camera-streaming-jetson-cuda).
- Where setup builds Isaac Capture from this checkout: about 3 GB of free disk, git, a C++
  compiler, CMake 3.24 or newer (the `cmake` of Ubuntu 22.04 is too old) and the
  prerequisites of [Build from Source](../../development/build_from_source/index.md). Setup offers to install what
  is missing.
- **Camera — optional:** the first run draws one. See [Cameras](#televiz-cameras).
- **Headset — optional:** an XR headset as the CloudXR client; see [5. Connect an XR headset](../../teleop/quick_start.md#connect-xr-headset),
  the [first-launch requirements](../../teleop/quick_start.md#run-cloudxr-server) and the
  [firewall configuration](../../teleop/quick_start.md#whitelist-firewall-ports). `--mode window` shows the view
  in a desktop window instead. XR controllers adjust the view.

<a id="televiz-setup"></a>

<a id="install"></a>

## Install

Run every command from the repository root. The base install is all the fixed view needs;
[Add the stabilized view](#add-the-stabilized-view) comes after it.

<a id="base-install-the-fixed-view"></a>

### Base install: the fixed view

1. **Isaac Capture.** Build it from source if you have not already, for Python 3.12
   ([Build from Source](../../development/build_from_source/index.md) lists the prerequisites):
   ```bash
   cmake -B build -DISAAC_TELEOP_PYTHON_VERSION=3.12
   cmake --build build --parallel && cmake --install build
   ```
2. **The example.** One script builds its environment, in `examples/televiz/cameras/.venv`,
   with the wheel from step 0; `--python` is the Python that wheel was built for. Activate
   the environment in every terminal you run from:
   ```bash
   examples/televiz/televiz.sh setup --python 3.12 --wheel install/wheels/isaaccapture-*-cp312-*.whl
   source examples/televiz/cameras/.venv/bin/activate
   ```
3. **Check the install.** The check needs no camera and no headset, and ends with
   `check ok`:
   ```bash
   python -m isaaccapture_examples.televiz examples/televiz/configs/fixed/replay.yaml --mode window --check
   ```

   Then do the [first run](fixed_view.md#recorded-camera-streaming) of the fixed view.
4. **Your camera.** [Cameras](#cameras) lists what each camera needs and which view shows it.

<a id="televiz-setup-stabilized"></a>

<a id="televiz-cuvslam"></a>

<a id="add-the-stabilized-view"></a>

### Add the stabilized view

The stabilized view tracks the camera with cuVSLAM, which has its own license: read the terms
below before you accept them. With the environment of the base install active:

```bash
python -m isaaccapture_examples.televiz.fetch_cuvslam --accept-license
# Check: needs no camera and no headset, and ends with "check ok"
python -m isaaccapture_examples.televiz examples/televiz/configs/stabilized/synthetic.yaml --mode none --check
```

Then do the [first run](stabilized_view.md#televiz-first-run) of the stabilized view.

The first command installs cuVSLAM
[17.0.1](https://github.com/nvidia-isaac/cuVSLAM/releases/tag/v17.0.1): its wheel where the
release has one for your Python and system (today Python 3.12 on Ubuntu 24.04, x86_64 or a
Jetson Thor), and otherwise a build from its C++ SDK and source. Downloads are kept in
`~/cuvslam` (`--prefix` names another directory), and `--build` builds where there is a
wheel too.

cuVSLAM is not part of Isaac Capture and is not distributed with it. It is licensed under the
[NVIDIA Community License](https://github.com/nvidia-isaac/cuVSLAM/blob/v17.0.1/LICENSE),
dated February 25, 2026, which includes a restriction to NVIDIA Platforms; `--accept-license`
accepts it. The ZED SDK, for a ZED camera, also keeps its own license. The Apache-2.0 license
of Isaac Capture applies to neither.

### Notice on software this example downloads

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with
external materials. Those retrieved materials are not distributed with this software and are
governed solely by separate terms, conditions and licenses. You are solely responsible for
finding, reviewing and complying with all applicable terms, conditions, and licenses, and for
verifying the security, integrity and suitability of any retrieved materials for your
specific use case. This software is provided “AS IS”, without warranty of any kind. The
author makes no representations or warranties regarding any retrieved materials, and assumes
no liability for any losses, damages, liabilities or legal consequences from your use or
inability to use this software or any retrieved materials. Use this software and the
retrieved materials at your own risk.

<a id="televiz-cuvslam-from-source"></a>

### If the release has no files for your CUDA version and system

Build cuVSLAM `v17.0.1` with [its own instructions](https://github.com/nvidia-isaac/cuVSLAM/tree/v17.0.1#building-from-source), then install
its Python package into the Televiz environment in place of `fetch_cuvslam`:

```bash
# with the Televiz environment active; <src> is your cuVSLAM checkout, <build> its build directory
CUVSLAM_BUILD_DIR=<build> uv pip install --reinstall-package cuvslam <src>/python/
```

<a id="televiz-jetson"></a>

<a id="on-a-jetson"></a>

### On a Jetson

The steps are the same on an Orin with JetPack 6 and a Thor with JetPack 7, with `--jetson`
added ([Jetson CUDA prerequisites](#camera-streaming-jetson-cuda)):

```bash
examples/televiz/televiz.sh setup --jetson --python 3.12 --wheel install/wheels/isaaccapture-*-cp312-*.whl
source examples/televiz/cameras/.venv/bin/activate
# For the stabilized view only
python -m isaaccapture_examples.televiz.fetch_cuvslam --accept-license
```

- `fetch_cuvslam` installs cuVSLAM’s wheel on a Thor and builds its Python package on an
  Orin, in about a minute. `--target orin` or `--target thor` names the board where
  `/proc/device-tree/model` does not.
- **An Orin with JetPack 7** has no cuVSLAM files in the release. Build cuVSLAM yourself
  ([how](#televiz-cuvslam-from-source)), or skip that
  command and the stabilized view’s first run and start with [First run: a recording, no camera](fixed_view.md#recorded-camera-streaming).
- **In a headset on an Orin**, set the built-in compositor first: `render.composition:
  builtin` in a stabilized-view config, `compositor: builtin` on every camera of a camera list.
  [configs/fixed/synthetic_orin.yaml](https://github.com/NVIDIA/IsaacCapture/blob/main/examples/televiz/configs/fixed/synthetic_orin.yaml) and
  [configs/stabilized/synthetic_orin.yaml](https://github.com/NVIDIA/IsaacCapture/blob/main/examples/televiz/configs/stabilized/synthetic_orin.yaml) have it. No other shipped config sets
  it, and without it the example refuses the headset run and `--check`
  (to check a shipped config as it is, add `--mode window` for a fixed-view config and
  `--mode none` for a stabilized one). In the CloudXR web client select
  **H.264** as **Video Codec**, or **H.265** if the client then says Running and shows no
  image.

<a id="televiz-cameras-setup"></a>

### All setup flags

By default `setup` installs support for USB / UVC cameras and the OAK-D. Split mode, Jetson
Argus and the ZED are opt-in:

| Flag                     | Effect                                                                                                                                                                                                     |
|--------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--build-from-source`    | Without `--wheel`: build `isaaccapture` from this checkout without asking. That<br/>build has no CloudXR runtime, so the headset view cannot start with it.                                                |
| `--wheel PATH`           | Install an `isaaccapture` wheel you built; its `cp` tag must match `--python`.                                                                                                                             |
| `--python VERSION`       | Python of the environment that setup creates (default 3.12).                                                                                                                                               |
| `--venv PATH`            | Use an environment of your own; see *Using your own virtual environment* below.                                                                                                                            |
| `--jetson`               | Find the CUDA libraries of a Jetson.                                                                                                                                                                       |
| `--with-zed`             | Install the ZED SDK’s Python API (`--zed-sdk PATH` for an SDK outside<br/>`/usr/local/zed`).                                                                                                               |
| `--with-argus`           | Build the Jetson Argus source (`type: argus`).                                                                                                                                                             |
| `--with-rtp`             | Install what split mode and `loopback` need: GStreamer, PyGObject and the native<br/>codec. On a Jetson the codec cannot be built: setup says so and goes on, and the<br/>sender uses GStreamer’s encoder. |
| `--sender-only`          | The robot-side install: the sender alone, without `isaaccapture` and `televiz`.                                                                                                                            |
| `--no-v4l2`, `--no-oakd` | Leave out USB / UVC or OAK-D support.                                                                                                                                                                      |

<a id="camera-streaming-external-venv"></a>

<a id="televiz-setup-own-environment"></a>

### Using your own virtual environment

To reuse a Python 3.12 environment, pass it to setup, which installs there and links
`examples/televiz/cameras/.venv` to it:

```bash
examples/televiz/televiz.sh setup --venv /absolute/path/to/venv
```

### Without the setup script

In the environment of a [source build](../../development/build_from_source/index.md) (built
with `BUILD_VIZ: ON`, wheel installed), install the camera package first, then the example.
`--no-sources` keeps the installed wheel ([why](../../development/build_from_source/index.md#build-from-source-editable-examples)):

```bash
uv pip install -e "./examples/televiz/cameras[oakd]" --no-sources
uv pip install -e ./examples/televiz --no-sources
```

On a machine with the CUDA 13 Toolkit, swap CuPy afterwards, and again after every
reinstall:

```bash
uv pip uninstall cupy-cuda12x
uv pip install --reinstall-package cupy-cuda13x cupy-cuda13x
```

<a id="camera-streaming-jetson-cuda"></a>

<a id="jetson-cuda-prerequisites"></a>

### Jetson CUDA prerequisites

CuPy compiles its GPU kernels at run time with NVRTC and the CUDA headers. **Skip this if they
are installed.** On JetPack 7.2.1 the [JetPack CUDA development package](https://docs.nvidia.com/jetson/agx-thor-devkit/user-guide/latest/setup_jetpack.html#install-specific-jetpack-components)
provides them:

```bash
sudo apt update
sudo apt install nvidia-cuda-dev
```

Use the CUDA toolkit that matches your JetPack; `--jetson` finds its libraries.

<a id="televiz-cameras"></a>

<a id="camera-streaming-sources"></a>

<a id="cameras"></a>

## Cameras

Attach the camera to the machine that runs the example. The stabilized view needs both eyes of
one capture and a stereo calibration, so it takes fewer cameras than the fixed view:

| Camera                                              | `type`                               | Extra setup                                                     | Fixed view     | Stabilized view                                                                                                                                         |
|-----------------------------------------------------|--------------------------------------|-----------------------------------------------------------------|----------------|---------------------------------------------------------------------------------------------------------------------------------------------------------|
| ZED 2 / Mini / X One                                | `zed`                                | [ZED](#zed)                                                     | Yes            | Yes, except the X One: it gives one image                                                                                                               |
| OAK-D                                               | `oakd`                               | [OAK-D](#oak-d)                                                 | Yes            | Yes                                                                                                                                                     |
| USB / UVC camera, such as a RealSense’s colour node | `v4l2`                               | [USB / UVC cameras](#usb-uvc-cameras)                           | Yes            | No: it gives one image                                                                                                                                  |
| Jetson Argus / GMSL                                 | `argus`                              | [Jetson Argus / GMSL cameras](#jetson-argus-gmsl-cameras)       | Yes            | Not supported yet                                                                                                                                       |
| Video file                                          | `video`                              | None                                                            | Yes, any video | A side-by-side stereo recording with its calibration file<br/>([Your own recording](stabilized_view.md#televiz-own-recording)) |
| Drawn test source                                   | `synthetic`                          | None                                                            | Yes            | Yes: the first run                                                                                                                                      |
| Camera streamed from a robot                        | The camera’s own, with `source: rtp` | [Camera Streaming](../camera_streaming.md) | Yes            | Not supported yet                                                                                                                                       |

Where a camera needs a setup flag, rerun setup with the flags of your first run and that
flag. Keep `--python` and `--wheel`: without `--wheel` setup looks for a release of
Isaac Capture, and offers to build it from this checkout when there is none.

<a id="zed"></a>

### ZED

Install the ZED SDK, then rerun setup with `--with-zed` (and `--zed-sdk PATH` for an SDK
outside `/usr/local/zed`). The ZED SDK has its own license. It also gives the stabilized
view the calibration and the IMU.

<a id="camera-streaming-oakd-usb"></a>

<a id="oak-d"></a>

### OAK-D

An OAK-D needs the Luxonis udev rule; without it `depthai` reports `Insufficient
permissions to communicate with X_LINK_UNBOOTED device`. Setup offers to install it. By hand:

```bash
echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' | sudo tee /etc/udev/rules.d/80-movidius.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```

Then unplug and reconnect the camera, on a USB 3 port.

<a id="usb-uvc-cameras"></a>

### USB / UVC cameras

Nothing to install. List what the camera offers, then set the device, resolution and frame
rate in the config to match:

```bash
v4l2-ctl --list-devices
v4l2-ctl --device=/dev/videoN --list-formats-ext   # repeat for each node of the camera
```

<a id="jetson-argus-gmsl-cameras"></a>

### Jetson Argus / GMSL cameras

Argus support captures on the Jetson itself, from Argus EGLStreams, for the lowest
camera-to-display latency. Install it, then confirm the sensor indices before editing the
YAML:

```bash
examples/televiz/televiz.sh setup --jetson --python 3.12 --wheel install/wheels/isaaccapture-*-cp312-*.whl --with-argus
/usr/sbin/nvargus_nvraw --lps
```

[configs/fixed/argus_shw5g.yaml](https://github.com/NVIDIA/IsaacCapture/blob/main/examples/televiz/configs/fixed/argus_shw5g.yaml) is
for a SENSING SHW5G stereo pair on a Jetson AGX Thor: independent Argus sessions for sensors
`0` and `1`, `repeat_capture: true`, `pair_emit_mode: both` and `swap_uv: true`.
Some SENSING driver stacks also need `nvargus-daemon` run with
`enableCamInfiniteTimeout=1`.

<a id="command-overview"></a>

## Command overview

One command runs the example. `CONFIG` is a YAML path, such as
`examples/televiz/configs/stabilized/synthetic.yaml`:

```bash
python -m isaaccapture_examples.televiz CONFIG [OPTIONS]
```

| Option                        | Effect                                                                                                                                  |
|-------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------|
| `--mode xr|window|none`       | Where the view goes; see [Display modes](#televiz-display-modes).                                                                       |
| `--check`                     | Check the config and print what would run; for the stabilized view, also that cuVSLAM<br/>is installed. Opens no camera and no headset. |
| `--stats S`                   | Print each stage’s rate and latency every `S` seconds ([Statistics](stabilized_view.md#televiz-statistics)).   |
| `--max-runtime S`             | Stop after `S` seconds.                                                                                                                 |
| `--xr-wait S`                 | Give up after `S` seconds without a headset. The default waits.                                                                         |
| `--accept-eula`               | Accept the CloudXR EULA without the prompt (first launch only).                                                                         |
| `--no-launch-cloudxr-runtime` | Use the OpenXR runtime already configured in the process.                                                                               |
| `--verbose`                   | Debug logging.                                                                                                                          |

`--help` lists the rest, and `Ctrl+C` stops the run. The example’s script,
`examples/televiz/televiz.sh`, sets the example up and manages the robot’s sender:

| Command                                                          | Purpose                                                                                                                                                               |
|------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `televiz.sh setup [FLAGS]`                                       | Build the example’s environment; see [Install](#televiz-setup).                                                                                                       |
| `televiz.sh loopback CONFIG`                                     | Run a local sender and receiver to test RTP. Requires `setup --with-rtp`.                                                                                             |
| `televiz.sh deploy CONFIG [DEPLOY_FLAGS]`                        | Install the sender on a remote Jetson and start its service; see [Split mode — robot → workstation over RTP](../camera_streaming.md#split-mode). |
| `televiz.sh service-status` / `service-logs` / `service-restart` | Inspect, follow or restart the remote sender.                                                                                                                         |

<a id="televiz-display-modes"></a>

<a id="display-modes"></a>

## Display modes

`display.mode` in the config, or `--mode` on the command line, selects where the view goes:

| Mode     | Behavior                                                                                                                                                                                                                                                         |
|----------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `xr`     | The default. The view is shown in the headset through the active OpenXR runtime; a<br/>stereo camera shows each eye its own image.                                                                                                                               |
| `window` | A desktop window, with no headset or runtime. The stabilized view is seen from outside,<br/>with a marker where the headset would be: left-drag orbits, right-drag pans, scroll<br/>zooms, `R` resets. In the fixed view a stereo camera shows its<br/>left eye. |
| `none`   | No display: the camera and the tracker run and print their rates. Stabilized view only.                                                                                                                                                                          |

`--check` says which view a config runs, and why ([Which view a config runs](../televiz.md#televiz-camera-lists)). The fixed view
takes `--mode xr` or `window`; `--mode none` and `--stats` belong to the stabilized view.

<a id="camera-streaming-web-client"></a>

<a id="connecting-the-headset"></a>

## Connecting the headset

The default [Isaac Teleop Web Client](https://nvidia.github.io/IsaacCapture/client/main/) shows an in-XR control panel with connection information
and controls that are useful during development. To hide this panel for camera viewing, open
**Advanced settings → In-XR comfort** before connecting and set **Control panel when entering XR
(saved per teleop application)** to **Hide control panel**.

This preference is saved for the selected teleop application and takes effect when entering XR.
If already connected, leave and re-enter XR to apply it. Use the small **Show** control to reopen
the panel and **Hide** to dismiss it while the camera stream continues.

Follow the [headset connection steps](../../teleop/quick_start.md#connect-quest-pico) for the server address,
certificate acceptance, and connection.

<a id="camera-cloudxr-runtime"></a>

### CloudXR runtime flags and settings

In XR mode the example attaches to the running CloudXR runtime, or starts one if none is
serving. Useful flags:

- `--accept-eula` — accept the CloudXR EULA non-interactively (first run only).
- `--cloudxr-device-profile PROFILE` — `NV_DEVICE_PROFILE` (default `Quest3`).
- `--no-host-client` — do not serve CloudXR.js at `https://<host>:48322/client/`.

When the example starts the runtime it prints the `/client/` URL: open it on the headset,
accept the self-signed certificate, and click **CONNECT**. To inspect or stop a running
service:

```default
python -m isaaccapture.cloudxr.service status
python -m isaaccapture.cloudxr.service stop
```

Runtime settings are declared in the config under `display.cloudxr`, in both config forms.
List only what you want to change:

```yaml
display:
  cloudxr:
    NV_DEVICE_PROFILE: apple-vision-pro
    NV_ENABLE_POSE_WAIT: null   # null drops a default
```

They reach a runtime that this run starts, and outrank variables exported in the shell. A
runtime that is already serving keeps its own settings, and the launcher lists the ones that
differ; with `--no-launch-cloudxr-runtime` the key is not applied. To confirm what the
runtime resolved, read the settings dump at the top of the newest
`~/.cloudxr/logs/cxr_server.*.log`.

<a id="televiz-troubleshooting"></a>

<a id="camera-streaming-troubleshooting"></a>

<a id="troubleshooting"></a>

## Troubleshooting

- **“No module named ‘isaaccapture_examples’”**, or **“… the camera package, which is not in
  this environment”** — the environment is not active, or the example is not installed in it.
  Activate it, or rerun step 1 of [Install](#televiz-setup).
- **“… needs cuVSLAM, and cuVSLAM is not installed”**, or **“pose.type cuvslam needs the
  cuvslam Python package”** — run `fetch_cuvslam`
  ([Add the stabilized view](#televiz-cuvslam)). If the wheel cannot be installed, rerun that command with `--build`.
- **A source fails asking for CuPy / CUDA**, or **CUDA kernel errors** — check the CUDA
  headers and NVRTC ([Jetson CUDA prerequisites](#camera-streaming-jetson-cuda) on a Jetson), rerun setup, and test
  from `examples/televiz/cameras`; expect `CuPy kernel check passed`:
  ```bash
  .venv/bin/python scripts/check_cuda.py
  ```

<a id="televiz-headset-after-source-build"></a>
- **“The CloudXR service exited during startup”**, and `~/.cloudxr/logs/service.log` ends
  with **“CloudXR SDK missing native/libcloudxr.so”** — setup built Isaac Capture itself, and
  that build has no CloudXR runtime. Do step 0 of [Install](#televiz-setup), then rerun step 1 with
  the flags of your first setup. cuVSLAM stays installed.
- **The run waits for the headset, or the XR session fails to create** — connect a headset as
  in [5. Connect an XR headset](../../teleop/quick_start.md#connect-xr-headset); `--mode window` needs none. The runtime’s logs are in
  `~/.cloudxr/logs/`.
- **On a Jetson Orin: the plane is black, the runtime exits when the headset connects, or
  there is no video** — set `render.composition: builtin` (in a camera list `compositor:
  builtin` under the camera’s `display.placements` entry), and select **H.264** as **Video
  Codec** in the CloudXR web client before you connect. If the client then says Running and
  shows no image, try **H.265** and reconnect. See
  [Jetson Orin, XR](../../development/visualization.md#orin-openxr-composition).
- **“display.mode window needs a desktop session”**, or no window over SSH — `--mode window`
  needs a local display; run on the machine you are sitting at.
- **“camera … delivered nothing within 15 s of starting”** — the camera did not open; its
  own messages are next to the error. Check the cable and the port (USB 3 for an OAK-D), the
  udev rule for an OAK-D, and `setup --with-zed` for a ZED.
