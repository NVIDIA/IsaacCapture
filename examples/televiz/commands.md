<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Televiz commands

One command runs the example. `CONFIG` is a YAML path, such as
`examples/televiz/configs/stabilized/synthetic.yaml`:

```bash
python -m isaaccapture_examples.televiz CONFIG [OPTIONS]
```

| Option | Effect |
| --- | --- |
| `--mode xr\|window\|none` | Where the view goes; see [Display modes](#display-modes). |
| `--check` | Check the config and print [which view would run and why](README.md#which-view-a-config-runs). For the stabilized view, also check that cuVSLAM is installed. Opens no camera and no headset. |
| `--stats S` | Print each stage's rate and latency every `S` seconds ([Statistics](stabilized_view.md#statistics)). |
| `--max-runtime S` | Stop after `S` seconds. |
| `--xr-wait S` | Give up after `S` seconds without a headset. The default waits. |
| `--accept-eula` | Accept the CloudXR EULA without the prompt (first launch only). |
| `--no-launch-cloudxr-runtime` | Use the OpenXR runtime already configured in the process. |
| `--verbose` | Debug logging. |

`--help` lists the rest, and `Ctrl+C` stops the run. The example's script,
`examples/televiz/televiz.sh`, sets the example up and manages the robot's sender:

| Command | Purpose |
| --- | --- |
| `televiz.sh setup [FLAGS]` | Build the example's environment; see [Install](https://nvidia.github.io/IsaacCapture/main/references/televiz/setup.html#televiz-setup). |
| `televiz.sh loopback CONFIG` | Run a local sender and receiver to test RTP. Requires `setup --with-rtp`. |
| `televiz.sh deploy CONFIG [DEPLOY_FLAGS]` | Install the sender on a remote Jetson and start its service; see [Split mode](https://nvidia.github.io/IsaacCapture/main/references/camera_streaming.html#split-mode). |
| `televiz.sh service-status` / `service-logs` / `service-restart` | Inspect, follow or restart the remote sender. |

## Setup flags

By default `setup` installs support for USB / UVC cameras and the OAK-D. Split mode, Jetson
Argus and the ZED are opt-in:

| Flag | Effect |
| --- | --- |
| `--build-from-source` | Without `--wheel`: build `isaaccapture` from this checkout without asking. That build has no CloudXR runtime, so the headset view cannot start with it. |
| `--wheel PATH` | Install an `isaaccapture` wheel you built; its `cp` tag must match `--python`. |
| `--python VERSION` | Python of the environment that setup creates (default 3.12). |
| `--venv PATH` | Use an environment of your own; see [Using your own virtual environment](https://nvidia.github.io/IsaacCapture/main/references/televiz/setup.html#televiz-setup-own-environment). |
| `--jetson` | Find the CUDA libraries of a Jetson. |
| `--with-zed` | Install the ZED SDK's Python API (`--zed-sdk PATH` for an SDK outside `/usr/local/zed`). |
| `--with-argus` | Build the Jetson Argus source (`type: argus`). |
| `--with-rtp` | Install what split mode and `loopback` need: GStreamer, PyGObject and the native codec. On a Jetson the codec cannot be built: setup says so and goes on, and the sender uses GStreamer's encoder. |
| `--sender-only` | The robot-side install: the sender alone, without `isaaccapture` and `televiz`. |
| `--no-v4l2`, `--no-oakd` | Leave out USB / UVC or OAK-D support. |

## Display modes

`display.mode` in the config, or `--mode` on the command line, selects where the view goes:

| Mode | Behavior |
| --- | --- |
| `xr` | The default. The view is shown in the headset through the active OpenXR runtime; a stereo camera shows each eye its own image. |
| `window` | A desktop window, with no headset or runtime. The stabilized view is seen from outside, with a marker where the headset would be: left-drag orbits, right-drag pans, scroll zooms, `R` resets. In the fixed view a stereo camera shows its left eye. |
| `none` | No display: the camera and the tracker run and print their rates. Stabilized view only. |

The fixed view takes `--mode xr` or `window`. `--mode none` and `--stats` belong to the
stabilized view.

## CloudXR runtime flags and settings

In XR mode the example attaches to the running CloudXR runtime, or starts one if none is
serving. Useful flags:

- `--cloudxr-device-profile PROFILE` — `NV_DEVICE_PROFILE` (default `Quest3`).
- `--no-host-client` — do not serve CloudXR.js at `https://<host>:48322/client/`.

When the example starts the runtime it prints the `/client/` URL: open it on the headset,
accept the self-signed certificate, and click **CONNECT**. To inspect or stop a running
service:

```bash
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
