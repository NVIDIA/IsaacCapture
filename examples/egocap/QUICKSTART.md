<!--
SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

SPDX-License-Identifier: Apache-2.0
-->

# Ego Capture quick start

The shortest route from a clean checkout to a recorded take. It names the steps in order and says where each is
documented; [`README.md`](README.md) is the reference. Commands run from this directory (`examples/egocap/`) unless
stated. Steps marked **not verified on hardware** are written from the code and have not been run on a rig.

## What runs where

```text
Jetson Orin (SENSING cameras)          PC
 camera_streamer/argus_sender  ──TCP──▶ camera_receiver ──▶ camera_livekit_bridge ──▶ LiveKit server
                                        CaptureServer (tracking) ──▶ backend ──▶ web page + recorder
```

`tools/start_system.py` starts everything on the PC, deploys and starts the sender on the Orin, sets up time sync,
and stops it all on Ctrl-C. You normally run only that one command.

## 1. Prerequisites

| Where | Needs |
| --- | --- |
| PC | Ubuntu 22.04 or 24.04; NVIDIA GPU with HEVC NVDEC, NVENC and CUDA IPC, a matching driver and the CUDA 12 toolkit with `nvcc`; CMake and a C++17 compiler; `uv` (the project pins Python 3.12); Node and npm; `ffmpeg`; Git LFS; `chrony` (the launcher may install it, with sudo). Details: [`integrations/camera_streamer/README.md`](../integrations/camera_streamer/README.md#environment). |
| Orin | An AGX Orin whose camera driver works, shown first with the vendor's own sample; SSH key login; and passwordless `sudo` (the deploy stops `nvargus-daemon` with `sudo -n` under SIPL, and time sync's `configure-remote` needs it too). The JetPack release and drivers depend on the capture backend, below. |
| Binaries | A `livekit-server` binary from the LiveKit project (the launcher starts it with `--dev`), and the camera bridge you build in step 2 (needs CMake 3.24 or newer and `nlohmann_json`). |
| Tracking | The real rig always runs real tracking, so it needs the headset, the gloves for a glove station and a running CloudXR service; see [Real tracking](#real-tracking-needed-before-the-real-rig). |

### The rig

A full station (the head and both wrist cameras, tracking and calibration) is:

| Part | What |
| --- | --- |
| Cameras | One SHW5G head camera and two SHF3L wrist cameras, on the Orin's GMSL inputs |
| Orin | AGX Orin with the SG8A-AGON-G2Y-A1 camera board |
| Tracking | PICO headset and controllers; Manus gloves with a licence for a glove station |
| Mounts | PICO head-camera mount, controller-glove mounts, wrist-camera holders |
| Calibration | A printed ChArUco board |

A station that has only the head camera can run the default profile below; the tests that need the wrist cameras need
the full rig.

### Capture backend: Argus or SIPL

The sender captures through one of two backends, and an Orin supports the one its software provides:

| | Argus | SIPL |
| --- | --- | --- |
| JetPack (tested) | 6.2; Argus runs on 6.x and 7.x | 7.2.1 (L4T R39.2.1); SIPL needs 7.2 or later, with the camera vendor's SIPL drivers for the release |
| On the Orin | The Jetson Multimedia API | The Jetson Multimedia API (every sender build needs it), the SIPL API (`/usr/src/jetson_sipl_api`), the vendor's SIPL drivers and the three system files below |
| `nvargus-daemon` | Must be stopped: the sender is built single-process (`-DDISABLE_MULTIPROCESS=ON`) and owns the cameras itself, so stop it yourself with `deploy_sender.py user@IPv4 stop-daemon` before `--list-modes` and before the launcher starts the sender | Stopped by the launcher before the sender starts, and not restarted |
| Sender profile | `capture_backend: argus` | `capture_backend: sipl` |

A station can use either where its Orin supports it; if only one can be tested, test Argus first, which is the simpler
to set up. `deploy_sender.py` is the launcher's deploy tool; from this directory, with the Orin as `user@IPv4`, these
two read the Orin and change nothing:

```bash
python3 ../integrations/camera_streamer/argus_sender/deploy/deploy_sender.py user@192.0.2.10 check      # SIPL API: present or missing
python3 ../integrations/camera_streamer/argus_sender/deploy/deploy_sender.py user@192.0.2.10 discover   # SIPL platform and tuning files
```

`check` prints `present: /usr/src/jetson_sipl_api` or `missing: /usr/src/jetson_sipl_api` under *SIPL and multimedia
packages*. With it missing, use Argus.

### SIPL system files

A SIPL Orin needs three system files: `/usr/lib/nvsipl_drv/libnvuddf_shw5g_cameramodule_library.so`,
`/usr/lib/nvsipl_drv/libnvsipl_qry_vb1940.so` and `/var/nvidia/nvcam/settings/sipl/SHW5G.nito`. With `--with-sipl`,
which the launcher passes for the SIPL backend, `deploy_sender.py` checks them after it has configured, built and
tested the sender, and stops naming the one that is missing. It also requires `nvsipl_query` on the Orin to accept the shipped
`SHW5G_2` platform file. That file, `src/configs/shw5g_csi_cd.json` (`sipl.platform_config_json` in
[`configs/default-camera-settings.yaml`](configs/default-camera-settings.yaml)), ships with the release and is
resolved from the release directory, so there is nothing to place on the Orin for the default profile.

## 2. Build once on the PC

```bash
uv sync --extra dev                                   # Python environment, from this directory
(cd frontend && npm install && npm run build)         # the launcher refuses to start without frontend/dist
cmake -S ../integrations/camera_livekit_bridge -B ../integrations/camera_livekit_bridge/build \
  && cmake --build ../integrations/camera_livekit_bridge/build -j  # the bridge; needs the CUDA toolkit and network at configure time
```

On Ubuntu 22.04 add `-DLIVEKIT_SDK_UBUNTU=22.04` to the configure command: the default is the LiveKit SDK build for
24.04, which needs a newer glibc.

The bridge binary is `integrations/camera_livekit_bridge/build/bridge/camera_livekit_bridge`. The camera receiver sets up its own
Python environment and decoder the first time the launcher needs it
(`integrations/camera_streamer/camera_receiver/setup.sh`; the first build downloads the NVIDIA Video Codec SDK).

## 3. Try it with no hardware

```bash
uv run python tools/start_system.py --mock pico manus head --open \
  --bridge ../integrations/camera_livekit_bridge/build/bridge/camera_livekit_bridge \
  --livekit-server /path/to/livekit-server
```

Mock is strictly opt-in and per device; whatever is not named stays real. `pico` is a synthetic headset and
controllers, `manus` synthetic gloves, and every camera id of the sender profile (`head` in the default profile) is a
steady grey video with a "mock frame N" counter from a local mock sender that stands in for the Orin. The video goes
through the same receiver, bridge and page. Cameras are all mock or all real, so name every camera of the profile or
none; `--orin` and `--detect` are refused with mock cameras. The mock sender needs `ffmpeg` built with `libx265` and
`drawtext`. Without camera ids the launcher keeps the real camera chain, and without `--bridge` and `--livekit-server`
starts only CaptureServer and the backend; for that three-terminal route see
[Quickstart](README.md#quickstart-mock-data-no-hardware) in the README.

## 4. Start the real rig

### Real tracking: needed before the real rig

`--mock` is opt-in, so the real-rig command, which omits it, always runs real capture. That needs the
IsaacCapture Python package installed from this checkout, the tracking hardware
(headset, and gloves for a glove station) and the CloudXR service running before the backend starts; see
[`capture_server/README.md`](capture_server/README.md#setup-real) for the exact commands and validated versions. A
station with gloves also needs `EGOCAP_CAPTURE_PLUGINS=manus` set for the launcher; the station file only lists the
glove.

### The sender profile

The launcher uploads one sender profile to the Orin. Pick the one that matches the backend and the cameras:

- **SIPL, one SHW5G head camera on the tested wiring:** nothing to do. [`configs/default-camera-settings.yaml`](configs/default-camera-settings.yaml)
  is the launcher's default.
- **SIPL, head and two wrist cameras, or another platform:** copy
  [`configs/three-camera-settings.example.yaml`](configs/three-camera-settings.example.yaml) outside the repository and
  replace every `PLACEHOLDER_...`; each comment says where the value comes from, and `discover` lists the platform files.
- **Argus:** copy [`configs/three-camera-settings.argus.example.yaml`](configs/three-camera-settings.argus.example.yaml) the
  same way. For a head-only station, first delete the `left_wrist` and `right_wrist` stream entries (the template needs
  three camera devices, a leftover wrist placeholder is refused, and the sender rejects one Argus device on two streams);
  a one-stream profile is the head camera. Each camera's `device` and `mode` come from a built release on the Orin, and `output.width` and
  `output.height` must be that sensor mode's own size:

  ```bash
  python3 ../integrations/camera_streamer/argus_sender/deploy/deploy_sender.py user@192.0.2.10 stop-daemon
  python3 ../integrations/camera_streamer/argus_sender/deploy/deploy_sender.py user@192.0.2.10 deploy --name modes
  ssh user@192.0.2.10 '~/camera-streamer/releases/modes/build/argus_sender --list-modes'
  ```

Pass a copy with `--sender-config` in the command below. The launcher refuses a profile that still holds a placeholder
and names it. [`CAMERA_SETTINGS.md`](CAMERA_SETTINGS.md#which-example-a-station-uses) compares the two backends and
describes every key.

### The station file and the command

The SENSING cameras come from the Orin through LiveKit and the station file lists no `video_sources`: copy
[`recording/egocap/stations/ego_stations.bridged.example.yaml`](recording/egocap/stations/ego_stations.bridged.example.yaml)
outside the repository and edit the copy.

```bash
cp recording/egocap/stations/ego_stations.bridged.example.yaml ~/egocap_station.yaml
```

In the copy, set the station label, task text and `recording.data_dir`; change `alignment.index_source` if you change
the sender profile's stream ids (it is `head` by default); and uncomment `alignment.tracking_latency_s` and give each
tracking source its measured delay. Without `tracking_latency_s` takes are recorded but none is time-aligned, and the
backend warns that alignment is "Not needed". See [`CALIBRATION_TOOLS.md`](CALIBRATION_TOOLS.md) for the camera
latency tool. One command then deploys the sender to the Orin and runs everything:

```bash
EGOCAP_CAPTURE_PLUGINS=manus \
uv run python tools/start_system.py --orin user@192.0.2.10 --open \
  --bridge ../integrations/camera_livekit_bridge/build/bridge/camera_livekit_bridge \
  --livekit-server /path/to/livekit-server \
  --station-config ~/egocap_station.yaml    # add --sender-config YOUR_PROFILE for any profile but the default
```

Drop `EGOCAP_CAPTURE_PLUGINS=manus` for a station without gloves. `--orin` takes `user@IPv4`; a hostname is rejected
because the bridge finds the sender's chrony by address. The launcher first stops any earlier sender and, under SIPL, `nvargus-daemon` (under Argus you stop it first, as above), then
deploys and builds the sender on the Orin from the committed source (the deploy refuses a checkout with uncommitted
changes to `argus_sender`) under the release name `egocap-start`; the launcher deploys with `--replace`, so a rerun stops the sender and
replaces the existing release before rebuilding it (a direct `deploy_sender.py ... deploy` refuses an existing release
without `--replace`), and a failed deploy leaves the daemon stopped until `reset` or a reboot. **Run it with
`--skip-deploy`** to reuse the release without rebuilding; a new `--release NAME` is not needed to deploy again. It then
starts each service in order, prints the page address and the recording control token (and opens the page with
`--open`), and sets up time sync. By default the page is at `http://127.0.0.1:8010/`. `--seconds` (default one hour)
limits how long the sender runs; when it ends, the whole stack stops.

Open the page, enter an operator name, and paste the control token; both are required before a recording command is
accepted. The sender's settings (60 fps and 4 Mbit/s HEVC by default) are in
[`configs/default-camera-settings.yaml`](configs/default-camera-settings.yaml);
[`CAMERA_SETTINGS.md`](CAMERA_SETTINGS.md) lists every key. **Not verified on hardware.**

### First start: tell the cameras apart, then calibrate

At a station's first start no role is assigned, so each stream is published as received; the one exception is a
profile with a single stream, which is the head camera. Open Settings, Station on the page and
assign the head and wrist cameras to their roles, by port label or by identifying one camera at a time; the launcher
reads that assignment at every start, and takes no role from a stream's id or its place in the profile
([Which camera is which](CAMERA_SETTINGS.md#which-camera-is-which)). The camera tiles should then show live video and the
Devices checklist should list each camera.

The bridge keeps the roles it started with, so once you assign them the page holds recording until the capture stack
is started again. Stop the launcher with Ctrl-C and run the same command with `--skip-deploy` to load the saved roles,
then calibrate and record. Camera calibration (ChArUco intrinsics and extrinsics) and the glove offset tools are in [`CALIBRATION_TOOLS.md`](CALIBRATION_TOOLS.md).

A launcher that exits at once names what it refused (a placeholder, a port already taken, a missing binary), and
`launcher.log` in its run directory holds everything it and its helpers printed.

## 5. Record and find the take

Recording is controlled from the page (see [`frontend/README.md`](frontend/README.md) for the controls). A kept take is
written under `recording.data_dir` from the station file (`~/egocap_data/recordings` in the template); the on-disk
layout is in [`recording/recording_service/README.md`](recording/recording_service/README.md). Time alignment of a
kept take needs cameras published through LiveKit with a sensor capture time; the mock cameras do not have one, so
mock takes are kept but not aligned.

To check a take, set `EGOCAP_RECORDINGS_ENABLED=1` for the backend to browse recordings from the page
([`recordings_frontend/README.md`](recordings_frontend/README.md)). The session's `errors.jsonl` and version record are
described in [`recording/README.md`](recording/README.md); [`UPLOAD.md`](UPLOAD.md) covers uploading finished
recordings.

## 6. Stop, and where to go next

Ctrl-C stops everything, last started first. If a camera is stuck, `deploy_sender.py user@orin reset` restarts
`nvargus-daemon` (it needs passwordless `sudo` there).

| To | Read |
| --- | --- |
| Understand the design | [`DESIGN.md`](DESIGN.md) |
| Change camera, rate or bitrate settings | [`CAMERA_SETTINGS.md`](CAMERA_SETTINGS.md) |
| Calibrate the station, rectify, measure camera latency | [`CALIBRATION_TOOLS.md`](CALIBRATION_TOOLS.md) |
| Run the sender, receiver or bridge on their own | [`integrations/camera_streamer/README.md`](../integrations/camera_streamer/README.md), [`integrations/camera_livekit_bridge/README.md`](../integrations/camera_livekit_bridge/README.md) |
| Preview or record LiveKit cameras without the launcher | [`LIVEKIT_PREVIEW.md`](LIVEKIT_PREVIEW.md) |
| Configure the backend and station file | [`backend/README.md`](backend/README.md) |
| Time sync | [`src/core/timesync/README.md`](../../src/core/timesync/README.md) |
