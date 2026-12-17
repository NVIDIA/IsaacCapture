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
| PC | Ubuntu 22.04 or 24.04; NVIDIA GPU with HEVC NVDEC, NVENC and CUDA IPC, a matching driver and the CUDA 12 toolkit with `nvcc`; CMake and a C++17 compiler; `uv` (the project pins Python 3.12); Node and npm; `ffmpeg`; Git LFS; `chrony` (the launcher may install it, with sudo). Details: [`camera_streamer/README.md`](../camera_streamer/README.md#environment). |
| Orin | The JetPack/L4T release your camera vendor package supports, the SIPL camera drivers installed, SSH key login, and passwordless `sudo` (the deploy stops `nvargus-daemon` with `sudo -n`, and time sync's `configure-remote` needs it too). |
| Binaries | A `livekit-server` binary from the LiveKit project (the launcher starts it with `--dev`), and the camera bridge you build in step 2 (needs CMake 3.24 or newer and `nlohmann_json`). |
| Tracking | The real rig always runs real tracking, so it needs the headset, the gloves for a glove station and a running CloudXR service; see [Real tracking](#real-tracking-needed-before-the-real-rig). |

The Orin needs three system files: `/usr/lib/nvsipl_drv/libnvuddf_shw5g_cameramodule_library.so`,
`/usr/lib/nvsipl_drv/libnvsipl_qry_vb1940.so` and `/var/nvidia/nvcam/settings/sipl/SHW5G.nito`. With `--with-sipl`,
which the launcher passes for the SIPL backend, `deploy_sender.py` checks them after it has configured, built and
tested the sender, and stops naming the one that is missing. The platform file the sender profile points at
(`sipl.platform_config_json` in [`configs/default-camera-settings.yaml`](configs/default-camera-settings.yaml), by
default `/opt/isaaccapture/camera-platform.json`) must also exist on the Orin; the deploy does not create it, and
[`CAMERA_SETTINGS.md`](CAMERA_SETTINGS.md) says where it comes from.

## 2. Build once on the PC

```bash
uv sync --extra dev                                   # Python environment, from this directory
(cd frontend && npm install && npm run build)         # the launcher refuses to start without frontend/dist
cmake -S ../camera_livekit_bridge -B ../camera_livekit_bridge/build \
  && cmake --build ../camera_livekit_bridge/build -j  # the bridge; needs the CUDA toolkit and network at configure time
```

The bridge binary is `camera_livekit_bridge/build/bridge/camera_livekit_bridge`. The camera receiver sets up its own
Python environment and decoder the first time the launcher needs it
(`camera_streamer/camera_receiver/setup.sh`; the first build downloads the NVIDIA Video Codec SDK).

## 3. Try it with no hardware

```bash
uv run python tools/start_system.py --mock pico manus head --open \
  --bridge ../camera_livekit_bridge/build/bridge/camera_livekit_bridge \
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
  --bridge ../camera_livekit_bridge/build/bridge/camera_livekit_bridge \
  --livekit-server /path/to/livekit-server \
  --station-config ~/egocap_station.yaml
```

Drop `EGOCAP_CAPTURE_PLUGINS=manus` for a station without gloves. `--orin` takes `user@IPv4`; a hostname is rejected
because the bridge finds the sender's chrony by address. The launcher deploys and builds the sender on the Orin from
the committed source (the deploy refuses a checkout with uncommitted changes to `argus_sender`) under the release
name `egocap-start`, and the deploy refuses a release directory that already exists. **Run it with `--skip-deploy` the
second time** to reuse that release, or pass a new `--release NAME` to deploy again. It then stops `nvargus-daemon`,
starts each service in order, prints the page address and the recording control token (and opens the page with
`--open`), and sets up time sync. By default the page is at `http://127.0.0.1:8010/`. `--seconds` (default one hour)
limits how long the sender runs; when it ends, the whole stack stops.

Open the page, enter an operator name, and paste the control token; both are required before a recording command is
accepted. The sender's settings (60 fps and 4 Mbit/s HEVC by default) are in
[`configs/default-camera-settings.yaml`](configs/default-camera-settings.yaml);
[`CAMERA_SETTINGS.md`](CAMERA_SETTINGS.md) lists every key. **Not verified on hardware.**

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
| Change camera, rate or bitrate settings; install the SIPL platform file | [`CAMERA_SETTINGS.md`](CAMERA_SETTINGS.md) |
| Calibrate the station, rectify, measure camera latency | [`CALIBRATION_TOOLS.md`](CALIBRATION_TOOLS.md) |
| Run the sender, receiver or bridge on their own | [`camera_streamer/README.md`](../camera_streamer/README.md), [`camera_livekit_bridge/README.md`](../camera_livekit_bridge/README.md) |
| Preview or record LiveKit cameras without the launcher | [`LIVEKIT_PREVIEW.md`](LIVEKIT_PREVIEW.md) |
| Configure the backend and station file | [`backend/README.md`](backend/README.md) |
| Time sync | [`src/core/timesync/README.md`](../../src/core/timesync/README.md) |
