<!--
SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

SPDX-License-Identifier: Apache-2.0
-->

# Ego Capture UI

Ego Capture UI is an IsaacCapture example for recording egocentric camera video and headset/
controller/hand tracking: a headset and OAK-D cameras stream through **CaptureServer** to a
Python **backend**, which previews the feed, records episodes to disk, and serves two small
browser pages — a live capture/recording view (React) and an optional recordings browser
(TypeScript). Camera and tracking timestamps mark each source's own host-sampling step, not a
hardware exposure time, and are not frame-exact synchronized across sensors. Commands below run
from this example's own `egocap/` directory inside an IsaacCapture checkout.

`egocap/` is this example's own Python project (one `pyproject.toml`, one `uv.lock`, one `.venv`)
plus two independent Vite/TypeScript frontends:

- **`capture_server/`** — a standalone WebSocket server exposing tracking and camera data in a
  fixed wire protocol, with a mock source for development without hardware. See
  [`capture_server/README.md`](capture_server/README.md) for setup, the Python client API, and
  the full protocol reference.
- **`recording/`** — the recording module library: configuration I/O, episode storage/layout,
  video writers, QC, station calibration and studio/task-library lookups. See
  [`recording/README.md`](recording/README.md).
- **`recording/recording_service/`** — the recording service built on that library: validates,
  writes and finalizes episodes. See [`recording/recording_service/README.md`](recording/recording_service/README.md).
- **`backend/`** — the FastAPI app tying CaptureServer, the recording service and both frontends
  together. See [`backend/README.md`](backend/README.md).
- **`frontend/`** — the live capture/recording page. See [`frontend/README.md`](frontend/README.md).
- **`recordings_frontend/`** — an optional recordings browser/downloader. See
  [`recordings_frontend/README.md`](recordings_frontend/README.md).

See [`DESIGN.md`](DESIGN.md) for architecture, data flow and design decisions,
[`CALIBRATION_TOOLS.md`](CALIBRATION_TOOLS.md) for calibrating a station's cameras
and for choosing how each camera's picture is corrected (rectified)
before it is shown and recorded, and
[`AGENTS.md`](AGENTS.md) for the project layout and contributor/test conventions.

## Install

```bash
cd egocap
uv sync --extra dev
```

This resolves every Python dependency from PyPI, including the 3D tracking view (Viser); no
external checkout is needed to install or import the Python side. One optional extra adds real
hardware support: `--extra oak` (DepthAI, for real OAK-D cameras).

**System prerequisites beyond `uv sync`:** a real `ffmpeg` binary on `PATH` (the default video
encoder shells out to it — recording, and `tests/recording`, need it; capture preview alone does
not), and Node/npm to build or test either frontend (`frontend/`, `recordings_frontend/`).
`tests/backend`'s real-app page-serving test builds `recordings_frontend/` automatically via a
pytest fixture; the rest of `tests/backend` needs no Node/npm.

## Quickstart (mock data, no hardware)

Three processes, each in its own terminal, from `egocap/`:

```bash
# 1. A standalone mock CaptureServer -- synthetic tracking and camera frames, no hardware.
#    This starts with no synthetic delay (--controller-delay-ms/--glove-delay-ms/--delay-jitter-ms add
#    one), and its cameras are plain CaptureServer JPEG streams, which carry no camera clock evidence:
#    a recorded take is kept but automatic time alignment refuses it. Aligned output needs the cameras
#    published through LiveKit (see LIVEKIT_PREVIEW.md).
uv run capture-server --mock

# 2. The backend, connecting to CaptureServer and serving both frontends -- note the
#    "Recording control token for this run: ..." line it prints to stderr at startup.
#    EGOCAP_STATION_CONFIG points at the shipped example station file, which requests
#    the mock head/wrist cameras. The template ships with an empty operator name.
EGOCAP_STATION_CONFIG=recording/egocap/stations/ego_stations.example.yaml \
  uv run uvicorn egocap_web.app:app --app-dir backend --port 8000

# 3. The frontend's dev server (first: cd frontend && npm install)
cd frontend && npm run dev
```

Open the URL `npm run dev` prints. Enter an operator name and paste in the control token the
backend printed at startup — both are required before any recording command is accepted. See
[Configuration](#configuration) and
[`frontend/README.md`](frontend/README.md) for the full station-file and environment-variable
reference.

## One command for the whole stack

`tools/start_system.py` deploys the camera sender to the Orin, then starts LiveKit, CaptureServer, the backend
(which owns the recorder), the camera receiver and the bridge, and stops them all on Ctrl-C:

```bash
uv run python tools/start_system.py --orin user@orin --deploy-script PATH --livekit-server PATH --bridge PATH --open
```

It prints the page URL and the recording control token. CaptureServer runs real acquisition, which needs a built
IsaacCapture checkout (`ISAAC_ROOT`) and tracking hardware, and it opens only the cameras it is given with
`--capture-camera NAME=DEVICE_ID`. The default station file (`--station-config`) is the shipped example, which
requests three cameras, so the launcher refuses to start unless each one is given; use a station file whose
`video_sources` name no CaptureServer cameras when the video comes from the Orin through LiveKit.

`--mock` runs without hardware: CaptureServer gives synthetic tracking and cameras, and a local mock sender replaces
the Orin, so nothing real is started and `--orin` is refused. The mock sender is `camera_streamer`'s `mock_sender.py`.
It is not in this tree (it is added by the camera_streamer mock-sender change, PR #1476), so give its path with
`--mock-sender` or `EGOCAP_MOCK_SENDER`; it needs `ffmpeg` with `libx265`. With `--bridge`, `--livekit-server` and the
mock sender the mock video goes through the same receiver, bridge and page, with the frame-ready time as its
timestamp because the mock sender has no clock to measure. A recording made in this mode is synthetic data.

Without `--orin` or `--mock` only the PC side starts. `--skip-deploy` reuses the previous release. The sender runs
for `--seconds` (default one hour) and the launcher stops the whole stack when it ends, so a take in progress is
cut off; the launcher prints the stop time at startup. The sender release the profile describes, its deploy tool, the
timesync tool, the LiveKit server and the bridge are not in this tree's base, so pass their paths (or set
`EGOCAP_DEPLOY_SCRIPT`, `EGOCAP_TIMESYNC_TOOL`, `EGOCAP_LIVEKIT_SERVER`, `EGOCAP_BRIDGE`); `--orin` needs the timesync
tool and refuses to start without it. `--orin` also needs an IPv4 address, because the bridge finds the sender's chrony
by it. After the bridge starts, the launcher runs time sync through `src/core/timesync/tools/timesync_tool.py` (see that
module's README): `ensure-local` (which may install chrony on this PC), an unprivileged chronyd on this PC that measures
the Orin's clock, and `configure-remote` on the Orin; each step has a timeout. These steps run before the page address
is printed, and a failure leaves the preview up with capture times unavailable (`--require-chrony` makes it fatal). For
the SIPL backend the launcher also stops `nvargus-daemon` on the Orin before starting the sender, since it holds the
cameras; it does not restart it.

The page needs the frontend built once (`cd frontend && npm install && npm run build`); the launcher refuses to start
without `frontend/dist`. For the default receiver, the launcher runs the receiver's `setup.sh` (venv, requirements,
native decoder) when the venv or decoder is missing and the camera chain starts (`--orin`, or `--mock` with the
bridge); `CAMERA_RECEIVER_VENV` and `CAMERA_RECEIVER_PYTHON` select the environment as they do for the receiver's own
scripts.

The sender settings come from the checked-in profile `configs/default-camera-settings.yaml` (60 fps, 4 Mbit/s HEVC). Pass another file with `--sender-config`, or override single values with
`--fps`, `--bitrate-mbps` and `--sender-port`; the receiver, bridge and CaptureServer descriptor are
built from the same effective values. [`CAMERA_SETTINGS.md`](CAMERA_SETTINGS.md) says which component owns which
setting and lists every key.

**Rectification.** When the station's rectification plan (`rectification/plan.json` in the calibration directory,
saved by the page's Rectification tool) switches on the camera role of the bridged stream, the launcher plans that
correction from the role's installed lens calibration before anything is started, writes a remap table into its run
directory and starts the bridge with `--gpu-step <stream>:rectify=<table>`. The video is then published, shown and
recorded corrected, at the plan's output size, and every session recorded in the run says so: its
`rectification.json` records the correction, its intrinsics file for that camera describes the corrected picture,
and the lens it was corrected from is kept beside it. Where the plan states an oversample, the table makes a
picture that many times the size and the bridge's downscale shrinks it to the output. A plan that cannot be built
stops the start with the reason; there is no fallback to uncorrected video. `--no-rectify` publishes the video as
received whatever the plan says, which calibrating a camera's lens needs. `--stream-role STREAM=ROLE` names the
camera role a bridged stream fills (the profile's stream is `ego` by default). The launcher tells the backend what
it applied through a file named in `EGOCAP_STREAMS_STATE`. See
[`CALIBRATION_TOOLS.md`](CALIBRATION_TOOLS.md#what-the-launcher-does-at-start) for the steps and the refusals, and
its [Limits](CALIBRATION_TOOLS.md#limits) for what of this has and has not been run.

### Integration boundary

The launcher composes the current capture, receiver and browser stack. Its orchestration may be consolidated with
shared camera startup and transport provisioning once those services cover the same workflow (setup, preview,
recording admission, recovery and shutdown); until then it is the supported way to start the stack.

| Current path | Intended owner or replacement | Reuse, adapt or retire | Follow-up and landing condition |
| --- | --- | --- | --- |
| `tools/start_system.py` | Camera startup and transport provisioning | Adapt the orchestration; retire duplicated setup only where it is covered | Consolidate operational setup with the shared services. Lands when setup, preview, recording admission, recovery and shutdown remain available. |

## Real hardware

CaptureServer's real mode needs its own Python bindings built in an
[IsaacCapture](https://github.com/NVIDIA/IsaacCapture) checkout (`ISAAC_ROOT`, the checkout root)
for tracking, and the `oak` extra plus a camera's device ID for OAK-D cameras. See
[`capture_server/README.md`](capture_server/README.md) for exact setup and validated hardware.
The backend and frontends are unchanged between mock and real mode — CaptureServer is the only
process that differs.

## Both UIs

- The **capture/recording page** (`frontend/`) is always served once built; see
  [`frontend/README.md`](frontend/README.md) for its development setup and the live protocol it
  consumes.
- The **recordings browser** (`recordings_frontend/`) is an optional file browser over the
  recording output root — off by default (`EGOCAP_RECORDINGS_ENABLED=1` to enable), and it asks
  for the control token before it lists or serves anything. See
  [`recordings_frontend/README.md`](recordings_frontend/README.md).

## Configuration

A station's identity, initial operator/task, recording output location, recording writer
(`recording.video_encoder` / `recording.video_encoder_options`, applied to every camera) and requested cameras come
from a deployment station file (`EGOCAP_STATION_CONFIG`), never something the browser supplies —
see [`backend/README.md`](backend/README.md) and the shipped
[`recording/egocap/stations/ego_stations.example.yaml`](recording/egocap/stations/ego_stations.example.yaml)
template. Unset, the backend keeps a configuration-free development workflow. Everything else is
an environment variable:

| Variable | Affects |
| --- | --- |
| `EGOCAP_STATION_CONFIG` | Path to the deployment station file described above. See [`backend/README.md`](backend/README.md). |
| `EGOCAP_CAPTURE_SERVER_URL` | Where to connect for tracking/camera data. See [`frontend/README.md`](frontend/README.md). |
| `EGOCAP_DATA_DIR`, `EGOCAP_CALIBRATION_DIR` | Where configuration/calibration defaults live. See [`recording/README.md`](recording/README.md); the calibration files are made and installed with the [calibration tools](CALIBRATION_TOOLS.md). |
| `EGOCAP_STREAMS_STATE` | The file in which `tools/start_system.py` tells the backend it starts what each bridged camera is published as, rectification included. Not set by hand in normal use. See [`backend/README.md`](backend/README.md). |
| `EGOCAP_TASK_FILES_DIR` | Which task-catalog directory the task-file API serves. See [`data/taskfiles/README.md`](data/taskfiles/README.md). |
| `EGOCAP_RECORDINGS_ENABLED` | Turns on the recordings browser. See [`recordings_frontend/README.md`](recordings_frontend/README.md). |
| `EGOCAP_ALLOWED_ORIGINS`, `EGOCAP_TRUSTED_HOSTNAMES` | Origin admission for the live `WS /api/session` connection. See [`backend/README.md`](backend/README.md). |
| `EGOCAP_VISER_ENABLED` and the other `EGOCAP_VISER_*` variables | The embedded 3D tracking view, on by default. See [`frontend/README.md`](frontend/README.md). |

## Building both frontends

```bash
uv run python build_support.py
```

Builds `frontend/dist/` and `recordings_frontend/dist/`, which the backend serves directly once
present. `uv build` produces a Python-only wheel; it does not bundle either frontend, and the
backend locates `frontend/dist/`, `recordings_frontend/dist/`, `data/taskfiles/` and
`assets/viser/` by checkout-relative paths, not as installed-wheel resources -- the backend is run
from this checkout, not from an installed wheel. Packaging them as proper installed-wheel
resources is separate, not-yet-done work.

## Tests

```bash
uv sync --extra dev
uv run pytest tests/recording -q --cov=recording/egocap --cov-branch --cov-fail-under=100
uv run pytest tests/capture_server -q --cov=capture_server/capture_server --cov-branch
uv run pytest tests/recording_service -q --cov=recording/recording_service --cov-branch
uv run pytest tests/backend -q
uv run pytest tests/data_quality_toolkit -q --cov=data_quality_toolkit/batch_processing --cov-branch --cov-fail-under=100
(cd frontend && npm install && npm run lint && npm run test)
(cd recordings_frontend && npm install && npm run lint)
```

See [`AGENTS.md`](AGENTS.md) for coverage gates, module boundaries enforced by tests, and when
to run the real-episode acceptance tool. None of these suites need real hardware; CaptureServer
is mocked throughout. `tests/recording`'s default video encoder needs a real `ffmpeg` binary on
`PATH`.

## Troubleshooting

- **No camera preview** — `EGOCAP_STATION_CONFIG` is unset, its station file requests no cameras,
  or its station file is invalid (an invalid file also requests no cameras, never a silent
  fallback); see [`backend/README.md`](backend/README.md).
- **Backend can't reach CaptureServer** — confirm a CaptureServer (mock or real) is already
  listening at `EGOCAP_CAPTURE_SERVER_URL` *before* starting the backend; the backend makes one
  connection attempt at startup and does not retry a server that wasn't there yet.
- **Frontend dev server shows nothing / proxy errors** — the backend must already be running on
  the port `frontend/vite.config.ts` proxies to (127.0.0.1:8000 by default).
- **Recordings browser 404s** — it's off by default; set `EGOCAP_RECORDINGS_ENABLED=1`.
