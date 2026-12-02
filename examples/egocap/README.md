<!--
SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

SPDX-License-Identifier: Apache-2.0
-->

# Ego Capture UI

Ego Capture UI is an IsaacCapture example for recording egocentric camera video and headset/
controller/hand tracking: a headset and cameras (SENSING cameras on a Jetson Orin through LiveKit, or OAK-D cameras
directly) stream through **CaptureServer** to a Python **backend**, which previews the feed, records episodes to
disk, and serves two small browser pages — a live capture/recording view (React) and an optional recordings browser
(TypeScript). Camera and tracking timestamps mark each source's own host-sampling step, not a
hardware exposure time, and are not frame-exact synchronized across sensors. Commands below run
from this example's own `egocap/` directory inside an IsaacCapture checkout.

**New here? Start with [`QUICKSTART.md`](QUICKSTART.md)**: prerequisites, builds, a no-hardware run and the real rig,
in order. This file is the reference.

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
[`CALIBRATION_TOOLS.md`](CALIBRATION_TOOLS.md) for calibrating a station's cameras, its
controller-to-glove wrist offsets and each operator's gloves, and for choosing how each camera's picture
is corrected (rectified) before it is shown and recorded,
[`UPLOAD.md`](UPLOAD.md) for uploading finished recordings to a station's remote storage (the operator's guide,
the checklist for a new station, and what has not been verified against a real storage), and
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

A take recorded this way is judged when it stops, like any other; see [Capture checks](#capture-checks) for what
the page then says and for the mock faults that show each outcome.

## Capture checks

Every take is judged once, when it stops, from what was recorded. The page says what became of it above the
cameras, and why in a sentence: which camera or stream, what was measured against which limit, and what to check.
The end-of-day report carries the same sentence for each take.

| The page says | What happened | Where the take's data is |
| --- | --- | --- |
| Kept | The checks passed. A kept take the checks did not run on says so. | `<output>/<session>/episode_<N>`, or its slot in a routed group |
| Kept, but flagged | A tracking check marked the take bad, on a station with quarantine off. | The same place, marked `bad_episode` in its metadata. Not time-aligned. |
| Quarantined | The same, on a station with quarantine on (the default). | `<output>/_quarantine/<session>/episode_<N>`. Not time-aligned. |
| Rejected, and its media removed | A camera recorded below its minimum rate, or too few frames for the take's length. | Nowhere: the take's video and tracking are removed. Its record keeps what was measured, and the day's report lists it. |
| Rejected, its data left on disk | The stored data failed the integrity check. | `<output>/<session>/episode_<N>.pending`, for inspection, until it is discarded |
| Discarded | The operator discarded it. | Removed |
| Interrupted | A capture source stopped during the take, or writing or finishing it failed. | `<output>/<session>/episode_<N>.pending`, until it is recovered or discarded |

### What is checked

The limits are the documented defaults in
[`recording/egocap/config/data_check/data_check_config.yaml`](recording/egocap/config/data_check/data_check_config.yaml);
that file is the authority, and this table follows it.

| Check | Shipped limit | What it does to the take |
| --- | --- | --- |
| Camera minimum rate, for each recorded camera | An average below 0.86 of the camera's expected rate (25.8 fps of 30), or fewer than 0.86 of the frames a take of that length holds | Rejects it and removes its media |
| Frozen stream: the headset and each controller, and each glove where `gloves_expected` is set | No change for 1 s | Marks it bad: flagged or quarantined |
| Tracking gap: a tracking source that sent no data | 1 s | Warning; marks it bad with `tracking_gap_marks_bad` |
| Take length | Outside 1 s to 600 s | Warning; marks it bad with `duration.marks_bad` |
| Dropped camera frames | More than 6 within any 2 s | Warning |
| Camera rate far from the expected one | 10 % above or below | Warning |
| A stream that barely moved | 2 s | Warning |
| A stream unchanged for the whole take, a zeroed pose, a video encoded at another size than declared | | Warning |
| Camera frame counts that differ across cameras | Off | Rejects it and removes its media, when switched on |
| Storage integrity: readable files of the declared shape, every required source present, as many video frames as timestamps | Always on | Rejects it and keeps its data |

A camera's expected rate is the one the capture session declares for it, unless the station file states another
(`guardrails.camera_expected_fps`). A warning never decides: it is listed with the take and counted on the page.
A take marked bad is not time-aligned, whichever of the two it becomes.

The camera rate rule asks two things of each camera, with the same share of its expected rate: its rate while it
ran, and how much of the take it recorded. A camera that fails either has its take rejected, and the page names the
camera with what was measured. [What to know before relying on it](#what-to-know-before-relying-on-it) states the
rule exactly and says what it leaves unjudged.

A take started as exempt from the capture checks is otherwise an ordinary saved take: it is checked for storage
integrity only, counts as kept and is handed to time alignment, and its metadata says `capture_qc_exempt: true`.
That is for a calibration recording, which holds still on purpose. Where the station expects gloves
(`gloves_expected`), such a take need not hold glove rows as far as the integrity check goes, which still asks
for the controller and every camera: the headset tool films a board, and the controller–glove offset tool needs
the glove rows for its own fit and says so itself when a take holds none. The calibration tools under Settings,
Devices record every take of theirs that way (the headset calibration and the controller–glove offset), and
the page says of such a take that the capture checks did not run on it. No recording command can ask for it:
a take started with Record is always judged. A calibration take that is interrupted, or that the integrity
check rejects, waits on the recording page like any other; see
[`CALIBRATION_TOOLS.md`](CALIBRATION_TOOLS.md#what-the-tools-do-not-do).

### Quarantine

`guardrails.quarantine` is one switch per station, on by default. On, a take marked bad is finished under
`<output>/_quarantine/<session>/episode_<N>`, outside every session and studio folder, and counted as quarantined.
Off, it is finished where a kept take would be, marked bad, and counted as flagged. The session itself is never
moved. Nothing on the page releases or deletes a quarantined take.

The quarantine folder must be a plain folder on the recordings disk: not a link, not a file, not on another disk.
Otherwise Record is refused, before anything is recorded, with a sentence that says which it is.

```yaml
# In the station file (EGOCAP_STATION_CONFIG), under the station:
data_check:
  guardrails:
    quarantine: false   # keep a take marked bad with its session, flagged
```

### Thresholds

The defaults file is read once when the backend starts. `EGOCAP_QC_CONFIG` names another file for a site, and the
station file's `data_check` section, of the same shape, changes any subset of its keys for one station. An unknown
key, a value of the wrong type or one out of range holds every take until the file is fixed and the backend
restarted; the preview keeps running and the page gives the reason (`quality-check configuration is invalid; see
backend logs`, or `station configuration is invalid; see backend logs` for the station's section). Settings,
Advanced, *Capture checks* shows the thresholds in force, the defaults file's name and SHA-256 and what the station
changed. They are deployment policy: nothing on the page edits them.

A station's file can switch the checks or the camera rate rule off, or weaken the rule: `guardrails.enabled: false`,
`guardrails.camera_min_fps_enabled: false`, a low `guardrails.camera_min_fps_ratio`, or a low
`guardrails.camera_expected_fps`. A take whose camera lost frames is then kept, counted as kept and time-aligned,
with at most a warning. Only the file on the recording PC can do this; no message from the page can. The *Capture
checks* card says so in a sentence at its top whenever a station runs that way, since nothing else on the page does.

### Interrupted takes

An interrupted take holds Record for its session until the operator recovers or discards it, with the buttons the
take is given, beside its outcome.

- **Recover** finishes the take: it runs the checks if they did not run, and the take then ends as its checks
  decide (kept, flagged or quarantined, or rejected). It is offered only for a take that was completely written,
  and only while the station records the same things as when the take was recorded: the same cameras and
  tracking sources, with the same picture sizes, required sources and station files. The page says what Recover
  would do before it is pressed, or what the take needs; while no camera is connected it says that this is not
  known yet.
- **After a change of settings or an upgrade.** A take that was written but not yet checked can still be
  recovered after the capture-check thresholds were edited, the quarantine switch was changed or the software
  was upgraded. Recover then checks it by the settings in force now, as it would any take that stops now; the
  page says so before Recover is pressed, the take's outcome carries the note that it was checked by the later
  settings, and the take's record names those settings as the ones that judged it. A take that was already
  checked keeps its verdict. A change of what is recorded (a camera added, removed or resized, another set of
  tracking sources or station files) is different: such a take cannot be finished until the station is set up
  as before, so **recover or discard every waiting take before changing what the station records**.
- **Discard** removes the take's recorded video and tracking for good, so the page asks once first, naming the
  take.

Record works again in the same session once the take is resolved. Other takes that wait hold nothing; the page
counts them in one line, and End of day lists each with the buttons it is given, whatever day it was recorded on:

- A take an earlier session left behind, after a backend restart or after New batch was used past it. The
  sessions listed are those recorded under any name the station has had, and those recorded before it had one.
- A take the integrity check rejected, with Discard only, while its session is the one open for recording.
  [What to know before relying on it](#what-to-know-before-relying-on-it) says what becomes of it afterwards.
- A session folder copied or renamed by hand is shown and left alone: neither button is offered for its records,
  and the row says to delete the copy, or to give a renamed folder its old name back, on the recordings disk.

A session that some recorder has open is never listed and never acted on. On one machine the session's lock says
so at once. For a reader anywhere else, a recorder marks its open session by rewriting the session's lock file about
once a second, and a backend lists a session's takes only after two looks 2.5 s apart found that file unchanged.
This needs neither file locks that work across machines nor clocks that agree. Takes left by an earlier run
therefore appear a few seconds after the backend starts, and a Recover or Discard of one can take a few seconds
longer to answer.

The recorder watches its own marker. When it has not been able to write it for 2.5 s, Record is refused with a
sentence about the recordings disk until the marker is written again. A take being recorded at that moment is not
interrupted: the status bar goes on showing it as recording, with that sentence beside it, Stop works as always, and
the finished take carries a note saying that the recorder could not write for a while.

A full recordings disk, a used-up quota, and a read-only or unwritable recordings folder are said in words on the
page: when Record is refused, when a take is interrupted, and when finishing one fails. They are said only for a
failure on a file in the recordings folder; any other failure gets a general sentence that points to the backend
log.

The two buttons are the commands `recover_pending` and `discard_pending` on `WS /api/session`; see
[`backend/README.md`](backend/README.md).

### Seeing each outcome without hardware

The mock CaptureServer of the [Quickstart](#quickstart-mock-data-no-hardware) records a healthy take, which is
kept. Two named faults show the others; start the backend after the capture server each time.

```bash
uv run capture-server --mock --fault camera_stall   # every camera delivers for 1.0 s, then withholds frames for
                                                    # 1.5 s, and repeats: a take of a few seconds is rejected and
                                                    # its media removed
uv run capture-server --mock --fault sample_freeze  # every tracking pose stops changing: the take is quarantined,
                                                    # or flagged where the station sets quarantine: false
```

Stopping the mock capture server during a take interrupts the take; it was cut off while being written, so it
can only be discarded.

### What to know before relying on it

How the checks and the two commands behave where it is easy to assume otherwise. This is for whoever puts a station
into use and for whoever changes this code.

**Every way a take's recorded video and tracking are removed.**

- The camera rate rule rejects the take, when it stops or when Recover runs its checks. There is no trial mode: on
  a station that runs the rule, a take it rejects is gone.
- Discard of a take that waits, from its banner or its row in End of day, after the page asked once. That includes
  a complete take that Recover would have finished.
- Discard of the take being recorded. The button and its key act at once, without a question.
- Shutting the backend down while a take is being recorded discards that take. That is how the backend shuts
  down, whatever the checks would have said of the take: stop the take before stopping the backend.

A take marked bad keeps its data, flagged or quarantined. So does a take rejected for integrity, and an interrupted
take keeps what was written until someone decides.

**The camera rate rule, exactly.** Each camera is asked two things, both with `camera_min_fps_ratio` (0.86) of its
expected rate. First, its rate over its own frames, from its first frame to its last, once those frames span ten
frame intervals (0.33 s at 30 Hz). Second, how many frames it recorded against how many a take of that length holds,
less three frame intervals for a camera's ordinary start and stop; this is asked in a take of thirteen intervals or
more (0.43 s at 30 Hz), and the take's length is that of its longest source. The count is what rejects a camera
that delivered one frame, a burst at one end, or ran well for a part of the take: the page then says how many frames
the camera recorded and about how many the take holds. Left unjudged: a take too short for both questions is not
rejected for a camera's rate, and gets a warning that says so; in a take of ten to thirteen intervals the frames are
not counted, so a camera whose frames span fewer than ten intervals passes with that warning; and a take is as long
as its data, so when every source stopped early the take counts as short however long the operator recorded, and
the take-length warning and the tracking checks are what speak then.

**The glove files are part of a session's configuration.** At a station that runs the glove plugin, the names of
the two glove calibration files a session carries count as part of its configuration. Recover or discard every
take that waits before such a station is upgraded to a version that keeps these copies, and before the glove plugin
is switched on or off: a take left waiting across that change cannot be finished until the station is set up as it
was, and can only be discarded meanwhile ([`backend/README.md`](backend/README.md#gloves)).

**One recordings folder per machine.** The recorder is built for a recordings folder that one machine writes to. If
machines share one, give each its own station name: a backend with no configured name uses the deployment's default
label, which every unconfigured backend shares, and a station lists the takes left under its own names. What tells
a backend that a session is open is the session's lock where that lock reaches, which is on the same machine, and
otherwise the marker its recorder rewrites every second, watched for 2.5 s. The marker fails for a recorder that is
stopped or suspended, and for one whose disk stalls or refuses the write for 2.5 s: its session then looks closed
to another machine, which can list the take being recorded and discard it. A recorder that is still running notices
this itself, refuses Record until the marker is written again and notes it on the take; a stopped one says nothing.
Two backends that no lock separates can find the same leftover take and act on it at the same moment, and a session
recorded before the station had a name is listed by every station that shares the folder. Read from the code and
not seen in a run: letting a session go, at New batch or at shutdown, waits for a marker write that is stuck.

**What the page says about the disk.** Four causes are named in words: the recordings disk is full, its quota is
used up, the recordings folder is read-only, the backend may not write to it. They are named from the system's
error number, and only when the failing file is in the recordings folder. Everything else gets a general sentence
that points to the backend log: a failure elsewhere on the machine, such as a calibration file that cannot be read
or an encoder program that cannot be run; a failure that names no file, unless one of the recorder's own writers
raised it; and a full disk that the video encoder is the first to meet.

**Takes rejected for integrity stay on the disk.** Such a take is listed, with Discard only, while its session is
the one open for recording. After New batch or a backend restart nothing on the page lists it. Its data stays at
`<output>/<session>/episode_<N>.pending` until it is removed there, and the day's report counts the take as
rejected with its data kept.

**A take that waits from before a camera's video was corrected.** A session of a run that corrects a camera's
video carries that run's files (see [`CALIBRATION_TOOLS.md`](CALIBRATION_TOOLS.md#how-recordings-get-the-files)),
and a session is reopened to resolve a take only as it was recorded. In a run that corrects a camera, a take that
a run without correction left behind is listed and neither command works on it: both answer that its session
cannot be reopened under the current settings, and the take is left on disk. Recover or discard what waits before
starting the capture stack with a correction, or start it once with `--no-rectify` to do so. The calibration takes
recorded before a station's first corrected run are the usual case.

**Which station names are followed.** The list of waiting takes holds the sessions recorded under any name the
station has had. A rename made from the page is recorded whether or not the station is in use at that moment, and
also on a day it recorded nothing, so the takes left under the old name stay listed. Not followed: a name changed
by editing the registry file by hand. Takes left under the deployment's default label, or under another station's
name, are listed only while that label or that station is the one in use, since choosing a station is not a rename.
A name that one station gave up and another then took belongs to both, and each lists the takes left under it.

**The first read of a large recordings folder is slow.** Earlier sessions are read in the background once per
backend start, and their takes appear only when that read is done: about half a minute for some twelve thousand
take records where it was measured. Later reads are cheap, because a session read as finished is not opened again
until the backend restarts, the station's names change or the folder is replaced. A take that another tool leaves
in such a session later is not listed until then.

### Not yet verified on hardware

Everything in this section has been exercised against the mock capture server and synthetic takes only.

**The camera rate rule has not met a real camera**, on either camera path, read by CaptureServer or published
through LiveKit: not its rate, not its first frames after Record, not its last ones before Stop. The mock camera
records at its declared rate. Until a station's cameras have been measured, the rule can remove a take whose camera
was healthy. A camera that loses no frame and runs at its expected rate is rejected by the count once it misses, at
the two ends of the take together, more than 14 % of the take plus 2.6 frame intervals:

| Take length | Frames it holds at 30 Hz | Frames needed | Such a camera may miss, at both ends together |
| --- | --- | --- | --- |
| 0.43 s | 13 | 8.6 | 0.15 s |
| 1 s | 30 | 23.2 | 0.23 s |
| 3 s | 90 | 74.8 | 0.51 s |
| 10 s | 300 | 255.4 | 1.49 s |
| 100 s | 3000 | 2577.4 | 14.1 s |

So a first frame more than half a second after Record rejects a three-second take, and one more than a quarter of a
second after Record rejects a one-second take. A camera that also runs under its expected rate, or drops frames
inside the take, has that much less to spare, because the same 14 % covers all of it. A station that cannot trust
the rule yet switches it off in its own file with `guardrails.camera_min_fps_enabled: false`
(`guardrails.enabled: false` switches every capture check off), or weakens it with a lower `camera_min_fps_ratio`
or a lower `camera_expected_fps` for a camera; see [Thresholds](#thresholds). Settings, Advanced, *Capture checks*
says at its top when a station runs with the rule off or weakened.

- **What real tracking looks like when it stops.** Whether a headset, controller or glove that loses tracking
  repeats its last pose (a frozen stream) or sends nothing (a tracking gap), and whether a device at rest ever
  reads as frozen, is only known for the mock.
- **Gloves.** Their streams are judged only where `gloves_expected` is set, and no take with real gloves has been
  judged.
- **Interrupted takes of real devices.** Recover and Discard were exercised on takes interrupted by stopping the
  mock and by a session folder made read-only during a take, not by a camera unplugged during one. How long a real
  camera can send nothing before its take is interrupted has not been measured.
- **A recordings folder shared between machines.** No network share was used: the lock that does not reach another
  machine was a stand-in on one disk. Not tried either: a file server that shows one machine an old copy of
  another's marker, and a machine that goes to sleep while it holds a session.
- **The quarantine folder on another disk.** That refusal was exercised with a stand-in; no second disk was mounted.
- **How long a take takes to start and to be saved on a station.** Timed on a development computer with the mock
  CaptureServer only (three cameras of 1280x720 at 60 frames per second, the software H.264 writer, takes of five
  seconds, ten takes): the take's first picture was received 9 ms after the press at the median and 17 ms at
  worst, the page said so 1 ms after the press, and Record was offered again 0.35 s after the press that stopped
  the take at the median (0.43 s at worst), once the take was safe on disk; with takes of sixteen seconds, 0.51 s.
  What the checks made of the take followed 0.75 s after that press (1.5 s for sixteen seconds): the integrity
  check decodes every frame, so it grows with the length of the take, and it now runs after Record is offered.
  It stands aside while a take is started, recorded or stopped, so takes recorded with no pause between them are
  checked when the operator next pauses; in ten such takes the last verdict came 50 s after its stop. Not
  measured: the GPU writer's start and release, whether a check that resumes between takes costs a station's next
  take anything, and a station whose video comes through LiveKit. There the recorder stands in the video room between takes, so
  a take's start joins nothing; that was run against a stand-in for the room only (see
  [`LIVEKIT_PREVIEW.md`](LIVEKIT_PREVIEW.md#the-recorder-stands-in-the-room)). The backend's log says how long
  each took (`the start of take ... took`, `getting the take's video ready took` once per join of the room,
  `episode ...: stop took`, `episode ...: the checks after its stop was answered took`, with how long they stood
  aside for a take), as a warning when a start took over 0.3 s, or a stop or a take's checks over 1 s.
- **What the tests do not show.** A recorder was stopped by killing its process, or by imitating that inside one
  process at each step; the power was never cut. Most backend tests of the list of waiting takes run with the wait
  between its two looks switched off, and those that keep it use far shorter times than the 1 s and 2.5 s a station
  runs with. The marker's own tests run in real time with shortened times, so one can fail on a machine that stalls
  at the wrong moment. The page was run against the mock stack only.

## Instant take

Record and Stop are answered at the press; what a take needs before and after it is done around the take.

- **Where a take starts and ends.** Both are instants in the backend, when it handles the command, not times
  read from the samples. At Record the take's ingress opens and holds what capture delivers while the files and
  encoders are opened; at Stop the video feed and the ingress are closed in one step. What reached the backend
  between the two is the take. Video from the LiveKit room is also cut by time at the start: a frame captured
  before the press, on this PC's monotonic clock, is left out. Every sample keeps its own capture time; the
  page's take timer runs on the backend's monotonic clock between the same two instants.
- **The recorder stays in the video room.** On a station whose video comes through LiveKit the backend joins
  the room when the capture session offers streams and leaves only when it offers none or at shutdown, never
  per take (it rejoins by itself when the room is lost). Between takes the SDK decodes every recorded camera; the frames are counted and let go, none is
  copied or queued. This runs on every station that records over the video room; there is no setting for it.
  What it costs the PC in processor and memory is not yet measured on hardware: nothing in the stack reports
  it, so it is read off the backend process (`uvicorn egocap_web.app:app`) with the system's own tools, such
  as `top`, with no take running and the cameras live. See
  [`LIVEKIT_PREVIEW.md`](LIVEKIT_PREVIEW.md#the-recorder-stands-in-the-room).
- **What the page says.** From the press that stops it a take is `SAVING`, with *Do not unplug anything yet*,
  until it is safe on disk. Stop is then answered with the outcome `checking` (*Take N is being checked*) and
  Record is offered again; the checks run in the background, one take at a time, and stand aside while a take
  is started, recorded or stopped. A verdict that arrives after the page has moved on, and is not simply
  "kept", is listed in a block of its own (*Take checked afterwards*) until *Seen* is pressed, beside a line
  counting the earlier takes still being checked. A take a calibration tool records is still answered with its
  verdict. Checks that fail without a verdict leave nothing "being checked": the take is published as
  interrupted and waits like one a restart found unjudged, and Recover runs its checks again.
- **Refused while checks are pending.** New batch, and Recover and Discard of a waiting take of the open
  session, answer *Takes are still being checked. Try again when their outcomes are shown.* A new batch would
  clear what is shown of takes whose outcome is not in yet, and waiting takes are given their places after the
  checker. Takes of earlier sessions are not held by this.

## Time-aligned copies

On a station whose file names an index camera, each kept take is time-aligned in the background after it is
kept, and the aligned copy is written beside the take's session, in `<session>_aligned`. The recorded take is
only read. The page says what became of each take's alignment in two places: under the take's outcome, above the
cameras, and in the **Alignment** column of End of day.

| The page says | What it means | What happens next |
| --- | --- | --- |
| Waiting | The take is queued behind others, or the backend has not taken it up yet. | It is aligned when its turn comes; a take nothing has queued is taken at the next start of the backend. |
| Aligning | Its copy is being made now. | Nothing to do. |
| Aligned | The copy is there. | Nothing to do. |
| Failed | An attempt did not finish, for a cause that is not the take: it took too long and was stopped, the take's record could not be read, the aligner stopped, or a file of the session was written by newer software. The reason is under the word, with how often it was tried. | It is tried again by itself after one minute, then after two, four, eight and fifteen: six attempts, about half an hour. After the sixth it stays failed until **Align again** is pressed or the backend is started again, which tries every unaligned take once. A take whose record could not be read, or whose session needs newer software, is not tried again by itself at all, since waiting mends neither: press **Align again** once the cause is put right, or start the backend again. |
| Refused | The aligner decided the take cannot be aligned as it was recorded, and says why under the word (for example, the take's record holds no evidence that its rows are continuous). | Nothing by itself: the same take is refused every time. Press **Align again** once the cause is gone, such as after a software update. |
| Switched off | The take could be aligned and was left alone because the station has time alignment switched off (see below). It is not a fault and is not counted as a take not aligned. | Nothing by itself. **Align now** aligns this one take; switching alignment on again aligns all of them. |
| Not needed | The take is never aligned: the capture checks marked it bad (flagged or quarantined), it was recorded in a practice batch or by a calibration tool, or it was recorded without the timing evidence alignment goes by: a camera without a sensor capture time, or a tracking source without a qualified event time, as on a station whose file sets no tracking delay. A take with no refusal on file reads so whether it was kept a moment ago or found when the backend started. A take that an earlier version handed to the aligner, and that was refused for this reason, keeps reading "Refused", and **Align again** on it is refused again. Adding `alignment.tracking_latency_s` to the station file helps only takes recorded afterwards: whether a source's time is qualified is written into a take when it is recorded. The reason is on hover. | Nothing. |

**A station file with no tracking delay is said three times.** While the station file names an index camera
and sets no `alignment.tracking_latency_s` for a tracking source the station records (the headset and
controllers, and the gloves where the station has them), every data take is recorded, kept and reads *Not
needed*. Nothing fails, so it is said by name: the Devices checklist has a row "Time alignment" that warns
while time alignment is switched on (it holds no take), the backend logs one line at each start, and End of
day says above the sessions how many takes of the day read *Not needed* for want of timing evidence, and that
setting the delay helps only takes recorded afterwards.

End of day says how many takes are left without a copy ("2 takes not aligned") above the sessions and in each
session's summary line. The Upload tab and End of day's Upload card say when kept takes are uploaded without a
time-aligned copy: a take whose alignment failed or was refused is uploaded as it was recorded, and its batch
still reads "Uploaded".

**Practice takes are not time-aligned.** A take recorded in a
[practice batch](UPLOAD.md#practice-batches) is not data, so no copy is made of it: not when it is kept, not
when the backend starts, not when alignment is switched on, and not by a retry. It reads *Not needed* under its
outcome and in End of day, with "This take was recorded in a practice batch, and practice takes are not
time-aligned." on hover, and it is in none of the counts of takes without a copy. It has no **Align now** or
**Align again**, and asking for one through the backend is refused with that sentence. A practice take that an
earlier version of the software aligned, or tried to, reads the same; what that left on the disk stays there
and is not uploaded.

**Calibration takes are not time-aligned** either. A take that a calibration tool records is read by the tool
as it was recorded and is never uploaded, so it is treated in every way like a practice take: no copy is made,
it reads *Not needed* with "This take was recorded by a calibration tool, and calibration takes are not
time-aligned.", it is in no count, and it has no **Align now** or **Align again**. One that an earlier version
handed to the aligner and that was refused reads *Not needed* too, and no longer counts as a take not aligned.

**Align again** is on a failed or a refused take in End of day and needs the control token. It forgets the
take's failed attempts, or its refusal, and puts the take in the queue; the row then reads Waiting. It does not
change the recorded take. It can be pressed while a take is being recorded: an alignment runs at low priority in
a process of its own and has never waited for a take.

**Switching time alignment off and on.** Settings, Devices, *Time alignment* has one box, *Time-align kept
takes automatically*. It is on unless someone switched it off, and changing it needs the control token. Aligned
copies are what those who use the recordings usually want, so leave it on unless there is a reason not to align
at this station.

- **Off:** the backend aligns no take by itself: not when a take is kept, not when the backend starts, and no
  failed take is tried again. A take that was being aligned when it was switched off is finished, so no half-made
  copy is left; takes that were waiting are no longer waiting. Takes kept from then on read *Switched off*. End
  of day says in a sentence that alignment is switched off and how many of the day's takes have no copy for that
  reason, and the Upload tab says that such takes are uploaded without a time-aligned copy because alignment is
  switched off. **Align now** on a take, and **Align again** on a failed or refused one, still align that take.
- **On again:** the takes kept meanwhile are found and aligned without a restart, by the same search the backend
  makes when it starts, one take at a time in the background. After a long time off that can take a while; the
  rows read *Waiting* until their turn. A take that had failed before keeps its retries and their limit: one that
  used them up stays *Failed* until **Align again** is pressed or the backend is started again.

A station with no index camera in its file aligns nothing whatever the box says: it shows no Alignment column,
and the box says so.

### Not yet verified on hardware

The states, the retries, the time limit and Align again were exercised with a stand-in for the aligner's tool,
with the real tool on synthetic takes, and with the page against fixtures. No real take has failed to align at
a station. Not measured there: how long the alignment of a long real take takes against the limit of ten minutes
plus twice the take's length, and whether an alignment running during a take costs that take any frames.

## One command for the whole stack

`tools/start_system.py` deploys the camera sender to the Orin, then starts LiveKit, CaptureServer, the backend
(which owns the recorder), the camera receiver and the bridge, and stops them all on Ctrl-C:

```bash
uv run python tools/start_system.py --orin user@192.0.2.10 --livekit-server PATH --bridge PATH --open
```

It prints the page URL and the recording control token, and writes what it and its helpers print to
`launcher.log` in its run directory, which its first line names; its output need not be piped into `tee` or a
file to be kept, and where it is piped all the same, the stop still runs to its end when the program at the other
end of the pipe ends first. CaptureServer runs real acquisition, which needs the `isaaccapture` wheel installed in this environment (see the
CaptureServer README), tracking hardware and a running CloudXR service (the launcher says whether one is running;
[`tools/cloudxr_session.py`](#the-cloudxr-service-status-start-stop) starts and stops it), and it opens only the cameras it is given with
`--capture-camera NAME=DEVICE_ID`. The default station file (`--station-config`) is the shipped example, which
requests three cameras, so the launcher refuses to start unless each one is given; use a station file whose
`video_sources` name no CaptureServer cameras when the video comes from the Orin through LiveKit.

At a station with gloves, set `EGOCAP_CAPTURE_PLUGINS=manus` for the launcher. The backend inherits it and asks
capture for the glove plugin, and the launcher then gives CaptureServer and the backend the folder of the operators'
glove calibration files (`--glove-calibration-dir`, by default `gloves/` under the calibration directory):

```bash
EGOCAP_CAPTURE_PLUGINS=manus uv run python tools/start_system.py --orin user@orin --deploy-script PATH --livekit-server PATH --bridge PATH --open
```

`--mock` runs without hardware: CaptureServer gives synthetic tracking and cameras, and a local mock sender replaces
the Orin, so nothing real is started and `--orin` is refused. The mock sender is `camera_streamer`'s `mock_sender.py`
(`--mock-sender` overrides the path); it needs `ffmpeg` with `libx265`. With `--bridge`, `--livekit-server` and the
mock sender the mock video goes through the same receiver, bridge and page, with the frame-ready time as its
timestamp because the mock sender has no clock to measure. A recording made in this mode is synthetic data.

Without `--orin` or `--mock` only the PC side starts. `--skip-deploy` reuses the previous release. `--detect` (with
`--orin` and a SIPL profile) first finds which camera route the Orin's camera is attached to, by a bounded capture on
each route in the platform files, deploys the sender with the profile for the route that produced frames, and runs that
profile; the start's checks then run against it. `--sender-config` is the template, and with `--skip-deploy` the
release's own detected profile is read back. The sender runs
for `--seconds` (default one hour) and the launcher stops the whole stack when it ends, so a take in progress is
cut off; the launcher prints the stop time at startup. The deploy tool and the timesync tool are found in this repository
(`--deploy-script` and `--timesync-tool` override them); `--orin` needs the timesync tool and refuses to start without it.
The LiveKit server and the bridge are built separately (the bridge from `examples/camera_livekit_bridge`), so pass their
paths (or set `EGOCAP_LIVEKIT_SERVER`, `EGOCAP_BRIDGE`). The page is served on `--backend-port` (default 8010), not the
8000 of the three-terminal quickstart above. `--orin` also needs an IPv4 address, because the bridge finds the sender's chrony
by it. After the bridge starts, the launcher runs time sync through `src/core/timesync/tools/timesync_tool.py` (see that
module's README): `ensure-local` (which may install chrony on this PC), an unprivileged chronyd on this PC that measures
the Orin's clock, and `configure-remote` on the Orin; each step has a timeout. These steps run before the page address
is printed, and a failure leaves the preview up with capture times unavailable (`--require-chrony` makes it fatal). For
the SIPL backend the launcher also stops `nvargus-daemon` on the Orin before starting the sender, since it holds the
cameras; it does not restart it.

**Stopping.** Ctrl-C once stops everything: the children last started first, each given its time to finish (the
backend closes a take that is being recorded), then the sender on the Orin. The stop is carried out to its end
whatever happens to the terminal. A second Ctrl-C does not abort it: it hurries it, so the children still running
are killed at once without their time to finish; any further one changes nothing. The launcher waits for each
child to be gone, asks the Orin's deploy tool to stop the sender and says `the Orin sender is stopped` once that is
confirmed. Whatever is not known to have stopped is named with the command that ends it, and the exit status is
then 1: a child by its process group, the sender with the deploy tool's `check` and `stop`.

What the stop does not reach:

- A program one of the children started and moved out of that child's process group is not the launcher's to
  find: it is neither stopped nor reported.
- The launcher killed outright (`kill -9`) stops nothing: its children run in sessions of their own.
- The Orin is given 60 s to answer the request to stop its sender. An answer that never comes is cut off then and
  reported as not confirmed; nothing pressed shortens that wait.
- Output piped into a program that stays alive and never reads blocks the launcher once the pipe is full, the
  stop included, until that program reads or ends. `launcher.log` holds everything printed, so no pipe is needed.

**Before it starts anything** the launcher refuses a start while a port the stack is about to bind is taken. It
checks each port only when the program that binds it will be started, and on the address that program binds:

| Port | Whose | Checked when | On |
| --- | --- | --- | --- |
| `--backend-port`, 8010, TCP | the backend | always | loopback |
| 8082, TCP | CaptureServer | always | loopback |
| `EGOCAP_VISER_PORT`, 8085, TCP | the backend's 3D view | unless `EGOCAP_VISER_ENABLED` switches it off | `EGOCAP_VISER_HOST`, loopback unless set |
| 7880, TCP | LiveKit, signalling | with `--livekit-server` | loopback |
| 7881, TCP and 7882, UDP | LiveKit, media | with `--livekit-server` | every address of this PC, since LiveKit listens for media on the network interfaces' own addresses |
| the profile's `network.port`, TCP | the mock sender | with `--mock` and the camera chain | loopback |
| `--chrony-cmd-port`, 12301, UDP | the time-sync follower | with `--orin` | loopback |

The refusal names each port, whose it is and, where the system tells (`ss`, else `lsof`), the program that holds
it, which is usually a program an earlier run left behind. A port taken after the check is reported by the
program that fails to bind it, and the stack is stopped. A port outside 1 to 65535 is refused on the command line.

The page needs the frontend built once (`cd frontend && npm install && npm run build`); the launcher refuses to start
without `frontend/dist`. For the default receiver, the launcher runs the receiver's `setup.sh` (venv, requirements,
native decoder) when the venv or decoder is missing and the camera chain starts (`--orin`, or `--mock` with the
bridge); `CAMERA_RECEIVER_VENV` and `CAMERA_RECEIVER_PYTHON` select the environment as they do for the receiver's own
scripts.

The sender settings come from the checked-in profile `configs/default-camera-settings.yaml` (60 fps, 4 Mbit/s HEVC). Pass another file with `--sender-config`, or override single values with
`--fps`, `--bitrate-mbps` and `--sender-port`; the receiver, bridge and CaptureServer descriptor are
built from the same effective values. `--bridge-bitrate-mbps` and `--bridge-idr-period` pass the bridge its own
bitrate maximum and keyframe period for each LiveKit track; without them the bridge's defaults stand. [`CAMERA_SETTINGS.md`](CAMERA_SETTINGS.md) says which component owns which
setting and lists every key.

**All the station's cameras.** A profile may hold from one to eight mono streams, one for each station camera:
the head camera and the two wrist cameras, and any camera a station has beside them. The launcher then deploys and starts one sender for all of them, writes
one receiver config that lists each stream with its own size and CUDA IPC name, and starts one bridge with a
`--stream` for each, every stream under a LiveKit track of its own, `sensing-<stream id>`. Which stream is which camera is the station's
saved assignment, made on the page (Settings, Station: by port label, or by identifying one camera at a time) and
read by the launcher at every start; it takes no role from a stream's name or its place in the profile, and a
stream without a role is published and recorded as received until the page gives it one. When the roles are changed there,
each camera's lens calibration follows it to its new role, and the page says what the change will do to the
calibration files before it is made. A calibration file that names no camera stays where it is, unless the
operator answers there that it was made with the camera that had the role:

```bash
uv run python tools/start_system.py --orin user@orin --deploy-script PATH --livekit-server PATH --bridge PATH \
  --sender-config YOUR_COPY_OF_THE_EXAMPLE --station-config YOUR_STATION_FILE
```

The station file is part of the command: the default one requests CaptureServer cameras, which the launcher
refuses to start without. `recording/egocap/stations/ego_stations.bridged.example.yaml` is a template for a
station whose cameras all arrive through the bridge.

`configs/three-camera-settings.example.yaml` shows such a profile for an Orin with the SIPL API, and
`configs/three-camera-settings.argus.example.yaml` for one without it, which captures through Argus
([`CAMERA_SETTINGS.md`](CAMERA_SETTINGS.md#which-example-a-station-uses) says how to tell). Each has a placeholder
for every value that belongs to one station; the launcher refuses it until each is filled in. The streams run at one frame rate, share the one
link between the Orin and the PC, and `--fps` and `--bitrate-mbps` set every stream alike. See
[`CAMERA_SETTINGS.md`](CAMERA_SETTINGS.md#a-profile-for-three-cameras) for what the streams share, what the
station file and the station's roles on the page must then name, and the bitrate.

**Rectification.** When the station's rectification plan (`rectification/plan.json` in the calibration directory,
saved by the page's Rectification tool) switches on the camera role of a bridged stream, the launcher plans that
correction from the role's own installed lens calibration before anything is started, writes a remap table into its
run directory and starts the bridge with `--gpu-step <stream>:rectify=<table>`. Each bridged stream is planned by
itself, from its own role's calibration and saved choice, and has a table of its own. The video is then published,
shown and recorded corrected, at the plan's output size, and every session recorded in the run says so: its
`rectification.json` records the correction, its intrinsics file for that camera describes the corrected picture,
and the lens it was corrected from is kept beside it. Where the plan states an oversample, the table makes a
picture that many times the size and the bridge's downscale shrinks it to the output. A plan that cannot be built
stops the start with the reason, for whichever camera it is; there is no fallback to uncorrected video, and no run
in which one camera of several is left uncorrected without a word. `--no-rectify` publishes the video as received
whatever the plan says, which calibrating a camera's lens needs. The camera role of each bridged stream is the
station's saved assignment (a profile's only stream is `ego` unless it says otherwise); `--stream-role STREAM=ROLE`
saves one for a station that has none yet, at a start that goes ahead and not at one that is refused. A start is
refused when the flag contradicts the saved roles, when saving it would move a camera's lens file, which only the
page does, and while a move of the lens files that the page began stands unfinished: the launcher then prints what
ends it (see [`CAMERA_SETTINGS.md`](CAMERA_SETTINGS.md#which-camera-is-which)). A launch script that passes
`--stream-role` at every start is refused in the same way once its roles cross lens files that name their cameras:
drop the flag and assign the cameras on the page. A lens file that names another camera than the stream's stops the
start; one that names no camera is applied with a `WARNING:` line that says how to settle whose it is, and stops
nothing. The launcher writes a camera's name into no file. It tells the backend what it applied to each camera
through a file named in `EGOCAP_STREAMS_STATE`. See
[`CALIBRATION_TOOLS.md`](CALIBRATION_TOOLS.md#what-the-launcher-does-at-start) for the steps and the refusals, and
its [Limits](CALIBRATION_TOOLS.md#limits) for what of this has and has not been run.

Not yet verified on hardware:

- **Three cameras through the launcher have been run on an Orin once, in one way.** What was and was
  not run, and what a station must still check, is in
  [`CAMERA_SETTINGS.md`](CAMERA_SETTINGS.md#not-yet-verified-on-hardware), the one place it is kept.

### Integration boundary

The launcher composes the current capture, receiver and browser stack. Its orchestration may be consolidated with
shared camera startup and transport provisioning once those services cover the same workflow (setup, preview,
recording admission, recovery and shutdown); until then it is the supported way to start the stack.

| Current path | Intended owner or replacement | Reuse, adapt or retire | Follow-up and landing condition |
| --- | --- | --- | --- |
| `tools/start_system.py` | Camera startup and transport provisioning | Adapt the orchestration; retire duplicated setup only where it is covered | Consolidate operational setup with the shared services. Lands when setup, preview, recording admission, recovery and shutdown remain available. |

## Real hardware

CaptureServer's real mode needs the built `isaaccapture` wheel from this repository installed in its
environment for tracking, and the `oak` extra plus a camera's device ID for OAK-D cameras. See
[`capture_server/README.md`](capture_server/README.md) for exact setup and validated hardware.
The backend and frontends are unchanged between mock and real mode — CaptureServer is the only
process that differs.

The wrist offsets of a rig with Manus gloves mounted on the controllers are measured with the terminal tools in
[`tools/calibration/`](tools/calibration/README.md).

### The CloudXR service: status, start, stop

Real tracking comes through a CloudXR service, which the headset connects to. CaptureServer does not start it: it
attaches to the one that is running and fails its capture session when none is, and the launcher starts and stops
none either: before a start with real capture it only looks for one and says what it found, and with
`--no-cloudxr` it does not look and says nothing of one. The service is started detached from the terminal, so one left by an earlier run keeps the headset,
the GPU and its ports until it is stopped. `tools/cloudxr_session.py` shows, starts and stops it:

```bash
uv run python tools/cloudxr_session.py status    # is one running: its processes, ports, headset and log
uv run python tools/cloudxr_session.py start     # start it in the background and wait until it is ready
uv run python tools/cloudxr_session.py stop      # stop it, also one left by an earlier run
uv run python tools/cloudxr_session.py restart   # stop, then start
```

- **`status`** changes nothing. It exits 0 when a runtime is serving and 3 when not, and then lists processes an
  earlier run left behind. Its `headset:` line says whether the headset is streaming, in the service's own words.
  In the few seconds after a start the service has not reported yet, and the line says "not reported yet ...
  ask again in a few seconds"; a service started without `--setup-oob` never reports, one started with
  `--defer-oob-connect` reports only once it is asked to connect, and a status written in a version this tool
  does not read is said to be unreadable. While the service waits for something done at the headset the line
  says what, and for how long it has not streamed, counted from the last time it streamed or from the last
  change of the headset's situation, whichever is later: "Put the headset
  on and bring its browser with the CloudXR page to the front (leave any other application)" while it verifies
  or opens the browser, to put it on or wake it while it sleeps, and to connect the cable and accept the USB
  debugging prompt while the headset is not seen over USB. The service waits in these states for as long as it
  takes, and neither it nor this tool restarts anything by itself: with another application in front the page
  cannot stream, and it resumes once the browser is in front again. If it stays, run `restart`.
- **`start`** runs the service's own entry point, `python -m isaaccapture.cloudxr.service start --setup-oob
  --usb-local` (the headset set up over its USB cable, as [`capture_server/README.md`](capture_server/README.md)
  describes), from the built checkout in `ISAAC_ROOT` where that is set. What follows a bare `--` replaces those
  options and is passed on as it is: `start -- --accept-eula --setup-oob --usb-local` the first time, to accept the
  CloudXR license; `start -- --setup-oob` for a headset on Wi-Fi. It refuses when a service is already there, and
  on a failure prints the end of the service's log. It waits (90 s by default, `--timeout`) only for the runtime
  to be ready, not for the headset: its last lines say to bring the headset's browser to the front, and `status`
  tells when the headset streams.
- **`stop`** lists the processes it would stop and asks; `--yes` skips the question, and where there is nobody to
  ask (a script, a pipe) nothing is stopped without it. Run it without `--yes` first and read the list: the lines
  marked `service`, `runtime` or `helper` are the processes that will be ended, together with what one that
  outlasts the wait has started in the meantime (named under `killing:` when that happens). It signals the
  service to end, kills what is still there after `--wait` seconds (20 by default), then checks that the processes
  are gone, the runtime no longer answers and the headset's port is free. It exits 0 when nothing is left, 1 when
  something could not be stopped (named), 4 when nothing was attempted.

Only processes of the current user that are identified exactly are signalled: the service by its command line (the
entry point above run by Python, serving the same install directory, `~/.cloudxr` unless
`--cloudxr-install-dir` names another), its runtime, and what those started and kept in their process group. A
service of another user or of another install directory is listed and left alone; so is anything whose command
line merely contains the name, and a daemon the service started that detached itself (listed as `left running`).

Do not run `stop` or `restart` from a shell that the service itself started, or from a program it started: the
command never ends itself or anything it runs under, so there it stops nothing, says so, and exits 1. Use
another terminal.

Stopping or restarting the service while CaptureServer holds a capture session ends that session with an error:
begin capture again once the service is back. When started with real capture, `tools/start_system.py` says
whether a service is already running and names the command to stop or start it; it never stops one itself.

Not yet verified on hardware: the tool was run only against stand-in processes with the service's command line,
files and ports. Against a real service, on a station, these remain to be checked: `status` while it runs, with
and without a headset; `stop` of a service left by an earlier run, and that the GPU is free afterwards; `start`,
then the headset connecting; `restart` while CaptureServer runs.

## Both UIs

- The **capture/recording page** (`frontend/`) is always served once built; see
  [`frontend/README.md`](frontend/README.md) for its development setup and the live protocol it
  consumes.
- The **recordings browser** (`recordings_frontend/`) is an optional file browser over the
  recording output root — off by default (`EGOCAP_RECORDINGS_ENABLED=1` to enable), and it asks
  for the control token before it lists or serves anything. See
  [`recordings_frontend/README.md`](recordings_frontend/README.md).

## Camera delivery check

CaptureServer can test whether its LiveKit cameras deliver well enough to record. For every new capture session, once its sources have started, it joins the room as a subscriber, observes every offered camera at once for a measured window, and reports `checking`, `ready` or `unsuitable` (or `stale`, once a pass has aged out) in the session status. Its verdict belongs to that session and ends with it; a browser reconnect, a query or a repeated Begin does not run it again. The page shows the result whether or not a take is running, with a per-camera result and a "Run test again" button (not offered during a take). When the server reports a check, the backend refuses to start a take unless this session's result is `ready` for the cameras on offer, asks again after storage opens, and refuses if a camera has been republished on a different LiveKit track since the check; a result that ages out during a take does not stop it.

The check is off unless the `--livekit-streams` file names it, and it needs `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` in the server's environment (`tools/start_system.py --network-check` sets both up):

```yaml
livekit:
  # ...
  network_check: {window_s: 30}
```

To read the server's general status, including this check, without a capture session or any media connection:

```bash
python -m capture_server.status_report --url ws://127.0.0.1:8082          # readable
python -m capture_server.status_report --url ws://127.0.0.1:8082 --json   # the server's own payload
```

Every limit has a default (see `capture_server/network_check.py`); they are starting values that no healthy saved take has validated yet, so treat a pass as "no problem seen in this sample". The check covers the path from the camera to a decoder in the capture server. It does not test delivery to the recording host, recorder CPU or disk, or the browser preview, and it does not watch the connection after it ends.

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
| `EGOCAP_QC_CONFIG` | Path to a site's own capture-check thresholds, in place of the shipped defaults file. See [Capture checks](#capture-checks). |
| `EGOCAP_CAPTURE_SERVER_URL` | Where to connect for tracking/camera data. See [`frontend/README.md`](frontend/README.md). |
| `EGOCAP_DATA_DIR`, `EGOCAP_CALIBRATION_DIR` | Where configuration/calibration defaults live. See [`recording/README.md`](recording/README.md); the calibration files are made and installed with the [calibration tools](CALIBRATION_TOOLS.md). |
| `EGOCAP_STREAMS_STATE` | The file in which `tools/start_system.py` tells the backend it starts what each bridged camera is published as, rectification included. Not set by hand in normal use. See [`backend/README.md`](backend/README.md). |
| `EGOCAP_GLOVE_CALIBRATION_DIR` | The folder of the operators' glove calibration files, which must be the folder CaptureServer was started with (`--manus-calibration-dir`). `tools/start_system.py` gives both programs one folder (`--glove-calibration-dir`, by default `gloves/` under the calibration directory) in a run that asks for the glove plugin or names the folder, and none to a run without gloves. See [`backend/README.md`](backend/README.md#gloves). |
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
- **Capture goes away and comes back when Record is pressed, and the take is refused** — at a
  station with gloves this happens when a take is asked for by an operator whose glove calibration
  is not the one loaded: the backend restarts the capture session to load that operator's files,
  and the operator presses Record again once capture is back. Another operator's Record is refused
  meanwhile, and until capture has run for 3 seconds; the operator refused first is then served
  first, and a wait among several operators has no fixed bound. The same restart follows when the
  bytes of the loaded files are changed in the folder by hand. Capture restarted this way is asked
  for again when it does not come up or does not last; the capture attempt made at startup is not.
  Typing a name does not restart capture; see
  [`CALIBRATION_TOOLS.md`](CALIBRATION_TOOLS.md#glove-calibration). Not yet verified on hardware:
  this was run against mock capture only, where a restart takes about 10 ms, or about a second to
  stop and a second to start with the mock slowed down; how long it takes on a real station,
  whether the headset joins the next capture session by itself, and whether the times the backend
  waits suit a real station are not known.
- **Frontend dev server shows nothing / proxy errors** — the backend must already be running on
  the port `frontend/vite.config.ts` proxies to (127.0.0.1:8000 by default).
- **Recordings browser 404s** — it's off by default; set `EGOCAP_RECORDINGS_ENABLED=1`.
