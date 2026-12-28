<!--
SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

SPDX-License-Identifier: Apache-2.0
-->

# recording

The recording module library: configuration I/O, episode storage/layout, video writers, QC,
station calibration and studio/task-library lookups. A Python module library, not a runnable
application — nothing here is launched, it's imported, by the recording service
(`recording_service/`) and the backend. See the root [`README.md`](../README.md) for install, and
[`../DESIGN.md`](../DESIGN.md) for how this fits into the overall architecture.

This package never opens a physical camera or reads a device SDK directly — a camera is a video
stream and tracking is a sample, arriving over LiveKit and CaptureServer's own WebSocket protocol
(not implemented here). CaptureServer, device SDKs, and any UI toolkit are all out of
scope for this package.

## Configuration — `egocap/core/config_io.py`

Schema-agnostic YAML load/save (`ConfigIO.load`/`save`, plus comment-preserving
`load_with_comments`/`save_with_comments` via `ruamel.yaml` when available, falling back to
plain `yaml` otherwise). `_get_default_config()` returns the recorded-dataset schema the
downstream data-loading and training-conversion pipeline requires:

```yaml
recording:
  data_dir: "~/egocap_data/recordings"
  record_fps: 60
  stream_fps: 60
  video_frame_type: RGBCameraFrame
  numeric_frame_type: NumericFrame
video_sources: []    # one entry per recorded camera: name, type, frame_type, latency
numeric_sources: []  # one entry per recorded tracking source: name, type, frame_type, latency
```

**Where recordings go.** This section describes `config_io.py`'s own library behavior, not the
backend's — the backend (`backend/egocap_web/app.py`) resolves its recording output root from
the deployment station YAML's `recording.data_dir` when configured, else the fixed development
default `./recordings`; it does not use `EGOCAP_DATA_DIR` for the output root. Within this
library's own generated-config path, an existing config file's `recording.data_dir` is used
verbatim; `EGOCAP_DATA_DIR` (default `~/egocap_data`) only fills in the generated default config
when no config file exists or it is empty. `EGOCAP_CALIBRATION_DIR` locates the calibration JSONs
and already has a default (`<data root>/calibration`, where `<data root>` is `EGOCAP_DATA_DIR`'s
resolved value — so the backend does read `EGOCAP_DATA_DIR` for this, just not for the output
root) — `EGOCAP_CALIBRATION_DIR` only needs setting when calibration lives somewhere else.
Calibration copying is best-effort either way: a file simply absent at that location is skipped
with a warning, recording still proceeds. Calibration files are optional unless the deployment
requires them: the web backend holds a station in use from recording over a missing file only while
its operator setting `require_calibration` is on (see [`backend/README.md`](../backend/README.md)).
The files are made and installed by the calibration tools
(see [`../CALIBRATION_TOOLS.md`](../CALIBRATION_TOOLS.md)).

`video_sources`/`numeric_sources` declare the *recorded dataset*, not how to open a device — no
device handle, index, or launcher path belongs in them. A video source's `latency` there is a
declared value for other tooling: the recorder takes nothing off a camera's times for it and the
time aligner does not read it. How far apart a station's cameras stamp their frames is measured
instead of typed: `tools/measure_camera_latency.py` reads a take in which the cameras filmed a
time code and installs `camera_latency.json` into the calibration directory, which every later
session copies (see [`../CALIBRATION_TOOLS.md`](../CALIBRATION_TOOLS.md#camera-latency)). See
`egocap/config/data_recording/pico_manus_config.yaml` and
`egocap/stations/ego_stations.example.yaml` for templates.

## Studio / task-library lookups — `egocap/studio/`

- `studio_lookup.py` — `build_description_to_studio()`/`known_studios_from_task_library_dir()`
  parse every CSV directly under one task-library directory (default `egocap/task_library/`,
  skipping `Summary.csv`) into a `{normalized_description: studio}` map and the set of known
  studio names; `lookup_studio()` resolves a free-text task description against it.
- `task_library_data.py` — `load_task_library()`/`lookup_task_description()`: the same CSVs,
  keyed by studio, for task-name-to-description lookup.
- `studio_path_names.py` — `sanitize_studio_dir_name()`/`canonicalize_studio_dir_name()`: turn a
  studio label into a safe directory segment and resolve it against a known spelling
  case-insensitively. `_unmatched` is the reserved fallback bucket for a description that
  matches nothing.
- `mid_train_data.py` — the CSV-backed "Mid Train" task/primitive/grasp lookup, a separate
  instruction mode from the diverse-language task library above; routes to a single `mid_train`
  studio folder.

No task-library CSV or grasp-thumbnail assets ship in this tree — these modules return empty
results against a missing directory rather than raising, which is not the same as the features
actually having data to work with. Provisioning real/fixture CSVs is a deployment's own step.

## Recording — `egocap/recording/`

`episode_store.py`'s `EpisodeStore` owns per-episode Zarr/MP4 storage: appending numeric rows
and video frames, and the dataset-level `studio`/Mid-Train `inverse`/`props` zarr attrs. Images
are stored as they are received; nothing in this package corrects one. What is received need not be
what the lens delivered: a camera that reaches the station through the camera bridge is recorded as
the bridge publishes it, which is corrected (rectified) when the launcher applied the station's
rectification plan to its stream. A session recorded in such a run says so in its files: the
corrected camera's intrinsics file describes the recorded, corrected pictures, the lens they were
corrected from is kept beside it under a lens name, and `rectification.json` names the corrected
cameras with everything that was done. The session files that record the correction are written by
the web backend, and arrive with the backend change that can write a plan. A rectified copy of a
take can also be written offline, outside the recording, by `tools/calibrate_station.py rectify`. See
[`../CALIBRATION_TOOLS.md`](../CALIBRATION_TOOLS.md#what-is-recorded).

`aligned_writer.py` writes the time-aligned copy of a kept episode into a session of its own. It
pairs each picture with the tracking of the moment the picture shows: when the head-camera
extrinsics file the session carries states the camera's lag (`camera_latency_s`, found by the
headset calibration), that lag is taken off the times of every camera of the episode before
anything is paired, moved by what the recorder's tracking latency has changed by since the lag was
measured when the file states that too. An aligned episode that had a lag taken off says how much
in the take's own `latency` attribute, which holds seconds per name: beside the recorder's entries,
one per source it took a latency off, the aligned episode has `camera_lag`, the seconds taken off
every camera's times. The aligned layout gains no attribute for it; the cameras the lag came off,
the file it was read from and the values it was made from (`camera_latency_s`,
`tracking_latency_s` and the latency the take was recorded under) are written to the aligner's log
at INFO. Its `valid_timestamps` are then the index frames' recorded times less `camera_lag`, the
moments the pictures show on the tracking's time base, while each camera's own `capture_time`
stays as recorded. When the session also carries `camera_latency.json` with a figure for the
head camera and, from the same run, one for another camera of the take, and the session's own
`camera_roles.json` names the first as its head camera and the other in a wrist role, the
difference of the two comes off that camera's times besides, and the episode's `latency` gains `camera_lag/<camera>`,
all that came off that camera; `camera_lag` is then stated even when it is zero. The head
camera's own measured figure is never taken off: its lag against the tracking is the extrinsics
file's alone. A session without `camera_latency.json` is aligned as it always was. An episode whose `latency` has no `camera_lag` was aligned on its recorded
times: its session had no such file, or one that cannot be read, states no usable lag, or does not
say it was made with this project's tracking; the aligner's log says which, as a warning. Such an
episode stays as it is when the session's file is repaired afterwards: an aligned episode is never
replaced, so the lag comes off only when the take is aligned again into a session that does not
hold it yet (`tools/align_episode.py`). A take whose `latency` already has an entry of that name is refused. An
episode whose session states a lag for a stated tracking latency, while the take does not say which
latency it was recorded under, is refused. The session's calibration files, the lens files and
`rectification.json` among them, are carried into the aligned session as they are, and so is
`camera_roles.json`, the session's record of which camera filled each role. See
[`../CALIBRATION_TOOLS.md`](../CALIBRATION_TOOLS.md#camera-lag-in-aligned-takes). A session file written in a
layout newer than this software reads raises `NewerLayoutError`, and the aligner tool
(`tools/align_episode.py`) exits with a status of its own for it: 0 aligned, 1 refused for good, 2 the
manifest could not be read, 3 a newer build is needed. The background aligner marks a take refused only for
1, so a take refused under 3 is aligned once the software is updated. For 2, 3 and a child that was stopped
it records a failed attempt beside the copies instead, tries the take again after a growing wait, and stops a
child that runs past its time limit; the states an operator sees, and "Align again", are described in
[`../README.md`](../README.md#time-aligned-copies) and
[`../backend/README.md`](../backend/README.md#time-alignment). `calibration.provenance.newer_layout()`
names a layout this build cannot read, however the number is written, and one beyond `LAYOUT_CEILING` as
far newer than any it knows.

`episode_layout.py` owns the on-disk layout: pending/final directory naming, studio/timestamp
routing (`assign_output`/`finalize_episode_dir` route each finalized episode to
`<eod_root>/<Studio>/<timestamp>/`, falling back to `_unmatched/` when the task description
matches no known studio), and the durable `write_json_atomic`/`write_yaml_atomic` primitives the
rest of the package's atomic writes build on. It also owns `SessionLock`, the exclusive hold on a
session directory. For as long as a session is held its lock file is rewritten about once a second,
so a reader the lock itself does not reach (another machine on a shared recordings folder) can tell
an open session from an abandoned one by looking twice, without clocks that agree. The holder
watches its own marker: `silence()` says how long it has not been written once that reaches the
reader's 2.5 s, and a marker write that fails is tried again every second. `SessionHold` is the same
lock for a writer that is not a recorder (a correction of a closed session's labels): it keeps
recorders out, has no marker of its own and writes nothing, so the lock file keeps what its last
recorder wrote and a reader never takes the hold for a recorder once it is released. A write that fails with no
file named by the system is given the name of the file being written (`naming_the_file`), which is
what lets a failure be placed on the recordings disk or not.

`video_writer_backends.py` and `constants.py` are the local RGB video writer backends
(OpenCV/FFmpeg/NVENC) and shared recording-layout constants.

`episode_error_log.py`'s `log_episode_errors()` appends one JSONL record per refused take to
`<session_root>/errors.jsonl` — a tail-able, greppable record independent of the Zarr store. The
recording service is its one caller: a take interrupted while it was recorded gets a `live_abort` line,
and a take the checks after it flagged, quarantined or rejected gets a `data_check` line with the
checks' reasons, written when the verdict is made (a take judged after a restart included). A kept take
writes nothing, a take is not written twice for the same verdict, and a line that cannot be written is
a warning that changes nothing about the take.

- **What a line says.** `episode_id` is the take's index within its session (the `N` of `episode_N`) and
  `episode` the recorder's own name for it. `verdict` is what the checks decided (`flagged`,
  `quarantined`, `rejected`) or `interrupted`, not what finally became of the take: a quarantined take
  whose move failed and that was then discarded keeps its `quarantined` line. A path under an absolute
  recording output is written from the output's root; other text of a reason is the recorder's own.
- **What is not logged.** Only the checks' verdicts and live interruptions are. A take retained for another
  reason (a write that failed at its stop, a seal that failed, a check that could not run) writes no line;
  a take whose check could not run gets its line when a recovery judges it.
- **Where it stays.** On the station: the log is not uploaded, not copied beside the time-aligned copies,
  and not shown in the recordings browser. A calibration asset may not be named `errors.jsonl`, in any
  case: it would be frozen and uploaded with the refusal lines appended to it.
- **What it is written to.** A regular file only: a link, a pipe or a directory in its place is refused
  with a warning. Only the end of the file is read to tell a repeat, so a damaged or cut-short line
  costs that line alone.

`capture_qc.py` judges a finished take from its recorded timestamps and values. Its camera rate rule
asks two things of each camera with the same ratio: the rate over the camera's own frames, once they
span ten frame intervals, and the number of frames against what a take of that length holds less
three intervals, in a take of thirteen intervals or more (`frames_needed`). A take too short for both
is not judged.
`capture_qc_policy.py` reads the thresholds it judges by: the documented defaults in
`egocap/config/data_check/data_check_config.yaml`, with a station's own changes applied over them. Each
key is validated by name, type and range, and an unknown one is refused. See
[`recording_service/README.md`](recording_service/README.md) for every check and what it decides, and
the example's [`README.md`](../README.md#capture-checks) for what an operator sees.

## Calibration — `egocap/calibration/`

Camera intrinsics under OpenCV's radial-tangential (`pinhole`) or `fisheye` lens model, the head
camera's position on the headset, the controller-to-glove wrist offset, and installing the results
into the station's calibration directory; the rule for a stored camera lag, which the glove tool
and the time aligner share; and rectification: the gates on a calibration, the plan of a corrected
picture from an explicit geometry and oversample, the remap table file the camera bridge's GPU step
loads, and the offline corrected copy of a take. The backend's calibration tools,
`tools/calibrate_station.py` and the launcher (`../tools/start_system.py`) are built on it. What each
module does, the limits it applies and how an operator uses the tools are in
[`../CALIBRATION_TOOLS.md`](../CALIBRATION_TOOLS.md).

## Analytics — `egocap/analytics/`

- `station_status_log.py`'s `StationStatusTracker` is a per-station, per-day active/inactive
  time tracker: `toggle`/`set_state` persist to `<log_dir>/<date>.json`,
  `compute_totals`/`save_daily_log` produce the operator-facing daily activity JSON
  (`<station>_<date>_activity.json`).
- `day_report.py`'s `build_day_report()` lists a day's takes by session from the recording service's episode
  manifests, each with its disposition (kept, flagged, quarantined, rejected, discarded, pending, recording), duration,
  the findings that decided it and its warnings, and totals them, optionally for a set of station names. It is what
  the backend's end-of-day report serves, which words the findings through its `describe` hook. Read-only.
- `count_daily_trajectories.py`'s `count_trajectories()`/`compute_station_data_breakdown()` walk
  `<data_dir>/<Studio>/<timestamp>/episode_*`, grouping by session and attributing each episode
  to the day it was actually recorded (not the session folder's own date, which can predate a
  midnight-crossing episode). A standalone library function for offline reporting — the backend
  and recording service do not call it. A session's `studio` is the label the session states, which a
  correction can change without moving the folder; the session's key stays its folder.
- `egocap/studio/session_studio.py`'s `session_studio()` is the one reader of a session's studio: its
  root group's `studio`, else `meta.studio` of its `config.yaml`, else the fallback the caller gives
  (the name of the studio folder, for a session that states none).

## EOD session tooling — `egocap/eod/`, `egocap/data_processing/`

Library functions for session/episode metadata maintenance after the fact. The recording service calls
none of them; the backend's end-of-day correction (`POST /api/day-report/correct`) calls
`update_episode_task_description()` with a task only, its studio correction (`POST /api/day-report/studio`)
calls `plan_session_studio()` and applies the plan (`update_session_studio()` is the two in one call), and the
rest is for offline callers:

- `eod_studio_session_move.py`'s `relocate_session_to_canonical_studio()` moves a session folder
  from `_unmatched/` (or a mis-filed studio) to its canonical `<eod>/<Studio>/<timestamp>/`
  location when the operator corrects the Studio metadata after the fact;
  `refresh_session_egocap_zarr_aggregates()` recomputes `num_episodes`/`episode_lengths`/
  `total_data_time_hours` from the session's finalized episodes.
- `update_episode_task_description.py`'s `update_episode_task_description()` updates
  `task_description`/`task_name`/`studio` on a range of episodes, optionally relocating the session
  first. An episode's `instruction_language` follows its `task_description`. The dataset-level task
  (Zarr attrs and `config.yaml`'s `meta`) changes only when the range covers every finalized episode,
  so correcting some takes does not relabel the rest; `config.yaml` is replaced atomically. A range covers
  at most 10,000 episodes; a longer one is refused before anything is read.
- `update_session_studio()` relabels the studio of a whole session where it lies: on every finalized
  episode, on the root group when the session has one, in `config.yaml` and on the time-aligned copy.
  It moves, renames and creates nothing, touches no task and no manifest, and leaves a session with no
  finalized episode as it was. It is `plan_session_studio()` followed by the plan's `apply()`. The plan
  reads every file that carries the label and checks each can be rewritten, and raises `RelabelError`
  there with nothing changed and the take named. `apply()` writes the episodes, then the session's own
  label, then `config.yaml`, then the same of the copy; a write that fails puts back what was written,
  byte for byte, and `RelabelError.left_changed` names any that could not be put back. What was written
  and what was put back are read from the files: a label counts as written from the moment its write
  begins, and one counts as put back only when the file holds what was found. The stored name is one
  plain word in one Unicode form (`stored_studio_name()`).
- `update_episode_task_description()` is checked whole and put back in the same way, over the same
  files, before it calls `on_session_task_change`; it raises `RelabelError` or `SessionConfigError`.
- Both corrections replace each metadata file by a file of the same mode and sync the file and its
  directory, and write `config.yaml` as the recorder writes it, with text outside ASCII escaped. A
  `config.yaml` that cannot be read or is not a mapping raises `SessionConfigError` before anything is
  written, and one that is there and is not rewritten raises instead of being passed over.
  `remove_interrupted_writes(zarr_root, now=None)` removes the temporary files a correction that was
  killed part-way left in the session, its episodes and its copy, once they are older than a minute
  (`STRAY_MIN_AGE_S`): a younger one may belong to a writer at work. One it cannot remove is left and
  logged. The caller holds the session's lock.
- A caller must not run either correction on a session that holds a take still to be filed by, or into,
  what is being corrected (unsettled, with a studio in its manifest and no assignment yet, or with an
  assignment that names the group being corrected): the recording service files a kept take by the
  studio and task its manifest froze, and refuses a group whose labels differ. A caller that really
  changes a routed group's studio or whole task also calls `egocap.recording.route.forget_group()`
  under the session's lock, so a later take of that session claims a fresh group.
  `episode_layout.scan_session()`, which `scan_manifests()` reads through, reports a sidecar it cannot
  list, a record that is JSON and no record, a record that cannot be opened and a record written for
  another session as problems, never as no take. Each line is in fixed words (`episode_3.json: the file
  cannot be read`, `the take records cannot be listed`): the record's file name and nothing the parser
  or the system said, with no path.

## Not yet verified on hardware

Run on synthetic sessions and rendered pictures only, with no recorded episode and no device:

- `update_session_studio()` and `session_studio()`, on sessions built in the tests and, through the backend's
  routes, on sessions a recording service wrote with one numeric source. Never on a session with recorded video,
  and the syncing of a replaced file was counted, not tried against a power cut. A correction killed
  part-way leaves two studios, or part of a task correction, until the next correction of the session
  completes it; no file is truncated.
- The live check's implied camera offset and lag (`calibration/live_check.py`), on rendered scenes only: the
  noise of a real headset's tracking, which decides how soon the views pin them, is unmeasured.
- What the calibration files state of how they came to be (`calibration/provenance.py`), on synthetic solves; no
  reader outside this repository was run against a file that carries the added keys.
- The live check of an installed head-camera calibration (`calibration/live_check.py`), on rendered boards and
  written-out head tracks.

## Data layout and format

What the recording service writes into each routed group:

```
<recording_root>/
├── <Studio>/
│   └── <YYYY-MM-DD-HH-MM-SS>/
│       ├── zarr.json              # dataset-level attrs
│       ├── config.yaml             # meta.egocap_station_name plus the source declarations time
│       │                           # alignment reads (video_sources/numeric_sources names and frame
│       │                           # types, recording defaults), and produced_by: the software
│       │                           # that opened the session
│       ├── head_camera_intrinsics.json, head_camera_extrinsics.json
│       ├── left_wrist_camera_intrinsics.json, right_wrist_camera_intrinsics.json
│       ├── wrist_calibration_offsets.json
│       ├── rectification.json      # only when the run corrected a camera's video
│       ├── head_camera_lens_intrinsics.json   # only for a camera whose video was corrected;
│       │                           # likewise left_wrist_... and right_wrist_camera_lens_intrinsics.json
│       ├── episode_0/, episode_1/, ...
│       └── ...
├── _unmatched/                    # descriptions matching no known studio
│   └── ...
└── _quarantine/                   # takes the capture checks marked bad, on a station with quarantine on
    └── <session>/
        └── episode_<N>/           # <N> is the take's index in its session, which itself never moves
```

Calibration files appear only when present at `EGOCAP_CALIBRATION_DIR` (which always has a
resolved value, see above -- absence there is a skip, not a configuration requirement); the
service does not write a separate `data_check_config.yaml`. In a run whose capture stack corrects a
camera's video the web backend supplies required assets for it: `rectification.json`, the
corrected camera under the role's intrinsics file name, and the station's lens file under the
role's lens name. A session is not opened without them, and a session that has no
`rectification.json` holds no corrected video.

The per-group `config.yaml` carries the source declarations time alignment reads (the
`video_sources`/`numeric_sources` names, frame types and recording defaults); a data-loading
pipeline's source-config reader that also needs per-source latency or other settings must have
them supplied separately, not read from the recorded output. A Zarr-to-LeRobot converter reads fixed,
hardcoded group paths instead: `pico_controller/{left,right,head}_pose_interp` and
`manus_glove/{left,right}_hand_pose_interp`. Renaming a wire stream is harmless as long as the
backend still maps it to the established recorded source name; renaming the recorded group
itself breaks conversion.

`config.yaml` also states the software that opened the session, written once when the session is opened
(`egocap/recording/produced_by.py`):

```yaml
produced_by:
  software: egocap
  version: 0.1.0        # the installed version, as calibration files state it; "unknown" when not installed
  revision: 3f2a...     # the full commit id, when the software runs from a git checkout; null otherwise
  modified: false       # true when a tracked file of that checkout differs from the commit; null when unknown
```

- `revision` is `null` when no revision could be stated, and none is ever guessed. The reasons:
  - the software does not run from a git checkout (an installed package);
  - the file it runs from is not tracked by the checkout around it (an environment inside some checkout);
  - git is not installed;
  - git refuses the checkout (one owned by another user, for one) or fails in any other way;
  - git did not answer within a few seconds;
  - the session was opened before git had answered (see below).
- `modified` looks at tracked files only; a file git does not track is not seen. It is `null` with no
  revision, when git gave the commit and could not say the rest in time, and when the checkout moved to
  another commit while git was being asked: the changes read then are not this commit's.
- git is asked once in the life of a process, on a thread of its own that starts when the first recording
  service is made, never per take. Opening a session only reads that answer and never waits for it: a
  session opened before git has answered states the software and its version with `revision: null`, and
  a later session of the same process states the revision. A checkout changed while the process runs is
  not seen until the next start.
- git's own environment variables (`GIT_DIR`, `GIT_WORK_TREE` and their like) are not passed on to the
  question, so it is always about the checkout the software lies in.
- A routed group's `config.yaml` is the copy made from the session that first filed a take into it.
- A session recorded before the record existed has no `produced_by`; `produced_by.read()` gives `None`
  for every field of it, and nothing that reads `config.yaml` requires the key. Take manifests
  (`.recording/episode_<N>.json`) do not carry the record.

Recorded numeric sources, exactly as written by `backend/egocap_web/recording_adapter.py`:

| Source group | Field | Shape | dtype | Meaning |
| --- | --- | --- | --- | --- |
| `pico_controller` | `head_pose`, `left_pose`, `right_pose` | `(4, 4)` | `float64` | Homogeneous transforms. |
| `pico_controller` | `left_trigger`, `right_trigger` | scalar | `float64` | Analog trigger values. |
| `pico_controller` | `a_button`, `b_button`, `x_button`, `y_button` | scalar | `bool` | Controller buttons. |
| `manus_glove` | `left_hand_pose`, `right_hand_pose` | `(25, 4, 4)` | `float64` | Root-relative transform stacks, one per hand joint. All zero on a row kept while that wrist was untracked (a glove that still reports its raw sensors); alignment never blends such a row with a tracked one and takes the nearer of the two instead. |
| `manus_glove` | `left_hand_joint_valid`, `right_hand_joint_valid` | `(25,)` | `bool` | The native validity of each joint slot. An invalid slot is zeroed in the pose; only this mask tells it from a valid joint whose transform is zero. |
| `manus_glove` | `left_sensor_pose`, `right_sensor_pose` | `(5, 4, 4)` | `float64` | Whenever the session runs the `manus` plugin. Raw fingertip-sensor transforms in the Manus SDK frame, thumb to little finger; all zero when none were reported. Time alignment never blends a reported stack with an unreported one: it takes the nearer sample. |
| `manus_glove` | `left_sensor_count`, `right_sensor_count` | scalar | `int64` | With the sensor transforms: how many sensors that glove reported on the row, 5 or 0. A reported sensor whose value could not be used (a non-finite number, or a quaternion that is no rotation) is all zero in its slot of the three fields beside this one and does not lower the count: the zero slot is what says it has no value. Time alignment takes the nearest row's count. |
| `manus_glove` | `left_sensor_position`, `right_sensor_position` | `(15,)` | `float64` | With the sensor transforms: the same five sensors' `x, y, z` as the glove sent them, thumb to little finger, in metres in the Manus SDK frame (not relative to the wrist, no axis change); all zero when none were reported. Aligned like the transforms. |
| `manus_glove` | `left_sensor_orientation`, `right_sensor_orientation` | `(20,)` | `float64` | With the sensor transforms: the same five sensors' quaternions as sent, each `[w, x, y, z]`, same order and frame; all zero when none were reported, so a zero quaternion means "not reported". Time alignment turns each along the shorter arc at unit length, and takes the nearer row where one of the two was not reported. |

The raw sensors are not an option: a session that runs the `manus` plugin always asks CaptureServer for them and
records every sensor field above. `EGOCAP_MANUS_DATASETS` selects nothing; a set value is logged once as ignored
and can be removed. Takes on disk can have two other glove layouts: the hands alone, and the hands with the
sensor transforms and counts but no position and orientation fields. Such a take is not rewritten, and one left
waiting is finished with the fields it was written with (`ServiceConfig.earlier_layouts`). A time-aligned copy
holds each sensor field on the kept frames as `<field>_interp`, e.g. `manus_glove/left_sensor_position_interp`,
in place of the raw array.

Both groups carry `capture_time`/`receive_time` as seconds (converted from CaptureServer's
nanosecond timestamps) and `source_sequence` (int64), the producer's own count for that row, or
`-1` when it gave none. Tracking rows share the sequence of the tracking frame they came from, so
a gap in `manus_glove` may be a tick the validity gate dropped, not a loss. Camera groups each
have a matching `.mp4`, plus capture time, receive time, sequence and intrinsics when provided.
A kept take's attributes also carry `capture_session` (the capture session's clock, configuration,
streams and device status, listing what the protocol does not report) and its `pipeline` block. Every
count starts at zero when the take begins, so items offered before it are in no count:

- `ingress`: `offered` and `rejected` raw items, in total and `by_source` with their `unit`
  (`tracking_frames` or `camera_frames`; one tracking frame yields zero to two rows), `rows` accepted
  and dropped per recording source, and `failed_items` whose conversion or submission raised. Rows
  written are in the episode's sealed counts.
- `livekit_receiver`: the receiver's loss counters since the take began, when media comes through LiveKit.
- `tracking_skips`: ticks on which a hand produced no `manus_glove` row, as runs
  `[first_sequence, last_sequence, left_reason, right_reason, ticks]` of consecutive tracking sequences,
  with totals per side and reason. Reason codes: 1 wrist invalid, 2 non-finite pose, 3 malformed hand
  fields; 0 means that side had a pose and the row was omitted because the other side had none. A missing
  tracking sequence that no run covers is a gap of unknown cause.
- `status`: `complete`, `partial` (a stage's counters or the LiveKit timing could not be read, or the take was interrupted) or
  `unavailable`; `unavailable` lists the stages that could not be read and `interrupted` gives the reason.

The attributes of a take the capture checks marked bad carry the same facts, whether it was set apart in
quarantine or kept and flagged. The configuration is CaptureServer's own form, so it names the glove
calibration files the session was started with (a file is named after its operator, whom the take names
already); a viewer of the page is told only that a file is loaded.

An interrupted take keeps the same evidence in its manifest, with the row counts so far. It stays `WRITING`
and recovery does not accept it, so that evidence is read from the manifest. A take left pending at `SEALED`
or `CHECKED` and recovered from its manifest writes the evidence flagged `restored_from_manifest`. Reading or writing diagnostics never blocks a
save or changes a take's disposition: when they are unavailable the block is missing or partial. Episodes
recorded before these fields existed have no `source_sequence` array, no joint validity and no `pipeline`
block; readers treat each as unknown (`EpisodeReader.has_joint_validity`, `tracking_skips()` returns `None`),
never as "nothing was omitted", and the integrity check still accepts them. A `manus_glove` row is written
for a tick where both hands' wrists are tracked and, in a session that runs the `manus` plugin, for any tick
where a glove reports its raw sensors; on such a row a hand without its wrist frame has zero pose and no valid
joint slots, never a stale pose. Any other tick has no `manus_glove` row. Where the gloves are required, a
take needs a row with a pose for both hands: one whose rows all lack a hand is rejected by the integrity check
like one with no glove row. The
OpenXR-to-this-skeleton hand-joint mapping is implemented but not yet validated against real
hardware (see `capture_server/README.md`'s "implemented but not exercised on hardware" note).

Calibration assets are copied into every session under their established filenames when
available: head camera intrinsics and extrinsics, left/right wrist camera intrinsics (wrist
cameras have no separate extrinsics file), and the controller-to-glove wrist offsets,
`wrist_calibration_offsets.json`;
a session recorded without calibration present still produces valid video/tracking data, just
without those sidecar files. A session's intrinsics file describes the video the session holds. For
a camera recorded as received that is the station's lens calibration. For a camera listed in the
session's `rectification.json` the recorded pictures are corrected ones, and the session's
intrinsics file for that role is the corrected camera, a pinhole camera without distortion; the
lens the pictures were corrected from is in the role's lens file
(`head_camera_lens_intrinsics.json`, `left_wrist_camera_lens_intrinsics.json`,
`right_wrist_camera_lens_intrinsics.json`), which does not describe the recorded pictures.
