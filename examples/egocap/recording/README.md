<!--
SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

SPDX-License-Identifier: Apache-2.0
-->

# recording

The recording module library: configuration I/O, episode storage/layout, video writers, QC and
studio/task-library lookups. A Python module library, not a runnable application — nothing here
is launched, it's imported, by the recording service (`recording_service/`) and the backend. See
the root [`README.md`](../README.md) for install, and [`../DESIGN.md`](../DESIGN.md) for how
this fits into the overall architecture.

This package never opens a physical camera or reads a device SDK directly — a camera is a JPEG
byte stream and tracking is a sample, both arriving over CaptureServer's own WebSocket protocol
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

`video_sources`/`numeric_sources` declare the *recorded dataset*, not how to open a device — no
device handle, index, or launcher path belongs in them. See
`egocap/config/data_recording/pico_manus_config.yaml` and
`egocap/stations/ego_stations.example.yaml` for populated templates.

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
are recorded as received, with no rectification applied.

`episode_layout.py` owns the on-disk layout: pending/final directory naming, studio/timestamp
routing (`assign_output`/`finalize_episode_dir` route each finalized episode to
`<eod_root>/<Studio>/<timestamp>/`, falling back to `_unmatched/` when the task description
matches no known studio), and the durable `write_json_atomic`/`write_yaml_atomic` primitives the
rest of the package's atomic writes build on.

`video_writer_backends.py` and `constants.py` are the local RGB video writer backends
(OpenCV/FFmpeg/NVENC) and shared recording-layout constants.

`episode_error_log.py`'s `log_episode_errors()` appends one JSONL record per QC/guardrail
failure to `<session_root>/errors.jsonl` — a tail-able, greppable record independent of the Zarr
store.

## Analytics — `egocap/analytics/`

- `station_status_log.py`'s `StationStatusTracker` is a per-station, per-day active/inactive
  time tracker: `toggle`/`set_state` persist to `<log_dir>/<date>.json`,
  `compute_totals`/`save_daily_log` produce the operator-facing daily activity JSON
  (`<station>_<date>_activity.json`).
- `day_report.py`'s `build_day_report()` lists a day's takes by session from the recording service's episode
  manifests, each with its disposition (kept, flagged, rejected, discarded, pending, recording) and duration, and totals
  them, optionally for a set of station names. It is what the backend's end-of-day report serves. Read-only.
- `count_daily_trajectories.py`'s `count_trajectories()`/`compute_station_data_breakdown()` walk
  `<data_dir>/<Studio>/<timestamp>/episode_*`, grouping by session and attributing each episode
  to the day it was actually recorded (not the session folder's own date, which can predate a
  midnight-crossing episode). A standalone library function for offline reporting — the backend
  and recording service do not call it.

## EOD session tooling — `egocap/eod/`, `egocap/data_processing/`

Library functions for session/episode metadata maintenance after the fact. The recording service calls
none of them; the backend's end-of-day correction (`POST /api/day-report/correct`) calls
`update_episode_task_description()` with a task only, and the rest is for offline callers:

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

## Data layout and format

What the recording service writes into each routed group:

```
<recording_root>/
├── <Studio>/
│   └── <YYYY-MM-DD-HH-MM-SS>/
│       ├── zarr.json              # dataset-level attrs
│       ├── config.yaml             # meta.egocap_station_name plus the source declarations time
│       │                           # alignment reads (video_sources/numeric_sources names and frame
│       │                           # types, recording defaults)
│       ├── head_camera_intrinsics.json, head_camera_extrinsics.json
│       ├── left_wrist_camera_intrinsics.json, right_wrist_camera_intrinsics.json
│       ├── wrist_calibration_offsets.json
│       ├── episode_0/, episode_1/, ...
│       └── ...
└── _unmatched/                    # descriptions matching no known studio
    └── ...
```

Calibration files appear only when present at `EGOCAP_CALIBRATION_DIR` (which always has a
resolved value, see above -- absence there is a skip, not a configuration requirement); the
service does not write a separate `data_check_config.yaml`.

The per-group `config.yaml` carries the source declarations time alignment reads (the
`video_sources`/`numeric_sources` names, frame types and recording defaults); a data-loading
pipeline's source-config reader that also needs per-source latency or other settings must have
them supplied separately, not read from the recorded output. A Zarr-to-LeRobot converter reads fixed,
hardcoded group paths instead: `pico_controller/{left,right,head}_pose_interp` and
`manus_glove/{left,right}_hand_pose_interp`. Renaming a wire stream is harmless as long as the
backend still maps it to the established recorded source name; renaming the recorded group
itself breaks conversion.

Recorded numeric sources, exactly as written by `backend/egocap_web/recording_adapter.py`:

| Source group | Field | Shape | dtype | Meaning |
| --- | --- | --- | --- | --- |
| `pico_controller` | `head_pose`, `left_pose`, `right_pose` | `(4, 4)` | `float64` | Homogeneous transforms. |
| `pico_controller` | `left_trigger`, `right_trigger` | scalar | `float64` | Analog trigger values. |
| `pico_controller` | `a_button`, `b_button`, `x_button`, `y_button` | scalar | `bool` | Controller buttons. |
| `manus_glove` | `left_hand_pose`, `right_hand_pose` | `(25, 4, 4)` | `float64` | Root-relative transform stacks, one per hand joint. |
| `manus_glove` | `left_hand_joint_valid`, `right_hand_joint_valid` | `(25,)` | `bool` | The native validity of each joint slot. An invalid slot is zeroed in the pose; only this mask tells it from a valid joint whose transform is zero. |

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

An interrupted take keeps the same evidence in its manifest, with the row counts so far. It stays `WRITING`
and recovery does not accept it, so that evidence is read from the manifest. A take left pending at `SEALED`
or `CHECKED` and recovered from its manifest writes the evidence flagged `restored_from_manifest`. Reading or writing diagnostics never blocks a
save or changes a take's disposition: when they are unavailable the block is missing or partial. Episodes
recorded before these fields existed have no `source_sequence` array, no joint validity and no `pipeline`
block; readers treat each as unknown (`EpisodeReader.has_joint_validity`, `tracking_skips()` returns `None`),
never as "nothing was omitted", and the integrity check still accepts them. A `manus_glove` row is omitted
entirely for a tick where either hand's wrist is untracked, never backfilled with a stale or fabricated zero
pose. The
OpenXR-to-this-skeleton hand-joint mapping is implemented but not yet validated against real
hardware (see `capture_server/README.md`'s "implemented but not exercised on hardware" note).

Calibration assets are copied into every session under their established filenames when
available: head camera intrinsics and extrinsics, left/right wrist camera intrinsics (wrist
cameras have no separate extrinsics file), and the wrist-to-hand `wrist_calibration_offsets.json`;
a session recorded without calibration present still produces valid video/tracking data, just
without those sidecar files.
