<!--
SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

SPDX-License-Identifier: Apache-2.0
-->

# Ego Capture UI scope, layout, and code-quality standard

## Repository boundary

Keep Ego Capture UI work under `examples/egocap/`. Follow the
[root preflight](../../AGENTS.md). Shared repositories and outside configuration,
including CI, are read-only. If a specific external change is needed, explain its
path and purpose and obtain explicit authorization first. Plans and dependencies
grant none. Never duplicate files outside this tree.

Keep internal-only names out of all content, filenames, identifiers and commit messages.
Ask before using a term of uncertain public status.

## Derived output never touches the raw recording

- Keep raw sessions read-only. Resolve links **before writing**. Reject output
  equal to, inside or containing the raw tree. Never replace an existing episode.
- Only copy kept takes that passed capture checks. Use
  `egocap.analytics.day_report.take_disposition` via
  `rectified_copy.recorded_outcome`. A directory name proves nothing.
  Only the recorder writes under `_quarantine`.
- Keep recorder records, session configuration and calibration out of sibling
  copy folders such as `_aligned` and `_rectified`. Exclude new copy kinds from
  daily counts by name. Only time-aligned copies are eligible for upload.
- Revalidate calibration limits when the aligner reads a session copy.
  Aligned video links in staging and output are recognized only through
  `upload_plan._aligner_names` and `aligned_writer.staging_prefix`.
  Upload holds other second names. Copy instead or extend that rule with tests.

## Upload values never enter the tree

Read [UPLOAD.md](UPLOAD.md) for the operator workflow.

- Never include station storage addresses, buckets, folders, keys or settings files
  in source, tests, docs, logs, replies, recordings, reports, arguments, environment
  or commit messages. Use reserved examples only (`storage.example.com`,
  `example-bucket`). Generate test values at runtime and contact only the
  in-process stand-in (`tests/support/s3_stand_in.py`).
- Keep settings only in the current login's config directory
  (`backend/egocap_web/upload_settings.py`) and the key only in the OS keychain
  (`upload_keychain.py`). No station fields, environment overrides, flags or defaults.
- Use `upload_text.py` for operator text and `uploadFailure(error)` on the page.
  Never expose storage/client messages, object names or raw errors.
- Require the upload leak hook and run `python3 tools/upload_leak_scan.py`
  separately before pushing. Report file, line and rule only. Only a public
  or invented address falsely identified as an endpoint may use
  `leak-scan: allow-address` on that line. Never exempt station values, settings
  files, credential shapes, addresses containing logins or object-store addresses.
- Accept typed storage settings and keys only in the uncontrolled inputs of
  `frontend/src/UploadEntryForm.tsx`. Offer and render it only when both backend
  `at_station` and local page address `typedHere` hold. Never display imported
  settings. Keep typed values out of React state, web storage, URLs, logs and
  errors. Require `uploadNothingKept.test.tsx`.
- Build every secret input, including the control token and key, with
  `secretBoxProps` in `frontend/src/secretBox.ts`. Never duplicate its attributes.
  Keep key inputs unnamed. Never put a password input for a key inside a
  `<form>`, even on fallback browsers.

## Human testing before merge

Report the exact tested revision, local changes, actual results and remaining
limits. Prepare or update a PR only when authorized. Never merge or enable
auto-merge until the user has personally tested the change and explicitly
approved merging. Automated passes cannot authorize a merge.

## One project, one `pyproject.toml`

Keep one `pyproject.toml`, `uv.lock` and `.venv` at the example root. Each
subpackage keeps its importable directory and shares dependency resolution.
Keep all Python tests under top-level `tests/` with one discovery configuration.
Neither `recording/egocap` nor `recording/recording_service` may import
`capture_server` or `egocap.capture`. Preserve
`tests/recording_service/test_dependency_boundary.py`.

## Run the tests yourself

Own verification for every change. Run the full checklist before reporting ready
and before opening or updating an MR. Rerun immediately after **each** code
change under recording (including the service), capture_server, backend or
frontend. Never omit backend and UI checks for backend or frontend work.

From this directory run `uv sync --extra dev` (Python 3.12). Use a full
checkout for the relative Manus calibration dependency. No second checkout
or physical station is needed for the mock suites. Install ffmpeg on PATH and
Node/npm (Node 22.18+ for recordings browser tests). The backend page fixture
builds that browser with npm. See [installation](README.md#install).

| Scope | Full check from the example root |
| --- | --- |
| Recording | `uv run pytest tests/recording -q --cov=recording/egocap --cov-branch --cov-fail-under=100` |
| CaptureServer | `uv run pytest tests/capture_server -q --cov=capture_server/capture_server --cov-branch` |
| Recording service | `PYTHONPATH=../.. uv run pytest tests/recording_service -q --cov=recording/recording_service --cov-branch` |
| Backend | `uv run pytest tests/backend -q` |
| Tools | `uv run pytest tests/tools -q` |
| Shared test helpers | `uv run pytest tests/support -q` |
| Main UI | `(cd frontend && npm ci && npm run lint && npm run test)` |
| Recordings browser | `(cd recordings_frontend && npm ci && npm run lint && npm run test)` |

- If the recordings browser's `node --test tests/` fails to resolve the
  directory, record that failure and run `node --test 'tests/*.test.mjs'`
  from `recordings_frontend/`. Confirm that the glob covers every test file.
- The recording service suite imports `data_quality_toolkit` during collection,
  even without the optional writer. Keep `PYTHONPATH=../..` for both runs.
  For Human-1M writer tests, run `uv sync --extra dev --extra human1m` first
  and keep ffmpeg and ffprobe on PATH.
- Check each package's coverage target separately. Recording requires 100%.
  Report the other branch coverage results separately and retain applicable
  package gates. The commands above specify no other numeric floor. Never
  substitute an aggregate. Use distinct `COVERAGE_FILE` paths for concurrent runs.
- Report failures and skips. Real recording and service tests need an episode
  at `EGOCAP_REAL_EPISODE` or are **SKIPPED**. Full acceptance requires
  [replay](recording/tools/replay_episode.py). Set `egocap` to the absolute
  path of `examples/egocap`. From outside that directory, run
  `"$egocap/.venv/bin/python" "$egocap/recording/tools/replay_episode.py"`
  with a separate output root and manifest. Verify unchanged input hashes.
  Mock or partial runs do not qualify.

## Code quality

Write for maintainers without project history. Document the purpose of every
production function, method, class and public property with a docstring. Tests
may use clear names and assertions instead. Comment every logical block briefly
with the reason for its validation, branch, loop, I/O, mutation or ownership and
concurrency constraint. Keep functions focused, nesting shallow, names clear
and public APIs small. Pass dependencies explicitly.

## Before reporting a change ready

- Check the intended base diff, new files and path, installation and dependency
  references. Before pushing, scan the full diff, new files and commit messages
  for internal terms, credentials, machine addresses and storage details.
  Resolve every finding before proceeding.
- Run local `ruff check` and `ruff format` with this project's config before
  every commit. Keep generated backend test recordings out of the index.
  Also run the [root CI-equivalent hooks](../../AGENTS.md) after staging.
- Verify README hunks against what the branch actually ships. Keep settings
  on main free of imports or active services from unmerged dependencies.

## Settings and catalog verification

- Preserve each interface's task field in fixtures and submissions. Settings
  expose `task_description`. Recording commands use `task_details`.
  Inject non-UTF-8 directory entries in catalog tests because macOS refuses
  their creation.
- Bound mutation streams before JSON parsing even without a reliable Content-Length.
  Return only deliberate public errors.
- Move, contain and restore dialog focus. Modal ownership suppresses all recording
  keyboard and voice commands regardless of focus.

## A recording's location and declarations are frozen with it

For session design read [DESIGN.md](DESIGN.md).

- Never relocate sessions marked by recording-service manifests and ownership
  stamps. Update studio metadata in place through the correction rules below.
  Unmarked legacy sessions may move. Read studio via
  `egocap.studio.session_studio`, never folder names.
- On reopen, reject changed source declarations clearly without rewriting
  `config.yaml`. Never record without declarations. For session files introduced
  later use `in_configuration=False` in `app.py`'s `_OUTSIDE_CONFIGURATION`.
  Test recovery of a take already waiting before the addition.
- Keep cancellation-critical work such as notifying the aligner of a kept take
  inside the owned operation task, before the awaited result returns.
- Never correct a task or studio while a take awaits filing by or into it.
  This includes an unsettled take with a studio in its manifest but no assignment,
  or one assigned to the affected group. File kept takes by frozen manifest labels.
  Preserve `assign_output` checks. Corrections never write manifests.
- Hold the recorder's session lock through correction checks and writes. Drop
  the route on actual changes to the routed group's studio or entire task.
  On failure restore labels or name any unrestored ones from disk. Notify the
  uploader via `takes_changed` after finalized file changes, including partial failure.
- Closed-session writers use `OutputScan.held_closed` through
  `hold_closed_session` and `takes_left_behind` for open and waiting state.
  Hold via `SessionHold`, never `SessionLock`. Only recorders write beats.
  `scan_session` alone reads session take records.
- `opens_sessions=False` must remain read-only even during takes. Never write,
  copy, note a session opening or require files from a reopened session.

### Admission and background work

- Operator lines and refusals exclude paths and parser, interpreter or system
  text. Only deliberate operator refusals such as readiness or gate sentences
  pass through as `TakeHeld`. Never pre-query readiness to extract a sentence
  before `start_episode`. Its `before_take` may change readiness.
- Stop competing work at `on_episode_starting`, before the first wait including
  `before_take`, and while `take_asked_for` is pending. All such jobs including
  correction, upload and glove offset preparation and fitting consult
  `app.py`'s `take_holds_background_work`.
- Use `setup_checks.short_of_room` for both the disk limit and wording.
  When the backend blocks capture, repeat the capture monitor's `doing`
  sentence unchanged in checklists, readiness and tool refusals.
- Judge required devices by delivery using the capture session's reason.
  An unread degraded reason blocks recording. Calibration takes depend only on
  recorded devices in `calibration_service.TOOL_DEVICES`, including station and
  glove checks. Holds for takes without gloves concern the session alone.
- Always leave video rooms in `finally`. Log leave errors without failing the
  take or shutdown.

### Upload planning and recovery

- Include only recorded session files beside takes. Add files via
  `calibration_assets`. Send them only to task folders with a recorded
  successful take upload (`UploadService._groups`).
- All send paths use the batch plan. Put every local-only reason in
  `upload_plan.stays_on_station`. Practice and mock takes always stay local,
  based on each take's record. Only an explicit no counts as real under
  `egocap.analytics.day_report.is_practice`.
- Only the coordinator changes practice kind in `new_batch` after releasing
  the prior session. Freeze it at take start. Never toggle individual takes.
  Require explicit confirmed exit from practice. Rotation, restart, one key or
  an unspecified kind cannot end it. Refuse changes that cannot be persisted.
- `upload_plan.sends_now` allows ended batches or this backend's own open batch,
  planning only final outcomes in the latter. Never acquire the open session's
  lock or add a disk watcher. Only the worker looks. Open batches wait until
  the end for their record and completion.
- `UploadService._still_open` decides outstanding work. Build records from
  the ledger. Recheck what is owed at send time. Retry via `Ledger.send_again`
  which forgets the record.
- Holds live under recording output, separate from take records.
  `upload_hold.BatchHolds.is_held` governs sending and treats unreadable marks
  as present. `is_marked` acknowledges only observed marks. Use the worker's
  pending list excluding held and ineligible batches. A held batch stays
  incomplete with no record due or sent. Only files beside takes already at
  storage and never sent there can still go. Assemble status from rows on
  the event loop without disk access.
- For unreadable, changing or repeatedly damaged take files use
  `UploadService._set_aside` and `_ASIDE_REASONS`. Report alongside held takes
  and retry with increasing delays. Stop the worker only for station or storage
  failures, including three consecutive distinct takes set aside. Count a take
  and its copy once.
- File by task then directory via `upload_plan.task_segment` and
  `upload_plan.place_under`. Read the directory's stored folder from the ledger
  even after task changes. Preserve the mapping to prevent duplicate uploads.

## Camera roles have one statement

See [camera settings](CAMERA_SETTINGS.md) and [calibration](CALIBRATION_TOOLS.md).

- Use the active station's saved assignment, falling back to Camera setup when
  no station is active. Outside the running backend use only
  `backend/egocap_web/camera_assignment.py`. Read on every start. Identity is
  the stream ID. Never infer roles from stream names or profile order. Use
  operator-entered `camera_labels` from the same source. Never guess, default
  or ship physical port labels.
- `--stream-role` only seeds unassigned roles or is refused against the saved
  assignment. Decide during preflight. Finish all checks before writing, then
  write before deployment or launch. Refusal leaves saved roles and registry
  byte-identical. Ask `plan_moves` and refuse a seed requiring any move.
  The launcher never stamps or answers follow.
- In a running backend all effective changes go through `station_service.py`.
  Only `backend/egocap_web/calibration_moves.py` plans and performs moves.
  Stamped lens files follow their camera to its new role. Head position,
  wrist offsets and saved role rectification choices stay put.
- Show the engine forecast and questions before every save, switch, deselection
  or delete affecting roles. On changed hands (including removal) ask for each
  unstamped lens or head-position file. Never default an answer. Refuse unanswered
  changes via `calibration_moves.choice_needed`, including deleting the active
  station where no answer is possible.
- Missing stamps only warn. Never block checklist, take or start for absence
  alone. Stay leaves every byte and warning unchanged. Explicit follow stamps
  the previous holder in the journalled move. Only follow or Station tab Confirm
  may add a stamp. Never overwrite a malformed `camera` entry. Confirm names the
  displayed camera and fails if that role has changed.
- At every use verify stamps against the current role via `other_camera_problem`.
  Refuse mismatches and discard solves after a change of hands. Only backend
  startup resolves interrupted moves. Use `calibration_moves.standing_move` for
  finish, drop or remaining instructions. Launchers print that sentence and
  refuse to start. Advise journal removal only when the sentence does.
- Use recorded `camera_roles.json` before current station roles. Include it in
  uploaded copies. Tracks, correction tables and role-named session files change
  only on the next start. Use `camera_assignment.launch_roles`.

## Camera delivery is qualified by CaptureServer

- CaptureServer checks delivery once per new capture session. Never repeat
  per take, reconnect or query. Backend and page relay and gate
  admission only. Never add a recorder network test. Share frame age, lead and
  clock-mapping limits in `capture_server/frame_timing.py` with the recorder.
  Unknown measurements are `None`, never zero.
- Reuse the full read-only `/query` payload for `python -m capture_server.status_report`
  and the `/api/server-status` relay to `/status/`. Never add a separate
  network-only report or authority. Keep all other status visible
  when the network section is off or unavailable. Merge configured cameras with
  session observations. Unobserved cameras have no state. Neither recording
  monitor nor session streams alone define inventory.
- Keep units consistent in UI, CLI and failures. Counts per one-second sample
  differ from durations and total missing frames. Preserve thresholds.

## The wire tracking layout has hand-kept mirrors

- When `IC_TRACKING_V1_FIELDS` changes, update frontend `KNOWN_TRACKING_FIELDS`,
  regenerate `realDescriptor.test.ts` and compare to the server descriptor.
  Update the CaptureServer README offset table and descriptor example.
  Check every mirror against generated output.
- Use one adapter path for real, mock and replay SDKs. Implement capabilities
  in all three without runtime probing.
- Mock only devices named by `--mock` (`pico`, `manus` or a sender-profile
  camera ID). Select them only in `tools/start_system.py` and
  `capture_server/launch.py`. Generate mock data only in
  `mock/synthetic_tracking.py` and the mock sender. Keep scenario, seed,
  fault and delay doubles in `tests/support`. Never ship flags for them.
- New recorded data is off by default. Require explicit opt-in on the source
  request. When off, preserve plugin arguments and recorded layout. Mark absent data
  distinctly and never blend it with reported values in time alignment.
- CaptureServer sends raw fingertip sensors only on request. The backend
  must request `HUMAN` and `SENSORS` for every Manus session, including
  calibration changes. No station option may omit the raw fields. Record
  poses, counts, positions and orientations for both gloves as specified in
  [the recording layout](recording/README.md).
- Append fields only at the end of a numeric source. Register its previous
  layout in `ServiceConfig.earlier_layouts` and test recovery of a waiting
  take in its original layout without rewriting it.

## Command-line tools carry their own procedure

Put operating steps, device state and visibility requirements in `--help`.
Summarize and point there from README. Add page UI only on request.
Remove unused diagnostics, plots and report fields from imported experiments.
Keep thresholds and advice together in one table per check. Save calibration
in the station calibration directory only, preserving other contents.
