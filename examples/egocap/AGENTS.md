<!--
SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

SPDX-License-Identifier: Apache-2.0
-->

# Ego Capture UI scope, layout, and code-quality standard

## Repository boundary

All Ego Capture UI project files and changes belong under this `egocap/` subtree. Shared repositories and repository-wide configuration outside this subtree are read-only references unless the user explicitly authorizes the specific external change. A plan, dependency requirement, or agent architectural preference is not that authorization.

## One project, one `pyproject.toml`

`egocap/` is one consolidated Python project with exactly one `pyproject.toml`, one `uv.lock`, and one `.venv`, all at `egocap/` root.

Do not create a second `pyproject.toml`/`uv.lock` anywhere under `egocap/`. The subpackages (`recording/`, `capture_server/`, and any future ones) are modules of this one project, each keeping its own importable package directory, sharing one dependency resolution so no two subpackages can ever disagree on a shared dependency's version. Tests live together under one top-level `tests/` directory (`tests/recording/`, `tests/capture_server/`, ...), not nested inside each subpackage, so one `testpaths` entry covers all of them.

## Run the tests yourself

Running `egocap/tests/` is the contributor's own responsibility for every change to this example.
Nothing else is guaranteed to catch a test failure here.

Run every suite yourself, in full (including `tests/backend` and the frontend's `npm run test`/`npm run lint` from `frontend/` when you touch `backend/` or `frontend/`):
- Before opening or updating an MR.
- After any change that touches code under `recording/` (including `recording/recording_service/`), `capture_server/`, `backend/` or `frontend/` (not just docs/config) — don't wait until the end of a work session to find out something broke three commits ago.

No external checkout is needed to run any test here; the project builds and runs entirely standalone:

```bash
uv run pytest tests/recording -q --cov=recording/egocap --cov-branch --cov-fail-under=100
uv run pytest tests/capture_server -q --cov=capture_server/capture_server --cov-branch
uv run pytest tests/recording_service -q --cov=recording/recording_service --cov-branch
```

`recording/recording_service/` (the recording service) and `egocap/recording/` (the module library) must never import `capture_server` or `egocap.capture`. `tests/recording_service/test_dependency_boundary.py` enforces this by parsing the source. The real-data service tests need `EGOCAP_REAL_EPISODE` set to a recorded episode directory (without it they are SKIPPED, which is not a pass); the full acceptance run is `recording/tools/replay_episode.py`.

A passing local run is the only verification this code gets before a human reviews it. Report an actual run's output, not an assumption that it would pass.

## Code quality — strict, because maintainers work from this documentation alone

Documentation must explain the purpose and constraints of the code so a maintainer unfamiliar
with its history can still work on it.

- **Every named function, method, class, and public property** needs a docstring describing its purpose. No exceptions in production code. Tests are exempt — a test's name and assertions should read clearly on their own; prefer a clearer name over an explanatory docstring in test files.
- **Every logical block** inside a function (validation, branch, loop, I/O, mutation, a concurrency/ownership boundary) needs a short inline comment. Do not rely on identifier names alone to carry that meaning.
- **Comments explain why, not what.** Don't restate the code (`# increment the counter`); explain the constraint, invariant, or past-failure reason a future reader can't derive by just reading the next line (e.g. why a guard exists, why a value is pinned, why an ordering matters).
- **Readable and concise**: small focused functions, clear names, shallow nesting. A small, well-defined public API that a caller can understand from its signature alone, dependencies passed in rather than reached for globally.
- Format and lint before every commit (`ruff check`/`ruff format` as configured in this project's `pyproject.toml`) — there is no pre-commit hook enforcing this here, so it is on the agent.
- This is public, open-source code: never use internal-only code names, project names, or terms anywhere under this tree — docs, code, comments, filenames, identifiers, or commit messages touching it. If unsure whether a term is internal-only or a legitimate public product name, ask before using it, rather than assuming either way.

## Before reporting a change ready

Inspect changed paths against the intended MR base and audit path/install/dependency references. Before any push, search the whole diff, the new files and the commit messages for internal names and for anything credential-like (keys, tokens, storage URLs, addresses of real machines); a clean result is a precondition, not a courtesy. If an external configuration or CI edit is actually required, identify its exact path and purpose and obtain explicit user authorization before editing it. Do not silently broaden scope or duplicate files outside the allowed tree.

Run all three test suites per "Run the tests yourself" above — check each package's own coverage target, not one combined number (see `pyproject.toml`'s `[tool.coverage.run]` comment for why).

## Settings and catalog verification

- When replaying settings changes, preserve the base branch's task-details field in fixtures and submit calls.
- Inject non-UTF-8 directory entries in catalog tests: macOS filesystems reject their creation.
- Keep generated backend test recordings out of the index before running the full pre-commit hook set.
- Modal ownership must suspend recording keyboard and voice commands regardless of the focused element.

## Human testing before merge

- Do not merge a PR or enable auto-merge until the user has tested the changes personally and explicitly approved the merge. Passing automated checks does not satisfy this requirement.
- Prepare and update the PR for testing, report the exact tested commit and remaining validation limits, then wait for the user's test results.

- Settings on main must not import modules or describe active services that exist only in unmerged dependency branches.

- Bound mutation request streams before JSON parsing, even when Content-Length is absent or false; return only deliberate public error messages.
- Dialogs must move, contain and restore focus as well as suppress recording shortcuts.
- Concurrent coverage runs must use separate `COVERAGE_FILE` paths so one suite cannot overwrite another suite’s measurements.
## Derived output never touches the raw recording

An aligned or otherwise derived copy of a recording must live in its own tree and read the raw session
read-only. Check that the output path is not the raw session, inside it or containing it (resolving links)
before any file is written. An existing derived episode is refused, never replaced.

## A recording's location and declarations are frozen with it

- A recording-service session's path is fixed by its manifests and ownership stamps: never relocate one. Change
  its studio metadata in place; legacy sessions without those marks may still move.
- A reopened session keeps the source declarations it froze. Refuse a changed one with a clear error rather than
  rewriting `config.yaml`, and never record into a session that has none.
- Work that must survive a cancelled caller (notifying the aligner of a kept episode, for one) runs inside the
  owned operation task, not after the awaited result.
- A label of a recorded session (task, studio) is not corrected while the session holds a take that is still to
  be filed by, or into, what is being corrected: an unsettled take with a studio in its manifest and no
  assignment yet, or one whose assignment names the group being corrected. The recorder files a kept take by the
  labels its manifest froze. Never loosen `assign_output`'s check, and never write a manifest from a correction.
  A correction holds the recorder's own session lock for its checks and its writes, and one that really changes
  a routed group's studio or whole task drops the session's route to the group.
- Whether a recorder has a session open, and which of its takes wait, have one definition each, the recorder's:
  `OutputScan.held_closed` (through the coordinator's `hold_closed_session`) and `takes_left_behind`. Anything
  that writes into a closed session asks them, and holds the session with `SessionHold`, never `SessionLock`:
  only a recorder writes a beat.
- A line or a refusal shown to an operator carries no path and nothing a parser, the interpreter or the system
  said; `scan_session` is the one reader of a session's take records.
- A refusal of a take that is already a sentence for the operator (readiness, the operator's gate) is raised
  as `TakeHeld`; nothing else of the recorder's is passed to the page as it was raised. Do not ask readiness
  before `start_episode` to get at its sentence: `before_take` runs first and may change it.
- The configuration that only looks at earlier sessions (`opens_sessions=False`) is built every few seconds and
  during a take: nothing it calls may write a file, take a copy or note that a session opened, and it requires
  no file of a session it reopens.
- A calibration tool's take is held only by the tracking devices its tool records with
  (`calibration_service.TOOL_DEVICES`), for a station's required devices and for the gloves' calibration alike.
  What still holds a take that records with no glove is about the session it is recorded into, never its operator.
- What became of a take whose directory a program is handed has one reading, the day report's:
  `egocap.analytics.day_report.take_disposition`, which the take tools reach through
  `rectified_copy.recorded_outcome`. A directory named like a finished take is not thereby a kept one. Only a
  kept take that the capture checks did not mark bad gets a copy made from it (time-aligned or corrected), and
  nothing is ever written under `_quarantine` but by the recorder.
- A folder of copies beside a session (`_aligned`, `_rectified`) holds no recorder's record, no session
  configuration and no file of the session's calibration: that is what keeps it from being read as a recorded
  session. A new kind of copy keeps to that, and is left out of the daily count by name.
- Work that would compete with a take for the processor stands aside from `on_episode_starting`, which the
  coordinator calls before the first thing a start waits for (`before_take`), and stays aside while
  `take_asked_for` says a start is not answered yet. Do not move a wait in front of that call.
- Room on the recordings disk has one limit and one wording, the checklist's: `setup_checks.short_of_room`.
- Work in the background that must stand aside for a take (the corrected copy, upload, the glove offset tool's
  preparation and fit) asks the application's one answer, `take_holds_background_work` in `app.py`. A new job
  of that kind asks it too.
- Whatever rewrites a recorded take's files after it was finalized (a label correction of either kind) tells
  the uploader with `takes_changed`, on success and when it failed leaving a file changed.
- Upload sends beside a take only what the recorder's own record of a session's files names. Give a session a
  new file through `calibration_assets`, never by writing it there, and it is recorded and uploaded with it.
  Copies made from a recording, other than the time-aligned ones, are not uploaded.
- A file a station's sessions gain after takes were recorded without it is declared `in_configuration=False`
  (`app.py`'s `_OUTSIDE_CONFIGURATION`): a name added to the configuration strands every take waiting to be
  finished. Test that a take left waiting before the name existed is recovered after.
- What the time aligner takes from a calibration file is held, where it is read, to the limits the file was
  installed under: a session's copy can have been edited by hand.
- What keeps a take on the station whatever became of it has one rule, `upload_plan.stays_on_station`, read
  from the take's own record: a practice take, or one recorded with mock capture. A new way to send a take
  starts from the batch's plan, and a new reason to keep one local is added to that rule, never beside it.
  Whether a take is a practice take has one reading, `egocap.analytics.day_report.is_practice`: only a record
  that says exactly no is a real take.
- Whether takes of a batch may be sent has one rule, `upload_plan.sends_now`: a batch that has ended, or the
  one this backend's own recorder has open, of which only takes with a final outcome are planned. The open
  session's lock is never asked for, and nothing watches its disk but the worker's look. An open batch is
  never complete: its record waits for its end.
- That a batch is not yet complete at the storage has one statement, `UploadService._still_open`. Its record
  is made from the ledger, never from the disk, and whatever makes a take go again does so through
  `Ledger.send_again`, which forgets the record. What is still owed is asked at the send itself, not taken
  from the look. A batch held back is not complete, and its record is neither due nor sent.
- Whether the batch being recorded is a practice batch is the coordinator's, changed only in `new_batch` once
  the session before is released, and frozen into each take's record at its start. Do not add a way to set or
  clear the mark on a take, and do not let a rotation that no operator chose, a restart, a single key or a
  command that names no kind leave practice: ending it is asked for outright, after a question. A change of
  kind that cannot be noted on disk is refused, so the page and a restart never disagree.
- Whether an operator holds a batch back from upload is read from a file under the recording output, never
  from a take's record, in two ways that must stay two: `upload_hold.BatchHolds.is_held` is what a send goes by
  (a mark that cannot be looked at counts as there), `is_marked` what a hold is acknowledged by (only a mark that
  was seen). Anything that sends a batch starts from the worker's list of what waits, which leaves out a held batch
  and one that may not be sent (`sends_now`); of a held batch only files beside takes already at the storage, never sent there, still go. For
  every batch, a session's files go only to a task folder where a take of it is recorded as uploaded
  (`UploadService._groups`). The status
  is put together on the event loop and reads no disk: it goes by the rows.
- A failure in one take's own files (unreadable, changing under the read, arriving damaged after every try)
  never stops uploading: `UploadService._set_aside` is the one place that decides it, says it where a held
  take is said, and tries it again after a growing wait. Only a cause that is the station's or the storage's
  stops the worker, a row of three different takes set aside among them (a take and its copy are one). A new per-take failure joins `_ASIDE_REASONS`.
- An uploaded take is filed by its task, then its directory: `upload_plan.task_segment` is the one rule for a
  task's folder and `upload_plan.place_under` the one maker of a take's name there. The ledger knows a take by
  its directory and keeps the folder beside it: read where a take lies from the ledger, never from the task the
  take has on disk, and do not change the rule, which would file an uploaded task under a second folder.
- The time aligner links a take's videos into the staging it builds an aligned copy in, and so into the
  copy. Upload holds a take for a file with a second name, and knows those (`upload_plan._aligner_names`;
  the staging's name is the aligner's own, `aligned_writer.staging_prefix`). Anything else that gives a
  recorded file a second name gets its takes held: copy, or teach upload the place in that one function,
  with its tests.
- What the backend says while it keeps capture from running is the capture monitor's sentence (`doing`); a
  checklist row, a readiness reason or a tool's refusal for that moment repeats it and adds no wording of its own.
- A correction of a session's studio or task that answers with a failure leaves the labels as they were, or
  names the ones it could not put back, and says so from what the disk holds.
- A required device is judged on whether it delivers its data, from the capture session's own reason for its
  state; a degraded reason nobody has read yet holds recording.
- Leaving the video room is guarded on every way out: the room is left in a `finally`, and what the leave raises
  is logged and fails neither a take nor a shutdown.
- Read a session's studio through `egocap.studio.session_studio`, not from the name of its folder.

## Camera roles have one statement

- Which camera fills which role is the station's saved assignment (the station in use, else the page's Camera
  setup), and `backend/egocap_web/camera_assignment.py` is its one reader outside the running backend. The
  launcher reads it at every start; `--stream-role` only seeds it or is refused against it. Do not give a program
  a second statement of the roles, and take none from a stream's name or its place in a profile.
- The launcher decides its seed while it checks the start and writes it only when nothing can refuse the start
  any more, before anything is deployed or started. A check added to the launcher goes before that write: a
  refused start leaves the saved roles and the registry byte for byte as they were.
- A camera is its stream id. What is printed on a camera board is never known to software: a port label is what
  a station typed (`camera_labels` of the station in use, else of the Camera setup), and none is guessed,
  defaulted or shipped.
- A lens file stamped for a camera follows that camera to the name of the role it is given, and
  `backend/egocap_web/calibration_moves.py` is the one place that decides and makes the move. Every way the
  roles in effect change in a running backend goes through `station_service.py`, which asks it. Nothing else
  moves, renames or stamps a calibration file for a change of roles: the launcher asks `plan_moves` and refuses a
  seed whose plan holds any step. The head camera's position, the wrist offsets and a role's saved rectification
  choice never move.
- A lens file or a head-position file that names no camera warns and holds nothing: no checklist item fails, no
  take and no start is held merely because a file names none. Such a file is never stamped as a side effect:
  only an explicit "follow" answer to the forecast's question, or Confirm on the Station tab, writes a camera's
  name into one. At a change of hands (a role's camera becomes another camera or none) the move engine asks
  about each such file, and there is no default: a change saved by the backend with a question unanswered is
  refused (`calibration_moves.choice_needed`, asked by `station_service.py`), Delete of the station in use
  among them, since a delete carries no answer. "stay" changes no byte of the file and its warning stands.
  "follow" records the file as the camera's that had the role, in the same journalled move. Software cannot
  tell a camera that moved from an assignment that was wrong, so do not make either answer a default anywhere,
  and do not write over a `camera` entry that is not a camera's name. The launcher's seed fills only roles
  nobody holds, so it never meets the question.
- The page shows the engine's forecast, with its questions, before every change of the roles in effect: a save,
  another station put in use, no station, the station in use deleted. Do not add a hold of a take or a start
  for a file that names no camera, and do not add a way to change the roles in effect that does not ask the
  engine and show its answer first. The launcher never stamps and never answers "follow".
- A stamp still protects: every use holds a file against the camera now in the role (`other_camera_problem`) and
  refuses one that names another, and a solve is not installed once its role changed hands.
- A move that stopped is ended by a backend start and by nothing else, and `calibration_moves.standing_move` is
  the one statement of how: finished, dropped, or left standing with a sentence that says what to do. The
  launcher prints that sentence and refuses to start; it adds no rule of its own. A guide tells an operator to
  remove the journal only where that sentence does.
- A confirmation names the camera it was shown for, and is refused when another camera fills the role by then.
- A recorded take's roles are its session's (`camera_roles.json`) before they are the station's: what reads a
  take asks the session first, and a copy that upload sends carries the file.
- What a run was started with (tracks, correction tables, the role-named files of a session) changes only at the
  next start; `camera_assignment.launch_roles` is the one rule for what a start gives each stream.

## Upload values never enter the tree

Where recordings are uploaded to, and the key that may write there, belong to a station and to nobody who reads
this repository.

- No storage address, bucket, folder, key or station settings file in code, tests, documents, logs, replies,
  recordings, reports, process arguments, the environment or commit messages. Examples use names reserved for
  documentation (`storage.example.com`, `example-bucket`); tests make their values when they run and reach only
  the in-process stand-in (`tests/support/s3_stand_in.py`).
- The settings live in this login's configuration directory (`backend/egocap_web/upload_settings.py`) and the
  key in the operating system's keychain (`upload_keychain.py`). Do not add a second place for either: no
  environment variable, command-line flag, station-file field or default.
- A sentence shown to an operator comes from `upload_text.py` and quotes nothing the storage or its client
  library said: their text holds the address and the object's name.
- `tools/upload_leak_scan.py` runs as a pre-commit hook over this tree and must pass; it prints file, line and
  rule, never the text. Run it by hand before a push too: `python3 tools/upload_leak_scan.py`.
- One of its rules can be answered for one line: an address that only reads like a storage endpoint (a public
  download, a product's documentation, a camera on a bench network) passes when its line also says
  `leak-scan: allow-address`. Use it for an address that is public or made up, never to get a real station's
  address through. No other rule can be answered: a credential's shape, an address with a login in it, an
  object-store address, the settings file and a station's own values always fail.
- On the page a key or a storage setting is typed only into the boxes of `frontend/src/UploadEntryForm.tsx`, which
  are not controlled by React state. Do not copy a typed value into state, web storage, the address, a log line
  or an error; `uploadNothingKept.test.tsx` searches for it and must pass. The form is offered, and drawn, only
  while the backend says `at_station` and the page was opened at the computer's own address (`typedHere`).
  What an imported settings file sets is never put on the screen. The key's boxes are not password boxes in a
  `<form>` and have no `name`, so that no browser offers to save the key: do not turn them back into one.
  A box for any secret the page takes is built from `secretBoxProps` in `frontend/src/secretBox.ts`, as the
  control token's and the key's are; do not write its attributes a second time.
  Show `uploadFailure(error)`, never an error's own message.

## Camera delivery is qualified by CaptureServer

- CaptureServer owns the camera delivery check and reports it in its session status; the backend and page only relay it and gate admission on it. Do not add a second camera network test in the recorder.
- Validity checks the check applies to frames (age and lead limits, clock-mapping budget) live in `capture_server/frame_timing.py` and are shared with the recorder, so the check can never be weaker than the consumer it qualifies the path for.
- A measurement that could not be made is unknown (`None`), never zero.
- CaptureServer has one canonical status payload (the read-only `/query` route), reused by `python -m capture_server.status_report` and, through the backend's read-only `/api/server-status` relay, by the `/status/` page. The network check is a subsection of it; there is no separate network-only report or authority, and the check being off or unavailable must not hide the rest.
- The check runs once per new capture session, not per take, reconnect or query; its verdict is bound to that session.
- The status page and `/api/server-status` show CaptureServer's configured cameras merged with what a session has observed: configured is not detected, and a camera nobody has observed has no state. Do not derive the inventory from the recording monitor or only from a session's streams.

- Network-report text names the measured quantity and unit: frame counts per one-second sample are not durations or total missing-frame counts. Keep UI, CLI and failure reasons consistent without changing acceptance policy for a wording fix.

## The wire tracking layout has hand-kept mirrors

- A change to `IC_TRACKING_V1_FIELDS` is also a change to the frontend's `KNOWN_TRACKING_FIELDS`, the
  `realDescriptor.test.ts` fixture (regenerate it, then compare it with the server's own descriptor) and the
  CaptureServer README's offset table and descriptor example. Check each against the code's output, not by eye.
- The acquisition adapter runs one code path for the real, mock and replay SDKs. Give a new SDK capability to
  all three; never probe the SDK for it, which turns a missing export into silently absent data.
- Mock data is opt-in per device (`--mock pico|manus`, or a sender-profile camera id) and is selected only in
  `tools/start_system.py` and `capture_server/launch.py`, and generated only by `mock/synthetic_tracking.py` and the
  mock sender. Scenario, seed, fault and delay doubles belong in `tests/support`, never in a shipped flag.
- New recorded data is opt-in on the request that enables its source, off by default: with it off, the
  recorded layout and the plugin's arguments are what they were before. Absent data needs its own marker,
  and a rule that never blends it with reported data when the episode is time aligned.
- A commit's README hunks describe only what that commit ships; check each against the branch, not a local tree.
- Nothing a station is started with may leave the gloves' raw fingertip sensors out of a Manus session
  (`recording/README.md`).
- A numeric source gains fields only at its end, and its previous layout goes into
  `ServiceConfig.earlier_layouts`, with a test that a take waiting in that layout is recovered.

## Command-line tools carry their own procedure

- The steps an operator follows to use a tool (which devices are worn, switched on or in view, and what to do)
  are written once, in the tool's `--help`. Its README summarizes and points there, and no page UI is added for
  a tool unless that is asked for.
- A script brought in from experiments is product code once it is here: drop diagnostics, plots and report
  fields that no acceptance check or consumer uses, and keep each check's threshold and advice in one table.
- A calibration result belongs to the station: a tool saves it in the station's calibration directory and
  keeps what else that file holds; it is never a file in the checkout.
