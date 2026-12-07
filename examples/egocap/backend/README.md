<!--
SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

SPDX-License-Identifier: Apache-2.0
-->

# backend

The FastAPI application (`egocap_web`) tying CaptureServer, the recording service and both
frontends together. See the root [`README.md`](../README.md) for install/quickstart and
[`../DESIGN.md`](../DESIGN.md) for architecture; this file covers the backend's own routes,
configuration and development workflow.

## Starting it

```bash
# From egocap/ -- a CaptureServer (mock or real) must already be listening
uv run uvicorn egocap_web.app:app --app-dir backend --port 8000
```

At a station that runs the glove plugin with an operator in use, the application looks for that operator's glove
pair before it serves anything, so a backend started by hand can take a while to answer: up to 12 s for
CaptureServer's listing and 5 s for each of at most two looks at the folder (see [Gloves](#gloves)).

The backend makes one CaptureServer connection attempt at startup and owns the capture connection
for the whole process lifetime; it is never per-browser-tab, and a browser reconnect never starts,
stops or restarts it. The attempt made at startup is reported and not made again when it fails or
ends on its own: the page stays on that ended state until the backend is started again, or until
the backend itself asks for capture. The backend itself ends a capture session and starts another
only for the gloves (see [Gloves](#gloves)); capture it asked for that way is asked for again
until CaptureServer accepts it, and again when the session it was given ends by itself. So capture
comes back by itself only once the backend has asked for it since it started, which a change of
glove calibration or a guided glove calibration makes it do.

## Routes

| Route | Purpose |
| --- | --- |
| `WS /api/session` | The main live connection: capture-status snapshots, sampled binary tracking frames, and recording commands/replies/snapshots. One socket per browser tab; see [`frontend/README.md`](../frontend/README.md) for the full message shapes and [Take outcomes and pending takes](#take-outcomes-and-pending-takes) for what the recording snapshot says about a take. A viewer needs no token, so a snapshot names no glove calibration file: of the glove plugin it says whether each glove has a file loaded (`left_calibration`, `right_calibration`: `true`, or absent), and where CaptureServer's own words name a file they read `(a glove calibration file)` in its place. |
| `GET /stream{id}` | MJPEG camera preview, bound to the backend/session identity advertised in the `/api/session` snapshot. |
| `GET /api/capture-status` | Thin HTTP inspection endpoint mirroring the latest snapshot; the frontend does not poll this during normal operation. It needs no token either, and names no glove calibration file: a file's name in CaptureServer's own words reads `(a glove calibration file)`. |
| `GET /api/settings` | The backend's effective configuration (CaptureServer URL, sources, station file, recording root, capture-check thresholds, 3D view, origin policy), read-only and gated by the `X-Control-Token` header; the page's Advanced settings tab shows it. `quality_checks` holds the thresholds in force (`effective`), the defaults file's base name and SHA-256, what the station's `data_check` section changed (`station_overrides`), `notices` (a sentence for each way the station runs the checks or the camera rate rule switched off or loosened; empty otherwise), or `error` when they could not be read. Secrets are reported as present or absent, never by value. |
| `GET`/`PUT /api/operator-settings` | The operator's station setup: the camera type (`sensing_gmsl` or `oak_d`), camera roles (`ego`, `wrist_left`, `wrist_right`), the port label stated for a camera (`camera_labels`, by camera, by the rules of a station's labels; stored only when there are any), the task catalog the recording panel's picker offers (`task_file`), the task it preselects (`preselected_task`) and whether calibration files are required before recording (`require_calibration`, a boolean, `false` by default; see [Start-of-day flow](#start-of-day-flow)). Kept in `.egocap/operator_settings.json` under the recording output (hidden from the recordings browser) (`EGOCAP_OPERATOR_SETTINGS_FILE` overrides the path) so every browser sees the same values. `PUT` names only the fields it changes and uses `X-Control-Token`; legacy JSON `control_token` remains accepted. A wrong token is 403 and bodies above 16 KiB are rejected with 413 before parsing. With no station in use the camera roles saved here are the roles in effect, so a `PUT` that names `camera_roles` goes by the rules of a change of the station in use: refused while a take is being written (`finish or discard the current take before changing the station in use`), the lens files follow their camera, and the reply's `moved` lists what that did to them, a file that names no camera and stayed as it is included (empty when the roles in effect did not change; see [Stations](#stations)); `unnamed` beside `camera_roles` answers for such files, as on a station change. |
| `GET`/`POST /api/stations`, `PUT`/`DELETE /api/stations/{id}`, `POST /api/stations/select` | The station registry: the stations an operator chooses between and the one in use. A station is a name, a camera type, the camera filling each role, the tracking devices it requires (`required_devices`) and the capture host address last given to its headset. Kept in `stations.json` beside the operator settings. Every change uses `X-Control-Token` and answers with the new listing; a refusal is a 400 with the specific reason (a duplicate name, a camera in two roles, an unknown field), and an unknown id is 404. The station in use cannot be selected, edited or deleted while a take is being written, and a change that would start a new batch (selecting another station or none, renaming or deleting the station in use, changing its camera roles) is refused with `recover or discard the interrupted take first` while an interrupted take waits. A station's headset address is listed only when the `GET` carries the token. See [Stations](#stations). |
| `POST /api/camera-roles/preview`, `POST /api/camera-roles/confirm-lens` | The lens files and a change of the camera roles, both with `X-Control-Token` and a body bounded like a station change's. `preview` (`{"station": "<id>" \| null, "camera_roles": {role: camera \| null}, "unnamed": {file: "stay" \| "follow"}}`, null for the camera setup; with `"selecting": true` the question is what putting that station, or none, in use would do) reads only, and answers `{"will": [sentence], "refusal": sentence \| null, "asks": [{"file", "role", "camera", "kind", "answer", "question"}]}`: what a save with those answers would do to the calibration files (a lens file moved or set aside; a file that names no camera left as it is, or recorded as its camera's where the answer is `follow`), why it would be refused (a file in the way that names no camera, a take being written, a move that is not ended), and each file that names no camera the change asks about, also when the files refuse it. An answer of another shape, or for a file the change does not ask about, is a 400. `confirm-lens` (`{"files": [{"file": name, "camera": camera}]}`) says that each named file, which names no camera, was made with the camera named beside it, which is the camera the page showed: the file as it was goes into the calibration history, the same record is written with that camera's stamp, the batch ends, and the reply is the station listing with what was confirmed in `assignment.moved`. A role's lens file and `head_camera_extrinsics.json` are confirmed alike. It is refused with 400 and a sentence while a take is being written, for anything that is not a list of such pairs naming files listed in `assignment.unconfirmed`, each once (`files must name calibration files that wait to be confirmed, each with the camera it is confirmed for`), and when a pair's camera is not the one now in the file's role (`<file> was shown as the lens of 'a', and 'b' fills the left wrist role now; nothing was confirmed`); one wrong entry confirms none. Every file of a request is checked, staged and kept in the history before the first is given its new content, so a file that cannot be read or a copy that cannot be written also confirms none (`...; nothing was changed`); only a rename that fails after another was made leaves some confirmed, and its sentence names them (`...; confirmed before it: <files>`). See [Stations](#stations). |
| `GET`/`POST /api/station-uptime` | What the station in use is doing now (`ready`, `recording`, or `down` with the reason) and its active and down time between today's first and last take, with each down period as a blocker (`end` is `null` for one that has not ended). It is observed by the backend, never set: `POST` (`X-Control-Token`) only saves the day's notes, with the body `{"station": <the station the notes were written for>, "notes": <text>}`; when that is no longer the station in use the reply is a 409 and nothing is written. `GET` is open, and returns `notes` as an empty string unless it carries `X-Control-Token`: the notes are the operator's free text, and the end-of-day report, which needs the token, is where the page reads them. See [Stations](#stations). |
| `GET /api/setup` | The start-of-day flow: the four steps' states, the live station checklist (`checks`, each with a `status` of `pass`, `fail`, `warn` or `skip`, and a tracking device's also with `reported_as`, the capture session's own name for it), `enforced` (whether the checklist gates recording or only advises), `blocked_reason` (why station setup holds a take; only a failed item does) and, when the request carries `X-Control-Token`, `headset`: the capture host address to enter in the headset, the one remembered for the station in use, and whether that one stopped being valid. Everything in one reply describes one station: if the station in use keeps changing while it is gathered the reply is a 503 (`the station in use is changing; try again`). Read-only. See [Start-of-day flow](#start-of-day-flow). |
| `POST /api/setup/livekit-preview` | What the caller's preview receives of each LiveKit camera: `{"page": "<id>", "streams": {"<stream name>": "receiving" \| "silent" \| "no_track" \| "not_connected"}}`. Needs `X-Control-Token`; bodies above 8 KiB are refused with 413, a malformed one with 400 and the reason. Kept in memory per page for six seconds and read by the station checklist, which passes a LiveKit camera only while a report says its frames arrive; it holds no take. See [`../LIVEKIT_PREVIEW.md`](../LIVEKIT_PREVIEW.md#checked-before-a-take). |
| `GET /api/day-report`, `POST /api/day-report/save`, `POST /api/day-report/correct`, `POST /api/day-report/studio` | The end-of-day report, all with `X-Control-Token`. `GET` returns today's takes for the station in use by session, with a count and duration per disposition (kept, flagged, quarantined, rejected, discarded, pending, recording) read from the recording service's manifests, the takes of practice batches counted apart under `practice` and in no disposition, plus the station's time (`uptime`). `save` writes `<station>_<date>_report.json` beside the daily log and refreshes that log's recorded time. `correct` rewrites the task of one take or a range of a session's takes (`session`, `episodes`, `task`). `studio` relabels the studio of a whole session where it lies (`session`, `studio`) and answers with the label as stored; nothing is moved. A refused or failed correction is a 400 with the reason in `detail`, and with `left_changed` (a list of names) only when a failed correction of either kind could not put a label back. Each take carries `location`, where its data is under the recording output, `studio`, the label it carries now (null when none was recorded), its `reasons` and `warnings` as the sentences the page shows after the take, and `media_removed`. See [End-of-day report](#end-of-day-report). |
| `POST /api/day-report/align` | Ask for a take whose time alignment failed or was refused to be aligned again, with `X-Control-Token` and the body `{"episode_id": "<session>/episode_<n>"}`, the id the report lists the take under. Answers `{"episode_id", "alignment"}` with the take's state as it then stands (`waiting`). Any other take is a 409 with a sentence in `detail` (it already has its copy, it is already waiting, it is never aligned and why, no such take), a body that names no take of a session is a 400, and a station that aligns nothing answers 409. It is not refused while a take is being recorded. See [Time alignment](#time-alignment). |
| `POST /api/task-files/import`, `DELETE /api/task-files/{name}` | Import a task catalog the operator supplies — by `name` + `content` (text uploaded from the browser) — into the imported-catalog directory beside the operator settings, once it parses; and remove an imported one. `POST` and `DELETE` use the `X-Control-Token` header (legacy JSON tokens remain accepted for `POST`); `DELETE` refuses removal of the selected catalog (409); imports also refuse replacement of that catalog until it is deselected. Imports appear in `GET /api/task-files` (as `imported`) and shadow a shipped catalog of the same name. |
| `GET /api/tools` | The operator tools the Settings dialog's Devices tab lists (`headset_calibration`, `wrist_camera_calibration`, `glove_calibration`, `glove_offset`, `rectification`), each with a name, a one-sentence description and whether this build can launch it. Each of them can; they are the `/api/calibration` routes below and, for `glove_calibration`, the `/api/gloves` routes. `headset_calibration` and `wrist_camera_calibration` are one tool set to the head camera or to a wrist camera; each names the camera roles it calibrates in `camera_roles` (null for the other tools), and the page offers it only at a station that assigns a camera to one of them. |
| `GET /api/gloves`, `POST /api/gloves/operator`, `POST /api/gloves/calibration`, `POST /api/gloves/files`, `GET /api/gloves/files/{left|right}`, `POST /api/gloves/files/copy`, `POST /api/gloves/calibration/confirm`, `POST /api/gloves/calibration/cancel` | Whose glove calibration files capture runs with, the glove maker's guided calibration, and a pair made with the glove maker's own software; all with `X-Control-Token` (403 without, 503 before startup), since the answers name operators and their files. Every reply is the whole state as it stands for the operator the page names: `GET /api/gloves?operator=<name>&watch=<calibration id>`, and `operator` in the body of each `POST`; the operator in use when none is named. Its fields: `uses_gloves`, `required`, `operator` (the operator the reply is about), `in_use` (the operator in use), `current` (whether they are the same), `expected` (the `{left, right}` file names looked for, or null), `found` (whether the pair was there to load when it was last looked for: true, false, or null when that is not known), `loaded` (the `{left, right}` capture runs with, or null), `problem` (why that operator has no calibration that stands, as a sentence, or null), `note` (the sentence for files that stay loaded although CaptureServer could not say what it has, or for a restart of capture that is still to come because the loaded files changed in the folder, or null), `hands` (per hand, the sentence for a file its glove refused), `waiting`, `capture` (what the backend is doing about capture that keeps it from running, with the reason while a start is asked again, or null), `capture_running`, `can_save`, and `calibration`: the guided calibration started last (`id`, `operator`, `files`, `phase`: `starting`, `connecting`, `awaiting_step`, `capturing_step`, `saving`, `stopping`, `saved`, `cancelled` or `failed`, `active`, `gloves`, `step` as the glove software gave it with its `token` (its `instruction` and `software_title` word for word; its `title` is the station's own name for a step `glove_step_words.py` renames, else the software's), `elapsed_seconds`, `offered`, `message`, and `capture_back`, true once capture was handed back and a session runs). Of an operator who is not the one in use only what a look found is known: `problem` is that look's, and `note`, `hands` and `waiting` are empty. `operator` (`{"operator"}`) has that operator's pair looked for again, for the page to show. It does not make the operator the one in use, and it restarts capture only for the operator in use, when the pair found is not the one loaded. `calibration` (`{"operator"}`) starts a guided calibration: 409 while a take is recorded or waits, with the reason. `files` (`{"operator", "left", "right"}`, each file `{"name", "content"}` with its bytes in base64) stores two calibration files made with the glove maker's own software as that operator's pair, both or neither, replacing a pair there was, and answers once they were looked for. The stored names come from the operator and the hand; a file's own name is read only for its `.mcal` extension, and its bytes are not read at all. 400 with the reason when a file is missing, not named `.mcal`, empty, larger than 1 MiB (`glove_pairs.MAX_GIVEN_BYTES`) or its base64 does not decode; 413 for a body larger than two such files in base64 with their names; 409 while a take is recorded or waits, while a calibration runs, where the backend was not given the folder, and for a pair the folder could not take, with nothing changed (a name taken by a folder or a link, files that differ from another operator's only in capital and small letters on a disk that folds them, a write that failed) or, where a failed save could not be undone, with the sentence that says to send the two files again; 503 when the folder did not take the files in time. While the two files are written no take is admitted (`glove_service.STORING_FILES`). `GET /api/gloves/files/left` and `.../right` (`?operator=<name>`) hand out one hand's file of that operator's pair, for the page to download: `{"side", "name", "content"}` with the bytes in base64 as they are stored, and `name` the name a calibration is saved under (`<encoded operator>_<side>.mcal`). The request names an operator and a hand and nothing else; no path and no file name is read from it, and it changes nothing. 404 with the reason when the operator has no whole pair, 400 for no operator or a hand that is neither, 409 while a calibration runs, where the backend was not given the folder, and for a file larger than 16 MiB (`glove_pairs.MAX_TAKEN_BYTES`), 503 when the folder does not answer. `files/copy` (`{"operator", "folder", "replace"}`) writes copies of both files into `folder`, a folder of the computer the backend runs on, both or neither, and answers `{"folder", "left", "right"}`: the folder with its links followed, and the copies' names, which come from the operator and the hand. `folder` must be an absolute path (400 otherwise) to a folder that exists, as none is created; it is refused with 409 when it is a file, is the glove calibration folder or inside it, or is the recordings output or inside it, links being followed before any of that is judged. Each copy is written under a working name in that folder and then renamed. A file already there under a copy's name is not replaced unless `replace` is exactly `true`: the 409 then carries `exists`, the hands whose files are there, for the page to ask; a folder or a link under such a name is never replaced. Refused as the download is; 503 when that folder does not take the copy in time. The folder is logged at INFO. `confirm` (`{"calibration", "token", "operator"}`) starts the step with that token: 409 when CaptureServer says it is no longer the one waiting. `cancel` (`{"calibration", "operator"}`) cancels. A refusal carries its sentence as `detail` and the state as `gloves`. `GET /api/gloves` with `watch` also keeps that calibration going: one that is not asked after for 20 seconds is cancelled. See [Gloves](#gloves). |
| `GET /api/calibration` | The calibration tools' overview, with `X-Control-Token` like every `/api/calibration` route, reads included (they return camera pictures and who calibrated what; without it 403, before startup 503). `files`: each calibration file the station keeps, whether it is present and readable, when it was made, its headline figure (`quality`), when its solve stamped one the `camera` it was solved for, and, on the head camera's position file or the wrist-offsets file that is not stamped with the tracking it was made with (`"pose_source": "openxr"`), `problem`, the sentence that says so, or that head-camera intrinsics were installed over it without it (see `install` below); the files live in one calibration directory that belongs to this backend (`EGOCAP_CALIBRATION_DIR`), so every station of the registry put in use on it shares them; `ledger`: who last installed each kind and when; `cameras`: per role (`ego`, `wrist_left`, `wrist_right`), with `picture_notes` (`lens` and `position`: what to know before a take when the capture session says the camera sends another size of picture than its installed lens file was solved at, each null when there is nothing to say), the camera the station in use assigns (the stored operator settings' with no station in use), whether the backend holds a live picture of it (only cameras CaptureServer delivers directly have one), whether it reaches the backend through the LiveKit room (`video_room`, which the live check then joins while it runs), its intrinsics file, the lens model a solve uses when the page names none (`default_model`: `fisheye` for the `sensing_gmsl` camera type, `pinhole` for `oak_d` and for a station that names no type) and whether the camera's video is being corrected in this run (`rectified`, from the launcher's streams state: true, false, or null when the launcher named a report that could not be read; see the rectification routes below); `board`: the ChArUco board last used on this station, else the default; `recording`, `camera_job`, `glove_session`: whatever is in progress, in the shapes of the routes below, so a reopened dialog resumes; `last_camera_take`: the camera take kept last since the backend started with what it was recorded for (`take`, `role`, `mode`, `model`), whatever was recorded after it, else null; and `rectification`: `restart_needed`, whether, for any camera, starting the capture stack again would change the rectification applied (each `cameras` row says it for its own camera as `rectification_waits`), `streams_reported`, whether the launcher's report of the streams is at hand, and `notes`, sentences for every calibration tool about this run's streams (the report could not be read, so no take is recorded; else each role the launcher took another camera for than the station assigns it). |
| `POST`/`GET /api/calibration/recording`, `POST /api/calibration/recording/stop`, `POST /api/calibration/recording/cancel` | The calibration take, shared by the headset tool (`{"tool": "camera", "role", "mode": both\|intrinsic\|extrinsic, "operator", "board", "model": pinhole\|fisheye\|null}`; wrist roles solve `intrinsic` only; `model` is the lens model the take is for, null or absent meaning the camera type's default, and means nothing for `extrinsic`) and the glove tool (`{"tool": "glove", "operator"}`). It is a take through the recording coordinator under the task `Calibration: <what>`, started exempt from the capture checks (`start_episode(..., exempt_from_capture_checks=True)`; no field of the request is read for it), so it is kept unjudged where the same frames from Record would be rejected or quarantined, and its storage integrity is still checked; the operator's own task text is put back when it ends, whoever ends it. `POST` refuses with 409 while a take is recording, an interrupted take waits or station setup holds a take (a missing calibration file never holds a calibration take), when the role has no camera the session offers, when the calibration the take builds on is not installed or was solved for another camera than the one now in the role (the glove tool and `extrinsic` need the head camera's), when the glove tool's head-camera position file is not stamped with the tracking it was made with (`calibrate the headset first: head_camera_extrinsics.json was made with another tracking source or another tool: calibrate again`), for a take that solves a lens (`both`, `intrinsic`) of a camera whose video is being corrected in this run (`this camera's video is being corrected; start the capture stack without rectification to calibrate its lens`) or in a run whose launcher report could not be read (`whether this camera's video is being corrected is not known, ...`), and, in a run that corrects a camera, when a file its sessions must carry cannot be had (see the rectification routes below); 400 for a malformed board, operator or model. A refusal of the recorder's own never reaches the page in the recorder's words. A recorder that is not ready refuses the start with the readiness reason the recording snapshot publishes (`not_ready_reason`); a refusal of the coordinator or the recording service at the take's start or end is answered with the sentence a refused recording command gets (`recording_command.refusal_sentence`); a recordings disk that is full, over quota, read-only or unwritable is named; and any other failure answers `the take could not be started; see the backend log` or `the take could not be ended; see the backend log`. `GET` (asked again 80 ms after each answer while recording; 404 before any) answers `phase` (`recording`, `stopping`, `saved` with `take` relative to the recording output, or `failed` with `problem`), `model` (the lens model the take was started for, the default filled in; null for `extrinsic` and for the glove tool), `elapsed_s`, the live `guide` (`available`, `ready`, `hints` and the tool's own figures) and `preview` (the newest live picture with the guide's overlay: `jpeg`, a base64 JPEG shrunk to `LIVE_PREVIEW_SIDE` pixels along its longer side and never enlarged, its `width` and `height` as sent, and `seq`, which names the picture by its take and its number in it). `GET` with `?have=<seq>` names the picture the page holds, and is answered without `jpeg` while that picture is still the newest. The guide looks at the picture at the camera's own size; shrinking, drawing and encoding run in the guide's worker thread, never on the event loop. The guide looks at the JPEG CaptureServer delivers for the camera, else at the newest decoded frame the take itself is fed over LiveKit (`calibration_frames` notes each on its way into the take and forgets them when the take ends; recording is unchanged), either while it is under two seconds old. While there is no such picture the guide is `available: false` with `unavailable_reason` (`waiting for the first live picture`, `there is no live picture from this camera`) and the take records without guidance. Where the camera tool's take solves the position (`both`, `extrinsic`), each look that has a new picture also hands the guide every head pose that arrived since the last such look (`head_track`), oldest first. The backend keeps a short history of tracking samples for it (`TRACKING_HISTORY_SECONDS`, bounded in count and bytes), places each pose by the capture server's own time with one fixed offset for the whole take, so two poses are as far apart for the guide as they were captured, and leaves out a sample of a moment the take does not store, one with no head pose, and one stamped no later than the pose before it. A take that solves the lens alone and the glove tool's guide get no head track. The camera guide's record is the library's, passed on whole: beside the figures the page draws it carries `board_corners`, `coverage.density`, `coverage.asked`, `evidence.asked`, `head.asked` and `head.health` ([`../CALIBRATION_TOOLS.md`](../CALIBRATION_TOOLS.md#live-guidance) describes them). The camera guide is told the lens model: it asks for the same number of views (`views_needed`) under each, a frame covers cells only when it shows as many corners as that model's solve can use (five for fisheye, four for pinhole), and a fisheye take's guide measures no tilt variety (`evidence.tilt_spread` is null there). While a camera's video is corrected the glove guide projects through the corrected camera. Every guide, with or without a picture, also says whether the take is getting the tracking it needs to be kept (`tracking_recorded`, `headset_tracked`, `controllers_tracked` per side): the recorder stores a tracking row only while the headset and both controllers are tracked, and a take without any is rejected by the integrity check, whatever the tool or mode. While no row is being recorded `ready` is false and the first hint names what is not tracked. A guide counts only what the take will hold for its solve: where the position is solved (`both`, `extrinsic`) a picture taken while no tracking row is recorded adds no view, no coverage and no head motion, though the board in it is still found and drawn (an `intrinsic` take keeps counting, since its solve uses every frame); the glove guide counts a hand only while the recorder stores both a tracking row and a glove row, and a glove row holds both hands or is left out, so it needs both gloves' wrist joints. While a guide counts nothing a hint says so, after the hints that name the cause (what is not tracked, a glove that sends no joints). Those hints are said from the newest tracking sample, which every poll reads with or without a new picture, so they never contradict `tracking_recorded` between two pictures; everything else in the guide is of the last picture. What became of a take is read from the description the recording page gets (`take_outcome.describe_result`): `saved` only for the outcome `kept`, and for any other outcome `problem` is the tool's lead followed by that description's `reasons`, whole sentences only (an interrupted take's reason is left to the recording page, which shows it beside the buttons that resolve the take). A take rejected for holding no tracking says so in `problem`, and that its data stays on disk and can be discarded on the recording page, where it is a row of `pending_takes`. `stop` keeps the take, `cancel` discards it (`failed`, `problem: "cancelled"`, or the interrupted-take problem when the recorder could not remove it); both are 409 when nothing is recording. An interrupted calibration take is a row of `pending_takes` like any other and is resolved from the recording page with `recover_pending` or `discard_pending`, which is what both of its messages say; one that is recovered is finished exempt, as it was started. |
| `POST /api/calibration/camera/solve`, `GET /api/calibration/camera/job`, `POST /api/calibration/camera/job/cancel`, `GET /api/calibration/camera/job/picks/{n}`, `POST /api/calibration/camera/install` | The headset tool's solve. `solve` (`role`, `mode`, `take` or null for the take the last camera recording saved, `camera_latency_ms`, `board`, `model`: `pinhole`, `fisheye`, or null or absent for the camera type's default; 400 for anything else) starts one background solve of a finalized take inside the recording output (aligned or rectified copies and pending takes are refused) and answers with the job; 409 while a solve runs or a take is being written, when the take's recorded data cannot be opened, for a position-only solve when the installed intrinsics were solved for another camera than the one now in the role, and for a lens solve (`both`, `intrinsic`) of a camera whose video is being corrected in this run or in a run whose launcher report could not be read, whichever take is named, or of a take recorded corrected (its session's `rectification.json` lists the camera; a record that cannot be read refuses every solve of the take, and so does a session that holds a lens file under a lens name and no record, and a record that states another picture size than the take's video). A position-only solve is made against the camera as the take saw it: the corrected pinhole camera its session's record describes when the take was recorded corrected (the installed lens file then takes no part), else the installed lens. A lens solved for a camera the launcher reported is stamped with its stream (`"stream": {"divisor", "source_size_wh"}` in the intrinsics file) when the take's picture is that stream's published one, so the launcher later scales the lens by a declared number; the solve's `log` says which. The board is looked for in a bounded number of the take's frames, however long the take; the video between those frames is still read through, so a longer take still takes longer to solve. `camera_latency_ms` is how far the camera's frame times lag the tracking: a number solves the position at that lag; null or absent leaves it to the solve, which tries lags up to 200 ms either side of none and adopts one only when the board clearly stands stiller under it (the extrinsics figures carry `camera_lag_ms`, the lag used, and `camera_lag_found`, true when the search adopted one). `job` is `idle`, `running` (`progress`, `message`), `failed` (`error`, in words for the operator) or `done` with `result`; whenever there is one it carries `role`, `mode`, `model` (the lens model solved; null for `extrinsic`), `take` and `id`, which tells this solve from the one that replaces it. The `result` holds the intrinsics and extrinsics figures (either null when not solved, `extrinsics_problem` saying why a run of both solved only the intrinsics; the intrinsics figures carry `model`, four `dist_coeffs` for a fisheye solve and five for a pinhole one, and `field_angle_deg`: `seen`, how far from the optical axis a used corner was seen, and `picture_corner`, the angle of the picture's own corner under the solved model, null when the model does not reach it), the `grade`, per part whether the policy allows installing it (`install`), the picked frames (`picks`) and the `log`; a finished job is replaced by the next solve. `job/cancel` tells the running solve to stop (409 when none runs): the job stays `running`, with the message `Stopping`, until the solve has left at its next progress report, and is `idle` after. `picks/{n}` is the n-th picked frame with its corners drawn (`image/jpeg`; 404 otherwise); with `?solve=<id>` it is 409 once the backend holds another solve than the one named. `install` (`operator`, `what`: `intrinsics`, `extrinsics` or both, and optionally `solve`: the `id` of the solve the page shows, 409 when the backend holds another) writes the station's calibration files, archived and ledger-stamped; 400 without an operator name or with one the station store's rule refuses (longer than 128 characters, or holding a control character or half of a surrogate pair), the rule every install shares, so the ledger spells a name as the takes carry it; 409 with the reason when the policy refuses a part that was asked for, and nothing is installed then; 409 too once the role is filled by another camera than the one the solve was made for, or by none (`this solve is of camera 'a', and the left wrist role is filled by 'b' now; nothing was installed. Solve a take of the camera now in the role, or give the role back to 'a'`), and while a move of lens files is not ended (the sentence of `assignment.half_done`). The install holds the station service's lock on the roles (`StationService.roles_held`) from that check until its files are written, so an install asked for during a change of roles waits for the change and is then judged by the roles it left. A position solved in the same run as intrinsics (`install.extrinsics.with_intrinsics`) is only right under them: asking for `extrinsics` installs that run's intrinsics with it, unless the station's intrinsics file already holds them, and it is refused when those intrinsics may not be installed. A position-only run is installed on its own. Head-camera intrinsics installed without that run's position leave the station's `head_camera_extrinsics.json` under a lens calibration it was not solved with: the install goes through, its reply carries `warning`, a sentence that says so and asks for the headset calibration to be run again for the position, and that file's row in `GET /api/calibration` carries the same sentence as `problem` until the position is replaced. It is a warning and holds no take; the backend keeps it in memory, so a restart forgets it. The recorder copies the calibration files into a session when the session opens, so a successful `install` also ends the recording batch when a session is open and no take is being written, as a change of station does, and the next take opens a session that holds the installed files; its reply carries `recording_batch`: `ended` (this install ended the batch), `new_batch_needed` (a session stays open that does not hold the files, because a take is being written, an interrupted take waits or the recorder refused) and `note`, the sentence for the operator (null when no session was open). A take in progress is never interrupted. When a later part fails to be written after an earlier one was installed, the batch is ended for the part that went in all the same, and the refusal (503 for a write that failed, 409 for a record the store refuses) says so: its `detail` names the file that was installed and what became of the batch, and it carries `installed` and `recording_batch` beside it. A file that went live before the calibration log could be written is installed: it is counted, the batch is ended for it, and the refusal (503) says `<file> is installed, but the calibration log was not updated`, with which file went in before that and which was not installed. An install answers with the solve that was installed, whatever solve the backend holds by then. The extrinsics file states `tracking_latency_s`, the latency the recorder had taken off the take's tracking times, beside `camera_latency_s`, when the take says it: the glove tool and the time aligner move the lag by what that latency has changed by since. It also states the tracking its head poses came from (`"pose_source": "openxr"`), which every reader of a position asks for, and what became of the take's head tracking (`head_tracking`: whether the headset lost its position, what that cost, and the take's lowest and median reading of how the position followed the turning). Work files go under `<calibration dir>/runs/`, named as the command line names its runs, never into a recording. |
| `POST`/`GET /api/calibration/check`, `POST /api/calibration/check/stop` | The live check of the installed head-camera calibration ([`calibration_check.py`](egocap_web/calibration_check.py)), with `X-Control-Token`. It reads `head_camera_intrinsics.json` and `head_camera_extrinsics.json` once, at the start, and writes nothing: no take, no file, no ledger entry. `POST` (`{"board"}`) starts a check in place of any before it and is refused with 409 and the reason when the calibration cannot be judged at all: no camera in the head role, a head camera file missing, unreadable, solved for another camera or made with another tracking source (`calibrate the headset first: ...`), a launcher report that could not be read, a correction the launcher's record does not describe, a camera the capture server delivers that has sent no picture (`there is no live picture from this camera`), a take being recorded (`a take is being recorded, and the check never runs beside one: finish or discard the take first`), and a LiveKit camera whose video could not be recorded either (`the check gets this camera's video the way a take does, and could not: ...`); 400 for a board that could not exist. **For a head camera that arrives over LiveKit the backend joins the video room for the length of the check** ([`calibration_check_pictures.py`](egocap_web/calibration_check_pictures.py)): the recorder's own `LiveKitRecordingSource`, told of that one stream, joins in the background, and each frame's time is the publisher's timestamp placed on this machine's clock through the clock-sync mapping, as for a take. Nothing is recorded. It leaves the room when the check is stopped, when no page has asked about it for 20 seconds, when a take starts (the recorder's source awaits `yield_to_take()` before its own join), when the check is started again, when the video fails, when the check has run for ten minutes (its longest, for a check of any camera), and at shutdown. Every one of these ways out is guarded: whatever a step of the leave raises the room is still left, the failure is logged, and neither the take, the stop nor the shutdown is failed; a take waits at most two seconds for the check's leave, which otherwise finishes behind it. A way into the room that fails is said in one fixed sentence per stage (the join, the first picture, the clock mapping); what the video library or server said goes to the log only. `GET` (about 3 Hz; 404 when no check runs, with what became of one the backend ended itself: `the check ended because a take started: the two never run together`, `the check ended because the page that started it stopped asking about it` or `the check ended after ten minutes, its longest: start it again to go on checking`) looks at the newest picture CaptureServer delivered, when it is a new one under two seconds old, with every head pose that arrived since the last look; a picture that is here before the tracking sample after it waits, up to half a second, until the tracking has reached its time. A picture of another size than the installed calibration describes is not judged: `available` is false, `unavailable_reason` says so and what to do, and `preview` is the picture as it came. It answers `phase` (`checking`), `camera`, `corrected` (whether the corrected camera's matrix is used, since this run corrects the camera's video), `camera_lag_ms` (the stored lag taken off each picture's time), `elapsed_s`, `available` and `unavailable_reason`, `video_room` (whether the backend is in the room for this check now: false again once its video failed) and `waiting` (what it waits for there, in words: the join, the first picture, or the clock mapping; null otherwise), `check` (the library's record: `phase` `fixing` or `checking`, `judged` and `cannot_judge`, `error_px`, `rms_px`, `worst_px`, `views`, `head_turn_deg`, `board_wander_m`, `pose_fit_px`, `camera_offset_m` and `camera_offset_uncertainty_m` (the camera offset the board's wander implies, and how closely the views pin it), `camera_lag_off_s` (the error in the stored lag it implies; null while no picture counted can show one), their `limits`, `enough`, `verdict`, `no_verdict` (why views that are enough by their count still carry none: the head has turned about one axis only, or the views do not pin the offset), `notes` (what is said beside a verdict), `restarts`, `hints`), `preview` (the picture with each corner seen and each corner predicted drawn on it) and `note`, the sentence that says what it reads and that it writes nothing, and for a check in the room that the backend is in it while the check runs. A look is made only when the page asks; nothing runs between two polls. `stop` ends it. See [`../CALIBRATION_TOOLS.md`](../CALIBRATION_TOOLS.md#checking-the-installed-calibration-live). |
| `GET /api/calibration/rectification`, `POST /api/calibration/rectification/preview`, `PUT /api/calibration/rectification/plan` | The rectification tool, with `X-Control-Token` on every route. Nothing here corrects video: the camera bridge does, from a table the launcher builds when the capture stack starts, out of the choices saved here and the installed lens calibrations. What the launcher applied is read once at startup from the file it names in `EGOCAP_STREAMS_STATE`, so a saved choice takes effect at the next start. With no file named there are no stream facts and no camera is taken for corrected. A file that was named and cannot be used (missing, damaged, of another version, or one that corrects a camera as no role or two cameras as one role) leaves the run unknown, which is never read as "nothing corrected": the log says why, the recording readiness check holds every take for the whole run (`the launcher's report of the camera streams could not be read, so a take could not say whether its video is corrected; start the capture stack again`), lens takes and lens solves are refused, a preview uses no live picture, and the overview and the listing say so in `notes`. The file also says whether the run was started with rectification switched off (`no_rectify`, the launcher's `--no-rectify`); the backend logs that at startup and the listing says it in a note. `GET` lists each role: `role`, `camera` (the camera the roles in effect give the role: the station in use's, else the camera setup's. A lens file follows its camera to the role those roles give it, and the next start plans the role's choice for that camera, so the role's file and choice are judged for it and for its own stream, whatever role this run started it as. Only where the roles give the role no camera, or one this run does not bridge, is it the camera the launcher took for the role, and not when the roles give that camera to another role), `started_as` (the role this run started that camera's stream as, null for none or for a camera it does not bridge), `intrinsics_file`, `installed`, `model` (what the installed file states, else null), `problems` (why the installed calibration cannot be corrected with, one sentence each: the planner's gates, a file solved for another camera than the one now in the role, a calibration that is not for the picture the bridge receives by the divisor it declares), `plan` (what is saved: `enabled`, `output_size_wh`, `balance`, `fov_scale`, `allow_border`, `K`, `oversample`; else null), `plan_problem` (the planner's refusal of the saved, switched-on choice for a calibration that is sound, else null; the card keeps its controls, since changing the choice is the cure), `applied` (what this run applies to the camera, else null: `plan_matches`, whether it is the saved choice, the oversample included; `calibration_matches`, whether it was built from the calibration installed now; `output_size_wh`, `balance`, `fov_scale`, `explicit_K`, true when the applied view was a stated camera matrix, in which case `balance` and `fov_scale` are null; `K`, that matrix as a plan entry carries it, null when the view was fitted from a balance or when the record's matrix is not one a reply can carry; `oversample`, `outside_share`, `field_of_view_deg`), `stream` (what the launcher reported: `source_size_wh`, `divisor`, which for a corrected stream is the plan's oversample, and `published_size_wh`; null for a camera it did not report), `preview_source` (`live`, `take` or null: where a preview's picture would come from; never `live` for a camera whose video this run corrects), `warnings` (the planner's warnings for the saved, switched-on choice, planned as a save plans it; empty when nothing is saved, it is off, or it cannot be planned) and `restart_needed` (whether starting the capture stack again would change what is applied to this camera: false for a camera with no `stream`, when the launcher's report could not be read, and for a switched-on choice whose calibration is not installed or has `problems`, or that has a `plan_problem`, on which the launcher refuses to start; otherwise true when this run started the camera as another role than this one, or as none, since the next start publishes it as this role and applies this role's choice to it, and true when the saved choice differs from what this run applies). Beside the cameras the listing carries `restart_needed` (true when any camera's is), `plan_file_usable` (false while the plan file is there and cannot be understood), `streams_reported` (whether the launcher's report of the streams is at hand), `streams` (by camera name, `{"corrected": true or false}` for each camera the launcher reported it bridges, which the live camera tiles mark as "Corrected" or "As received"; taken from the report alone and never from a saved choice, and empty without a usable report) and `notes`: sentences about the station's rectification as a whole, shown by the page as sent and never among a camera's `problems`, since the page takes a camera's controls away over those (the plan file cannot be understood and saving replaces it; the launcher's report could not be read, so what this run applies is unknown and no take is recorded; the run was started with rectification switched off; the backend was given no report of the camera streams; the launcher took another camera for a role than the station assigns it, in one of three sentences that end by saying which camera the tool shows for the role: `The rectification tool shows the launcher's camera for the role` where the station's is not bridged, `... shows the station's camera for the role, with what this run applies to that camera` where it is, as after roles were changed on the page, and `... shows no camera for the role` where the role is given to no camera and the launcher's camera to another role). Between a change of the roles and the next start nothing is refused here that that start accepts: after two stamped cameras are exchanged, each role's card shows its new camera with no problem, `restart_needed` true, and a save is accepted. `preview` (`role`, `output_size_wh`, `balance`, `fov_scale`, `allow_border`, `K`, and optionally `oversample`, 1 when absent) plans as the launcher will, for the picture the bridge receives with the divisor the calibration file declares, and answers `tiles` (`received`, with the area kept outlined, and `corrected`; base64 JPEG, sent no larger than 1280 pixels a side), `received_size_wh` and `corrected_size_wh` (the pictures' own sizes), the planner's `figures` (with `oversample`, `table_size_wh` and `suggested_oversample`) and `warnings` as it gives them, and `source`. The corrected tile is the picture as it would be published: one pass through the plan's maps, then the box filter by the oversample. The picture is the newest live picture when CaptureServer delivers the camera directly, else the middle frame of the take changed last that holds the camera's video as received at the size the calibration was solved at (takes recorded corrected, takes of another size, aligned or rectified copies and pending takes are passed over; the listing's `preview_source` is chosen by the same search), enlarged by the declared divisor to stand for the bridge's picture. 409 with the planner's own sentence when it builds no plan, and when there is no camera in the role, no usable calibration or no picture; 400 for an unknown role. `plan` (`{"cameras": {role: choice or null}}`; a role that is not named keeps what is saved, null removes its entry, a choice with `enabled` false is kept with its values for the day it is switched on, and a choice without `oversample` is saved with 1) checks every choice and plans each one that is switched on, then writes `<calibration dir>/rectification/plan.json` whole and atomically and answers with the listing. A choice that cannot be planned refuses the save with 409, the planner's sentence as `detail` and the `role` beside it, and nothing is written; 400 when `cameras` is not an object or names an unknown role; 503 when the file cannot be written. A plan file the launcher refuses to start on (one that cannot be read, is not valid JSON, is not a version 1 plan with a `cameras` object, or holds an entry that is not an object with a real true or false `enabled`) reads here as nothing saved for every role, and an entry whose geometry is not well formed is left out; the log says which, the listing says so in `notes` with `plan_file_usable` false, and the next save writes the file again whole. The plan file, the streams state and the session's record are named, laid out and read by the library (`egocap.calibration.rectification_files`), which the launcher and the command line use as well. Listing, preview, save and the overview's restart check run one at a time on a worker of their own. When a camera is corrected in this run every session carries, copied and hashed like the calibration files and required for a session to open, `rectification.json` (`{"version": 1, "cameras": {name: what was applied}}`), the corrected camera under the role's intrinsics file name, and the station's lens file byte for byte under the role's lens name (`egocap.calibration.files.ROLE_LENS_INTRINSICS`), so a recording's files describe its pictures. The backend writes the run's copies beside the launcher's file at startup and looks for them again when a session opens and before each calibration take; the lens is copied only while it is still the file the correction was built from. When a copy cannot be had no take is recorded, from the tools or the recording page: `the record of this run's rectification is missing, so no take can be recorded; start the capture stack again`, or `<file> is no longer the lens calibration this run's correction was built from, so no take can be recorded; start the capture stack again`. |
| `GET /api/calibration/rectification/takes?path=`, `GET /api/calibration/rectification/take?take=`, `POST /api/calibration/rectification/take/frame` | Choosing a kept take and looking through it ([`take_inspection.py`](egocap_web/take_inspection.py)). These three list the recording output or show a recorded frame, so they admit a request as the recordings browser admits its own, by its function (`recordings.header_refusal`): the control token in `X-Control-Token` (401 `enter the control token to browse recordings` without it), and a 403 for a request a browser marks as sent by another site. They are also held to that browser's switch (`recordings.browsing_refusal`): unless `EGOCAP_RECORDINGS_ENABLED` is set, each answers 403 `recordings cannot be browsed on this station; whoever looks after it turns that on by setting EGOCAP_RECORDINGS_ENABLED=1 where the backend is started`, after the credential has been checked and before anything is read. The rectification tool's one-frame preview above is not held to the switch. `takes` answers `{"path", "entries": [{"name", "take", "outcome", "mtime"}]}`: the folders under `path` as the recordings browser's own listing finds them (`recordings.directory_listing`), files and the folders of derived copies (`_aligned`, `_rectified`, however the name is cased) left out, each marked as a take that can be opened or not (`take`: an `episode_N` folder that holds `zarr.json` and is a finished take by the record its session keeps of it: kept, flagged or quarantined; a take whose record says it still waits, was rejected or was discarded, or whose record cannot be used, is not one, and a folder no record owns is told by its name), with what became of a take that can be opened (`outcome`: `kept`, `flagged` or `quarantined`; null for a folder that is no take and for a take no record speaks for); a path that leads to no folder there is a 404. What became of a take is read by `rectified_copy.recorded_outcome`, which asks `egocap.analytics.day_report.take_disposition`, the reading the end-of-day report is made with; `take` and `take/frame` refuse a take that is not finished by it (409 `that take was never finished; choose a take that was kept`, 404 `that is not a recorded take` for one rejected or discarded, 409 in a sentence for a record that cannot be used). `take` answers what such a take holds: `cameras` (each with `frames`, `duration_s`, `recorded`: `as_received`, `corrected` or `unknown` with `recorded_note`, and for a video recorded as received the `role` whose files in the take's session describe it, told by the take's own session (`role_told_by: "take"`: a session file stamped for the camera, else the session's record of its camera roles, `camera_roles.json`, read by `session_roles.recorded_roles`) or, where the session tells nothing, by the station's roles as they are now (`"station"`)), `lenses` (for each role the lens file the take's own session holds, with its model, error, date and the camera it was solved for, and for a file that cannot be read a `problem` and nothing else, or null) and `copy` (`name`, `exists`, `problem`: where a corrected copy goes and whether one is there, or with a null `name` the sentence for why the page writes none of this take). A take in a folder that carries no session's marks is `unknown` (`this take is not in the session it was recorded in, ...`) and nothing of it is shown corrected. `take/frame` takes `{"take", "camera", "role", "frame", "views", "max_side", "geometry"}` and answers one frame: `frame`, `frames`, `time_s` (since the camera's first frame, by the recorded capture times), `duration_s`, `fps`, `recorded`, `headline` (one sentence on what is shown and what it rests on, and a second when the video declares another number of frames than the take recorded, since a picture may then stand beside another frame's time), `calibration` and `views`, each either `{"jpeg", "size_wh", ...}` or `{"unavailable": "<sentence>"}`: `recorded` (the frame), `corrected` (the lens's whole view, with `figures` and `outlined`) and `stored` (the frame through the plan `rectify_take.plan_for_video` gives for `geometry`, with the planner's `figures` and `warnings`; for a take recorded corrected the recorded picture again, with `same_as_recorded` and the figures of the take's own record). One request decodes one frame; `max_side` is held to 160..1280. Only the take's own session files are read, never the station's calibration directory, and none of them through a link: a video file that is a link is no camera of the take, and a session lens file or `rectification.json` that is a link or no regular file is not opened (the lens then counts as not held, the record as unknown). What a take's files claim is bounded before it is believed: more than 10 368 000 frames of a camera (`take_inspection.MAX_TAKE_FRAMES`, a day at 120 frames a second) is a 409 before a row is read, `take` reads the shape of the frame times and their two ends only, and a video that declares more than 16 777 216 pixels (`rectified_copy.MAX_PICTURE_PIXELS`, the planner's largest picture) or more than `rectify.MAX_SOURCE_SIDE_PX` a side is a 409 before a frame is decoded. The video stays open between requests with up to 256 MiB of decoded frames and up to 256 MiB of plan maps, every kept plan counted, and is closed when another take or camera is asked for, a minute after the last request, and at shutdown. All of it runs on the planning worker but the listing of folders, which opens no video and runs on a thread of the default pool. |
| `GET`/`POST /api/calibration/rectification/copy`, `POST /api/calibration/rectification/copy/cancel` | The corrected copy of a kept take as a job ([`rectified_copy.py`](egocap_web/rectified_copy.py)), with `X-Control-Token` like the other calibration routes. Each answers `{"job", "options", "browsing_off"}`; `browsing_off` is null, or on a station that left the recordings browser off (`EGOCAP_RECORDINGS_ENABLED`) the sentence above, with which `POST` then refuses every start (403) while `GET` and `cancel` still answer. `POST` takes `{"take", "cameras": {"<video name>": "<role>"}, "geometry", "encoder", "quality"}` and starts `rectify_take.rectify_episode` into `<session>_rectified/<episode>` on a thread of its own; a `geometry` without an `oversample` gives each camera the oversample its reduction needs. One copy at a time (409 `a corrected copy is already being written; wait for it, or cancel it`), and none while the recorder is writing a take (409 with the recorder's sentence; 503 in a sentence when the recorder's state cannot be read) or was asked for one whose start it has not answered yet (409 `a take is being started; write the copy once it has ended, or in a moment if it was refused`). A start is also refused (409, before anything is written) for a take the capture checks marked bad, flagged or quarantined, each in its sentence (only a kept take is copied from the page: the copy would not say what the checks found, and a quarantined take's would land under `_quarantine`), when the copy has no place that is a folder of the recording output itself (`rectified_copy.copy_place`: a take directly in the output, a `<session>_rectified` that is a link or a recorded session, a place that does not resolve under the output or lies under `_quarantine`), and when the recordings disk has less free space than the station checklist asks of a take, by the checklist's own limit and in its own figures (`setup_checks.short_of_room`: `the recordings disk has too little room for a take (9.2 GB free; 10 GB needed), ...`); a running copy stops, as `failed` with the sentence, when the disk falls under that. A copy that is running when a take is asked for stands aside until the recorder is idle (`paused`), because it would take the processor the recorder needs: the recording coordinator tells the job (`on_episode_starting`, wired in `app.py` to `stand_aside_for_a_take`, which calls `RectifiedCopyService.hold_for_a_take` and has the glove offset tool's preparation and fit give up as well) before the first thing a start waits for, which is `before_take` (the gloves' look-up and their restart of capture) and otherwise the recorder's own opening, for the page's take and a calibration tool's alike. The job's own look at the recorder every quarter second keeps the copy held while the start is not answered (`RecordingSessionCoordinator.take_asked_for`), lets it go on once the recorder is idle, which is at the next look after a take that was refused or held, and is the fallback should the recorder's word not have come. The copy's encoder runs at the lowest priority and on half the processor's cores (`ENCODER_THREADS`). A malformed request is a 400; a picture the planner would not take and a quality the encoder cannot honour are a 409 in the library's words. Whatever depends on the disk is the job's to report: `job.state` is `idle`, `running`, `done`, `failed` or `cancelled`, with `message` (the backend's words for what it is doing or came to), `progress` (0 to 1 over the cameras asked for, null while it cannot be told), `paused`, `error` (the library's sentence, for `failed`) and `result` (for `done`: `copy`, named relative to the recording output, `encoder`, `quality`, and for each camera asked for whether it was `rectified`, its `frames`, sizes, field of view, the calibration file and whose it was, and the library's `notes`, or the `reason` it was left out). `cancel` tells the copy to stop at its next frame; the job stays `running` until its worker has left and removed what it made, then reads `cancelled`. `options` lists each encoder with the qualities it takes (1 to 51 for either ffmpeg encoder), its default, and why it cannot be used on this computer (ffmpeg missing, or without the encoder: the ffmpeg is asked once which it has), and the encoder and picture a copy gets when nothing is chosen. The job is kept in memory, goes on when the page is closed, and is told to stop at shutdown. |
| `POST`/`GET /api/calibration/glove/session`, `GET /api/calibration/glove/session/samples/{i}`, `GET /api/calibration/glove/session/samples/{i}/frame` | The controller–glove offset tool's labelling session, with `X-Control-Token` on every route. `POST` (`take` or null for the take the last glove recording saved, `samples`: 10 to 80, 40 when absent) reads the head camera's video and the tracking of a finalized take and samples frames that show a gloved hand; it replaces the earlier session once it is ready. The head camera is the one the take's own session recorded in that role (`camera_roles.json`), and the one the station assigns now only for a session that states none. 409 while a take is being written or was asked for (the application's `take_holds_background_work`), and for a preparation under way when the recorder announces a take, which gives up at its next step (`A take is starting, so the frames were not prepared. Prepare them again once it has ended.`); 409 while another session is being prepared, when neither the take nor the station names a head camera, when the head camera's intrinsics or extrinsics are not installed (`calibrate the headset first`) or were solved for another camera than the take's head camera, when the position file is not stamped with the tracking it was made with, when the take's `rectification.json` cannot be read, lists the camera without describing the corrected one or states another picture size than the take's video, when the take cannot be labelled (no tracking, glove joints or head-camera video at its frames, glove rows that are not the 25-joint hand, a video that is not the calibrated picture at some scale, or too few frames showing a hand), when the stored camera lag cannot be carried over to the take because the take does not say which tracking latency it was recorded under, and when a calibration file or the take changed while the frames were being prepared; 400 for a malformed body. `GET` is the session (404 when there is none): `id` (each session has its own, which tells it from the session that replaces it), `take`, `samples`, `image_size_wh`, `fingers`, `bones`, `start` (`installed` when the fit began from the station's offsets, else `nominal`: each hand then starts from one fixed mounting of a controller on a glove, the same every time, which only says how the hand is first drawn; offsets that are not stamped with the tracking they were made with, that are written in a newer layout or that state another correction than this software's are not started from), `turnable` (the hands the operator may still turn by hand: those that start from the nominal and are not fitted yet) and `turns` (the quarter turns there are, `roll` and `swing`), `warnings` (sentences the operator reads before clicking: a glove whose recorded skeleton is not in the expected joint order, and installed offsets the fit does not start from, with what an install then does to that file), `camera` (`rectified`, `model`: which description of the head camera the hands are projected with: the corrected pinhole camera the take's session describes when the take was recorded corrected, in which case the installed lens file takes no part, else the installed lens), `camera_lag_ms` (the camera lag under which the samples' tracking was read: the one the installed head-camera extrinsics record, moved, when that file also states the tracking latency it was measured under, by what the recorder's tracking latency has changed by between that calibration's take and this one), the `offsets` as they stand, each hand's last fit (`fits`: `rms_px`, `clicks`, `frames`, the distinct frames of the clicks the fit used, `at_translation_limit`, true when the fit stopped at the furthest offset the tool fits, `ambiguous`, true when the clicks fit the hand turned another way as well, `fingertip_sigma_mm`, how far an open hand's fingertips may lie from where the fit puts them, one standard deviation predicted from where the clicks lie, 1000 when they leave a direction free, `view_turn_deg` and `view_distance_ratio`, how differently the clicked frames show the hand: the root-mean-square angle of its orientations in the camera from their mean, and its largest distance from the camera over its smallest, `held_out_px`, the root-mean-square error of every click as a fit of the other frames' clicks predicts it, null for clicks on one frame, with `held_out_frame`, the sample the other frames agree with least, and the backend's word for the fit, `grade` (`pass` for a fit that meets every requirement and may be installed, else `review`) with the one sentence on what it still needs in `review` and, in `held_by`, the name of the figure that sentence's requirement is held against (`frames`, `clicks`, `view_turn_deg`, `fingertip_sigma_mm`, `held_out_px`, `rms_px`; `ambiguous`, `at_translation_limit` or `figures` where it has none; null for a pass)), `install_within_fingertip_mm` (the largest `fingertip_sigma_mm` a fit may have and be installed), `pass_needs` (everything a hand's fit needs to pass: `frames`, `clicks`, `view_turn_deg`, `fingertip_sigma_mm`, and `held_out_px` in pixels of the session's pictures), `install` (`allowed`, `reason`), `installed` and `stale`: null, or why the session can no longer be fitted or installed (the head camera's calibration, the station's wrist-offset file, whatever the fit started from and whether or not there was one, the take, its record of a corrected camera included, or the calibration directory is no longer what it was prepared from; the station's lens file is not among them for a take recorded corrected). `GET` looks at those again, so a reopened tool learns that its session is over; `install.reason` then carries the same sentence. `samples/{i}` is one sampled frame's `index`, its `frame_index` in the take and the `overlay` to draw over it under the offsets as they stand now (per hand `valid`, `joints_px`, `tips_px`, `wrist_axes_px`, `controller_axes_px`), so it is read again after a fit; `samples/{i}/frame` is that frame as recorded (`image/jpeg`); 404 for a sample the session does not have. A sample read may name the session it means (`?session=<id>`) and is then 409 once a newer session has replaced that one, so one session's overlay is never drawn over another's frame. |
| `POST /api/calibration/glove/session/fit`, `POST /api/calibration/glove/session/turn`, `POST /api/calibration/glove/session/reset`, `POST /api/calibration/glove/session/install` | Changes to the labelling session; each answers with the session and is 404 without one, and 409 while another fit or install of it is still running. A change may name the session it means (`session`: its `id`) and is then 409 once a newer session has replaced that one, so clicks placed on one session's frames are never fitted to another's; a change that names none means the current session. `fit` takes the page's whole click list (`clicks`: `sample`, `side`, `finger`, `u`, `v`, at most one per fingertip of a hand in a frame) and fits each hand that has at least three usable clicks; a hand with fewer keeps its offset. A hand with enough clicks is searched for from many starts unless such a search already found a single answer to these very clicks, weighed as they are now, and the hand is where that search left it; a fit from one start says nothing of a second answer and is never taken for unique, so a fit whose search could not be made is held (`held_by`: `ambiguous`, `Fit this hand again: ...`). 400 for a malformed click, 409 once what the session was prepared from has changed (`stale`), and 409 while a take is being written or was asked for, or once the recorder announces one between the hands (`A take is starting, so nothing was fitted. Fit again once it has ended.`): the session is then as it was. `turn` (`side`: `left` or `right`; `about`: one of the session's `turns`) turns a hand that is drawn the wrong way round a quarter turn in place, for an operator who would rather click on a hand the right way round; the fit does not need it. 400 for a hand or a turn there is none of, 409 for a hand that starts from installed offsets or has been fitted. A turn becomes part of where the session starts, so `reset` keeps it. `reset` goes back to the offsets the session started from and forgets its fits. `install` (`operator`) writes `wrist_calibration_offsets.json` into the calibration directory, archived and stamped in the ledger under `wrist`; 400 without an operator name, or with one the station store's rule refuses (longer than 128 characters, a control character, half of a surrogate pair), the same rule as the headset tool's install; 409 with `install.reason` while the offsets may not be installed (a hand that started from the nominal has no fit, a session that started from the installed offsets has fitted no hand, which is `Fit a hand first`, or a fitted hand does not pass: its fit stopped at the furthest offset the tool fits, its clicks fit the hand turned another way as well, are too few or on too few frames, lie on frames that show the hand turned too little apart, hold its fingertips more loosely than `install_within_fingertip_mm`, or are predicted or matched further off than `pass_needs.held_out_px`; the reason is each such hand's `review` sentence, naming the hand); and 409 when what the session was prepared from (the head camera's calibration, the station's wrist-offset file, the take, the calibration directory) is no longer what it was, in which case the session says so in `stale` and the frames are prepared again; 409 too once the head camera role is filled by another camera than the one the hands were labelled in, or by none (`These offsets were fitted through camera 'a', and the head role is filled by 'b' now; nothing was installed. ...`), and while a move of lens files is not ended. As the headset tool's install does, it holds the station service's lock on the roles from that check until the file is written. Putting another station of the registry in use is not such a change: the calibration directory is the backend's and stays where it is. Like the headset tool's install, it ends the recording batch for the takes recorded next and says so in `recording_batch`; offsets that went live before the calibration log could be written are installed all the same, and the reply is a 503 with `detail` (`wrist_calibration_offsets.json is installed, but the calibration log was not updated`, then what became of the batch), `installed: true` and `recording_batch`; if that step itself breaks, the reply is a 500 whose sentence says that the offsets were installed and a new batch must be started by hand. Whatever else breaks unexpectedly in a session route is logged and answered with a 500 and a fixed sentence. |
| `GET /api/livekit-token?room=ROOM` | Viewer token (subscribe and data messages, no media publishing) for a LiveKit room the session offers (404 otherwise, 503 without signing credentials). Which streams exist comes from CaptureServer's session message. |
| `GET /api/task-files`, `GET /api/task-files/{name}` | Read-only task-catalog API; see [`../data/taskfiles/README.md`](../data/taskfiles/README.md). |
| `GET /api/upload` | Everything the page shows about uploading finished recordings to the station's remote storage, with `X-Control-Token`: one `state` with its sentences (`headline`, `detail`, `steps`), the buttons it offers (`actions`), upload's line in the page's header (`line`), the "Upload automatically" switch (`auto`), the set-up (`setup`: that where recordings go and the key are set, when and by whom, never what to), the connection test (`test`) and the batches (`batches`). In the state `stopped`, `again_at` is when the station tries again by itself (a stop whose cause passes by itself, with the switch on), and null for a stop that waits for Retry now. `at_station` says whether the request came from the station computer's own page. When upload itself could not start, the state is `unavailable` and every command answers `503 {"detail", "reason": "unavailable"}`. No answer of any upload route holds an address, a bucket, a folder or any part of a key, and every one is `Cache-Control: no-store`. See [Upload](#upload). |
| `PUT /api/upload/settings`, `PUT /api/upload/key` | Save where recordings go (`{"settings": {...}, "merge": bool, "operator": name}`) and hand the access key to the keychain (`{"access_key_id", "secret_key", "session_token"?, "operator"}`). Answered only to the station computer's own page (403 with a sentence from anywhere else, and to a request that carries no loopback `Origin`), with `X-Control-Token` in the header, and with bounded bodies. A refused value is named (`400 {"detail", "field"}`) and never repeated; `409 {"detail", "reason"}` when a save cannot be made now. Both answer with the status of `GET /api/upload`. |
| `POST /api/upload/{command}` | The commands, each with `X-Control-Token` and answering with the status: `test` and `stop-test` (the connection test), `auto` (`{"on": bool}`; switching on only at the station computer and only once the test has passed), `now` (upload what waits; also the retry after a stop), `pause`, `resume`, `hold` and `release` (`{"batch": id}`, a batch's `id` from the status: hold a batch back from upload, and release it; the hold is a file under the recording output, `.egocap/held-batches/<session>`; `hold` answers `409 {"reason": "no_such_batch"}` for a batch that is not listed or is never uploaded anyway (a practice batch, one of mock capture); `release` answers it only for what is not a session's name, and releasing a batch that is not held changes nothing and is not refused, so no hold is left without a way out; `503 {"reason": "hold_not_noted" | "hold_not_cleared"}` when the disk does not say afterwards what was asked for, the answer being decided by what the disk then holds), `forget-key` (`{"operator": name}`) and `end-of-day` (sent by the page once the day's report is saved; ends the open batch so that it is uploaded when the switch is on, unless it is a practice batch or held back; the answer adds `ended_open_batch` and `ended_sentence`; 409 while a take is being recorded; the status's `end_of_day` is the sentence for what it will do, or null). `409 {"detail", "reason"}` when a command cannot be carried out now. |
| `POST /recordings/api/session` | Exchanges `X-Control-Token` for the recordings browser's same-site, HTTP-only cookie, scoped to `/recordings`. |
| `GET /recordings/...` | The optional recordings browser's API and file routes, off unless `EGOCAP_RECORDINGS_ENABLED=1`. The listing and every file need the control token (header) or that cookie, else 401, and a request from another site is 403. In the listing a folder that is a finished take carries `cameras` (`[{"name", "recorded"}]`) and a camera's video inside a take carries `recorded`: `corrected`, `as_received` or `unknown`, read from the take's own records (the session's `rectification.json`; none in the session a take was recorded in means as received, and a record that cannot be read or a take outside its session is unknown). See [`../recordings_frontend/README.md`](../recordings_frontend/README.md). |

Both frontends' built `dist/` directories are served as static assets from this same process
once present (`uv run python build_support.py` from the project root builds them).

## Configuration

The station's identity, initial operator/task, recording output location, the recording writer
(`recording.video_encoder` / `recording.video_encoder_options`, applied to every camera) and requested cameras
come from a deployment station YAML pointed at by `EGOCAP_STATION_CONFIG` (see
[`station_config.py`](egocap_web/station_config.py) and the shipped
[`recording/egocap/stations/ego_stations.example.yaml`](../recording/egocap/stations/ego_stations.example.yaml)
template). Unset, the backend keeps the configuration-free development workflow below; a
configured-but-invalid file blocks new recording AND requests no cameras at all (capture preview
goes empty too, it is not unaffected), with a reason shown in the UI, never a silent fallback.
Everything else is an environment variable:

### Stations

A site usually has several stations, and an operator picks the one they are at. The registry
([`stations.py`](egocap_web/stations.py)) holds them; the Settings dialog's Station tab edits it.

- **No stations** is the configuration-free default: the deployment's own station label applies and no station
  rule blocks recording.
- **Once stations exist**, a take is refused until one is in use and can record: its ego role is assigned and every
  camera it names is offered by the capture session. The reason is published as `not_ready_reason` in the recording
  snapshot and returned by a refused `start_episode`.
- **Changing the station in use applies in process.** The label shown and recorded changes at once and the
  recording batch rotates, so the next take opens a session carrying the new station's name. It is refused while a
  take is being written. Any change to the station in use, its camera assignments included, holds a take for the
  moment it is applied (`the station is being changed`), so none can open a session under the outgoing name or
  record against cameras being reassigned; the batch rotates when the label or the camera roles in effect
  change. While an interrupted take waits to be recovered or discarded, a change that would rotate the batch is
  refused (`recover or discard the interrupted take first`): a new batch would leave that take behind as an
  earlier session's. While the
  backend holds a video encoder of that take the refusal says what ends that instead: to discard the take, or,
  for an encoder that outlived a kill, to discard it again and to restart the backend if that fails. Which
  cameras CaptureServer is asked for stays a deployment setting (the station file);
  restarting the backend is the only way to change that.
- **The station in use holds the camera setup.** `GET /api/operator-settings` returns its camera type, roles and
  port labels, and they are changed through the station routes; a `PUT` of those three fields to the operator
  settings is refused while a station is in use (`the station in use holds the camera setup; change it on the
  station`).
- **Assigning the cameras.** The camera roles in effect are the one statement of which camera fills which role
  ([`camera_assignment.py`](egocap_web/camera_assignment.py)): the station in use's `camera_roles`, else the
  camera setup's in the operator settings. The launcher reads them from the files at every start, and
  `--stream-role` only seeds them or is refused against them. `GET /api/stations` and the reply of every station
  change add what assigning needs: `cameras` (every stream the launcher bridges in this run, then whatever else
  the capture session offers; each with `name`, `bridged`, `offered`, `device` in the sender's words such as
  `Argus device 0`, and `launched_role`), each station's `camera_labels` (the port labels the station states, by
  camera; no program reads one off a board), and `assignment`, which is judged for the roles in effect, the
  camera setup's when no station is in use:
  - `restart_needed` with `restart_note` when a new start would give the bridged streams other roles than this
    run was started with. Until then a take is refused, a calibration take included (`the camera roles were
    changed after the capture stack started; start the capture stack again before recording`). This holds
    with no station at all once the camera setup assigns a role. A camera setup that assigns none is the
    configuration-free default and is not compared while the run gave a role to one stream at most; a run
    started with roles for more than one stream had them from a saved assignment, and one cleared since is
    held like any other change.
  - `lens_notes`, a sentence for each calibration file of an assigned role that is another camera's, then for
    each that names no camera. The checklist's Camera calibration item says the same sentences: it fails for
    another camera's file, whether or not calibration is required, and with no station in use it does so
    where the camera setup assigns a camera, and holds a take; for a file that names no camera it only warns
    (see [Start-of-day flow](#start-of-day-flow)).
  - `unconfirmed`, the files of assigned roles that name no camera: a role's lens file, and for the head role
    `head_camera_extrinsics.json`, with one camera assigned or several, with a station in use or none. Each
    has `file`, `role`, the `camera` now in the role, `kind` (`lens` or `head_position`) and `ask`, the
    sentence that says what confirming asserts (`POST /api/camera-roles/confirm-lens`). Such a file holds
    nothing: a station whose files were made before files named their camera records as before and is told
    where to confirm them (`<file> names no camera; confirm on Settings, Station that it is the lens of the
    camera in this role, or calibrate that camera's lens`; `head_camera_extrinsics.json names no camera;
    confirm on Settings, Station that it is where the camera in the head role sits on the headset, or run the
    headset calibration again`).
  - `moved`, what the change this listing answers did to the calibration files (empty on a read), which
    includes a sentence for each file that names no camera and stayed as it is, so a line there does not
    mean a file changed, and
    `half_done`, the sentence that holds every take while a move is not ended, else null. What a start did to
    end a move an earlier run left (below) is given in `moved` once, to the first listing asked for with the
    control token; a listing without the token is not told, and does not use the telling up.

  `PUT /api/stations/{id}` takes `camera_labels` as a partial map (null or an empty label removes one; at most
  24 characters). A file whose `camera` entry is there and is no camera's name (a number, null, a list) is not
  in `unconfirmed`: nothing writes over the entry, so it has a note of its own (`<file> has a "camera" entry
  that is not a camera's name, so it cannot be checked against the camera in this role and nothing is recorded
  in it; calibrate that camera's lens to replace it`).
- **The lens files follow their camera** ([`calibration_moves.py`](egocap_web/calibration_moves.py)). A solve
  stamps a lens (intrinsics) file with the camera it was made for. When the roles in effect change, each
  stamped lens file ends under the name of the role its camera now fills. One whose camera fills no role any
  more is set aside in the calibration history when another camera takes its role, and stays where it is when
  the role is left empty. So is a spare copy, a second file stamped for a camera whose own role already holds
  its lens: the sentence then reads `... is set aside in the calibration history: 'a' has its lens under
  <file>`. Every file taken from a role's name is first kept in `history/<date>/` the way an install keeps
  a file it replaces.
  **A file that names no camera is never given one as a side effect.** It only warns while its role keeps its
  camera. When the role changes hands (its camera becomes another camera or none), two stories fit a file with
  no name in it, and no program can tell them apart: the camera moved, and the file is the old camera's; or the
  assignment was wrong, and the file was right for the role all along. Recorded as the old camera's on a guess,
  a wrong first assignment that is then put right would leave lens files that name the wrong cameras, with
  every warning gone quiet. So the change **asks** (`asks` in the forecast; the role's lens file, and for the head
  role `head_camera_extrinsics.json`), and the save carries the answer in `unnamed`, file name to answer:
  - No answer is assumed. A change that leaves a question unanswered is refused, by the forecast and by the
    save alike (`calibration_moves.choice_needed`): `<file> names no camera, so it cannot be told which camera
    each belongs to. Choose for each whether it moves with the camera that had its role or stays where it is;
    the change is saved once that is chosen`. Delete of the station in use carries no answer, so over such a
    file it is refused with that sentence and `a delete cannot carry that choice, so put another station or
    none in use first and choose there`.
  - **`stay`**: no byte of the file changes. It stays under its role's name, and keeps its
    warning wherever its role has a camera afterwards (`<file> names no camera: it stays under the left wrist
    role, with no camera recorded in it, and keeps its warning`; afterwards `... named ... stayed ...`). No
    step, no journal, no history copy.
  - **`follow`**: the operator says the file was made with the camera that had the role. The file as it was
    goes into the history, the same record is written with that camera's stamp (what a confirmation writes),
    inside the same journalled move, and from there it is a stamped file: a lens follows its camera, is set
    aside, or stays under a role left empty; the head camera's position stays and holds takes until the
    headset calibration is run again for the new head camera (`<file> names no camera: it is recorded as the
    lens of 'a', which fills the left wrist role now`, afterwards `<file> named no camera: it was recorded as
    the lens of 'a', which filled the left wrist role until this change`; `the head position of 'a'` for the
    position).

  Only `follow` and a confirmation (`POST /api/camera-roles/confirm-lens`) ever write a camera's name into a
  file. An answer for a file the change does not ask about is refused with nothing changed (`<file> is not
  asked about by this change, so the answer given for it does not apply; nothing was changed. Look again at
  what the change does`): it was given for another state of the files or the roles, which is what a save gets
  when either changed after the dry run. `unnamed` is a field of the change, on `PUT /api/stations/{id}`,
  `POST /api/stations/select`, `PUT /api/operator-settings` and the preview; it is never stored. A `camera`
  entry that is no camera's name is not asked about and is never written over, by `follow` or by a
  confirmation: the file stays, and is replaced by calibrating again.

  A role that had no camera asks nothing: its file stays and warns. A file that names no camera never moves,
  and a change that would have to move one out of the way is refused, in a sentence naming the file, with
  nothing saved. Where the file stays under a role that changes hands, the sentence names the two ways out
  (`<file> names no camera and stays where it is, so the lens of 'b' cannot move to its name; either answer
  that <file> was made with 'c' and let it follow that camera, or confirm on Settings, Station whose lens it
  is, and then make this change`); under a role no camera fills it reads `<file> names no camera and no camera
  fills its role, so it cannot make way for the lens of 'b'; first give the right wrist role to the camera
  that file was made with and save, then make this change`; and under a role whose own camera keeps it while
  another file stamped for that camera would move there, `... confirm whose lens that file is on Settings,
  Station, or calibrate the lens of the camera now in its role, then save again`. The head camera's position
  refuses no change: it never moves. Three things are
  not a lens and never move: `rectification/plan.json` (the view wanted of a role), `head_camera_extrinsics.json`
  (where that camera sits on the headset: while another camera fills the head role the checklist fails with
  `head_camera_extrinsics.json stays: it is where camera 'a' sits on the headset. Run the headset calibration
  again for 'b' before recording; takes are held until then`), and `wrist_calibration_offsets.json`.
  After a swap of cameras whose lens files are stamped, a restart of the capture stack is all that is needed.
  - **What changes the roles in effect**, and so moves files: saving the roles of the station in use, putting
    another station or none in use, deleting the station in use, and saving the camera setup's roles while no
    station is in use. All four go through the station service under one lock, are refused while a take is
    being written, and end the recording batch. Every station of a registry shares this backend's one
    calibration directory, and a camera is its stream id on this computer's sender: selecting a station moves
    the lens files to that station's roles. Editing a station that is not in use moves nothing. The launcher's
    `--stream-role` seed never changes a file: it fills only roles nobody holds, so no role changes hands and
    no file is asked about, and `camera_assignment.write_assignment` refuses roles whose plan has any step or a refusal. A step that
    records a file (`MoveStep.stamps`) is planned only for the answer `follow`.
  - **All or nothing.** The move is planned by reading (`plan_moves`, which is also what
    `POST /api/camera-roles/preview` and the launcher ask). Then what each step will put in place is written
    beside its destination under a hidden temporary name (a moving file's bytes; a file answered to follow
    its camera with that camera recorded); `role_change_journal.json` is written into the calibration directory in one
    rename, which is the commit point; each file to be recorded is kept in the history and replaced by its
    prepared copy; every role file that leaves is kept in the history and removed from its role's name, so
    that for a moment those roles hold no lens file and never another camera's; each temporary is renamed
    into place; the roles are saved (the registry, or the operator settings); and the journal is removed. A
    failure before any calibration file is touched (a destination or a history copy that cannot be written,
    a directory that cannot be synced once the copies are prepared) takes everything back and is a 400 naming
    the file and the cause; the roles are not saved. A failure after that leaves the journal: the reply is a
    503 with the half-done sentence and `"half_done": true` (the mark the page words it by: a registry or
    settings file that could not be written is a 503 without it, and changed nothing), no take is recorded, and every further change of roles, confirmation and
    calibration install is refused, until the backend is started again.
  - **The journal** is one JSON object: `version` (1; a journal of a later version is left whole), `started_at`,
    `steps` (each a `source` file, the `camera` it is stamped for or recorded as, its `sha256` as the step finds
    it, whether the step `stamps` the file in place, the `destination` file or null for one set aside, the
    `staged` temporary's name and `arrives`, the hash of what that temporary holds), `did` (the sentences of
    what the move does) and `roles`: `holder`, who holds the new roles (a station id, or null for the camera
    setup), and `roles`, the camera per role. It holds nothing else of the registry or the settings: no other
    station, no name, no port label, no headset address.
  - **At a start** ([`app.py`](egocap_web/app.py), before anything reads a calibration file or a role), with
    no journal the temporaries of a move that never reached its journal are removed: the files and the saved
    roles are as before the change. With a journal the start first checks that every copy the move prepared
    is there whole, or already in place, before it archives or removes anything, and then ends the move in
    one of these ways (`calibration_moves.recover`):
    1. **Finished.** The move is carried through from wherever it stopped, the roles are saved and the journal
       is removed. The roles are put into the registry or the settings as those are on disk at that moment
       (the holder's station gets its roles and is the one in use; for the camera setup no station is in use
       and the settings get the roles), so whatever else was saved since stays. A change that was more than
       its roles, a station renamed or deleted with them, is finished as far as the roles in effect go; the
       rest of it stopped with the backend that was making it. `assignment.moved` carries the move's
       sentences.
    2. **Dropped.** A prepared copy is gone and no calibration file had been changed yet: the journal and the
       copies are removed, and files and roles are as before the change. `assignment.moved` says `a change of
       the camera roles that stopped before any calibration file was changed could not be finished and was
       dropped: the files and the roles are as they were; make the change again on Settings, Station`.
    3. **Files in place, roles refused.** The files are moved and what saves the roles refuses them (the
       station that held them is gone from the registry, the roles are no roles, the registry cannot be
       used): the journal is removed, the files stay where the move put them and the roles as they were.
       `assignment.moved` says the move's sentences and then `the camera roles of that change could not be
       saved, so the files now lie where that change put them and the roles are as they were: assign the
       cameras again on Settings, Station; a file that names another camera than the one in its role holds
       takes until then`. Every file the engine moves names its camera, so the checklist holds each one that
       is under another camera's role.
    4. **Left standing.** The journal stays, every take is held, and `assignment.half_done` and
       `calibration_moves.move_in_progress` (which the launcher prints) say why and what to do
       (`calibration_moves.standing_move` adds whether a backend start ends it):

       | The journal | Sentence | A backend start |
       |---|---|---|
       | can be finished | `the lens files were being moved to follow a change of the camera roles and the move is not finished; no take is recorded until the backend has finished it` | finishes it; after a failure of the disk (full, read-only) the log holds the cause and the next start tries again |
       | lost a prepared copy before any file changed | `a change of the camera roles stopped before any calibration file was changed and can no longer be finished; no take is recorded until the backend is started again, which drops the change and leaves the files and the roles as they were` | drops it |
       | lost a prepared copy after files changed | `the lens files were being moved to follow a change of the camera roles, and the copies prepared for the move are gone, so it cannot be finished; no take is recorded. Remove role_change_journal.json from the calibration directory and start the backend again: the saved camera roles stay as they are, every file the move took from its place is in the calibration history, and a file that names another camera than the one in its role holds takes until that camera is calibrated again` | changes nothing |
       | cannot be read, or is not one this software wrote | `a change of the camera roles left role_change_journal.json in the calibration directory, and it cannot be read, so the move of the lens files cannot be finished; no take is recorded. Remove that file and start the backend again: ...` (the same ending) | changes nothing |
       | is of a later version | `a change of the camera roles left role_change_journal.json in the calibration directory, written by a newer version of this software; no take is recorded. Start that version's backend once, which finishes the move of the lens files` | changes nothing |

    So the journal is removed by hand only where the sentence says to. That is safe: nothing is lost, since
    every file a move takes from its name is in the history first, and no take is recorded with another
    camera's file, since every file a move touches names its camera and the checklist holds one that names
    another camera than the one in its role. The next start then removes the prepared copies that are left.
    The launcher does not start while the journal exists.
  - **No session is ever touched.** A recorded session keeps the calibration files it opened with, under the
    names they then had, and now also says which camera filled each role: every session carries
    `camera_roles.json` ([`session_roles.py`](egocap_web/session_roles.py)), `{"version": 1, "camera_roles":
    {role: camera or null}}` with, in a run the launcher bridges, `"started_as": {stream: role or null}`. It is
    handed to the recorder among the session's calibration assets when the session opens, so it is copied,
    recorded by its hash and uploaded like them, for uncorrected video too. It is never required: a take is
    not held for it, and a session opened before it existed is reopened as it is. Its name is no part of the
    configuration a take is held to when it is finished later (`CalibrationAsset.in_configuration` is false
    for it, and for `camera_latency.json`, which a station gained after takes were recorded without it): a take left interrupted before the file existed is recovered and
    kept as ever, and nothing is written into its session. The record has one reader,
    `session_roles.recorded_roles` (the library's `egocap.calibration.session_camera_roles.recorded_roles`,
    which the command-line tools ask as well): the take tools ask it which role a recorded camera filled before they
    fall back on the station's roles of today (`role_told_by`, above). The time-aligned copy of a session
    carries the file beside the calibration files it explains
    (`aligned_writer.ALIGNED_SESSION_SIDECARS`), so upload sends it with the aligned takes too.
- **What a page without the control token can read.** `GET /api/stations` needs no token. Without one it gives
  every station's name, camera type, camera roles, port labels, required devices and problems, the cameras of
  the run with their device numbers, and `assignment` with its sentences, which name calibration files and
  cameras (never a directory). The headset address stays behind the token, and so does what a start did to
  end a move of lens files (`assignment.moved` is empty without it). A request reads no calibration
  file unless one changed: what the listing says of the files is kept by their size, time and identity and
  read again only when one of those, the roles or a label differs.
- **Names.** Two names that would share one daily log file (they differ only in case or punctuation) are one name.
  Renaming the station in use carries its day over: its timeline, its daily log and its saved report move to the
  new name, and takes recorded under the old name stay part of its report. Once another station records under
  the old name, that name's takes are that station's. A rename is recorded for every station of the registry,
  also one that is not in use and on a day it recorded nothing, so the takes a station left under its old name
  are still listed for it ([`station_uptime.py`](egocap_web/station_uptime.py)). A name changed by editing the
  registry file by hand is not a recorded rename, and choosing another station is not one either.
- **Required tracking devices.** A station may name the tracking devices that must be connected before a take
  (see [Start-of-day flow](#start-of-day-flow)). Changing them rotates nothing and relabels nothing; for the
  station in use the change is refused during a take like any other, and the checklist is judged again before the
  next take is admitted.
- **Headset address.** The backend remembers, per station, the capture host address its headset was given. It does
  so by itself, once a headset is connected, and replaces the remembered one only when the host no longer has it
  and the station and its saved address are still the ones that were looked at.

### Take outcomes and pending takes

Every take is judged when it stops, by the thresholds of the defaults file and the station's `data_check` section
(see the example's [`README.md`](../README.md#capture-checks) for the checks and what each does to a take), except
a take a calibration tool starts, which is exempt from the capture checks and is reported as `kept` with the
`qc_decision` `SKIPPED`. The
recording snapshot carries the result, and every sentence in it is composed in
[`take_outcome.py`](egocap_web/take_outcome.py): fixed text around measured numbers and configured names, never a
directory path. The recorder's own notes can hold raw error text, so each is replaced by the sentence for its kind
and the note stays in the backend log.

- `last_result.outcome` is what to show: `kept`, `flagged`, `quarantined`, `rejected` (media removed),
  `rejected_data_kept`, `discarded` or `interrupted`. Beside it are the recorder's `disposition`, the checks'
  `qc_decision`, `reasons`, `warnings`, `media_removed` and `location` (relative to the recording output).
  A camera rejection has one reason per camera: its average rate against the minimum when its rate while it ran
  was what failed, otherwise how many frames it recorded and about how many a take of that length holds.
- `practice` says whether the batch is a practice batch: every take recorded in it is marked as practice in
  its own record and never uploaded. `new_batch` takes `practice` (true or false; left out, the batch that
  starts is of the kind the one before it was), and nothing else changes it. A practice batch is noted in
  `.egocap/practice-batch` under the recording output, so a backend that starts again goes on in practice; a
  change of kind whose note cannot be written or removed is refused with a sentence: see
  [`../UPLOAD.md`](../UPLOAD.md#practice-batches).
- `saved_count` counts good takes only; `flagged_count`, `quarantined_count` and `rejected_count` count the rest
  of the batch. A take of an earlier session resolved from the page sets `last_result` with `earlier_session: true`
  (the page then names the session in the headline) and adds to no count.
- `pending_takes` lists every take that waits for the operator: the open session's unresolved one (`current`),
  which holds Record; takes of the open session that the integrity check rejected whose data is still on disk
  (`phase` `REJECTED`), which hold nothing and are rows only while that session is open; then what earlier
  sessions left behind, which the backend finds by reading their manifests at start, after New batch, after each
  resolution and every few seconds. The sessions listed are those recorded under any name the station has had and
  those that carry no station name. A session some recorder has open is never listed or acted on: a recorder
  rewrites its session's lock file about once a second, and a session's takes are listed only after two looks
  2.5 s apart found that file unchanged, so rows of earlier sessions arrive a few seconds after a backend start.
  The recorder watches its own marker: when it has not been written for 2.5 s, `ready_to_record` is false,
  `not_ready_reason` and a refused `start_episode` carry a sentence about the recordings folder, and the snapshot
  is pushed when that begins and when it ends. A take being recorded then is not interrupted; `not_ready_reason`
  carries the sentence while `episode_phase` stays `RECORDING`, and the take's `issues` say so afterwards.
  A record found in a session folder it was not written for (a folder copied or renamed by hand) is listed too,
  with neither command offered. Each row has the `reason` it waits, a `recover_note` saying what Recover would do or what the take
  needs, and which commands it is given: `recoverable`, `discardable`, and `recoverable_known`, which is false
  while no camera has been accepted and nothing can be said either way. `blocks_new_batch` is true while this
  process holds a video encoder of the take (`take_outcome.encoder_held`): its release was not confirmed when
  the take was to be kept, which a discard of the take ends, so Discard is offered and Recover is not; a
  `start_episode` and a `new_batch` are refused with a sentence that says to discard the take, the second
  without being tried, since a session that cannot be closed would be left failed. `needs_restart` is true for
  a take whose encoder was still running after it was killed at its last discard
  (`take_outcome.needs_restart`). Discard is still offered: `discard_pending` goes to the recorder, which tries
  again, and is answered `rejected` with a sentence that says to restart the backend when the encoder outlived
  the kill once more. A discard that is the first to find the encoder outliving its kill is answered
  `rejected` with the row's own sentence, which says to discard again. `recover_pending`, `start_episode` and `new_batch` are refused for it without being
  tried. After a restart the take is an earlier session's, and can be discarded. A take that fails to start is published as `last_result`
  (`interrupted`, "The take failed to start; see the backend log.") and listed with Discard.
- `recover_pending` and `discard_pending` take `{batch_id, episode_id}`, the current batch and the take's id from
  `pending_takes`. "ok" means the recording service ran the step; what became of the take is `last_result`, which
  can again be `interrupted`. Both are refused while a take is being recorded or another recording command runs.
  A take of an earlier session is resolved by reopening its session for that one step; when its frozen source
  declarations or calibration files no longer match, the command is refused and the take is left on disk.
  Before reopening an earlier session the backend looks at it once more, so such a command can take a few
  seconds longer or be refused because another recorder holds the session. Removing a take's media happens only
  in the recording service.
- Every reason a recording command is refused with is a sentence written for the operator: fixed text, with no
  directory, no recorder state name and nothing a lower layer raised, which stays in the backend log. A full
  recordings disk, a used-up quota and a read-only or unwritable recordings folder each have a sentence of their
  own, given only for a failure on a file under the recording output; a failure elsewhere on the machine, or
  one that names no file and did not come from one of the recorder's own writers, keeps the general sentence.
  A take that is held before anything is opened is refused in the sentence it was held with
  (`recording_session.TakeHeld`): the readiness reason, which is `not_ready_reason`, or what the operator's gate
  said (the gloves': see [Gloves](#gloves)). The coordinator asks readiness itself, after it has been told whose
  take it is, so a restart of capture that this take set off is the reason given. The same refusal reaches a
  calibration tool's take through `refusal_sentence`. Any other refusal of the coordinator is worded by its
  kind, as before.
- Shutting the backend down while a take is being recorded discards that take; the capture checks are not
  asked.
- `start_episode` is refused while the quarantine folder of the recording output is a link, a file or on another
  disk, before anything is recorded, with a sentence that says which.
- A take marked bad, flagged or quarantined, is not submitted for time alignment. What became of every other
  kept take's alignment is in `last_result.alignment`; see [Time alignment](#time-alignment).
- No command releases or deletes a quarantined take.

### Station time

Nobody marks a station active or blocked. Every two seconds the backend asks whether the station in use is
recording, ready to record, or down (a take would be refused for a station, device or capture reason) and logs the
day as segments ([`station_uptime.py`](egocap_web/station_uptime.py)).

- **Active and down time are counted between the first and last take of the day**, so a station left powered on
  outside working hours adds to neither. Each down period inside that window is a blocker, kept with the reason it
  began with. A missing task or operator name is not downtime. An interrupted take waiting to be recovered or
  discarded is: nothing records until it is resolved.
- A new state must hold for a few seconds before it is logged, so a device that flickers is not a blocker; the
  start and end of a take are logged at once.
- Time nothing was sampled for more than a minute and a half (the backend was not running, or its host was
  suspended) is logged as down. The log uses wall-clock time, so a forward clock step of more than that is
  logged the same way. A day that crosses midnight is split there, and a take in progress at midnight brings
  the old day's daily log up to it. A backend that stopped with the day still open and starts again on a later
  day finishes that day first: its open segment ends where it was last seen, the rest of it is down, and its
  daily log is brought up to its midnight.
- A daily log or a midnight split that could not be written is made good at the next save of the timeline, so
  one failed write does not leave a day's log behind or lose a take that crossed midnight.
- A station's day holds a bounded number of segments. Past that its state is no longer logged and it reports
  `down` with the reason that the day's log is full.
- Files, all under `station_status/` in the recording output, written atomically and never uploaded:
  `<date>_timeline.json` (the segments and the day's notes, written once the day has a take or notes),
  `<station>_<date>_activity.json` (the daily log: active and down time, blockers, recorded time; rewritten after
  each take) and `<station>_<date>_report.json` (the saved end-of-day report).

### Start-of-day flow

The flow is station, devices, record, wrap-up ([`setup_service.py`](egocap_web/setup_service.py),
[`setup_checks.py`](egocap_web/setup_checks.py)). With a station in use it gates recording; with none it only advises, but for a calibration file
that names another camera than the one the camera setup gives its role (below).

- **The checklist is live.** There is nothing to run: a background duty judges it every second, and
  `GET /api/setup` judges it afresh. It reads the calibration directory and the recording disk, so it is judged in
  a worker thread, one evaluation at a time; a slow mount cannot stall the event loop that carries capture frames.
- **What holds a take** is a failed item. An item fails for what recording readiness itself refuses, for a full
  disk, and for a tracking device the station requires: the capture session not running, no recent tracking
  sample, a station camera that is not offered, delivers no recent frame or, for a LiveKit camera, cannot be
  recorded, less than 10 GB free on the disk holding the recording output, and a required headset, controller or
  glove that is not connected.
- **A station can require its tracking devices.** `required_devices` of a station lists any of `headset`,
  `controller_left`, `controller_right`, `glove_left` and `glove_right` (the Station tab's *Required tracking
  devices*; `GET /api/stations` lists them as `tracking_devices`). A required device must be delivering its
  data when Record is pressed, and the capture session's own reason for a device's state decides it
  (`DeviceFact.reason`, `DeviceFact.delivers`). It meets its requirement while connected, or while degraded for
  a reason under which it still streams, which today is one: a glove whose calibration file was rejected
  (`CALIBRATION_FAILED`), whose row warns with the device's words. It fails, with `this station requires it`
  after the session's words, in every other state: degraded with no current data or a device error (a glove
  with no usable skeleton; a controller whose aim or grip pose has been lost for a second or more), a degraded
  reason nobody has read yet, unavailable, unknown, still starting, disconnected (a controller that is
  inactive is this), not reported at all (a glove whose plugin is not running has no entry: `not reported by
  the capture session; this station requires it`), and switched off in the capture configuration (`switched
  off in the capture configuration; this station requires it`). A reported device is recognised by its path,
  `/controller/<side>` or `/hand/<side>`, so any hand-tracking provider counts as the glove of that hand. A
  station that names none, and a registry file written before this key existed, require nothing.
- **A requirement fails closed.** The routes refuse a name they do not know, echoing at most five names of at
  most 40 characters each (`unknown tracking device(s): 'elbow'; a station can require ...`). The registry file
  is read leniently instead: a station whose `required_devices` holds a name this build does not know, written
  by a newer build or by hand, is kept with every other field, and that name stays a requirement that cannot be
  met. It is a failing row under the name as written (`not a tracking device this software knows; this station
  requires it`) and holds recording until the requirement is unticked in the Station tab. `GET /api/stations`
  gives each station `unreported_devices`: its requirements that the capture session here does not report now
  (empty while the capture session is not connected), which the Station tab shows as a warning.
  A stored requirement is written back exactly as the file held it until the requirement itself is edited
  from the Station tab, so an unrelated save changes nothing of it; one of more than 32 entries, or of more
  than 4096 characters, makes the registry unreadable.
- **A registry that cannot be read holds recording.** While the stored stations file is there and cannot be
  read (a field this build does not accept, a damaged file, a file the process may not open) no station is
  loaded, and recording is held with the sentence the Station tab shows (`Saved stations are unreadable. Adding
  a station replaces them`, or `Saved stations cannot be read. Check the registry file's permissions`) until a
  change from the Station tab succeeds; the Station step shows the same. A file that is absent is still "no
  stations", which holds nothing.
- **A device has one name in the checklist.** The checklist calls a device what the Station tab calls it
  (`Headset`, `Left controller`, `Right controller`, `Left glove`, `Right glove`) whether or not the station
  requires it, so a row does not change its name when its box is ticked. The capture session's own description
  of the device is sent beside it as the item's `reported_as` and shown under the name; it is null where the two
  are one name and for every other item. A device no station can require keeps the session's description as
  its name.
- **A calibration take is held only by the devices its tool uses.** The head-camera tool's take uses the headset
  and the controllers, the glove tool's all five (`calibration_service.TOOL_DEVICES`); a required device the
  tool does not use never holds that take, as the calibration item never does. The gloves' calibration goes by
  the same list: a tool's take says which devices it records with (`start_episode(..., devices=...)`), and one
  that records with no glove is neither refused for an operator without a pair nor a reason to restart capture
  (see [Gloves](#gloves)). Being exempt from the capture
  checks is a separate matter and changes nothing here: a tool's take is still held by its own devices, by a
  station problem and by the recorder's readiness, in the same sentences as Record, and the device and
  checks exemptions end with that take.
- **Where a hold is said.** What station setup holds a take for (a required device, a stations file that
  cannot be read) is the reason the recording snapshot gives beside Record (`not_ready_reason`), the reason a
  refused `start_episode` command carries and the `detail` of a tool's refused take: one sentence, composed here.
- **A LiveKit camera passes only while its frames are seen arriving.** The backend is in the room only during a
  take or a live check of the head calibration, so it goes by what an operator's page reports of its preview (`POST /api/setup/livekit-preview`,
  [`livekit_sightings.py`](egocap_web/livekit_sightings.py)): frames arriving pass; no frames, an unpublished
  track, a page that cannot join the room and no report at all each warn with what to check. None of these holds
  a take: the recorder joins the room itself when the take starts and refuses it then.
- **What only warns** (`warn`) is shown with its reason and never holds a take; the Devices step stays done and
  names it. A camera, or a tracking device the station does not require, that reports another state than connected
  warns: readiness judges the data that arrives, not the state a device reports, and a station may leave a
  controller or a glove unused.
- **Calibration files are optional unless the deployment requires them.** The files of the roles in use are
  looked for under `EGOCAP_CALIBRATION_DIR` (head intrinsics and extrinsics, each wrist's intrinsics, and the
  wrist offsets once a wrist is assigned); calibration is skipped for a mock session. A missing or unreadable
  file warns, and so does a head-camera position (`head_camera_extrinsics.json`) that states another pose
  source than this project's tracking. With the operator setting `require_calibration` on, the same item
  fails and holds recording. A head-camera position that states no pose source, made before files carried
  that stamp or by another tool, warns in both positions of the setting and never holds a take; the warning
  says to calibrate again. A required file that fails holds every take except
  a calibration take started from the calibration tools: that take is what produces the files, so this one item
  never holds it (every other item still does). One finding fails the item whether or not the setting is on,
  because a take recorded then would carry a calibration of a camera its video was not made with: a file that
  is another camera's than the one now in its role. One finding only warns whether or not the setting is on:
  a file of an assigned role that names no camera (`<file> names no camera; confirm on Settings, Station that
  it is the lens of the camera in this role, or calibrate that camera's lens`; see [Stations](#stations)),
  with one camera assigned or several. It never holds a take: files made before files named their camera
  keep a station recording, and the Devices step says `...; recording is not blocked`. **With no station in use**
  the first finding holds a take where the camera setup assigns a camera: the item then fails with the same
  sentences, read from the camera setup's roles, and `blocked_reason` is `Camera calibration: <sentences>`,
  while `enforced` stays false, since nothing else of the checklist holds a take there; the second warns
  there too. A missing file is not asked about, a camera setup that assigns no camera is not asked about at
  all (the item is skipped: `no station in use`), and a calibration take is not held, as with a station in
  use. A camera setup of one camera is held by that finding alone: it waits for no look at the files (the
  `the station checks are being evaluated` hold below is for several cameras) and for nothing else of the
  checklist, and what the last look at its roles found holds until a later look finds otherwise. The files
  are read by the
  checklist's own evaluation, in its worker thread every second and at each `GET /api/setup`; the gate answers
  from that reading, and until the first one after a start or a change of the camera setup a take is held with
  `the station checks are being evaluated` where the camera setup assigns several cameras. The item reads the
  calibration directory,
  while a session holds the copies it was opened with; an install from the calibration tools therefore ends the batch (see
  `/api/calibration/camera/install` above), so the takes after it are in a session that holds what was installed.
- **The operator's glove calibration** is an item of its own, `glove_calibration`, at a station with gloves:
  passed when the pair of the operator in use is loaded, and by the same setting a warning or a failure when that
  operator has no pair, a file was refused, or the pair waits for a take to end (see [Gloves](#gloves)). The
  checklist is read without a token, so the item names no operator and no file: `the operator's glove calibration
  is loaded`, and in place of a sentence that names either `the operator in use has no glove calibration that can
  be used; Glove calibration under Settings, Devices says why`. Until a take that names an operator is asked for
  in a run there is no operator in use, whatever name a page shows, since the backend hears the name only with a
  take; the item then says that no such take has been asked for yet and that Record loads the calibration.
  A request that carries `X-Control-Token` gets the
  detail in full (`for Alex: Alex_left.mcal and Alex_right.mcal`, or the sentence that says why). The item holds
  no take through the checklist's last result (`setup_checks.HELD_AT_THE_TAKE`): where calibration is required
  the take itself is refused, by the gate that is asked as the take is admitted, for the take's own operator, a
  calibration take included. That gate holds a take for the gloves with or without a station in use, where the
  checklist, and so the cameras' files, only advises with none. A station without gloves has no such item.
- **Skipped, never failed:** a role the station leaves unassigned, and any check that does not apply.
- **Record follows the day, not the batch.** The step is done once the station in use has a take in today's
  timeline, so it stays done after a new batch or a restart and starts over at midnight; the current batch's
  saved count is only a detail.
- **The gate** decides whether a take is admitted and the readiness that is published. It never interrupts a take:
  a setup fact changing mid-take does not stop it, unlike a capture source going stale. It is asked on the event
  loop, during a take too, and answers from the last evaluation in memory. Until the station in use has been
  judged (at startup, just after it changed, or when the last result is more than ten seconds old because an
  evaluation is stuck) a take is held with `the station checks are being evaluated`. A checklist that cannot be
  evaluated holds the take and is logged; it never raises into a viewer's connection.

### Gloves

At a station with gloves (`EGOCAP_CAPTURE_PLUGINS` names `manus`) the capture session is started with the glove
calibration files of the operator in use ([`glove_service.py`](egocap_web/glove_service.py),
[`glove_pairs.py`](egocap_web/glove_pairs.py); the operator's guide is
[`../CALIBRATION_TOOLS.md`](../CALIBRATION_TOOLS.md#glove-calibration)).

- **The pair is chosen by name.** An operator's files are `<operator>_left.mcal` and `<operator>_right.mcal`, where
  `<operator>` is the name as takes carry it, written with the characters CaptureServer's file-name rule admits
  (`glove_pairs.encode_operator`): a letter from A to Z, a digit and `_` as they are, any other character as `.`,
  its Unicode number in lower-case hexadecimal, and `-`, and `0-` in front of a result that would not begin with a
  letter or a digit. `José` has `Jos.e9-_left.mcal` and `Jos.e9-_right.mcal`. No two names share files (the
  tests read every name back from its file name). `glove_pairs.pair_for` is the one place a name becomes file names, and
  the one place a spelling is chosen: a pair spelled `<operator>Left.mcal` and `<operator>Right.mcal` is read as
  well, for a name that needs no encoding, when CaptureServer offers neither of the two names above and the
  folder holds neither. The names above win whenever either of them is there, the two spellings are never
  mixed, and the other spelling is never written: a calibration is saved under the names above. `pair_for`
  composes the name first (Unicode NFC), so a name typed with an accent as one character, or as a letter and a
  combining mark, is one operator for the files; the name on the takes stays as it was typed. A name whose encoding is longer than 122 characters has no files and is refused in
  words that state the limit: `the operator name "…" is too long to name glove calibration files: a name can have
  up to 122 letters from A to Z, digits and "_", or about 24 letters of an alphabet such as Greek or Cyrillic, or
  about 20 characters of Chinese, Japanese or Korean script; shorten the name`. Names that differ only in capital
  and small letters are different operators; on a disk that does not tell the two apart the second such operator
  is refused in a sentence, and nothing of the first operator's is touched. The backend asks CaptureServer's
  device query which files it lists and passes the two names in the Begin.
- **`EGOCAP_GLOVE_CALIBRATION_DIR`** is the folder CaptureServer was started with (`--manus-calibration-dir`). The
  backend needs it to save a calibration made from the page under the operator's names and to copy the pair into
  sessions; it has no default. `tools/start_system.py` gives both programs one folder. Work in the folder runs on
  a thread of its own, one piece at a time, and every wait for it is bounded: a folder that hangs holds nothing
  up, is sent nothing more until it has answered, and does not hold the process's exit at shutdown.
- **The operator in use** is the one whose take was last asked for, and at startup the operator the station file
  names. `RecordingSessionCoordinator.start_episode` first awaits `before_take`, for the page's takes and the
  calibration tools' alike: for a take that records with the gloves the take's operator's pair is looked up,
  that operator becomes the one in use, and capture is restarted when their pair is not the one loaded. `before_take` is bounded and never raises. It
  reads `require_calibration` as the take is asked for, waits `_TAKE_WAIT_SECONDS` (1.5 s) at most for that
  setting and for the look, gives the folder `_FOLDER_SECONDS` (5 s) to show the loaded files and the recorder
  `_BATCH_SECONDS` (5 s) to end the batch, and logs what goes wrong.
  A look that takes longer goes on by itself and answers that operator's next take, for `_LOOK_SERVES_SECONDS`
  (30 s). `operator_gate`, asked from memory as the take is admitted, then says what holds the take, if
  anything; a batch that was not ended in time is held with `start a new batch first: this one was opened with
  another glove calibration`. Nothing else changes the operator in use: `POST /api/gloves/operator` only has a
  pair looked up and shown. What `before_take` set off and what the gate says reach the page as they are
  written: the coordinator refuses with `TakeHeld`, which the command handler and the calibration tools pass on
  where every other refusal of the recorder is replaced by the sentence for its kind.
- **A take that records with no glove** is the headset tool's: both hooks are handed the tracking devices a
  take records with (`calibration_service.TOOL_DEVICES`; none named means all, as for every take from the
  page), and `stations.GLOVE_DEVICES` says which of them are gloves. For such a take `before_take` changes
  nothing: no pair is looked up, the operator in use stays, capture is not restarted. The gate does not ask
  whose take it is, so an operator without a pair is not refused where calibration is required. It holds the
  take only for the session it would be recorded into (`GloveService._session_gate`): while a change of pair is
  under way, while capture has yet to load files that changed in the folder, against an open session that
  copied another pair (`start a new batch first: ...`), and, where calibration is required and a pair is
  loaded, until a new session can copy it. The take is recorded with the pair that is loaded, and the open
  session's copy is not touched. The Controller–glove offset tool records with the gloves: its take is gated
  like a take from the page, exempt from the capture checks or not.
- **Capture is restarted for the gloves in three cases**, never under a take: when a take is asked for by an
  operator whose pair is not the one loaded (that take is refused while the restart lasts, and Record is pressed
  again; a take for which nothing has to change is admitted at once), when the pair of the operator in use is
  found changed, by a look or by the files in the folder changing (between takes: while a take is recorded, a
  recording command runs or an interrupted take waits, the change waits and a background duty carries it out
  afterwards), and around a guided calibration. [`capture_status.py`](egocap_web/capture_status.py) ends the
  attempt and starts the next with the files chosen; the attempt's end is not published as a stopped capture,
  and what is shown meanwhile is the backend's own sentence, which names nobody (`capture is restarting to load
  the operator's glove calibration`, `capture is restarting without glove calibration files, as the operator has
  none`).
- **One change of pair at a time.** A take asked for by an operator who is not the one in use changes nothing
  and is refused while capture is away for a change the backend made (with the monitor's note, the sentence the
  status line shows), and until capture has run for `_SETTLED_SECONDS` (3 s) since the backend restarted it or
  brought it back (`capture has only just come back; record again in a moment`). Neither applies while there is
  no operator in use, when there is nobody to take capture from. Where calibration is required, an operator
  without a usable pair is refused with the sentence that says why before anything is changed: capture is not
  restarted, the batch is not ended, and that operator does not become the one in use.
- **The hold lapses.** While no session runs, a change holds other operators' takes back for `_HOLD_SECONDS`
  (30 s): from when it was asked for, and for capture that had settled and went away by itself from when that
  was first seen. After that another operator's take may change the pair, so a pair capture cannot start with
  does not leave the station without capture. The operator whose pair it was is told so by no sentence of its
  own; a later take of that operator loads the pair again. A session that runs has its `_SETTLED_SECONDS`
  whenever it came.
- **Turns.** The operator whose take was refused first because capture was restarting or settling is served
  first once capture has settled, for `_TURN_SECONDS` (5 s) from when capture is seen free for a change. Takes
  of other operators who are not the one in use are refused meanwhile with `a take that was asked for before
  this one is served first; record again in a moment`. The turn ends when its operator's take is answered or
  the time runs out; the operator in use is held by no turn. One name is remembered, so with three operators
  the third can lose a round, and there is no fixed bound on a wait among operators. Measured in a free-for-all
  of three operators against CaptureServer with mock acquisition, its sessions taking 1.2 s to start and 1.0 s
  to stop, each operator pausing 1.5 s between their own takes, in two runs of 300 s: 101 of 101 and 104 of 104
  takes kept, 53 capture sessions each, and a longest wait from a first refused press to admission of 19.7 s
  and 14.2 s (median about 8 s). An operator who records back to back without a pause still keeps capture.
- **Capture the backend asked for is asked for again** until CaptureServer accepts it, and again when the
  session it was given ends by itself, with the reason added (`...; the capture server cannot be reached; trying
  again`). The wait before each try doubles from 0.25 s up to 5 s, and starts from the first again only after a
  session has run for 30 s (`_STEADY_RUN_S`): capture that comes to run and then fails, again and again, comes to
  be asked for every 5 s. The log says it once when capture stops holding, once more for each other reason that
  comes up (four reasons at most), and once when a session has held for 30 s. Once the session of a restart or a
  hand-back has come to run, that change is done; capture lost afterwards is shown as `capture ended and is being
  asked for again; <reason>; trying again`, not as the restart. **The first capture attempt of a backend run is
  not asked for again** when it fails or its session ends: the page stays on that ended state until the backend
  is started again, or until a change of pair or a guided calibration asks for capture. Every later attempt is
  asked for again. Once shutdown has begun nothing is asked for again (`CaptureStatusMonitor.wind_down`); where a
  restart had ended the session by then, the status reads `the backend is shutting down, so capture is not
  started again`.
- **"Could not find out" is not "has no pair".** The backend waits 12 s for CaptureServer's list, longer than the
  10 s CaptureServer allows itself; a take waits 1.5 s of that at most. When CaptureServer does not answer in
  time or cannot list its folder, it is asked again. With files loaded, they are kept, the state says so in
  `note`, the operator in use goes on, and a take of another operator is refused: `the capture server could not
  say whether Sam has glove calibration files (…), so capture was left as it is; record again in a moment`, where
  the reason is CaptureServer's own, `it did not answer in time`, `it has not answered yet` (the take did not
  wait for the answer) or `the look failed; see the backend log`. With nothing loaded there is nobody's
  calibration to protect: the take's operator becomes the one in use, nothing restarts, and where calibration is
  required the gate refuses with the sentence that says what is not known.
- **Files changed in the folder by hand** are told by their bytes. Each loaded file's size, its time of last
  change and a hash of its bytes (SHA-256 of its first `_HASHED_BYTES`, 8 MiB) are kept from the look made
  before capture is started with it; the folder is looked at again by the background duty, about once a second,
  and as a take of the operator in use is asked for. A file whose size or time differ is read again, and capture
  restarts, between takes and with the batch ended, only if the bytes differ (a file gone is a difference). A
  touched file, or a folder with coarse or shifting times, costs no restart and no batch. For a change, `note`,
  the status line and a take asked for meanwhile say `the glove calibration files in the folder changed since
  capture loaded them; capture restarts between takes to load them as they are now`. A loaded file that went and
  was put back by hand is loaded again when the page has the files looked for (`POST /api/gloves/operator`).
- **Record reads the calibration folder**, so its latency is the folder's, five seconds at most
  (`_FOLDER_SECONDS`). When the look before a take of the operator in use gets no answer in that time, the
  session is given neither file, and where calibration is required the take is held with `the glove calibration
  files are still being checked for the takes' copy; record again in a moment`.
- **A refusal is a sentence.** No pair, one file, a file CaptureServer does not list, a Begin CaptureServer refuses
  (capture then starts without the files), a hand the glove plugin reports with a failed calibration, and files a
  session cannot copy each have one, shown by `GET /api/gloves` and, to a request with the token, by the checklist
  item. Where calibration is required the gate refuses the take with it. For a Begin refused while CaptureServer
  cannot list its folder (one of more than 2000 files, for one) the sentence gives that reason, and its remedy is
  the folder, not another calibration: `the capture server refused the glove calibration files for Alex when
  capture started, since it cannot list the glove calibration files (…), so capture runs without them; whoever
  looks after the station checks that folder`. A reason quoted from CaptureServer is one bounded line that names
  no path ([`reasons.py`](egocap_web/reasons.py)).
- **Nothing that is read without a token names an operator or a file**: not the checklist, not
  `GET /api/capture-status`, not the snapshots of `WS /api/session`. A viewer is told whether each glove has a
  calibration file loaded and never the file's name, and a file's name in words passed on from CaptureServer
  reads `(a glove calibration file)` (`preview_protocol.without_file_names`).
- **Each session keeps a copy** as `glove_calibration_left.mcal` and `glove_calibration_right.mcal`, required where
  calibration is required. A session is given both files or neither: with a file gone, or a folder that cannot
  be read, has not answered since the pair was chosen or did not answer the look before the take, it records
  both as absent. The names do not change with
  the operator, since the recorder counts a session's calibration file names as part of its configuration. A
  change of pair ends the open batch. The two names are part of every session's configuration at a station that
  runs the glove plugin: resolve pending (interrupted) takes before such a station is upgraded to a version that
  keeps these copies, and before the glove plugin is switched on or off. A take left pending across that change
  cannot be finished until the station is set up as it was (its row says so); it can still be discarded.
  The copy is taken once, when a session opens (`GloveService.session_assets`, which is how the service knows
  which pair the open session holds). The configuration that looks at what earlier sessions left, and reopens
  one to recover or discard a take, names the two files and takes no copy (`GloveService.archive_names`): it
  is built every few seconds, during a take too, and it requires neither file, so a session that was given no
  pair, or another operator's, is reopened by its own record whatever is required today.
  The copy stays with its session. A take that is discarded takes nothing of it; a take set apart has both
  files copied into the session's quarantine folder, or neither (a copy that fails takes back what it had
  placed, the take waits, and finishing it copies again); and a correction of the session's labels from the
  end-of-day report neither touches the pair nor is held by it.
- **The guided calibration** gives the capture session up (CaptureServer runs one or the other), runs
  CaptureServer's calibration on a connection of its own, and brings capture back on every path. A completed
  calibration's two files are put in place by `glove_pairs.save`, which takes only a result that names the two
  files of one calibration attempt (`cal-`, twelve hexadecimal digits, then `_left.mcal` and `_right.mcal`) and
  refuses anything else (`the calibration finished, but the capture server named files that are not a calibration
  attempt's, so they were not saved; nothing was changed; calibrate the gloves again`). The new files are copied
  beside their names, the right file there was is moved aside, the new left file is placed, then the new right
  file, so every state between has one file at most, which every reader of CaptureServer's list refuses. A
  failure puts the pair back, and a save cut short by the process dying is put back by the next save. The save's
  working files are created as files that must not exist yet, never through a link. The attempt's two files are
  removed once the pair is in place, so calibrations leave no extra files, and a save removes only an attempt's
  files. "Saved" is said only once the pair was looked for again and found there to load. A calibration
  CaptureServer ended by itself is worded apart from one the operator cancelled and from one whose page went
  away: the protocol's last message does not say who cancelled, and the backend knows whether it asked.
- **The uptime log** does not count capture that is away for a glove calibration, or while another operator's
  pair is loaded, as the station being down: such time is `ready`, for `_PAUSE_SECONDS` (10 minutes) at most and
  for `_BACK_GRACE_SECONDS` (5 s) after capture is back, once for each start the backend asked for. A
  calibration left waiting longer, and capture that keeps failing to come back or to last, are `down`, with the
  reason. During such a pause the station's own problems, the disk, the camera calibration files and a checklist
  that could not be evaluated are still logged; a camera, the tracking or the headset cannot be seen while
  capture is given up (`_FOLLOWS_CAPTURE` in [`app.py`](egocap_web/app.py)) and are logged once capture is back.
  The rows of the tracking devices are left out the same way, also the ones a station requires: a required
  glove that has not reported in the moment after capture came back is not logged against the station, though
  Record is held for it in the device's own sentence.
- **What is said while the backend keeps capture from running** is one sentence, the capture monitor's
  (`doing`): the capture status carries it, the readiness check gives it (`_held_while_capture_changes`), and
  the checklist's capture item shows it in place of every device and camera row, so at a station in use Record
  is held with `Capture session: ` and that sentence. A tracking device the station requires is not said to be
  missing meanwhile; once capture is back its own row says how it stands. The live check of the head-camera
  calibration is refused with the same sentence, and one that runs when capture is taken away ends (`the check
  ended because capture was restarted: start it again once capture is back`): it does not carry what it gathered
  into another capture session, and does not stay in the video room meanwhile.

Not yet verified on hardware. Nothing here was run with real gloves, a real headset or real cameras: the tests
use CaptureServer's mock acquisition and its scripted stand-in for the glove maker's calibration program, which
names its own steps and writes made-up bytes. What that leaves unknown:

- whether a guided calibration completes with real gloves, and what the glove software's steps are;
- whether the glove plugin loads the two files capture is started with;
- whether a glove refuses a file made for another glove by reporting that hand's calibration as failed, which the
  tests produce by writing that report;
- what it costs a real station that the capture session is ended and another started: when a take is asked for
  by an operator whose pair is not the one loaded, when the pair of the operator in use is found changed (by a
  look, or by the files in the folder changing), around a guided calibration, and when a session the backend
  itself asked for is asked for again;
- how long a restart takes on a real station, and whether the headset joins the next capture session by itself.
  The first Record of an operator with another pair is refused while capture restarts, and the batch ends. Every
  number here was taken with the mock: a restart of about 10 ms, or sessions slowed to 1.2 s to start and 1.0 s
  to stop, as in the measurement of three operators above;
- how long an operator waits among others: there is no fixed bound on that wait, and what was measured is not a
  limit;
- a pair capture cannot start with: while a change of pair is retried nobody else can change the pair for the
  first thirty seconds, which was produced with a stand-in for a capture stack that fails on one operator's
  files;
- a slow folder: Record reads the calibration folder, so its latency is the folder's, five seconds at most,
  which was only stood in for;
- whether capture comes back on hardware that does not come up again at once: a restart or a hand-back is asked
  for again, which was only ever produced with the mock's faults;
- a capture stack that fails after more than thirty seconds of running: it is restarted at once each time;
- what a station does whose first capture attempt of a backend run ends: capture comes back by itself only
  after the backend itself has asked for it once, never for the first attempt of a backend run;
- the thresholds: three seconds to settle, thirty for a change to hold others back, thirty steady, ten minutes
  of uptime allowance, five for a batch to end, a second and a half for a look, five for the turn. None was
  chosen against a real station's restart time;
- files changed by hand in a real station's folder: they are noticed at the next look (about a second, and as a
  take of the operator in use is asked for) by their bytes, read again when size or time of last change differ,
  tried on a local disk and with stand-ins for coarse and shifting times only, and only a guided calibration
  replaces the pair capture runs with at no further restart;
- operators' real names: up to 122 letters from A to Z, digits and `_`, about 24 letters of an alphabet such as
  Greek or Cyrillic, or about 20 characters of Chinese, Japanese or Korean script name files, and that the glove
  software takes a file named by this rule was not seen;
- what the glove maker's calibration program leaves of an attempt that was cancelled after the left glove: the
  stand-in leaves nothing, the real program may leave a file, which the backend cannot name and does not remove
  (CaptureServer refuses to list more than 2000 files, and says so);
- what the gloves use when capture restarts without files after it ran with an operator's.

### End-of-day report

[`egocap.analytics.day_report`](../recording/egocap/analytics/day_report.py) reads each session's manifests, so every
take is counted with what became of it:

| Disposition | Meaning |
| --- | --- |
| kept | Finalized, and capture quality did not mark it bad. |
| flagged | Finalized and kept with its session, but capture quality marked its data bad. |
| quarantined | Marked bad the same way, on a station with quarantine on: finalized under `_quarantine/<session>/`. |
| rejected | Failed its check. `media_removed` tells the two kinds apart: true for a camera failure, whose media is gone; false for an integrity failure, whose data is still in its pending folder. |
| discarded | The operator discarded it. A take discarded after an integrity rejection keeps its integrity reasons, with `media_removed` true. |
| pending | Interrupted before it finished; it waits to be recovered or discarded. |
| recording | The take being written right now. |

Each take's `reasons` are the findings that decided what became of it, worded by
[`take_outcome.py`](egocap_web/take_outcome.py) exactly as after the take, and `warnings` the findings that never
decide. For a pending take the reasons are the recorder's notes. The buttons of a pending row come from the
recording snapshot's `pending_takes`, not from the report. The daily log's recorded time still counts kept,
unflagged takes only.

A take belongs to the day in its finalized episode's `recorded_at`, else the day its manifest was last checkpointed.
A session whose name says it was opened on a later day than the report's is passed over without being read; one
opened on that day or earlier, or with no date in its name, is always read, since it may hold the day's takes.
A manifest that cannot be read, or that holds values of the wrong shape, is reported with its session, never dropped;
the line names the record's file, never a directory, and carries nothing the parser or the system said: one
that cannot be opened reads `episode_3.json: the file cannot be read`. A session whose files cannot be read
at all (the read fails with an operating-system error) is passed over without a line, like an entry that is not
a session, unless only its records cannot be listed. A record found in a session folder it was
not written for is such a line too, not a take, so a copied session does not count its takes twice. A sidecar
that cannot be listed is one line of its own (`the take records cannot be listed`), never an empty session.
A session's `notes` hold what is no uncounted record: a sentence when the takes of one folder carry more than one
studio, which is what a studio correction stopped part-way leaves.

A correction ([`day_report_routes.py`](egocap_web/day_report_routes.py)) accepts only a recorded session inside the
recording output: a recording-service session directly under it, or a studio's group one level below that carries
the recording service's route stamp. The path is resolved first, so a traversal, an absolute path or a link out is
refused, as is a time-aligned copy that leads out. A time-aligned copy or a single episode is never a target of its
own: the copy is corrected with its session. A value the filesystem cannot look up is refused like any other
directory that is not a session, and a range covers at most 10,000 takes.
It is refused while a take is being written and for the session still open for recording, including that session's
routed groups; an interrupted take holds only its own session. It is also refused, to be tried again, while a take
of that session is being time-aligned, since the copy being built already has the old label, and while another
correction of that session is being written. One lock per session ([`session_locks.py`](egocap_web/session_locks.py))
is held by the correction across every file it writes and by the aligner across a whole alignment, so an episode
waiting to be aligned does not start in the middle of a correction. The lock is keyed by the directory itself
(device and inode), so two spellings of one directory, as another letter case is on a disk that folds case, are
one lock; a time-aligned copy is refused as a target however its name is cased.

**The recorder's own lock, and its rule for an open session.** A recorder owns a session by a lock on a file in
the session's sidecar (`egocap.recording.episode_layout.SessionLock`) and, for a reader the lock does not reach,
by the beat it writes into that file once a second; this backend's snapshot knows only its own recorder. A
correction therefore asks the recording coordinator to hold the session closed
(`RecordingSessionCoordinator.hold_closed_session`, which is `OutputScan.held_closed`), from before its checks to
its last write. That is the one rule by which a take left behind is listed and resolved: the session's beat
unchanged between two looks a watch time (2.5 s) apart, then its lock, taken without waiting. A session a recorder
has by either sign answers `this session is open in a recorder; end its batch there before correcting it`. The
first correction of a session the coordinator has not looked at waits for the second look; one the coordinator
closed itself (New batch, or a take resolved from the page) waits for nothing. No recorder can open the session
while a correction writes.

The correction's hold is not a recorder's (`episode_layout.SessionHold`): it has no beat and writes nothing to
the lock file, so the file keeps what its last recorder wrote. A correction, refused or made, is therefore never
taken for a recorder that has the session open: a take the session left behind stays listed, and Recover or
Discard is taken right after. A read of the output that meets the hold sees a lock that is taken, for exactly as
long as it is held. The lock is taken only where the lock file already exists, which is every session a recorder
opened; nothing is created for a session that is gone or that no recorder ever locked. For a routed group the
session held is the one its route stamp names. A lock file that is not a regular file with one name (a link, a
folder, a second name for a file elsewhere) is refused with `this session's lock is not an ordinary file, so its
labels are left as they are`: it is opened without following a link and judged by what was opened, and nothing
is taken through it.

**A take still to be filed.** A correction of either label is refused while the session holds a take that is not
settled and whose later filing depends on what is being corrected. Which takes are not settled is the recorder's
rule (`recording_service.takes_left_behind`), the one that lists a take under *Takes waiting for a decision*
with Recover and Discard, and the refusal names that card. That is a take whose manifest carries a studio and no
assignment yet (`an interrupted take of this session must be recovered or discarded first, under Takes waiting
for a decision: where it is filed depends on the labels it was recorded under`): the recording service files it
into the group of the studio and task its manifest froze, and refuses a group whose labels no longer say the
same (`egocap.recording.route.assign_output`), so a correction made first would leave it unrecoverable. And it
is a take that is to be filed in the folder being corrected (`an interrupted take of this session must be
recovered or discarded first, under Takes waiting for a decision: it is still to be filed in this group`): one
that already has its place in the routed group, or, for a session's quarantine folder, one the capture checks
marked for it or have not judged yet. Filed afterwards, it would land in the corrected folder under the labels
it was recorded with. An unsettled take recorded with routing off, which is how this backend records, is filed
by no label and holds no correction of its session. A take whose discard was started and did not finish is not
settled, and holds a correction until it is discarded again. A take the integrity check rejected is settled,
also while its data is still on disk: it is never filed, and holds no correction.

While a take record cannot be read, or the sidecar cannot be listed, both corrections are refused (`a take record
of this session cannot be read, so its labels are left as they are`): nothing shows that no take is waiting. A
session folder that holds a record written for another session was copied or renamed by hand; no command acts
on such a record, and neither does a correction (`a take record in this session's folder was written for another
session: the folder was copied or renamed by hand, so its labels are left as they are`). A record that is JSON
and no record, and a session name that cannot be encoded, are refused in sentences like any other.

A session's quarantine folder (`_quarantine/<session>`) carries the recording service's stamp, so it is accepted
as a target like a routed group, and a correction of the session itself does not reach it: a take set apart
keeps the labels of the folder it lies in, which is what the report shows for it. The page's forms offer the
places that hold kept or flagged takes only.

**A corrected group stops being a destination.** When a correction will leave a routed group's own studio, or
its own task, different from what it says now, the owning session's route to that group is dropped
(`egocap.recording.route.forget_group`) under the recorder's lock, before the first label is written. A take
recorded later into the reopened session then claims a fresh group instead of being refused the corrected one. A
take's own frozen assignment is not touched. A correction to the label the group already has, and one of some
takes of a group, leave the route; and a correction that fails with nothing left changed puts the route back as
it was. If the session's routes cannot be rewritten the correction is refused with nothing changed (`the
session's record of where its takes are filed cannot be rewritten, so its labels are left as they are`).

**What a correction writes.** Each metadata file is replaced whole by a file of the same mode, and the file and
its directory are synced, as the recorder does for the same files; `config.yaml` is written as the recorder
writes it, with text outside ASCII escaped, so a reader under any locale still reads it. Both task labels of a
take are kept in step, and the session's own task label changes only when every take was corrected. A
`config.yaml` that cannot be read or does not hold the session's settings refuses the correction before
anything is written (`config.yaml cannot be read, so nothing was changed`), and one that is there and was not
rewritten is a failure, never `config_updated: false` on a success. What a correction that was killed part-way
left behind (the temporary files of an unfinished replacement) is removed under both locks at the start of the
next, once it is older than a minute: a younger one may belong to a writer at work outside these locks. One
that cannot be removed is left, and the check that follows names the take whose folder cannot be written.
Nothing is ever moved.

**Both corrections are all or nothing.** Before the first write every file the correction will rewrite, of the
session and of the time-aligned copy, is read and checked to be rewritable, and the correction is refused
there with nothing changed and the take named (`episode_1 cannot be rewritten (its folder is read-only), so
nothing was changed`). If a later write still fails, what was written is put back byte for byte and the reply
says so (`the labels could not all be written; those already written were put back, so nothing was changed`).
What the reply says is read from the disk, not taken from which call raised: a label counts as written from the
moment its write begins, and "could not be put back" is said of a file that still differs from what was found
after the put-back, or that cannot be read. Only then does a failed correction leave a change, and the reply
names it: the sentence says which takes say the new studio, or carry the new task, now (`... and episode_0
could not be put back: it carries the new task now, and the rest what they said before`), and `left_changed`
lists them.

**A studio correction** (`POST /api/day-report/studio`) is held to every rule above and relabels the whole session
or routed group, never a range: `studio` on each finalized episode, on the root group when there is one, in
`config.yaml` (`meta.studio`) and on the time-aligned copy. The name is stored as one plain word in one Unicode
form, in the task library's spelling when the library knows the studio (`Living room` is stored as
`Living_room`); a name that is empty, hidden, relative or a folder's bookkeeping name (`unmatched`, `unknown`,
however cased or underscored) is refused. It never touches a take's manifest, which keeps the studio the take
was recorded under, and it never moves, renames or creates a directory: a routed group stays at
`<Studio>/<timestamp>` under the studio it was recorded in.

The studio's check and undo are `plan_session_studio` and the plan's `apply()` in
[`update_episode_task_description.py`](../recording/egocap/data_processing/update_episode_task_description.py);
the task correction, `update_episode_task_description()`, makes the same check over the same files and puts
back the same way.

Every reader of a session's studio in this repository takes it from the session's own metadata first
([`egocap.studio.session_studio`](../recording/egocap/studio/session_studio.py)): the day report's `studio` and
`count_daily_trajectories.count_trajectories` both show the corrected label, and fall back to the folder's name
only for a session that states none. What still shows the folder: `location` in the report, the session key of
`count_trajectories`, and the recordings browser, each of which names where the files are.

| Variable | Default | Meaning |
| --- | --- | --- |
| `EGOCAP_STATION_CONFIG` | unset (development default) | Path to the deployment station YAML described above. |
| `EGOCAP_QC_CONFIG` | the shipped `recording/egocap/config/data_check/data_check_config.yaml` | A site's own capture-check thresholds file. Read once at start, then the station file's `data_check` section is applied over it. A file that cannot be read, an unknown key, a wrong type or a value out of range holds every take (`quality-check configuration is invalid; see backend logs`); the preview keeps running. |
| `EGOCAP_CAPTURE_SERVER_URL` | `ws://127.0.0.1:8082` | Where to connect for tracking/camera data. |
| `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` | unset | The LiveKit server's key pair. The backend signs two viewer tokens with it (subscribe and data messages, no media publishing): viewer tokens for `GET /api/livekit-token`, and the recorder's own token. LiveKit recording will not start without both variables; see [`LIVEKIT_PREVIEW.md`](../LIVEKIT_PREVIEW.md). |
| `EGOCAP_CALIBRATION_DIR` | `<data root>/calibration` | The calibration directory: the station's calibration files, their history and ledger, the calibration tools' work files and the saved rectification plan. See [`../CALIBRATION_TOOLS.md`](../CALIBRATION_TOOLS.md#the-calibration-directory). |
| `EGOCAP_STREAMS_STATE` | unset (no stream facts) | The file in which the launcher (`tools/start_system.py`) says what each bridged camera is published as in this run, one entry for each bridged camera under the stream's name: the camera role the launcher took it for, the sizes the camera bridge receives and publishes, its divisor, and the rectification it applies, if any. Each corrected camera's role then gets its own corrected-camera and lens file in every session, and one `rectification.json` lists them all. Read once at startup, since the bridge takes its arguments only when it starts. Unset, as when the backend is started by hand, no camera's video is taken for corrected: sessions get no `rectification.json` and no lens solve is refused for a corrected camera. Set and unusable (the log says why), what the run does to each camera is unknown: no take is recorded and no lens is calibrated until the capture stack is started again. See [`../CALIBRATION_TOOLS.md`](../CALIBRATION_TOOLS.md#what-the-launcher-does-at-start). |
| `EGOCAP_TASK_FILES_DIR` | the shipped `data/taskfiles/` | Which task-catalog directory the task-file API serves. |
| `EGOCAP_RECORDINGS_ENABLED` | off | Turns on the recordings browser's routes, and with them the Rectification tool's take routes and its corrected copy, which are refused in one sentence while it is off. The launcher does not set it: a backend it starts has it only when the launcher's own environment does. |
| `EGOCAP_ALLOWED_ORIGINS` | none (same-origin only) | Comma-separated extra origins allowed to open `WS /api/session` — needed when the frontend is hosted separately or behind a reverse proxy. |
| `EGOCAP_TRUSTED_HOSTNAMES` | unset (dev default) | Comma-separated hostnames trusted for the same-origin fallback on `WS /api/session`. Leaving this unset derives the expected origin from the request's own `Host` header, which is fine for local development but not a safe default for a deployment reachable from an untrusted network. |
| `EGOCAP_VISER_ENABLED` and related `EGOCAP_VISER_*` | on | The embedded 3D tracking view; see [`frontend/README.md`](../frontend/README.md). |

### Time alignment

`auto_align.py` aligns each kept take in a child process, one at a time, and `alignment_state.py` says what
became of each from the folder of copies beside the take's group (`<group>_aligned`). The state is derived, not
stored: nothing but "the worker has this take in hand, or queued" lives in memory, so the answer is the same
after a restart.

| State | Read from | Tried again by itself |
| --- | --- | --- |
| `aligned` | `<group>_aligned/episode_<n>` is there. It is published by one rename, so one that is there is whole. | |
| `refused` | `<group>_aligned/.episode_<n>.refused`, written when the tool exits 1, holding what it said. | Never. |
| `failed` | `<group>_aligned/.episode_<n>.failed`: `{"kind", "attempts", "at"}`, written when an attempt ends any other way (`took_too_long`, `record_unreadable` for the tool's 2, `newer_software` for its 3, `stopped`, `not_started`). Removed when the take is aligned, refused or asked for again. | After `RETRY_FIRST_WAIT_SECONDS` (60 s), doubling to at most `RETRY_WAIT_CAP_SECONDS` (900 s), until `MAX_ATTEMPTS` (6) have failed. |
| `aligning`, `waiting` | The running worker: the take in hand, the takes queued. A kept take with timing evidence, no copy and no file of the two above is `waiting` too, and the scan at the next start takes it. | |
| `not_needed` | The take's record: marked bad (flagged or quarantined), or recorded in a practice batch (`practice`) or by a calibration tool (`capture_checks_exempt`), which is asked before any file beside the take is looked at. Or the take itself: no qualified timing evidence for the index camera and every source that took part (`alignment_state.timing_evidence`). `submit` at a take's verdict and the start-up scan both go by it, so such a take is never handed to the child, which would refuse it. The refusal file is read before the evidence: a take that an earlier version handed to the child and that was refused for this reason stays `refused`, and `align_again` hands it to the child, which refuses it again. The evidence is written into the take when it is recorded, so a tracking delay added to the station file later changes only takes recorded afterwards. Evidence that cannot be read is no evidence for the scan; at `submit` such a take still goes to the child, which files what it finds. | |

- **Where it is told.** `alignment: {"state", "word", "reason", "attempts", "next_try_at", "note", "again"}` on
  each take of `GET /api/day-report` and of the saved report (null for a take with no finished data), with
  `report.alignment: {"not_aligned", "note"}` counting the failed and refused takes of the day; and on
  `last_result` of the recording snapshot, for the last kept take. A station with no index camera sends none of
  them. `again` is true for a failed or a refused take: the two "Align again" applies to. `next_try_at` is
  only ever a time still to come: a failed take that is queued for another try, or whose wait is over, has
  none, and its `note` says it waits to be tried again.
- **Every sentence is fixed text.** A failure's reason is the sentence for its kind. A refusal's reason is what
  the tool said only when that is one line with no path in it; anything else, the interpreter's text for a
  child that broke included, is replaced by a sentence that points at the log.
- **Retries.** The worker looks every 15 s at the takes that failed in this run and queues each whose wait is
  over; when and how often is read from the take's record each time. A start of the backend tries every
  unaligned take once, as it always did, whatever its count. A failure of a kind in
  `alignment_state.NOT_RETRIED` (`record_unreadable`, `newer_software`) is never due: waiting mends neither,
  so it waits for a start or for "Align again". A failure whose record could not be written is
  not retried in that run.
- **Practice takes and calibration takes are not aligned.** `alignment_state.never_aligned` gives the sentence
  for a take whose record says `practice` (`PRACTICE`) or `capture_checks_exempt` (`CALIBRATION`, the flag a
  calibration tool's take carries and upload goes by), and `kept_for_alignment` is false for both. That one
  rule is what `submit`, the scan at a start, the search when the switch goes on and the retries go by: none
  queues such a take, so no child is started and no copy made. Its state is `not_needed` with that sentence
  and `again` false, whatever lies in the folder of copies: a copy, a `.refused` or a `.failed` an earlier
  version left reads the same and is neither retried nor removed. `POST /api/day-report/align` answers 409
  with the sentence. Such a take is in neither `not_aligned` nor `switched_off`, and the upload plan never
  lists it, so the Upload tab's sentences about takes without a copy do not count it. What was said to be
  not needed at a take's verdict stays on `last_result` through a flip of the switch.
- **The time limit.** `ALIGN_TIME_LIMIT_SECONDS` (600 s) plus `ALIGN_SECONDS_PER_RECORDED_SECOND` (2) for each
  recorded second of the take. A child still running then is sent the request to stop, killed 5 s later if it is
  still there, and waited for; the staging directory it left is removed, the take is filed `took_too_long`, and
  the next take is aligned.
- **The switch.** The operator setting `auto_align` (`GET`/`PUT /api/operator-settings`, the `PUT` with
  `X-Control-Token`; `auto_align_available` in the reply says whether this station aligns at all) is on by
  default and is written to the settings file only while it is off. It sits on top of the one switch there was:
  a station file with no `alignment_index` builds no aligner, and still does not. Off, the worker queues nothing
  by itself: `submit` at a take's stop, the scan at a start and the retry look all stand down. The take in hand
  is left to finish (its copy is published by one rename, so stopping it would gain nothing), and what is
  queued is dropped, except a take an operator asked for. Such a take is aligned whatever the switch says. A
  take nothing tried reads `switched_off`, a state of its own with `again` true; a failed take stays `failed`
  and says it is not tried while the switch is off. On again, the scan a start makes runs once and queues every
  take without a copy that nothing has tried, one at a time and in the order of the takes' numbers; a take
  with failed attempts is handed to the retries instead, so switching on tries none beyond its bound and none
  whose failure is never retried (a start still tries each once). A take asked for is noted by take
  (`_asked`), for the one attempt: asking marks a take already queued for a retry, and a later retry is the
  timer's and stands down while off. The worker reads the setting at each look (15 s) and is
  told at once by the route, so a hand edit of the file is taken up too. The day report's `alignment` gains
  `on`, `switched_off` (a count, apart from `not_aligned`) and `off_note`.
- **A station file with no tracking latency.** `station_config.tracking_without_latency` names the tracking
  sources a station that has an index camera records and sets no `alignment.tracking_latency_s` for
  (`pico_controller`, and `manus_glove` at a station with gloves); every data take of such a station is
  `not_needed` for want of timing evidence. While it names any: the checklist of `GET /api/setup` has the item
  `alignment_latency` ("Time alignment", `warn`, never a hold) while the operator setting `auto_align` is on;
  the backend logs one warning at its start; and the day report's `alignment` carries `latency_note`, a
  sentence, when takes of the day read `not_needed` for that reason (null otherwise).
- **Recording is not waited for.** An alignment runs under `nice -n 10` in its own process and has never stood
  aside for a take; a retry and "Align again" do not either. It is not one of the jobs that ask
  `take_holds_background_work`.
- **Raw data is only read.** Everything the aligner writes is in `<group>_aligned` or in a hidden staging
  directory beside it. Neither file above is uploaded: upload sends from a folder of copies only the copies
  and the files the aligner carries over.
- **Upload says it.** `unaligned_takes` and `unaligned_note` of `GET /api/upload` count the kept takes of the
  listed batches that have no copy and a `.refused` or `.failed` file, on a station with a folder for aligned
  copies. `unaligned_switched_off` counts, only while the switch is off, the kept takes with no copy and
  neither file, and `unaligned_note` then names the switch for them in a sentence of its own. What is sent
  does not change.

### Upload

Finished batches are uploaded to an S3-compatible remote storage by a worker thread of this process
(`upload_service.py`), for as long as the backend runs. [`../UPLOAD.md`](../UPLOAD.md) is the guide: what an
operator sees, the checklist for a new station, where the settings and the key live, and what has not been
verified against a real storage. What matters at this level:

- **No setting of this process configures it.** Where recordings go is a file in the login's configuration
  directory, the key is in the operating system's keychain, and both are entered on the page. There is no
  environment variable, command-line flag or station-file field for either, and a station file that holds a
  credential's name or an `upload` section that is not a plain yes or no holds recording until the field is
  removed.
- **A key or a storage setting is accepted from the station computer's own page only**, and so is switching
  "Upload automatically" on: a loopback peer, no header a proxy adds, a loopback `Host`, and a page that says it
  is open at that same host and port (`Origin`, which those three requests must carry). Behind a reverse proxy no
  request qualifies, so a key is entered by opening the page at the loopback address on the station. A forwarder
  on the station that hides the far device completely cannot be told apart: do not put one in front of the page.
- **Nothing of the storage is in an answer, a log line or an error.** The sentences an operator reads are in
  `upload_text.py`; the storage's and the client library's own text is never passed on.
- **The day's report says whether each take was uploaded** (`upload: {"state": "uploaded" | "waiting" | "never" |
  "mock" | "practice" | "held_back", "at", "word"}` on each take of `GET /api/day-report` and of the saved report, `word` being the text
  for the page's column), never where to. A task correction marks the corrected takes to be sent again.
- **A take recorded with mock capture is never uploaded.** Its record says so from the moment it starts
  (`synthetic_capture`), by the capture side's own report; a take whose record does not say is treated as a
  real take.
- **A take recorded in a practice batch is never uploaded.** Its record says so from the moment it starts
  (`practice`), by what the batch was started as. The status counts such takes (`practice_takes`, and the
  notice `practice`), a batch of them is listed with the state `practice`, and the day's report counts them
  apart: `practice: {"count", "seconds"}` in the totals and in each session, `practice: true` on each such
  take, and none of them in `by_disposition`, `episodes` or `seconds`.
- **A batch can be held back.** `POST /api/upload/hold` keeps a batch from every way of sending it until
  `release`. Each batch of the status says `held` and `can_hold`; the status counts held batches (`held_back`:
  batches and their takes not yet uploaded, and the notice `held_back`), the state is `held_back`, never
  `up_to_date`, when nothing else is left, and a take not yet uploaded of such a batch reads `held_back` in the
  day's report. The notice `holds_unreadable` says that the folder of the holds cannot be looked into, and
  `ended_sentence` of `end-of-day` also says when the open batch was left open because it is held back. A
  batch whose takes are at this destination while a file beside them was never sent there still owes that
  file, held or not: the state line then offers `upload_now` where nothing sends it by itself. See "Holding a batch back" in [`../UPLOAD.md`](../UPLOAD.md).
- **A recording is only read.** What was uploaded is kept in `.egocap/uploads/` under the recording output,
  and which batches are held back in `.egocap/held-batches/`, both outside every session.
- **Two things change for the whole process, not for upload alone.** Importing the storage client
  (`upload_client.py`) switches the `botocore` and `urllib3` loggers off and keeps them from passing anything
  on, for every user of those libraries in the backend: at their lower levels they quote addresses, request
  headers and the session token. And once a key is held, core files are switched off (the soft `RLIMIT_CORE`
  is set to zero, `upload_service._no_core_dumps`), so a crash of the recorder in this process leaves no core
  file either.

## Not yet verified on hardware

No headset, controller, glove, camera or LiveKit server was used for the following; each was run against the mock
capture server, scripted stand-ins or synthetic data:

- **Required tracking devices.** The device paths and types a real session reports (`/headset`,
  `/controller/<side>`, `/hand/<side>` of type `hand_tracker`) were read from the session manager's code. The mock
  reports `/head/headset` and type `hand`; both are covered by tests. The mock reports a device only as connected
  or unavailable: the degraded, starting, unknown and switched-off states were built in tests from the session's
  own status types and have never been seen from a device. Which reason a real glove or controller gives in
  each situation was read from the session's status monitor and the glove plugin's source, and driven through
  the real monitor with stand-in reports. Whether a glove whose calibration file was rejected really streams
  usable data is taken from the plugin's code. A controller that is set down holds a station that requires it
  once the session's own one-second delay has passed; how often that happens in real use is unknown. How
  quickly a real device leaves `CONNECTED` is unknown too.
- **The LiveKit preview report.** The checklist was fed scripted reports; no room was joined.
- **The corrections.** Run against sessions a real recording service wrote with one numeric source and no camera:
  its lock, its manifests, its route stamps and its recovery of a waiting take. A session with recorded video, a
  second backend process on the same output, a power cut during a replacement, and a disk that folds letter case
  other than the development machine's were not tried.
- **What a correction does not cover, to know.** One backend per recording output is assumed. A correction
  that is killed part-way (the process, not a failed write) leaves two studios, or part of a task correction,
  with no reply and nothing that records it; no file is truncated, and the next correction of the session
  completes it. A time aligner run by hand is not excluded from a correction: only its staging files younger
  than a minute are spared. Where the session's lock does not reach (another machine on a shared disk) a
  correction excludes no recorder: it relies on the beat having been at rest for a watch time before it began.
  A take that waits in another station's session is not listed on this station's page, though it holds a
  correction of that session the same.
- **Running this suite writes inside the checkout.** `tests/backend/test_recordings.py` builds the recordings
  page (`npm ci && npm run build` in `recordings_frontend/`, which reaches the npm registry and rewrites its
  git-ignored `node_modules` and `dist`), and `tests/backend/test_preview_routes.py` leaves two sessions under
  the git-ignored `recordings/` at each run. No tracked file is touched.
- **The live check of the installed calibration** and the **picture-size note**: see
  [`../CALIBRATION_TOOLS.md`](../CALIBRATION_TOOLS.md#not-yet-verified-on-hardware). The check's join of the
  video room was run against the recorder's test stand-in for the frame receiver, in the service's tests and in
  the real application; never against a real room or publisher.
- **The take routes and the corrected copy** (`/api/calibration/rectification/takes`, `take`, `take/frame`, `copy`)
  were run on synthetic takes written by the tests and by a scratch generator (frames decoded from the two video
  writers that need no GPU, lenses from the test suite's synthetic models), and on takes the real recorder wrote
  from frames built in the tests, kept, marked bad and left waiting. No take a station recorded was listed,
  looked through or copied. The copy's hold while a take is recorded, and what a running copy costs the
  start of a take, were measured with the recorder driven by the mock CaptureServer on one development computer,
  and the hardware H.264 encoder was not run. See
  [`../CALIBRATION_TOOLS.md`](../CALIBRATION_TOOLS.md), "Not yet verified on hardware".
- **Three cameras through the launcher have been run on an Orin once, in one way.** What was and was
  not run, and what a station must still check, is in
  [`CAMERA_SETTINGS.md`](../CAMERA_SETTINGS.md#not-yet-verified-on-hardware), the one place it is kept.
  The backend's side of it (three cameras read from the launcher's report, the seven files a session of three
  corrected cameras carries, the Rectification tool's and the calibration tools' answers for each role) was run
  on a report made by the launcher's own planning from three synthetic lenses, never on a report of a real run.

## Optional LiveKit support

Recording LiveKit camera video needs the `livekit` extra (`uv sync --extra livekit`). Without it the backend
starts normally and the browser preview works; only recording a LiveKit stream is refused, with a message that
names the extra. See [`LIVEKIT_PREVIEW.md`](../LIVEKIT_PREVIEW.md).

## Development

```bash
uv sync --extra dev
uv run pytest tests/backend -q
```

`tests/backend` runs against the real app (via `TestClient`) and a real mock CaptureServer
process over an actual WebSocket connection — not a hand-rolled fake transport. No real hardware
or GPU is required.

## Troubleshooting

- **Capture preview never comes up, page shows a connection error** — no CaptureServer was
  listening at `EGOCAP_CAPTURE_SERVER_URL` when the backend started; the backend doesn't exit or
  retry, so start CaptureServer first, then restart the backend.
- **`/api/task-files` returns 503** — the configured (or default) task-file directory is
  missing; capture/recording still work, only the task catalog is unavailable.
- **A browser tab never shows "Connected"** — check `EGOCAP_ALLOWED_ORIGINS` includes the
  frontend's actual origin if it's not being served from the same origin as the backend.

Mutation request limits are enforced while streaming, including requests without Content-Length. CSV imports allow a bounded JSON envelope for escaping, then enforce the 2 MiB CSV limit. Filesystem failures stay in backend logs; responses contain only deliberate public messages.
