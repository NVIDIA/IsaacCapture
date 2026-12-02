<!--
SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

SPDX-License-Identifier: Apache-2.0
-->

# egocap-web-frontend

The capture preview React page. `useCaptureSession` (`src/useCaptureSession.ts`)
owns one `WS /api/session` connection: a snapshot on bootstrap and every
lifecycle change, a heartbeat snapshot at least once a second, and sampled
tracking bytes once capture is running. Camera previews are plain `<img>`
elements pointed at `GET /stream{id}` (MJPEG), bound to the backend/session
identity advertised in the snapshot. This page never starts, stops, or
reconfigures capture itself -- a browser reconnect repairs delivery only.
`GET /api/capture-status` is a thin inspection endpoint; the page's live
updates come over the WebSocket connection instead.

Besides those snapshots, the same socket carries the recording strip's traffic:
the page sends one small `recording_command` JSON message at a time, and the
backend answers each with a correlated `recording_reply` and pushes a
`recording_snapshot` to every viewer when the shared recording state changes.

## Recording snapshot and commands

`recordingSnapshotParser.ts` reads the recording snapshot; `recordingTypes.ts` names its fields.

| Field | Meaning |
| --- | --- |
| `practice` | Whether the batch is a practice batch, whose takes are never uploaded. The page starts one with *New practice batch* (`new_batch` with `practice: true`). While the batch is one, a standing mark says so (`PracticeBatchChip` in `RecordingPanel.tsx`, and beside the recording state in `OperatorBar.tsx`), and *New batch* and the `r` key send `true`, so no single press ends practice. *End practice*, in the mark, asks first (`END_PRACTICE_QUESTION`) and only its answer sends `false`. Nothing on the page can change what a started batch is. |
| `saved_count`, `flagged_count`, `quarantined_count`, `rejected_count` | The batch's takes by what became of them. `saved_count` is good takes only: one the capture checks marked bad or rejected is counted under its own name. |
| `last_result` | What became of the take that last ended, or of the pending take last recovered or discarded: `outcome` (`kept`, `flagged`, `quarantined`, `rejected`, `rejected_data_kept`, `discarded`, `interrupted`), the checks' `qc_decision`, `reasons` and `warnings` as sentences, `location` relative to the recording output, the recorder's `issues` and `duration_ms`. |
| `ready_to_record`, `not_ready_reason` | Whether Record would be admitted now, and the backend's sentence of why not. The reason can also arrive while a take is being recorded (the recorder could not write to the recordings folder for a while): that take is not interrupted, so the page keeps `REC`, its clock and Stop, and says *Still recording.* before the sentence. |
| `pending_takes` | Every take that waits for the operator: the open session's unresolved one (`current`, it holds Record), the open session's takes the integrity check rejected whose data is still on disk (`phase` `REJECTED`), and what earlier sessions of this station left behind, which can be a record found in a folder it was not written for. Each says why it waits (`reason`), what Recover would do or what the take needs (`recover_note`), and which buttons it gets: Recover when `recoverable`, Discard when `discardable`. `recoverable_known` is false while no camera has been accepted; `recoverable` is then not a finding. `needs_restart` is true for a take whose video encoder outlived a kill at its last discard: Discard is still drawn, since the backend tries again, and what the take holds is said to be held until it is discarded or the backend restarted. `blocks_new_batch` is true while the backend holds an encoder of the take at all, which a discard of the take ends: New batch is held with the reason. |

Every sentence is composed by the backend (`backend/egocap_web/take_outcome.py`) and shown as it arrives; the page
words only the outcome's name and what follows from it (`takeOutcomeText.ts`).

- **A report the page does not understand is never shown as kept.** `outcome` must be a word the page knows and
  agree with the recorder's `disposition`, with `media_removed` and, for `kept`, with the checks' decision. Anything
  else, a missing `outcome` included, is shown as *outcome not recognised* with the backend's own word. The rest of
  the snapshot still applies: dropping it would leave the previous take's outcome on screen.
- **A waiting take the page cannot read costs that row its buttons, never the panel.** A `phase` it does not know
  or a field it expects and does not find marks the one row unreadable, with the backend's own word for what was
  wrong, and neither command is offered for it; the rest of the list and of the snapshot applies.
- A snapshot whose structure is broken is refused whole, and a `recording_reply` carrying one settles its command
  as outcome unknown, since "ok" only says the step ran and the snapshot says what became of the take.
- Every reason a command is refused with is a backend sentence shown as sent. The page never matches on its text.
- `recover_pending` and `discard_pending` take `{batch_id, episode_id}` like `stop_episode`: the current batch, and
  the take's id from `pending_takes`, also for a take of an earlier session.

## WS /api/session snapshot fields

Each `SNAPSHOT=3`/`version=1` message (`backend/egocap_web/preview_protocol.py`,
mirrored by `frontend/src/captureProtocol.ts`) is a capture-preview
projection of real `CaptureClient` callback facts -- nothing here is
inferred or fabricated, except the optional `visualization` member, which is
web presentation metadata.

| Field | Meaning |
| --- | --- |
| `version`, `type` | Always `1`/`3`; an unsupported value is a protocol error, not coerced. |
| `backend_instance_id` | Identifies this backend process; changes across a backend restart. |
| `revision` | Advances only on a meaningful lifecycle/status/descriptor change -- heartbeats and sample arrival never advance it. |
| `station_label`, `profile_label` | Operator-facing labels from `CaptureStatusConfig`, not inferred from hardware. |
| `capture.connecting` | True only during the pre-acceptance connection attempt. |
| `capture.error_message` | Why capture is not running: a failure before a session was accepted, or the backend's own account of what it is doing about capture (restarting it to load the glove calibration of an operator whose take was asked for or files that changed in the folder, holding it back while the gloves are calibrated, bringing it back afterwards, or asking again for a session that had come to run and ended: *capture ended and is being asked for again*), with the reason while a start it asked for is being asked for again. That account names no operator and no file. |
| `capture.started` | Accepted session ID/mode/stream descriptors once `CaptureStarted` has fired, else `null`. A viewer needs no token, so its `effective_config` names no glove calibration file: the glove plugin's `left_calibration` and `right_calibration` are `true` for a glove that has a file loaded and absent for one that has none. Wherever CaptureServer's own words in a snapshot (an error message, a status message, a device's error) name such a file, they read *(a glove calibration file)* in its place; `GET /api/capture-status` words them the same way. |
| `capture.status` | Latest `CaptureStatus` projection (startup stage/message/`StatusSnapshot`), else `null`. |
| `capture.stopped` | Reason/diagnostic once the attempt has ended, else `null`. |
| `capture.binary_generation` | Nonzero once this connection's descriptors are installed; `null` before acceptance and after terminal completion. It counts the capture sessions the backend had accepted, so it changes when the backend starts another one. |
| `samples.tracking`, `samples.cameras` | Latest sequence (decimal string) and backend-local `age_ms` per advertised stream; `samples.cameras[].url` is the `GET /stream{id}` URL for that camera. |
| `visualization` | Optional web-presentation member, not a capture fact: the 3D view's `status` (`disabled`, `ready`, `unavailable`), the `url` to embed and a short `diagnostic`. Absent from a backend without the 3D view; the page treats absence as no 3D view. |

### Binary tracking messages

A 32-byte little-endian header (generation, kind, reserved, stream ID,
sequence, capture/receive timestamps) precedes the unchanged
`ic_tracking_v1` tracking payload -- see `preview_protocol.py`'s table and
`frontend/src/trackingDecoder.ts`, which decodes it field-by-field from the
snapshot's own descriptor (never hardcoded offsets).

## Camera rate and latency readout

Each camera tile shows a stat line under its name, e.g. `47.9 / 60 Hz · 21 ms`:
the frame rate measured by the page against the rate the session advertised for
that stream, then the newest frame's producer-side age. The measured rate is the
camera's `samples.cameras[].sequence` delta over the receipt times of the last ~4 s
of snapshots (`src/cameraRates.ts`); it reads `—` until ~1.5 s of history exists
and is hidden whenever the tile is stale or disconnected, so it never looks current
when it isn't. Snapshots arrive about once a second, so a per-frame jitter figure
cannot be derived here and is deliberately not shown; measure jitter on the backend
or with a direct `/stream{id}` client instead.

A camera that arrives over LiveKit has a tile of its own (`src/LiveKitCameraTile.tsx`), fed by the page's own
connection to the room. The backend is in that room only while a take records or a calibration check of the
head camera runs, so with the control token entered and the page in view, the page tells it every two seconds what each such tile sees: frames arriving, a subscribed
track that sends none, a track its sender has not published, or a room the page could not join
(`src/livekitSightings.ts`, `POST /api/setup/livekit-preview`). The Devices tab's checklist passes a LiveKit camera
only while such a report says its frames arrive. A hidden tab presents no frames, so it reports nothing, nor does
the first interval after it comes back into view. See
[`../LIVEKIT_PREVIEW.md`](../LIVEKIT_PREVIEW.md#checked-before-a-take).

## Operator layout

The page is built for an operator mid-take: the cameras fill it, and everything else is either a glance or one click away.

- **Status bar (top).** A large recording indicator (`READY`, `REC` with the live take timer, `STOPPING`, `SAVING`, `SET UP`,
  `NOT READY`, `RECOVERY`, `NO FEED`), the task in large type, the count of kept takes with the batch's flagged, quarantined
  and rejected takes counted beside it, the last take's outcome and length, and one chip per tracking device and camera.
  Chips with a problem are listed first and say why; a healthy chip is just its name. The bar is read-only and derived from
  the backend's recording snapshot and capture status (`OperatorBar.tsx`, `deviceHealth.ts`). Under `NOT READY` it gives the
  backend's reason as sent. When the backend gives such a reason while a take is being recorded, the indicator stays `REC`
  with its clock and reads *Still recording.* followed by the backend's sentence: the backend does not interrupt the take
  for it, and the sentence alone reads like a failure.
- **Last take's outcome (above the cameras).** When a take ends, a banner says what became of it and stays until the next
  take starts (`TakeOutcomeBanner.tsx`): a headline (*Take 3 kept*, *kept, but flagged*, *quarantined*, *rejected, and its
  media removed*, *rejected, its data left on disk*, *discarded*, *interrupted*), then the backend's reasons, what the
  outcome means for the take, and its warnings behind a disclosure. Each outcome has its own drawn mark as well as its
  colour (`outcomeMarks.tsx`), here, in the status bar and in End of day. The banner is drawn by the recording panel, so
  its buttons run through the same command state machine as the dock's, and its height is capped at a third of the
  window: a take that failed for several cameras at once scrolls inside it.
- **A take that waits** carries its buttons in that banner, with the backend's note of what Recover would do or what the
  take needs (`PendingTakeActions.tsx`). Only the buttons the backend gives the take are drawn: *Recover* when it can be
  finished now, *Discard* when it may be removed. A button that is not offered is not drawn, so a take whose recovery is
  not known yet shows no Recover that looks refused, and the page says nothing of its own about whether a take can be
  recovered. For a complete take that only cannot be finished right now, Discard is drawn small and plain rather than as
  the way out. Discard opens a dialog that names the take and what is removed; its focus starts on *Keep the take*,
  Escape and a click outside keep the take, and nothing is sent until *Discard* is pressed there. The open session's
  unresolved take stays on screen with its buttons even when the last result is about another take. Every other take
  that waits is counted in one line with *Review in End of day*.
- **Time-aligned copies.** On a station that time-aligns its takes, the banner says under a kept take whether its
  copy was made (`last_result.alignment`), in the warning colour when it failed or was refused, with the backend's
  reason. End of day has an *Alignment* column with the same word and reason for every take, *Align again* on a
  failed or a refused one (`alignAgain` in `dayReportApi.ts`), and the backend's count of takes left without a copy
  above the sessions and in each session's summary line. The page composes none of these sentences. Settings,
  Devices has the station's switch for it (*Time alignment*, `auto_align` of the operator settings); while it is off
  End of day shows the backend's sentence that it is, and a take left alone reads *Switched off* with *Align now*.
  A take of a practice batch, and a take a calibration tool recorded, reads *Not needed* in both places, with the backend's sentence on hover and no button.
- `READY` is claimed only when the backend would admit a take **and** this browser has an operator name and the control token;
  until then it says `SET UP` and what is missing. A command in flight shows at once (`SAVING` while a take is written,
  `RECOVERING` while a pending one is finished), because the backend's own phase only changes when the command finishes. A stale feed shows `NO FEED`, never a retained
  `REC`.
- A take is shown by what the recorder holds of it (`takeClock.ts`), not by whether its command was answered. It is
  `REC`, with its timer running, from the moment the backend says it holds the take's data: the press that
  started it, while the take's files are still being opened. `STARTING` shows only for a start that is still
  doing what comes before a take (a new operator's glove calibration being loaded). From the press that stops it the
  take is `SAVING` and its timer stands still: it takes no more data, and Record is offered again once it is
  safe on disk (written out, its encoders released, its files synced). Its checks follow while the next take can
  already be recorded: the take's block says `Take N is being checked` until the backend sends what the checks
  made of it, and the batch's counts change then. An outcome that arrives after the block has moved on to a later
  take, or while a take is being recorded, and that is not simply "kept" is shown in a block of its own
  (`Take checked afterwards`) until the operator presses `Seen`; a reload shows it again for as long as the batch
  lasts. A line says how many earlier takes are still being checked. A take that a calibration tool started is
  answered with its verdict as before. New batch is not offered while a take is being checked (the backend
  refuses it too: a new batch clears what is shown of the batch's takes), and is offered again with the snapshot
  that brings the outcome. A start or a stop that is refused after all returns to what the backend then says,
  with the refusal: after a refused stop the backend no longer says the take is ending, the take is `REC` again
  with its timer running, and Stop can be pressed again. The backend takes no second command while a start is
  unanswered, so a Stop or a Discard pressed while such a take already shows `REC` is kept, said under the
  buttons, and sent as soon as the start is answered; of two presses the first is the one kept, as on a take whose start is answered, and it is dropped if the start is refused, whatever is being recorded by then. A voice command
  in that window is not kept: it is answered with why it cannot run yet.
- **Start-of-day rail (under the header).** Station, Devices, Record and Wrap up, each done, needing attention, still
  to do, or not needed for this station, with a short reason (`StepRail.tsx`). The first step that is neither done nor
  skipped is highlighted. Station opens Settings on its Station tab, Devices opens Settings on its Devices tab, and
  Wrap up opens the end-of-day report. Record is not a control: recording is the page itself, so the step only shows
  where it stands. The rail shows what `GET /api/setup` reports and is read again when a dialog closes, when the
  recording readiness reason changes, and ten seconds after each read answers (a slow read is waited for, never
  cut short by the timer); it is absent when that cannot be read.
- **Dialogs.** Settings, End of day and the calibration tools open over the page, so the cameras stay live behind
  them, and so does the question before a pending take is discarded. At most one of Settings, End of day and a
  calibration tool is open. While any dialog is open the page behind it is inert and the recording shortcuts and
  voice commands are suspended; a calibration tool depends on that, since it records a take of its own while it is
  open. On the page a take is started by key with `s` pressed twice in quick succession (`useSecondPress` in
  `secondPress.ts`, used by `RecordingPanel.tsx` and by the tools alike). The key is shown once wherever it is
  shown, as `s` (*Record (s)*, and a tool's key cap beside its start button), and the two presses are said in
  words beside it, worded in one place (`pressTwiceWords`): *Press S twice to start* stands under the panel's
  three buttons. The first press starts nothing and the
  panel says *Press S again to start* in that line's place for as long as the second press counts; a held
  key's repeats count as neither, and a first press is forgotten when Record stops being available, when a
  dialog opens and when the task editor opens. `w`, `a`, `t`, `r`, Space and every click stay single.
  A tool's take recorder takes `s`, `w` and `a` for its own Start, Stop and keep and Discard buttons
  (`useTakeKeys` in `takeKeys.tsx`): it listens in the capture phase and keeps a key it may act on from every other
  listener, so one press never acts on the tool and on the page. S acts on the second of two presses in quick
  succession, by the one rule the recording page starts a take by (`useSecondPress` in `secondPress.ts`, which
  holds the time a second press counts for, never takes a held key's repeats, and forgets a first press when the
  start stops being available or what it would start changes); the tool says *Press S twice…* beside the key
  (`StartKeyNote`; in the glove steps the note under the buttons says it), and *Press S again…* at the button
  meanwhile. The keys press nothing while a question is
  open: a tool passes no handlers while it asks one of its own in its header (`keysHeld` of the recorder), and
  the hook itself stands aside while another dialog is open over the tool's (`coveredByDialog`). A calibration tool takes Settings' place, and closing it returns to Settings on the Devices tab. Each dialog
  holds keyboard focus and returns it to the control that opened it; the discard question can open over End of
  day, and then only the question holds focus and answers Escape (`useModalFocus` in `settingsParts.tsx`). When
  focus sits on something that is no control of the dialog (a step's heading, a panel given focus by script), Tab
  and Shift+Tab go to the next or previous control in the document's order. A step that must be backed out of
  before its dialog may close (the identify flow, a calibration file's confirmation, the question before the
  station in use changes) takes Escape first with `useEscapeClaim`, wherever focus is.
- **Header.** Beside the capture mode and the feed's health stands upload's one line (`UploadHeaderLine` in
  `App.tsx`): a shape and a few words, both as the backend sent them in `line` of `GET /api/upload`, and a
  button that opens Settings on its Upload tab. It is read with the control token, every five seconds, every
  second while a connection test or an upload runs, and at once when a dialog opens or closes
  (`useUploadStatus.ts`); nothing is drawn before the first answer. Like the page's other reads it carries on
  while the browser tab is hidden.
- **Settings (dialog).** Tabs: Station, Devices, Tasks, Upload, Display, Advanced (`SettingsPanel.tsx`).
  - *Station* is the Stations card (`StationsCard.tsx`): each station with a radio that puts it in use, the camera
    filling each role, the tracking devices it requires, and why it cannot record yet. *Edit* opens the row's inline
    editor for its name, camera type, the camera per role (see *The camera list* below) and *Required tracking
    devices* (a box per device the backend lists), saved together. The help line under the boxes says what a tick asks: recording is held
    while a ticked device is not delivering its data (switched off, not found, not started yet, switched off in
    the capture configuration, or connected with nothing to send), and one that still delivers with a problem of
    its own, such as a rejected calibration file, only warns, as an unticked one does. A requirement the registry holds under a name this build does not know keeps a box of its
    own, labelled *(not known to this software)*, so it can be unticked, and the row warns that recording is held
    until it is. The row also warns when a ticked device is one the capture session here does not report
    (`unreported_devices` of the listing). Only one editor is open
    at a time, and a save sends only the fields that editor changed, so it never undoes a change made in another
    browser meanwhile. The editor of the station in use
    ends with the address its headset connects to, and the row warns when this host's address has changed since the
    headset was given it. While a take is being recorded the station in use cannot be replaced, edited or deleted, and
    while an interrupted take waits for recovery the backend refuses a change of the station in use; the card shows
    its reason.
    - *The camera list.* When the listing's `cameras` holds a camera the run bridges, the editor lists the cameras
      in place of the role dropdowns (`CameraAssignment.tsx`): a row per camera with its live picture, the port
      label the station typed for it, its stream id and device, the role it fills, and the role the run was
      started with where the draft differs (said of a bridged camera only). A station of capture-session cameras
      alone, and a backend that lists none, keep the dropdowns. The role is chosen per camera; giving a role
      another camera holds moves it. A *Port label* is at most 24 characters and is saved with the station
      (`camera_labels`; an emptied one is removed). Enter in a label box saves nothing: labels are typed one camera
      after another and a save can move calibration files, so a save is the *Save* button's (and the name field's
      Enter, as before).
    - *Live pictures.* The list and the flow draw each camera from a second connection to the video room
      (`LiveKitPictures.tsx`), joined once while they are shown and left when the editor closes. It is not joined
      by an editor that lists no camera or whose pictures a stand-in draws (`renderPicture`). It receives video
      and sends nothing: `useLiveKitPreview` is told to leave out the clock exchange the recording screen measures
      latency with. When the room cannot be joined each picture says only "Disconnected", and the reason is
      said once as "Live pictures unavailable: …": between the fields and the camera list, and in the identify
      flow under each step's heading, inside the step, so that it is brought into view with the step and counts in
      the room the step is fitted into.
    - *Identify cameras* opens the identify flow in place of the editor's fields (`CameraIdentify.tsx`): one
      bridged camera at a time, large, with a button per role, *Not one of these*, *Back* and *Cancel*, then a last
      check of every picture with its role and *Redo* per camera. It steps through the cameras as they were when it
      was opened; when the listed cameras differ by the time of the check, the check says which left and which
      joined, and only cameras still listed are given a role. A camera answered again (after *Back* or *Redo*)
      gives the role it had taken back to the camera it was taken from, unless another camera was given that role
      since or that camera was answered again; every camera that lost a role says so on the check ("Left wrist was
      given to J2 · cam_b instead.", or "Had Left wrist; it has none now."). *Use these roles* fills the editor's
      draft; nothing is stored until *Save*. Each step's heading takes keyboard focus, Tab goes on from it to the
      step's buttons, and Escape cancels the flow alone wherever in the dialog focus is (`useEscapeClaim`); the
      next Escape is the editor's. One camera's step is kept whole on screen: the flow measures what the dialog's
      body shows at once and states it to the stylesheet (`--identify-room`), which lets the picture alone give
      way, so the heading and the role buttons stay in view whatever lines stand between them. Below 400 px of
      room nothing is stated and the step scrolls.
    - *What a save will do.* A lens file follows its camera when roles change, so while the roles of the station in
      use differ from the saved ones the editor asks the backend's dry run (`POST /api/camera-roles/preview`, a
      quarter of a second after the last change; only the answer to the roles on screen is shown) and says it above
      *Save* in a live region (`SaveForecast.tsx`): "Saving will:" and the backend's sentences as sent, "Saving will
      move no calibration file." when it names none, and "Checking what saving will do to the calibration files…"
      meanwhile. *Save* waits for the answer: from the change of roles on, the quarter of a second before the
      question is sent included, it is disabled and the region says "Save waits for this answer." (Enter in the
      name field is held with it). A refusal is shown as a warning, *Save* is disabled and a line says why. When
      the dry run cannot be had the editor says so, and what happens to *Save* turns on the listing. Where every
      file names its camera (`assignment.unconfirmed` is empty) *Save* stays usable and the line ends "The save
      itself is still checked.": the save records nothing, and the backend refuses what it would not do. Where a
      file names no camera *Save* is held, the line says "Save is held until it can be read: a calibration file
      here names no camera, and this change may ask about it.", and *Check again* in the region asks the dry run
      again. A dry run refused for its control token (403) says that the token was not accepted, and is held the
      same way. When *Save* is disabled
      while the keyboard is on it, focus goes to the region that says why, so that Escape still closes the editor
      and not the dialog. The question is asked again, and the answer on screen dropped, whenever what it rests on
      may have changed under the open editor: after any change the card tried, whether it succeeded or failed (a
      file confirmed, a save the backend refused) and when a listing arrives that says something else of the files
      or of the stations' roles and labels (`forecastBasis`). A station that is not in use asks nothing, since no
      file follows its roles until it is. The backend's sentences are shown as sent. After a change the card says
      "Done:" with what the reply's `assignment.moved` holds, and keeps it through later reads of the listing
      (`CameraRolesStatus.tsx`). While a confirmation is on its way the editor's *Save* is held: one change is in
      flight at a time.
    - *The question about a file that names no camera.* Such a file is never recorded as a camera's by the way.
      Where its role changes hands the dry run's reply carries `asks` (`{file, role, camera, kind, question}`,
      `camera` being the one that had the role), and every forecast shows them between its live region and the
      button that makes the change (`UnnamedQuestions` in `SaveForecast.tsx`): for each, a group named by the
      backend's `question`, as sent, with two radios. "Leave it where it is" is chosen until the operator says
      otherwise; the other reads "It was made with J2 · cam_b: record that and move it with the camera" (the
      camera as the page names cameras: the port label of the roles in effect, then the stream id; for the head
      position file, which never moves, "It was made with J1 · cam_a: record that"). The backend's sentences say
      what each answer does ("... names no camera: it stays under the left wrist role, with no camera recorded in
      it, and keeps its warning", or the "recorded as" sentence and what then becomes of the file). An answer
      asks the dry run again with `unnamed: {<file>: "follow"}`; meanwhile the old sentences are taken down, the
      region says "Checking…" and that the button waits, the button is held, and the questions stay in place so
      that the keyboard stays on the radio. The change is then sent with the answers the forecast on screen was
      asked with (`answersOf`), and with none for a file it does not ask about: `unnamed` beside the fields of
      `PUT /api/stations/{id}` and of `PUT /api/operator-settings`, and in `POST /api/stations/select`. Neither
      answer is chosen for the operator: "stay" is sent like "follow", and until every question is answered the
      backend refuses the change in a sentence the forecast shows, with the button held. A refusal that
      an answer would lift (a lens that would land on a file that stays) is shown with the questions still under
      it. The answers belong to the question they were given to: other roles, a listing that says something else,
      a change that failed and *Check again* all start again unanswered. The backend refuses an
      answer for a file it does not ask about (400, from the dry run too, which then reads as a dry run that
      could not be had).
    - *Before the station in use changes.* The files follow the roles in effect, so another station put in use,
      *No station*, and the station in use deleted move them as a save does. Each asks the backend's dry run first
      (`POST /api/camera-roles/preview` with `selecting: true` and the station's id, `null` for no station and for
      deleting the station in use, which leaves none; `StationInUseQuestion.tsx`) and says "Checking what putting
      Cart B in use will do to the calibration files…" in the row. Putting a station or none in use goes straight
      ahead when the answer names nothing, asks nothing and refuses nothing. The first station, which is put in
      use when it is added, is asked about in the same way once its row is there. Otherwise the row shows "Putting Cart B in use
      will:" with the backend's sentences and *Confirm* and *Cancel*; a deletion always asks, with "Deleting Bench
      A leaves no station in use, which will:" (or "... which will move no calibration file.") above *Delete
      Bench A* and *Keep*. Focus moves to the button that makes the change, which is disabled on a refusal with a
      line that says why ("Confirm is disabled: this change would be refused. ..."), focus then being on the other
      one. *Cancel*, *Keep* and Escape change nothing and return focus to the radio or the *Delete* button that
      asked; the button stays in place, busy and focused, while the change is on its way, and focus then returns
      to that radio (after a deletion, to the radio of no station). The questions about files that name no camera
      stand above *Confirm*, which sends their answers; a deletion shows none and sends none, since the backend
      then leaves every such file where it is, and its forecast says so. A dry run that failed says so; the
      button stays usable only where every file names its camera, and is otherwise held with *Check again*, as in
      the editor ("Confirm is held until it can be read: ...", focus on *Cancel*). A listing that says something
      else of the files while the question is open has it asked again: the old answer is taken down, the row says
      "Checking…" and "Confirm waits for this answer.", the button is held in its place (focus goes to *Cancel*
      and back to the button with the new answer), and nothing can be confirmed that is no longer the forecast. A
      question whose station is gone is closed. A station that is not in use is deleted on *Delete* and *Keep*
      alone, with no dry run; when it was put in use while those two buttons stood open, the press on *Delete
      Cart B* asks the dry run first, as *Delete* would by then. Where a backend stand-in answers no such dry run
      every change of the station in use is made at the press.
    - *A change that fails.* After a save, a change of the station in use, a deletion or a confirmation that
      failed, the dialog reads the listing again (`onReload`), since a failed change can still have changed what
      the backend says. A refusal reads "Not saved: ..." (a confirmation: "Not confirmed: ..."), and so does a
      503 that began no move (the registry or the settings could not be written). An answer whose body says
      `half_done` does not: the backend had begun to move the files and could not finish, and its next start may
      still carry the change out, so its sentence is shown as it is (`roleChangeFailure.ts`), and the listing read
      again brings the standing warning (`assignment.half_done`) under the list. Under the card that sentence is said once: the
      card's own line is left out when the standing warning says the same.
    - *A file that names no camera.* Such a file is a warning and holds nothing: no take is held for it, with one
      camera assigned or several. For each entry of `assignment.unconfirmed` (a role's lens file, or, with `kind:
      "head_position"`, where the head camera sits on the headset) the card shows the backend's own note for that
      file (the entry of `assignment.lens_notes` that starts with the file's name; it is then left out of the
      notes of the row and the editor, so it is said once) and under it a button "This is J2 · cam_b's lens" (the
      port label only where one is stated; for the head position file "This is J1 · cam_a's position on the
      headset"). The press only asks: the entry's `ask` sentence appears with "Confirm records it as the lens of
      J2 · cam_b." and *Confirm* and *Cancel*. *Confirm* sends `POST /api/camera-roles/confirm-lens` with `{files:
      [{file, camera}]}`, the camera being the one the question showed, and *Cancel* or Escape backs out with focus
      back on the button. With several files, *Confirm all of these files* shows one sentence that lists each file
      with the camera it was opened for before *Confirm all*. The question keeps its camera: when a listing gives
      the role another camera, or says the file no longer waits, the question is closed with nothing sent and a
      line says so ("Nothing was confirmed: the camera in the Left wrist role is now J3 · cam_c, not J2 · cam_b."),
      focus going to the block that says it. The backend refuses a confirmation whose camera no longer fills the
      role; its sentence is shown as text. The buttons are disabled without the control token, while a take locks
      the station and while another change is on its way. `assignment.half_done` (a move of the files that is not
      finished) is shown as a warning, in the backend's words, which say what to do when no start can finish it.
  - While the site has no stations, a second card, *Camera setup* (`CameraSetupCard.tsx`), edits the camera type,
    the camera per role and the port labels with the station editor's own body (`CameraEditorBody` in
    `StationsCard.tsx`) and *Swap wrists*, saved with the operator settings (`PUT /api/operator-settings`, the
    labels as `camera_labels`). With a bridged camera in the listing it is the camera list, the pictures and the
    identify flow; otherwise the role dropdowns. Its roles are the ones in effect while no station is in use, so
    the card also asks the dry run for them (with no station id), holds *Save camera setup* until it has
    answered, shows its questions about files that name no camera and saves with their answers, holds the save
    under a dry run that could not be had as a station's editor does, says "Done:" from the save's `moved`, shows the listing's restart and lens notes and lets a file
    that names no camera be confirmed; the Stations card then leaves those to it. After a save of roles, and
    after a save or a confirmation that failed, the listing is read again; a 503 is worded as in a station's
    editor (`saveOperatorSettings` keeps the status for that). Adding a station moves the setup,
    its port labels included, onto the station, and the card goes away. Until the operator changes a field the
    card follows the saved setup, so after the last station is deleted it shows what the settings hold, not what
    that station held.
  - *Devices* is a live checklist (`DevicesTab.tsx`): the tracking devices and cameras the station needs, its
    calibration files and the free disk space, each passed (`✓`), failed with the reason (`✗`), advisory (`!`, a
    finding that does not hold recording, which the row says in view: "Advisory: does not hold recording.") or not
    needed (`–`), under one line that says whether station setup holds recording. The backend judges them continuously and the tab reads them again two seconds after each answer while
    it is shown, so there is nothing to run.
  - Under the checklist, *Require calibration files before recording* is the deployment's choice
    (`require_calibration` in the operator settings, off by default, changed with the control token). Off, missing
    calibration files are an advisory item and takes are allowed; on, they fail and hold recording. A change is
    followed by an immediate read of the checklist. The calibration tools are listed beneath it, each opening its
    own dialog (see "Calibration tools" below).
  - *Upload* (`UploadTab.tsx`) shows whether finished recordings leave the station for its remote storage; the
    operator's guide is [`../UPLOAD.md`](../UPLOAD.md). The tab reads `GET /api/upload` once a second while it is
    shown and draws everything from that one answer: the state line (a mark, the backend's `headline`, `detail` and
    `steps`, and a button for each of its `actions`), the last connection test with every check, the "Upload
    automatically" switch, the batches, the set-up rows and where each kind of take goes. Every sentence is the
    backend's, shown as sent; the page adds the buttons' labels (`uploadParts.tsx`), the marks (`uploadMarks.tsx`,
    one outline for each state, so none is told by colour alone), the form's labels, the Forget key question and
    one notice of its own. A command's answer is shown at once and a read sent before it is dropped. A control that
    cannot be used now is held, not disabled: it keeps its place and can be focused, with the reason it points
    at beside it. When a command changes the state line and the pressed button goes with the old state, focus
    moves to the state line.
    - *The form* (`UploadEntryForm.tsx`) is where a storage setting and the key are typed: for a first set-up,
      for a change (every box empty, only the filled ones sent, to be merged), or for the key alone. Nothing
      typed is put in React state: the boxes are uncontrolled, read when the operator saves and emptied as soon
      as their part is sent. So no typed value is written into an attribute of the document, web storage, the
      address or a log line, and leaving the form by any way leaves none (`uploadNothingKept.test.tsx` proves
      it). Save and test sends the settings, then the key, then starts the test, and stops at the first refusal
      with the backend's sentence. A refused setting keeps the settings as typed and empties the key's boxes; a
      refused key is emptied from the page and pasted again; a 403 empties everything and closes the form.
      Escape cancels the form without closing Settings. A refusal's `field` is looked up in the form's own
      table of boxes and is never part of a selector.
    - *An imported settings file is never shown.* "Import settings file" reads the file as text in the browser
      and keeps its values in a ref of the open form until the save or Cancel. No box is filled: each box the
      file sets stays empty and says "Set by the settings file.", and a typed value replaces the file's for
      that box. A file with anything named like a key, at any depth, is refused before anything of it is kept
      or sent (`readSettingsFile` in `uploadApi.ts`), and a file larger than the backend takes is not read. The
      certificate authority file is held the same way, and is not read when it is too large.
    - *No browser is invited to remember the key.* The form is a `div` with `role="form"`, not a `<form>`, with
      no submit button; Enter in a box is handled by the page. No box has a `name`. The key's boxes are text
      boxes drawn as dots (`-webkit-text-security`, by the class `upload-key-box` and on the box itself), with
      copy, cut and drag prevented; where a browser cannot draw the dots (`canMaskText`) they are password
      boxes marked `one-time-code`. The attributes are the shared ones of `secretBox.ts`, the same box the
      control token is typed into. [`../UPLOAD.md`](../UPLOAD.md#the-keys-boxes) says why.
    - *Only at the station computer.* The form is offered when the backend's answer says `at_station` and the
      page was opened under `localhost`, `127.0.0.1` or `[::1]` (`typedHere` in `uploadParts.tsx`); the second
      half is the page's own check, for a forwarder the backend cannot see. Anywhere else the controls that
      open the form, and switching "Upload automatically" on, are held with a notice as the reason: the
      backend's `remote` or `address` notice, or the page's own when only the page can tell. The switch also
      shows the backend's own sentence for why it cannot be switched on here (`auto.held`). The form is drawn
      only while the rule holds: a status that says otherwise, a status that is gone (the control token
      changed) or a 403 closes it and empties it, and the tab says so (`uploadEntryGuard.test.tsx`). It is not
      opened while a take is being recorded or while the newest read of the status failed; an open form stays
      through both, and sends nothing until the status is read again.
    - *What the page words itself.* Button labels, the form's labels and hints, and fixed sentences for what
      only the page knows. Nothing the backend decides: not where the key is kept, which addresses it takes or
      what an unset number comes to. An answer that is not the backend's is never quoted: `uploadFailure` in
      `uploadApi.ts` gives the backend's sentence, the HTTP status or one of the page's fixed sentences for
      whatever a call rejected with, and every upload request is sent with `cache: "no-store"` and
      `redirect: "error"`. A batch row's own line "Never uploaded: 2 discarded, 1 pending." counts only the
      reasons the page words (pending, rejected, discarded, calibration, no data found); takes recorded with
      mock capture, takes held over a file that cannot be sent as it is, and any reason a newer backend
      counts are said by the backend's sentence for the row, and a reason's name is never shown as sent.
    - *Takes that are held.* The state `takes_held` is drawn like any other state, with the backend's three
      steps under it and the attention mark; it is not a state that is read every second. Beside another
      state the backend sends the notice `takes_held`, which the tab and End of day's Upload card draw with the
      attention mark before its words, as the tab does the notice `state_unreadable`; the header's line shows
      the backend's words ("...; 2 takes held", or "Upload needs attention: 2 takes held" with the attention
      shape). No count is composed by the page: the status's `takes_held` field is read and not shown.
    - *Holding a batch back.* Each batch's row in the tab has one button, "Hold back", which reads "Release"
      on a batch that is held (`holdLabel` in `uploadParts.tsx`; its accessible name adds the batch's name). It
      is drawn for a batch the backend says `can_hold` of, and always for one that is `held`. The row's word,
      its sentence and the paused mark are the backend's `held_back`; the state `held_back` and the notice of
      that name are drawn as sent, and End of day's Upload card shows the notice and the rows without the
      button. The notice `holds_unreadable` is drawn with the attention mark in both, and the card shows the
      backend's sentence after saving also when it left a held open batch open, with the paused mark.
    - *Forget key* asks first in a dialog of the page (`ForgetKeyDialog.tsx`), opened over Settings, with "Keep
      the key" focused; Escape and a click beside it keep the key. The question says that the station is asked
      and promises no removal; the tab then shows the station's answer.
    - *When drawing the tab fails*, `UploadBoundary` (`uploadParts.tsx`) shows one fixed sentence in its place
      and the rest of Settings stays; the form's boxes leave the page with the tab.
  - *Display* holds this browser's own choices: *Show the hand view* (see [Hand view](#hand-view)), then *Show the
    side panel* and the side panel's width, then the keyboard shortcuts: the recording page's, and the three keys a
    calibration tool takes while it records a take, with where they apply. Nothing on it needs the control token.
  - *Advanced* shows what the deployment runs with, read-only. Its *Capture checks* card names the thresholds takes are
    judged by: whether a take marked bad is quarantined or flagged, the camera minimum rate, the frozen-stream limit,
    the defaults file's name and SHA-256, and what the station file changed. They are set in files, never from the page.
    When a station runs with the checks or the camera rate rule switched off or loosened, the backend's sentences
    saying so (`quality_checks.notices`) lead the card.
- **Calibration tools (dialogs).** Opened from the Devices tab; each needs the control token, the tools that
  record a take or install a file need the operator name as well (Rectification does not), and each says what to
  enter when something is missing. How to use them is in [`../CALIBRATION_TOOLS.md`](../CALIBRATION_TOOLS.md).
  - *Headset calibration* and *Wrist camera calibration* (`HeadsetCalibrationDialog.tsx`, with the shared take
    recorder `CalibrationRecorder.tsx`): one dialog behind two entries of the tools list
    (`headset_calibration`, `wrist_camera_calibration`), which the page mounts with `subject` set to `head` or
    `wrist`. Each shows only its own: its title, its cameras (`SUBJECT_ROLES` in `calibrationTypes.ts`), the files
    it installs with their ledger lines, and, for the head camera alone, the choice of what to solve and the live
    check. The backend holds one take and one solve for the station, so a solve or a kept take of the other
    subject's camera is left alone (`ownJob`, `ownKeptIn`), and a take the other is recording is shown as another
    tool's. The Devices tab offers an entry only where the station assigns a camera to one of the roles the entry
    names (`camera_roles` of `GET /api/tools`, `noCameraReason` in `DevicesTab.tsx`), and says so otherwise.
    Set up, Record, Solve, Result. Set up chooses the camera, what to solve, the lens model and the board. The lens
    model is *Fisheye* or *Standard (radial-tangential)*, preselected from the default the backend names for the
    station's camera type, and is sent with the take and with its solve; no lens model is sent when only the
    position on the headset is solved. When the backend says the camera sends another size of picture than its
    installed lens file was solved at (`picture_notes`), Set up shows *Picture size changed:* with the backend's
    sentence for the take chosen, before anything is recorded; it holds nothing. Set up also has the card *Check
    the installed calibration*: the live check (`CalibrationCheck` in `CalibrationRecorder.tsx`), started and
    stopped from one button, followed a few times a second, which shows the picture with each corner seen and
    predicted, the prediction's error in pixels, what a verdict still takes and the verdict in the solve's grades,
    and says in the backend's words that it reads the installed files and writes nothing. Each graded figure has
    the grade's two limits under it: how far the board appears to move, how well its poses fit the picture, and,
    once the views can tell, how far the camera appears to sit off and how far its lag appears off. While views
    that are enough by their count still carry no verdict, the card says why in the backend's sentence
    (`no_verdict`) and goes on showing the error in pixels; what the backend says beside a verdict (`notes`, such
    as a lag that was not tested) is shown under it. A verdict that the calibration needs repeating turns the line above the
    picture from good news to a warning, and a picture the backend does not judge is shown with its reason and
    without the caption of the marks. When the backend says the head camera reaches it through the video room
    (`video_room` on the overview's camera), the card says before the start that the backend joins the room
    while the check runs, as for a take, and that a take ends the check; while it joins, the line above the
    picture is what the backend says it waits for. A check the backend ended itself (a take started, the page
    stopped asking, or it ran for its longest) is said in the backend's words, with *Start check* back. Under
    *Installed now*, a file that an install found already installed is said to have been changed by nothing
    (`unchanged` in the ledger entry). It is ended when the tool
    moves on from Set up. A camera whose video is being corrected in this run cannot have its lens
    calibrated from it: Set up says so, holds the choices that solve the lens, and leaves the head camera's
    position. Set up leads with the overview's notes on the run as sent (`rectification.notes`); while the
    launcher's report could not be read (`rectified: null`) the camera is taken neither for corrected nor for
    uncorrected, and the choices that solve the lens are held with the reason. An installed file's `problem` is
    shown under it as a warning. The list of how to move, on Set up and above the recorder, follows what is
    solved: a take the position is solved from is told to stand about a meter from the board, a lens-only take
    to come close and go far. The result shows the lens model, its coefficients by name, and how far from the
    optical axis a corner was seen beside the angle of the picture's own corner, and names the take it is of. A
    refusal from the backend is shown in the backend's words.
  - *The take recorder* (`CalibrationRecorder.tsx`), shared by the camera tools and the glove tool. While a take
    records it asks where the take stands again `RECORDER_POLL_MS` after each answer, never two requests
    at once, and `RECORDER_RETRY_MS`, a longer pause, after a read that failed; the live picture is as fresh as the last
    answer. Each read names the picture the recorder holds (`preview.seq`, sent as `?have=`), and an answer that
    names it back without its JPEG leaves that picture on screen. It shows the guide's record and keeps no
    limits of its own: one large lead line (the guide's first
    hint, its ready line, or why there is no live guidance); the live picture with the clock and, laid over it,
    how many views sampled each area (`coverage.density`); the measures under Board, Picture, Head and Hands,
    each a name, a figure with what the guide asks of it, and a bar only where the guide states a target
    (`views_needed`, `board_corners`, `coverage.asked`, `evidence.asked`, `head.asked`,
    `head.health.sound_seconds_wanted`); the head-tracking line from `head.health` (the figure in millimeters per
    degree beside `lost_below_mm_per_degree`, with a sentence that it is the coarse figure when `dense` is false)
    and when and how often the position was lost; the devices as chips; and the next hints, numbered. The picture
    and the Stop and keep and Discard buttons under it share one column (`.calib-stage`) that is pinned
    (`position: sticky`) where the dialog scrolls, with the measures in the column beside it; the picture's box
    takes the picture's shape from the size the backend sends (`--calib-aspect`) and is no taller than
    `--calib-room`, the window's height less what stands above and below it, and a dialog that holds a live take
    is drawn larger (`.calib-modal:has(.calib-live)`). Focus the recorder or the headset dialog moves by itself is
    moved with `preventScroll`, since a browser that scrolled the stop button into view took the picture out of
    it. That the whole picture is in view at a given window size is a matter of layout, which the tests cannot
    see: they check the structure, the pinning rule and the focus calls. The list of
    how to record is hidden while a live guide leads. A take's start, its being kept and its being discarded make
    a sound (`calibrationCues.ts`: spoken where the browser has a voice, tones where it has none); a checkbox
    under the buttons switches the sounds off, kept per browser in `localStorage` under `egocap.calibrationCues`.
  - *The take that holds the recorder* (`WaitingTake.tsx`). An interrupted take keeps the recorder from starting
    any other, and the recording page's Recover and Discard for it are behind a tool's dialog. The page provides
    its pending takes and its two commands around every tool (`PendingTakesContext`, the same
    `PendingTakeControls` End of day is handed), and the take recorder and the Glove calibration tool draw the
    open session's take with them wherever they offer a start: `PendingTakeActions` for the buttons and the
    backend's note, `DiscardTakeDialog` for the question, `TakeResultBody` for what became of a take resolved
    there. Escape over the question keeps the take and does not reach the tool under it, and the take keys do
    nothing while it is open.
  - *Controller–glove offset* (`GloveOffsetDialog.tsx`, `GloveLabeler.tsx`): record a take, click the true
    fingertips on sampled frames, fit, install. The labelling step says which description of the head camera the
    hands are projected with: the corrected picture's for a take recorded corrected, else the camera as calibrated.
    Before any click, a band across the top of the labelling surface shows the session's `warnings` as sent and
    the instruction to check that the controller axes sit on the real controllers. The Fit card shows each
    hand as one block: on its face the hand's name, its state (the backend's word for the fit: **Good** for
    `pass`, **Needs more** for `review`; the page judges no fit itself), how firmly the clicks hold the
    fingertips (`fingertip_sigma_mm`, with what an install needs; once that is met, the figure the backend's
    `held_by` names as the one that holds the fit, beside what a pass needs of it) and at most one sentence on what to do next,
    which for a fit is the backend's and names the first requirement of a pass that is not met; behind its
    Details, closed by default, the clicks placed, the fit's error with the clicks and frames it rests on as
    the backend counted them, how differently those frames show the hand and how well the fit predicts frames
    left out of it (`view_turn_deg`, `view_distance_ratio`, `held_out_px`, each beside what `pass_needs` says a
    pass needs), and the offset the fit left. A hand that
    may still be turned by hand has its Roll and Swing buttons in its block. One line under the card's title
    says where the fit starts: from the installed offsets, from how a controller is usually worn, or that the
    installed ones could not be started from (by the overview's list of files); where the
    session warns of its offsets, the warning is the only statement. Install is held, with a sentence beside
    it, while a hand that has a fit holds a click the dialog has not seen fitted (`fitOutdated`). An install
    whose file went in while the calibration log could not be written (a 503 that carries `installed: true`) is
    shown as installed, with the backend's sentence beside it.
  - *Glove calibration* (`GloveCalibrationDialog.tsx`, `glovesApi.ts`) runs the glove maker's own calibration
    for the operator. Every call names the page's operator, and each reply is the state as it stands for that
    operator. Opening the tool has the operator's files looked for (`POST /api/gloves/operator`) and changes
    nothing about capture, which runs with the files of the operator whose take was last asked for. Before a
    calibration the tool shows the operator by name, never in the form the name is written into file names; the
    operator's two files as the backend names them, and whether there is a pair to load (*found*, or *none to
    load*); the two in use and the operator they are in use for; and the backend's sentence for whatever stands
    in the way, for files that stay loaded although the capture server could not say what it has or that changed
    in the folder since capture loaded them (`note`), and for what the backend is doing about capture. While
    capture runs for another operator the tool says so and, where this operator's pair was found, when it is
    loaded: *Capture runs with Sam's glove calibration. Alex's is loaded when Alex next records; the cameras and
    tracking restart for it.* While a calibration runs, the step in hand
    is the one large line, in the glove software's own words (`step.instruction`), with the glove, the step's
    number and name; Ready sends that step's `token`, and nothing starts by itself. A step the backend names in
    the station's own words (`step.title` other than `step.software_title`, see `glove_step_words.py`) is led by
    that name instead, with *The glove software says:* and the software's instruction under it. A timed step shows the
    seconds left and a meter. Both gloves' steps are listed as far as the software has offered them; a step still
    to come is counted, not named. Once a calibration has ended the tool leads with the backend's sentence for
    how it ended, and says *The cameras and tracking are back.* only while a capture session runs
    (`capture_running`). Until then it shows the backend's account of capture (`capture`), which carries the
    reason while a start is asked for again, or *The cameras and tracking are not running; the page's status line
    says why.* when the backend gives none. The dialog reads the state about twice a second with the
    calibration's id, which is what keeps the calibration going on the backend. It asks before it closes over a
    calibration it started, then cancels it, and cancels it too when the page itself goes away (`pagehide`, with
    `keepalive`). Focus is handed to Ready when a step waits and focus rests on the dialog, never to Start or
    Cancel. For a new operator the tool says, over Start, whose name a calibration is saved under
    (`newOperatorHint`), lists the steps under "Before you start" (`newOperatorSteps`: the first take only where capture loads glove
    calibration), and on the
    saved screen says what to do next (`savedHint`): record a first take, which loads the calibration, or
    nothing more where capture already runs for that operator. `s` presses Ready, and on the first screen of an
    opening that has followed no calibration the button that starts one, and `a` presses Cancel, through
    `useTakeKeys`; `w` is taken and does nothing, since the backend has no call that ends a step early.
  - *Rectification* (`RectificationDialog.tsx`) chooses how each camera's picture is corrected. Above the cards it
    shows the listing's notes on the station as sent (a plan file that cannot be understood, a launcher's report
    that could not be read, a run started with rectification switched off, a backend with no report of the camera
    streams, a role the launcher took another camera for). Each camera role has a card: the calibration the
    correction rests on (lens model, error, date) or why there is none, the sizes the camera bridge receives and
    publishes (with the size the correction is made at, for a stream with an oversample), the correction this run
    applies (its stated camera matrix, when the run was started from one) and whether it is what is saved and
    built from the calibration installed now, that the camera bridge does not carry the camera when it does not,
    the planner's warnings for the choice that is saved and switched on, its refusal of that choice
    (`plan_problem`, with every control left in place), and the controls: on or off, output width and height, a
    balance slider from "only pixels the camera supplies" to "the whole field of view", the field-of-view scale,
    the oversample, the view (fitted from the balance and the scale, or a stated camera matrix entered as fx, fy,
    cx and cy, which a pasted row of four numbers or a whole 3 × 3 matrix fills) and allow borders. Under a
    stated matrix the balance and the scale are held. *Preview* sends the card's values and shows the picture as
    received with the area kept outlined, the corrected picture at its published size, the planner's figures
    (with the size the correction is made at, above an oversample of 1) and warnings, the oversample the planner
    suggests when that is above the one previewed, with a button that takes it, and whether the picture is live
    or from a recorded take; a plan the planner refuses is shown in its own words and the earlier pictures are
    cleared. One preview per camera is on its way at a time, and an answer for values the operator has moved
    on from is never shown. *Save* sends every role's plan in one request, a switched-off role with its values and
    `enabled: false`, and is held, with the reason, while a value is invalid; while the plan file cannot be
    understood it is offered with nothing changed, since saving replaces the file. Saving changes no picture of
    the run in progress: the camera bridge applies what is saved when the capture stack is next started. The
    dialog says that a saved choice takes effect then only for the cameras the backend says it waits for
    (`restart_needed` on each camera), naming them, and never for a camera the bridge does not carry. Recordings
    then hold the corrected picture and say so. Closing over unsaved choices asks "Discard unsaved changes?"
    first.
    Above the cameras' cards the tool has a *Recorded takes* card (`TakeTools.tsx`): the backend's corrected copy
    in a line, while there is or has been one, and *Choose a take*, which walks the folders of the recording
    output newest first and opens a take: a kept one, or one the capture checks marked bad, which the list
    names as flagged or quarantined (the listing's `outcome`), which can be looked through, and whose copy
    the backend refuses in a sentence the screen shows beside the button. A
    take that still waits to be recovered or discarded is listed as a folder that cannot be opened. On a
    station that left the recordings browser switched off
    (`EGOCAP_RECORDINGS_ENABLED`) the copy's state carries the backend's sentence for it (`browsing_off`), and
    the card shows that sentence in place of *Choose a take* and lists nothing; until the backend has said
    which it is, the card offers no list. An open take's screen (`TakeInspection.tsx`) takes the place of the
    cards, which stay mounted and keep their controls; *Back to the cameras* and Escape return to them, with
    focus back on the control that led there. The screen shows one line on what is shown (the backend's
    `headline`), the camera and which of the station's cameras its video is from, and up to three views of one
    frame, named in words: as recorded, undistorted to the lens's whole view with the stored part outlined, and
    in the stored framing. A view the backend cannot make shows the backend's sentence where its picture would
    be. A slider steps through the frames (the arrow keys one frame, Shift with an arrow ten, Page Up and Page
    Down one second, Home and End the ends), with the frame's number and time beside it and the views' figures
    with units under it. One frame request is on its way at a time, and only the newest frame asked for waits,
    so dragging the slider queues nothing. For a take recorded as received the screen holds the stored framing's
    controls, which the views follow, and the *Corrected copy* card: the videos to correct with their roles, the
    encoder and its quality, and *Write a corrected copy*, held with the reason beside it for what the backend
    would refuse. Among those reasons are the backend's own sentences: why an encoder cannot run on the backend's
    computer, and why a take's copy has no place (`copy.problem` of the take's description, for a take that lies
    in no session folder or whose copy's folder is a link). The quality is a text field read as it is written:
    only a whole number in plain digits within the encoder's range is sent, so a sign, a space, a leading zero or
    an exponent holds the button. The copy is the backend's job: the dialog reads it when it opens and every
    second while it is being written (`useCopyJob`), and shows its message, a bar, *Cancel the copy*, and how it
    ended. The calls and their types are in `takeApi.ts`.
- **End of day (dialog).** Opened from the rail's last step (`WrapUpDialog.tsx`); it always shows today for the station
  in use and needs the control token. Top to bottom: the takes waiting to be recovered or discarded, when there are any;
  upload's card; the day's takes by outcome, with the takes of practice batches in a tile of their own and in none of the others; the station's active and down time, the stretches that blocked it, and a notes field;
  each session with its takes (outcome, with "Practice:" before it for a take of a practice batch, duration, task, studio once any take has one, operator, what was wrong,
  and whether it was uploaded, in the backend's own words for the column), a form that corrects the task of one
  take or a range, and a form that corrects the studio the whole session is labelled with; *Save report*, which
  writes the report on the station and names the files. The report itself is never uploaded.
  - *Upload* (`UploadDayCard.tsx`). Opening the dialog changes nothing. Each successful *Save report* sends
    `POST /api/upload/end-of-day`, after the report is on disk; a save that failed sends nothing. With "Upload
    automatically" on, the backend then ends the open batch so that it is uploaded. Before the save the card
    shows the status's `end_of_day` sentence (what saving will do, or nothing when it will do nothing), and
    afterwards the answer's `ended_sentence`. While a take is being recorded the backend refuses, and the card
    shows its sentence with *Try again*, which sends the command alone. The card then shows the state line and the batches
    as the Upload tab does, offers Pause uploading, Carry on and Upload now, and *Open Upload* leaves for the
    Upload tab (after the question about unsaved notes, when there are any). It opens no form and starts no test.
  - *Takes waiting for a decision* (`PendingTakesCard.tsx`) lists every take of the recording snapshot's
    `pending_takes`, not of the report: the open session's and those of earlier sessions, of any day. Which takes wait
    is the backend's to say. A row is marked *Pending*; *Rejected, data kept* for a take of the open session that a
    failed integrity check left on disk, which the report counts as rejected; *Left alone* for a record neither
    command is offered for; or *Unknown* for one the page could not read. After a backend start the rows of earlier
    sessions arrive a few seconds after the first snapshot. Each row says why the take waits and what Recover would do, and has the
    same buttons as on the recording screen, with the same question before a discard. What became of a take resolved
    there is shown under the rows, and the report is read again.
  - The outcomes are kept, flagged, quarantined, rejected, discarded and pending, each counted on its own, and the
    take being written while there is one. A rejected take says whether its media was removed or its data kept. A
    take's row writes out every reason the backend gave, and its warnings open from the row. An outcome the page
    does not know is listed under the backend's own word, never added to a known kind. A take record the day does
    not count (one that cannot be read, or one of a session folder copied by hand) is a line over its session, and
    so is a session whose records cannot be listed at all.
  - A session with any take routed into a group shows where each take is recorded, since a routed take is numbered by
    its slot in its group and an unfinished one by its place in the session; with more than one group the correction
    also names the group it changed.
  - The studio form says what the takes are recorded as and that only the label changes: "the files stay where they
    are", and for a routed group "in the folder they were recorded under". A correction the backend refuses, or
    could not write, is shown with its sentence after "Not corrected:": that nothing was changed, or which takes say
    the new studio, or carry the new task, now. When the reply to either form lists labels a failed correction left
    changed (`left_changed`, carried by `CorrectionRefused` in `dayReportApi.ts`) the report is read again, so the
    table shows what the recording holds. A form that was sent is empty again, which disables its button: focus
    moves from the button to the form's first field, so it does not fall out of the dialog.
  - A correction refused over a take that waits says so with the name of the card above (`... must be recovered or
    discarded first, under Takes waiting for a decision: ...`). The take is resolved there and the correction sent
    again; what was typed is kept. When the last waiting take is resolved its card leaves the dialog, and the focus
    its button held is put on the dialog itself rather than falling to the page behind.
  - Notes come from the day report and are saved for the station they were typed for: if another station is in use by
    then the save is refused, the dialog says "The station in use changed; reload the report." and keeps the draft, and
    after *Reload* it is saved for the station the report now shows. Each opening starts from a fresh report, so while
    notes are unsaved or a correction is half typed, Escape, the backdrop and *Close* ask "Discard unsaved changes?"
    instead of closing.
- **Status strip (under the bar).** The station in use, its uptime chip, and the capture headline. The chip
  (`UptimeChip.tsx`) is read-only: the backend logs by itself when the station could record. It reads `Ready`,
  `Recording`, or `Down` with how long and why, and once the day has a take the active and down time and the number of
  blockers follow it. It is read every fifteen seconds, and at once when the recording phase, the readiness reason or
  the number of takes of the batch changes, so it does not lag the bar above. It is read without the control token, so it never
  carries the day's notes, and after a change of the station in use it shows nothing until that station's own
  uptime has arrived.
- **Camera stage (middle).** It takes every pixel the bar above and the dock below leave. The main camera (the one
  assigned the ego role, otherwise the one named `head*`, otherwise the first) takes the left two-thirds and the others
  stack on the right, in the order the session lists them; each tile carries its name and measured / advertised Hz and
  latency on the picture, and in a small tile that caption wraps onto further lines inside the tile. A picture is
  never cropped, so a tile shows black beside or above it where the tile's shape differs from the camera's. The
  stage is filled when its shape is that of the pictures laid side by side as the tiles are (the main one large,
  the others stacked beside it); a narrower main column (a wide side panel) leaves black above and below the
  pictures, a wider one beside them. A live take puts a red frame around the stage.
- **Control dock (bottom).** Record / Stop-Save / Discard are large; an unset operator or control-token field leads the dock,
  and once set shrinks to a quiet line. The dock hides the recording panel's own header and status line, since the bar
  above shows them, and the panel draws the last take's outcome above the cameras, not here.
  The control token is typed into a text box drawn as dots, in no form element and with no name (`secretBox.ts`),
  so a browser does not take it for a login and offer to save it; what is typed stays in the box, never in the
  page's markup, and the box is emptied as the token is set. The cost of a text box: a screen reader may read
  out the characters typed into it where it would not for a password box, and an input method sees them; unlike
  upload's key, the token is typed and not pasted. `secretBox.ts` is the one place a secret's box is built:
  upload's key boxes take the same attributes from it. The recordings browser is a page of its own
  (`../recordings_frontend`) and still signs in through a password box in a form.
- **Side panel (right).** Open until the operator closes it: the hand view on top while it is switched on, then the 3D
  tracking view, then the raw tracking tables and session details (Details scrolls inside itself, so it and the 3D
  view are never pushed off the screen; with the hand view above them a short window has no room for all three, and
  the side panel scrolls to Details instead). The session details list the capture server's own cameras with
  their state; cameras that arrive over LiveKit are not in the capture status, so they are counted and named in
  one line that points at the camera tiles and the Devices checklist for their state.
- **Closing the side panel.** The button at the top of the divider, *Close side panel*, takes the panel and the
  divider out of the page, and the cameras, the status bar and the controls take the full width. The same button
  stays as a slim tab down the right edge of the page, now *Open side panel* (`SidebarToggle.tsx`), and a status
  line tells a screen reader what happened. *Show the side panel* in Settings, Display, is the same
  switch. The choice is remembered in this browser (`sidebarOpen.ts`, `localStorage`, open if storage is blocked), and
  so is the width while the panel is closed. The hand view's own setting is separate and is not changed by it.
  - The panel's content is in the page only while it is open, so a closed panel draws nothing and the 3D view holds
    no connection. The cost is that the 3D view starts again on opening, at its default camera position, and the
    disclosures under Details are collapsed again.
  - There is no keyboard shortcut for it. The recording shortcuts are single unmodified keys (a start alone is
    its key pressed twice) that act whenever no text field has focus, a take in progress included, so a further key would rearrange the screen on a slip of the
    finger; the button is reached with Tab and pressed with Enter or Space.
  - Space stays the voice shortcut after the button is clicked. Clicked with a mouse or a finger, in either state,
    the button gives focus up, so the next Space switches voice commands and does not undo the click. Reached with
    Tab, it is a button like any other: Enter and Space press it, focus stays on it, and voice is left alone until
    focus moves off it.
- **Resizing the side panel.** **Drag the divider** between it and the main column
  to choose its width -- pulling left widens the panel and narrows the cameras, status bar and controls, and the other way
  round. The divider also works from the keyboard (focus it, then Left / Right arrows, Shift for bigger steps, Home / End for
  the limits) and double-click resets it. The width is clamped between 400 px and 1000 px and never leaves the main column
  under 560 px; it is remembered in this browser (`localStorage`, silently the default if storage is blocked). The status
  bar rearranges itself by the main column's width, not the window's: the chips drop to their own row when it is narrow,
  and the saved count and last take to a row under the task when it is narrower still. On a window under 900 px
  there is no room for two columns, so the panel goes below the page and the divider is hidden; the open/close button
  is then a bar across the page above the panel.
- The 3D view's iframe is never narrower than 640 px: Viser switches to a layout that hides its scene at 576 px and below, and
  crashes its own page when resized across that breakpoint.

## Not yet verified on hardware

The following were seen in this page's tests against scripted backends, and in a browser against the mock capture
server only:

- The *Required tracking devices* boxes, the failing rows they cause and the Station tab's warning for a ticked
  device the capture session does not report: no real headset, controller or glove. A row is named as the Station
  tab names it only for a device the station requires; what a real session calls its other devices was not seen.
  A degraded or switched-off device was never seen from the mock, which reports only connected or unavailable,
  so a ticked device that is connected with nothing to send was seen holding recording in tests only.
- The check card's new figures and sentences (the implied camera offset and lag, why there is no verdict yet,
  the lag that was not tested): seen with the backend's check run over rendered boards and its answers
  replayed. On the mock, whose pictures hold no board, none of them appears.
- The LiveKit preview report: the room and the video element are scripted in the tests, and no LiveKit server was
  run, so a camera has not been seen to pass.
- The live check of the installed calibration on Set up: the mock's pictures hold no board, so in a browser only
  its "board not found" state and its refusal of a picture of another size were seen against the running backend.
  Its other states were seen with the backend's check run over rendered boards and its answers replayed to the
  page. No real camera, board or headset was used. For a camera in the video room, the card's sentence and the
  lines it shows while the backend joins were seen with the backend's answers replayed: no room was run.
- The *Picture size changed* note, against the mock's one picture size.
- The Station tab's questions before the station in use changes, a confirmation sent with its camera, the
  replies of a change the backend could not finish and the forecast's questions about a file that names no
  camera, with both answers: seen in this page's tests over an in-memory registry (`settingsTestDoubles.ts`) that
  answers by the backend's rule and in its sentences (`asks`, "stay" and "follow" included; a file whose `camera`
  entry is not a camera's name is not modelled), and over the page's real request code with `fetch` recorded. They were not seen
  against a running backend, and no real station's files were moved.
- **The Rectification tool's take screens** were driven in a browser against the backend over the mock
  CaptureServer, on synthetic takes: a drawn scene through the test suite's synthetic fisheye. No take a station
  recorded was looked through or copied from the page, so how the three views read on real pictures, and how a
  step of the slider feels on a station's long takes, is not known. See
  [`../CALIBRATION_TOOLS.md`](../CALIBRATION_TOOLS.md), "Not yet verified on hardware".

## Status presentation

`derivePresentation` (`frontend/src/App.tsx`) is the single source every
component (hero, inventories, live region) reads its tone/headline from, so
they can't disagree about what's on screen. It never reports positive
status from a stale or `terminal` response: a response older than the
polling deadline is shown as delayed/stale rather than trusted, and a
`terminal` response always renders its stop/error state rather than
whatever `running`/`status` happened to hold last.

While the backend itself keeps capture from running, the status line says so in the backend's words, which name
no operator: *Connecting to capture server — capture is restarting to load the operator's glove calibration*
while it restarts capture for a take of an operator whose glove calibration is not the one loaded, and *Capture
unavailable — the gloves are being calibrated, so the cameras and tracking are paused; they come back when it is
finished or cancelled* while a glove calibration runs. While capture the backend asked for is being asked for
again, the reason follows: *capture is restarting to load the operator's glove calibration; the capture server
cannot be reached; trying again*. Once the session of a restart has come to run, a later loss of capture is not
shown as that restart: *capture ended and is being asked for again; …; trying again*, with the reason. Capture
lost before the backend has asked for any (the attempt it makes at startup) is not asked for again, and the
status line stays on its ended state. Entering an operator's name changes nothing about capture: a take that is
asked for is what makes its operator the one capture runs for, and Record, refused while capture restarts, is
pressed again. Another operator's Record is refused meanwhile, and until capture has run for 3 seconds, with the
backend's sentence (*capture has only just come back; record again in a moment*). The operator refused first is
then served first, and others are told so for 5 seconds at most (*a take that was asked for before this one is
served first; record again in a moment*).

Not yet verified on hardware, for the gloves on this page:

- The Glove calibration tool was run against CaptureServer's mock acquisition and a scripted stand-in for the
  glove maker's calibration program. The steps it showed were the stand-in's; the glove software's own steps,
  their wording and how long they take were never seen.
- A glove that refused its file was shown from stood-in replies only: the mock cannot produce one.
- How long the status line reads *Connecting to capture server* when capture restarts for a take of an operator
  whose glove calibration is not the one loaded, and whether the headset joins the next capture session by
  itself, was seen on the mock only, where a restart takes about 10 ms, or about a second to stop and a second
  to start with the mock slowed down. The first Record of such an operator is refused meanwhile, and the batch
  ends.
- How long an operator's Record is refused while others record at the same station has no fixed bound, and
  Record waits for the calibration folder, 5 seconds at most; both were seen with the mock and stand-ins only
  (see [`../CALIBRATION_TOOLS.md`](../CALIBRATION_TOOLS.md#not-yet-verified-on-hardware)).
- A capture session that does not come up again at once, or that ends after it was accepted, which the status
  line and the tool then show with the reason and *trying again*, was produced only with the mock's faults.
- A status line that stays on an ended capture because the run's first capture attempt ended, which is not asked
  for again while every later one is, was seen with the mock only.

## Setup

```bash
npm install
```

## Development

A CaptureServer must already be listening before the backend starts --
either the real one or `uv run python -m capture_server --mock` (run from
`egocap/`). The backend owns the connection to it and makes one attempt at
backend startup; this page's Refresh button never starts, stops, or restarts
it. At a station with gloves the backend starts another capture session when
a take is asked for by an operator whose glove calibration is not the one
loaded, when the calibration of the operator in use is found changed, and
when a glove calibration ends, and asks again for a session it asked for
that way when that session does not come up or ends by itself; the attempt
made at startup is not asked for again (see
[`../backend/README.md`](../backend/README.md#gloves)).

```bash
# From egocap/ -- starts the backend against EGOCAP_CAPTURE_SERVER_URL
# (default ws://127.0.0.1:8082; a mock CaptureServer on that port works too)
uv run uvicorn egocap_web.app:app --app-dir backend --port 8000

# From egocap/frontend/ -- Vite's dev server, proxying /api to the
# backend above (see vite.config.ts; the proxy target is 127.0.0.1:8000,
# so the backend must use that port in development)
npm run dev
```

Fixed defaults the backend starts with, set in `backend/egocap_web/config.py`'s
`CaptureStatusConfig`:

| Setting | Default | Override |
| --- | --- | --- |
| CaptureServer URL | `ws://127.0.0.1:8082` | `EGOCAP_CAPTURE_SERVER_URL` |
| Station label | `Station 01` | the station YAML's label, see below |
| Profile label | `Headset and hands` | fixed |
| Sources | head, controllers, hands | fixed |
| Cameras | none requested | the station YAML's `video_sources`, see below |
| Plugins | none | `EGOCAP_CAPTURE_PLUGINS`, a comma-separated list of plugin names (case-insensitive); only `manus` exists today, so `manus` requests glove hand tracking. An unknown name stops the backend at startup. |
| Manus datasets | human | `EGOCAP_MANUS_DATASETS`, a comma-separated list of `human`, `sensors`; `human,sensors` also sends and records each glove's raw fingertip sensors. Used only with the `manus` plugin. |
| Tracking sources | head, controllers, hands | `EGOCAP_CAPTURE_SOURCES`, a comma-separated list of `head`, `controllers`, `hands`, or `none` for a cameras-only session that needs no headset and no IsaacCapture (it cannot be combined with `EGOCAP_CAPTURE_PLUGINS`). |
| Preview sample rates | 10 Hz cameras, 10 Hz tracking | `EGOCAP_CAMERA_SAMPLE_HZ`, `EGOCAP_TRACKING_SAMPLE_HZ`: how often the page is sent camera frames / tracking samples (positive Hz). Raise to the capture rate (e.g. `60`) to see the native feed; every viewer pays for each sample. |

Optionally, `EGOCAP_STATION_CONFIG` points at a deployment station YAML (see
`backend/egocap_web/station_config.py`, and the shipped
`recording/egocap/stations/ego_stations.example.yaml` template) that seeds the station label, the
initial task instruction, the configured operator name, the recording output root, and the
cameras requested from CaptureServer (each `video_sources` entry's `name`/`type` becomes one
client camera selection) at startup. Each `name` must match one of the names the running
CaptureServer instance actually knows about (its own `--camera` list, mock or real) -- an unknown
name rejects the whole capture session, not just that one camera. Unset, the backend keeps today's
configuration-free development workflow; a configured-but-invalid file blocks new recording AND
requests no cameras at all (capture preview goes empty too, it is not unaffected), with a reason
shown in the UI, never a silent fallback.

The configured operator name never auto-commits an active operator -- that always requires the
operator's own explicit "Set operator" click. Whether it even prefills the entry field's draft
text is controlled separately by `meta.auto_fill_operator_name` (off by default): an unconfigured
or explicit-false station always starts with an empty draft.

## 3D tracking view

The page shows a Viser 3D view of the tracked head, controllers and hands, embedded as an iframe under the episode
controls. It is on by default, and runs inside the same backend process as a separate Viser server with its own
port; `EGOCAP_VISER_ENABLED` is an advanced setting for a deployment that wants it off.

| Setting | Default | Meaning |
| --- | --- | --- |
| `EGOCAP_VISER_ENABLED` | on | `0`, `false`, `no` or `off` turns the view off; an unrecognized value is rejected, not silently treated as on |
| `EGOCAP_VISER_HOST` | `127.0.0.1` | Address Viser binds to. Viser has no authentication, so only bind a non-loopback address on a trusted network |
| `EGOCAP_VISER_PORT` | `8085` | Port Viser binds to; the page is told the port actually bound |
| `EGOCAP_VISER_PUBLIC_URL` | none | The browser-facing URL to embed (use this behind an HTTPS reverse proxy, which must forward Viser's HTTP and WebSocket traffic and allow framing) |
| `EGOCAP_VISER_DEVICE` | `pico-4-ultra` | Which shipped VR device set to draw: `pico-4-ultra` (headset and controllers), `pico-4` (its controllers, generic headset) or `generic` (generic headset, controller axes). An unknown name stops the backend at startup. When the capture status names the headset (for example "Pico 4 Ultra headset"), the view switches to that device's models on its own |
| `EGOCAP_VISER_HEAD_MODEL`, `EGOCAP_VISER_HEAD_MODEL_SCALE` | the profile's headset, `1.0` | A different head model file (used for every device) and its fixed scale |

```bash
# From egocap/ -- backend with the 3D view turned off for this run
EGOCAP_VISER_ENABLED=0 uv run uvicorn egocap_web.app:app --app-dir backend --port 8000
```

- With the default loopback bind the view is offered only to a browser on the same machine; for a remote browser set
  `EGOCAP_VISER_HOST` (for example `0.0.0.0`) or `EGOCAP_VISER_PUBLIC_URL`, otherwise the page says the view is unavailable
  and why.
- Models ship in `assets/viser/` (see `assets/viser/NOTICE.md` for sources and licenses): a Pico 4 Ultra headset
  and controllers, Pico 4 controllers and a generic headset. They are plain files in the source tree; deployments must
  provision that directory with the application. The view's `diagnostic` always says which device's models it is
  showing (`models: Pico 4 Ultra`), so a stand-in is never mistaken for the real hardware.
- The hands are drawn from the reported tracking-space joints as they arrive; controller models follow the grip pose.
  Each glove keeps its side colour (blue left, orange right) and shades every finger from a dark knuckle to a pale
  tip, so finger direction and curl read at a glance. Tracking space is `session_floor`, so the view draws a floor slab
  and grid at y = 0 (1 m sections, 0.25 m cells) and small axes at the tracking origin.
- The **Normal / Large / Full screen** buttons above the view change its size. Normal is inline in the column, Large
  is a centred pop-up over a dimmed page, and Full screen fills the window. Close with the Close / Exit full screen
  button, by clicking outside the pop-up, or with Escape (Escape typed inside the iframe never reaches the page, so use
  the button after clicking into the view). Changing size never reloads the iframe, so the orbit camera is kept, and
  the size is not remembered across page loads.
- Viser draws its own control strip down the right edge of its page and 0.2.x cannot hide it, so the page makes the
  iframe wider and crops that strip (see `.pose-viser-viewport` in `src/styles.css`). The cropped controls can still be
  reached by keyboard from inside the iframe. Reset view reloads the iframe, which returns the camera to the default
  position. Recording shortcuts work only while the page itself has focus: after clicking inside the 3D view, click
  anywhere outside it first.
- A failed or slow start of the view never stops capture or the page; the page shows the 3D view as unavailable with the
  reason.

## Hand view

The side panel leads with a drawing of both hands as the gloves report them (`HandView.tsx`), the left hand on the
left. It is there to see at a glance that both gloves are tracking and that the drawing follows the fingers. It is a
panel of its own, never drawn over a camera picture, and it changes nothing in what is recorded.

- Each hand is drawn flat, seen from the back, wrist at the bottom and fingers up, at a size taken from the hand
  itself. It shows how the fingers are bent, not where the hand is in the room: there is no floor and there are no
  axes, and a hand that is moved, turned or flipped over without bending a finger is drawn exactly as before. A fist
  is drawn at the open hand's scale, so closing the hand does not zoom in.
- The hands differ in colour and in the shape of their joints (discs on the left hand, diamonds on the right), and
  each half is named under the drawing. A glove that sends nothing leaves a dashed outline and the words "No data
  from the left glove" (or right). While there is no current tracking sample at all (none yet, the feed not live,
  or the last one stale) both halves say "No current tracking data" and name no glove. "Not enough valid joints from the left glove" means it reports, but not the wrist and
  knuckles a drawing is built on. "Left hand, some joints missing" means the hand is drawn without the joints
  flagged invalid: a dashed line bridges a gap, and nothing is drawn past the last valid joint of a finger. The
  drawing's text alternative says the same for both hands.
- **Show the hand view** in Settings, Display, switches it on and off, and *Hide* on the panel flips the same
  setting. The choice is remembered in this browser (`localStorage`) and is on until someone switches it off. Off,
  the panel is gone and the side panel is the 3D view above Details, as without it.
- It draws from the tracking samples the Details tables list (`hand_left.*` and `hand_right.*`: the 26 OpenXR
  joints of each hand, as positions in metres in the stream's reference space with a validity flag per joint), and
  like them it shows nothing from a sample older than two seconds or from a feed that is not live.
- A hand is judged on its device too. The capture session goes on sending the last pose of a glove that was
  switched off or has no current data, every joint still flagged valid. So a hand whose device the capture status
  does not call delivering (`handDevices` in `deviceHealth.ts`: connected, or degraded only because its
  calibration file was refused, the station checklist's rule for a required device) is drawn as a glove that
  sends nothing, and the Details tables read *not delivered (glove disconnected)* in place of a joint count and
  show no value for its joints. A hand the capture status reports no device for is judged on the sample alone.

How a hand is laid flat (`handProjection.ts`):

- The frame comes from three positions: the wrist and the index and little-finger knuckles. "Up" runs from the
  wrist to the midpoint of the two knuckles, "across" is the line between them with its "up" part removed, and
  every joint is projected onto those two. Joint orientations are not used: a glove passes its maker's bone
  rotations through, and their axes are not the ones OpenXR gives a tracked hand.
- Only differences and dot products of positions go into it, so the result does not depend on the tracking space's
  axes or origin. The price is that three positions cannot tell a hand from its mirror image: the side the stream
  names decides the mirroring, so `hand_left` is always drawn as a left hand.
- The size is the longest wrist-to-fingertip chain measured along its bones, eased from sample to sample. Bone
  lengths do not change as fingers bend. The scale is only ever reduced from that, and only to keep a joint from
  leaving its half of the drawing.

### What has not been checked on real gloves

The finger chains (`HAND_FINGER_CHAINS` and `HAND_KNUCKLE_ROW` in `handJoints.ts`) are the OpenXR joint order taken
at its word, and `handJoints.test.ts` holds them to a synthetic hand, not to a glove. With gloves on, each of
these takes under a minute:

- **Joint order.** Hold both hands open with the fingers spread. Each finger must be one line from the wrist to its
  tip, the joints in order along it with the gaps shrinking toward the tip, and no bone crossing to another
  finger. Then bend one finger at a time, thumb to little finger: only that finger's line may shorten, in that
  order across the drawing. Crossed bones or the
  wrong finger moving mean the glove's joints arrive in another order than the stream declares. The recorder
  converts hands by that same declared order (`recording_adapter.py`), so every take recorded with that glove is
  mislabelled: stop recording with it and check the recorded order and the source, where the glove's skeleton
  enters the stream. Do not change the tables in `handJoints.ts` to make the drawing look right. They restate the
  recorded order and change only together with the recorder's; changed alone, they would hide the fault here while
  the takes and the 3D view, which has its own table (`viser_scene.py`), keep it.
- **Which hand is which.** Keep the right hand still and wiggle the left fingers: only the left half, the one drawn
  in discs, may move. Then the other hand.
- **Thumb side.** With both hands open, both thumbs are drawn pointing toward the middle of the panel. A thumb
  pointing outward means the index and little-finger knuckles do not arrive where the declared order puts them:
  a fault of the stream like the one above, to be checked at the source and not answered in `HAND_KNUCKLE_ROW`.
- **Axes.** Turn an open hand palm up, then palm down, then point the fingers at the floor: the drawing must stay
  as it is. If it leans or flattens as the hand turns, a joint the frame is built from (the wrist or a knuckle)
  does not arrive where the declared order puts it: the same fault of the stream, checked at the source.
- **Size.** Make a fist and open it: the palm must keep its size while the fingers fold toward it.

## Voice commands (optional)

The recording strip supports hands-free voice control via the browser's [SpeechRecognition
API](https://developer.mozilla.org/en-US/docs/Web/API/SpeechRecognition) -- a fixed phrase
grammar routed through the SAME command handlers, eligibility checks and task-draft editor the
Record/Stop/Discard buttons and `t` shortcut already use; there is no second recording command
path or backend endpoint for this. The spoken command that starts a take is said once: only the S key is
pressed twice.

- Press **Space** (outside any text field) to enable voice mode, or click the Voice toggle.
  Listening stays on across utterances and recording start/stop cycles until you press Space
  again, click the toggle, or say "stop listening".
- Supported phrases: `record` / `start recording` / `begin recording`; `stop` / `stop recording` /
  `save recording` (deliberately not "done" -- too common in ordinary conversation with an
  always-on mic); `discard` / `discard recording` (opens the browser's own native `confirm()`
  dialog -- discarding is never a second spoken command); `task <text>` / `set task <text>` (opens
  or updates the task draft); `save task`; `cancel task`; `stop listening`. These act on the take
  being recorded. There is no phrase for a pending take: Recover and Discard for one are buttons, and
  that Discard asks in a dialog of the page.
- While the task draft is open, only task-related phrases and "stop listening" are accepted;
  record/stop/discard are ignored with feedback so dictated task text can't accidentally start or
  stop an episode.
- Requires a browser with `SpeechRecognition` (or the `webkitSpeechRecognition` prefix) and
  microphone access. In Chrome, by default, the recognizer sends the microphone audio to Google's
  own server-based speech-recognition service and needs internet access -- it is not local/offline
  processing, and the station's microphone audio leaves the device. The application backend itself
  only ever receives the resulting command/task text, never raw audio. If a deployment requires the
  audio to stay on-device, verify a supported on-device recognition mode before enabling this
  feature; nothing here currently makes that choice for you.
- If this browser has no `SpeechRecognition` constructor at all, the Voice toggle is simply not
  shown -- there is no separate "unsupported" message on top of that. If voice recognition itself
  then hits a real permission denial, an unreachable recognition service, or another persistent
  error, automatic listening stops and the reason is shown next to the toggle; fix the underlying
  issue and enable voice again.
- Like most browser APIs that touch the microphone, `SpeechRecognition` generally requires a
  [secure context](https://developer.mozilla.org/en-US/docs/Web/Security/Secure_Contexts)
  (`https://` or `localhost`). On plain HTTP from another host the toggle can still appear (the
  constructor exists) and then fail once clicked with a permission-denied-looking error, rather
  than an upfront "insecure context" message -- serve this page over HTTPS if voice commands
  don't work from a remote deployment.
- A record/stop/discard command's target (which batch/episode it acts on) is captured once, at
  the browser's first *interim* recognition result for that utterance -- not at `onspeechstart`,
  which some browsers fire once per listening session rather than once per utterance. A command
  that's recognized as already-final with no interim observation first (e.g. a very short
  utterance) has no target to bind and is rejected with "please repeat," the same as a target that
  changed before the command's final result arrived.

## Production build

```bash
npm run build
```

Produces `dist/`, which `backend/egocap_web/app.py` serves directly from the
same FastAPI process (`uvicorn egocap_web.app:app --app-dir backend`) once
present -- no separate frontend server in production.

## Tests and type checking

```bash
npm run lint   # tsc --noEmit
npm run test   # vitest run
```
