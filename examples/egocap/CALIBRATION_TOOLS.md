<!--
SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

SPDX-License-Identifier: Apache-2.0
-->

# Calibration tools

A station's recordings can be related to the tracked headset and hands only when the station is calibrated: each
camera's intrinsics, where the head camera sits on the headset, and where each glove's wrist sits relative to the
controller strapped to it. The tools on the recording page make those calibrations from ordinary recorded takes
and install them into the station's calibration directory. A further tool chooses how each camera's picture is
corrected into the picture of an ideal pinhole camera (rectified); the capture stack applies that choice to the
video when it starts, before the video is shown and recorded. A command-line tool runs the same camera solve
offline, writes rectified copies of takes and builds the remap table a camera bridge corrects with. A second
one measures how far each camera's frame times lag what the camera saw (see "Camera latency").

This guide is for the operator calibrating a station, and after that for whoever maintains the code. The glove
maker's own calibration (the finger tracking itself) is a separate thing, made for each operator: the Glove
calibration tool runs it from the page (see "Glove calibration"), by driving the flow CaptureServer already has
([`capture_server/CALIBRATION.md`](capture_server/CALIBRATION.md)).

## The tools

Open Settings, the Devices tab, then "Calibration tools".

| Tool | What it does | Installs |
| --- | --- | --- |
| Headset calibration | Records a take of a ChArUco board with live guidance, solves the head camera's intrinsics and its position on the headset, grades the result. Also checks the installed head camera calibration live. | The head camera's intrinsics file and its extrinsics file. |
| Wrist camera calibration | The same tool set to a wrist camera, the left or the right chosen in it: records a take of the board with live guidance, solves that camera's intrinsics, grades the result. | That wrist camera's intrinsics file. |
| Glove calibration | Runs the glove maker's own calibration for the operator: each of its steps is shown with the glove software's instruction and starts when the operator presses Ready. The cameras and tracking pause while it runs. | The operator's pair of glove calibration files, in the glove calibration folder (not the calibration directory). |
| Controller–glove offset | Records a take of both gloved hands in the head camera's view, then has you click the true fingertips on frames from it and fits where each glove's wrist sits relative to its controller. | The wrist-offsets file. |
| Rectification | Chooses, previews and saves how each camera's picture is corrected into an ideal pinhole picture. The capture stack applies what is saved the next time it starts. On a station that lets its recordings be browsed (`EGOCAP_RECORDINGS_ENABLED`) it also opens a kept take: to look through it frame by frame, as recorded and as corrected, and to write a corrected copy of it. | No calibration file; it saves the station's rectification plan, and a corrected copy goes beside the take's session. |

Headset calibration and Wrist camera calibration are one tool under two entries, each showing only what belongs
to it: its cameras, the files it installs, and a take or a solve of its own. An entry whose cameras the station
does not have cannot be opened and says so in the list: *this station assigns no camera to the Left wrist or the
Right wrist role; assign one on the Station tab to use this tool*. The backend keeps one calibration take and one
camera solve for the station, so a solve or a kept take of the other entry's camera is not taken up; a take the
other entry is recording is shown, with whose it is, so that it can be stopped or discarded.

Every tool needs the run's control token, and the tools that record a take or install a file need an operator
name as well; both are entered in the recording panel. Without what it needs, a tool says what to enter and offers
no actions. The Rectification tool asks for the control token alone: nothing it does carries a name. The name is
stored with every calibration take and every install. An install records it as the takes carry it, each run of
white space an underscore, and every install refuses a name the station's rule refuses: one longer than
`MAX_OPERATOR_LENGTH` characters or holding a control character.

The station is one physical place, so at most one calibration recording, one camera solve, one labelling session
and one corrected copy of a take exist at a time, whichever browser started them. A tool that is closed and opened again resumes; a labelling
session whose calibration or take changed meanwhile says that it is over (see "Controller–glove offset"). That
state lives in the backend's memory: a restarted backend has forgotten it, while the takes, the review files and
everything installed remain. The Rectification tool holds its unsaved choices in the page alone.

### Keys in the tools

The recording page's own shortcuts are suspended while a tool is open. On the page itself a take is started the
same way as in the tools: S pressed twice in quick succession. Record shows the key once, as `s`; *Press S twice to
start* stands under the buttons, and *Press S again to start* takes its place after the first press. A tool that
offers the same actions takes the same keys, for an operator whose hands hold the controllers, and shows each key
beside the button it presses: one letter each, with *Press S twice to start* beside the start key.

On the Record step of Headset calibration, of Wrist camera calibration and of Controller–glove offset:

| Key | Does | Button |
| --- | --- | --- |
| `s`, pressed twice | Starts the calibration take, or records again after one was discarded or not kept. | Start recording, Record again |
| `w` | Stops the take and keeps it. | Stop and keep |
| `a` | Discards the take being recorded. Nothing of it is kept. | Discard |

**A start by key is S pressed twice in quick succession.** The key is shown once beside its button, and the tool
says *Press S twice to start* there. One press starts nothing: the tool says *Press S again
to start* at the button for the short moment the second press counts, and a second press in that moment starts
the take exactly as the button does. When the moment has passed the line goes and the next press is a first press
again. A key held down does not count as the second press, and a first press is forgotten when the button is held
or goes away in between. Stopping and discarding stay one press, and a click on a button stays one click.

A key does what its button does and nothing else: it does nothing while its button is not shown or is held (a
start or an end already on its way), and a take that was kept is not discarded by `a`. A key is ignored while a
text field has focus, with Ctrl, Alt, Shift or the command key held, while a held key repeats, and while the 3D
view has the keyboard. It is also ignored while the tool is asking something: what to do with the take before it
closes over one, whether to cancel a glove calibration and close, whether to discard a take that waits. Those
questions are answered with their own buttons. Settings, Display lists the keys.

In Glove calibration:

| Key | Does | Button |
| --- | --- | --- |
| `s`, pressed twice | On the tool's first screen, starts the calibration; then, each time a step waits, starts that step. | Start calibration, Calibrate again; Ready |
| `a` | Cancels the calibration. Nothing is saved, and the cameras and tracking come back. | Cancel |

`w` does nothing there. A step ends by itself, when the glove software has read the pose or the movement, and
there is no call that ends one early. Every start is S pressed twice here too, the start of each step included:
*Press S twice for Ready* stands under the buttons while a calibration runs, the tool
says *Press S again for Ready* after the first press, and a first press made for one step is not completed on the
next. Ready still takes keyboard focus when a step waits, so one press of Enter starts the step as well. Mind that `s` on the tool's first screen starts a calibration, which pauses the cameras and tracking.
Once the tool has followed a calibration, the screen that says how it ended takes no `s`: the key that started
every step would otherwise start the whole calibration over when it is pressed once too often. **Calibrate again**
and **Try again** are pressed there, and show no key.

### A take that holds the recorder

The recorder keeps no take whose capture source it lost, and does not remove one either: a take that is stopped,
or is being recorded, while a source it needs has gone stale becomes an **interrupted** take, and waits. Until the
operator recovers or discards it the recorder starts no other take, a calibration tool's included: the tool says
*Not started: an interrupted take is waiting; recover or discard it on the recording page first*, and of its own
take that was interrupted, *The take was not kept: the take was interrupted and waits unfinished; recover or
discard it on the recording page to go on*. Devices that come back do not clear it.

The recording page shows that take above the cameras with its two buttons, but a tool is a dialog over the page,
so those buttons are behind it. A tool that records a take, and the Glove calibration tool, therefore show the
same take wherever they offer to start: *Take 3 was interrupted and is waiting*, the session it is in, the task
it was recorded for, the recorder's reason, and the recording page's own **Recover take 3** and **Discard take
3**. They are the same two commands, with the same sentences and the same question before anything is removed.
Which of the two a take is offered is the backend's to say: a take cut off while it was being written can only be
discarded; a complete one can be recovered. Once the take is resolved the tool says what became of it (*Take 3
discarded*), and its own take, or the glove calibration, can be started without closing the tool.

A take's video encoders do not stand in the way of its discard. The operator's **Discard**, of a take being
recorded or of one that waits, stops them: an encoder that has already ended, however it ended, is over, and one
still running is asked to stop, then terminated, then killed. The take is then removed like any other, and the
next take starts at once. A take that fails to start stops the encoders it had started the same way; it waits
with its own result, so the status bar and the page show *Take 3 interrupted: The take failed to start; see the
backend log* with **Discard take 3**, not the take before it.

A take that was to be kept is another matter: when **Stop and keep** finds that an encoder did not confirm it
finished the video, the file is in doubt, so the take is not saved and waits, with *A video encoder did not
confirm that it finished this take's video, so the take was not saved. Discard the take; that also stops the
encoder*. It is never offered Recover. Until it is discarded its session cannot be closed, so New batch is held
(*Discard the interrupted take first ...*) and a change of station is refused in the same words.

One kind of interrupted take may need a restart of the backend: a take whose encoder was still running after it
was killed. Its data is kept, and its row and the tool's block read *A video encoder of this take was still
running when the take was stopped. Discard the take again; if that fails, restart the backend*, with **Discard
take 3** and no Recover. The recorder tries again at that Discard, and an encoder that was only slow to die is
gone by then: the take is removed and recording goes on. When the encoder outlives the kill again, the Discard
is answered *The take's video encoder is still running after it was killed again, so the take was kept. Restart
the backend; ...*. Until one of the two ends it, Record, New batch, a tool's start and a change of station are
refused with the same advice. After a restart the take holds nothing, and its row offers Discard.

## The calibration directory

One flat directory for the machine the backend runs on: `EGOCAP_CALIBRATION_DIR`, else `<data root>/calibration`
(see [`recording/README.md`](recording/README.md)). It belongs to the backend, not to an entry of the Station tab:
every station of the tab shares it, and putting another station in use leaves the directory where it is. What a
change of the camera roles in effect does there is to move each lens file with its camera (see "When the camera
roles change"). The page's tools write nowhere else, and never inside a recording.

| File | Holds | Installed by |
| --- | --- | --- |
| `head_camera_intrinsics.json` | The head camera's matrix `K`, its lens model (`model`) and that model's distortion coefficients, the image size they were solved at, the board and the solve's error. A solve from the page also states the stream it was made on (`stream`) when the launcher bridges the camera, and one from the command line when it is told the stream. | Headset calibration, head camera |
| `head_camera_extrinsics.json` | `T_headset_camera`: the camera's optical frame in the headset frame (X forward, Y left, Z up, meters), with each hand-eye solver's result, the camera lag it was solved under (`camera_latency_s`), when the take states it the tracking latency that lag was measured against (`tracking_latency_s`), the tracking its head poses came from (`pose_source`) and what became of the head tracking during the take (`head_tracking`). | Headset calibration, head camera |
| `left_wrist_camera_intrinsics.json` | As the head intrinsics, for the left wrist camera. | Wrist camera calibration, left wrist camera |
| `right_wrist_camera_intrinsics.json` | As the head intrinsics, for the right wrist camera. | Wrist camera calibration, right wrist camera |
| `wrist_calibration_offsets.json` | Per hand, the fixed transform from the controller to the glove's wrist, and the tracking its controller poses came from (`pose_source`). The file's `note` says how a reader applies it. The command-line wrist offset tools keep their own keys in the same file and install it the same way ([`tools/calibration/README.md`](tools/calibration/README.md)). | Controller–glove offset |
| `camera_latency.json` | Per camera role (`roles`), the camera measured (`camera`), how far its frame times lag the time code it filmed (`measured_s`: the camera's latency plus the display's lag), its stated uncertainty (`uncertainty_s`), how much of a refresh period the readings covered (`spread_s` of `refresh_s`), the display lag the operator stated (`display_lag_s`, null for none) with the latency left once it is off (`latency_s`), and the run the figure was made in (`run`). | Camera latency measurement, from the command line |

**The tracking a pose file was made with.** The head camera's position and the wrist offsets are transforms between
tracked poses, right only for the poses they were made with, so both files state `"pose_source": "openxr"`. A file
that names another source reads like any other and is wrong here by a fixed transform nothing shows, and a file
that names none cannot be told apart from it, so nothing builds on either. Each reader says
*head_camera_extrinsics.json was made with another tracking source or another tool: calibrate again* of the
first, and *head_camera_extrinsics.json does not state its pose source: calibrate again to stamp it* of the
second (or the same of `wrist_calibration_offsets.json`):

- the checklist's calibration item reports the file as it reports a missing one;
- the tools' overview lists the sentence as the file's problem, and Headset calibration's Set up shows it under
  the file among those installed;
- the Controller–glove offset tool records no take and prepares no labelling against such a position, and does not
  start its fit from such offsets (see "Controller–glove offset");
- the launcher prints the sentence when the capture stack starts (as a `WARNING:` line for a file that names
  another source, as a `note:` line for one that names none), and starts all the same, since recording reads
  neither file;
- the time aligner takes no camera lag from such a position file (see "Camera lag in aligned takes").

A lens file is not asked for the stamp: a lens is the same whatever tracks the headset.

**What each file states of how it came to be.** Beside the keys above, every file these tools write carries two
more, and no key it had before was renamed, removed or given another value (`wrist_calibration_offsets.json`
included). The files are written with their keys sorted, so the two take their alphabetical places among the
others; a reader finds every key by its name:

```json
"schema_version": 1,
"provenance": {
  "producer": {"software": "egocap", "version": "0.1.0", "tool": "camera_calibration"},
  "grade": "excellent",
  "install_rule": "Intrinsics are installed only when excellent.",
  "validity": {
    "valid_from": "2026-01-02T09:15:07+00:00",
    "supersedes": {"sha256": "<hash of the file it replaced>", "calibrated_at": "2026-01-01T08:00:00+00:00"}
  }
}
```

- `schema_version` is the layout of the file. It is raised when a key a reader depends on changes its meaning or
  goes, never for an added key. A file that states a layout newer than the software reads is refused by every
  reader, by name: *head_camera_intrinsics.json is written in layout 2, and this software reads up to layout 1:
  update the software, or calibrate again with this one*. A file that states none is read as it always was. A
  layout is read however it is written: a whole number, a float with a whole value, either of them as text,
  with a sign, leading zeros, a fraction of zero or an exponent (`"2"`, `2.0`, `"2.0"`, `"2e0"`). A number of any
  length is refused in the same sentence, as *a layout far newer than any this software knows*, and never
  fails a reader. The refusal shows wherever the file is looked at: the start-of-day calibration item and the file's
  row in the calibration overview say the sentence, the glove tool shows it in its band of warnings before any
  click and starts from its nominal mounting, and the time aligner refuses the take (see "Camera lag in aligned takes"). The
  rectification tool says it for a station file it would plan with. Of a take's own lens file it says it in place
  of the corrected views (*the take's own calibration cannot be used: head_camera_intrinsics.json is written in
  layout 2, ...*), names the file with nothing else known of it, not even the camera it is stamped for, and
  leaves that camera out of a corrected copy with the sentence; the station's file does not stand in for it.
- `producer` is what solved the file: the software, its installed version, and the solver (`camera_calibration`
  for a lens or the head camera's position, `wrist_offset_fit` for the wrist offsets).
- `grade` and `install_rule` are the solve's grade and the rule it is held to, in the words the result page uses
  (see "Grades"). They are in the review copy of a solve under `runs/` as well, installed or not. The wrist
  offsets are not graded, so their `grade` is `null`; their rule is the one the tool enforces, and `evidence`
  holds what it was held against: per hand the fit's `rms_px`, `clicks`, `frames`, `at_translation_limit`,
  `fingertip_sigma_mm`, `view_turn_deg` and `held_out_px` (pixels to a hundredth, millimeters and degrees to
  a tenth), or `null` for a hand that kept the offset the station already had. A file installed before the last three were written holds the first four, and is as
  valid as it was: the rule a file states is the one its own install was held to. The block is a closed set
  whatever calls the library: a solver or a grade it does not know is refused, the rule is one line of at most
  300 characters, `evidence` keeps only the two hands and these figures, and a figure that is not a finite
  number is written as `null`.
- `validity` is written by the install: `valid_from` is the moment the file became the station's calibration,
  the same moment the ledger notes, and one moment for every file of one install (the lens and the position of
  a headset calibration say the same time). `supersedes` names the file it replaced by the SHA-256 of its bytes
  and, where that file said so in a form that reads as a date and time, when it was made, carried as that date
  in ISO form and never as the text was written; any other text there is not carried. It is `null` when the install replaced no file, and holds `null` for both when a file was
  there and could not be read. An installed file is never rewritten, since sessions hold its hash; it stands
  until the next file installed under its name, which names it here. Installing a record that is the installed
  one, apart from its validity, leaves the file as it is, byte for byte, and only notes the ledger: the file
  does not supersede itself, and what was prepared against it stays valid. The ledger's note lists such a file
  under `unchanged`, Set up says of it *... was already installed, and installing it again changed nothing*,
  and a note of nothing but unchanged files is not a calibration done that day.
- A file's history can be followed back from any copy through `history/`, as far as the tools installed each
  file. One copied back from `history/` by hand still states the validity it had, so the files that stood
  between it and its return are in the archive and in no file's chain.

Nothing in these keys names the machine: no host, no account and no path. The operator who installed a file is in
the ledger, not in the file, which is copied into every session. A file placed by hand, or made by another tool,
has none of these keys until it is replaced; installed through the tools as it is, it gains `validity` only.

Beside them the tools keep:

- `history/<YYYY-MM-DD>/`: the archive. Every file installed is copied here as `<HHMMSS>_<file name>` before it goes
  live. A file about to be replaced that is not already the archive's newest copy of it (one placed by hand, or by
  another tool) is kept first, as `<HHMMSS>_replaced_<file name>`. A second install of the same file within one
  second gets `<HHMMSS>-2`, and so on, so no copy is overwritten. An earlier calibration is brought back by copying
  its file from here.
- `.calibration_log.json`: the ledger. For each kind of calibration (`headset`, `wrist_left_camera`,
  `wrist_right_camera`, `wrist`) it holds the day, the time, the operator and the files of the last install. Files
  one operator installs under one kind on one day are listed together; another operator's install, or another
  day's, starts the entry afresh. A damaged ledger is ignored and written afresh by the next install.
- `.calibration_board.json`: the board the last camera calibration take from the page was recorded with, so the form
  opens with it.
- `runs/<YYYYmmdd-HHMMSS>_camera_<role>/`: the review files of one camera solve. `picks.json` is the frame search,
  `pick_<frame>.jpg` each picked frame with its corners drawn, `intrinsics.json` and `extrinsics.json` what was
  solved, `summary.json` the grade and the log. Nothing removes these folders; delete old ones when they are no
  longer wanted.
- `rectification/plan.json`: the Rectification tool's saved choice for each camera role, which the launcher reads
  when the capture stack starts:
  `{"version": 1, "cameras": {"ego": {"enabled": true, "output_size_wh": [1920, 1440], "balance": 0.0,
  "fov_scale": 1.0, "allow_border": false, "K": null, "oversample": 1}}}`. A role with no entry, with `null`, or
  with `"enabled": false` is not corrected, and an entry without `oversample` means 1. The file is written whole
  at each save; it is not archived and has no ledger entry. Nothing else of a rectification is stored: the remap
  tables are built at each start.

An install replaces a file by one rename, so a recorder copying it never reads half a file. Installs take turns,
whether they come from the page, from the command line or from both at once.

### When the camera roles change

A lens file lies under the name of a role and, solved from the page, names the camera it was solved for in its
`camera` key; so does the head camera's position. When the roles in effect change on the page, the backend moves
each lens file to the name of the role its camera now fills, so that every role's name holds the lens of the
camera in the role. [`CAMERA_SETTINGS.md`](CAMERA_SETTINGS.md#which-camera-is-which) says what follows, what
stays and what is refused. In this directory:

- A file that a move replaces, or takes from a role's name, is first copied into `history/<YYYY-MM-DD>/` as an
  install copies a replaced file (`<HHMMSS>_replaced_<file name>`). That is also where the lens of a camera left
  without a role is set aside when another camera takes its role.
- A lens file, or `head_camera_extrinsics.json`, that names no camera is given its `camera` key in two ways,
  each the operator's own word, and no other key of it changes. An answer at a change of hands: when its role's
  camera becomes another camera or none, the page asks whether the file was made with the camera that fills
  the role until then; answered that it was, the move first records the file as that camera's, and from there
  treats it as a file that names its camera. A confirmation on Settings, Station: the file is recorded as the
  camera's the question showed. Either way the file as it was is copied into `history/` first, as above.
  Without that answer a change of roles does not touch the file: it stays under its role's name with no
  `camera` key, no copy is made of it, and it keeps its warning. A role that had no camera asks nothing when it
  is given one. A `camera` key that holds something other than a camera's name is never written over: such a
  file is replaced by calibrating again.
- `role_change_journal.json` is there only while a move is under way. It is written once every file to be moved
  is staged under a hidden temporary name, and removed when the files lie under their new names and the roles
  are saved. While it is there no take is recorded, no change of the camera roles and no calibration install is
  accepted (the page's and `calibrate_station.py --install` alike: the store itself refuses), and the launcher
  does not start (see "What the launcher does at start"). Only a backend start ends it, before it reads a calibration file or a role, in one of these ways:
  - **Finished.** Every staged copy is there, or already in place: the files are moved, the roles are saved and
    the journal is removed. The Station tab says what the move did.
  - **Dropped.** A staged copy is gone and no calibration file had been changed yet: the journal and the staged
    copies are removed, and the files and the roles are as they were before the change. The Station tab says
    *a change of the camera roles that stopped before any calibration file was changed could not be finished
    and was dropped: the files and the roles are as they were; make the change again on Settings, Station*.
  - **Files moved, roles not saved.** The files are in place and the roles of the change can no longer be saved
    (the station that held them is gone, for one): the journal is removed, the files stay where the move put
    them and the roles stay as they were. The Station tab says to assign the cameras again; a file that names
    another camera than the one in its role holds takes until then.
  - **Left standing.** The journal cannot be read, or was written by a newer version of this software, or a
    staged copy is gone after files were changed. Nothing is touched, the journal stays, and Settings, Station
    and the launcher say what to do in the backend's sentence: for the first and the last, to remove
    `role_change_journal.json` and start the backend again; for a newer version's journal, to start that
    version's backend once. A failure that passes, such as a full disk, also leaves the journal: the backend's
    log says the cause, and the next start tries again.

  Do not remove the journal by hand unless that sentence, on Settings, Station or printed by the launcher, says
  to: with it a move is finished, and without it the staged copies are taken for leftovers and removed at the
  next start. Where the sentence says to remove it, doing so is safe. The saved roles stay as they are; every
  file the move took from its place is in `history/`, from where it can be copied back; and a file that names
  another camera than the one in its role holds takes until that camera is calibrated again.
- `wrist_calibration_offsets.json` and `rectification/plan.json` are never moved or written by a change of
  roles. `head_camera_extrinsics.json` is never moved: while another camera fills the head role than the one it
  names, it holds takes until the headset calibration is run again.

### How recordings get the files

The recorder copies whichever of these files exist into each new session and records their hashes, then copies
them from the session into each routed group. A file that is absent is skipped and takes are still recorded. A
session keeps the copies it was created with, so an install reaches the sessions created after it, not one that is
already open.

An install from the page therefore ends the recording batch that is open, as a change of station does, and says
so: the next take opens a session that holds the new files. A take being written is never interrupted for it, and a
batch with an interrupted take waiting is left alone; the install then says to start a new batch on the recording
page, and until that is done the takes recorded go on carrying the earlier files. When an install of both head
files fails on the second, the first is installed all the same: the batch is ended for it, and the refusal names
the file that went in. A file that went live before the ledger could be written is installed too: the batch is
ended for it and the tool says *head_camera_intrinsics.json is installed, but the calibration log was not updated*
(with the file's own name). An install from the command line cannot reach the recorder: start a new batch on the
recording page after it.

When the capture stack corrects a camera's video in this run, a session's files describe what was recorded, not
only the station:

| In the session | Holds |
| --- | --- |
| `rectification.json` | The record of what was done to which camera (see "What is recorded"). |
| the corrected camera's intrinsics file (`head_camera_intrinsics.json` for the head camera) | The camera of the recorded, corrected video: a pinhole camera without distortion. It takes the place of the station's file of that name. |
| the corrected camera's lens file (`head_camera_lens_intrinsics.json`, `left_wrist_camera_lens_intrinsics.json`, `right_wrist_camera_lens_intrinsics.json`) | The station's lens calibration the correction was built from, byte for byte. |

A camera the run does not correct keeps the station's file under its own name, as in a run that corrects nothing.
Unlike the station's calibration files these are required: the recorder opens no session without them, and
the tools say why when one cannot be had (see "What is recorded").

At a station with gloves a session also keeps a copy of the two glove calibration files capture runs with, as
`glove_calibration_left.mcal` and `glove_calibration_right.mcal`, with their hashes (see "Glove calibration").

Every session also carries `camera_roles.json`: the camera in each role as the session opened (`camera_roles`)
and, in a run the launcher bridges, the role each bridged stream was started as (`started_as`, null for a
stream with none). A reader takes a role's camera from `camera_roles`, and for a role left empty there the
stream started as that role, as a profile's only stream is started as the head camera. A role-named file in a
session says which lens is "the left wrist's"; this file says which camera that was, also where no video is corrected. It is recorded with its hash like the other files, is never
required, and no take is held for it. A change of the roles in effect ends the recording batch, as an install
does, so a session never outlives the roles it states. The time aligner carries the file into the aligned
session beside the calibration files, and the take tools give a recorded video its role from it before they ask
the station's roles (see "Kept takes: looking through one, and its corrected copy").

### "Require calibration files before recording"

The setting is on the same Devices tab. Off, which is the default, a missing file is a warning. On, the checklist's
calibration item fails and holds every take until the files of the roles in use exist: the head camera's intrinsics
and extrinsics, each assigned wrist camera's intrinsics, and the wrist offsets once a wrist camera is assigned. A
position file or an offsets file that is there and is not stamped with the tracking it was made with, or cannot be
read, counts like a missing one, and the item says which.

One finding fails the item whether the setting is on or off, because a take recorded with such a file could not
be told from one recorded with the right one: a file that names another camera than the one now in its role. It
is cleared by calibrating the camera in the role (for the head camera's position, by the headset calibration).
With no station in use it is judged for the Camera setup's roles, as soon as that assigns a camera, and holds a
take there too.

A lens file or a head-position file that names no camera never fails the item and holds no take, whatever the
setting and however many cameras are assigned: the item warns, in the sentence the Station tab shows, *...
names no camera; confirm on Settings, Station that it is the lens of the camera in this role, or calibrate that
camera's lens* (for the head position, *... that it is where the camera in the head role sits on the headset,
or run the headset calibration again*). Confirming there, or calibrating, clears the warning (see
[`CAMERA_SETTINGS.md`](CAMERA_SETTINGS.md#which-camera-is-which)). A file whose `camera` entry is not a camera's
name warns in the same item and is not offered for confirming: *... has a "camera" entry that is not a camera's
name, so it cannot be checked against the camera in this role and nothing is recorded in it; calibrate that
camera's lens to replace it*.

A calibration take is never held for that item, since the take is what produces the files. Everything else that
holds a take (a station camera that delivers nothing, no tracking, a full disk) holds a calibration take too.

The same setting decides for the gloves. At a station with gloves the checklist has a "Glove calibration" item
for the operator in use (see "Glove calibration"): off, an operator without a pair, or with a file that was
refused, is a warning and takes are recorded; on, the item fails, and a take is refused for an operator whose
pair is not loaded or whose glove did not take its file. The take of the Controller–glove offset tool is such a
take; the headset calibration's, which records with no glove, is not refused for it. That refusal is made as
the take is asked for and for the take's own operator, by the setting as it is read at that moment; the item
shows how things stand for the operator in use and holds no take by itself. For the gloves the setting holds a
take whether or not a station is in use. For the cameras' files it holds one only at a station in use: with no
station in use the checklist advises and holds nothing but the finding above.

## The ChArUco board

A ChArUco board is a chessboard with an ArUco marker in every white square. Its inner corners are identified one by
one, so a view that shows only part of the board still counts.

- **Default:** 14 x 9 squares, 40 mm squares, 30 mm markers, dictionary `DICT_5X5_1000`.
- **Another board:** enter its squares across and down, square size, marker size and dictionary on the tool's Set up
  step, or give `--squares`, `--square-mm`, `--marker-mm` and `--dictionary` on the command line. The page remembers
  the last board used on the station. Accepted are 3 to 64 squares a side, a square under 1 m, a marker smaller than
  its square, and an OpenCV `DICT_...` dictionary holding at least half as many markers as the board has squares.
- **Measure the print.** Measure a square and a marker on the printed board itself: a printer that scales the page
  changes both. The camera's position on the headset is solved in the board's units, so a wrong square size gives a
  wrong position. Intrinsics do not depend on it.
- **Legacy layout.** Boards generated before OpenCV 4.6 with an even number of rows carry their markers on the other
  squares. The detector tries both layouts and settles on the one that keeps finding more corners, so nothing has to
  be set; the solve's log says when it was the legacy one. The default board has an odd number of rows, for which
  the two layouts are the same.
- **Flat and still.** Fix the board to something flat and rigid: a board that bends is not the board the solver
  assumes. For the camera's position on the headset it must also stand perfectly still for the whole take. Move the
  camera, never the board.

## Lens models

A camera's intrinsics are its matrix `K` and the distortion coefficients of a lens model, and the file states which
model in `model`. The same numbers mean another lens under the other model, so nothing reads the coefficients
without it.

| `model` | The model | Coefficients (`distortion_model`) | On the page |
| --- | --- | --- | --- |
| `pinhole` | OpenCV's radial-tangential model, for an ordinary lens. | `k1 k2 p1 p2 k3` (`k1_k2_p1_p2_k3`) | *Standard (radial-tangential)* |
| `fisheye` | OpenCV's fisheye model, for a wide-angle lens. | `k1 k2 k3 k4` (`k1_k2_k3_k4`) | *Fisheye* |

A file without `model` is read as `pinhole` when it holds 5, 8, 12 or 14 coefficients and is refused when it holds
four: a fisheye is never guessed from a count. Rectification refuses any file that does not state its model.

**Which model a solve uses.** On the page, Set up offers *Lens model*, preselected from the station's camera type:
*Fisheye* for `sensing_gmsl`, *Standard (radial-tangential)* for `oak_d` and for a station that names no type. On
the command line `--model` chooses it, and the default is `pinhole`. A solve of the position alone solves no lens:
it takes the model of the camera it is solved against.

**How to choose.** A wide-angle lens needs the fisheye model, an ordinary lens the standard one. A wide lens solved
under the wrong model shows it in the result: it fits worse, and its model can stop short of the picture's corners
(the last sample under "`camera`: solve a camera from a take" is such a solve).

**What a fisheye solve asks of the take.**

- **More views.** A fisheye model fits a handful of views whatever the lens, at the same error. So the solve needs
  more usable views than a pinhole solve before it runs at all, and its grade asks for more of them (see "What the
  solve does" and "Grades"). The live guide asks for the same number of views under each model, which is more than
  either grade asks for.
- **The board at the picture's edge.** The model is measured only as far from the optical axis as a corner was
  seen; beyond that it is a guess. Take the board into every corner of the picture, partly out of frame if need be.
  The live guide counts a corner of the picture as reached only once a sharp frame showed a corner of the board
  most of the way from the picture's middle to it, and the solve keeps, beside the frames it picks, the frame that
  shows the board furthest into each corner. The result says how far out the corners were seen and where the
  picture's own corners lie, and the grade holds a fisheye solve to it (see "Grades").
- **Tilt, as for any lens.** Through a fisheye the corners alone do not show how a view is tilted, so the live guide
  does not measure tilt there; tilt the camera between views all the same. The solve's grade judges it from the
  poses it solved.

## Headset calibration

One take of the board gives a camera's intrinsics and, for the head camera, its position on the headset. This
section is for both entries of the tools list that open the tool: **Headset calibration**, for the head camera, and
**Wrist camera calibration**, for a wrist camera (see "Wrist cameras" for what differs).

Before you start: the board flat, well lit and without glare, and **the headset and both controllers on and
tracked**. The recorder stores a tracking row, and with it the head pose, only while all three are tracked, and a
take with no tracking row at all is not kept. That holds for every tool and for every choice below, a wrist camera's
intrinsics included. When the position is solved, keep all three tracked for the whole take: a frame that falls in a
tracking gap longer than 0.25 s cannot be used for it. For the position, also stand where the headset keeps
tracking itself: about a meter from the board, with part of the room in the headset's view (see "When the headset
loses its position").

1. **Set up.** Headset calibration is for the head camera; Wrist camera calibration offers the left and the right
   wrist camera, of which only the ones the station assigns a camera to are listed. Choose what to solve and the
   lens model:
   - intrinsics and position, the default for the head camera: both from one take;
   - intrinsics only, which is all a wrist camera has, so that tool shows no choice;
   - position only, which keeps the installed head intrinsics. They must be installed, be for the image size of
     the take, and have been solved for the camera that fills the role now.

   The lens model (see "Lens models") is offered whenever intrinsics are solved. For a camera whose video is being
   corrected in this run the choices that solve its lens are held (see "A camera whose video is being corrected").

   **A changed picture size is said here, before anything is recorded.** When the capture session says the camera
   sends another size of picture than its installed lens file was solved at, the step shows *Picture size changed:*
   and what that means for the take chosen: for a take that solves the lens, *head_camera_intrinsics.json was
   solved on a 640x480 picture, and this camera now sends 1280x960. A solve from this take replaces it with one for
   the new size: if the size changed by mistake, set the camera's picture mode back before recording*; for a take
   of the position alone, that the position *cannot be solved against it*, with the same two ways out. It tells
   and holds nothing: the take can be recorded. Nothing is said when the size is the file's, when the session
   states no size for the camera, when the file was solved for another camera (which its row says), or for a
   camera whose video is being corrected, whose picture has the size its rectification gave it. The size is the
   one the session declares for the camera, which is the size a take records; a frame of another size is refused
   by the recorder.

   Check the board's numbers against the print. The step lists the installed files, each with when it was
   calibrated and its headline figure, and under them a line for each kind of calibration the ledger holds, such
   as *Head camera calibration: last installed by* the operator *on* the day and time.

   Beside *Continue to recording* the step offers to solve a take without recording again, and says under the
   button which take that is:
   - *Solve the last take* when a camera take was kept that has not been solved. The camera, the parts and the lens
     model on the form are set from what that take was recorded for. The backend remembers the camera take kept
     last, whatever the glove tool recorded after it, until it is restarted.
   - *Solve the last take again* once a solve has finished or failed and no newer camera take was kept.
2. **Record.** Start the recording and move the camera for 30 to 60 seconds:
   - slowly, so the picture stays sharp;
   - for intrinsics alone, close to the board and far from it; when the position is solved, from about a meter
     away, with part of the room in the headset's view;
   - so that the board reaches every corner and every edge of the picture (it may hang partly out of frame);
   - tilted and rolled between views;
   - for the position, moving and turning your head in every direction, not only side to side: nod and tilt it
     as well as turning it, while the board is in view.

   Set up's *How to move* card and the list above the recorder say the same, for what is being solved. Follow the
   live guidance described below. Stop and keep the take, or discard it. Closing the tool while a take
   is recording asks first: *Stop and keep*, *Discard* or *Keep recording*. It asks the same while a take is still
   starting; *Stop and keep* and *Discard* are then held until the take records. When the backend cannot end the
   take, *Close anyway* leaves it recording, to be ended from the recording panel.
3. **Solve.** The backend searches the take for the board and solves from the frames it picks, and the page shows
   how far it is. The tool may be closed meanwhile: the solve carries on. In a long take the board is looked for
   in evenly spaced frames only, at most 3,600 of them, so the search does not grow with the take. The video is
   still read through, so a longer take does take longer. The page has no button that stops a running solve; the
   backend's `POST /api/calibration/camera/job/cancel` does.
4. **Result.** The overall grade, which camera, lens model and take the result is of, each part's numbers and
   grade, the line on how far out the lens was seen, the camera lag when the take showed one, advice for whatever
   fell short, and the picked frames with their corners drawn. Install what the policy allows, or record again.
   After an install the page says what became of the recording batch (see "How recordings get the files").

   The backend holds one solve for the whole station, and another browser can have had a take solved since the
   result was read. An install therefore names the solve on the page and first checks that the backend still holds
   it. When it holds another, the page shows that one and says what became of the install: *Nothing was installed:
   the backend no longer holds the solve that was shown here, because another was started since. What it holds now
   is shown instead.*, or, when the solve changed while the install was on its way, that the files are from the
   solve shown now, or that they are from the solve that was shown and nothing is installed from the newer one.

### Checking the installed calibration live

Set up has a card, *Check the installed calibration*, that answers one question without solving anything: do the
head camera's installed lens file and position still predict where a board appears as the head moves? It reads
`head_camera_intrinsics.json` and `head_camera_extrinsics.json` once, when it starts, and writes nothing: no
take, no file, no ledger entry, no note of the board. The page says so before and while it runs.

It works for a head camera the capture server delivers and for one that arrives over LiveKit, which is how the
head camera the launcher bridges arrives. The backend has no picture of a LiveKit camera outside a take, so for
the time such a check runs, and only then, the backend joins the video room as a viewer of that one camera's
track; see "A head camera that arrives over LiveKit" below. The card says so before the check is started.

1. Fix the board where it cannot move, describe it in the Board card, and press *Start check*. Keep the board in
   view and hold your head still: the first five good views fix where the board stands in the world, each one
   the board's pose in the camera through the installed lens, carried to the world through the installed camera
   position and the head pose. The view in the middle of the five is taken. A picture taken while the head moves
   (its motion carries the board's place faster than 5 cm a second) is not one of the five, and the card says
   *Hold your head still for a moment, with the board in view: the check is fixing where the board stands*: such a
   picture would put the place off by the head's speed times any error in the camera's lag.
2. Move your head slowly: turn, nod, tilt, step aside. For each picture the head pose alone now says where the
   board's corners should be. The picture shows a dot on each corner seen and a ring where it was predicted, with
   a line between the two, and the card shows the distance in pixels for this picture, over the check, and at its
   largest. These pixels are shown from the first picture on, whether or not there is a verdict.
3. The card gives a verdict, *Excellent*, *Acceptable* or *Needs repeating*, once the views can carry one: ten
   views with the head at least five degrees or five centimeters from where the place was fixed, a turn of at
   least fifteen degrees in one of them, and a head that has turned about a second axis as well (the rule a solve
   has for its own views). Go on moving to keep watching it, or press *Stop check*.

**What the verdict grades.** The board never moved, so where it seems to stand from view to view is explained as
far as it can be, and each part is held against the solve's own limit for it (see "Grades"); the worst decides.

| Figure on the card | What it is | Excellent under | Needs repeating over |
| --- | --- | --- | --- |
| *Board appears to move* | How far the board's place wanders over the counted views. | 5 mm | 10 mm |
| *Board pose fits the picture to* | How well each picture's own board pose fits its corners. | 1 px | 2 px |
| *Camera appears to sit off by* | The camera offset on the headset that explains the wander best: a camera that sits elsewhere than the file says carries the board's place round with the head's turning. Held against the limits of a solved position's uncertainty. | 5 mm | 10 mm |
| *Camera lag appears off by* | The error in the stored camera lag that explains the wander best: pictures older or newer than the file says carry the board's place along with the head's motion. Held against the step a solve searches the lag in. | 10 ms | 20 ms |

The offset and the lag are found together, by least squares, with how closely the views pin each. A camera
position one centimeter off is therefore never *Excellent*, whichever way it is off, and neither is a lag that is
30 ms off, even with a head that moves slowly; the pixels alone show both, and the wander alone showed neither.
Three things follow from what the views can and cannot show:

- **One axis is not enough.** A camera's offset along an axis shows only in turns about the other two. Until the
  head has turned about a second axis the card says *No verdict yet: your head has turned about one axis only, so
  the camera's place along that axis is not tested*, and the lead says *Nod and tilt your head as well as turning
  it, keeping the board in view. The board must not move.* There is no verdict then, however large the error.
- **The offset is graded once the views pin it**: to within half its excellent limit, or when it lies beyond that
  limit by more than twice what the views leave open. Until then, unless the wander or the fit is already bad,
  the card says *No verdict yet: the views so far do not pin the camera's place closely enough to grade it.*
- **A lag shows only while the head moves.** It is graded on the same terms. A verdict from pictures that cannot
  tell a lag from their own noise (a head that was still in every picture counted, or very few views) is given
  with the line *The camera's lag is not tested yet: it shows only in pictures taken while your head moves. Keep
  moving slowly with the board in view to test it.*

The error in pixels is of everything between the board and the prediction: the lens file, the camera position, the
head tracking and the pairing of each picture with a head pose. A picture's head pose is the one at the picture's
own time, found between the two tracking samples either side of it after the camera's stored lag
(`camera_latency_s`) is taken off; the newest pose is later than the picture, and a turning head is elsewhere by
then. Pictures and tracking arrive on their own schedules, so a picture can be here before the tracking sample
after it: such a picture waits, up to half a second, until the tracking has reached its time, and is judged then.
Only when the tracking stays away for that long does the check say that head tracking is not arriving.

The check says when it cannot judge, and what to do:

| It says | When |
| --- | --- |
| *The board is not found in the picture: point the camera at it, and move slowly.* | No board in this picture. |
| *Too little of the board is readable in this picture: show more of it.* | Fewer than eight corners, or corners along one line. |
| *Head tracking is not arriving: check the headset is on and tracked.* | No head pose at the picture's time: none arrived, or the tracking has a hole of more than 0.1 s there. |
| *The headset has lost its position: look around the room until it finds it again. The check starts over from where the board stands then.* | The reader of the head track that the solve uses says the position is lost. The check also starts over when the position leaps, and again when it leaps back: the board's place is held to the stretch of tracking it was fixed in. |
| *Hold your head still for a moment, with the board in view: the check is fixing where the board stands.* | The head was moving in a picture the board's place would have been fixed from. |
| *Nothing to judge: there is no live picture from this camera.* | The camera stopped sending. |
| *Nothing to judge: this camera sends a 1280x720 picture, and the installed calibration is for 640x480, so it cannot be checked on this picture: set the camera's picture mode back, or calibrate again.* | The camera was started in another picture mode than the installed lens file was solved on (the sizes are the ones found). A camera matrix does not fit a picture of another size, and a verdict from it would blame the calibration for the mode. Set up says the same of a take under *Picture size changed*. |

and it is refused at the start, with the reason, when the calibration cannot be judged at all:

- a head camera file is missing, unreadable, was solved for another camera, or its position was made with another
  tracking source (*calibrate the headset first: ...*);
- a camera the capture server delivers has sent no picture (*there is no live picture from this camera*);
- a take is being recorded, or a recording command is under way (*a take is being recorded, and the check never
  runs beside one: finish or discard the take first*). A take that was interrupted and waits to be recovered or
  discarded is not being recorded, so a check is allowed beside it: the check writes nothing and holds nothing
  a recovery needs;
- the launcher's report of the run could not be read, so it is not known whether the camera's pictures are
  corrected and which camera matrix they are pictures of.

#### A head camera that arrives over LiveKit

The check gets such a camera's video the way a take does, through the recorder's own code: it joins the room
with a viewer's token, subscribes to that one camera's track, checks the first frame against the size the
session declares, and waits for the clock mapping the publisher's clock-sync replies give. Each picture's time
is the publisher's timestamp placed on this computer's clock through that mapping, exactly as a take records it,
and that clock is the one the head poses are stamped on (which is why the capture server must run on this
computer, as for recording). The camera's stored lag then comes off it, as for any camera. If this run corrects
the camera's video, the corrected camera's matrix is used, as above. Nothing is recorded and no file is written.

While it joins, the check says what it waits for:

| It says | When |
| --- | --- |
| *Joining the video room to see this camera.* | The room has not answered yet. |
| *In the video room: waiting for this camera's first picture.* | Joined; the camera's track has sent no frame yet. |
| *Pictures are arriving: waiting for the camera sender's clock to be matched to this computer's, so that each picture's time can be placed among the head poses.* | Frames arrive, and the publisher has not yet answered a clock exchange well enough. No picture is judged by its arrival time meanwhile. |

A room that cannot be used says so in words, and the backend does not stay in it. The way in has three stages
and one fixed sentence for each; what the video library or the video server itself said can hold anything, so
it goes to the backend's log and never to the page:

| It says, after *Nothing to judge:* | The stage that ended |
| --- | --- |
| *the video room could not be joined, so the check has no picture of this camera: check that the video server is running and that this computer reaches it, then start the check again* | The join: the room cannot be reached, refuses the token, or does not answer within 15 seconds. |
| *the video room was joined, and this camera's first picture did not come as a take needs it, so the check has no picture of it: check the camera's sender, then start the check again* | The first picture: none within 10 seconds, or one of another size than the session declares. |
| *this camera's pictures arrive, and the camera sender's clock could not be matched to this computer's, so their times cannot be placed among the head poses: check the camera's sender, then start the check again* | The clock mapping: the publisher did not answer clock-sync requests well enough. |
| *the video room was left before this camera's pictures came, so the check has no picture of it: start the check again* | The way in was given up from outside before it ended. |

Once the pictures flow, video that stops says *Nothing to judge: the check gets this camera's video the way a take
does, and could not: ...*, followed by the recorder's own sentence, composed in this project, since what stops
the one stops the other: the track was lost, went silent for five seconds, or sent a frame without the
publisher's timestamp. A camera whose timestamps are not on the publisher's monotonic clock, whose size or rate
the streams file does not state, or whose tracking comes from another computer is refused before the room is
joined, with the same lead. After any of these the status no longer says the backend is in the room.

The backend is in the room only between the start of the check and its end. It leaves:

- when the check is stopped, or the tool moves on from Set up (the page stops it);
- when no page has asked about the check for 20 seconds: the page asks a few times a second, so that long a
  silence is a page that was closed or lost its connection. A page that asks again is told *the check ended
  because the page that started it stopped asking about it*. A browser that slows the timers of a hidden tab can
  cause this; start the check again. The glove calibration's lease is the same length. A check of a camera the
  capture server delivers holds nothing between two polls and has no lease;
- when a take starts, from this page or any other: the check ends before the recorder joins the room, and a page
  still asking is told *the check ended because a take started: the two never run together*. This holds for a
  check of any camera;
- when the backend itself takes capture away, within about a second: it restarts capture to load another
  operator's glove calibration, or gives it up while the gloves are calibrated. A page still asking is told *the
  check ended because capture was restarted: start it again once capture is back*, and a check started
  meanwhile is refused with what the backend is doing (*the gloves are being calibrated, so the cameras and
  tracking are paused; they come back when it is finished or cancelled*). Capture comes back as another
  session, and a check does not carry what it gathered across it. This holds for a check of any camera;
- when a check is started again, which leaves the room before it joins it again;
- when the camera's video fails in the room, with the reason;
- when the check has run for ten minutes, its longest, whoever keeps asking: a page that asks again is told *the
  check ended after ten minutes, its longest: start it again to go on checking*. This holds for a check of any
  camera, so that a tab left open keeps the backend neither in the room nor at work;
- when the backend shuts down.

Leaving is guarded on every one of these ways. Whatever a step of the leave raises, the room is still left (the
receiver disconnects, and the source is stopped, in a `finally`), the failure goes to the log, and neither a
take, a stop from the page nor a shutdown is failed by it. A take does not wait long either: the check is over
at once, the room is given 1.5 seconds to answer the check's leave and the take at most 2 seconds in all, and a
leave that is slower finishes behind the take, which joins under an identity of its own. While no picture is
judged (the camera stopped, the board is out of view) head poses are kept for four seconds and no longer.

This is an operator's action for a bounded time. It is not the standing second subscriber the station checklist
does without (see [`LIVEKIT_PREVIEW.md`](LIVEKIT_PREVIEW.md#checked-before-a-take)): between checks and takes the
backend is not in the room.

For a camera whose video is being corrected in this run the check uses the corrected camera's matrix, as the
Controller–glove offset tool's guide does, and says so: the pictures are the corrected camera's, which the lens
file's numbers do not fit.

### Live guidance

Several times a second the guide looks at the newest live picture and the newest tracking, and says what to do
next: a verdict, hints with the most useful first, and figures with what is asked of each. The picture is the one the
capture server delivers for the camera, or, for a camera whose video reaches the recorder over LiveKit, the newest
frame the take itself is being fed; either counts while it is under two seconds old. When the position is solved,
each look also hands the guide every head pose that arrived since the last one, at the spacing the poses were
captured at, so the guide reads the head's track as the solve will. It only advises. The solve later
picks its own frames from the recorded take, and nothing the guide counted is used as data. A take may be stopped
before the guide says it is ready, and a take the guide called ready can still grade badly: how well the views will
fit, and how tightly they pin the focal length, only the solve can say.

The page asks again a short moment after each answer, so the picture in the tool follows the camera at several
pictures a second: as many as the backend can look at, and never more than one request at a time. It is a picture
of what the guide saw, with what it found drawn on it, not the camera's video: it lags by one look and is sent
shrunk, to a size a station's camera is several times larger than. The guide itself looks at the camera's whole
picture, as the solve will. A read that fails is asked again after a longer pause.

"Ready" means the take holds what the solve and its grade ask for, as far as that shows while recording. The guide
measures the views it counted with the solve's own measures, and asks for one and a half times what the solve or an
excellent grade stops at, because the solve picks other frames than the guide counted. A measure that has reached
what is asked goes on counting as enough while it stays above the solve's own limit, so a pause does not take
"ready" back.

The guide also says whether the take is getting its tracking rows. While the headset or a controller is not tracked,
the first hint names it and why it matters (*The left controller is not tracked: the recorder stores tracking only
while the headset and both controllers are tracked, and a take without any is not kept.*) and the guide never says
ready. When the position is solved, nothing is counted meanwhile, no view, no coverage and no head motion, and the
guide says so: the position is solved only from moments the take holds tracking for. A take for intrinsics alone
keeps counting, since its solve uses every frame. The tracking hint is given with or without a live picture of the
camera, for every tool and mode.

| What the guide follows | Meaning | "Ready" needs | How it reaches you |
| --- | --- | --- | --- |
| Views | Frames that showed enough of the board (a fifth of its inner corners, and at least six), were not blurred, came at least a second after the last one counted, and differ from it: the board has moved in the picture. | 30 views, under each lens model. | *Views of the board*; *Corners in view now* says how much of the board this frame shows. |
| Coverage grid | The picture in 8 x 6 cells. A cell is covered once a corner was seen in it, in a frame that was not blurred and that the solve could use: at least four corners not all on one line; under the fisheye model at least five, two of them off the board row or column that holds most. | All four corners of the picture, 80% of all cells and 80% of the cells along the edges. A corner of the picture is reached, under the pinhole model, once its cell is covered; under the fisheye model, once such a frame showed a corner of the board 82% of the way from the picture's middle to that corner (`_CORNER_REACH`). Not needed when only the position is solved. | Tinted in the picture. *Picture covered*, *Corners of the picture*, *Edges of the picture* and, under the fisheye model, *Reach into each corner* with each corner under it. Over the picture, a grid of how many views sampled each area, summed up in *Picture sampled twice*, which is shown and not asked for. |
| What the views amount to | Over the views counted, taken as the solve picks its own: the share of the picture their corners reach, and how much they differ in tilt. | 75% of the picture and a tilt spread of 0.03, which is one and a half times what an excellent grade asks. Under the fisheye model only the share of the picture: tilt is not measured there. Not needed when only the position is solved. | *Picture the counted views reach* and *Tilt between the counted views*, and hints. |
| Blur | The board in this frame is less than half as sharp as in the sharpest frame remembered that showed it at about the same size. A size remembers its frames for 30 seconds of watching the board at it; time spent at another size does not count. A blurred frame adds no view and covers no cell. A frame in which the board is not found is not judged. | | The hint *The picture is smeared: move more slowly.* |
| Head motion | Over the frames that showed the board, in the sound tracking the position can be solved from: how far the head's position has spread (its standard deviation along an axis), how far it has turned from where it started, and how its turning is spread about two axes. | A spread of 4.5 cm, a turn of about 30 degrees, and enough turning about a second axis to pin the camera's position. Not needed when only intrinsics are solved. | *Head moved*, *Head turned*, *Turned about two axes* and *Position uncertainty*. |
| Sound head tracking | Whether the headset still knows where it is while it sends poses: how many millimeters its position moved for each degree it turned over the last two seconds, against the limit under which the position counts as lost, and the seconds of sound tracking with a whole view of the board in the picture (see "When the headset loses its position"). | As many seconds of sound tracking as one and a half times the views the position's excellent grade asks for take to count. With the views a second apart that is met before the views are, unless the position was lost. Not needed when only intrinsics are solved. | The lead while the position is lost; *Sound head tracking, seconds*, *Position lost* and the *Head tracking:* line. |
| Tracking | Whether the headset and both controllers are tracked, which is when the recorder stores a tracking row. | All three tracked. | The lead, and the device chips. Under the head's figures: *Head movement is not counted while the left controller is not tracked.*, or *Head tracking is not arriving, so head movement is not counted.* when it is the headset. |

**On the page.** The recorder is laid out for someone who is watching a board, not the screen:

- **The lead**, one large line across the top: the guide's first hint as it is sent, or *Ready: enough has been
  captured. Stop and keep the take.*, or *Not ready yet: keep going.* when the guide sends no hint. Its edge
  marks which it is: keep going, nothing counts (a device not tracked, the headset's position lost), or ready.
  Without a live guide it reads *No live guidance: ... The take is still being recorded: follow the instructions,
  then stop and keep it.*, with the guide's reason in the middle.
- **The picture**, with the clock on it and what the guide found drawn in. Over it lies the grid of how many views
  of the board sampled each area: *Each area of the picture shows how many views of the board sampled it.*
- **Stop and keep** and **Discard**, straight under the picture, with their keys (`w`, `a`).

  While a take records the dialog is drawn as large as the window allows, and the whole picture, the lead above
  it and the two buttons under it are in view together without scrolling: the picture is drawn no taller than the
  window leaves room for, in its own shape. Its column stays where it is when the dialog is scrolled through the
  measures beside it, so neither the picture nor the buttons are ever at the end of a scroll, and starting a take
  never scrolls the dialog.
- **The measures**, under *Board*, *Picture*, *Head* and *Hands* (the glove take's *Left hand seen* and *Right
  hand seen*): each a name, a figure and a bar. The figure carries what the guide asks of it: *Views of the board*
  reads *12 of 30*, *Picture covered* reads *60% of at least 80%*, *Head moved* reads *3.4 of at least 4.5 cm*,
  *Position uncertainty* reads *0.9 of at most 0.67 times the board's wander*, and *Tilt between the counted
  views* reads *40% of what is needed*. Under the fisheye model *Reach into each corner* reads *at least 82% of
  the way*, with the four corners under it (*Top left 60%*, and so on). Where the guide asks nothing of a figure,
  as of the picture's figures in a take that solves only the position, the figure stands alone. A bar is drawn
  only where the guide states what the figure is held to; the page keeps no limits of its own. A bar can go down,
  and the bars step back while nothing counts. Once the tracking is split, the head's figures are headed *Over the
  longest of N stretches of tracking*.
- **The head-tracking line**: *Head tracking: tracked, its position moving N mm for each degree turned; under N mm
  it counts as lost.*, *Head tracking: lost, its position moving N mm for each degree turned; under N mm it counts
  as lost.*, or *Head tracking: the head turned too little in the last 2 s to tell whether its position is
  followed.* When the guide is given only one head pose a picture it adds *That is the coarse figure, from one
  head pose a picture: it shows only a position that stands still.* The measure *Position lost* says when and how
  often: *now; once in this take*, *12 s ago; 3 times in this take*. What a loss costs, and what to do about one,
  the page leaves to the guide's hints.
- **The devices**, as chips: *Headset tracked* or *Headset not tracked*, and likewise each controller, each glove
  (*delivering*) and each hand (*in view*).
- **What comes next**: the next two hints, numbered, under *After that*.

The list of how to record is shown before the take and for a take without a live guide; while a guide leads, its
lead is what to read. A take's start, its being kept and its being discarded each make a sound (spoken
*Recording*, *Take kept* or *Take discarded* where the browser has a voice, a short tone pattern where it has
none); the checkbox *Make a sound when a take starts, is kept or is discarded* under the recorder's buttons
switches that off, for this browser.

The hints, most useful first; the page shows the first as its lead and the next two under it:

- *... is not tracked: the recorder stores tracking only while the headset and both controllers are tracked, and a
  take without any is not kept.* Wake or re-acquire the device it names. When the position is being solved,
  *Nothing is counted meanwhile: the camera's position is solved only from moments the take holds tracking for.*
  follows it.
- *The board is not found in the picture: point the camera at it, and move slowly.* The board is out of the picture
  or smeared past reading, and the frame does not say which. *The picture is smeared: move more slowly.* when the
  board is found but blurred.
- *Take the board into the ... corner of the picture by moving the camera; it may hang partly out of frame.*, *Run
  the board along the ... edge of the picture by moving the camera.*, *Sweep the board over the rest of the picture
  by moving the camera: N% is covered.* Where the board should appear next, by moving the camera, since the board
  stays where it is. Under the fisheye model the first goes on *So far it was seen N% of the way there, and N% is
  needed.*, with a figure for each corner it names.
- *Too little of the board is readable for this view to count: show more of it, and move slowly.* *This view is the
  same as the last one counted: move or tilt the camera.*
- *N of 30 views collected: keep going, tilting the camera and changing its distance to the board between views.*
  for intrinsics alone. When the position is solved it reads *N of 30 views collected: keep going, tilting the
  camera between views, from about a meter away, with part of the room in the headset's view.*
- *Move the camera more slowly over the picture: the views counted so far reach N% of what is needed of it.*, *Tilt
  the camera more between views, up, down and to each side: the views counted so far differ in tilt by N% of what
  is needed.* The views counted so far reach too little of the picture, or are too alike in tilt, for intrinsics
  that may be installed. The second is not given under the fisheye model.
- *The headset has lost its position: look around the room until it finds it again, then go on from about a meter
  back from the board, with part of the room in view.* comes first while the position is lost, and *Keep going
  with the board in view: N of the M seconds of sound head tracking needed are in.* with the head hints, followed
  after a loss by what the loss cost (see "When the headset loses its position").
- *Move your head more: lean and step from side to side and up and down.*, *Turn and tilt your head more, in every
  direction.*, *Turn your head about a second axis as well: look up and down, left and right, and tilt it
  sideways.* The position cannot be solved from a head that held still, or that turned one way only.
- *Enough has been captured: you can stop the take.*

A camera that arrives over LiveKit has no picture in the backend until a take records, so its guide begins with
the take's first frame. While no picture of the camera is young enough the guide says so (*waiting for the first
live picture*, then *there is no live picture from this camera*) and still gives the tracking hint. The take is
recorded and can be solved.

**The guide's status.** The backend passes the guide's record on whole in the take's status
(`GET /api/calibration/recording`, under `guide`); the page draws part of it. Beside the verdict, the hints and
the figures above it holds:

| Key | Meaning |
| --- | --- |
| `corners`, `board_corners` | Corners of the board found in this frame, and how many the board has in all. |
| `views`, `views_needed`, `ready` | The views counted, the views asked for, and the verdict. |
| `coverage` | The coverage grid and its shares (`fraction`, `edge_fraction`, `corners`, `corner_reach`). `coverage.density` says how often each part of the picture was sampled, on a grid half as fine: `counts[row][column]` is the number of counted views that had a corner in that cell, row 0 at the top, and `fraction_twice` the share of those cells that two or more views sampled, which is shown and not asked for. |
| `coverage.asked` | What "ready" holds each coverage figure to, under the figure's own name: at least that share for `fraction` and `edge_fraction`, each corner of the picture for `corners`, and, under the fisheye model only, at least that reach into each corner for `corner_reach`. Null for a figure nothing is asked of: `corner_reach` under the pinhole model, and every figure when only the position is solved. |
| `evidence` | Null unless a lens is solved. `corner_coverage` and `tilt_spread` are what the counted views amount to, `enough` the verdict, and `evidence.asked` at least how much of each the guide asks for; `tilt_spread` is null in both under the fisheye model. A figure that has reached what is asked keeps its verdict while it stays above the solve's own limit, so `enough` can be true with a figure a little under what is asked. |
| `head` | Null unless the position is solved. `tracking`, `position_spread_m`, `rotation_deg`, `turn_spread_deg`, `uncertainty_per_wander` and `enough` are the head-motion figures; `head.asked` holds what the guide asks of each under the same names (at least the value for each, at most for `uncertainty_per_wander`). |
| `head.health.state` | `no_pose`: no usable head pose came with this picture. `lost`: the figure of the last two seconds is under the limit, or the moment lies in a span the guide has found lost or in a leap. `still`: the head turned too little in those two seconds to tell. `tracked`: otherwise. |
| `head.health.mm_per_degree`, `window_s` | How far the head's position moved for each degree it turned over the last `window_s` seconds, in millimeters; null when the head turned too little in them. |
| `head.health.lost_below_mm_per_degree`, `dense` | The limit `mm_per_degree` is held to, and whether the figure is taken over every head pose that arrived (`dense` true, the solve's own rule) or over the one pose of each picture. The backend's tools hand over every pose. A guide given one pose a picture can tell only a position that stands still, and states the lower limit that goes with that. |
| `head.health.lost_seconds_ago`, `losses` | Seconds since the position could last not be used: 0 while it cannot, null when it always could. And how many separate spans it could not be used over. |
| `head.health.stretches` | How many stretches the tracking is split into: 1 unless the position leapt. Above 1 only the longest counts for `sound_seconds` and for the head-motion figures. |
| `head.health.sound_seconds`, `sound_seconds_wanted` | Seconds of sound tracking with a whole view of the board in the picture, in the longest stretch, and the seconds "ready" asks for. |

### What the solve does

- It picks about 30 frames spread evenly over the take, each the frame near its place that shows the most corners.
  The position is solved from frames that have a head pose the solve may use (see "When the headset loses its
  position"). The intrinsics need none, so when a run of both parts has such poses for only part of the take it
  picks two sets of views in one pass over the video: the intrinsics' from every frame, the position's from the
  frames the position may use. A picked frame shows as much of the board as any near it,
  which at the rim of a wide lens is never the frame that reaches furthest out. So under the fisheye model the
  intrinsics are solved from a few more frames as well: for each corner of the picture, the scanned frame that
  shows the board furthest into it. The position is not solved from those.
- Intrinsics are solved under the lens model chosen (see "Lens models"). Views that disagree with the solve (their
  own error above twice the median, and above 1.5 px) are dropped and the camera is solved again from the rest:
  once under the pinhole model, and under the fisheye model until the views left agree, a few times at most
  (`_OUTLIER_ROUNDS`). A view is used when its corners span the board's plane and number at least four
  (`MIN_CORNERS`); under the fisheye model at least five, two of them off the board row or column that holds
  most. At least four usable views are needed, or eight under the fisheye model (`MIN_VIEWS`). OpenCV's solvers
  settle near where they are started, so each is started from several focal lengths: the fisheye solver in two
  stages from each start, keeping the best fit; the pinhole solver from OpenCV's own start, which is kept unless
  another start fits clearly better. When no start gets anywhere the solve fails with *The intrinsics could not
  be solved from these views.*
- Beside the solve, the intrinsics record keeps what the grade judges the views by: how much of the picture their
  corners reached, how much the views differ in tilt (read from the solved poses under the fisheye model), how
  tightly they pin the focal length, how far from the optical axis a used corner was seen (`max_field_angle_deg`),
  where the picture's own furthest corner lies under the solved model (`picture_corner_angle_deg`, null when the
  model gives that corner no direction) and how far from the axis the solved model describes a lens at all
  (`field_limit_deg`, 90 at most).
- The position is a hand-eye solve between the board's pose in each view and the head pose at that frame's time.
  What it asks of the head, each refused in its own words:
  - Over the whole take, found before the search: its position spread at least 3 cm along some axis, or it turned
    at least about 20 degrees. Otherwise *The headset hardly moved during the take*.
  - Over the views of the board: it turned, as a root-mean-square angle, at least 2 degrees about the axis it
    turned most about. Moving without turning fixes nothing, and neither does motion made while the board was
    out of view. Otherwise *The headset hardly turned while the board was in view*.
  - Over the same views: at least 1 degree about a second axis. Turns about one axis leave the camera's place
    along that axis free. Otherwise *The headset turned about one axis only while the board was in view*.

  Views that put the board somewhere else than the others do are dropped. How far "somewhere else" is follows the
  views themselves: three times their median distance from their median board position, never under
  `MIN_BOARD_SHIFT_M` (the wander the grade calls excellent) and never over `MAX_BOARD_SHIFT_M`; a view is also
  dropped when it turns the board more than `MAX_BOARD_TURN_DEG` from the others. When fewer than half agree the
  position fails with *The board seemed to move*; a take in which the headset lost its position says that instead
  (see "When the headset loses its position"). The turning is asked again of the views that are kept. Every
  OpenCV hand-eye solver is run and the one that leaves the board stillest is kept. The record keeps how the head
  turned over the views used and how far off the camera's position may therefore be.
- The camera's lag is found with the position. A camera's frames are taken a little before the times recorded for
  them, and a lag that is off pairs every frame with the head pose of another moment. The position is solved with
  the frames taken to be up to 200 ms older and up to 200 ms newer than recorded, in 10 ms steps, and each lag is
  judged by how far it leaves the board wandering. A lag is adopted only when the take cannot be solved at the
  recorded times, or when it cuts the board's wander by at least a fifth and at least a millimeter; among lags the
  take does not tell apart, the one nearest the recorded times is taken. Otherwise the recorded times stand. The
  lag used is stored in the extrinsics file, with the tracking latency the take was recorded under when the take
  states it; the time aligner takes it off the pictures' times (see "Camera lag in aligned takes"). When the lag
  adopted cannot be told apart from the first or the last one tried, the result says that the true lag may lie
  beyond the range searched.
- When a run of both parts solves the intrinsics but not the position, the result keeps the intrinsics and says why
  the position failed. A run of the position alone fails as a whole.
- A solve from the page of a camera the launcher bridges records in the intrinsics which stream it was made on:
  `"stream": {"divisor": 2, "source_size_wh": [2560, 1984]}`, the whole number the bridge divided the picture by
  and the size it receives. It is written only when the take's picture is that stream's published one, and the
  solve's log says which way it went (`Stream: ...`). Rectification scales the lens by that declared number (see
  "The picture the calibration is for"). The command line writes the same entry when it is given the stream's two
  numbers (`--stream-divisor`, `--stream-source-size`; see "Command line").

### When the headset loses its position

A headset reports a pose whether or not it still knows where it is. One that has lost its position goes on
reporting where it looks, and a position that only follows its turning: about a millimeter for each degree, where
a tracked head's position moves several times as far, by its own motion and by the jitter of tracking. When the
headset finds its position again, the position leaps there. The head poses reported meanwhile are wrong, and a
camera position solved through them is wrong without any sign in the fit.

**Where to stand.** About a meter from the board, with part of the room in the headset's view. In the tools' words,
*close up, with the board filling its view, the headset loses its position*.

**How a loss is told.** By one figure: how many millimeters the head's position moved for each degree the head
turned, the length of the position's path over the length of the turning's path, each summed from pose to pose
over the head poses as they were recorded.

- The figure is taken over windows of two seconds (`TRACK_WINDOW_S`), a quarter of a second apart.
- A window says something only when the head turned at least 4 degrees in it (`TRACK_MIN_TURN_DEG`). A head that
  holds still shows neither a tracked nor a lost position.
- In such a window a figure under 2 mm per degree (`TRACK_FROZEN_M_PER_DEG`) is a lost position. A position that
  stands still while the head turns is the same rule reading 0.
- A step from one pose to the next that takes longer than a quarter of a second is a hole in the track and counts
  for neither path.
- A leap is told apart: the position steps `HEAD_JUMP_M` (1 cm) or more within a few hundredths of a second, by
  several times what the head moved just before and just after. A leap is left out of both paths.

**What a loss costs.**

- The poses of the lost span itself, and of a moment after it, are not used. The span is taken a step wide at
  each end, which errs towards leaving sound frames out.
- What lies before and after a lost span is one stretch of tracking, solved from together, unless the position
  leapt.
- A leap made while the position was lost, or as it was found again, begins another stretch: the headset found
  itself in a frame of reference nothing ties to the one before.
- A leap in tracked motion moves the frame by the leap, so a position that leaps away and back joins its first
  stretch again.
- Where the take is split, the position is solved from the stretch that holds the most camera frames, and from
  nothing outside it. The stretch is chosen before any view is looked for.
- In a run of both parts the lens is still solved from every frame.

Behind that reading, the views that disagree about where the board stands are still dropped (see "What the solve
does"), which is what catches a single stray pose.

**While recording.** The backend hands the live guide every head pose that arrived since its last look, not only
the pose that came with the picture, so the guide tells a loss by the solve's own rule.

- The first hint, while the position is lost: *The headset has lost its position: look around the room until it
  finds it again, then go on from about a meter back from the board, with part of the room in view.*
- The figure against its limit: the guide's status carries the figure of the last two seconds
  (`head.health.mm_per_degree`) and the limit it is held to (`lost_below_mm_per_degree`).
- The seconds of sound tracking. "Ready" needs enough seconds of sound tracking with a whole view of the board in
  the picture (`sound_seconds` against `sound_seconds_wanted`: one and a half times the time the views of the
  position's excellent grade take to count). A loss that split nothing takes out its own seconds only; where the
  take is split, only the longest stretch counts, and the head-motion figures are measured over that stretch.
  While those seconds are short, and either a loss happened or the views are already in, the guide says *Keep
  going with the board in view: N of the M seconds of sound head tracking needed are in.* After a loss one of
  these follows:
  - *The headset's position is lost now: what is recorded meanwhile does not count.*
  - *The headset's position was last lost N s ago: what was recorded meanwhile does not count.*
  - *The headset's position was last lost N s ago and was found again somewhere else, so only the longest stretch
    of tracking counts.*

**In the solve's log**, after *Head tracking covers N of the frames.*:

- Always, when the position is solved: *While the head turned, its position moved X mm for each degree at the
  least and Y mm at the median: under 2 mm the position counts as lost.* When the take holds too little turning
  to say: *No two seconds of the take hold enough turning to say how the head's position followed it.*
- After a loss that did not split the take: *Head tracking lost its position during the take, first N s in, for
  L s in all: what was recorded meanwhile is left out, and the camera's position is solved from the other M s and
  K of the frames.*
- After a loss that did: *Head tracking lost its position during the take, first N s in, and found it again
  somewhere else: the camera's position is solved from the longest stretch of sound tracking, M s and K of the
  frames.*

**In the result.** A position solved after a loss is graded like any other: what was solved from sound tracking
is judged on its own numbers. The advice gains one of:

- *Head tracking lost its position during the take, first N s in, for L s in all: what was recorded meanwhile was
  left out, and the camera's position was solved from the other M s. Stand about a meter from the board with part
  of the room in the headset's view: close up, with the board filling its view, the headset loses its position.*
- *Head tracking lost its position during the take, first N s in, and found it again somewhere else: the camera's
  position was solved from the longest stretch of sound tracking, M s. Stand about a meter from the board with
  part of the room in the headset's view: close up, with the board filling its view, the headset loses its
  position.*

**When the position cannot be solved after a loss**, the refusal says that tracking was lost, and views that
disagree are not put down to a board that moved:

- *Head tracking lost its position during the take, first N s in, and the views from the M s of sound tracking
  that are left do not agree on where the board stands, so the camera's position was not solved. Record again
  standing about a meter from the board, with part of the room in the headset's view: close up, with the board
  filling its view, the headset loses its position. Stop the take when it does.*
- For any other failure the solve's own sentence is kept inside: *Head tracking lost its position during the take,
  first N s in, and the camera's position could not be solved from the M s of sound tracking that are left: ...
  Stand about a meter from the board, with part of the room in the headset's view: close up, with the board
  filling its view, the headset loses its position. Stop the take when it does.*

Without a loss every sentence is the solve's own, *The board seemed to move* among them.

**In the extrinsics record**, `head_tracking`:

| Key | Meaning |
| --- | --- |
| `lost` | How many separate spans of time the position could not be used over: lost spans and leaps. |
| `first_lost_s` | Seconds into the take at which the first of them begins; null when there is none. |
| `lost_s` | The seconds those spans come to. |
| `stretches` | How many stretches the tracking is split into: 1 unless the position leapt. |
| `tracked_s` | Seconds of the take that have a head pose. |
| `sound_s` | Seconds of the stretch the position is solved from. |
| `lowest_mm_per_degree`, `median_mm_per_degree` | The lowest and the median figure of the take's windows of turning, in millimeters per degree; null when no window held enough turning. |

None of this has been tried on a headset: see "Not yet verified on hardware".

### Camera lag in aligned takes

The lag stored in `head_camera_extrinsics.json` is not only the solve's own: the time aligner pairs each picture
with the tracking of the moment the picture shows, so it takes that lag off the times of every camera of the take
before it aligns. It reads the copy of the file the take's session carries:

- No file, a file that cannot be read, a file not stamped `"pose_source": "openxr"`, or one that states no usable
  `camera_latency_s`: nothing is taken off, and the take is aligned on its recorded times.
- A file written in a layout newer than this software reads: the take is refused, with nothing written, under
  an exit status of its own (3; a refusal for good is 1, an unreadable manifest 2). The background aligner
  writes no `.refused` marker for it and tries the take again at every start, so it is aligned once the
  software is updated. The lag is stated in that file and a newer layout may state it otherwise: *this session's
  head_camera_extrinsics.json is written in layout 2, and this software reads up to layout 1: the take is not
  aligned, since the camera's lag is stated in that file; update the software to align it*.
- A lag stated without the `tracking_latency_s` it was measured under: the lag is used as stored.
- Both stated: the lag is moved by the difference between the tracking latency the take was recorded under and
  the one the lag was measured under, so a station whose `alignment.tracking_latency_s` changed since the headset
  was calibrated is still aligned right.
- Both stated, and the take does not say which tracking latency it was recorded under: the take is refused, with
  nothing written. *The take does not say which tracking latency it was recorded under, so the camera lag stored
  with the headset calibration cannot be applied to it. Record the take again.*

An aligned episode that had a lag taken off says so in its `latency` attribute, under `camera_lag` (see
[`recording/README.md`](recording/README.md)); one without that entry was aligned on its recorded times. The one
lag is taken off every camera of the take, the wrist cameras included. A wrist camera that the camera latency
measurement placed against the head camera has that difference taken off besides (see "Camera latency");
without that measurement nothing states a lag for each camera.
On a station whose extrinsics file does not state `tracking_latency_s`, calibrate the headset again after changing
`alignment.tracking_latency_s`.

### Grades

A solve is graded on its fit and on its evidence. Its fit says how well it matches the views it used, and gets
better, not worse, as those views get fewer or more alike. Its evidence says whether the views pin the answer: how
many there are, how much they differ, and the uncertainty that follows.

| Part | Number | Excellent | Acceptable | Bad |
| --- | --- | --- | --- | --- |
| Intrinsics | Reprojection error | under 0.5 px | under 1.0 px | 1.0 px or more |
| Intrinsics | Views the solve used | 10 or more; fisheye 15 or more | 6 or more; fisheye 10 or more | fewer |
| Intrinsics | Share of the picture, in 8 x 6 cells, that the used views' corners reached | 50% or more | 25% or more | less |
| Intrinsics | Tilt spread: how much the used views differ in tilt, about the axis they differ least about | 0.02 or more | 0.01 or more | less |
| Intrinsics | Uncertainty of the focal length | under 0.5% | under 1% | 1% or more, or not pinned at all |
| Intrinsics, fisheye only | Reach: how far from the optical axis the used corners were seen, as a share of the angle of the picture's own furthest corner under the solved model; where those corners lie past the 90 degrees a fisheye model describes, as a share of that | 85% or more | 75% or more | less, or a model whose curve turns short of the picture's corners |
| Position | Board spread: how far the board, which never moved, appears to wander under the solved pose | under 5 mm | under 10 mm | 10 mm or more |
| Position | Pose fit: how well the board's poses fit the picture | under 1.0 px | under 2.0 px | 2.0 px or more |
| Position | Uncertainty of the camera's position, along the direction the head's turning pins least | under 5 mm | under 10 mm | 10 mm or more, or not pinned at all |
| Position | Views the solve used | 15 or more | 8 or more | fewer |
| Position | Views dropped for disagreeing about where the board stands | a quarter or fewer | more than a quarter | never bad by itself |

A part's grade is the worst of its numbers, and the overall grade is the worse of the parts. The page words a bad
grade as *Needs repeating*; the command line prints `bad`. Each number that is not excellent comes with a sentence
of advice. The limits are constants of `grading.py`, each with what was measured for it.

**What may be installed.** Intrinsics when excellent: a camera matrix shapes everything computed from the
recordings made with it. One shortfall does not block the install by itself: a fisheye solve whose fit is
excellent, whose every other number is excellent and whose reach is acceptable is graded *acceptable* and may be
installed all the same (see the next paragraph). The position when excellent or acceptable. A position solved in
the same run as intrinsics is right only for that camera matrix, so the two go in together or the position not at
all: installing the position installs those intrinsics with it, and when they may not be installed the position is
refused too, whatever its own grade. A position solved alone was solved against the installed intrinsics and is
installed alone. A part that was not solved is not installed, and the result says why a part may not be.

**How far out the lens was seen.** With the intrinsics, the result carries one line: *Corners seen out to N degrees
from the axis; the picture's corners lie at M degrees.* The lens model is measured out to N and is a guess from
there to M. The line ends otherwise in two cases:

- *...; the lens model does not reach the picture's corners.* The solved model's curve turns over short of the
  picture's corners.
- *...; the picture's corners lie beyond the 90 degrees this lens model reaches.* Under the fisheye model, the
  picture's corners look 90 degrees or more off the axis, which no fisheye model describes: a very wide lens, or
  a narrower one whose axis is well off the picture's middle. No solve can reach such corners, so the reach is
  judged against those 90 degrees.

*Field of view: not assessed.* is shown only when the run solved no intrinsics.

- Under the pinhole model none of this costs a grade: what the grade holds a pinhole solve to is the share of the
  picture its corners reached. A model that does not reach the picture's corners is said in the advice, with both
  of its possible causes: *The lens model does not reach the picture's corners: past N degrees from the axis it
  folds the picture back over itself. If the board was not taken into each of them, record again taking it there.
  If it was, this lens is too wide for the pinhole model: solve it under the fisheye model.*
- Under the fisheye model the reach is graded, by the row above. An acceptable reach beside an otherwise excellent
  solve is installable, and its advice says what the solve is good for: *Corners were seen out to 65 degrees from
  the axis and the picture's corners lie at 81 (excellent is at least 85% of the way). These intrinsics can be
  installed: the lens model is trustworthy out to the 65 degrees that were seen and a guess beyond, and the
  Rectification tool warns when a corrected picture looks further out than that.* (with the solve's own angles).
  A reach graded bad, and a fisheye model whose curve turns short of the picture's corners, are refused: record
  again taking the board into every corner of the picture. A fisheye refusal states the rule with its exception:
  *Intrinsics are installed only when excellent, or acceptable in nothing but how far out the corners were seen,
  and this solve is ...*

### What to do about the feedback

| The result says | Do this |
| --- | --- |
| *Intrinsics error is ... px* | Record again more slowly so the board stays sharp, tilting the camera between views and changing its distance to the board. For a wide-angle lens, check that the fisheye model was chosen. |
| *The intrinsics rest on only N views of the board* | Record for longer, keeping the board in view. |
| *The board's corners reached only N% of the picture* | Record again pointing the camera so that the board passes through every part of the picture. |
| *The views of the board hardly differ in tilt* | Record again tilting the camera up, down and to each side between views. Views that are alike fit almost any focal length. Come close to the board as well: in simulation a well-tilted board held one to two meters away at times read under the limit. |
| *The focal length is pinned only to N%*, *is not pinned by the views* | Record again from nearer and further, tilting the camera between views. |
| *Corners were seen out to N degrees from the axis and the picture's corners lie at M ...: beyond what was seen the lens model is a guess.* (or *... and this lens model reaches 90, short of the picture's corners ...*) | Record again taking the board into every corner of the picture, partly out of frame if need be. |
| *Corners were seen out to N degrees ... These intrinsics can be installed: ...* | Nothing has to be done. A corrected picture that looks further out than N degrees draws a warning from the Rectification tool; record again with the board further out to be rid of it. |
| *The lens model does not reach the picture's corners: the board was not seen far enough out to say how the lens bends there.* (fisheye model) | Record again taking the board into every corner of the picture. Nothing is installed until then. |
| *The lens model does not reach the picture's corners: past N degrees from the axis it folds the picture back over itself.* (pinhole model) | When the board was not taken into each corner, record again taking it there. When it was, the lens is too wide for the pinhole model: solve the take under the fisheye model. |
| *The intrinsics could not be solved from these views.* | Record again, viewing the board from different angles. |
| *The camera's position was solved with this run's intrinsics, which are not good enough to install* | Record again for better intrinsics (the rows above), or solve the position alone against the intrinsics that are installed. |
| *The board wanders ... mm under the solved camera pose* | Record again with the board perfectly still, moving your head slowly. |
| *The board's poses fit the picture to ... px* | Fix the board to something rigid and move your head more slowly, so the frames stay sharp. |
| *The camera's position is pinned only to about N mm*, *is not pinned along one direction* | The sentence says how far your head turned about its two main axes. Record again, nodding and tilting your head as well as turning it, or turning it further in every direction, whichever it names. |
| *The position rests on only N views of the board* | Record again keeping the board in view for the whole take. |
| *N of M views of the board disagreed with the rest about where it stands and were left out* | Check that the board stood still and the headset stayed tracked throughout. |
| *Head tracking lost its position during the take, first N s in, ...: ... the camera's position was solved from ...* | Nothing has to be done when the grade allows the install: what was recorded while the position was lost was left out. To be rid of it, record again standing about a meter from the board, with part of the room in the headset's view. |
| *Head tracking lost its position during the take, first N s in, and ...* (the position was not solved) | Record again standing about a meter from the board, with part of the room in the headset's view, and stop the take when the guide says the headset has lost its position. When the sentence carries one of the solve's own refusals, the row for that refusal applies as well. |
| *The camera lag found, N ms, lies at or next to the end of the range searched* | Solve the take again from the command line with a wider `--latency-search-ms`. |
| *The board was not found in any frame* | Check the squares and the dictionary entered match the print, and that the board is in view, sharp and well lit. When it adds *that has head tracking*, the board was in view only while the headset or a controller was not tracked. |
| *Only N usable views of the board were found*, *Only N views agreed with each other* | Show the board for longer and from more angles, moving slowly so it stays sharp. |
| *The take has no head tracking at the camera's frames*, *Only N of M views of the board have a head pose*, *The board was not seen in any frame that has head tracking* | Check the headset and both controllers were on and tracked while the board was in view, and record again. |
| *The headset hardly moved during the take* | Move and turn your head around the board. If you did, check the headset was tracked. |
| *The headset hardly turned while the board was in view* | Record again, turning your head in every direction while you look at the board. Moving without turning is not enough. |
| *The headset turned about one axis only while the board was in view* | Record again, nodding and tilting your head as well as turning it. |
| *The board seemed to move: only N of M views agree* | Said only of a take in which no loss of the headset's position was found. Fix the board to something rigid. With a board that did stand still, the frames' times may be off by more than the lag search looks: solve the take from the command line with a wider `--latency-search-ms`. |
| *The installed intrinsics are for a WxH image but this take is WxH* | Solve both parts from this take, not the position alone. |

### Wrist cameras

Open **Wrist camera calibration** from the tools list and choose the left or the right camera. The tool is the
headset calibration's, set to the wrist cameras: the same four steps, the same guidance, grades and install. It
lists the wrist cameras' two intrinsics files and who last installed each, and has no live check, which is of the
head camera's files.

A wrist camera is solved for intrinsics only: it is not fixed to anything tracked, so it has no position to solve.
Record the same way, sweeping the board over the whole picture. Because no position is solved, the board may be
moved instead of the camera, as long as it stays flat and the picture stays sharp. The solve does not use the
tracking, but the take is kept only if it holds some: keep the headset and both controllers tracked.

### A camera whose video is being corrected

A lens is calibrated from the picture as the camera delivers it. Solved from video the capture stack has already
corrected, a lens model would describe a lens that barely bends light, so:

- **In a run that corrects the camera's video**, Set up says so, holds the choices that solve the lens and leaves
  the head camera's position: *This camera's video is being corrected in this run, so its lens cannot be calibrated
  from it. To calibrate the lens, switch its correction off in the Rectification tool, or start the launcher with
  --no-rectify, and start the capture stack again.* The backend refuses such a take and such a solve, whichever
  take is named: *this camera's video is being corrected; start the capture stack without rectification to
  calibrate its lens*.
- **In a run whose launcher report cannot be read**, whether a camera's video is being corrected is not known, and
  the tool takes it neither for corrected nor for uncorrected. Set up leads with the backend's note (*The launcher's
  report of this run's camera streams could not be read, so what this run applies to each camera is unknown and no
  take is recorded. Start the capture stack again.*) and holds the choices that solve the lens: *This camera's lens
  cannot be calibrated while it is not known whether its video is being corrected.* The backend refuses a lens
  take and a lens solve, whichever take is named: *whether this camera's video is being corrected is not known,
  because the launcher's report of the camera streams could not be read; start the capture stack again to
  calibrate its lens*. No take of any kind is recorded in such a run (see "What the launcher does at start").
- **A take recorded corrected** is refused for a lens solve in any run: *this take's video was recorded already
  corrected, so the lens cannot be calibrated from it; record a take with the capture stack started without
  rectification*. A take whose `rectification.json` cannot be read is refused for every solve, since whether its
  video was corrected is then unknown; so is a take whose session holds a lens file under a lens name and no
  `rectification.json` (*rectification.json of this take is missing though its session holds the lens file of a
  corrected run, so whether its video was recorded corrected is unknown*).
- **The position alone** can be solved in such a run and from such a take. It is solved against the camera as the
  take saw it: the corrected pinhole camera its session's `rectification.json` describes, with no distortion and
  the corrected picture's size. The lens file takes no part in that solve. A record that states another picture
  size than the take's video is refused: *this take's rectification.json says its corrected picture is WxH, and
  its video is WxH: the record is not of this video*.

The command line's `camera` treats a take recorded corrected the same way, with the same sentences.

"Start the capture stack without rectification" means the launcher's `--no-rectify`, or switching the camera's
correction off in the Rectification tool before the next start.

## Glove calibration

The glove maker's software calibrates a pair of gloves to one operator's hands and writes one file for each hand
(extension `.mcal`). Recording with another operator's files, or with none where the station expects them, gives
fingers that are wrong in a way no later step corrects. So at a station with gloves (one whose backend is started
with the glove plugin, `EGOCAP_CAPTURE_PLUGINS=manus`) the backend keeps capture running with the files of the
operator in use, and the page can make those files.

### New operator

A new operator does three things, in this order:

1. **Enter your own operator name in the recording panel** (*Operator*, then *Set operator*; *New operator*
   clears a name that is there). There is no separate calibration name: the glove calibration is saved under the operator
   name the page has when the calibration starts, and your takes carry the same name, so your data is tied to
   your own calibration. The tool does not start without a name, and with someone else's name still set it would
   replace that operator's calibration.
2. **Complete the glove calibration.** Open Settings, Devices, "Calibration tools", Glove calibration, check that
   the card is headed with your name, press **Start calibration** and follow each step (see "Making the files: the
   guided calibration").
3. **Record your first take.** Pressing Record under your name is what loads your calibration into capture, so
   have the gloves on and tracking before you press it. The cameras and tracking restart to load it, and Record is
   refused meanwhile (*capture is restarting to load the operator's glove calibration*): press Record again when
   they are back. From then on capture runs with your calibration until another operator records.

If capture already ran for you when you calibrated (your name was the one a take was last asked for), there is no
restart at step 3: capture comes back from the calibration with your new files. The tool says which of the two
applies on its last screen.

The tool says the same in short: one line over **Start calibration** (*New operator: the calibration is saved
under the operator name in the recording panel, now Alex. Set your own name there before you calibrate. After the
calibration, record your first take to apply it.*), the three steps under "Before you start", and on the screen
that says a calibration was saved, what to do next (*Next: record your first take as Alex to apply it. The first
press of Record restarts the cameras and tracking to load your calibration; press Record again when they are
back.*). At a station whose capture loads no glove calibration the tool says nothing of a take that applies
one: the steps end with the calibration.

### Whose files, and where they are kept

CaptureServer keeps the files in one folder (`--manus-calibration-dir`), lists the ones it will load, and gives the
chosen two to the glove plugin when a capture session starts. An operator's pair is the two files named

```
<operator>_left.mcal
<operator>_right.mcal
```

where `<operator>` is the operator's name as takes carry it (trimmed, each run of white space one underscore, case
kept), written with the characters CaptureServer admits. This is the shape CaptureServer gives the files of a
calibration (`<attempt>_<side>.mcal`) with the operator in the attempt's place. CaptureServer lists a file only
when its name uses ASCII letters, digits, `_`, `.` and `-` and starts with a letter or digit, so a name is written
by this rule:

- A letter from A to Z, capital or small, a digit and `_` stand for themselves.
- Any other character is written as `.`, its Unicode number in lower-case hexadecimal, and `-`.
- A result that would not begin with a letter or a digit gets `0-` in front.

| Operator | The left file | The right file |
| --- | --- | --- |
| Alex | `Alex_left.mcal` | `Alex_right.mcal` |
| José | `Jos.e9-_left.mcal` | `Jos.e9-_right.mcal` |
| Anne-Marie | `Anne.2d-Marie_left.mcal` | `Anne.2d-Marie_right.mcal` |
| 李雷 | `0-.674e-.96f7-_left.mcal` | `0-.674e-.96f7-_right.mcal` |

So different names never share files, and the name can be read back from a file's name. The page shows the
operator's name as it is, and the written-out form only where it names the files.

A pair spelled `<operator>Left.mcal` and `<operator>Right.mcal` is read as well, for a name that is written as it
is (letters from A to Z, digits and `_`): with neither `Alex_left.mcal` nor `Alex_right.mcal` in the folder,
Alex's pair is `AlexLeft.mcal` and `AlexRight.mcal`. The two names above win whenever either of them is there,
and one file of each spelling is never a pair. The other spelling is only ever read, never written: a guided
calibration saves under the two names above and leaves the other two files as they are.

Three things about a name matter here:

- **One name typed in two ways is one operator.** A letter with an accent can be typed as one character, or as
  the letter followed by a combining mark, and the two look alike. Before a name is written out it is put in
  composed form (Unicode NFC), so José has `Jos.e9-_left.mcal` and `Jos.e9-_right.mcal` however the name was
  typed, and a file's name reads back as the composed spelling. The name on the takes stays as it was typed.
- **A name too long for a file name.** Writing a character by its number takes room, and a file name has only so
  much: the written-out name may be 122 characters long. That is up to 122 letters from A to Z, digits and `_`,
  about 24 letters of an alphabet such as Greek or Cyrillic, or about 20 characters of Chinese, Japanese or
  Korean script. A longer name has no files, and no calibration is started for it: *the operator name "…" is too
  long to name glove calibration files: a name can have up to 122 letters from A to Z, digits and "_", or about
  24 letters of an alphabet such as Greek or Cyrillic, or about 20 characters of Chinese, Japanese or Korean
  script; shorten the name*.
- **Names that differ only in capital and small letters** are different operators with different pairs. On a disk
  that does not tell capital from small letters apart their pairs would be the same files, so there the second
  such operator is refused and nothing of the first operator's is touched: *another operator's glove calibration
  files differ from Alex's only in capital and small letters, and this station's disk does not tell the two
  apart; one of the two operators has to use another name*. The backend tells this from the folder it was given.

The backend must be told the same folder, in `EGOCAP_GLOVE_CALIBRATION_DIR`; the launcher gives both programs one
folder (`--glove-calibration-dir`, by default `gloves/` under the calibration directory) when the run asks for the
glove plugin or names the folder; a run without gloves is given none. Without it the backend
still chooses a pair by name from CaptureServer's list, but it can neither save a calibration made from the page
nor copy the files into sessions, and says so.

### Choosing and loading the pair

**The operator in use** is the operator whose take was last asked for; when the backend starts, it is the operator
the station file names (`operator_name`), where it names one. Nothing else changes it. A page that says who its
operator is, as the Glove calibration tool does when it opens and at **Look for the files again**, only has that
operator's pair looked up and shown.

**A take that records with no glove changes nothing.** A calibration tool's take is held only by what that tool
records with. The headset calibration records the headset and the controllers, so its take is not a take "asked
for" in the sense above: its operator does not become the one in use, nobody's pair is looked up, capture is not
restarted, and the take is not refused for an operator without a pair, also where calibration is required. It is
recorded with whatever pair capture has loaded, into the batch that is open, and that session's copy of the pair
stays as it is. The take of the Controller–glove offset tool records with the gloves and is a take like any
other. What still holds the headset tool's take on the gloves' account concerns the session it is recorded into,
never its operator: a restart of capture for the gloves that is under way, files that changed in the folder and
that capture has yet to load, a batch that was opened with another pair (*start a new batch first: this one was
opened with another glove calibration*), and, where calibration is required and a pair is loaded, a new session
that could not copy it.

To look a pair up, the backend asks CaptureServer which files it lists and takes the operator's two by name.
The capture session is ended and another started for the gloves in three cases only, and never under a take:

- **A take is asked for by an operator whose pair is not the one loaded.** The pair is looked up as the take is
  asked for, that operator becomes the one in use, and capture restarts with their two files, or with none when
  they have no pair and the last operator's are dropped. The take is refused while the restart lasts, in a
  sentence that names nobody: *capture is restarting to load the operator's glove calibration*, or *capture is
  restarting without glove calibration files, as the operator has none*. The capture status line reads the same
  (*Connecting to capture server — capture is restarting to load the operator's glove calibration*), the camera
  tiles and the tracking go away and come back, and the operator presses Record again. A take by an operator for
  whom nothing has to change (their pair is the one loaded, or they have none and none is loaded) restarts
  nothing and is admitted at once, unless calibration is required and they have none.
- **The pair of the operator in use is found changed**: by a look that operator's page asked for, by one asked
  again after CaptureServer could not say, or by the files themselves changing in the folder (see "Files changed
  in the folder by hand"). That is done between takes. While a take is being recorded, a recording command is
  running or an interrupted take waits, the change waits: *the glove calibration for Alex is not loaded yet:
  finish the take being recorded first; capture then restarts for it*. It is carried out by itself once nothing
  holds it back, or when that operator's next take is asked for.
- **Around a guided calibration**, which CaptureServer cannot run beside a capture session (see "Making the
  files: the guided calibration").

A capture session the backend asked for in one of these ways is also asked for again when it does not come up or
does not last (see "A restart that does not come through" below).

**One change of pair at a time.** Operators who press Record under different names would otherwise take capture
from each other for as long as they press. So a take asked for by an operator who is not the one in use changes
nothing, and is refused:

- while capture is away for a change the backend made: a restart for a pair, a calibration's hand-back, a session
  that is being asked for again. The refusal is the sentence the capture status line shows meanwhile, such as
  *capture is restarting to load the operator's glove calibration*;
- until capture has run for 3 seconds since the backend restarted it or brought it back: *capture has only just
  come back; record again in a moment*. The 3 seconds are for the operator it came back for to see that it runs
  and to press Record;
- while an operator who was refused earlier is served first (see "Whose turn it is" below): *a take that was
  asked for before this one is served first; record again in a moment*;
- while a take is being recorded, a recording command is running or an interrupted take waits, with the sentence
  that says which.

Only the last of these holds a take while there is no operator in use, as at a station whose station file names
nobody, until the first take is asked for: capture then runs for no operator, and there is nobody to take it
from.

**The hold ends by itself.** While no capture session runs, a change of pair holds other operators back for 30
seconds: from when the change was asked for, and, for capture that had settled and then went away by itself,
from when the backend first saw it away. After that another operator's take may change the pair, and capture
that did not come back with the files it was given is restarted with that operator's. So a pair capture cannot
start with does not leave the station without capture until somebody removes the files. No sentence of its own
tells the operator whose pair it was that capture could not start with it: while the tries last, the status line
gives the reason of the last one that failed, and afterwards the tool shows that operator's pair as found and
another operator in use. A later Record by that operator loads the pair again. A session that does run has its
3 seconds, whenever it came.

**Whose turn it is.** The operator whose take was refused first because capture was restarting or settling is
served first once capture has settled. For 5 seconds from the moment capture is free for another change, a take
of any other operator who is not the one in use changes nothing and is refused: *a take that was asked for
before this one is served first; record again in a moment*. The turn ends when its operator's take is answered,
admitted or refused for what is known of their pair, and when the 5 seconds pass without a press of theirs; a
press of theirs during a take of the operator in use has the 5 seconds counted again from when that take is
over. The operator in use is held by nobody's turn.

One name is remembered. With three operators the third is not, and can lose a round to whoever presses first
once the turn was served. So there is no fixed bound on how long an operator waits among others, in presses or
in seconds. An operator who records take after take without a pause keeps capture: a take of the operator in
use is admitted at once, and holds the others while it is recorded.

What was measured, against CaptureServer with mock acquisition (see "Not yet verified on hardware"): three
operators in a free-for-all, each pressing Record until admitted and pausing 1.5 seconds between their own
takes, with capture sessions that took 1.2 seconds to start and 1.0 second to stop, for 300 seconds a run. In
two runs 101 of 101 and 104 of 104 takes were kept, over 53 capture sessions each, and the longest wait from an
operator's first refused press to admission was 19.7 seconds in one run and 14.2 seconds in the other (median
about 8 seconds). These are measurements, not limits.

Capture that is not running for a reason of its own, as when the run's first attempt has ended, holds nobody
back: a restart may be what brings it back.

What goes with a restart:

- **A new batch.** A session copies the files once, when it opens, so the open batch is ended with the change.
  The recorder is given 5 seconds to end it, and the take is not kept waiting longer. When the batch cannot be
  ended, or is not ended in that time, a take is held with *start a new batch first: this one was opened with
  another glove calibration*.
- **A restart that does not come through** is asked for again until it does: when CaptureServer does not accept
  the start, and when the session it accepted ends by itself. The reason is added to the sentence meanwhile:
  *capture is restarting to load the operator's glove calibration; the capture server cannot be reached; trying
  again*. The wait before each try is twice the one before, from a quarter of a second up to 5 seconds, and it
  starts from the first again only after a session has run for 30 seconds. So a capture stack that comes up and
  fails moments later, again and again, comes to be asked for every 5 seconds and no faster. The backend's log
  says it once when capture stops holding, once more for each other reason that comes up (four reasons at most),
  and once when a session has held for 30 seconds; it does not say it at every try.
- **Capture that is lost after the restart was done.** Once the session of a restart has come to run, that restart
  is over. When capture is lost afterwards, however much later, the status line does not speak of the restart:
  *capture ended and is being asked for again; …; trying again*, with the reason. It is asked for again at the
  same waits.
- **The run's first capture attempt is not asked for again.** The backend makes one capture attempt when it
  starts. When that attempt fails, or its session ends, the page stays on that ended state: capture does not come
  back until the backend is started again, or until a change of pair or a guided calibration has the backend ask
  for capture. Every session the backend asked for after that first one is asked for again when it ends by
  itself.
- **The station's time.** Capture that is away while another operator's pair is loaded, or for a guided
  calibration, is not logged as the station being down: that time counts as ready, for 10 minutes at most, and
  for 5 seconds after capture is back, once for each start the backend asked for. A calibration left waiting
  longer than that, and capture that keeps failing to come back or to last, are logged as down, with the reason.
  While the time counts as ready, what does not follow from capture being away is logged all the same: a problem
  with the station, a full disk, the camera calibration files where they are required, a checklist that could not
  be evaluated. A camera, the tracking or the headset cannot be seen while capture is given up; what is wrong
  with one of them is logged once capture is back.

At the start of a run capture begins with the pair of the operator the station file names, when it names one and
the pair is there, and with no file otherwise.

**"Could not find out" is not "has no pair".** The backend waits 12 seconds for CaptureServer's list, longer than
the 10 seconds CaptureServer allows itself to make it. When CaptureServer does not answer in that time, or
answers that it cannot list its folder, nothing is known of the pair, and CaptureServer is asked again a few
seconds later, until it answers. What follows meanwhile depends on whether files are loaded:

- **With files loaded**, capture keeps them, and the tool says *the capture server could not say which glove
  calibration files it has now (…); capture keeps the files it loaded, and the capture server is asked again*.
  Takes of the operator in use go on with the files loaded. A take of another operator is refused, since capture
  would run with someone else's files: *the capture server could not say whether Sam has glove calibration files
  (…), so capture was left as it is; record again in a moment*.
- **With no file loaded** there is nobody's calibration to protect. The take's operator becomes the operator in
  use, nothing restarts, and the take is recorded without glove calibration files. Where calibration is required
  it is refused with the sentence that says what is not known: *the capture server did not say which glove
  calibration files it has, so none is loaded; it is being asked again*, or *the capture server cannot list the
  glove calibration files (…); whoever looks after the station checks that folder*.

The reason in brackets is CaptureServer's own, or *it did not answer in time*, or, for a take, *it has not
answered yet* or *the look failed; see the backend log*. A press of Record waits 1.5 seconds at most for the
answer. A look that takes longer goes on by itself and answers that operator's next press, if it comes within 30
seconds; the press that did not wait is told that nothing is known yet.

**Where calibration is required** (see "Require calibration files before recording") a take is refused for an
operator without a calibration that stands: no pair to load, files CaptureServer refused when capture started, a
file a glove did not take, or files a session cannot copy. The take itself is refused, as it is asked for: the
backend reads the setting then and answers for the take's own operator, from what it knows at that moment, with
the sentence that says why. An operator who is not the one in use and has no pair to load is refused before
anything is changed: capture is not restarted, the batch is not ended, and the operator in use stays the operator
in use, who records at the next press. The checklist's "Glove calibration" item shows the same for the operator
in use and fails with it, but no take waits on the checklist's last result for this item. Where calibration is
not required the item warns and the take is recorded.

**Who is named where.** The station checklist, the capture status and what every viewer's page is sent over its
live connection are read without the control token, so none of them names an operator or a file. The checklist's
item reads *the operator's glove calibration is loaded*, and, in place of any sentence that names an operator or
a file, *the operator in use has no glove calibration that can be used; Glove calibration under Settings,
Devices says why*. Of the glove plugin a viewer is told whether each glove has a calibration file loaded, never
the file's name, and where CaptureServer's own words for a failure name a calibration file, they read *(a glove
calibration file)* in its place. A reader that holds the control token is given the checklist item's detail in
full: *for Alex: Alex_left.mcal and Alex_right.mcal*, or the sentence that says why. The Glove calibration tool
needs the token, and names the operator and the files.

Why an operator has no calibration that stands is said in one of these sentences: by the tool, by the checklist's
item for a reader with the token, and by Record where calibration is required.

| When | The sentence |
| --- | --- |
| Nobody is the operator in use: no take that names one has been asked for in this run. The backend hears an operator's name only with a take, whatever name the recording page shows. | *no take naming an operator has been asked for in this run yet, so no glove calibration is loaded; it is loaded for the operator named on the recording page when Record is pressed* |
| The name is too long to name files, or differs from another operator's only in capital and small letters on a disk that does not tell them apart. | The two sentences under "Whose files, and where they are kept". |
| Neither file is listed. | *there is no glove calibration for Alex; open Glove calibration under Settings, Devices to make one* |
| One file is listed. | *only the left glove has a calibration file for Alex, Alex_right.mcal is missing; calibrate the gloves again, the two files are made together* |
| A file is in the folder and CaptureServer does not list it. | *the capture server does not accept Alex_right.mcal: an empty file, a link or a file it cannot read is never loaded; calibrate the gloves again* (told apart from a missing file only where the backend was given the folder) |
| A save of this operator's pair was cut short and left a file missing. | *saving the glove calibration for Alex was cut short, so one of its two files is missing; calibrate the gloves again* (where the backend was given the folder; elsewhere it reads as a missing file) |
| CaptureServer was started without a folder. | *the capture server was started without a glove calibration folder, so no glove calibration can be loaded; whoever looks after the station starts it with one* |
| CaptureServer cannot list its folder, and no file is loaded. | *the capture server cannot list the glove calibration files (…); whoever looks after the station checks that folder*, with CaptureServer's own reason. It is asked again. |
| CaptureServer did not answer, and no file is loaded. | *the capture server did not say which glove calibration files it has, so none is loaded; it is being asked again* |
| CaptureServer listed the files and then refused them when capture started. | *the capture server refused the glove calibration files for Alex when capture started, so capture runs without them; calibrate the gloves again*. Capture comes up without the files instead of not at all. |
| CaptureServer refused the files when capture started, at a time when it could not list its folder (one that holds more than 2000 files, for one). | *the capture server refused the glove calibration files for Alex when capture started, since it cannot list the glove calibration files (…), so capture runs without them; whoever looks after the station checks that folder*, with CaptureServer's own reason. The remedy is the folder: another calibration would only add files to it. |
| A glove did not take its file. | See "A glove that does not accept its file". |
| A file that is loaded cannot be copied into takes. | See "A copy in each session". |

What Record answers on account of the gloves:

| When | The sentence |
| --- | --- |
| The take's operator has another pair than the one loaded, so capture restarts. | *capture is restarting to load the operator's glove calibration*, or *capture is restarting without glove calibration files, as the operator has none*. Press Record again once capture is back. |
| The take's operator is not the one in use, and capture is away for a change the backend made, for 30 seconds at most while no session runs. | The sentence the capture status line shows (see the next table), and nothing is changed. |
| The take's operator is not the one in use, and capture has not run for 3 seconds since the backend restarted it or brought it back. | *capture has only just come back; record again in a moment* |
| The take's operator is not the one in use, capture has settled, and the operator who was refused first while it changed is served first, for 5 seconds at most. | *a take that was asked for before this one is served first; record again in a moment* |
| CaptureServer could not say whether the take's operator has files, and another operator's files are loaded. | *the capture server could not say whether Sam has glove calibration files (…), so capture was left as it is; record again in a moment*. The reason is CaptureServer's own, *it did not answer in time*, *it has not answered yet* (the press did not wait for the answer) or *the look failed; see the backend log*. |
| The take's operator is not the one in use, and a take is being recorded or an interrupted take waits. | What holds it, by itself, and nothing is changed: *finish the take being recorded first*, or *an interrupted take is waiting; recover or discard it on the recording page first*. |
| A change of pair for the operator in use waits for a take. | *the glove calibration for Alex is not loaded yet: an interrupted take is waiting; recover or discard it on the recording page first; capture then restarts for it* |
| The loaded files changed in the folder, and capture has yet to be started again with them. | *the glove calibration files in the folder changed since capture loaded them; capture restarts between takes to load them as they are now* |
| The open batch was opened with other files and could not be ended, or was not ended within 5 seconds. | *start a new batch first: this one was opened with another glove calibration* |
| The gloves are being calibrated. | *the gloves are being calibrated, so the cameras and tracking are paused; they come back when it is finished or cancelled* |
| Calibration is required and the take's operator has no calibration that stands. | The sentence that says why, from the table above. |
| Calibration is required, and the folder has not been looked at yet for the copy of the files just loaded, or did not answer within 5 seconds when it was looked at for this take. | *the glove calibration files are still being checked for the takes' copy; record again in a moment* |
| Two operators' takes were asked for at the same moment, and the other's was dealt with first. | *the glove calibration for Sam is being looked up; record again in a moment* |

What the capture status line says while the backend itself keeps capture away or asks for it. None of these
sentences names an operator or a file, and while the backend restarts capture, holds it back or asks for it
again, Record is refused with the sentence of what it is doing:

| When | The sentence |
| --- | --- |
| Capture restarts for the pair of a take's operator. | *capture is restarting to load the operator's glove calibration*, or *capture is restarting without glove calibration files, as the operator has none* |
| Capture restarts because the loaded files changed in the folder. | *the glove calibration files in the folder changed since capture loaded them; capture restarts between takes to load them as they are now* |
| The gloves are being calibrated. | *the gloves are being calibrated, so the cameras and tracking are paused; they come back when it is finished or cancelled* |
| Capture is asked for after a calibration. | *capture is coming back after the glove calibration* |
| A start the backend asked for did not come through and is asked for again. | The sentence of what the backend was doing, then the reason and *trying again*: *capture is coming back after the glove calibration; the capture server cannot be reached; trying again*. The reason is *the capture server cannot be reached*, *the capture server did not answer as expected*, CaptureServer's own for a start it refused, or how the session ended. |
| A session the backend asked for had come to run, and then ended by itself. | *capture ended and is being asked for again; …; trying again*, with the reason |
| A restart had ended the session, and the backend began to shut down before it asked for the next. | *the backend is shutting down, so capture is not started again* |

### Files changed in the folder by hand

Capture reads the two files when a capture session starts, and a recording session copies them from the folder
when it opens. So that a take's copy is what capture ran with, the backend tells a loaded file by its bytes. From
the look it makes before capture is started with a file it keeps the file's size, its time of last change and a
hash of its bytes (of its first 8 MiB, which is more than a calibration file is expected to hold). It looks at
the folder again about once a second, and as a take of the operator in use is asked for. A file whose size and
time are as they were is taken to hold what it held. A file whose size or time differ is read again, and it has
changed only if its bytes differ; a file that is gone has changed. So a file that was only touched, and a folder
that gives a file's time coarsely or differently from one look to the next, cost no restart and no batch.

A change is a change of pair like any other: capture restarts between takes to load the files as they are, and
the open batch is ended. The tool, the status line during the restart and a Record pressed meanwhile say *the
glove calibration files in the folder changed since capture loaded them; capture restarts between takes to load
them as they are now*. While a take is being recorded the change waits, as any change of pair does.

Record reads the calibration folder: a take of the operator in use is admitted only after that look, so Record
answers as fast as the folder does, and waits 5 seconds for it at most. When the folder does not answer in that
time, what it holds is not known to be what capture loaded. The session the take opens is then given neither
file (see "A copy in each session"), and where calibration is required the take is held until a look answers:
*the glove calibration files are still being checked for the takes' copy; record again in a moment*.

When a file has gone, CaptureServer is asked what the pair is by then, capture comes up without the pair, and the
tool says what is missing (*only the right glove has a calibration file for Alex, Alex_left.mcal is missing; …*).
A session that opens before that is given neither file (see "A copy in each session"). A loaded file that went
and was put back by hand is loaded again when the page has the files looked for (**Look for the files again**):
it is not looked for by itself.

The comparison needs the folder: a backend that was not given the folder, or cannot read it, compares nothing.
Bytes changed in a way that leaves both the file's size and its time as they were are not seen, and neither is a
change past the first 8 MiB of a file that kept its size. A pair replaced by hand with other bytes costs a
restart of capture and the open batch. Only a guided calibration replaces the pair capture runs with at no
further restart: capture is given up for it anyway, and comes back with the pair it saved.

### A glove that does not accept its file

CaptureServer only checks that a file is there. Whether a glove takes it is the glove plugin's to say, once the
session runs and the glove is found: it then reports that hand with a failed calibration. The backend turns that
into a refusal of that file for that hand, for as long as the plugin reports it: *the right glove did not accept
Alex_right.mcal: a file made for another glove is refused this way; calibrate the gloves again with the gloves this
station uses*. The checklist's "Glove calibration" item then fails where calibration is required and warns
otherwise. The sentence is shown in the Glove calibration tool and, to a reader with the control token, as the
item's detail; where calibration is required it is what Record answers. The plugin gives one report for every
reason a glove may have, so the sentence names the usual one and does not claim it.

### A copy in each session

Each new session keeps a copy of the two files capture runs with, beside the station's calibration files and with
their hashes in the session's record: `glove_calibration_left.mcal` and `glove_calibration_right.mcal`. The names
are the same for every operator, because the recorder counts the names of a session's calibration files as part of
its configuration; whose files they are is the operator of the session's takes. A session opened while no file is
loaded declares the same two names and records them as absent.

A session is given both files or neither, never one. Only a pair the folder was seen to hold whole is copied:
with a file gone, a folder that cannot be read, or a folder that has not answered since the pair was chosen or
did not answer when it was looked at for the take, the session records both files as absent. Where calibration
is required the copies are required: the recorder opens
no session without them, and before it comes to that a take is held with the reason (*Alex_left.mcal is no longer
in the glove calibration folder, so takes cannot keep a copy; calibrate the gloves again or put it back*, or, for
a folder the backend cannot read, *the glove calibration folder cannot be read, so takes cannot keep a copy of
the files; whoever looks after the station checks that folder*). For the moment after a pair is loaded in which
the folder has not been looked at for it, and while a look made for a take has had no answer, such a take is
held with *the glove calibration files are still being checked for the takes' copy; record again in a moment*.
A backend that was not given the folder copies nothing
and says *the glove calibration files cannot be copied into takes: the backend was not told where they are kept;
whoever looks after the station sets that when starting it*.

The two names are part of every session's configuration at a station that runs the glove plugin, and of none at
a station that does not. A take left pending (interrupted) across a change of that cannot be resumed afterwards,
only discarded. So resolve pending takes before a station that runs the glove plugin is upgraded to a version of
this software that keeps these copies, and before the glove plugin is switched on or off.

### Using files made with the glove software

An operator whose gloves were already calibrated with the glove maker's own software has its two `.mcal` files, and
can use them in place of the guided calibration: in the Glove calibration tool, under **Start calibration**, *Use
calibration files made with the glove software* has one picker for the **Left glove** and one for the **Right
glove** (a file's name is never read for which hand it is, nor for anything but its extension), and **Use these
files** sends the two from the computer the browser runs on. The backend stores them as that operator's pair under
the names above, both or neither, in the way a guided calibration is saved, and replaces a pair the operator had.
The tool then shows the pair as *found*, and it is loaded when the operator next records, as any pair is; where it
replaces the pair capture runs with, capture restarts between takes to load it (see "Files changed in the folder by
hand"). The files are tried as they are: they must have been made by the glove software for this operator's hands
with the gloves this station uses, and the backend does not read them, so it cannot tell whether they are a
calibration at all. The gloves decide that when capture loads them. Record a take afterwards: a glove that did not
take its file is then named in the tool (see "A glove that does not accept its file"). At a station whose capture
loads no glove calibration the tool stores the files and says nothing of a take, as for a calibration made here:
no take there shows whether the gloves accept them. The tool refuses the files
in words when one is missing, is not named `.mcal`, is empty or is larger than 1 MiB, and, as it refuses a
calibration, without an operator name, while a take is being recorded or waits, while a calibration runs, and at a
backend that was not given the folder; nothing is stored then. While the two files are being written no take
starts: Record answers *glove calibration files are being stored for an operator; record again in a moment*. No
key presses this action.

**Taking the files out.** Where the tool shows an operator's pair as *found*, *Take these calibration files out*
gives the two files, to move the calibration to another station or to keep a copy. They are used as they are: the
other station takes them with *Use calibration files made with the glove software* above. **Download the
calibration files** has the browser save both, on the computer the browser runs on, as `<operator>_left.mcal` and
`<operator>_right.mcal`. The operator is written as in the folder's own file names (see "Whose files, and where they are kept"):
a name of letters, digits and `_` as it is, any other character by its number, so the names are safe on every
disk. A pair kept under the other spelling leaves under these names too. **Save a copy to a folder** has the
backend write the same two files into a folder on the station computer, the computer the station's software runs
on, which need not be the one the browser is on. Type the folder's full path (one that begins with `/`); the
browser remembers the folder typed last. The folder must be there already, since the tool makes none, and it may be
neither the glove calibration folder (or a folder in it) nor anywhere in the recordings; a link is followed first,
so one that leads there is refused too. Files of the same names already in the folder are left alone and the tool
asks *Left and right files for <operator> are already in that folder. Replace them?*; a folder or a link under
such a name is never replaced. Both copies are written or neither, and the tool then says where they are. Both
actions are refused in words while a calibration runs, for an operator without a whole pair, and at a backend that
was not given the folder. A take being recorded does not hold them: they read the files and change none. No key
presses either action.

### Making the files: the guided calibration

Open Settings, Devices, "Calibration tools", Glove calibration. Opening the tool has the operator's files looked
for and makes nobody the operator capture runs for; capture restarts over it only when the operator it already
runs for is found to have other files than the ones loaded, and then between takes. The tool first shows the
operator, the operator's two files and whether there is a pair to load (*found*, or *none to load*), the two in
use and the operator they are in use for, and what stands in the way, with **Look for the files again** (for
files put in the folder by hand, or put back there) and **Start calibration**. While capture runs for another
operator the tool says so, and when it takes up this operator's: *Capture runs with Sam's glove calibration.
Alex's is loaded when Alex next records; the cameras and tracking restart for it.*

1. **Start.** CaptureServer runs a calibration or a capture session, never both, and the backend holds the capture
   session. So the backend ends the capture session, and the cameras and tracking go away for as long as the
   calibration lasts. Every page says why: the capture status line reads *Capture unavailable — the gloves are
   being calibrated, so the cameras and tracking are paused; they come back when it is finished or cancelled*,
   and Record is held with the same sentence. A calibration never starts while a take is being recorded or an
   interrupted take waits; the tool then says *finish the take being recorded first* or *an interrupted take is
   waiting; recover or discard it on the recording page first*, and capture is not touched. It is refused before
   capture is touched, too, for a name too long to name the files, for an operator whose files this station's
   disk would confuse with another operator's, and at a backend that could not save the result.
2. **The steps.** The glove software decides the steps, and each is shown as it gives it: its instruction as the
   large line, with the glove, the step's number among that glove's steps, and its name. A step still to come is
   counted (*2 more steps to come.*), not named, because its words are not known until the software offers it.
   The left glove is done first, then the right.

   The station names one step in its own words, because the glove software's name for it sent operators to the
   wrong pose: the step the software calls *Touch your knuckles with your thumb* is titled **Touch your inner
   knuckle with your thumb** wherever it is named, in the list of steps and in the "step 4 of 8" line, and that
   name is the large line for it. The glove software's own instruction stays in view under it, marked as the
   software's: *The glove software says: Move your thumb to the base of your little finger and extend it outwards
   repeatedly*. Every other step is shown in the software's words alone. The station's names are one table,
   `STATION_STEP_TITLES` in `backend/egocap_web/glove_step_words.py`, keyed by the name the software gives the
   step (its spacing, capitals and closing full stop do not matter); one more line there renames another step.
3. **Ready.** No step starts by itself. For a pose, take it and press **Ready**. For a timed movement, press Ready
   and keep moving: the tool shows the seconds left and a meter. For a movement the software only gives an
   estimate for, press Ready as you begin; the tool says how long the software allows. Ready sends the token
   CaptureServer gave that step, and CaptureServer starts the step only if it is still the one waiting: a press
   that arrives late is refused and changes nothing (*that step is no longer the one waiting for you; the page
   shows the current step*).
4. **Cancel** at any point. Nothing is saved, and the operator keeps the files there were before: *the calibration
   was cancelled; nothing was saved, and the calibration there was before stays*.
5. **Saved.** When the right glove's last step is done the result is saved under the operator's two names, and the
   pair is looked for again. Only when it is found there to load does the tool say *Alex's glove calibration is
   saved for both gloves; capture loads it whenever Alex records*. Capture comes back with the pair of the
   operator in use, which is the new pair when the calibration was theirs, and the open batch is then ended so the
   next take's session copies it. A pair saved for another operator is loaded when that operator's take is asked
   for. The tool leads with how the calibration ended, then says what that means for the operator's files and how
   capture stands: *The cameras and tracking are back.* only once a capture session runs again, and until then
   the backend's own sentence for what it is doing about capture.

**Capture always comes back.** Whatever becomes of the calibration (saved, cancelled, failed, refused by
CaptureServer, an unexpected fault in the backend), the backend asks for capture again and keeps asking for as
long as it takes: while CaptureServer does not accept the start, and again when the session it was given ends by
itself. The capture status line and the tool say so, with the reason of the last try that failed: *capture is
coming back after the glove calibration; the capture server cannot be reached; trying again*. The waits between
the tries, and what is said once the session has come to run and is lost after that, are those of any restart
(see "Choosing and loading the pair"). The calibration must not be left running unattended, since the station
has no cameras meanwhile, and one left waiting for more than 10 minutes is logged as a station that is down:

- Closing the tool over a calibration it started asks first (*Closing cancels the calibration. Nothing is saved,
  and the cameras and tracking come back.*), then cancels it.
- A page that is closed or reloaded cancels it on its way out.
- A page that vanishes without a word (a crashed browser, a lost network) stops asking after the calibration. The
  page asks about twice a second, and the backend cancels a calibration nobody asked after for 20 seconds: *the
  calibration was cancelled because the page that started it stopped answering; nothing was saved, and the
  calibration there was before stays*.
- A backend that is shut down cancels it on CaptureServer. From the moment shutdown begins capture is not asked
  for again: a session that ends then stays ended, and where a restart had already ended the session the status
  reads *the backend is shutting down, so capture is not started again*. A glove calibration folder that has
  stopped answering does not keep the backend from exiting.

**What "saved together" means.** CaptureServer writes each glove's file by itself, under the attempt's own name
(`cal-…_left.mcal`, `cal-…_right.mcal`), never over an earlier file, and removes what an attempt wrote when the
attempt is cancelled or fails. Only a completed calibration leaves files, and the backend takes only a completed
one whose result names the two files of one attempt, one for each glove, as CaptureServer writes them: `cal-`,
twelve hexadecimal digits, then `_left.mcal` or `_right.mcal`. A result that names anything else is refused
before a file is touched: *the calibration finished, but the capture server named files that are not a
calibration attempt's, so they were not saved; nothing was changed; calibrate the gloves again*. So what a save
removes at its end is only ever an attempt's two files, never an operator's. It puts the two in place under the
operator's names in an order in which nobody who reads the folder finds a new file beside an old one:

1. It writes a marker file that says which of the pair's files there were, copies the two new files beside their
   names, and keeps a copy of the left file there was. These working files have names CaptureServer never lists
   (they begin with a dot and do not end in `.mcal`). Each is created as a file that must not exist yet, and never
   through a link.
2. It moves the right file there was aside, places the new left file, then places the new right file. In every
   state between, the pair has one file at most, and a pair of one file is refused by every reader of
   CaptureServer's list, whether or not it knows of the marker.
3. With the pair in place it removes the attempt's two files, which hold the same bytes, its working files and
   the marker. So calibrations leave no extra files in the folder.

If a step fails, the pair is put back as it was and the tool says *the calibration finished, but its files could
not be saved under Alex's name; nothing was changed, and the calibration there was before stays*. If the backend
dies part-way, the marker stays. Until the next save the pair is then whole or lacks a file, and one that lacks a
file is refused: *saving the glove calibration for Alex was cut short, so one of its two files is missing;
calibrate the gloves again*. The next save of that operator's pair first puts the pair back as it was before the
save that was cut short, then saves. So a pair is never used half new and half old, but after a save that was cut
short the operator may be left with no pair until they calibrate again.

"Saved" is said only once the pair was looked for again and found there to load. Files that are in place and that
CaptureServer does not offer are no calibration: *Alex's glove calibration was saved, but it cannot be loaded: …*,
with the sentence that says why. For a folder that does not take the files within 30 seconds the tool says *the
calibration finished, but the glove calibration folder did not take its files in time; if it takes them later,
capture restarts between takes to load them; whoever looks after the station checks that folder*: the save is
still out, and when the folder answers after all the pair is in place, is looked for again, and is loaded by a
restart between takes where it is the pair capture runs with. For a folder that was already not answering when
the calibration completed nothing is sent after it: *the calibration finished, but the glove calibration folder is
not answering, so its files were not saved and the calibration there was before stays; whoever looks after the
station checks that folder*. A calibration whose save fails or is never sent leaves the attempt's two files in
the folder under CaptureServer's own names.

**When it does not end in a saved pair.** The tool says how it ended in one sentence:

| How it ended | The sentence |
| --- | --- |
| The operator cancelled it. | *the calibration was cancelled; nothing was saved, and the calibration there was before stays* |
| No page asked after it for 20 seconds. | *the calibration was cancelled because the page that started it stopped answering; nothing was saved, and the calibration there was before stays* |
| CaptureServer ended it by itself. | *the capture server ended the calibration, as it does when it is stopped or restarted; nothing was saved, and the calibration there was before stays*. CaptureServer's last message does not say who cancelled; the backend knows whether it asked. |
| The glove software reported a failure. | *the glove software did not complete the calibration (…); nothing was saved, and the calibration there was before stays*, with the software's own reason as CaptureServer passed it on |
| CaptureServer could not establish what the glove software did. | *the capture server could not establish what the glove software did (…); nothing was saved, and the gloves may still be in use: restart the capture server if capture does not come back*, with CaptureServer's own account. This is the case of glove software that stops answering, whatever the cause; what it does without a licence is not established, and the tool does not say that a licence is missing. |
| The connection to CaptureServer was lost. | *the connection to the capture server was lost during the calibration; nothing was saved* |
| CaptureServer did not confirm a cancel within 30 seconds. | *the capture server did not confirm that the calibration stopped; nothing was saved: restart the capture server if capture does not come back* |
| CaptureServer cannot calibrate. | *glove calibration is not available on this capture server (…)*, with its reason: it was started without the folder, or the glove maker's calibration program was not found |
| CaptureServer stays busy. | *the capture server is still busy with another session (…); try again in a moment, and restart the capture server if this repeats* |
| CaptureServer could not be reached. | *the capture server could not be reached to calibrate the gloves; check that it is running, then try again* |
| A take began between the press of Start and capture being given up. | *finish the take being recorded first*; capture is not touched. |
| It completed without a file for each glove. | *the calibration finished without a file for each glove; nothing was saved* |
| It completed, and the files CaptureServer named are not the two of one calibration attempt. | *the calibration finished, but the capture server named files that are not a calibration attempt's, so they were not saved; nothing was changed; calibrate the gloves again* |
| It completed, and its files are not where the backend looks. | *the calibration finished, but its files are not in the folder this backend was given: the backend and the capture server must be started with the same glove calibration folder; nothing was changed* |
| It completed, and its files could not be put in place. | *the calibration finished, but its files could not be saved under Alex's name; nothing was changed, and the calibration there was before stays* |
| It completed, a step of the save failed, and the pair could not be put back. | *saving the glove calibration for Alex failed part-way and could not be undone; calibrate the gloves again* |
| It completed, and by then its file names were another operator's on this disk. | The sentence for names that differ only in capital and small letters (see "Whose files, and where they are kept"), with *; nothing was saved* after it. |
| It completed, and the folder did not take the files within 30 seconds. | *the calibration finished, but the glove calibration folder did not take its files in time; if it takes them later, capture restarts between takes to load them; whoever looks after the station checks that folder* |
| It completed while the folder was already not answering. | *the calibration finished, but the glove calibration folder is not answering, so its files were not saved and the calibration there was before stays; whoever looks after the station checks that folder* |
| It completed and was saved, and the pair cannot be loaded. | *Alex's glove calibration was saved, but it cannot be loaded: …*, with the sentence that says why |
| The backend met a fault of its own. | *the calibration stopped unexpectedly; see the backend log* |

A press the backend refuses changes nothing, and the tool shows the sentence:

| The press | The sentence |
| --- | --- |
| Start or **Look for the files again**, with no operator name. | *enter an operator name first: glove calibration files are kept under it* |
| Start, for a name too long to name files or one this disk would confuse with another operator's. | The two sentences under "Whose files, and where they are kept". |
| Start, at a backend that was not given the folder. | *glove calibration cannot be saved from this page: the backend was not told where the glove calibration files are kept; whoever looks after the station sets that when starting it* |
| Start, while a calibration runs. | *the gloves are already being calibrated* |
| Start, while a take is being recorded or an interrupted take waits. | *finish the take being recorded first*, or *an interrupted take is waiting; recover or discard it on the recording page first* |
| Ready, before CaptureServer has offered a step. | *the calibration has not reached its first step yet* |
| Ready, for a step that is no longer the one waiting. | *that step is no longer the one waiting for you; the page shows the current step* |
| Ready, as the calibration ends or after it. | *the calibration ended before the step was started*, or *that glove calibration has ended* |
| Ready or Cancel, for a calibration another has replaced. | *another glove calibration has taken the place of the one this page shows* |
| Ready or Cancel, where no calibration was started. | *no glove calibration has been started* |

A reason quoted from CaptureServer is shown only when it names no path; otherwise the tool says *see the capture
server's log*.

## Controller–glove offset

The controllers are tracked in the room and the gloves give the fingers relative to the wrist. This tool finds, for
each hand, the fixed transform from the controller to the glove's wrist, by matching the glove's fingertips, drawn
through the head camera's calibration, to where the fingertips really are in the head camera's picture.

It needs the head camera's intrinsics and extrinsics installed; without them it says to calibrate the headset first
and offers nothing else. The head camera of a take is the one its own session recorded in that role
(`camera_roles.json`), and the one the station assigns now only where the session states none. It refuses the
files too when they were solved for another camera than that one, and it refuses a position file that is not stamped with the tracking it was made with (see "The
calibration directory"): *calibrate the headset first: head_camera_extrinsics.json was made with another tracking
source or another tool: calibrate again*. When it pairs each frame with the tracking, it takes off the camera lag
stored in those extrinsics (none, when the file states none). So calibrate the headset and install the result
before fitting the glove offsets. The headset, both controllers and both gloves must be on and tracked. Strap the
controllers on the way they are worn for recording: the offset holds for that mounting only.

The hands are projected through the camera as the take saw it. For a take recorded corrected that is the corrected
pinhole camera its session's `rectification.json` describes, and the labelling step says so: *This take was
recorded corrected, so the hands are projected with the corrected picture's camera.* Otherwise it is the installed
lens: *The hands are projected with the head camera as calibrated, with the ... lens model.* While a run corrects
the head camera's video, the live guide projects through the corrected camera as well.

The stored lag was measured against the tracking times of the headset take, and the recorder moves tracking times
earlier by the station's `alignment.tracking_latency_s`. The headset solve writes the latency its take was recorded
under into the extrinsics file (`tracking_latency_s`) whenever the take states it. A file that has it has the lag
moved by what that latency has changed by in the take being labelled, and a take that does not say its own latency
is then refused. A file without it (placed by hand, or solved from a take that does not say) has its lag used as
stored: after changing `alignment.tracking_latency_s` on such a station, calibrate the headset again before fitting
the glove offsets. The time aligner applies the same rule to the takes it aligns (see "Camera lag in aligned
takes").

1. **Record.** 30 to 60 seconds with both gloved hands where the head camera sees them, fingers open. Turn and
   tilt each whole hand slowly (palm down, palm up, thumb up, fingers pointing up), holding each a moment, near
   the headset and again at arm's length: a fit passes only on frames that show the hand turned differently,
   and holds the hand more firmly when they also show it near and far (see Fit). The guide counts a hand
   at most every half second, while its controller is tracked, its glove sends finger joints and the controller is
   inside the picture. It counts neither hand in a moment the take stores no rows for, and says so (*Neither hand
   is counted meanwhile: only a moment the take holds the headset, both controllers and both gloves for can be
   labelled.*): the recorder writes a tracking row only while the headset and both controllers are tracked, and a
   glove row only while both gloves' wrists are. The take is ready when each hand has been counted 40 times. The
   hints name what is missing: the headset or a controller not tracked, a glove not sending joints, the hands out
   of view.
2. **Label.** The tool samples 40 frames of the take, spread evenly over every frame that shows a gloved hand,
   from the first of them to the last (`hand_view.build_samples`). A frame shows a hand when the take holds the
   headset, both controllers and both gloves for its moment, and a wrist is in the picture or within 200 px of
   it. No part of the take is left out: its first and last moments are sampled like any other. A take with fewer
   than 20 such frames is refused. Skip a frame where the hands are not yet up, not posed or out of view: a frame
   with no click on it takes no part in the fit. The installed intrinsics are scaled to the take's picture when
   it is the calibrated picture
   at another size; a picture of another shape is refused, since no scaling describes a crop or a stretch. Each
   frame shows the picture as recorded, the skeleton of each hand where the current offsets put it, the fingertip
   letters T I M R L (thumb, index, middle, ring, little), the calibrated wrist axes and the raw controller axes.
   The axes can be switched off.

   A click is sent, and every mark is drawn, in the library's pixel coordinates: a whole number is the middle
   of a pixel, so the picture runs from -0.5 to its width less 0.5 (`camera_model`'s convention, which the page
   names `PICTURE_CORNER_PX`).

   Before any click, a band across the top of the labelling surface shows what the session warns of
   (`warnings`), then what to check first: *Before the first click, go through a few frames with the axes shown
   and check that the faint controller axes sit on the real controllers and move with them. If they do not, the
   head camera's position on the headset is off: repeat the headset calibration first, because offsets fitted here
   would only hide it.*

   A click is matched to a fingertip by that fingertip's place in the glove's skeleton, so the session checks that
   the recorded skeleton runs as a hand does: each finger's joints successively further from the wrist. A hand
   whose joints do not, in most of the sampled frames where they can be judged, is named in the warnings: *The
   left glove's skeleton is not in the expected joint order: in most frames its fingers' joints do not lie
   successively further from the wrist. Do not click on it: offsets fitted to this skeleton would be wrong.* The
   check is by take, not by frame, because a fist breaks the order in a sound skeleton.
   - Pick a fingertip, then click where that fingertip really is. Picking never depends on hitting a mark in the
     picture: above the picture each hand has a row of five buttons, thumb to little finger, each showing its
     letter, its key and a tick once the fingertip has a click on the frame. The number keys pick as well: 1 to 5
     for the left hand's thumb to little finger and 6 to 0 for the right hand's. The number row's keys pick by
     their place, whatever they type: on a keyboard whose digits need Shift the row picks without it, and its
     keys that type a minus or an underscore pick too (there the number pad's minus, the wheel or the button
     zooms out). The number pad picks by the digit it types; with NumLock off its keys are arrows, and the tool
     takes none of them, so a number meant as a pick never changes the frame. A fingertip's lettered control in
     the picture picks it too.
   - After each click the same hand's next fingertip without a click on the frame is picked, so a hand is five
     clicks in a row: press 1, click the left thumb, index, middle, ring and little fingertips, press 6 and do the
     same for the right hand. While a fingertip is picked every click on the picture is a placement, on a mark or
     not; to place another fingertip, pick it.
   - Before a hand is fitted its fingertips can be drawn on one another. Lettered controls that would overlap are
     fanned out on a ring round their fingertips, each joined to its fingertip by a line, so every one can be
     read and clicked; no two controls are ever drawn nearer than their own width.
   - A click for the same frame, hand and finger replaces the earlier one. Undo, or Backspace, takes back the
     last click on the frame and picks its fingertip again: a click that replaced an earlier one gives way to
     that earlier click, and any other is removed. A Backspace held down takes back one click, not one for
     every repeat. Escape lets go of a picked fingertip; it does not close the tool.
   - Previous and Next, or the left and right arrow keys, change frame. A picked fingertip is let go of.
   - The picture has the room the dialog can give it, with the picker and the view's controls in a strip beside
     it; a frame of another shape than that room is shown whole with bars beside it. **Zoom** with the wheel
     (about the pointer), the − and + buttons or the − and + keys, up to eight times; *Whole frame*, or F, shows
     the frame whole again. A zoomed picture is moved by dragging it, or with Shift and an arrow key. The zoom
     and the place are kept from frame to frame. A drag never places a click, and a click lands on the pixel
     under the pointer at every zoom.
   - The marks drawn over the picture (lines, rings, letters, axes) keep their size on screen at every zoom.
     *Skeleton* draws the skeleton's lines as they are, faint, or not at all, so the real fingers under them can
     be seen; H steps through the three. The fingertips' rings and controls stay.
   - Spread the clicks over frames that show the hand held in different ways, both hands and several fingers.
3. **Fit.** Fit is offered once a hand has three clicks. Each hand with at least three usable clicks is fitted; a
   hand with fewer keeps the offsets it had. The fit works out where each glove's wrist sits relative to its
   controller, from the clicks on every frame.
   - The Fit card shows each hand as one block. Its face holds the hand's name, its state (**Not fitted yet**,
     **Needs more** or **Good**; *As installed* for a hand left at the offset the station has), the one figure
     to watch (*Fingertips held to ±N mm (needs 3 mm or less)*) and at most one sentence on what to do next: for
     a hand that is not fitted, *Click at least three of this hand's fingertips, then press Fit.* and then *Press
     Fit.*; for a fit that needs more, the backend's sentence. Everything else is behind the block's **Details**,
     closed until opened: the clicks placed, the fit's error and what it rests on, and the fitted offset.
   - A hand's fit **passes**, and only then may be installed, when all of this holds for that hand. The
     requirements are looked at in this order, and the one sentence on the hand's face names the first that
     is not met:
     1. It did not stop at the furthest offset the tool fits (*The fit of this hand stopped at the furthest
        offset this tool fits: strap the controller nearer the wrist and record again.*).
     2. Its clicks have no second answer (*Click this hand on frames where it is turned differently: these
        clicks fit it turned another way as well.*; see below). While the hand is also clicked on fewer than
        5 frames the sentence counts the frames still needed as well: *Click this hand on 3 more frames where
        it is turned differently: so far these clicks fit it turned another way as well.* Over one to three
        frames a second answer is usual and says nothing against the clicks; the other hand may read *Click
        this hand on 3 more frames.* on the same frames, because whether a second answer exists depends on
        how each hand is posed there.
     3. The hand is clicked on at least 5 frames (*Click this hand on 3 more frames.*) with at least 8 clicks
        in all (*Click 2 more fingertips of this hand.*).
     4. Those frames show the hand turned differently: its orientations in the camera lie at least 15° from
        their mean, as a root mean square (*Click this hand on frames where it is turned differently.*).
        Frames of one pose give a few degrees however many they are; a take recorded as the tool asks gives
        30° and more.
     5. Its clicks hold its fingertips to 3 mm or less (*Click this hand on more frames where it is held
        differently (turned, tilted, nearer, farther).*). This is the figure on the hand's face until it is met.
     6. It predicts frames that were left out of it: each clicked frame is predicted by a fit of the other
        frames' clicks, and the root-mean-square error of all clicks so predicted is at most 1% of the
        picture's longer side, 12.8 px in a picture 1280 px wide (*Check the clicks on this hand, starting
        with frame 7: the other frames put its fingertips elsewhere.*). The frame named is the one the others
        agree with least, as the page numbers its frames. With more than twelve frames clicked, they are left
        out several at a time.
     7. It leaves its own clicks no further off than the same 1% (*Check for a click on the wrong fingertip of
        this hand, and that the controller axes follow the controllers.*; if the axes do not, repeat the
        headset calibration).

     Where requirement 2 or 5 holds a hand whose frames already differ enough (requirement 4 is met) and
     that has fewer than two clicks a frame, the sentence is *Click more fingertips of this hand on the frames
     already clicked.* instead: one fingertip a frame does not hold the hand however many frames there are.

     Beside Install the same sentences name the hand (*Click the left hand on 3 more frames. Click the right
     hand on frames where it is turned differently.*). After a fit the skeletons are drawn again, so page
     through the frames and check that the fingertips sit on the fingers.
   - The figure on the face, *Fingertips held to ±N mm (needs 3 mm or less)*, is how far an open hand's
     fingertips may lie from where the fit puts them, as one standard deviation, predicted from where the
     clicks lie and how far off clicks are (the larger of the fit's own error and 0.4% of the picture's longer
     side). It falls as clicks are added on frames where the hand is held differently and on fingertips that
     are not in a line; clicks on neighboring frames, or on two neighboring fingers, hardly move it. Clicks
     that leave some direction free altogether read *Fingertips not held by these clicks*. It is a prediction
     from the clicks and a model of their error, which is why the rule does not rest on it alone: the frames'
     spread asks nothing of the clicks, and the frames left out are predicted whatever the clicks' error is.
     None of the three sees a glove whose skeleton is wrong or a head camera that is off: the controller axes
     are for those.
   - Once a hand's fingertips are held to 3 mm or less and another requirement holds it, the face shows that
     requirement's figure in place of the fingertip figure, so the figure is the one the sentence is about:
     *Clicked on N frames (needs 5 or more)*, *Fitted on N clicks (needs 8 or more)*, *Frames turned N° apart
     (needs 15° or more)*, *Frames left out predicted to N px (needs 12.8 px or less)* or *Clicks matched to
     N px (needs 12.8 px or less)*. A requirement with no figure (a second answer, a stop at the furthest
     offset) leaves the fingertip figure where it is.
   - A fitted hand's Details hold the evidence, each figure beside what a pass needs: *N clicks placed*; *RMS
     N px over N clicks on N frames*, the clicks and the frames as the backend counted them (the RMS is the
     root-mean-square distance, in pixels, between each clicked fingertip and where the fitted offset draws
     it); *Views: turned N° apart (needs 15° or more); farthest N times as far as nearest*; *Frames left out:
     predicted to N px (needs 12.8 px or less)*, or *none yet, the clicks are on one frame*; and the offset
     the fit left, *Offset from the controller: turned x N°, y N°, z N°; wrist origin at x N mm, y N mm, z N mm.*,
     where an offset no strap would leave can be seen before it is installed. The millimetres say where the
     wrist's origin lies along the controller's axes as drawn, which is minus the file's `trans_offset_m`.
   - The state is the backend's word for the fit: `pass` reads **Good** and `review` reads **Needs more**. The
     word and the install go by the one rule above.
   - Every threshold was chosen on synthetic labelling sessions with known truth: 40176 fits over takes of one
     pose, of one pose wandering by 6° to 45°, and of two, three and five poses; clicks 1, 3 and 8 px off;
     3 to 40 labelled frames, spread over the take or neighboring, five or three fingertips a frame or three
     in a line; three cameras; and sessions in which one frame's clicks are misplaced. 5065 of those fits put
     the fingertips more than 1 cm from the truth. The rule before this one (8 clicks over 3 frames, held to
     8 mm) passed 384 of them, the worst 22 mm off; this rule passes none, and the worst fit it passes is
     7.2 mm off. In that data the 3 mm bar is what keeps them out: at 3.5 mm one fit 10.4 mm off passes, and
     at 4 mm two. Of fits on five frames or more, 26% were more than 1 cm off where the frames showed the
     hand turned less than 9° apart, 11% from 9° to 15°, 5% from 15° to 28° and 2% above; takes of one pose
     stayed under 7° and takes of two poses or more began at 28°. Clicks 3 px off were predicted, left out,
     to within 6.4 px in 99 fits of 100, and one frame of misplaced clicks among five or six was predicted
     further off than the limit in 39 to 76 sessions of 100, depending on how they were misplaced. How far
     the hand is seen near and far is shown and not required: no fit that passed was the worse for a small
     ratio.
   - What it costs. On a take that shows two poses or more, with frames spread over the take and every
     fingertip clicked, careful clicks (1 to 3 px off) pass at the fifth frame on three poses or more and at
     the seventh on two, where three frames used to be enough. Clicks 8 px off pass after about 12 frames on
     five poses and 33 on two, or sooner once they are placed again with the zoom. A take of one pose never
     passes, however many frames are clicked: record it again as the tool asks.
   - A fit searched for from every orientation compares the answers its starts reached. When a wrist turned more
     than 30 degrees from the chosen one leaves the clicks an error that is as good, the clicks do not say which
     of the two the hand is: the fit needs more, with the sentence above, and cannot be installed. As good is no more than half as much again as the chosen answer's error, or
     no more than what a carefully placed click is taken to be off by, 0.4% of the picture's longer side (5 px in
     a picture 1280 px wide); the 1% above is what a fit is forgiven, and is not the bar here. Clicks on one
     frame often do this. A hand seen from one side in every frame has a tilted second answer too, a few times
     the clicks' error off (11 px against 4 px on the mock operator's motion), which enough clicks tell apart
     and which is not flagged. On synthetic takes with clicks three pixels off, a wrist a quarter or a half turn
     from the start about any axis was fitted to within 2 degrees and 5 mm; a search takes a few tenths of a
     second a hand.
   - The one line under the Fit card's title says where the fit starts. A station with no offsets installed
     starts each hand from the nominal mounting of a controller on a glove: *Starts from how a controller is
     usually worn.* Each hand is first drawn that way, and the fit does not depend on it. So does one whose
     installed offsets are not stamped with the tracking they were made with, and the band of warnings says so:
     *wrist_calibration_offsets.json was made with another tracking source or another tool: calibrate again.
     The fit does not start from that file, and installing replaces it.* (of offsets that state no pose source
     at all: *wrist_calibration_offsets.json does not state its pose source: calibrate again to stamp it. The
     fit does not start from that file, and installing replaces it.*) So does one whose installed offsets are written in a newer layout, with that
     file's refusal in the same band, before any click: the install would replace a file a newer version of the
     software wrote. So does one whose file states another correction (`corr_left_deg`, `corr_right_deg`) than
     this software's `[0, -90, 0]`: its rotation and translation are only half of the wrist, and finished with
     this software's correction they would be another wrist than the file's own readers rebuild. The band says
     so before any click: *wrist_calibration_offsets.json was made with another correction between the
     controller and the wrist than this software uses, so the fit starts from the nominal mounting and not from
     that file. Installing replaces it, and the file it replaces is kept in the archive.* A stated correction
     within a hundredth of a degree of this software's is this software's: a written file rounds. A file
     that cannot be read at all (*wrist_calibration_offsets.json is not valid JSON. The fit does not start
     from that file, and installing replaces it.*) is said in the band too, before any click: such a file has
     no key to keep. Otherwise *Starts from the offsets installed on this station.*
   - The file is shared with tools that keep other keys in it, at the top level and inside each hand's entry.
     An install here writes this tool's keys and carries every other key over with the value it had. A file
     that holds none of this tool's offsets (no `hand_<side>_pico_rotation` or `hand_<side>_pico_translation`
     for either hand) is no damaged file: *wrist_calibration_offsets.json holds no offsets of this tool yet,
     so the fit starts from the nominal mounting. Installing adds them and keeps what else the file holds.*
     One that holds them for one hand says which, and starts both hands from the nominal mounting. An offset
     of this tool that is there and malformed is flagged in the file's own words, followed by *The fit does
     not start from that file's offsets, and installing replaces them; what else the file holds is kept.*
     The setup checks and the calibration overview do not read these keys: they say the file is there, when
     it was made and with which tracking, whether or not it holds this tool's offsets.
   - The nominal mounting is one fixed orientation, the same for both hands and for every take
     (`wrist_offset.NOMINAL_START_ROT_DEG`, `[0, 180, 0]`), with the wrist origin at the controller's. It is the
     untouched controller frame turned half a turn about the back-of-hand normal: the controller points back
     along the forearm with its top toward the little-finger side. In the terms of the OpenXR aim pose (X right,
     Y up, -Z along the pointing ray) the fingers run along the controller's +Z, away from the pointing ray; the
     thumb side lies along its -Y; and the back of the left hand faces the controller's left side, the back of
     the right hand its right, so the two hands are mirror images. An untouched controller frame is the hand of
     someone holding the controller, fingers along the pointing ray: started from, it draws a hand held palm
     down with its fingers toward the wearer and its thumb on the outer side, half a turn from the glove. The
     nominal draws such a hand the right way round, and no closer than that. A real mount also tilts out of that
     orientation by some tens of degrees, so the drawn hand leans away from the real one until the first fit.
     The nominal is not the default this repository's glove plugin ships (`kLeftHandOffset`,
     `kRightHandOffset`), which is for another headset's controller on the glove maker's mount and lies about
     156 degrees from it. The nominal only says how a hand is first drawn. A mount it does not suit is drawn
     wrong until the first fit, or until it is turned by hand, and is fitted all the same.
   - A hand that is still drawn the wrong way round can be turned by hand, a quarter turn at a time, until it
     is fitted. Each such hand's block has two small buttons, whose titles say what they do: **Roll** (a quarter turn about the hand's own length: the
     fingers keep pointing the same way and the palm faces another) and **Swing** (a quarter turn end over end:
     the fingers point another way); between them they reach every way round. The fit does not need it: it is
     for an operator who would rather click on a hand that is drawn the right way round, and the fit tries every
     way round whether a hand is turned or not. A turn becomes part of
     where the session starts, so Reset keeps it. A hand that has been fitted, or that starts from installed
     offsets, is not turned (*This hand has been fitted. Reset to turn it by hand.*).
   - A controller can be strapped on any way round, so a hand at the nominal is searched for from every
     axis-aligned orientation, which takes longer, at each fit until one over
     enough clicks (8 clicks over 3 frames, less than a pass needs) has settled it. A hand with installed offsets is fitted from
     them, and searched for once when its clicks are enough. After that a hand is searched for again when its
     clicks are not the very ones the search found one answer to (one added, removed or placed again), when
     they weigh otherwise than in that search or the hand is no longer where it left it (the first Fit after
     the search, and any Fit after other clicks moved the hand), or when its
     offset leaves such clicks further off than 1% of the picture's longer side. A fit from one start says
     nothing of a second answer, so one whose search could not be made is not installed: *Fit this hand again:
     whether these clicks fit it turned another way as well was not tested.*
   - Clicks an earlier fit already used and new ones share the weight equally, and a click far off (beyond about
     50 px) counts for less than its distance. Replace a wrong click all the same.
   - A fitted wrist lies within `TRANSLATION_BOUND_M` (20 cm) of the controller's origin along each of its axes. A
     fit that stopped on that limit is not the offset the clicks ask for and cannot be installed: strap the
     controller nearer the wrist and record again.
   - Reset returns to the starting offsets and clears every click and fit.
4. **Install.** Allowed once both hands have a fit, or, when the fit started from installed offsets, once one
   hand has (one hand may then be fitted again alone), and once each fitted hand passes; the tool says what is
   missing, in one line beside the button. A session that started from installed offsets and has fitted no
   hand has nothing to install, since its offsets are the station's file as it stands: *Fit a hand first.* Install is also held while a fitted hand has a click placed or
   corrected since its fit (*A fitted hand has clicks its fit did not use. Press Fit to use them, or remove them,
   before installing.*): what is installed is the fit, and the fit has not seen that click. It writes `wrist_calibration_offsets.json` for this station, archives
   the file it replaces and stamps the ledger under `wrist` (the button's title says so), and ends
   the open recording batch as the headset install does. When the file went in and the ledger could not be
   written, the offsets are installed and the batch is ended all the same. The tool then shows *✓
   wrist_calibration_offsets.json was installed.* beside the backend's sentence, *wrist_calibration_offsets.json is
   installed, but the calibration log was not updated*, with what became of the batch, and the warning stays until
   an install that is logged. When neither the install's answer nor the session could be read, the tool does
   not say *Not installed*: *This install failed, and it is not known whether it was carried out*, with *Press
   Install again to be sure the offsets are installed. If they went in the first time, the batch that is open
   does not carry them: start a new batch on the recording page before recording.* An Install refused after
   that (*Not installed this time, and it is still not known whether the install before was carried out*)
   leaves the doubt and the advice standing, until an Install answers.
   Nothing is installed once the head camera role is filled by another camera than the one the hands were
   labelled in, or by none: *These offsets were fitted through camera 'a', and the head role is filled by 'b'
   now; nothing was installed. Prepare the frames of a take of the camera now in the role, or give the role back
   to 'a'.*

Preparing the frames and fitting use the processor a take needs, so neither starts while a take is being recorded
or was asked for, and one under way gives up when a take starts (*A take is starting, so the frames were not
prepared. Prepare them again once it has ended.*, *A take is starting, so nothing was fitted. Fit again once it
has ended.*). Nothing is lost: the session and its clicks are as they were.

A labelling session stands for what it was prepared from. When the head camera's calibration, the station's
wrist-offset file (whatever the fit started from: one installed meanwhile is another calibration this install would
replace), the take, its record of a corrected camera included, or the calibration directory has changed since, the
tool refuses to fit or install, says which (*The headset calibration changed since this session was prepared. Prepare the frames again.*) and offers
*Prepare the frames again*. A tool that is closed and opened again finds the session it left; when that session is
over, its first step says so and offers *Prepare the frames again* in place of *Continue labelling*. When another
browser has prepared a newer session, the older page is told its session was replaced and offers to open the newer
one; nothing placed in the older one is fitted or installed.

Preparing the frames of a long take can outlast the page's wait for the answer. The backend prepares on all the
same, so the page then asks which session the backend holds: one prepared since from the take that was asked for
is opened for labelling, and only when there is none does the page say the frames could not be prepared. **Try again** asks the same first, and
prepares the take again only when there is still no new session.

## Rectification

Rectifying a picture resamples it into the picture an ideal pinhole camera would have taken from the same place:
straight lines come out straight, and a camera matrix with no distortion describes the result. The Rectification
tool chooses that corrected picture for each camera role and saves the choice. Nothing in the backend or the page
corrects video: when the capture stack starts, the launcher plans each saved choice for the picture the camera
bridge receives, writes it as a remap table and starts the bridge with it, and the bridge's GPU step applies the
table to every frame before the video is published. Where the choice states an oversample, the table makes a
picture that many times the size and the bridge's own downscale shrinks it to the size chosen. What is published is
what is shown and recorded.

The order of work on a station whose camera's picture is to be corrected:

1. Start the capture stack with that camera's video as received: with nothing saved for it yet, or with the
   launcher's `--no-rectify`.
2. Calibrate the camera's lens and install the result: with Headset calibration for the head camera, with
   Wrist camera calibration for a wrist camera.
3. In the Rectification tool, switch the camera's correction on, choose the corrected picture, preview it (the
   calibration take just kept serves as the picture) and save.
4. Start the capture stack again. The video is corrected from then on, and the tools that look through the
   camera (a position-only solve, the glove tool) use the corrected camera.

Calibrating that lens again later needs a run started as in step 1.

Three places say whether a camera's picture is corrected, each from what was done and never from what is saved.
On the recording page every live camera tile carries a mark beside the camera's name: *Corrected* when this run's
camera bridge corrects that camera, *As received* when it publishes the picture as the camera sends it, and no
mark when the run cannot tell (the backend was given no report of the camera streams or could not read it, the
bridge does not carry the camera, or the page has no control token yet); a correction that is saved and waits for
the next start reads *As received* until then. In the recordings browser a take's folder lists each of its
cameras with *Corrected*, *As received* or *Not known*, and inside the take each camera's video carries the same
mark, read from the session's `rectification.json`. From a terminal, `uv run python
tools/check_take_corrected.py <session>/episode_N` (or a session's folder, for every finished take in it) prints
`CORRECTED` with the corrected size and the lens model, or `NOT CORRECTED`, for each camera, and exits with 0
only when every camera of every take given is corrected, with 1 otherwise and with 2 for a folder that is no
take; it reads the same record and writes nothing.

### The tool

The tool opens with *This tool chooses how each camera's picture is corrected. The correction is applied by the
camera bridge when the capture stack starts; recordings then hold the corrected picture and say so.* Each camera
role has a card. This tool needs the control token only; no operator name is recorded with a saved choice.

**Notes on the station.** Above the cards the tool shows what holds for the station's rectification as a whole,
in the backend's words:

- *The saved rectification choices are not used: plan.json is not valid JSON. Saving from this tool replaces the
  file with what its controls show.* The plan file is there and cannot be understood (the middle is the reader's
  reason). The launcher refuses to start on such a file. Nothing is listed as saved, and Save is offered with
  nothing changed (*The saved plan file cannot be used: Save replaces it with what the controls show.*), so one
  press writes the file again.
- *This run was started with rectification switched off: saved corrections are not applied until the capture
  stack is started without that option.* The launcher was given `--no-rectify`.
- *This tool cannot tell what this run applies: the backend was given no report of the camera streams, as when it
  is not started by the launcher.* The cards then say nothing of what this run corrects.
- *The launcher's report of this run's camera streams could not be read, so what this run applies to each camera
  is unknown and no take is recorded. Start the capture stack again.* The launcher named its report
  (`EGOCAP_STREAMS_STATE`) and the backend could not use the file. Unknown is never taken for "nothing is
  corrected": recording is held for the whole run, on the recording page too (*the launcher's report of the camera
  streams could not be read, so a take could not say whether its video is corrected; start the capture stack
  again*), no lens is calibrated, and a preview uses no live picture, since that picture may be the corrected one.
  Of the notes above, only the one about the plan file is given beside it.
- *The launcher takes camera 'cam_b' for the left wrist camera and applies that role's correction to it, and the
  station's roles give the left wrist camera to camera 'cam_c'. The rectification tool shows the station's camera
  for the role, with what this run applies to that camera. Start the capture stack again to apply the station's
  roles.* The roles in effect decide which camera a role is, as they do at the next start: the listing, the
  preview and the save work on the camera those roles give the role, with that camera's own stream whatever role
  this run started it as, and the role's lens file, which followed the camera, is held against it. The note's
  middle sentence says which camera the tool shows: the station's, as above; *the launcher's camera for the
  role*, where the roles give the role to a camera this run does not bridge; or *no camera for the role*, where
  they give it to none and the launcher's camera to another role.

**What a card says.**

- The calibration the correction rests on: *Rests on head_camera_intrinsics.json: Fisheye lens model, error 0.13
  px, calibrated ...*, or *Not calibrated yet: ... is not installed. Calibrate this camera's lens with Headset
  calibration first.*
- The stream, when the launcher bridges the camera: *The camera bridge receives 2560 × 1984 px and publishes 1280 ×
  992 px, the picture divided by 2.* For a corrected stream with an oversample it names both sizes: *The camera
  bridge receives 2560 × 1984 px and publishes 640 × 480 px, corrected at 1920 × 1440 px and shrunk by 3.*
- What this run does, when the launcher's report was read: *Not corrected in this run: its picture is shown and
  recorded as it is received.*, or *Corrected in this run to 1920 × 1440 px (balance 0, field-of-view scale 1):
  113.1° across, 97.3° down, 0% of the picture without a source pixel.* The parenthesis names the oversample when
  it is above 1 (*balance 0, field-of-view scale 1, oversample 3*), and, for a run started from a stated view, the
  matrix in place of balance and scale: *(stated camera matrix: fx N, fy N, cx N, cy N)*.
- For a camera the launcher does not bridge: *The camera bridge does not carry this camera in this run, so a saved
  correction is not applied to it.* It is said before anything is saved, so that the switch is not taken for one
  that does something in this run.
- Whether what this run applies is still what is saved and installed (see "Saving, and what "restart needed"
  looks like").
- *This calibration cannot be corrected with:* and every reason, when the installed calibration fails a gate (see
  "Why a calibration or a choice is refused"), was solved for another camera than the one in the role, or is not
  for the picture the bridge receives by the divisor it declares. Such a card keeps only the switch, so that a
  correction saved for it can be switched off: *A correction is switched on for this camera, but its calibration
  cannot be used: the capture stack will not start with it. Switch it off, or calibrate the lens again.* (for a
  camera the launcher does not bridge, without the clause about the start).
- *The planner warns of the correction saved for this camera:* and the planner's warnings for the choice that is
  saved and switched on (see "What a plan reports"). They are there without a preview, and after the capture
  stack has applied the choice.
- *The planner refuses the correction saved for this camera: ... The capture stack will not start with it. Change
  it and save, or switch it off.* when the choice that is saved and switched on cannot be planned from a
  calibration that is sound (the listing's `plan_problem`; the middle is the planner's sentence, and the sentence
  about the start is left out for a camera the launcher does not bridge). Every control of the card stays, since
  changing the choice is the cure.

**The controls.**

| Control | Meaning |
| --- | --- |
| *Correct this camera's picture* | On or off. A role that is switched off is saved with its other values all the same (`"enabled": false`), so that they are there the day it is switched on. |
| *Output width (px)*, *Output height (px)* | The size of the corrected picture, which becomes the size published and recorded. Both even, and no larger than `MAX_OUTPUT_SIDE_PX`. A card with nothing saved starts at the size the launcher publishes the camera at, when it reported one. |
| *Balance* | A slider from *0: only pixels the camera supplies* to *1: the whole field of view*. At 0 the corrected view just stays inside the border of the camera's picture; towards 1 it widens to hold more of what the lens sees, and the corrected picture gets regions no source pixel fills. |
| *Field-of-view scale* | *A field-of-view scale above 1 widens the corrected view, and one below 1 narrows it.* It acts on the view the balance chose. |
| *Oversample* | A whole number of at least 1 (see "Oversample"): *With an oversample above 1 the correction is made that many times larger each way, and the camera bridge shrinks it to the output size: fine texture then does not shimmer where the corrected picture is much smaller than the camera's. The output size stays the size that is published and recorded.* The page holds Preview and Save for a value that is not one (*The oversample must be a whole number of at least 1.*); the upper bound is the planner's, whose refusal is shown. |
| *View* | *Fitted from the balance and the field-of-view scale*, or *Stated camera matrix* (see "The stated view"). The second opens the fields *fx (px)*, *fy (px)*, *cx (px)* and *cy (px)*, empty: *The corrected camera's focal lengths and principal point, in pixels of the output size above. The matrix has no skew and its last row is 0 0 1. Paste four numbers (fx fy cx cy) or a whole 3 × 3 matrix into any of the fields. The balance and the field-of-view scale do not apply to a stated matrix.* The balance and the scale are held meanwhile, and Preview and Save wait for the four numbers (*The stated camera matrix needs fx, fy, cx and cy as numbers, with fx and fy above 0.*). A pasted matrix that is no pinhole camera's fills nothing: *Not pasted: that matrix has a skew, or a last row other than 0 0 1, which a stated view cannot have.* A saved plan that states a matrix opens in these fields. |
| *Allow borders* | *Off, a plan that would leave part of the corrected picture without a source pixel is refused. On, that part stays empty.* Empty means black, in the published and recorded video too. The bridge's step fills a chroma sample only when one of the two luma entries it is derived from has no source pixel; where both have one, a position past the source's chroma plane is clamped into it, so a view that reaches the source's border keeps its colour there (the **Chroma** rule of [`GPU_PROCESSING.md`](../camera_livekit_bridge/GPU_PROCESSING.md)). |

**Preview.** *Preview* plans the card's values as the launcher will and shows:

- *As received, with the area kept outlined*: the picture as the camera delivers it, with the outline of the area
  the corrected picture is taken from, and *Corrected*: that picture as it would be published, made by one
  bilinear pass through the plan's maps and, above an oversample of 1, a box filter by the oversample, which are
  the rules of the GPU step and of the bridge's downscale. The backend computes the preview with OpenCV; the bridge
  takes no part in it. Each picture is shown with its size.
- Where the picture came from: *The picture is from the live camera.* or *The picture is a frame of the newest
  recorded take that holds this camera's picture uncorrected: the backend has no live picture of it.* The backend
  holds a live picture only of cameras CaptureServer delivers to it directly, and never previews on the live
  picture of a camera whose video this run corrects. Otherwise it uses the middle frame of the newest kept take
  that holds the camera's video as received at the size the calibration was solved at, so a preview of a camera the
  bridge publishes needs a take recorded while its video was not corrected; the calibration take serves. A take
  of another size is passed over. Without either the card says *No picture to
  preview with: there is no live picture of this camera as it is received, and no recorded take that holds its
  picture uncorrected. Record a take with the capture stack started without rectification.*
- The planner's figures: *Without a source pixel* (the share of the corrected picture), *Field of view* (across and
  down), *Source pixels per output pixel* (at the centre and at the worst place, for the one pass through the
  maps) and *Principal point*. Above an oversample of 1 a row *Corrected at* gives the size the table makes: *1920 ×
  1440 px, then shrunk by 3 to the output size*, while the corrected picture keeps the published size under it.
- The planner's warnings, in its own words (see "What a plan reports").
- *The planner suggests an oversample of 3 for this view.* with the button *Set the oversample to 3*, when the
  plan's `suggested_oversample` is above the oversample that was previewed.

A choice the planner refuses is shown as its one sentence and the earlier pictures are cleared. The picture must
be of the size the calibration was solved at; a calibration stamped with a divisor has it enlarged by that divisor
to stand for the bridge's picture, so the figures are those of the plan the launcher will build. When the controls
are moved after a preview, the pictures stay with the note *These pictures are of other values than the controls
hold now. Preview again to see what the controls give.*

**Saving, and what "restart needed" looks like.** *Save* sends every role's choice in one request. The backend
plans each choice that is switched on before it writes anything, because a choice that cannot be planned would
stop the next start; a refusal names the camera (*Not saved — Ego (head): ...*) and nothing is written. Closing
over unsaved choices asks *Discard unsaved changes?*

Saving changes no picture of the run in progress: the bridge reads its table once, when it starts. A saved choice
waits for the next start of the capture stack only where that start would apply it, and the page names the
cameras it holds for:

- beside Save: *✓ Saved. What is saved for Ego (head) takes effect when the capture stack is next started.*; for a
  camera the launcher does not bridge, *✓ Saved. The camera bridge does not carry Left wrist in this run, so what
  is saved for it is not applied.*; with nothing waiting, *✓ Saved. It is what this run applies.*; and *✓ Saved.*
  alone when the backend has no report of the streams;
- at the top of the tool: *Saved, not applied yet: what is saved for Ego (head) takes effect when the capture
  stack is next started. Until then each camera's picture is as this run corrects it.*;
- on the card: *A correction is saved for this camera and not applied in this run.*, *What is saved for this camera
  is not what this run applies.* or *The calibration installed now is not the one this run's correction was built
  from.*, each followed, where the camera waits, by when that changes (*It takes effect when the capture stack is
  next started.*, *What is saved takes effect when the capture stack is next started.*, *The installed one is used
  when the capture stack is next started.*). A card with nothing waiting reads *This is what is saved, built from
  the calibration installed now.*;
- in Headset calibration's Set up, for a camera that is being corrected and has a change waiting: *A rectification
  change is saved already: it takes effect when the capture stack is next started.*

The backend's word for this is `restart_needed`, for each camera and for the station: whether starting the
capture stack again would change what is applied. It is true for a bridged camera whose saved choice differs from
what this run applies: switched on and not applied (as in a run started with `--no-rectify`), or applied and no
longer the saved choice built from the calibration installed now; the oversample is part of the choice compared.
It is false for a camera the launcher does not bridge, when the backend has no report of the streams or could not
read it, and for a switched-on choice whose calibration is missing or cannot be corrected with: the launcher
refuses to start on that one, so no start applies it. The same holds for a saved, switched-on choice the planner
refuses for a calibration that is sound: the listing carries the planner's sentence as the camera's
`plan_problem`, and the camera's controls stay, since changing the choice is the cure.

### Kept takes: looking through one, and its corrected copy

Under its opening note the tool has a card, *Recorded takes*: *Look through a kept take frame by frame, as recorded
and as corrected, or write a corrected copy of it beside its session. A take is only read.* Neither changes what
the station records, and neither needs the capture stack to be started again.

**Choosing a take.** *Choose a take* lists the folders of the recording output, newest first, one folder at a time:
*Folders in the recording output, newest first. A kept take can be opened.* A folder is entered with *Look in*, a
kept take is opened with *Open*, and the line of folder names above the list leads back up. The listing is the
recordings browser's own (`recordings.directory_listing`), so it hides what that hides (a take still being
written, the recorder's own folders), and it leaves out the folders that hold copies made from a recording
(`_aligned`, `_rectified`). These names are compared without regard to case, in the listing, in the take a request
names and in the recordings browser's own routes: on a disk that ignores case another spelling names the same
folder, and would otherwise open a take being written, or a folder of copies, as if it were a recording. The routes
that list the output or show a frame admit a request as the recordings browser does: the control token in
`X-Control-Token`, and nothing a browser marks as sent by another site.

**Which takes these are.** What became of a take is asked of the record its session keeps of it, read the way
the end-of-day report reads it (`day_report.take_disposition`), and never told from the name of its directory
alone:

| What the recorder made of the take | Listed as a take | Looked through | Corrected copy |
| --- | --- | --- | --- |
| Kept | yes | yes | yes |
| Kept, but flagged: the capture checks marked it bad | yes | yes | no: *the capture checks marked this take bad, and a corrected copy of it would not say so; from the page a copy is written of kept takes only, and the rectify command can be told where to write one* |
| Quarantined, under `_quarantine/<session>` | yes | yes | no: *this take was set apart in quarantine, where no corrected copy is written; from the page a copy is written of kept takes only, and the rectify command can be told where to write one* |
| Waiting to be recovered or discarded, a discard that was started included | no | no: *that take was never finished; choose a take that was kept* (409) | no, in the same sentence |
| Rejected, its data kept or removed; discarded | no | no | no |

The list names each take by this: *Kept take*, *Flagged take, marked bad by the capture checks*, *Quarantined
take, marked bad by the capture checks*. A take marked bad is looked through so that an operator can see what the
checks saw. It is not copied: a copy holds videos and the record of their correction, and nothing in it would say
that the take was marked bad. The copy of a quarantined take would also land in the quarantine folder, as
`_quarantine/<session>_rectified`, among the takes set apart; no copy is written anywhere under `_quarantine`,
whatever is found there. A take that waits
lies under its pending name, which the recordings browser hides. One that was renamed and whose record does not
say so yet (the recorder stopped between the two) carries a finished take's name, is listed as a folder that is
no take, and is opened once it has been recovered on the recording page. A take whose record cannot be used is
not shown or copied either: *what became of this take cannot be told from its session's record (not a take
record); it is neither shown nor copied*. A take with no such record at all, as one recorded before the records
existed or copied in by hand, is told by its directory as before.

The folder of copies, `<session>_rectified`, holds one folder per copied take with the corrected videos and
`rectification.json`, and nothing else of the session: no recorder's record, no session configuration, no
calibration file and no glove calibration. So it is no recorded session to anything that reads the recording
output: the recorder's list of takes waiting for a decision, the end-of-day report and its label corrections
(*that directory is not a recorded session*), the time aligner and the daily count, which leaves `_rectified`
folders out by name as it leaves `_aligned` ones out. A label correction of the session changes nothing in its
copies, which carry no label.

**The recordings browser's switch.** Listing the recording output and showing pictures of takes is browsing
recordings over the web, so everything in this section is held to the switch the recordings browser is held to:
`EGOCAP_RECORDINGS_ENABLED`, which is off unless it is set to `1` (or `true`, `yes`) where the backend is
started. The control token is no way round it. With the switch off the card lists nothing and says, in the
backend's sentence, in place of *Choose a take*: *Recordings cannot be browsed on this station; whoever looks after
it turns that on by setting EGOCAP_RECORDINGS_ENABLED=1 where the backend is started.* The three take routes and
the start of a copy answer with the same sentence (a 403, after the control token has been checked), and nothing
is listed, opened or written.

The launcher sets no such switch. `tools/start_system.py` starts the backend with the environment it was itself
started in, so **a station started by the launcher has the switch off** unless the launcher is started with it:
`EGOCAP_RECORDINGS_ENABLED=1 uv run python tools/start_system.py ...`. A card that says recordings cannot be
browsed is therefore the ordinary state of such a station, not a fault.

**What the switch does not govern.** The switch governs listing recordings and reading them through the take
tools of this section: the three take routes and the corrected copy. The calibration tools are not held to it,
because they must work on a station that leaves the switch off. With the control token, whatever the switch says:

- The camera solve (`POST /api/calibration/camera/solve`) opens and decodes the take it is given: the take the
  tool recorded last, or a kept take the request names.
- The controller–glove offset tool's labelling session (`POST /api/calibration/glove/session`) opens the take it
  is given in the same way, and then returns pictures of that take: each sampled frame as a JPEG
  (`GET /api/calibration/glove/session/samples/{index}/frame`), 80 frames at most.
- The Rectification tool's own *Preview* is as it was: where the backend has no live picture of a camera as it is
  received, it decodes the middle frame of the newest kept take that holds the camera's picture uncorrected and
  shows it before and after (see "The tool"). It names no take.

None of these lists anything. A name given to the first two that is no kept take is answered *that is not a
recorded take* (404), so whoever holds the control token can tell which names are kept takes. The recording page
and the end-of-day report are not held to the switch either: with the control token they name the takes of the
day and the takes waiting for a decision by where they lie under the recording output, and show no picture and
serve no file of them.

**The take's screen** takes the place of the camera cards, which keep what they hold; *Back to the cameras*, or
Escape, returns to them. It opens on the head camera where that is known, else on the take's first camera.

One line at the top says what is shown and what it rests on, in the backend's words:

- *Corrected with the calibration frozen in this take's session: head_camera_intrinsics.json (fisheye lens model,
  error 0.21 px, calibrated 2026-03-04 10:20).*
- *This take was recorded already corrected, with a correction built from head_camera_intrinsics.json (...): the
  picture as recorded is the stored framing.*
- *Shown as recorded only:* and why: the take's session holds no calibration for the camera, the calibration there
  cannot be used or is not a file a recorder wrote, nothing tells which of the station's cameras the video is
  from, the take is not in the session it was recorded in, or the take cannot say how its video was recorded.

A video that declares another number of frames than the take recorded adds a sentence to that line with every
frame: *The video declares 148 frames and the take recorded 150, so a picture may be shown with another frame's
time.* The frames are still shown.

Three views of the same frame, all at once or one of them larger (*Show*: *All three views*, *As recorded*,
*Lens's whole view*, *Stored framing*):

| View | A take recorded as received | A take recorded already corrected |
| --- | --- | --- |
| *As recorded* | The frame as the take's video holds it. | The same, captioned *As recorded, which is the stored framing*. |
| *Undistorted to the lens's whole view* | The frame corrected at balance 1 with borders allowed: everything the lens delivered, as an ideal pinhole camera would show it. The part the stored framing keeps is outlined on it. | Not shown: *this take was recorded already corrected: the picture the lens delivered was not kept, and it cannot be made from the corrected one*. |
| *In the stored framing* | The frame through the plan a corrected copy of the take would be written through, for the framing chosen on the screen. | *The same picture as recorded: this take was recorded already corrected.* Its figures are the ones the take's own `rectification.json` states. |

A view that cannot be made says why where its picture would be, in the planner's or the file reader's sentence:
a framing the planner refuses (the whole view is then still shown), a calibration solved at another size than the
video, a record that does not describe the video (*this take's rectification.json says its corrected picture is
960x720, and its video is 640x480: the record is not of this video*, and no figures are shown).

**Whose calibration.** Only the take's own: the lens file frozen in its session (under the role's lens name where
the session holds one, under the role's own name otherwise) and the session's `rectification.json`. The station's
current files are never read here, because they may have been solved after the take: *this take's session holds no
head_camera_intrinsics.json, so the head camera's picture is shown only as recorded; the station's current
calibration is not used here, because it may not be the one the take was recorded under*. The screen asks which
of the station's cameras a video is from (*This video is the station's*): the choice starts from the camera a
file of the session is stamped for, else from the session's `camera_roles.json`, which says which camera filled
each role as the session opened, else from the role the station gives the camera now, and the line under it
says whether the take or the station told it. A file stamped for another camera is not used: *the take's
head_camera_intrinsics.json was solved for camera 'a', not 'b'; give this video the role its camera filled when
the take was recorded*.

**What is not followed or believed.** A recorder never writes a link, and a link may lead out of the recording
output, so nothing of a take is read through one. A video file that is a link is no camera of the take: it is not
listed, and a request for it is answered *camera 'x' is not in this take*. A lens file or a `rectification.json`
of the session that is a link, or is no regular file (a named pipe would hold whoever opens it for ever), is not
opened. Such a lens file counts as not held, and the screen says so: *in this take's session
head_camera_intrinsics.json is not a file a recorder wrote (it is a link, or no regular file), so it is not read;
the head camera's picture is shown only as recorded, and never with the station's calibration*. Such a record is
never read as "there is no record", which would pass the take for recorded as received: *rectification.json of
this take is not a file a recorder wrote (it is a link, or no regular file), so it is not read and whether its
video was recorded corrected is unknown*. A take in a folder that does not carry a session's marks cannot say how
its video was recorded either, and nothing of it is shown corrected: *this take is not in the session it was
recorded in, so whether its video was recorded corrected is unknown*, the sentence its copy is refused with.

**The stored framing** (for a take recorded as received): width, height, balance, field-of-view scale and *Allow
borders*, with the meanings they have on a camera's card. It starts from what is saved for the camera's role on
this station, when something is and it states no camera matrix, and otherwise from what a copy gets when nothing
is chosen (640 × 480, balance 0, scale 1); the screen says which. The views follow the controls. No oversample is
stated: the plan gets the oversample its reduction needs, as a copy does. Values the planner could not be given
hold the views as they were, with the reason.

**Stepping through.** A slider over the take's frames with *Previous frame* and *Next frame*, the frame's number
and its time: *Frame 71, last frame 149 · 2.37 s of 4.97 s*. Frames are numbered from 0, as the rows of the take's
files are, and the time is counted from the camera's first frame by the capture times the recorder wrote. With
the slider in focus the arrow keys step one frame, Shift with an arrow ten frames, Page Up and Page Down one
second, and Home and End go to the first and last frame. Under the views are their figures with units: the
recorded picture's size and frame rate, the whole view's field of view and the share of it without a source
pixel, and for the stored framing its size, field of view, share without a source pixel, source pixels per
stored pixel, camera matrix and, above an oversample of 1, the size it is corrected at; then the planner's
warnings.

What a step costs: one request decodes one frame and answers with the views asked for, each no larger than the
size asked for (at most 1280 pixels on the longer side). The backend keeps the video being looked at open, with
the frames decoded last (at most 256 MiB of them), so the next frame is one decode and a step back is answered
from memory; a step back past what is remembered decodes the frames before it too, once. It closes the video
when another take or camera is opened, and a minute after the last request. The page has one request on its way
at a time: while it is, only the newest frame asked for waits.

What a take's files claim is weighed before it is believed, so that the backend's memory is bounded by the backend
and not by the take:

- **Frames.** A take that claims more than 10 368 000 frames of a camera is refused before a row of its frame
  times is read: *this take claims N frames of camera 'x', more than the 10368000 a day of recording holds at 120
  frames a second, so it is not opened*. The bound (`take_inspection.MAX_TAKE_FRAMES`) is a day of recording at
  120 frames a second, more than a recorder can have written; the times of that many frames are 80 MB, kept while
  the video is open. A take is described from the shape of its frame times and their first and last row alone.
- **Picture.** A video that declares a picture of more than 16 777 216 pixels, or of more than 32 766 pixels a
  side, is refused before a frame of it is decoded: *head_human_camera.mp4 declares a picture of 16000x12000, and
  a picture of more than 16777216 pixels is not opened here*. The first bound (`rectified_copy.MAX_PICTURE_PIXELS`)
  is the planner's own largest picture, 4096 × 4096; the second is the planner's limit for a source
  (`rectify.MAX_SOURCE_SIDE_PX`). One decoded frame is three bytes a pixel, 50 MB at the bound.
- **Plans.** The plans kept for the open video, four at most, hold at most 256 MiB of maps together, every one
  of them counted (eight bytes for each pixel of a plan's maps). That holds the two plans one frame is shown
  through at their largest, so a frame's plans are made once. While a plan is made the planner takes about a
  hundred bytes for each pixel of its maps: 1.7 GB for the largest stored framing a request may state,
  4096 × 4096. On the computer this was measured on, the backend's resident memory stayed near 2 GB after such a
  request, though the plan kept is 134 MB.

**The corrected copy.** The card *Corrected copy* on the take's screen (so only on a station whose recordings may
be browsed; the backend refuses a copy otherwise, in the sentence above) writes the chosen videos again, corrected
into the stored framing, as `<session>_rectified/<episode>` beside the take's session: the copy the command line's
`rectify` makes, by the same library, with the same rules (see "`rectify`: a rectified copy of a take"). Each
video recorded as received can be ticked and given its role; one recorded already corrected is listed as *recorded
already corrected, so it is not corrected again*. *Encoder* and *Quality* choose how the videos are written (see
the `--quality` option). The button is held, with the reason beside it, for what the backend would refuse: no
camera, a video with no role, two videos given one role, a framing or a quality out of range, an encoder the
backend's computer cannot run, a copy that is already there (*A corrected copy of this take is already there
(...), and a copy is never replaced.*), a take whose copy has no place, a take the capture checks marked bad (see
"Which takes these are"), and a copy being written.

*Quality* takes a whole number from 1 to 51 written in plain digits. An encoder is offered only where it can run:
the backend asks its ffmpeg once which encoders it has, and one it lacks is listed as *(not available here)*,
with the reason beside the button: *The video encoder 'ffmpeg_h264_nvenc' needs the h264_nvenc encoder, which the
ffmpeg on this computer does not have.* An encoder that is listed and fails all the same says what the encoder
program said: *head_human_camera.mp4: the rectified video could not be written: the encoder said '...'*.

**Where a copy may land.** From the page a copy is written only where the take's name led: into
`<session>_rectified`, a folder of the recording output itself. A link or a take placed in the recording output by
hand must not send a copy into another recording or out of the output, so a copy is refused, before anything is
written, in each of these cases, and the take's screen says the same beside the button:

- The take lies directly in the recording output: *this take lies directly in the recording output and not in a
  session's folder, so there is no place beside a session for its copy; the rectify command can be told where to
  write one*.
- `<session>_rectified` is a link: *session_..._rectified is a link, and a corrected copy is written only into a
  folder of the recording output itself; remove the link, or use the rectify command, which can be told where to
  write*.
- `<session>_rectified` is itself a recorded session: *... is a recorded session, and a corrected copy is never
  written into one; use the rectify command, which can be told where to write*.
- The place does not resolve under the recording output: *the corrected copy of this take would land outside the
  recording output, where none is written from the page; the rectify command can be told where to write one*.
- The place lies in the quarantine folder, for a take found under `_quarantine` whether or not a record says it
  was set apart: the sentence of a quarantined take above.

The command line's `--out` is not held to this; left to its default place, the command refuses the quarantine
folder too.

**Room on the disk.** A copy is never what fills the disk under a take. None starts, and one that is running
stops and removes what it made, when the recordings disk has less free space than the station checklist asks of
a take (10 GB, `setup_checks.MIN_FREE_BYTES`). The limit and the figures are the checklist's own
(`setup_checks.short_of_room`), in the words its *Free disk space* item fails with: *the recordings disk has too
little room for a take (9.2 GB free; 10 GB needed), so no corrected copy is written; free some space first*, and
for a running copy *the recordings disk has too little room for a take (9.2 GB free; 10 GB needed), so the copy
was stopped and nothing was written; free some space and write the copy again*. The disk is asked before a copy
starts and once a second while it is written. A disk that cannot say how
much room it has is treated as one that has none (*how much room the recordings disk has could not be read, so no
corrected copy is written; see the backend log*).

The copy is a job of the backend, one at a time, and belongs to no page: it goes on when the dialog or the browser
is closed, and the tool shows it again when it is opened, on the *Recorded takes* card too. While it runs the page
shows the backend's words and a bar: *Reading the take*, then *Writing head_human_camera: frame 120 of 300 (camera
1 of 2)*. It ends as one of:

- *✓ Written: <session>_rectified/<episode>, encoded with ffmpeg_h264 at quality 12.*, with a line for each camera
  asked for and the notes the command line prints under it (whose calibration was used when that is not the plain
  case, how much of the picture is black, the size it was corrected at). A camera that was left out says why.
- *not written.* and the library's sentence, as for a copy that is already there or a take none of whose cameras
  can be corrected. Nothing is left behind.
- *Cancelled. Nothing was written.*, after *Cancel the copy*. The copy stops at its next frame and removes all it
  made before the job says so.

A copy is never written while a take is being recorded. Decoding, correcting and encoding a video use every
processor core, and the work shares the backend's process with the recorder; a recorder that falls behind fails
its take. So a copy is not started during a take (*finish the take being recorded first*), and one that is running
stands aside when a take starts: *Paused while a take is being recorded: writing a copy would take the processor
the recorder needs. It goes on when the take has ended.* It goes on by itself, and can be cancelled while it
waits.

The recorder tells the copy itself as a take is asked for, and from then on the copy hands its encoder no further
frame: the frame in work is finished, and no other is begun. It tells it before the first thing the start of a
take waits for. At a station that is what the gloves do before a take (looking up the operator's glove
calibration, and starting capture again when another operator's was loaded), which can last seconds; only after
it are the station's readiness and the operator's glove calibration asked, and only then does the recorder open
anything. This holds for every take: the recording page's, and a calibration tool's, which the capture checks
do not judge and which may record with only some of the devices. A copy is not started in that time either: *a
take is being started; write the copy once it has ended, or in a moment if it was refused*. The backend also
looks at the recorder every quarter of a second. That look keeps the copy held for as long as the start of the
take has not been answered, lets it go on once the recorder is idle (at the next look after a take that was
refused or held, as for a station that is not ready or an operator with no glove calibration), and holds the
copy should the recorder's word not have come.
A recorder whose state cannot be read starts no copy (*whether a take is being recorded could not be read, so no
corrected copy is started; try again, and see the backend log if it stays so*), and one that can no longer be
watched stops the copy that is running.

The frames a copy had already handed its encoder are still encoded while the take starts, up to sixty of them. So
that the take is not kept waiting for them, the copy's encoder runs at the lowest priority and on half the
processor's cores (`rectified_copy.ENCODER_THREADS`). Measured on one twelve-core computer, with the recorder
driven by the mock CaptureServer, copying a 1920 × 1440 take into a 1920 × 1440 framing, five takes started under
the running copy each time:

| | The request that starts a take returned after |
| --- | --- |
| No copy running | 0.05 to 0.07 s |
| A copy running, held at the watcher's next look, its encoder on every core | 1.16 to 1.34 s |
| The copy held by the recorder at once, its encoder at the lowest priority | 1.00 to 1.36 s |
| The same, and the encoder held to half the cores | 0.15 to 0.30 s |

The time went to the recorder opening the take's store while the copy's encoder had every core; the lowest
priority alone did not change that on this computer, and the bound on the encoder's threads did. Every take was
saved in every run. When the backend stops, a copy being written is told to stop and given five seconds to remove
what it made.

### How the corrected view is chosen

The geometry of the corrected picture is stated, never searched for: an output size, a balance, a field-of-view
scale and whether borders are allowed, or the output camera matrix itself, and an oversample. Nothing is tried at
another setting when the one asked for cannot be planned: the plan is refused with the reason, and no video is
corrected in some other way.

The corrected picture is that of an ideal pinhole camera at the lens's place, looking along the lens's own axis,
with no distortion. Its camera matrix comes about step by step:

1. **Where the view is centred** follows OpenCV's rule for the lens model. For a pinhole lens OpenCV is asked
   (`cv2.getOptimalNewCameraMatrix`, at the balance). For a fisheye lens the rule of
   `cv2.fisheye.estimateNewCameraMatrixForUndistortRectify`, the mean direction of the picture's edge midpoints,
   is applied by the planner with the library's own inverse of the lens model: that function takes the midpoints
   at whole pixels, and its inverse answers with numbers that mean nothing for a midpoint next to the angle where
   the model turns over.
2. **How far it is zoomed** is fitted by the planner. OpenCV's own focal lengths are not taken: it fits them to a
   few points of the border and each direction apart, which at balance 0 leaves slivers without a source pixel and
   stretches the picture. The planner uses one zoom factor on the lens's own focal lengths, fitted to the border of
   the source picture. At balance 0 the view just stays inside every border pixel, so that at a field-of-view
   scale of 1 no corrected pixel is without a source pixel. At balance 1 it just holds the whole border; of a
   fisheye it holds the midpoints of the four edges, because no pinhole picture holds a fisheye's corners. In
   between the zoom runs linearly from the one to the other, and the field-of-view scale divides it.
3. **The output size** is reached by one rule, "cover": the view, fitted for a picture of the source's size, is
   scaled by the larger of output width over source width and output height over source height, and centred on
   the output. The output is filled and pixels stay square; what does not fit an output of another shape is cut
   equally from both sides.

**The stated view.** A matrix stated in place of balance and scale (the tool's *Stated camera matrix*, `K` in the
plan entry, `--matrix FX FY CX CY` on the command line) is used exactly as given: it is the camera matrix of the
published picture, whatever the oversample. It has to be an ideal pinhole camera's: *the output camera matrix must
be 3x3 with positive focal lengths, no skew and a last row of 0 0 1*. No view is fitted and the centring is not
judged; a stated view that folds, looks past what the lens model holds to, or leaves pixels without a source is
refused like any other.

#### Oversample

The correction samples each pixel of its picture once, between four source pixels. Where the corrected picture is
much smaller than the camera's, one such pass steps over source pixels, and fine texture shimmers in the video.
An oversample of `n` cures it with the bridge's own means: the plan's maps, and the table file, make a picture `n`
times the output size a side, and the bridge's box downscale, which runs after its steps, averages each `n` by `n`
block down to the output size.

- The output size, the stated matrix, the field of view and the recorded camera matrix are those of the published
  picture, the same at every oversample. The picture the table makes has the camera of the box-filter relation:
  focal lengths times `n`, principal point `n * c + (n - 1) / 2`.
- The plan reports `table_size_wh`, the size the table makes, and `suggested_oversample`, the smallest oversample
  at which the pass stays under `ALIASING_RATIO`, as far as the size allows. The warning about skipped detail names
  it (see "What a plan reports").
- It is a whole number from 1 to `MAX_OVERSAMPLE`, the most the bridge's downscale divides by, and the table's
  picture may be at most `MAX_OUTPUT_SIDE_PX` a side: *the oversample must be a whole number from 1 to 8*, *the
  output size times the oversample may be at most 4096 pixels a side, and 1024x768 times 5 is more*. A value that
  is not a whole number is refused, never read as 1.
- Another oversample is another plan: the plan's id covers the table's camera and size.

#### The picture the calibration is for

A plan corrects one picture size, and the calibration has to be for that picture. The bridge publishes an
uncorrected stream divided by a whole number, a calibration take records the published stream, and the corrected
picture is made from the undivided one. The planner accepts exactly these relations between the calibration's
image size and the source picture:

- **The same size**, with no divisor declared: the camera matrix is used as it is.
- **The source is the calibration's size times a declared divisor `d`**: the calibration was solved on this
  picture after the bridge's box downscale by `d`. The focal lengths are multiplied by `d` and the principal point
  becomes `d * c + (d - 1) / 2`, since a box-filtered pixel's centre sits `(d - 1) / 2` source pixels past `d`
  times its index.

Anything else is refused (*the calibration was solved at 1280x992, which is not the 2560x1984 picture*): no scale,
crop or orientation is guessed. The divisor is declared by the intrinsics file's `stream` stamp, which a solve
from the page writes (see "What the solve does") and a solve from the command line writes when given
`--stream-divisor` and `--stream-source-size`; the `table` command also takes it as `--calibration-divisor`.

#### What a plan reports

Every plan carries the share of output pixels with no source pixel, the horizontal and vertical field of view, how
many source pixels one pixel of the pass covers at the centre and at the worst place, the principal point, the
output camera matrix, the oversample with the size the table makes and the oversample suggested, and how far off
the lens's axis the corrected picture looks beside how far out the calibration saw the board.

A plan that is sound can still carry warnings. They are said, on the page, by the launcher and by the `table`
command, and refuse nothing:

- *one pass of the correction covers up to N source pixels a pixel: it skips detail there, so fine texture will
  shimmer; an oversample of M avoids it* (above `ALIASING_RATIO`). Where no oversample the size takes is enough it
  ends *...; the largest oversample this size takes, M, leaves N, so a larger output or a narrower view is needed
  as well*;
- *the corrected picture looks up to N degrees off the lens's axis, and the calibration saw the board only out to M
  degrees: beyond that the lens model is a guess, so the picture's rim may be bent; calibrate again taking the
  board further out, or narrow the view* (when the view looks more than a degree past what the calibration records
  having seen; a calibration that does not record it is not held to it).

### Why a calibration or a choice is refused

Raw video can always be corrected later, and a wrongly corrected video cannot be undone. So a calibration or a
choice that would bake an error into video is refused, never adjusted. Each refusal is one sentence, the same on
the page, from the launcher and on the command line. The limits are constants of `rectify.py`.

| Refused when | The sentence |
| --- | --- |
| The file records no solve error. | *the calibration does not record its solve error, so its quality is unknown* |
| The solve error is `MAX_RECTIFICATION_RMS_PX` or more. | *the solve error is N px, and rectification needs one under ... px* |
| The file records no ChArUco board: it was made some other way, or edited by hand. | *the calibration does not record a ChArUco board, so how it was made is unknown* |
| The file does not state its lens model. | *the calibration does not say which lens model it was solved with* |
| The lens hardly bends light: three quarters of the picture move less than `MIN_LENS_DISPLACEMENT_PX` for every 640 pixels of the picture's longer side from where a lens without distortion would put them. Measured by how far the model moves points, not by the size of its coefficients, so it holds for each lens model; the limit grows with the picture, since the same lens moves a point more pixels in a larger one. | *the lens model moves three quarters of the picture less than N px from where a lens without distortion would put it, and a lens to correct moves it ... px or more at this picture size: the calibration was probably made on video that was already corrected, and a lens that bends this little needs no correcting* |
| The calibration is not for the source picture (see "The picture the calibration is for"). | *the calibration was solved at ..., which is not the ... picture* |
| The output size is odd, empty or larger than `MAX_OUTPUT_SIDE_PX` a side. | *the output size must be even in both directions, and 641x481 is not* |
| The oversample is not a whole number from 1 to `MAX_OVERSAMPLE`, or makes the table's picture larger than `MAX_OUTPUT_SIDE_PX` a side. | *the oversample must be a whole number from 1 to 8*, *the output size times the oversample may be at most 4096 pixels a side, and ... times N is more* |
| The balance or the scale is out of range. | *the balance must be a number from 0 (only what the camera supplies) to 1 (the camera's whole view)*, *the field-of-view scale must be a number above 0* |
| The lens model does not reach the border pixels the view is fitted to. | *the lens model cannot be followed to the picture's edge (it turns over first, or the edge is 90 degrees or more off the axis), so no view can be fitted from a balance; state the output camera matrix, or calibrate again taking the board to the picture's edge* (under the pinhole model it goes on *, or solve the lens under the fisheye model*) |
| The view is centred far off the lens's axis: the principal point lies further than `MAX_PRINCIPAL_POINT_OFFSET` of the output's size from its centre. Not asked of a stated matrix, and said before the symptoms it would cause below. | *the corrected picture would be centred far off the lens's axis (its principal point N% of the picture from the centre, and at most ...% is accepted); raise the balance, or state the output camera matrix* (at balance 1 only *state the output camera matrix*) |
| A stated matrix looks past the lens's view. | *no part of the corrected picture comes from the camera's picture* |
| The map folds: the picture would be mirrored somewhere. | *part of the corrected picture would show the scene mirrored: the lens model turns over inside the view; narrow the view, or calibrate again taking the board to the picture's edge* (under the pinhole model, *..., or solve the lens under the fisheye model*) |
| The view looks further off the lens's axis than the lens model holds to. | *the corrected picture looks up to N degrees off the lens's axis, and the lens model holds only out to M degrees; narrow the view, or calibrate again taking the board to the picture's edge* (under the pinhole model, *..., or solve the lens under the fisheye model*) |
| Output pixels have no source pixel and borders are not allowed. | *N% of the corrected picture has no source pixel; lower the balance or the field-of-view scale, or allow borders*. The middle names only what the view was made from: *lower the field-of-view scale* at balance 0, *change the output camera matrix* for a stated matrix. |

Every reason a calibration cannot be used is given at once, joined by semicolons, since each needs another fix. A
share is printed in plain digits, and one too small to show reads *under 0.01%*, never as none. The clause about
the fisheye model is given for a radial-tangential calibration only: more of the board at the edge extends a
fisheye model, while a radial-tangential model of a wide lens turns over inside the picture whatever it is shown.

### What the launcher does at start

`tools/start_system.py` starts one camera bridge, with a `--stream` for each stream of its sender profile: from
one to `MAX_STREAMS` mono streams (in `tools/start_system.py`), one for each station camera (see the root [`README.md`](README.md) and
[`CAMERA_SETTINGS.md`](CAMERA_SETTINGS.md#a-profile-for-three-cameras)).

**It does not start on a move that stands unfinished.** Before it reads the camera roles or plans anything
from a calibration file, and whatever it is to bridge, the launcher asks the backend's own code whether
`role_change_journal.json` stands in the calibration directory and what ends it (see "When the camera roles
change"). While the file is there the start is refused in the backend's sentence, the one the Station tab
shows. The launcher itself never moves, renames, removes or writes a calibration file or the journal.

Where a backend start ends the move, the refusal adds the command that starts the page's backend alone on the
same calibration directory, saved roles and station file. The backend finishes the move as it starts, or drops
it when it had changed no file yet, and can be stopped as soon as it is up; should the launcher say the same
again after that, the backend's log says what stopped it.

```text
error: the lens files were being moved to follow a change of the camera roles and the move is not finished; no take is recorded until the backend has finished it; the launcher moves no file: start the page's backend alone once, which finishes the move, or drops it when it had changed no file yet, and says in its log what stopped it if it could not; stop it with Ctrl-C and start the stack again. In <this example's directory>:
  EGOCAP_CALIBRATION_DIR=<calibration directory> EGOCAP_OPERATOR_SETTINGS_FILE=<saved roles' file> EGOCAP_STATION_CONFIG=<station file> uv run uvicorn egocap_web.app:app --app-dir backend
```

Where no backend start ends it (a journal that cannot be read, one a newer version wrote, or one whose prepared
copies are gone after files were changed), the sentence itself says what to do, and the launcher promises
nothing of a start. It adds where the journal lies, since the sentence names the file without its directory,
and the same command for whoever is told to start a backend:

```text
error: <the backend's sentence, which ends with what to do>. The launcher moves and removes no file: the file is <calibration directory>/role_change_journal.json, and once it is gone the stack starts again, backend included. A backend started alone is given this station's files so (this version's in <this example's directory>):
  EGOCAP_CALIBRATION_DIR=<calibration directory> EGOCAP_OPERATOR_SETTINGS_FILE=<saved roles' file> EGOCAP_STATION_CONFIG=<station file> uv run uvicorn egocap_web.app:app --app-dir backend
```

With the camera chain running it also:

1. **Gives each bridged stream a camera role**, from the station's saved assignment: the roles of the station in
   use, or with no station in use the page's Camera setup, read from their files before anything is started (see
   [`CAMERA_SETTINGS.md`](CAMERA_SETTINGS.md#which-camera-is-which)). A profile's only stream is the head camera,
   `ego`, unless the assignment gives it another role or names another camera as the head. Among several streams
   the launcher takes no role from a stream's name or from its place in the profile, because a wrist picture
   corrected with the head camera's lens still looks like a picture: a stream without a role is published and
   recorded as received, with no correction and no lens file asked for, and the page's Station tab is where it
   is identified, with a station in use and with none. A profile may hold more streams than there are roles, up
   to `MAX_STREAMS`, the camera streams CaptureServer offers in one session: a camera beside the three roles stays
   without one. A role names no track: every stream's LiveKit track is `sensing-<stream id>`, whatever its
   role. `--stream-role STREAM=ROLE` (`ego`, `wrist_left`,
   `wrist_right`; repeatable) gives this start the roles it names that are still free, and stops the start where
   it contradicts what is saved. It is saved into the assignment only by a start that goes ahead: once every
   check below has passed, before the sender is deployed and before anything is started, so a start that is
   refused leaves the saved roles as they were. It is refused where saving it would move a lens file, as
   where it gives a camera another role than the one its lens file lies under: the page moves a lens file with
   its camera, and the launcher never does. Nor does it write a camera's name into a file that names none: such
   a file refuses no flag and stays as it is under its role, with its warning at each start, and the launcher
   never answers for the operator that a file follows its camera. A launch script that passes the flag at every
   start is refused in this way once its roles cross lens files that name their cameras: drop the flag from the
   script. A malformed value, an unknown role, a stream that is not bridged, and
   a stream or a role given twice are startup errors, and so is a stream id in the sender config that holds `=`,
   which the bridge could not take in a stream's name. Saved roles that cannot be read give no stream a role,
   with a warning, and stop a start that passes `--stream-role`. It prints what it took each stream for, or
   that it has no camera role, with the port label the station states for it in quotes, to be held against the
   cabling: `stream 'left_wrist' (port label 'J2'): wrist_left, 1280x960, track sensing-left_wrist`. A start without the
   camera chain (`--mock` with no bridge) bridges no stream: no role is read or saved, nothing is to be
   identified, and a `--stream-role` is only checked for its form.
2. **Reads the plan** `rectification/plan.json` in the calibration directory: `EGOCAP_CALIBRATION_DIR` as the
   launcher's own environment has it, resolved once. The backend it starts is given that directory by its whole
   path, so the page saves the plan where the launcher reads it. No file means nothing is corrected.
3. **Plans each stream whose role is switched on**, before any process is started and each by itself: it loads
   that role's intrinsics, refuses them when they were solved for another camera than the stream's, warns and
   goes on when they name no camera, takes the
   divisor from the file's `stream` stamp (1 without one), plans the role's saved choice for the size the bridge
   receives from that stream, writes the table as `rectify_<role>.icrmap` into its run directory (the
   `egocap-start-*` temporary directory that also holds the logs) and reads it back. No camera's calibration, plan
   entry or table is used for another camera.
4. **Starts the bridge with the tables**: `--stream head=sensing-head:1 --gpu-step head:rectify=<table>`. The
   stream's own divisor, which the bridge applies after its steps, is the plan's oversample: 1 when the table makes
   the published picture itself, and `--stream head=sensing-head:3` for an oversample of 3, whose table makes a
   picture three times the size. An uncorrected stream is started with `--stream head=sensing-head:2` and no
   step. With several streams the one bridge is given a `--stream` for each, and a `--gpu-step` for each that is
   corrected, in the profile's order:
   `--stream head=sensing-head:1 --gpu-step head:rectify=<run dir>/rectify_ego.icrmap --stream
   left_wrist=sensing-left_wrist:2 --stream right_wrist=sensing-right_wrist:1 --gpu-step
   right_wrist:rectify=<run dir>/rectify_wrist_right.icrmap`. Each stream is published as the track
   `sensing-<its id in the sender profile>`, one stream or several and whatever its role: the profile's ids
   `head`, `left_wrist` and `right_wrist` give `sensing-head`, `sensing-left_wrist` and `sensing-right_wrist`,
   and a lone stream called `cam` gives `sensing-cam`. The table's name is the role's. The stream descriptor CaptureServer offers declares each
   camera's published size, so that is the size shown and recorded.
5. **Writes `streams_state.json`** into the run directory, always, and names it to the backend in
   `EGOCAP_STREAMS_STATE`. For each bridged camera, under the name CaptureServer offers it by: the stream, the
   role, the size the bridge receives (`source_size_wh`), the bridge's divisor (for a corrected stream the
   plan's oversample, which divides the table's picture and not the received one), the size published
   (`published_size_wh`) and `rectification`: null, or the plan's record with the table file's name, hash and
   length. The top level also says whether the run was started with `--no-rectify` (`no_rectify`). A run with a real sender
   also states, under `sender`, its `capture_backend` and each camera's `devices` entry (the profile's
   `cameras[0].device`), which the page's Station tab shows beside the camera. The backend
   reads the file once at startup. A file it was named and cannot use (missing, damaged, of another version, or
   one that corrects a camera as no role or two cameras as one role) leaves the run unknown: no take is recorded
   until the capture stack is started again (see "Notes on the station").
6. **Says when a pose file was made with other tracking.** For an installed `head_camera_extrinsics.json` or
   `wrist_calibration_offsets.json` that is not stamped `"pose_source": "openxr"`, or cannot be read, it prints a
   `WARNING:` line and starts all the same (see "The calibration directory"). A file that states no pose
   source at all, as every file made before the stamp does, is a `note:` line.

It prints what becomes of each stream. The first three lines are what each stream of a three-camera profile was
taken for; a profile's only stream has such a line too. The lines after them are those of a start where streams
have no role yet, and of one where a fourth camera stands beside the three roles.

```text
stream 'head': ego, 2560x1984, track sensing-head
stream 'left_wrist': wrist_left, 1280x960, track sensing-left_wrist
stream 'right_wrist': wrist_right, 1280x960, track sensing-right_wrist
stream 'left_wrist': no camera role, 1280x960, track sensing-left_wrist
'left_wrist' and 'right_wrist' have no camera role and are published as received: identify the cameras on the page's Settings, Station tab, then start the stack again to apply the roles
'chest' has no camera role and is published as received, and recorded so, with no correction: every camera role has its camera
WARNING: the rectification plan switches on wrist_left and wrist_right, and no bridged stream fills those roles yet; nothing is rectified for them until the cameras are given their roles
stream 'head': rectified as ego, 2560x1984 to 1920x1440, field of view 113.1 by 97.3 degrees; table <run dir>/rectify_ego.icrmap
stream 'head': rectified as ego, 2560x1984 to 640x480 (corrected at 1920x1440, then shrunk by 3), field of view 113.1 by 97.3 degrees; table <run dir>/rectify_ego.icrmap
WARNING: stream 'head': <a warning of the plan>
WARNING: stream 'head': head_camera_intrinsics.json is not stamped for a camera, so it cannot be checked against the camera in this role, and is applied as it is; if it was made with this camera, confirm that on the page's Settings, Station tab (the tab asks where the camera's role is saved); if the cameras' roles are the wrong way round, change them there, which leaves the file under its role unless you answer that it follows its camera; or calibrate this camera's lens from the page
WARNING: head_camera_extrinsics.json was made with another tracking source or another tool: calibrate again
note: head_camera_extrinsics.json does not state its pose source: calibrate again to stamp it
stream 'head': published as received; no rectification is switched on for it
WARNING: stream 'left_wrist': published as received; no rectification is switched on for it
WARNING: the rectification plan switches on wrist_left, which no bridged stream fills; that camera is not rectified
rectification is off (--no-rectify): the video is published as received
sender config <path>: 3 streams at 30 fps, 12 Mbit/s in all ('head' 4, 'left_wrist' 4, 'right_wrist' 4), release egocap-start
--stream-role: saved 'left_wrist' as wrist_left, 'right_wrist' as wrist_right as camera roles of station 'Bench A'; the page's Settings, Station tab shows and changes them, and --stream-role is not needed at the next start
```

The warning of a role the plan switches on and no bridged stream fills is one line for each such role where
every stream has its role, and one sentence for all of them where streams are still without one.

**A plan that cannot be built stops the start**, before anything is running, with exit status 1. There is no
fallback to uncorrected video: starting without the correction would publish, and record, video the operator chose
to have corrected. That holds for each camera of several: a plan that cannot be built for one wrist camera stops
the start for all three, so no run has one camera silently left uncorrected beside two that are corrected, and
the line names the stream and its role. Each refusal is one line that ends with the ways out:

```text
error: cannot rectify stream 'head' (role ego, calibration head_camera_intrinsics.json): <the planner's or the file reader's sentence>; change the plan in the Rectification tool or calibrate the camera again, or pass --no-rectify to publish the video as received
error: cannot rectify stream 'head' (role ego, calibration head_camera_intrinsics.json): head_camera_intrinsics.json was solved for camera 'wrist1', and 'head' fills the role now; calibrate this camera to replace it, or pass --no-rectify to publish the video as received
error: the rectification plan <path> cannot be used: <reason>; save it again from the Rectification tool, or pass --no-rectify to publish the video as received
error: cannot rectify stream 'head' (role ego): rectify_ego.icrmap could not be written; make sure <run dir> can be written and has room for the table, or pass --no-rectify to publish the video as received
error: the remap table <path> does not read back as planned for stream 'head': it changed on its way to the disk; start again, or pass --no-rectify to publish the video as received
error: cannot rectify streams 'left_wrist' and 'right_wrist' (roles wrist_left and wrist_right): left_wrist_camera_intrinsics.json and right_wrist_camera_intrinsics.json are the same file, and one lens is not two cameras'; calibrate each camera's own lens from the page, or pass --no-rectify to publish the video as received
```

The last is a refusal only where more than one stream is bridged: two bridged roles whose calibration files are
the same file, byte for byte, are refused whatever the file names. A lens file that names no camera is no
refusal, with one stream or several: it cannot be held against the stream it is used for, so it is applied and
warned of, as the `WARNING:` line above says, once for each such file. The warning stands until the file names
its camera. Where the file was made with the camera now in the role, confirm it on Settings, Station: the tab
lists the file of every role that is saved (a profile's only stream that is the head camera by default is
listed once the head role is saved for it). Where the cameras were assigned the wrong way round, change the
roles there: the file stays under its role, still unnamed, unless the question the page asks is answered that
the file follows its camera. Or calibrate the camera's lens from the page. No start and no change of roles
names such a file by itself (see "When the camera roles change"). A file whose `camera` entry is not a camera's
name (a number, for one) is applied in the same way, and its line ends otherwise, since the page neither
confirms nor writes such a file: *... and is applied as it is; its "camera" entry is not a camera's name, which
the page does not confirm or change: calibrate this camera's lens from the page to replace the file*.

**A profile or a set of roles the launcher cannot start with** is refused the same way, before the sender is
deployed and before anything is started:

```text
error: --stream-role says 'left_wrist' as wrist_right, and station 'Bench A' assigns 'head' as ego, 'left_wrist' as wrist_left, 'right_wrist' as wrist_right; start without --stream-role to use the saved roles, or change them on the page's Settings, Station tab
error: the saved camera roles cannot be read (the station registry is not valid JSON), so --stream-role cannot be held against them; start without --stream-role and repair the stations on the page's Settings, Station tab
error: --stream-role says 'left_wrist' as wrist_right, 'right_wrist' as wrist_left, and saving that would move a lens file (left_wrist_camera_intrinsics.json, right_wrist_camera_intrinsics.json), which only the page does; start without --stream-role and assign the cameras on the page's Settings, Station tab, which says what becomes of each file before it saves
error: the camera roles cannot be saved (<reason>); start without --stream-role and assign the cameras on the page's Settings, Station tab
error: the saved camera roles changed while this start was being checked; start again
error: --stream-role 'left_wrist=ego': each stream and each role may be given once
error: --stream-role needs STREAM=ROLE with ROLE one of ego, wrist_left, wrist_right, got 'right_wrist=chest'
error: --stream-role 'wrist_right=wrist_right' names a stream that is not bridged (head, left_wrist, right_wrist)
error: <profile> has 9 streams, and the launcher bridges at most 8, which is as many camera streams as CaptureServer offers in one session; leave fewer streams in it
error: <profile> must hold a list of streams, from 1 to 8 mono streams
error: <path>: the launcher supports only a mono stream, got type 'stereo' for streams[1]
error: the sender config names two streams 'head'; give each stream its own id
error: the sender config's streams run at different rates ('head' 30, 'left_wrist' 30, 'right_wrist' 60 fps) and must share one output.fps, which the camera bridge runs them all at; set the same output.fps on every stream, or pass --fps
error: the sender config must set streams[1].output.width and height: with more than one stream, every stream's output.width and height state the size of its own picture; or pass --width and --height, the size of every stream that states none
error: the sender config's stream id 'wrist=right' holds "=", which the camera bridge cannot take in a stream's name; rename the stream in the sender config
error: <profile> still holds placeholders (sipl.platform_config_json, streams[0].cameras[0].device, ...); replace each with this station's value, which the comment beside it says where to find
error: the sender config gives streams 'head' and 'left_wrist' the same camera (cameras[0].device 0); give each stream the device of its own camera
error: the sender config must give streams[1] exactly one camera: cameras is a list of one entry that names its device, since a mono stream has one camera
error: the sender config's streams[1].id must be a name, not a list or a mapping
error: the sender config's streams[1].output.fps must be a whole number of frames a second, got 29.97 (the sender reads a whole number here and refuses a fraction or a word)
error: the sender config's streams[2].output.bitrate_mbps must be a whole number of megabits a second, got '4M' (the sender reads a whole number here and refuses a fraction or a word)
error: the sender config's network.port must be a whole number from 1 to 65535, got 70000 (the sender reads a whole number here and refuses a fraction or a word)
```

The last six are what the sender itself would refuse, but only once it is deployed and started; they hold for a
one-stream profile too. The launcher repeats no more of the sender's checks than these: a key the sender does not
know, a codec the backend does not take, the `sipl` section, the config version, a wrong size, pipeline index or
link mask are the sender's to refuse, on the Orin. A sender that has exited by the time the PC side is up is
reported (`error: sender exited with <status>; see <log>`) in place of the line that says the page is up.

Streams given each other's roles are not something the launcher can see in the profile. What catches them is the
camera each calibration was solved for: a lens file stamped for `right_wrist` is refused for the stream
`left_wrist` (*... was solved for camera 'right_wrist', and 'left_wrist' fills the role now ...*). Roles changed
on the page do not come to that: the backend moved each stamped lens file with its camera, so the next start
finds every camera's lens under its new role and corrects with it. The refusal is left for a file that lies
under another camera's role without having been moved. A lens file that names no camera, as another tool's
does, cannot be held against anything: it is applied with the warning above, and whether the roles given to
such cameras are the right ones is not something software can see. Roles found crossed are put right on the
Station tab, where each such file stays under its role's name unless the operator answers that it was made with
the camera that had the role. The warning ends when each lens is solved from the page, which names the camera
in the file, or when the Station tab's question of whose lens the file is has been confirmed.

A plan file cannot be used when it cannot be read, is not valid JSON, is not a version 1 plan with a `cameras`
object, or holds an entry that does not say whether it is enabled with a real true or false. The Rectification
tool says so in a note at its top, lists nothing as saved, and offers Save with nothing changed: one press writes
the file again whole, which is the "save it again" of the message.

**`--no-rectify`** publishes the video as received whatever the plan says; the plan file is not read. It is the way
to record a calibration take of a camera whose correction is saved, and the way to start a station whose plan
cannot be built. The other way out is to change what is saved (the Rectification tool) or installed (Headset
calibration) and start again. In a run started with it the Rectification tool says so in a note, and a correction
saved for a bridged camera is applied by the next start made without it.

The tables are removed when the launcher exits; a table for a 1920 x 1440 picture is about 22 MB, and nothing reads
it once the bridge has stopped. The logs and `streams_state.json` stay. With `--mock` and the camera chain, the mock
sender's video is planned and corrected the same way when a plan is switched on. The bridge binary given with
`--bridge` has to be built from this tree's bridge, which has the `rectify` step: see
[`../camera_livekit_bridge/README.md`](../camera_livekit_bridge/README.md) and, for the step and the table file's
format, [`../camera_livekit_bridge/GPU_PROCESSING.md`](../camera_livekit_bridge/GPU_PROCESSING.md).

Keep the corrected picture at an ordinary video size, hundreds of pixels a side or more. The planner accepts any
even size, and whether the video encoder can make a very small one is found only when the bridge creates it, once
the rest of the stack is up: the bridge then exits and the launcher stops the stack, naming the bridge's log. That
has not been tried.

### What is recorded

The recorder stores each picture as it receives it and applies no correction of its own. For a camera the bridge
publishes, that is the picture as the bridge publishes it: corrected, at the plan's output size, when the launcher
applied a plan to its stream, and otherwise as the camera delivers it, shrunk by the bridge's divisor. A camera
CaptureServer delivers directly never passes through the bridge and is recorded as received.

A session says which, and its files describe the video it holds. When any camera's video is corrected in a run,
every session recorded in it holds these files for it:

| To know | Read | It holds |
| --- | --- | --- |
| The camera of the recorded video | The role's intrinsics file in the session: `head_camera_intrinsics.json`, `left_wrist_camera_intrinsics.json`, `right_wrist_camera_intrinsics.json`. | For a corrected camera, the corrected picture's camera: `model` `pinhole`, `dist_coeffs` all zero, `image_size_wh` the recorded size, `K` the corrected camera's matrix. **Apply this one to the recorded pictures.** For a camera that was not corrected it is the station's lens calibration, as in any session. |
| The lens the video was corrected from | The role's lens file: `head_camera_lens_intrinsics.json`, `left_wrist_camera_lens_intrinsics.json`, `right_wrist_camera_lens_intrinsics.json` (`ROLE_LENS_INTRINSICS` in `calibration/files.py`). Present for a corrected camera only. | The station's lens calibration the correction was built from, byte for byte. It describes the camera's own picture, which the session does not hold; do not apply it to the recorded pictures. |
| What was done, in full | `rectification.json`: `{"version": 1, "cameras": {"<camera>": {...}}}`. | For each corrected camera, by the name its video is recorded under, the corrected camera again and everything it was made from. |

Of `rectification.json`:

- It lists the corrected cameras only, by the name their video is recorded under. A camera that is not listed was
  recorded as received, and a session with no `rectification.json` holds no corrected video.
- Each entry's top level reads as an intrinsics record of the corrected picture, the same camera the session's
  intrinsics file of that role holds: `model` `pinhole`, `dist_coeffs` all zero, `image_size_wh` the recorded size,
  `K` the corrected camera's matrix, `R` the identity.
- The rest says how it was made: the lens (`source_model`, `source_image_size_wh`, `source_K` in the pixels of the
  picture the bridge received, `source_dist_coeffs`, `calibration_divisor`), the choice (`balance`, `fov_scale`,
  `allow_border`, `explicit_K`; balance and scale are null when the matrix was stated; `oversample` and the size
  the table made, `table_size_wh`), the plan's figures (`outside_share`, `field_of_view_deg`,
  `source_pixels_per_output_pixel`, `field_angle_deg`), the calibration it rests on (`calibration`: `file`,
  `sha256`, `identity`, `calibrated_at`, `rms_px`), `plan_id`, `opencv_version` and the table file (`table`:
  `file`, `fnv1a64`, `bytes`).

A session written by a run that corrected nothing holds only the station's own files: its intrinsics files are
lens calibrations and describe the recorded video. So the two kinds of session are told apart by
`rectification.json`. A session that holds a lens-named file and no `rectification.json` is not read as either: the
tools refuse it as unknown (see "A camera whose video is being corrected").

They are copied and hashed like the calibration files and are required: a session of corrected video that
did not say so would be taken for raw video by everything that reads it later, so the recorder opens no session
without them. The backend makes the run's copies once, beside the launcher's report, and looks for them again
when a session opens and before each calibration take. The lens is copied only while the station's file is still
the one the launcher built the correction from (by its SHA-256), and a lens installed later in the run does not
replace the copy. When a copy cannot be had no take is recorded, from the tools or from the recording page, and
the sentence says which:

- *the record of this run's rectification is missing, so no take can be recorded; start the capture stack again*
- *head_camera_intrinsics.json is no longer the lens calibration this run's correction was built from, so no take
  can be recorded; start the capture stack again*

The time aligner carries them into the aligned session as they are.

The calibration tools read the same record. A position-only solve and the glove tool take the corrected camera for
a take recorded corrected, a lens solve of such a take is refused (see "A camera whose video is being corrected"),
and the offline `rectify` leaves such a video out. The offline `rectify` finds a role's lens under its lens name
where the session holds one, and under the role's own name otherwise.

## Camera latency

A camera stamps each frame with a time, and the frame shows a slightly earlier moment: the camera's latency. The
headset calibration finds the head camera's lag against the tracking (see "Camera lag in aligned takes"). Nothing
there says how the wrist cameras stand against the head camera, and a wrist camera on another port, driver or
sensor mode can stamp its frames several milliseconds apart from it. This measurement finds that, with no extra
hardware: the station's own display shows the recording clock as a time code, the cameras film it in an ordinary
take, and a command-line tool reads the code back out of the take's video.

It is a command-line tool, `recording/tools/measure_camera_latency.py`; the calibration page has no entry for it.

### When to run it

- Once a station's cameras are assigned, and again after a camera, its cable, port, sensor mode or frame rate
  changed, after the camera roles changed, and after the software on the camera sender was updated.
- Before or after the headset calibration, in either order: the two do not depend on each other.

A station that never runs it is aligned exactly as before.

### Showing the time code

On the station computer, the one that records:

```sh
uv run python recording/tools/measure_camera_latency.py display
```

and open the address it prints (`http://127.0.0.1:8791/`) in a browser on that same computer. Press F for full
screen. The page shows a grid of black and white cells in a black frame, and one line of text under it with the
display's refresh rate and how closely the page knows the station's clock.

The code states the time of the clock the recorder stamps every frame with: the station computer's monotonic
clock, which every program on that computer reads alike. The page asks the tool for that clock twice a second and
keeps the answer of the fastest round trip. While the fastest round trip of the last five seconds took more than
4 ms, the page shows no code and says so: the clock is placed to half a round trip, and a code that may be
2 ms off is the most that is shown. An answer older than five seconds is not built on, whether or not another
arrived since, and a request that gets no answer within a second is given up and the next one sent: a tool that
was stopped, or a connection that hangs, takes the code off the screen within five seconds. A browser on the station computer takes about a millisecond. A browser on
another computer is refused that way unless the network is as fast, and `--host` exists for that case only.

The page times those round trips with the browser's own timer, and shows no code either while that timer moves
in steps of more than half a millisecond: a round trip timed in whole milliseconds reads shorter than it was,
and the 4 ms limit would pass trips it should refuse. Browsers coarsen their timers by default, some to a
millisecond. The tool sends the page with the headers that ask a browser for its finer timer (a page isolated
from other origins); a browser that still gives a coarse one is told so on the page, and another browser is the
remedy.

`--host` with any address but this computer's own serves the page and the clock to the network with no login:
whoever reaches the port reads this computer's monotonic clock, which says how long it has been running. Keep
the default unless a second computer must show the code, and stop the tool when the take is recorded.

Set the display's refresh rate before recording. The camera must not run in step with the display (see "What the
numbers mean"): a rate that is no multiple of half the camera's frame rate, such as 144 Hz for cameras at 30 and
at 60 frames a second. Half, because a display at one and a half or two and a half times the camera's rate (75 Hz
under 30 frames a second, 90 or 150 Hz under 60) is caught at only two moments of its refresh, half a period
apart, which reads as covered and places the figure no better than a quarter period. A fast refresh alone does
not help: a camera in step with a 120 Hz display is refused as one in step with a 60 Hz display is. Two rates
that are only nearly in step drift apart in a longer take.

### Recording the take

Record one ordinary take (a practice take will do) in which each camera films the page for five seconds or more:

- Hold the camera square to the screen, with the whole code and its white margin in the picture and the code about
  half the picture's height. Closer is better than farther: a cell must be at least 4 pixels across.
- Keep the code in the **middle of the picture**. A camera that reads its rows out one after another stamps the
  frame once, and the figure holds for the rows the code covered.
- Keep lamps and windows from reflecting in the screen, and turn the screen's brightness up: a bright screen
  makes an automatic exposure short, and a short exposure is what gives clean readings.
- Film with **every camera in the same take**, the head camera included, one after another. The figures of one
  take were made on one display, and only then can they be compared.

### Measuring and installing

```sh
uv run python recording/tools/measure_camera_latency.py measure EPISODE_DIR \
    --camera ego=NAME --camera wrist_left=NAME --camera wrist_right=NAME \
    [--display-lag-ms MS] [--install --operator NAME] [--calibration-dir DIR] [--verbose]
```

| Argument | Meaning |
| --- | --- |
| `EPISODE_DIR` | The take. It is read and never written. |
| `--camera ROLE=NAME` | A camera to measure: the role it fills (`ego`, `wrist_left`, `wrist_right`) and its name in the take, as the other tools take it. Once for each camera. Held against the take's own record of its camera roles (`camera_roles.json` in its session): a role the take gave to another camera, or a camera it gave to another role, is refused before anything is measured. |
| `--display-lag-ms MS` | The display's own lag, when it is known (see "What the method cannot see"). It is taken off the latency printed and stored for each camera, and changes nothing the aligner does. |
| `--install` | Install the figures measured into the station's calibration directory. Needs `--operator NAME`. |
| `--calibration-dir DIR` | The calibration directory to install into; the station's by default. |

For each camera it prints how far the frames' times lag the code they show, the figure's stated uncertainty, how
many frames it rests on and how much of the display's refresh they cover; then how each wrist camera stands
against the head camera. It exits 0 when every camera named was measured (and installed, with `--install`), 1
otherwise, and 2 for an argument error.

`--install` writes `camera_latency.json` into the calibration directory through the same store as every other
calibration install: one install at a time, the file it replaces kept under `history/`, the install noted in the
calibration log under `camera_latency` with the operator's name, and the file stamped with what made it and from
when it stands. A role measured again replaces its own entry and leaves the others. Cameras that gave no figure
are left out and the rest are installed.

An install of some cameras can leave the file with figures of two runs: the head camera's from today and a wrist
camera's from last month, or the other way round. The aligner uses a wrist camera's figure only with a head
camera's figure of the same run, so such a wrist camera is no longer placed against the head camera, and gets
what the head camera gets. The tool says so after the install, one line for each such entry, beginning *Not
used:*, with the reason: the two figures are not of one run, the file has no usable figure for the head camera,
or the entry itself is outside the limits a figure is installed under. Film both cameras in one take and install
again.

**A figure belongs to the camera it was measured for.** Each entry names its camera, and the aligner uses an
entry only for the camera it names: one camera's figure is never applied to another. An install is refused, with
nothing written, when a calibration file of the role (its lens file; for the head camera also its position
file) is stamped for another camera than the one measured: *left_wrist_camera_intrinsics.json names camera 'A'
as the station's left wrist camera, and the latency was measured for 'B' in that role, so nothing was installed*.
That is what a change of the camera roles between the take and the install looks like. Where no file of the role
is stamped for a camera, the take's own record of its roles is what catches roles swapped on the command line;
a take whose session carries no such record, on a station with no stamped file, is taken at the operator's word.
A camera installed under a new role loses the entry of the role it had. The file does not move when the roles
change, since its entries name their cameras. **Measure again after a change of the camera roles.** Until then
the file names the earlier head camera, and the aligner uses none of it for a session recorded with another
head camera (see "Which figure wins in an aligned take").

### What the numbers mean

A display shows one picture per refresh. A frame that shows one code was exposed at some moment while that code
was on screen, so

    frame time - time the code states = camera latency + display lag + where in the refresh the exposure fell

The last part lies between zero and one refresh period, and over frames that fall all over the refresh it
averages to half a period, which the tool takes off. What it prints as *frames are stamped N ms after the time
code they show* is therefore **the camera's latency plus the display's lag**.

- **The difference between two cameras** filmed in one take is free of the display's lag. It is what the aligner
  uses, and the figure to trust.
- **A single camera's figure** holds the display's lag, which is tens of milliseconds, and is an upper bound of
  the camera's latency unless `--display-lag-ms` states that lag.
- **Uncertain by about N ms** is the figure's stated uncertainty, and no bound. A clean frame was exposed
  somewhere inside one refresh period; the readings cover some part of that period, and the uncertainty is half
  of the part they did not cover plus one standard deviation of the middle of the readings there are. It holds
  nothing of what "What the method cannot see" lists, the placing of the clock among it.
- **Covering N% of the refresh** is how much of one refresh period the readings fell over, told from the middle
  four fifths of them so that a few frames stamped late do not count. A camera that runs in step with the display
  catches the same moment of every refresh: its readings cover nothing, where in the refresh that moment lies
  cannot be told, and the figure would be off by up to half a period however well the readings agree. Less than
  half is refused at every refresh rate. That is why the display's refresh rate matters, and why a longer take
  helps: two rates that are nearly in step drift across the refresh in time.

A frame exposed while the display changed shows two codes, in time (the exposure spans the change) or in space
(a rolling shutter, or the display's own top-to-bottom update, puts one code in the upper rows and the next in
the lower). Such a frame is refused, never averaged: a cell that changed is neither black nor white, the code is
stated twice (once inverted) one above the other, and each statement carries a checksum.

### The limits a figure is held to

| Limit | Why that number |
| --- | --- |
| At least 60 frames that each show one code | Readings lie anywhere within one refresh period, so the middle of n of them is known to about the period over twice the root of n: with 60, one second of a 60 fps camera, about 1 ms on a 60 Hz display, which is the step the code counts in. |
| At most one reading in ten apart from the rest | One exposure of one code lies within half a refresh period of the middle. A reading further out than that, with 3 ms allowed for the code's 1 ms step and the jitter of a frame's stamp, saw a code that stayed up too long or carries a stamp that jumped. A page that misses a refresh now and then leaves a few; more means the display or the stamps are not steady. |
| Readings that cover at least half of a refresh period | Sixty exposures that fall anywhere in the period cover nearly all of it: the chance that all land in one half is under 2 to the power of -58. Less than half therefore says the camera runs in step with the display, or a long exposure spoils most of each period, and the figure could be off by more than a quarter period with nothing in the readings to show it. |
| A stated uncertainty of at most 5 ms | The recorder already holds a take whose camera clock is mapped more loosely than 5 ms (`EGOCAP_CLOCK_UNCERTAINTY_BUDGET_MS`), and a latency blurs the same pairing of frame and tracking. With half a period covered this limit is reached only on a display slower than about 56 Hz. |
| A cell at least 4 pixels across | Lens blur and video compression smear an edge over a pixel or two, and the middle half of a cell is what is sampled. |
| White at least 40 grey levels above black | A cell counts as changed when it lies in the middle half of the way from black to white; at 40 levels each outer quarter is 10 levels, clear of sensor noise and compression. |
| Less than 1 s, and not earlier than one refresh ahead | No camera's latency is outside that. A figure that is means the code shows another clock than the one the frames are stamped with. |

The aligner holds an installed file to the same limits when it reads it, since a file can be edited by hand: an
entry whose figure is outside a camera's latency, or whose uncertainty is missing or over 5 ms, places no camera,
and neither does a difference from the head camera of more than 1 s. The aligner's log says which entry.

### When no figure is given

| The tool says | Do this |
| --- | --- |
| *The time code was read in N of M pictures (60 are needed). Hold the camera so the whole code and its white margin are in the picture* | The code was not found: bring it wholly into the picture with its margin, square to the screen, and remove reflections. |
| *it is too small in the picture* | Move the camera closer, or make the browser window larger. |
| *it is too faint in the picture* | Raise the screen's brightness, keep light off the screen, and let the exposure settle before filming. |
| *The display changed during the exposure in N of the M pictures that show the time code* | The exposure is too long for the display's refresh. Turn the screen's brightness up so the exposure shortens, or record a longer take. |
| *The readings do not agree* | The page missed refreshes or frames were stamped late: close other programs on the display's computer, keep the page in front, record again. |
| *The frames' times and the time code they show are N s apart* | The code does not show this station's clock: show it from the tool running on the station computer. |
| *The pictures caught only N% of the display's refresh period ... the camera takes its pictures in step with the display* | Set the display to a refresh rate that is no multiple of half the camera's frame rate; record longer when the two are nearly in step. |
| *... so the clean ones all caught the same narrow part of its refresh* | Shorten the exposure. |
| *The latency is uncertain by about N ms, and 5 ms is the most that is installed* | The display refreshes too slowly for what the pictures covered: set a higher refresh rate that is no multiple of half the camera's frame rate. |
| *the take's session recorded 'A' as its left wrist camera, and --camera names 'B' in that role* | Name each camera with the role it filled in the take. |
| *Not used: the left wrist camera's figure ... and the head camera's are not of one run* | Film the code with both cameras in one take and install again. |
| *Not used: ... has no figure for the head camera to stand against* | The file holds no usable figure for the head camera: film the code with the head camera and that one in one take and install again. |
| *Not used: ... is outside the limits a figure is installed under* | The entry was changed by hand: measure that camera and the head camera again in one take. |
| *The head camera was not measured in this run* | The wrist figures are stored and the aligner does not use them: film the code with the head camera in the same take. |

### What the method cannot see

- **The display's lag.** From the moment the page draws a code to the moment the screen shows it there is the
  browser's own delay, the compositor's, and the panel's: commonly one to three refresh periods and the panel's
  response on top, tens of milliseconds in all. It is in every figure, the same for every camera filmed on that
  display, and nothing here measures it. Only an instrument that sees both the screen and a reference (a
  photodiode, a high-speed camera) can state it; when it is known, pass it with `--display-lag-ms`, at most 500.
  This is why the aligner uses only differences.
- **How closely the page placed the clock.** The page places the station's clock to half its fastest round trip,
  up to 2 ms, and places it anew every few seconds. That error is in every figure and in no stated uncertainty.
  Cameras filmed one after another can each carry a different share of it, so it does not wholly cancel in a
  difference: up to 2 ms for each camera at the limit, and an expected half a millisecond with the page on the station
  computer.
- **How closely the recorder mapped the camera's clock.** A frame's time reaches the recording through the
  recorder's mapping of the camera sender's clock onto the station's, which is held to
  `EGOCAP_CLOCK_UNCERTAINTY_BUDGET_MS` and made anew in every run. Its error on the day of the measurement is in
  the figure. For cameras on one sender it is the same and cancels in their difference; for cameras on different
  senders it does not, and a later run maps each sender afresh, so a difference between senders holds only as
  well as those mappings repeat.
- **How the panel puts a picture up.** A panel changes its rows from top to bottom over a good part of a
  refresh period. A frame exposed while that change crosses the code shows one code above and the next below,
  and is refused as torn, so the moments of a refresh in which the code is clean are fewer than the whole
  period, the more so the taller the code stands on the screen. The readings then cover less of the refresh,
  and a take can be refused for coverage with nothing wrong with the camera: make the browser window less
  tall, so that the change crosses the code in less time, and move the camera closer to keep the cells large.
  How much of a refresh a real panel leaves clean has not been measured here.
- **A display at one and a half times the camera's rate.** Two moments of the refresh half a period apart read
  as covered (see "Showing the time code"). The tool does not tell this from real coverage; the refresh rate is
  the operator's to set.
- **A camera in step with the display whose stamps jitter.** Stamps that scatter by a quarter of a refresh period
  or more look like readings that cover it. The figure is then off by up to half a period, 3.5 ms at 144 Hz, with
  a small stated uncertainty.
- **Where the stamp sits in the exposure.** The figure is from the middle of the exposure to the stamp, for the
  rows the code covered. A sender that stamps the start or the end of the exposure differs from another by a
  share of the exposure time, which is in the figure as it should be.
- **The tracking's own delay.** The measurement relates cameras to the station clock, never to the headset. The
  head camera's lag against the tracking remains the headset calibration's to find.
- **Anything that changes between the measurement and a take**: another sensor mode, another frame rate, a
  sender under load.

### Which figure wins in an aligned take

The time aligner reads the copies of `head_camera_extrinsics.json` and `camera_latency.json` the take's session
carries.

1. **The head camera's lag is the headset calibration's alone.** When the extrinsics file states it, it is taken
   off every camera exactly as before (see "Camera lag in aligned takes"). The head camera's measured figure is
   never taken off anything: it holds the display's lag, and the searched lag was found against the tracking
   itself, which is what a take is aligned to.
2. **A wrist camera is placed against the head camera** when the session's `camera_latency.json` holds a figure
   for it and one for the head camera from the same run, each within the limits a figure is installed under, and
   the session's own record of its camera roles (`camera_roles.json`) has that camera in a wrist role: the
   difference of the two comes off that camera's times as well. A wrist camera with no figure, one from another
   run than the head camera's, one outside those limits, one more than 1 s from the head camera's, one the
   session had in no wrist role or one the file names under two roles gets what the head camera gets, as before.
3. **Nothing is used** when the file has no figure for the take's head camera, when the camera it names as the
   head camera is not the one the session's own record of its camera roles names as its head camera, when it is
   not the camera the extrinsics file is stamped for, or when the file cannot be read; the aligner's log says
   which. The session's record is what catches a change of roles: after the head camera and a wrist camera
   swap, the installed file still names the earlier head camera, and its difference would come off the wrong
   camera with the wrong sign. A session that carries no record of its roles, or one that names no head camera,
   cannot show that the figures are about its cameras, and none is used. A file of a newer layout than this
   software reads refuses the take, as a newer extrinsics file does.

So a session with no `camera_latency.json` is aligned exactly as it was before this tool existed, and installing
figures changes only how wrist cameras are paired, in takes recorded after the install. An aligned episode in
which a camera had more or less taken off than the head camera says so in its `latency` attribute:
`camera_lag` is what came off every camera (zero when the session states no head camera lag), and
`camera_lag/<camera>` is all that came off that camera.

The `latency` a station file may state for a video source is not read by the recorder or the aligner, and this
tool does not write it; the figures live in the calibration directory, where an install is archived and every
session gets its copy.

## Command line

`recording/tools/calibrate_station.py` runs from this example's `egocap/` directory and needs no backend. `camera`
and `rectify` only read the take and write nothing into the take's recorded session, which is the directory that
holds the episode and the calibration files the recorder copied in with it. `--calibration-dir` defaults to the
station's calibration directory. `--verbose` shows the log on stderr: the library's own account of the work, down
to its debug records.

**Name a take in the session it was recorded in.** That session is where the record of a corrected run is kept
(`rectification.json`), and `camera` and `rectify` ask it whether the take's video was recorded corrected. A take
copied without its session, or named by the place a link in its session leads to, cannot say, and is refused:
*this take is not in the session it was recorded in, so whether its video was recorded corrected is unknown; pass
--video-as-received if it was recorded without rectification*. `--video-as-received` states exactly that, and the
command then goes on. A corrected copy made by `rectify` carries its own record and needs no flag.

### `camera`: solve a camera from a take

```sh
uv run python recording/tools/calibrate_station.py camera <recordings>/<session>/episode_3 \
    --camera head_human_camera --role ego --model fisheye
```

This runs the solve the Headset calibration tool runs. `--camera` is the camera's name in the take and `--role`
(`ego`, `wrist_left`, `wrist_right`) the role it fills, which decides the file an install writes.

| Option | Meaning |
| --- | --- |
| `--mode both\|intrinsic\|extrinsic` | What to solve. Default `both` for `ego` and `intrinsic` for a wrist role; a wrist role takes nothing else. `extrinsic` solves against the head intrinsics installed in the calibration directory, or, for a take recorded corrected, against the corrected picture's camera. The page refuses installed intrinsics that were solved for another camera than the one in the role; the command line does not look, so check they are this camera's. |
| `--model pinhole\|fisheye` | The lens model the intrinsics are solved under (see "Lens models"). Default `pinhole`: pass `--model fisheye` for a wide-angle lens. An argument error beside `--mode extrinsic`, which uses the lens model of the installed intrinsics. |
| `--squares 14x9 --square-mm 40 --marker-mm 30 --dictionary DICT_5X5_1000` | The board. The values shown are the defaults. |
| `--camera-latency-ms auto` | How far the camera's frame times lag the head tracking. `auto`, the default, finds it from the take as the page does. A number of milliseconds is used as given, with no search; a positive one means the frames were taken that long before their recorded times. |
| `--latency-search-ms 200` | With `auto`, how far either side of no lag to look, at most 1000. |
| `--scan-step 1` | Look at every N-th frame only: faster, less thorough. The page sets this by itself for a long take; here every frame is looked at unless told otherwise. |
| `--picks 30` | How many frames to solve from. |
| `--out DIR` | The review folder. Default `<calibration dir>/runs/<time>_camera_<role>`. It must be new or empty: a run only adds files, so an earlier run's would be taken for its own. It must not be the take's recorded session, inside it or around it. |
| `--install --operator NAME` | Install what the grade allows, archived and stamped in the ledger as the page does. The name is spelled as takes and the page's installs spell it, each run of spaces an underscore, so one person is one name in the ledger. A name the station's rule refuses (blank, holding a control character, or longer than `MAX_OPERATOR_LENGTH`) is an argument error. Refused when the calibration directory is the take's recorded session or inside it: the files there are the copies frozen with the take. |
| `--stream-divisor D --stream-source-size WxH` | The stream the take was recorded from: the whole number the camera bridge divided the camera's picture by, and the size of the picture it receives. Written into the solved intrinsics as their `stream` entry, as the page's solve writes it. Needed when the take was recorded from a bridged camera and the launcher is to rectify with the result. Given together; an argument error with `--mode extrinsic`, which solves no intrinsics. Refused before the solve when the take's picture is not that size divided by `D`. |

It prints progress to stderr and then a summary. The numbers below are from a synthetic take whose frames were
stamped 20 ms late, solved under the default model:

```text
Camera head_camera, role ego, mode both
Views: 40 found of 40 looked for, 40 of 40 frames scanned
Intrinsics: excellent
  fx 520.27  fy 515.28  cx 322.37  cy 238.57  (640x480)
  pinhole model, distortion -0.00176 +0.01546 -0.00001 -0.00001 -0.03518
  RMS 0.104 px from 40 views (0 removed as outliers)
  Corners seen out to 27 degrees from the axis; the picture's corners lie at 38 degrees.
  may be installed
Extrinsics: excellent
  best solver TSAI over 40 views
  board position spread 0.2 mm, PnP RMS 0.09 px
  camera on the headset: +79.7 mm forward, +20.0 mm left, -30.2 mm up
  camera lag 20 ms, found from the take (the board stands within 0.2 mm with it, 29.7 mm without)
  may be installed, with this run's intrinsics
Overall: excellent
Review files: <review folder>
```

The camera lag line reads `found from the take` when the search adopted a lag, `no clearly better lag found within
200 ms either way` when the recorded times stand, and `as given` for a number from the command line.

The intrinsics of a synthetic take through a fisheye lens, solved with `--model fisheye`, and of the same take
solved under the default model:

```text
Intrinsics: excellent
  fx 281.93  fy 279.93  cx 326.42  cy 236.27  (640x480)
  fisheye model, distortion +0.01722 +0.00395 -0.00799 +0.00385
  RMS 0.131 px from 31 views (0 removed as outliers)
  Corners seen out to 72 degrees from the axis; the picture's corners lie at 79 degrees.
  may be installed
```

```text
Intrinsics: acceptable
  fx 288.53  fy 286.78  cx 314.68  cy 234.28  (640x480)
  pinhole model, distortion -0.23344 +0.04989 -0.00110 -0.00039 -0.00439
  RMS 0.899 px from 30 views (0 removed as outliers)
  Corners seen out to 65 degrees from the axis; the lens model does not reach the picture's corners.
  not installable: Intrinsics are installed only when excellent, and this solve is acceptable at 0.90 px.
```

Without `--install` nothing is written outside the review folder. With it, the tool installs what the grade allows
and says, per file, whether it was installed and why not: intrinsics the grade calls installable, and a position
solved in the same run only together with them. A part the grade refuses does not change the exit status.

A session directory may still be read from: `--mode extrinsic --calibration-dir <session>` solves against the head
intrinsics frozen with the take, given an `--out` outside the session; without `--out` the review folder would
default into the session, which is refused with that advice. The session is recognised however it is named: through
a link, by a relative path, or under another spelling of its path on a volume that ignores case. A session that
holds only a link to the take is protected the same way as the directory the take is stored in. Each of these
refusals is made before the take is searched, so a refused run has written nothing. An install cannot end the
recording batch that is open: start a new batch on the recording page after it, so that the takes recorded next
carry the new files.

A take recorded corrected (its session's `rectification.json`, or the episode's own, lists the camera) is treated
as the page treats it. A run that solves the lens is refused before the take is searched: *not solved: this
take's video was recorded already corrected, so the lens cannot be calibrated from it; record a take with the
capture stack started without rectification*. `--mode extrinsic` solves against the corrected picture's camera,
needs no installed intrinsics, and says so in the second line of its summary: `Corrected video: this take was
recorded already corrected, so the position is solved against the corrected picture's camera and not the
installed head_camera_intrinsics.json`. A take whose record cannot be read is refused in every mode.

The command line does not know the stream a take was recorded from, so it is told: `--stream-divisor D
--stream-source-size WxH` writes into the solved intrinsics the `stream` entry a solve from the page writes, by the
same code, and the summary says so (`Stream: solved on the 1280x992 picture the camera bridge receives, divided by
2; the calibration records that for rectification.`). Give them whenever the take was recorded from a camera the
bridge publishes divided and the launcher is to rectify with the result: intrinsics without the entry are taken
only for a picture of their own size, and the launcher refuses to start on a divided one (*the calibration was
solved at 640x496, which is not the 1280x992 picture*). Both numbers are on the camera's card in the Rectification
tool (*The camera bridge receives 1280 × 992 px and publishes 640 × 496 px, the picture divided by 2.*) and in the
run's `streams_state.json`. When the take's picture is not the stated size divided by `D` the run is refused
before the solve and nothing is written: `not solved: the take's 640x496 picture is not the 1920x1080 picture the
camera bridge receives divided by 2; give the stream's own --stream-divisor and --stream-source-size, or leave
both out for a take that was not recorded from a divided stream`. Leave both out for a take of a camera the
bridge does not carry.

Exit status: 0 when the take was solved, whatever its grade; 1 when it could not be solved, a file could not be
written or a place it was told to write was refused; 2 for an argument error. The reason for a 1 is one line on
stderr. For a file that could not be read or written it says which side failed, the take or the review folder. A
failure the solve has no words of its own for is named by the error raised, as *the solve failed in a way it has no
words for (...)*: a damaged take fails this way, and so would a fault in the code, which that line cannot tell
apart. Run it again with `--verbose` for the traceback, which is printed only then.

### `rectify`: a rectified copy of a take

```sh
uv run python recording/tools/calibrate_station.py rectify <recordings>/<session>/episode_3 \
    --camera ego=head_human_camera --out-size 1280x960 --balance 0.2 --allow-border
```

Each `--camera ROLE=NAME` writes the take's video `NAME.mp4` again, corrected into the picture asked for, with the
intrinsics of `ROLE`. One geometry applies to every camera named. The copy goes to `--out`, by default
`<session>_rectified/<episode>` beside the session. For a take the recorder set apart, which lies under
`_quarantine/<session>`, that default would be in the quarantine folder, and the command writes nothing there:
*not rectified: this take lies in the quarantine folder, where no copy is written beside it; say where to write
one with --out*. The command reads no record of what became of a take: it corrects the take it is given, a
flagged one included, and whoever runs it answers for where the copy goes. The copy holds one video per rectified
camera and
`rectification.json`: for each rectified camera the record a plan gives (see "What is recorded") with
`calibration_source`, `source_video` and `frames`, and for each camera left out `"rectified": false` and the
`reason`. The record's `oversample` says which oversample the copy was made at, and its `encoder` (`name`,
`quality`) how the videos were written. The record has the permissions of the videos beside it.

**Which calibration.** A take is corrected with the lens calibration it was recorded under: the copy of the role's
lens frozen in the take's own session, under the role's lens name where the session holds one and under the role's
own name otherwise. The station's file in `--calibration-dir` is used only when the session holds none. The
report and the record (`calibration_source`: `session` or `station`) say which, and the report says when the
station has moved on:

```text
head_camera: rectified 40 frames with the station's head_camera_intrinsics.json (pinhole), 640x480 to 1280x960, field of view 71.1 by 56.3 degrees
  the take's session holds no head_camera_intrinsics.json, so the station's was used as it is now, which may not be the calibration the take was recorded under
  1.1% of the picture has no source pixel and is black
Encoded with ffmpeg_h264 at quality 12
Rectified copy: <out>
```

With the session's own file the first line reads `with the take's own ...`, followed by `the station's ... is
another calibration by now; the take's own was used` when the station's file describes another calibration. A
session copy that cannot be read leaves the camera out; it does not fall back to the station's. Neither file is
used for a video it was not solved for: a calibration stamped for another camera leaves the video out (`... was
solved for camera 'a', not 'b'; give this video the role its camera filled when the take was recorded`). A file
that names no camera is used as it is.

Nothing of a take is read through a link, because a recorder never writes one. A video file that is a link is no
video of the take, and no copy is made of it. A lens file of the session that is a link, or is no regular file, is
not opened and counts as not held: the station's file is then used, and the report and the record
(`session_calibration_unread`) say so: `in the take's session head_camera_intrinsics.json is not a file a recorder
wrote (it is a link, or no regular file), so it is not read, so the station's was used as it is now, which may not
be the calibration the take was recorded under`. A `rectification.json` that is one leaves every camera out, since
whether the video was recorded corrected is then unknown.

| Option | Meaning |
| --- | --- |
| `--out-size 640x480` | The size of the corrected pictures, even in both directions. |
| `--balance 0` | Which part of the lens's view to show, from 0 (only where the camera supplies every pixel) to 1 (the camera's whole view). |
| `--fov-scale 1` | Widens that view when above 1, narrows it when below. |
| `--matrix FX FY CX CY` | State the corrected picture's camera matrix outright in place of a fitted view: its focal lengths and principal point, in pixels of the output size (see "The stated view"). `--balance` and `--fov-scale` may not be given with it: `--matrix states the view outright: leave out --balance and --fov-scale`. |
| `--allow-border` | Accept a view that leaves pixels no source pixel fills, written black; without it such a view is refused. |
| `--oversample N` | Correct into a picture `N` times the output size a side, then box-filter it down by `N` (see "Oversample"). With a number the copy is made as a station whose plan states that oversample records. Without the option each camera gets the oversample its own reduction needs. |
| `--encoder ffmpeg_h264` | The video writer: `ffmpeg_h264`, `ffmpeg_h264_nvenc` or `opencv_mp4v`. Those named after `ffmpeg` need it on `PATH`, with the encoder they name in it (`libx264`, `h264_nvenc`): the ffmpeg is asked once which encoders it has. Without the program or without the encoder the command says so and stops before anything is written. The encoder program runs at the lowest priority. |
| `--quality 12` | The H.264 constant-quality factor the videos are written at (`-crf` for `ffmpeg_h264`, `-cq` for `ffmpeg_h264_nvenc`): a lower number is a better picture and a larger file. 1 to 51 for either. 0 is not taken: at 0 `ffmpeg_h264` writes a lossless stream in a profile most players and hardware decoders refuse, and `ffmpeg_h264_nvenc` reads 0 as leaving the choice to the encoder. The default, 12 (`rectify_take.DEFAULT_QUALITY`), is the quality a station records at unless its station file says otherwise, so a copy is written as carefully as the take it is made from. The number is taken only as it is written in plain digits: `030`, `+30`, `3_0` and `1e1` are argument errors (`'030' is not a whole number written in plain digits`). A value the encoder cannot honour is an argument error, as is any value with `opencv_mp4v`, which has no quality to set: nothing is written at another quality than the one asked for. |

The view is chosen as described under "How the corrected view is chosen", with the same refusals. A geometry that
cannot be (an odd size, a balance out of range, an oversample the size does not take, `--matrix` beside
`--balance` or `--fov-scale`) is an argument error before any work, and so is a quality the encoder cannot honour
(`--quality: the quality must be a whole number from 1 (the best picture) to 51 (the smallest file) for the video
encoder 'ffmpeg_h264'`). A camera is left out, with
the reason printed, when its video was recorded already corrected (the take's session or the episode itself holds
a `rectification.json` that lists it), when neither the session nor the station holds its calibration, when the
calibration cannot be read, and when the planner refuses the calibration or the view.

The copy follows the rules the bridge states for its step and its downscale: one bilinear pass through the plan's
maps, then a box filter by the oversample. It is computed with OpenCV on the CPU, so it is the bridge's output in
geometry, not pixel for pixel. Where one pass would skip source pixels and no `--oversample` is given, the copy is made at the
oversample that avoids it, and the report says so: `corrected at 1920x1440, an oversample of 3, then box-filtered
down to the output size`. A station records the same picture only when its plan states the same oversample.

The take is never touched. An output that already exists is refused, never replaced, and so is one inside the
recorded session or around it. The copy appears complete or not at all, and a refused or failed run leaves nothing
behind. Every frame is written in order, so frame `i` of a rectified video is frame `i` of the recorded one and
the take's own times and tracking apply to it. A video that ends before the frames the take recorded for it is
damaged, and the run fails without a copy. One that goes on past them is not the take's video, and the run stops
at the first frame too many, however long the video is: `head_human_camera.mp4 holds more frames than the 300 the
take recorded: the video is not the take's own, so no copy was made of it`. A take that holds no frame times
for a camera, as a folder of videos alone does not, gives nothing to count against: the copy is made, its record
marks the camera `"frame_count_checked": false`, and the report says that a video cut short gives a shorter copy.
A frame that is not of the video's size ends the run and names the video. A video that declares a picture of
more than 32 766 pixels a side is left out before a frame of it is decoded. A writer that fails is reported with
what the encoder program said, where it said why: `... could not be written: the encoder said '...'`.

Exit status: 0 when at least one camera was rectified; 1 when none was or the output was refused; 2 for an argument
error.

### `table`: a remap table for a bridge started by hand

```sh
uv run python recording/tools/calibrate_station.py table --role ego --source-size 2560x1984 \
    --out-size 1920x1440 --out head.icrmap
```

This plans one camera's rectification from the intrinsics installed for `--role` and writes the remap table the
bridge's `rectify` step loads, as the launcher does at every start. It is for bringing a bridge up by hand.

| Option | Meaning |
| --- | --- |
| `--role ego\|wrist_left\|wrist_right` | The camera's station role, which names its intrinsics file. |
| `--source-size WxH` | The size of the picture the bridge's `rectify` step receives: the stream's own, before any downscale. |
| `--out-size WxH` | The size of the corrected picture. Default: the source size. |
| `--balance 0`, `--fov-scale 1`, `--matrix FX FY CX CY`, `--allow-border` | The view, as for `rectify`. |
| `--oversample N` | Plan the table at `N` times the output size, for a bridge stream that divides by `N` after the step (see "Oversample"). Default 1: the table makes the output picture itself, and the plan's warning names the oversample a strong reduction needs. |
| `--calibration-divisor D` | The whole number the picture was box-downscaled by before the calibration was solved on it. Default: what the calibration's `stream` stamp declares, else 1. |
| `--out FILE` | The table file to write, in a directory that exists. An earlier table there is replaced; any other file is not. |

It prints the file's facts, the plan's figures and warnings, and the option to start the bridge with. From a
synthetic fisheye calibration solved at 640x496, with `--source-size 1280x992 --calibration-divisor 2 --out-size
960x720`:

```text
Table: <the table file>
  5529648 bytes, payload hash 4eb6c1f4baa1cd45 (FNV-1a 64-bit)
  source 1280x992, output 960x720
  calibration head_camera_intrinsics.json (fisheye), divisor 2 as given
  output camera: fx 316.73  fy 316.73  cx 510.85  cy 345.67
  field of view 113.0 by 97.3 degrees
  looks up to 63 degrees off the lens's axis; the calibration does not say how far out it saw the board
  source pixels per output pixel: 1.77 at the centre, 1.78 at most
  without a source pixel: 0% of the picture
  plan <the plan's id, a SHA-256>
Bridge: --stream NAME=TRACK --gpu-step NAME:rectify=<absolute path of the table>
```

With `--oversample 3` on a 2560x1984 source and a 640x480 output, the lines that differ:

```text
  source 2560x1984, output 640x480
  oversample 3: the table makes 1920x1440, which the bridge shrinks by 3 to the output
  source pixels per pixel of the table's picture: 1.78 at the centre, 1.78 at most
Bridge: --stream NAME=TRACK:3 --gpu-step NAME:rectify=<absolute path of the table>
```

The step makes the table's picture, which the stream's `:DIV` then divides. At an oversample of 1 give the stream
no `:DIV` of its own beside the step; at an oversample of `N` give it `:N`, as the `Bridge:` line shows. The
published size must be the size the streams file declares.

A stated view takes the four numbers of the corrected camera in place of a balance and a scale:

```sh
uv run python recording/tools/calibrate_station.py table --role ego --source-size 2560x1984 \
    --out-size 640x480 --matrix 260 260 320 240 --out head.icrmap
```

The report's `output camera` line then reads the stated numbers back (`fx 260.00  fy 260.00  cx 320.00  cy
240.00`), and a matrix that is no pinhole camera's is an argument error: `the corrected picture: the output camera
matrix must be 3x3 with positive focal lengths, no skew and a last row of 0 0 1`.

A bridge started by hand is unknown to the backend. The backend learns what was applied to a stream only from the
file the launcher names in `EGOCAP_STREAMS_STATE`; without it every camera's video is taken for uncorrected, so
sessions get no `rectification.json` and the calibration tools would take corrected video for the lens's own. Use
the launcher for anything that is recorded.

Exit status: 0 when the table was written; 1 when it was refused, with `not written: <one line>` on stderr and no
file left; 2 for an argument error.

## Limits

### Not yet verified on hardware

Nothing in this guide was run on a camera, a headset, a glove or a GPU. The egocap side is exercised by its tests
on synthetic data only: rendered boards, simulated lenses and tracking, and the command lines the launcher would
start its children with. What that leaves unknown:

- **The camera latency measurement has not been run on a display or a camera, and its page has never been opened
  in a browser.** Its tests read the time code from rendered pictures put through scale, tilt, blur, noise, video
  compression and a simulated exposure across a change of the display, and run two parts of the page's script
  outside a browser: its encoding, held against the reader's cell for cell, and its test of the timer. Nothing
  else of the page has run: its drawing, its full-screen key, its round trips to the clock, and whether a
  browser grants the finer timer the page is sent asking for. Not seen either: how a real panel's pixel response
  and top-to-bottom update look to a real shutter, whether a browser keeps to the display's refresh while it
  draws the code, how large a display's lag is, and whether a station's cameras and display drift across the
  refresh fast enough for a short take.
- **The camera bridge's GPU step has not been compiled or run.** No CUDA host was available, and no CI job builds
  the camera bridge. The step's rule, the table file and what the bridge tests without a GPU are described in
  [`../camera_livekit_bridge/GPU_PROCESSING.md`](../camera_livekit_bridge/GPU_PROCESSING.md). The preview and the
  offline copy follow that rule with OpenCV on the CPU; that the bridge's output equals them has not been seen.
- **Three cameras through the launcher have been run on an Orin once, in one way.** What was and was
  not run, and what a station must still check, is in
  [`CAMERA_SETTINGS.md`](CAMERA_SETTINGS.md#not-yet-verified-on-hardware), the one place it is kept.
- **No real board was captured.** How far towards the rim of a real wide-angle lens the board is still detected,
  and so whether the reach the guide and the fisheye grade ask for can be had, is not measured; neither is the
  fisheye solve on a real lens. The live guide judges blur by the board's size in the picture, not by where the
  board is: a lens much softer at its rim than at its centre could have every frame at the rim called blurred, and
  the picture's corners never counted as reached. The guide only advises: the take can be stopped and solved all
  the same.
- **No real gloves.** The fit, its translation bound and the check of the skeleton's joint order were run on
  simulated hands. A take in which a sound hand is a fist in most of the sampled frames would be named by that
  check wrongly.
- **No glove calibration was made or loaded with real gloves.** Everything under "Glove calibration" was run
  against the production CaptureServer with mock acquisition and a scripted stand-in for the glove maker's
  calibration program, the one CaptureServer's own calibration tests use. The stand-in names its own steps and
  writes made-up bytes. What that leaves unknown:
  - Whether a calibration completes with real gloves at all: CaptureServer's guide says the glove maker's program
    has not completed one (see [`capture_server/CALIBRATION.md`](capture_server/CALIBRATION.md), "Status"). What the
    glove software's steps are, how they are worded and how long they take is seen only when it runs.
  - What the glove software does without a licence. The tool passes on CaptureServer's account of software that
    stops answering and names no cause.
  - What it costs a real station that the capture session is ended and another started. The backend does that
    when a take is asked for by an operator whose pair is not the one loaded; when the pair of the operator in
    use is found changed, by a look or by the files in the folder changing; around a guided calibration; and
    when it asks again for a session it had asked for itself. None of it was done with real cameras, a real
    headset or real gloves.
  - How long a restart takes on a real station, and whether the headset joins the next capture session by
    itself. The first Record of an operator with another pair is refused while capture restarts, and the open
    batch ends; if a headset has to be reconnected by hand, every such change of operator costs that. Every
    number in this guide that depends on a restart was taken with the mock: a restart of about 10 ms, or capture
    sessions slowed to 1.2 seconds to start and 1.0 second to stop, as in the measurement of three operators
    under "Choosing and loading the pair".
  - How long an operator waits among others. There is no fixed bound on that wait. The operator refused first
    is served first, one name is remembered, and an operator who records without a pause keeps capture. The
    waits under "Choosing and loading the pair" were measured with three operators against the mock, and are
    not limits.
  - A pair capture cannot start with. While a change of pair is retried, nobody else can change the pair for the
    first 30 seconds; after that another operator's Record does. This was produced with a stand-in for a capture
    stack that fails whenever it is given one operator's files; the glove plugin is not known to do that.
  - What Record costs where the folder is slow. Record reads the calibration folder, so its latency is the
    folder's, 5 seconds at most; after that the take's session is given neither file, and the take is held
    where calibration is required. A folder that answers slowly, or not at all, was only stood in for.
  - That capture comes back on hardware that does not come up again at once. A restart or a hand-back whose
    session does not start, or starts and then ends, is asked for again, at waits that grow to 5 seconds. Such a
    session was only ever produced with the mock's faults: one that fails as it starts, and one that runs for a
    moment and fails. How real devices behave when a session ends right after CaptureServer accepted it, as one
    may whose devices were not yet let go of, was not seen.
  - A capture stack that fails after more than 30 seconds of running, again and again. Each of its sessions
    counts as one that held, so capture is restarted at once each time, a quarter of a second after the session
    ended, and the log says so each time. How real devices take being started that often was not seen.
  - What a station does whose first capture attempt of a backend run ends. Capture comes back by itself only
    after the backend itself has asked for it once, never for the first attempt of a backend run: the page
    stays on the ended state until the backend is started again, or until a change of pair or a guided
    calibration has the backend ask for capture. How often real devices end the first session of a day was not
    seen.
  - The times the backend waits. 3 seconds for capture to settle before another operator may have it restarted,
    30 seconds for which a change of pair holds the others while no session runs, 30 seconds of running before
    a session counts as steady, 10 minutes for which capture away for the gloves counts as a ready station, 5
    seconds for the recorder to end a batch, a second and a half for a look made as a take is asked for, and 5
    seconds for a turn. None of them was chosen against a real station's restart time.
  - Files changed by hand in the folder of a real station. A change is noticed at the backend's next look (about
    a second, and as a take of the operator in use is asked for), by the file's bytes, which are read again when
    its size or time of last change differ. That was tried on a local disk, and with stand-ins for a folder that
    gives a file's time coarsely or never twice the same; no network folder was tried. A pair replaced by hand
    with other bytes costs a restart; only a guided calibration replaces the pair capture runs with at no
    further restart.
  - Operators' real names. A name can have up to 122 letters from A to Z, digits and `_`, about 24 letters of an
    alphabet such as Greek or Cyrillic, or about 20 characters of Chinese, Japanese or Korean script, and a
    longer one has no files; a name typed in two Unicode forms is one operator. That the glove software takes a
    file named by this rule was not seen.
  - A pair under the other spelling (`AlexLeft.mcal`, `AlexRight.mcal`). Reading one was seen against mock
    acquisition with made-up bytes only: that the glove plugin loads files so named was not seen.
  - What the glove maker's calibration program leaves in the folder of an attempt that was cancelled after the
    left glove. The stand-in leaves nothing. The real program writes each glove's file by itself and may leave
    the left one; the backend cannot name such a file, and removes nothing it cannot name. CaptureServer refuses
    to list a folder of more than 2000 files and says so (*the calibration directory has more than 2000
    selectable files*), and the tool passes that on.
  - Whether the glove plugin, started without files after it ran with an operator's, leaves the gloves on that
    operator's calibration. The backend restarts capture without files for an operator who has none; what the
    gloves then use is the glove software's to decide.
  - That a glove refuses a file made for another glove in the way the plugin's code says, and that the plugin's
    report reaches the backend as a hand device whose path or id ends in `left` or `right`. The refusal was
    produced in tests by writing that report; the mock cannot produce it.
  - That the glove plugin loads the two files it is given. CaptureServer's tests show the two paths reach the
    plugin's command line; that is as far as anything here goes.
- **No live LiveKit room.** Live guidance from the frames a take is fed over LiveKit was run against the recorder's
  source in tests, not against a room.
- **No headset.** How a lost position is told (see "When the headset loses its position") rests on things not
  established here:
  - What a sound sweep reads on the pose stream these takes record is unknown. The limit comes from measurements
    on a headset of this kind, taken on another pose stream. The first take's log line, with the lowest and the
    median reading of the take, is how it will be seen; the solve's record carries the same two figures. If a
    sound sweep reads under the limit, `extrinsics.TRACK_FROZEN_M_PER_DEG` is the one constant to lower.
  - An operator who stands still and only turns the head can read under the limit for moments. That costs frames,
    and can flash the hint that the headset has lost its position, and does not cost the grade.
  - In rare simulated takes, results that may be installed were 10 to 12 mm off, with and without this rule.
  - The rule itself was run on simulated head tracks only.
- **Every limit was chosen on simulated takes.** The grade limits, the fewest views and corners, the
  rectification gates and the guidance's "ready" come from simulation, with what was measured stated at each
  constant. None has been checked against real cameras.
- **A very small corrected picture.** Whether the video encoder can make one is found only when the bridge creates
  it (see "What the launcher does at start").
- **What the files state of how they came to be** (`schema_version`, `provenance`) was written and read back on
  synthetic solves only. No reader outside this repository was run against a file that carries the added keys,
  and no file of a newer layout exists yet: each refusal of one was run on a file a test wrote, and "the software
  is updated" was a child process told that it reads layout 2. A station that ran the version before the
  aligner's refusal had its own exit status keeps the `.episode_N.refused` markers that version wrote for such
  takes; they stay passed over until the marker is deleted by hand. An identical record that holds a
  not-a-number is not recognised as identical and supersedes itself.
- **The live check of the installed calibration** was run on rendered boards and written-out head tracks only,
  and against the mock capture server, whose pictures hold no board. On hardware it is not known: how many pixels
  of error a sound calibration shows with real tracking noise and a real camera delay, and so whether the grade's
  limits, chosen for a solve, read a sound calibration as sound; whether the capture time the capture server
  stamps on a picture and on a tracking sample are close enough to one clock for the head pose at the picture's
  time to be the right one; how often a headset's position leaps in ordinary use, which starts the check over;
  and how pictures and tracking samples arrive relative to one another, which decides how often a picture waits
  for the tracking to reach its time (on the mock it happened within the first few looks).
- **What the check's verdict rests on that no headset has shown.** The offset and the lag the board's wander
  implies were found on rendered scenes, this project's and an independent reviewer's: a right calibration
  reads near zero, a centimeter of offset as a centimeter, 30 ms of lag as 30 ms. Not known on hardware: the
  noise a real headset's tracking adds to the board's place, which decides how many views pin the offset and
  the lag (the check takes it to be no less than half a millimeter); whether the 5 cm a second under which a
  head counts as still while the board's place is fixed suits a worn headset; and whether the limits for the
  lag, one and two steps of a solve's search, are the right ones.
- **Known, and left as they are.** Turning the head in place with very quiet tracking reads as a lost position:
  with the headset under about 11 cm from the axis it turns about and its position steady to a tenth of a
  millimeter, most pictures say *The headset has lost its position* and no verdict comes. The threshold is the
  head-track reader's, which a solve uses too, and whether a real headset is that quiet is unmeasured; stepping
  to the side as well as turning avoids it. Far from the board a right calibration is graded down: at three
  meters, with corners read to 0.7 px, the board's wander alone reads *Acceptable* or worse, so check from about
  a meter. Each poll costs the backend's event loop about a third of a millisecond per tracking sample that
  arrived since the last one, a third of a second after a long pause. A track lost while the check waits for
  the sender's clock is noticed only when that wait ends, up to ten seconds later. And a developer's setup that
  corrects the camera's video without the launcher's report has pictures of the corrected camera read with the
  lens file, so a right calibration reads bad there; takes assume the same report.
- **The live check of a camera that arrives over LiveKit** was never run against a real room or a real
  publisher: the room is a scripted frame receiver in the tests, the same stand-in the recorder's LiveKit tests
  use, and no LiveKit server ran on the machine this was built on. Not known: whether the join, the first frame
  and a usable clock mapping come within the times allowed (15 s, 10 s, 10 s) on a real network; how a LiveKit
  picture's mapped time and a tracking sample's time lie relative to one another on a real station, which the
  check's error in pixels depends on and which is unmeasured; whether the server forwards the track to a second
  viewer beside the operator's page without disturbing the page's preview; and whether 20 seconds is the right
  lease for a tablet whose browser throttles a hidden tab.
- **The picture-size note on Set up** was seen against the mock capture server, which declares one size for its
  cameras. Whether a real camera started in another sensor mode declares that mode's size to the session, and so
  whether the note appears for it, has not been seen.
- **The corrected copy's quality and its encoders.** The default of 12 is the recorder's own default, not a value
  chosen from real video: how a copy's size and picture change with the number was seen on synthetic frames only,
  with the software encoder. The hardware encoder was not run at all: that it reads a quality of 0 as its own
  choice comes from the encoder's description and not from a run here. That an encoder is offered only where it
  can run was seen with one ffmpeg, which has no hardware encoder; an ffmpeg that lists the hardware encoder on a
  computer without the hardware for it is found out only when a copy is written, and then says so.
- **Looking through a take.** That the frame shown is the frame numbered was checked on videos written here, by
  the two writers that need no GPU, decoded by one OpenCV build; a decoder that lands elsewhere after a seek is
  walked to the frame, which was tried with a stand-in decoder only. How long a step takes on a station's long,
  large takes is not measured: on a 640 × 496 synthetic take a step with all three views took 20 to 30 ms. No take
  recorded corrected by a real bridge was looked through: that state was built from the record the launcher would
  write.
- **A copy held for a take.** The pause, and the start of a take under a running copy, were measured with the
  recorder driven by the mock CaptureServer on one twelve-core development computer, which is not a station and
  does not run a station's operating system. There the lowest priority alone did not shorten a take's start and
  holding the encoder to half the cores did. What either does on a station, whether half the cores is the right
  share there, and whether a take that starts under a copy loses frames on real cameras, is not measured. That a
  copy stands aside through what the gloves do before a take was run against the real recorder with a wait
  standing in for the gloves; with real gloves, whose restart of capture lasts seconds, it has not been seen.
- **Takes marked bad, and takes that wait, in the take tools.** Kept, flagged, quarantined, interrupted, rejected
  and half-discarded takes were recorded for the tests by the real recorder from frames built in the test, on one
  computer. No take of a station was listed, looked through or refused there.
- **What a take's files claim, and what is not read through a link.** Links, a named pipe, a take that claims
  more frames than a day holds and a video that declares a picture too large were tried in tests, on one
  filesystem, which ignores case. That names are told apart without regard to case was tried there only.

### What the tools do not do

- **Glove calibration files are kept by name only.** There is no record of who made a pair or when, beyond the
  files' own dates, and the calibration log does not list them. A file replaced by hand under a name capture runs
  with is told by its bytes, which are read again only when its size or time of last change differ, and capture
  restarts for it between takes (see "Files changed in the folder by hand"). A pair that comes into the folder
  for the operator in use,
  who had none, is not looked for by itself: **Look for the files again** finds it. That look restarts capture
  only for the operator in use, and only when what it finds is not what is loaded. A completed calibration
  leaves the operator's two files in the folder and nothing else.
- **No fixed bound on a wait among operators.** While capture restarts for one operator's pair, and for 3
  seconds after it runs again, another operator's Record is refused. The operator refused first is then served
  first, for 5 seconds; one name is remembered, so of three operators the third can lose a round, and an
  operator who records without a pause keeps capture (see "Choosing and loading the pair").
- **A pair capture cannot start with is not named as the cause.** After 30 seconds without a session that runs,
  another operator's Record changes the pair and capture comes back. The operator whose pair it was is told so
  by no sentence of its own, and that operator's next Record loads the pair again.
- **Record waits for the calibration folder**, 5 seconds at most, at every take of the operator in use.
- **The run's first capture attempt is not asked for again** when it fails or its session ends. Capture comes
  back by itself only once the backend itself has asked for it since it started: after a change of pair or a
  guided calibration.
- **One glove is never calibrated alone.** The tool always calibrates the left glove and then the right, and saves
  both or neither.
- **A step cannot be started by voice.** Ready is pressed, with the mouse, with Enter or with S pressed twice (see "Keys
  in the tools"); the recording page's own shortcuts and voice commands are suspended while the tool is open, like
  in every dialog.
- **The launcher gives no camera its role by itself: the roles are the station's.** The launcher bridges every
  stream of its sender profile, each under the track `sensing-<stream id>`, and corrects each that has a role
  with its own role's calibration and saved choice; which stream is which camera is the assignment saved on the page (Settings, Station), read at
  every start. The two can differ only between a change on the page and the next start: the Station tab then
  says the capture stack must be started again, no take is recorded, with a station in use and with none, and
  the Rectification tool and the calibration tools say the same in a note. (With no station in use, a Camera
  setup whose every role is cleared is not compared, unless the run was started with roles for more than one
  stream: it is taken for a site that assigns no camera.) Nothing is
  corrected wrongly
  meanwhile: the bridge keeps the tables built at its start from each stream's own lens, and the lens files have
  followed their cameras to the names the next start reads them under. The launcher moves no calibration file
  and writes a camera's name into none, saves roles only from `--stream-role` and only at a start that goes
  ahead, and does not start while a move of the lens files stands unfinished. A lens file that names no camera
  is told from no other: the launcher, the checklist and the Station tab warn of it and nothing is held, so
  whether the roles given to such cameras are the right ones is not something software can see, and a change
  of the roles leaves such a file where it is unless the operator says it follows its camera. The
  camera sender is not asked to correct anything: where a sender profile has it remap a wrist picture itself, that
  has to be taken out first, because a picture corrected twice is bent again.
- **One rate for every bridged camera.** The bridge takes one frame rate for all its streams, so the launcher
  refuses a profile whose streams run at different rates.
- **Calibration takes are the recorder's takes, exempt from the capture checks.** A take either tool records is
  never judged by the capture checks: a board waved at one camera and hands held still are what those checks
  reject or set aside. It is never rejected for its camera's rate, flagged or quarantined; its record says why
  (`capture_checks_exempt` in its manifest, `capture_qc_exempt` in its metadata), and the recording page shows it
  as kept with *The capture checks did not run on this take.* The tools start their takes that way themselves:
  nothing a request carries decides it, and no take started from the recording page is exempt. In every other
  respect they are takes like any other: kept, counted, handed to time alignment, and listed in the day's
  recordings and in the end-of-day report. Their task text is `Calibration: head camera` (or
  `left wrist camera`, `right wrist camera`, `controller–glove offset`), which is how to tell them apart; the
  operator's own task text is put back when the take ends.
- **A calibration take can still fail, and then it waits on the recording page.** Storage integrity is checked
  as for any take: one in which no tracking row was recorded fails it and is not kept, and the tool says so (*no
  tracking was recorded: ...; its data stays on disk and can be discarded on the recording page*), followed by
  the recording page's own sentence for what the check found. The page lists such a take, with Discard, while
  the session it was recorded in is the one open for recording. One that was interrupted waits unfinished and
  holds the next take, like any interrupted take, until it is recovered or discarded on the recording page. The
  tool says so of its own take (*the take was interrupted and waits unfinished; recover or discard it on the
  recording page to go on*) and refuses to start another meanwhile (*an interrupted take is waiting; recover or
  discard it on the recording page first*). A take recovered there is finished exempt, as it was started, and
  kept; the tool that recorded it does not take it up afterwards, so record the calibration take again.
- **A take that waits from before rectification was switched on is resolved in a run started without it.** A
  session of a run that corrects a camera carries that run's files, and the recorder reopens a session to recover
  or discard a take only as it was recorded. A take that waits from a run that corrected nothing is listed on the
  recording page of a run that corrects a camera, and both of its buttons are refused there (*This take's session
  cannot be reopened under the current settings: ...*). Recover or discard what waits before the capture stack is
  started with a correction, or start it once with `--no-rectify` to do so.
- **A refusal of the recorder is said as the recording page says it.** When the recorder will not start or end a
  calibration take, the tool answers with the sentence a refused Record or Stop gets: the readiness reason the
  page shows, a recordings disk that is full or read-only named in words, and for anything unexpected *the take
  could not be started; see the backend log* (or *ended*). What the recorder raised stays in the backend log.
- **A camera that arrives over LiveKit is guided only while a take records.** The backend holds no picture of it
  before the take's first frame. The Rectification preview of such a camera is made on a frame of a recorded take.
  The one exception is the live check of the installed head calibration, which joins the room for as long as it
  runs.
- **The camera's lag is found only as well as the take shows it.** It is found from the take to within a 10 ms
  step, only when the head moved enough for a wrong lag to set the board wandering, and only inside the range
  searched: a lag found at or next to the end of that range is said to be doubtful. A number can be forced from
  the command line with `--camera-latency-ms`, and the range widened with `--latency-search-ms`.
- **One searched lag, and offsets only where measured.** The lag a headset calibration measures is the head
  camera's. The glove tool and the time aligner take it off every camera of a take, and the aligner adds, for a
  wrist camera, only the difference the camera latency measurement found (see "Camera latency"). A wrist camera
  never measured is taken to stamp its pictures as the head camera does.
- **The camera latency measurement is a command-line tool that reads a recorded take.** The calibration page has
  no entry for it, nothing guides the operator while filming, and the display's own lag is not measured.
- **The page's copy asks less than the command line's.** One framing for every camera of a copy, a fitted view
  only (no stated camera matrix), and the copy's default place, which must be a folder of the recording output
  itself (see "Where a copy may land"). A take that is not in the session it was recorded in cannot say how its
  video was recorded: the page's copy refuses it and the take's screen shows nothing of it corrected; the command
  line takes `--video-as-received` for it. A video with no frame times is not listed by the take's screen.
- **A copy that dies with the backend leaves its staging folder.** A cancel, a refusal, a failed write, a disk
  that runs short and a backend that is stopped all remove what the copy made. A backend that is killed outright
  cannot. What is then left is one hidden folder inside the folder of copies, where the copy would have appeared:
  `<session>_rectified/.<episode>.staging-<random>`, owner-only, holding the videos written so far. It is never
  taken for a copy, no listing shows it, and the next copy of the same take is written beside it. It is not
  removed automatically, because a copy the command line is writing at that moment has a folder of the same kind;
  whoever looks after the station removes it by hand.
- **Copies are not looked through.** The take's screen opens takes as recorded; a `_rectified` or `_aligned`
  folder is not listed.
- **The correction is one bilinear pass.** Undistorting, cropping and resizing are a single remap with no filtering
  first, so a corrected picture much smaller than its source is aliased unless the plan states an oversample. The
  plan warns of it and names the oversample that avoids it.
- **A corrected picture is only as good as the lens model out there.** Beyond the angle the calibration saw the
  board at, the model is an extrapolation. The plan warns when a corrected picture looks past it and refuses
  nothing for it.

## For maintainers

- **Library:** [`recording/egocap/calibration/`](recording/egocap/calibration/). `board` (the board and its
  detection), `take` (a recorded episode, read-only), `camera_model` (everything that depends on the lens model:
  projection, a pixel's ray, the board's pose), `intrinsics`, `extrinsics`, `grading` (grades, install policy,
  advice), `guidance` (the camera take's live guide), `camera_pipeline` (pick, solve and grade one camera),
  `camera_lag` (how far a take's pictures lag its tracking, from the stored lag and the latencies it and the take
  were recorded under), `live_check` (the check of an installed head-camera calibration against live pictures:
  where the board stands, the prediction's error, the verdict), `provenance` (what a file states of how it came
  to be: its layout, producer, grade, rule and validity, and the one refusal of a newer layout), `rectify` (gates,
  plan, remap table file), `rectification_files` (the files that carry a rectification from one program to the
  next: the plan, the launcher's streams state, the record of what was done
  to a take's pictures, each with its name, layout and reader), `rectify_take` (the offline copy), `station_store`
  (install, history, ledger, the operator-name rule), `wrist_offset` (the fit), `hand_view` (frame sampling,
  overlay, the glove take's live guide), `files` (file names and readers), `frames` (axis conventions). It
  imports nothing from the backend and is held to full branch coverage by
  `tests/recording/unit/test_calibration_*.py`, which build their takes in the test.
- **Backend:** the `calibration_*`, `glove_offset_*` and `rectification_*` modules, `take_inspection` (looking
  through a kept take), `rectified_copy` (the corrected copy as a job) and `streams_state` of
  [`backend/egocap_web/`](backend/egocap_web/), with routes under `/api/calibration`; see
  [`backend/README.md`](backend/README.md). `calibration_frames` notes the frames a take is fed over LiveKit for
  the live guide, and `streams_state` holds what the run's sessions carry.
- **Glove calibration:** `glove_pairs` (the naming rule, what CaptureServer's list makes of a pair, what a glove
  said of a file, saving a pair), `glove_service` (the operator in use, restarting capture with another pair, the
  take gate, the session's copies, the guided calibration and the hand-back of capture), `glove_routes`
  (`/api/gloves`) and `reasons` (a reason another program gave, made fit to show), over `capture_status`, which
  owns the capture connection, can end an attempt and start another, and asks again for capture the backend
  itself asked for. `preview_protocol.without_file_names` keeps a calibration file's name out of everything that
  is read without the control token. The page's part is `GloveCalibrationDialog` and `glovesApi`. The tests run
  against the production CaptureServer with mock acquisition and the scripted stand-in
  (`tests/backend/glove_rig.py`, `tests/capture_server/calibration_fake_worker.py`).
- **Time aligner:** `recording/egocap/recording/aligned_writer.py` reads the session's stored camera lag through
  `camera_lag` and carries the session's calibration files, the lens files among them.
- **Page:** `HeadsetCalibrationDialog`, `GloveOffsetDialog` with `GloveLabeler`, `RectificationDialog` with its
  take tools (`TakeTools`, `TakeInspection`, `takeApi`), the shared `CalibrationRecorder` and its sounds
  (`calibrationCues`) in [`frontend/src/`](frontend/src/).
- **Command line:** [`recording/tools/calibrate_station.py`](recording/tools/calibrate_station.py), tested by
  `tests/tools/test_calibrate_station.py`.
- **Launcher:** [`tools/start_system.py`](tools/start_system.py), tested by `tests/tools/test_start_system.py`.
- **GPU step:** [`../camera_livekit_bridge/`](../camera_livekit_bridge/), which reads a table and no calibration.

What holds everywhere:

- A take is read and never written, and nothing derived goes into its recorded session. Work files go under the
  calibration directory's `runs/` or to a review folder outside the session, an install goes to the station's
  calibration directory, and a rectified copy goes outside the session.
- A message that can reach the browser is written for the operator and names a file at most, never a directory.
- Nothing but `camera_model` calls OpenCV's projection, undistortion or pose functions for a calibrated camera:
  one model's coefficients fed to the other's functions give a plausible wrong answer.
- Whatever projects into a take's pictures, or poses a board in them, asks for the camera as that take saw it
  (`rectification_files.camera_as_recorded`), so no lens is applied to video that was recorded corrected. The
  backend's tools, the command line and the offline copy all ask that module whether a take was recorded
  corrected.
- Each limit has one home: grades and the install policy in `grading.py`, the measures they judge the views by and
  the fewest views and corners in `intrinsics.py` and `extrinsics.py`, "ready" in `guidance.py` and
  `hand_view.py`, the rectification gates and plan checks in `rectify.py`, frame picking and the tracking gap in
  `camera_pipeline.py`, what the head must have done and the lag search in `extrinsics.py`, the fit's bounds in
  `wrist_offset.py`, what a glove fit must rest on to be installed and the word beside its error in
  `glove_offset_session.py`. This guide repeats them for the operator; change both.
- How an operator's glove calibration files are named has one home, `glove_pairs.pair_for`, and the name of the
  folder's environment variable another, `egocap.core.data_root`, which the launcher and the backend both import.
- What the page's tools, the launcher and the command line must agree on is defined once, in the library, and each
  imports it: the ledger kinds (`station_store.ROLE_KINDS`), the `runs/` folder and its naming
  (`station_store.run_directory`, `station_store.CAMERA_RUN_TOOL`), how an operator's name is spelled
  (`station_store.operator_name`), the lag search's range (`camera_pipeline.DEFAULT_LAG_SEARCH_S`), the rule for
  a stored camera lag (`camera_lag.camera_lag_of_take`), the stamp of the tracking a pose file was made with
  (`files.pose_source_problem`), the one writer of the station's JSON files (`files.write_json`), and the plan
  file, the streams state and the session's record with their versions (`rectification_files`).
