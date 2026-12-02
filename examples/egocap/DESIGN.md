<!--
SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

SPDX-License-Identifier: Apache-2.0
-->

# Ego Capture UI

## 1. Ego Capture UI

Ego Capture UI is an IsaacCapture example for recording human demonstrations that robot-learning
systems can later train on. A typical station has a compute host, a headset, hand-tracking gloves,
a head-mounted camera, and two wrist cameras. The system records headset and controller poses,
hand tracking, and camera video as a series of episodes. Each episode is one take: an operator
starts recording, then keeps the take or discards it.

A browser page is the operator's interface to the station. It talks to a backend service over the
network, and the backend connects to CaptureServer, a standalone process that owns the capture
hardware and tracking session. The browser, backend, and CaptureServer run as independent
processes, whether on one machine or split across a local network.

![System overview: a capture station's headset, gloves and cameras connect to CaptureServer, which connects to the backend, which serves the browser and writes local recorded output.](assets/design/system-overview.svg)

*The capture station connects to CaptureServer; the backend holds the one connection to
CaptureServer, serves the browser, and writes recorded sessions to local storage.*

## 2. Capture station and data collection

### Operator workflow and station setup

A station belongs to one operator working at a time. A site usually has several, so the stations
are kept by the backend and chosen from the page: each has a name, a camera type, the camera that
fills each role (the operator's view and each wrist), the tracking devices it requires, and the
capture host address last given to its headset. The station in use names every recording and its activity log. A deployment's station
file still supplies the initial task instruction, the default operator name, the recording output
location, the cameras requested from CaptureServer, and the station label used while no station has
been set up. At startup, the backend reads the station's camera names and
types from the file and requests those streams from CaptureServer. An unconfigured deployment uses
a fixed development default that requests no cameras; a configured-but-invalid station file blocks
new recording until it is fixed.

The day follows a fixed order, shown as a progress rail: station, devices, record, wrap-up. The
operator puts their station in use and the page shows a live checklist of what that station needs:
every tracking device and camera, the calibration files of its cameras, and room on the recording
disk. Nothing is run; the checklist is judged continuously. With a station in use a take is refused,
with the reason, while any item fails; a device or check the station does not use is skipped. An
item fails for what would stop a take anyway (capture not running, no tracking data, a camera with
no frames), for a full disk, and for a tracking device the station requires (its headset, a
controller or a glove, chosen per station) that is not connected: switched off, not found, not
started yet, not reported, or switched off in the capture configuration. A required device must be
delivering its data: one that is connected with nothing to send holds recording, and one that still
delivers with a problem of its own, such as a rejected calibration file, only warns. A requirement
fails closed: one the software does not know, as a newer version may have written it, is kept and
holds recording until it is removed, and stations that were saved and cannot be read hold recording
until they are replaced. A calibration take is held only by the devices its tool uses. What goes beyond that only warns:
a device the station does not require reporting another state than connected, and missing
calibration files, which are optional unless the deployment requires them (an operator setting, off
by default). A station requires no device until it is told to. A camera whose video arrives
over LiveKit passes only while an operator's page reports its frames arriving in the preview, since
the backend joins that video only for the length of a take or of a live check of the head calibration
that an operator starts; anything else the page reports of it warns with what to check. With no stations set up the checklist only advises.

Before recording, the operator also selects or enters the task being demonstrated, and confirms the
live preview — camera video and tracked pose — looks correct. Starting an episode requires every required source to be
producing a current sample, not merely configured, so a camera or tracking source that has gone
stale blocks a new take rather than starting one against outdated data.

Recording itself is a short loop: start an episode, perform the demonstration, then either keep
the take or discard it. The operator can edit the task description between takes without
interrupting the session, and can rotate to a fresh batch of episodes when moving on to a new
block of work. Every take is checked automatically once it finishes writing, and the operator is
told what became of it and why.

The station's time is observed, not entered. The backend logs through the day whether the station
could record or was down, and why, and counts active and down time between the first and last take
of the day, so a station left powered on outside working hours adds to neither. Each down period is
kept as a blocker with its reason, in a daily log written on the station. A take that was interrupted
and waits to be recovered or discarded counts as down, as does time the backend could not observe.

At the end of the day a report lists every take of the day by session with what became of it: kept,
flagged, quarantined, rejected, discarded, or still pending after an interruption, with the reason. It is read from the recording
service's own record of each take, so a take that was not kept is counted rather than left out, and
each take belongs to the day it was actually recorded rather than the day its session was opened.
The report shows the station's active and down time with its blockers and the operator's notes, and
can be saved on the station. A dataset-reporting library function also counts each station's valid
versus excluded episodes from the saved session metadata, for offline use.

A misfiled task can be corrected from the report for one take or a range of a session's takes, and
the studio a whole session is labelled with can be corrected there too. Only labels change; recorded
video and tracking stay as captured, and a session is never moved: a corrected studio is written into
the recording's own metadata, and a session that lies in a folder named after the studio it was
recorded under stays in that folder. The report and the dataset counts read the studio from the
session's metadata, so they show the corrected one; a file browser shows the folder as it is. A
correction of either label is refused for a session open for recording, in this backend or in any
other recorder on the same output, while a take of that session is being time-aligned or another
correction of it is being written, while the session holds a take that was interrupted and is still
to be filed by, or into, what is being corrected (the recorder files such a take by the labels it
was recorded under), and for anything that is not a recorded session inside the recording output.
Whether a recorder has the session open, and which takes wait, are judged by the recorder's own
rules, the ones that list a waiting take with its two commands: the refusal over such a take names
that list, the correction holds the session without marking it as a recorder does, and the take can
be recovered or discarded right after.
Either correction is all or nothing: it is checked whole before its first write, a write that still
fails puts back what was written, and a correction that answers with a failure either left the
session as it was or says, from what the disk holds, which labels it could not put back. A group
whose studio or whole task was really changed stops receiving later takes of its session, which
claim a fresh group. A library function,
for offline use, relocates an older session saved under the wrong studio.

### Timing and calibration requirements

A usable recording depends on more than a working camera and a working headset. Each camera's
capture latency needs to be known so its frames line up with tracking samples taken at the same
moment. The head camera needs calibrated intrinsics and extrinsics so its images can be related to
the headset's own tracked pose, and each wrist camera needs its own intrinsics calibration for the
same reason. The hand-tracking gloves need a calibration specific to the operator wearing them,
since hand geometry differs from person to person; a station used by more than one operator tracks
calibration per operator rather than assuming one calibration fits whoever is currently recording.
A glove reports its hand relative to the wrist while the controller strapped to it is what is
tracked in the room, so each hand also needs the fixed offset from its controller to the glove's
wrist.

Station setup supplies and validates these calibrations once; recording uses whatever calibration
is currently in place without re-checking it for each take. Usable training data requires a
station whose calibration is current and correct. The camera files, the controller-to-glove
wrist offsets and each operator's glove calibration are made with the calibration tools described
under [Calibration](#calibration).

### Data sources

A session records three kinds of data at once. Headset and controller tracking comes from the
station's tracking system through CaptureServer's IsaacCapture connection: position and
orientation for the head and both controllers, plus each controller's button and trigger state,
sampled together so the three poses stay consistent with each other within one tick.

Hand tracking comes from the hand-tracking gloves, reported as a full per-joint hand skeleton for
each hand when it is being tracked, with the gloves' raw fingertip-sensor poses recorded on the
same row when the session requests them. The recorded hand-tracking row for a tick is dropped entirely
if either hand's wrist goes untracked — both hands together, not just the affected one — rather
than filled with a stale or fabricated pose; a live view can still show whichever hand remains
tracked, and the headset and controller rows for that tick are still recorded as usual. With the
raw sensors requested, a tick where a glove reported them is kept, and an untracked hand is
all zero on that row.

A typical station uses one head camera and two wrist cameras. CaptureServer streams the supported
camera set requested by the client, so a station can be configured with a different camera set
without changing how the rest of the system records or stores it. Every recorded sample carries
its own capture time, the station's own sampling moment, and receive time, the station-side moment
the sample was assembled for transport; downstream tools read timing directly from these recorded
values.

### Saved data

A kept episode is written to the station's local storage as one MP4 video file per recorded
camera, numeric tracking data — headset and controller pose, hand skeleton, raw glove fingertip
sensors — stored in Zarr, and
metadata: the task description and the operator who recorded it.

An automatic check runs once a take finishes recording and marks it kept, flagged, quarantined or
rejected, with the result and the reason in the session status the backend reports back: which
camera or stream, what was measured against which limit, and what to check. A measured tracking
problem marks the take bad but keeps it, letting downstream consumers decide for themselves whether
to use it; by a station switch that is on by default it is quarantined, set apart from its session
under the recording output, and otherwise it stays with its session, flagged. Either way it is not
time-aligned, and the page writes no corrected (rectified) copy of it, though an operator can look
through it there. A measured camera failure rejects the take and removes its media, since a recording
missing its camera content is not useful: a camera whose rate while it ran was under its minimum, or
that recorded too few frames for the take's length. A storage-integrity failure also rejects the take, but
keeps its data and reports where it is for inspection. The thresholds are deployment policy, read
from a documented defaults file that a site or a station can override, and each take's metadata
records the ones it was judged by.

A take interrupted mid-recording, including by a station restart, is retained as a pending episode.
In the session open for recording it holds the next take until the operator recovers or discards it
from the page; one left behind by an earlier session, recorded under any name the station has had,
holds nothing and is listed in the end-of-day report's dialog with the same two commands. A session
that a recorder still has open is not listed: the recorder marks it about once a second, which a
backend on another machine sharing the recordings folder can see without a shared lock, and when the
recorder cannot write that marker it refuses a new take and says so, without interrupting one that
is being recorded. Recover finishes the take and runs its checks, and is
offered only for a take that was completely written, while the station records the same sources
as when it was recorded; a take not yet checked is checked by the settings in force when it is
recovered, and its record says which those were. Discard removes the take's recorded media for good, so the page asks once before sending
it. A take the integrity check rejected is listed with Discard only while its session is the one
open for recording; afterwards its data stays on disk and is removed there.

Whichever of the station's calibration files are actually installed — the head camera's
intrinsics and extrinsics, each wrist camera's intrinsics, the controller-to-glove wrist
offsets, and the cameras' measured latencies (`camera_latency.json`) — are preserved with the recording session alongside its episodes, so a take stays tied to
the calibration active when it was captured rather than whatever calibration is live on the station
later. When the capture stack corrected a camera's video before it was recorded, the session's files
describe the video it holds: that camera's intrinsics file is the camera of the corrected picture,
the lens calibration it was corrected from is kept beside it under a lens name, and
`rectification.json` records the correction in full. At a station with gloves the session also keeps
a copy of the two glove calibration files the capture session ran with, the operator's own. Camera
latency is archived in two of those files. The head camera's lag against the tracking, found when
its position was solved, is stored in the extrinsics file, and time alignment takes it off the
pictures' times so that a picture is paired with the tracking of the moment it shows. How far each
camera's frame times lag a time code it filmed is stored in `camera_latency.json` when the station
ran that measurement, and time alignment takes the difference between a wrist camera's figure and
the head camera's off the wrist camera's times besides. A station that never ran the measurement
has no such file, and its wrist cameras are taken to stamp their frames as the head camera does. Calibration files are optional unless the deployment requires
them: a station missing one can still record, just without that sidecar present, and is held from
recording only while the
operator setting that requires them is on. Keeping a take commits all of this to the local record; discarding one removes
its recorded media, so a discarded take's video and tracking never appear in the saved session.

### Downstream dataset use

A session's recorded episodes are the input to downstream training and dataset-conversion tools
outside this design's own scope. Those tools depend on a stable output contract: consistent source
names, file layout, image dimensions, coordinate frames, units, and joint order from one session to
the next. Reconfiguring how a camera or tracking source is captured does not change the name or
convention its recorded data carries, since a downstream reader keys on that contract rather than
on how the data was produced -- the mapping that preserves this for hand tracking (OpenXR's wire
convention to the saved joint order) is implemented but not yet verified against real hardware; see
`recording/README.md` for the current status. A camera's rectification is the exception a reader has to
check for: it changes the recorded picture's size and geometry to the ones the operator chose. The
session's `rectification.json` says so, and the session's intrinsics file for that camera describes the
corrected picture. Video encoding is held to a looser standard: a file's pixels need not
match a different capture path exactly, since image dimensions, camera identity, and the alignment
between a frame and its tracking sample are what actually matter for compatibility, not
byte-for-byte pixel equality.

## 3. Web interface

### System overview

The web interface is two cooperating processes with a clean split of ownership. CaptureServer
owns the capture hardware: it holds the tracking session and reads the station's cameras, exposing
them through one hardware-facing interface independent of any particular recording application.
The backend owns the operator-facing side: it holds the one connection to CaptureServer for as
long as it runs, tracks the current recording session and its episodes, writes the local files,
and serves the browser page. A station swaps in different tracking or camera hardware without
changing how the backend records or serves a session.

A browser reaches the backend over the local network. Sending a recording command requires an
operator name, recorded with the take for attribution, and a control token issued once per backend
run, which authorizes the command. The WebSocket connection itself accepts only pages from an
origin the backend recognizes. Together, origin admission, the control token, and operator
attribution form the access model for a trusted, single-operator, single-station deployment.

![Browser connections: the backend reaches the browser over one WebSocket for commands, status and tracking, a separate MJPEG camera-preview path, and an optional embedded 3D view.](assets/design/browser-connections.svg)

*Three independent paths connect the backend to the browser: a WebSocket for commands, status and
tracking; MJPEG camera preview; and an optional embedded 3D view.*

### Data Recording Page

The data recording page is the operator's primary screen, and the one place a demonstration
session is actually run from start to finish. It shows the live camera grid and the current
tracked pose, the task description, and the recording controls: start, stop, discard, and rotate
to a new batch, available as on-screen buttons and keyboard shortcuts alike, usable with hands busy
demonstrating a task. Buttons and keyboard shortcuts use the same readiness checks. A take is started
by key with S pressed twice in quick succession, so that a stray key starts none; stopping and
discarding are one press, and so is a click on any button. A command that
cannot run — no operator entered, no camera ready, no task set — is rejected with the specific
reason, and a take's outcome is
reported once its check actually completes, not assumed from the stop command alone. A take's
data ends at the press that stops it; the page says it is being saved until it is safe on disk
(written out, its encoders released, its files synced), and the next take can start then. Its
checks follow, one take at a time in the order recorded and never beside a take that is being
started, recorded or stopped; until they end the page says the take is being checked, and the
batch's counts change when they do. An outcome that arrives during a later take and is not simply
"kept" stays on the page until the operator marks it seen. A new batch clears what the page shows
of the batch's takes, so it is refused while a take is being checked and offered again with the
outcome. A backend that stops with takes still
to be checked finds them sealed at its next start and lists them to be recovered, under the rule
that a take recorded with another configuration is not finished silently. A take's data begins at the press that
starts it: the recorder holds what is captured while it opens the take's files. For video from a
LiveKit room it stands in the room between takes, so that a take joins nothing; while it is not in
the room Record is refused with the reason. The outcome
stays above the cameras until the next take starts, in the backend's own sentences, and an outcome
the page does not recognise is shown as unknown rather than as kept.

If a browser tab reconnects mid-session, it is brought back to the same live state, since the
recording session itself lives in the backend, not in any one tab. The task description opens into
an editable draft between takes, with explicit Save and Cancel actions, without pausing the live
preview; saving applies the new text to the next episode that starts, while an episode already in
progress keeps the task text it was started with.

Pressing Space outside any text field, or clicking a toggle, turns voice control on. Listening
stays on across takes until it is turned off or the operator says "stop listening".

A fixed set of phrases invokes the same start/stop/discard/task command handlers and eligibility
checks the buttons and keyboard shortcuts use. A spoken `task <text>` opens the same draft editor,
with its own spoken save/cancel phrases; a spoken discard opens the same explicit confirmation the
Discard button does.

The browser performs the speech recognition itself, through its own speech-recognition API,
sending microphone audio to its own recognition service, and sends the resulting command or task
text to the backend. An ordinary pause in speech keeps listening on; denied microphone access, no
reachable recognition service, or an unsupported configuration stops it, with the reason shown next
to the toggle.

### Calibration

Producing usable data requires calibration. Hand-tracking calibration, specific to the operator
wearing the gloves, is a pair of files the glove maker's software writes, one for each hand. They
are kept on the capture host under the operator's name, and the capture session runs with the pair
of the operator in use: the operator whose take was last asked for and, when the backend starts,
the operator the station file names. Nothing else changes who that is; a page that says who its
operator is only has that operator's pair looked up and shown. The backend asks CaptureServer
which files it offers and takes an operator's two by name. It restarts the capture session for the
gloves in three cases only, and never under a take: when a take is asked for by an operator whose
pair is not the one loaded (that take is refused while the restart lasts, and the operator presses
Record again), when the pair of the operator in use is found changed, in CaptureServer's list or in
the folder itself, and around a glove calibration. A calibration tool's take that records with no
glove, the headset calibration's, is not such a take: it changes neither the operator in use nor
the pair loaded, and is not refused for an operator who has no pair. Capture is restarted for one
operator at a time: while
capture is away for one operator's pair, or has only just come back with it, another operator's
take changes nothing and is refused. That hold ends by itself after thirty seconds without a
session that runs, so a pair capture cannot start with gives way to the next operator's. The
operator refused first meanwhile is served first afterwards; one name is remembered, and a wait
among several operators has no fixed bound. Files in the folder are told changed by their bytes,
not by their times. A capture session the backend asked for in this way is asked
for again when it does not come up or does not last, at waits that grow to a few seconds; the
first capture attempt of a backend run is not. An answer CaptureServer could not give is never
read as an operator having no pair: what is loaded is kept, and CaptureServer is asked again. A
viewer who does not hold the control token is told whether each glove has a file loaded, never a
file's name, which is its operator's. The page's Glove calibration tool makes
the pair by driving CaptureServer's guided calibration. CaptureServer runs a calibration or a
capture session, never both, so the backend gives the capture session up for the calibration and
brings it back whatever becomes of it. While the backend keeps capture away in either way, every
page gives the one sentence that says so: the capture status, the reason beside Record, and the
checklist, whose single capture item stands for every device and camera, so a tracking device the
station requires is not said to be missing meanwhile. The live check of the head-camera calibration
does not run across such a moment. A session uses the pair the capture session was started
with and keeps a copy of it; the copy stays with the session when a take of it is discarded, goes
whole into the folder a take is set apart in, and is no part of a label correction. This is a
separate thing from the controller-to-glove wrist offsets below.

Not yet verified on hardware: no glove calibration was made or loaded with real gloves. Choosing the
pair, restarting the capture session for it and the guided calibration were run against
CaptureServer's mock acquisition and a scripted stand-in for the glove maker's calibration program.
Whether a calibration completes with real gloves, whether the glove plugin loads the files it is
given, how long a restart keeps capture away on a real station, whether the headset joins the next
capture session by itself, whether capture comes back on hardware that does not come up again
at once (it is asked for again, which was only ever produced with the mock's faults), and whether
the times the backend waits suit a real station's restart are not known; the list is in
[`CALIBRATION_TOOLS.md`](CALIBRATION_TOOLS.md#not-yet-verified-on-hardware).

The station's calibration files — the head camera's intrinsics and extrinsics, each wrist camera's
intrinsics, and the controller-to-glove wrist offsets — are made from the recording page, by the
calibration tools under Settings, Devices. Each tool records a take of its own through the recorder,
solves from it, and installs the result into the station's calibration directory. Such a take is
exempt from the automatic check of capture quality, which a board waved at one camera or hands held
still would fail; its storage integrity is checked like any take's.
`recording/tools/calibrate_station.py camera --install` runs the same camera solve on a recorded
take without the backend; the wrist offsets are made on the page only. The backend copies whichever
of those files exist into each session as it opens, so a take can be related back to the calibration
active when it was recorded; an install from the page ends the open batch, so that the next take's
session holds the new files.

The recorder applies none of them to the data it stores. One of them is applied before the video
reaches it: a camera's lens calibration drives the correction of that camera's video into the
picture of an ideal pinhole camera (rectification), when the operator has chosen one. The choice is
made and saved from the page's Rectification tool; the launcher that starts the capture stack plans
it and hands the camera bridge a remap table, and the bridge corrects every frame before publishing
it. The video is then shown and recorded corrected, and each session records what was done in
`rectification.json`, beside the corrected camera and the lens it was corrected from. The geometry
of the corrected picture is stated by the operator, never searched for, and a plan that cannot be
built stops the start: there is no fallback to uncorrected video, because raw video can always be
corrected later and a wrongly corrected video cannot be undone. A camera whose video is being
corrected cannot have its lens calibrated from that video. See
[`CALIBRATION_TOOLS.md`](CALIBRATION_TOOLS.md), whose Limits say what of this has been run.

### WebSocket connection

One WebSocket connection carries everything the recording page needs apart from the camera images
themselves: a status snapshot on connect and on every meaningful change, a steady heartbeat so a
tab can tell a healthy-but-quiet connection from a stalled one, sampled tracking data while a
session is live, and a reply to every command the page sends. Each reply identifies the command it
answers. The page's own commands — set the task, start or stop an episode, discard a take, rotate
to a new batch — travel back over that same connection.

Every connected browser tab shares the one backend-owned session, so a second viewer sees the same
live state a first viewer does, including a command sent from a different tab; this is what lets
one operator record from one tab while a second tab, open on another screen, simply watches. Each
sample on the connection carries its own capture and receive time, so a viewer can tell a fresh
reading from one that has gone stale; a camera or tracking source that stops updating is shown as
stale rather than left on its last good value.

### Viser interface

An optional embedded 3D view renders the tracked head, both controllers, and each hand's tracked
skeleton when present, from the same pose data the WebSocket already carries. It gives an operator
a second, spatial way to confirm tracking looks right before or during a take — a controller
drifting out of its expected position, or a hand losing tracking mid-reach, is often easier to
notice as a moving 3D figure than as a column of changing numbers. The view renders the
WebSocket's own tracking state directly, marking a hand absent or invalid exactly as the
connection reports it. A deployment turns the view on or off independently of live preview, the
WebSocket connection, and recording. The view opens with a fixed camera position and look-at point
chosen to frame the operator's space.

### MJPEG image streaming

Camera preview travels a separate path from the WebSocket: tracking updates many times a second
and needs to arrive promptly, while a camera image is comparatively large, so keeping the two
channels separate keeps a burst of image data from delaying the tracking data an operator relies
on in the moment. The supported OAK-D color cameras encode images on-device, and CaptureServer
forwards those encoded bytes to the backend unchanged; the backend streams the current image for
each camera to the browser as a continuous sequence. Camera preview publishes the latest JPEG per
stream, so a slow viewer sees the most current image without falling behind. Recording draws from
a separate bounded queue, keeping the two paths' load independent. Capture or recording failures
are reported in session status. The backend records the received images preserving their received
geometry — with no cropping, rotation, or rectification of its own — and
encodes the recorded video as its own MP4 step, separate from the camera's own on-device JPEG
encoding. For these cameras the received geometry is the camera's own framing. A camera that
reaches the station through the camera bridge is received, and so recorded, as the bridge publishes
it: corrected when a rectification was applied to its stream (see [Calibration](#calibration)).

### CaptureServer

CaptureServer exposes one request-driven capture interface for both mocked data and a real
tracking session with real cameras: a client selects the sources and cameras it wants, and
CaptureServer satisfies that exact request. A station requests a different camera set, or a
development environment runs entirely without hardware, through that same interface.

A capture attempt reports its own startup progress and becomes ready once the underlying tracking
session is actually producing samples, letting a client follow a slow connection to completion.
That readiness reflects the capture session itself; the backend separately and continuously checks
whether each required source is currently producing a fresh sample before starting a new episode.

A capture session stays open between takes: starting or stopping an episode reuses the same
hardware connection, so multiple episodes are recorded, kept, or discarded within one continuous
session. The backend ends a capture session and starts another only for the gloves, and never
under a take: when a take is asked for by an operator whose glove calibration files are not the
ones loaded, when the files of the operator in use are found changed, and around a glove
calibration; a session it asked for in this way is asked for again when it ends by itself (see
[Calibration](#calibration)). The interface description — what tracking and cameras were
requested, and what format each stream delivers — stays fixed for the session's duration, so a client decodes every sample
against one known shape. Ending a session reports stream counters and the session outcome for each
requested stream, giving the client a definite account of how the session ended.

### Backend recording responsibilities

The backend is the one place that turns raw capture data into a recorded session. It holds one
active recording context at a time, shared by every connected browser tab rather than
reconstructed per tab. The recording session stays in the backend when a browser disconnects;
reconnecting tabs receive its current state. Rotating to a new batch ends the current batch; the
next take starts a new recording session, independent of the underlying capture connection, which
keeps running under it. The backend writes accepted samples to local storage, runs
the automatic check once a take stops, and reports the outcome — kept, flagged, quarantined or
rejected — back to every connected viewer, with the specific reason behind any failure. It also
lists the takes waiting to be recovered or discarded, of the open session and of earlier ones, and
carries out those two commands; removing a take's media stays in the recording service.

### Recordings browser (PoC demo, not part of the final design)

A separate, optional browser page lists and downloads the files a station has already recorded,
reading directly from the recording output root. It is off by default. Enabled, its listing and
every file need the control token, which the page exchanges once for a same-site cookie, and a
request a browser marks as coming from another site is refused. It is independent of
the recording page: it never reconnects to CaptureServer and never affects a live session.

### Not yet verified on hardware

What this document says of the following has been exercised against the mock capture server, scripted stand-ins
and synthetic data only:

- A station requiring its tracking devices: which path and type a real headset, controller and glove report under,
  how quickly each leaves the connected state when it is switched off or loses tracking, and the degraded and
  switched-off states, which the mock never reports: which of them still deliver data was read from the capture
  session's own code, not seen from a device.
- The live check's verdict: the camera offset and lag it finds were seen on rendered scenes only, and the noise
  of a real headset's tracking, which decides how soon the views pin them, is unmeasured.
- A LiveKit camera passing only while its frames are seen in the preview: no LiveKit server or camera sender was
  run.
- The corrections and the rules that hold them: run on sessions a real recording service wrote with one numeric
  source, never on a session with recorded video, and never with two backends on one output.

## 4. Assumptions and scope

This design serves a single operator working at one station at a time. The browser, backend, and
CaptureServer run close together, on the same machine or across one local network, with latency
suited to that setting. The backend's recording output and the calibration assets a session needs
are reachable from the backend's own host; a cross-host timestamp comparison relies on whatever
clock relationship the deployment itself establishes between hosts.

Recorded data is written to the station's own local storage, which a deployment manages like any
other local output — moving it and backing it up are the deployment's own responsibility. Uploading
is the one exception: a station that has been given a destination and an access key uploads its
finished batches to an S3-compatible remote storage from the page's Upload tab, reading the
recordings and changing nothing of them. Where they go and the key belong to the station and are
kept outside every source tree; see [`UPLOAD.md`](UPLOAD.md).
Camera and tracking timestamps mark each source's own host-sampling moment at host-sampling
resolution, giving each sample's own timing as captured rather than a hardware exposure time or a
frame-exact synchronization across sensors.

A station's calibration — camera latency, head camera intrinsics/extrinsics, each wrist camera's
intrinsics, the controller-to-glove wrist offsets, and glove calibration — is current and correctly
applied when a session starts; station setup owns producing and verifying it, with the calibration
tools for the camera files, the wrist offsets and each operator's glove calibration. Recorded video
holds each camera's picture as the recorder received it. For a camera the capture stack corrected,
that is the corrected picture, at the size the operator chose, and the session's intrinsics file for
that camera, like its `rectification.json`, gives the camera matrix that describes it. For every
other camera a downstream consumer applies whatever geometric correction it needs using the recorded
calibration assets.

Viewing a station's live state requires network access to the backend. Issuing a recording command
additionally requires an operator name and a control token issued for that backend run, and the
WebSocket connection itself admits only a recognized origin — attribution and basic access control
sized for a trusted, single-operator, single-station deployment. Each station's deployment is
independent; coordinating or comparing data across stations is a downstream consumer's
responsibility.
