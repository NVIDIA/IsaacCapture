<!--
SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

SPDX-License-Identifier: Apache-2.0
-->

# LiveKit camera preview and recording

Camera video can reach the PC through a LiveKit room instead of through CaptureServer. CaptureServer only
says where the video is; the browser (preview) and the backend (recording) each join the room themselves.
The publisher is the Orin's sender, or `tools/livekit_orin_emulator.py` when no Orin is available.

Recording LiveKit video and running the emulator need the optional `livekit` package: `uv sync --extra livekit`
(included in `--extra dev`). Without it the backend still starts and the browser preview works, but the Record
button is blocked for LiveKit streams with a message naming the extra.

Run every command from `examples/egocap`.

## 1. Describe the streams

Write a YAML file naming the room, the publisher's identity and one entry per published track. The field
reference is in [`capture_server/README.md`](capture_server/README.md#the---livekit-streams-file).

```yaml
livekit:
  url: wss://LIVEKIT_HOST
  room: sensing-preview
  publisher: orin-sensing
  timestamp_basis: monotonic_us
  streams:
    - {name: Head left, track: sensing-left, width: 1280, height: 720, fps: 30}
```

- `track` must equal the name the publisher gives the track (the emulator's `livekit=NAME`).
- `publisher` must equal the identity in the publisher's join token.
- `timestamp_basis` (default `monotonic_us`) must equal what the publisher stamps; the values are listed in the
  [streams file reference](capture_server/README.md#the---livekit-streams-file). Preview works with any of them.
  Recording needs a monotonic basis, `monotonic_us` or `capture_monotonic_us`, and `width`, `height` and `fps`;
  recording is refused while any offered stream lacks them.
- Automatic time alignment of a kept episode needs the stream's time to be the sensor's capture event, so use
  `capture_monotonic_us`. With `monotonic_us`, which is when the frame was ready, the take is recorded but not
  aligned.
- `width` and `height` are the size the publisher publishes, which is the size recorded. The backend records a
  LiveKit stream as it is published and applies no correction of its own (see "Corrected video" below).

Start CaptureServer with the file (add `--mock` for synthetic tracking):

```bash
uv run capture-server --mock --livekit-streams livekit.yaml
```

## 2. Create the publisher's join token

The publisher joins with a token for the room and identity from the file, with publish permission. With the
LiveKit CLI (`lk`), using the key pair of the LiveKit server:

```bash
lk token create --api-key "$LIVEKIT_API_KEY" --api-secret "$LIVEKIT_API_SECRET" \
  --join --room sensing-preview --identity orin-sensing --valid-for 24h > orin-token.txt
```

The CLI flags are not exercised by this repository's tests; check `lk token create --help` for your version.
The token file holds only the token. Keep it private.

## 3. Run the emulator (no Orin)

`tools/livekit_orin_emulator.py` joins the room and publishes one test-pattern track per `--add-stream`.

```bash
uv run python tools/livekit_orin_emulator.py \
  --livekit-url wss://LIVEKIT_HOST \
  --livekit-token-file orin-token.txt \
  --add-stream sensor=0,livekit=sensing-left \
  --width 1280 --height 720 --fps 30
```

`--add-stream sensor=N,livekit=NAME` is repeatable. `--timestamp-basis` takes `monotonic_us` (default),
`capture_monotonic_us` or `processing_unix_us`; set the same value in the streams file. The Orin's
sender (`--timestamp-basis=` on the sensing app) takes `monotonic_us` (default), `capture_monotonic_us` or
`processing_unix_us`. Both publishers answer the PC's clock-sync requests, which recording relies on. Frames go through a software
encoder, so this checks the PC side and the metadata, not the Jetson encoder.

## 4. Preview and record on the PC

Give the backend the LiveKit server's key pair, then start it as in the root [`README.md`](README.md):

```bash
export LIVEKIT_API_KEY=... LIVEKIT_API_SECRET=...
uv run uvicorn egocap_web.app:app --app-dir backend --port 8000
```

- The browser asks `GET /api/livekit-token` for a viewer token, only for a room the current session
  offers, and shows the stream in the camera grid. The token can subscribe and send data messages (the clock-sync
  exchange needs them) but cannot publish media. The route is unauthenticated, so anyone who can reach the
  backend can send data messages into the room, so the publisher must act only on well-formed
  `isaaccapture.clock-sync` requests. Both publishers do: a packet is answered only if its topic is
  `isaaccapture.clock-sync` and it is exactly a 13-byte request starting with `Q`; everything else is ignored, and a
  reply goes only to the requester. The native sender keeps at most 16 pending requests and drops the oldest when
  more arrive. Neither has a per-second rate limit, and the emulator has no bound on pending replies, so keep the
  LiveKit room and the backend on a trusted network. Without the key pair the backend answers 503 and the page
  reports the preview as unavailable.
- Recording joins the room with its own viewer-capability token signed with the same key pair. It starts only
  when every offered stream is recordable (see step 1) and stops with a reason if a frame cannot be recorded
  honestly. The backend must run on the machine whose clock CaptureServer reports: recording is refused unless
  CaptureServer's URL is a loopback address.
- Recording maps the publisher's monotonic timestamps onto the PC's clock by sending the publisher clock-sync
  requests (data messages on topic `isaaccapture.clock-sync`) and reading its replies. The publisher must stay
  in the room and answer them; without replies the mapping goes stale.

## Checked before a take

The backend is in the room only while a take records or a live check of the head calibration runs (see "Joined
for a calibration check" below), so at other times it receives nothing from a LiveKit camera. The page is in the
room all the time, to show the picture. A page that holds the control token and is in
view therefore tells the backend, every two seconds, what its preview receives of each stream
(`POST /api/setup/livekit-preview`), and the station checklist goes by the best report under six seconds old:

| What a page reports | The camera's item | What it says |
| --- | --- | --- |
| frames are arriving | passes | `frames are arriving in the preview` |
| the track is subscribed and no frame has come for three seconds | warns | `no frames in the preview: check the camera and its sender; the recorder checks this camera itself when a take starts` |
| the sender has not published the track | warns | `its sender is not publishing it: start the camera sender; the recorder checks this camera itself when a take starts` |
| the page could not join the room | warns | `the preview cannot join the video room; the recorder checks this camera itself when a take starts` |
| nothing (no page with the token is in view) | warns | `not checked here: keep this page in view with the control token entered; the recorder checks this camera itself when a take starts` |

A stream that cannot be recorded at all still fails, as before. A report never fails the item and never holds a
take, and the page says so: a warning is listed as "Advisory: does not hold recording.", the Devices step reads
"recording is not blocked", and each sentence above names the recorder as what checks next. A report is one browser's
observation, and a browser can fail to receive video the recorder would receive (another network path, a codec
the browser lacks). What refuses a take is the recorder itself, which stands in the room and says in the
recording readiness when a camera's video is not arriving.

## The recorder stands in the room

The backend joins the room as soon as a capture session offers streams it can record, and stays in it between
takes: one more subscriber to every recorded camera for as long as the session runs. A take then begins at the
press. Nothing of the join is waited for at Record: the room, a first frame of every camera checked against its
configured size, and a usable clock mapping were all had before.

- **Readiness.** While the recorder is not in the room, or a camera's video is not arriving, Record is refused
  with the reason the page already shows: `video not ready: joining the video room`, `... reconnecting to the
  video room`, `... <camera>: its sender is not publishing it`, `... <camera>: no frame for N s`, or the clock
  mapping's own sentence. It is never waited for silently.
- **Rejoining.** The room is left and joined again, by itself, when the connection is lost, when the session
  offers other streams, and when the publisher's clock mapping jumped (a jump is remembered for the life of a
  connection and would refuse every later take). A join that fails is tried again after 0.5 s, 1 s, 2 s and
  then every 5 s. A camera whose sender stops publishing is not a reason to rejoin: its track comes back by
  itself. The room is never taken from under a take: a take's own feed ends it, with the reason, and whatever
  was wrong is dealt with once the take is over.
- **Between takes** the SDK goes on decoding every stream, which keeps each on its keyframes so that a take can
  begin with any frame; the recorder re-encodes, so a take need not begin on a keyframe. The decoded frames are
  counted (that is how a silent camera is noticed) and let go: none is copied, queued or kept.
- **A take's video** begins with the first frame captured at or after the press. Its frames are held in the
  take's ingress, with the tracking, while the take's files are opened; the ingress has room for half a second
  of every stream at its own rate, and a start that outlasts it is refused in words with nothing left recording.
- **A take's timing evidence** holds the clock mapping in force when the take began and those adopted since,
  and counts rejected exchanges since then, not since the room was joined.
- **Leaving.** When the session offers no stream to record any more (capture stopped) and at shutdown. Never
  per take.

The page's own reports of what its preview receives are unchanged by the second subscriber: each is one
browser's reception.

## Joined for a calibration check

The calibration tool's *Check the installed calibration* (see
[`CALIBRATION_TOOLS.md`](CALIBRATION_TOOLS.md#checking-the-installed-calibration-live)) needs live pictures of
the head camera on the head poses' clock. When that camera is a LiveKit stream, the backend joins the room for
the length of the check: one more viewer, of that one camera's track, with a viewer's token of its own
(`LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET`, as for recording). It is the recorder's own source
(`LiveKitRecordingSource`) told of one stream, so the join, the first-frame and size check, the clock-sync
exchange and the placing of each frame's time are a take's, and so are the conditions: a monotonic
`timestamp_basis`, `width`, `height` and `fps` in the streams file, a publisher that answers clock-sync requests,
and CaptureServer on the same computer. Nothing is recorded.

The check leaves the room when it is stopped, when no page has asked about it for 20 seconds, when a
take starts (the check ends first; a check is refused while a take records), when its video fails, when the
check has run for ten minutes, and at shutdown. It joins under an identity of its own, beside the recorder
that stands in the room between takes: the two are separate subscribers, and the rule between them is the
one there always was, that a check and a take never run together.

Leaving is guarded. The frame receiver disconnects from the room whatever an earlier step of its leave raised,
and the recorder's source leaves the room whatever stopping its feed raised; both hold for a take as well. What
a check's leave raises is logged and fails neither the take that is starting, the stop from the page nor the
shutdown. A take waits at most two seconds for the check to be out of the room: the two join under identities
of their own, so a leave the room is slow to answer finishes behind the take. A way into the room that fails is
said to the operator in one fixed sentence per stage; what the video library or the video server answered goes
to the backend's log only, since a server's error body can hold anything.

## Corrected video

A LiveKit stream is recorded as it is published. When the publisher is the camera bridge started by
`tools/start_system.py`, the published picture is corrected (rectified) whenever the station's rectification plan
is switched on for that camera: the launcher gives the bridge a remap table, declares the corrected size in the
streams file, and tells the backend what it applied through `EGOCAP_STREAMS_STATE`. The launcher bridges every
stream of its sender profile, up to the head camera and the two wrist cameras: the streams file it writes then
lists each camera under its own track (`sensing-head`, `sensing-wrist-left`, `sensing-wrist-right`) at the size
that camera is published at, all in one room under one publisher and at one frame rate, and each camera is
corrected, or not, by itself. The backend then adds
`rectification.json`, the corrected camera and the lens it was corrected from to every session, and its
calibration tools refuse to calibrate a lens from that video. See
[`CALIBRATION_TOOLS.md`](CALIBRATION_TOOLS.md#rectification).

The backend holds no picture of a LiveKit camera outside a take and a calibration check: the page shows the
stream itself. While a calibration take records, the calibration tools' live guide looks at the frames the recorder is fed for the take,
so such a camera is guided from the take's first frame on (see
[`CALIBRATION_TOOLS.md`](CALIBRATION_TOOLS.md#live-guidance)).

A backend started by hand, as in step 4, is told nothing about the streams and takes every one for uncorrected: its
sessions carry no `rectification.json`. Publish corrected video to it only when that is understood; recording
corrected video is what the launcher is for.

## Not yet verified on hardware

- **Three cameras through the launcher have been run on an Orin once, in one way.** On one station, through the
  Argus backend, at one frame rate, published as received (not corrected), from the launcher to the page.
  Everything else of the three-stream start was run against stand-ins for the programs it starts, and both example
  profiles hold a placeholder for every station value. Not yet run on hardware: three cameras corrected live, each
  with its own camera's calibration; the SIPL backend with three cameras; a recording of three cameras, and with
  it that their takes are time-aligned; and what happens when one camera drops. A station still checks for itself
  which stream is which camera, what its GPU carries with three decode, remap and encode pipelines, and what its
  link between the Orin and the PC carries. [`CAMERA_SETTINGS.md`](CAMERA_SETTINGS.md#not-yet-verified-on-hardware) says how
  to check each.
  With three cameras the checklist has an item for each camera the station's roles name, the page reports what
  its preview receives of each, and a take is given up when any one of the three sends no frame within ten
  seconds; none of that was seen with three real streams.
- The page's reports have been exercised against a scripted room and a scripted video element, and the checklist
  against scripted reports. No LiveKit server, camera sender or emulator was run by this work, so a pass has not
  been seen for a real stream.
- How long a browser takes to present the first frame of a real stream, against the three seconds after which a
  subscribed track is called silent.
- Whether a browser tab that is in view but covered by another window keeps presenting frames; a tab the browser
  reports hidden sends no report.
- The recorder standing in the room was exercised against the suite's stand-in for the frame receiver only,
  over hundreds of takes and tens of room drops, never against a real room. Not measured: what three streams
  decoded all day cost the PC in processor and memory between takes; whether the real library reports a lost
  room, a returned track and a clock jump the way the stand-in does; how long a rejoin takes (the backend logs
  it: `getting the take's video ready took ... (joining the room ..., first frame of every camera ..., clock
  mapping ...)`, once per join and no longer per take); and how long a real station takes to open a take's
  files, against the half second of frames the take can hold.
- The room join for a calibration check was run against the recorder's test stand-in for the frame receiver only,
  never against a real room or publisher. Whether a second viewer from the backend beside the operator's page
  changes what the page receives, and how a LiveKit picture's mapped time and a tracking sample's time lie
  relative to one another on a real station, are unmeasured.
- Whether the real LiveKit library's leave returns promptly and never raises is not known: every way out of the
  room depends on it, the stand-in's leave is instant and silent, and the guards around it (a `finally` in the
  receiver and in the source, a limit of 1.5 seconds on the check's leave) were exercised with injected faults
  and a stand-in that stalls, not with a real room.
