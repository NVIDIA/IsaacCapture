<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Remote Teleop Session: design

## 1. Goal and non-goals

`TeleopSession` is the Isaac Capture Python class that a robot app uses to read devices: each `step()` reads them once
and runs the app's retargeting pipeline, which turns device data into robot commands. In live mode (`SessionMode.LIVE`)
it reads them through a local OpenXR runtime (a program implementing OpenXR, the standard VR/AR device API).

Remote mode (`SessionMode.REMOTE`) lets the robot app run on a different machine from the one the headset connects to
through NVIDIA CloudXR (an OpenXR runtime streaming to headsets). A Teleop Session Server there reads the devices and
streams their data to the robot app, which keeps its loop; only its configuration changes. User documentation:
`docs/source/teleop/teleop_session.rst`.

Robot state travels the other way on the same link. A robot app that names a robot description hands the readings
of its robot (joint positions, a gripper, status readings, faults, any other data series the description declares) to
its `TeleopSession` as numbers; the library encodes them and sends them up the link. On the server machine a
`RobotStateStore`, hosted by the Teleop Session Server, keeps the newest record of each series, and a reader such as an
agent's harness imports `isaaccapture.robot_state` and asks for them by name. Robot state is sent only when both ends
agree to it while the link is set up; a robot app without a description, and a robot app or a Teleop Session Server
built without robot state, exchange the same link messages as without it. User documentation:
`docs/source/teleop/robot_state.rst`.

A robot app in a local session (`SessionMode.LIVE` or `SessionMode.REPLAY`) has no link. It keeps the
`RobotStateStore` and serves the readers itself, on its own machine; its publish calls and the reader's calls are the
ones of a remote session, so one robot app and one reader are written once for both (section 5, "Robot state").

One robot's state is served per machine: a robot that would be the second one at the place where readers get robot
state is refused when it starts (section 5, "One robot per reader socket path").

Non-goals: video or audio from the robot; changing how the robot is commanded; serving several robot apps at once.
Robot state adds none of these to the library: an agent's commands and their answers, who controls the robot, stop and
the handover between an agent and a person stay in the application. Camera frames are not robot state either: the
library's `isaaccapture.camera` reads the camera frames of its camera plugins on one machine
(`src/core/camera/README.md`), and its media bridge plugins bring the cameras of another machine to it
(`src/plugins/media_bridge/README.md`).

## 2. Terms

| Term | Meaning |
|---|---|
| robot app, robot machine | The program that runs `TeleopSession` and commands the robot; its machine. |
| server machine | The Linux machine the headset connects to; it runs the CloudXR runtime and the Teleop Session Server. |
| tracker, replay impl | An object reading one kind of device data, e.g. head poses; its replay implementation, which decodes records of MCAP (Isaac Capture's recording format) instead of reading OpenXR. |
| Teleop Session Server | One process on the server machine that serves one robot app at a time. At its start it attaches to or starts the CloudXR runtime, except with `--no-launch-cloudxr-runtime` and `--no-headset`; a runtime it starts keeps running after it exits. Once a headset has connected, it opens one OpenXR session (connection to the runtime); the robot app's trackers read through it. While CloudXR or the OpenXR session is missing it keeps running, serves robot apps without headset data and opens a new OpenXR session by itself (section 7). With `--no-headset` it uses neither CloudXR nor OpenXR. The test-only `--placeholder-openxr` opens no OpenXR session. |
| headset side | CloudXR, the OpenXR session and the robot app's trackers, taken together. Tear-down: stopping the trackers, then closing the OpenXR session. Bring-back: opening a new OpenXR session and starting the trackers on it. |
| supervisor | A program that starts the Teleop Session Server or CloudXR again when it exits, such as a systemd service or a shell script. The server needs none to outlive a failure of the headset side (section 7). |
| plugin | A program that reads a device, such as gloves, and pushes its data into the OpenXR runtime. Operators start plugins on the server machine, by hand or with a script; the robot app cannot request them. |
| link | The connection between a robot app and the Teleop Session Server. |
| sample, sample stream | One tracker reading, e.g. a head pose; samples as MCAP records sent over the link, not to a file. |
| topic | A named series of records, `<tracker name>/<channel>`; a hand tracker has channels `left_hand` and `right_hand`. In remote mode a tracker's name is its position in HELLO, e.g. `0/left_hand`. |
| setup | The records that declare a topic and its schema (the layout of its records). |
| link message; HELLO, HELLO_ACK, STATUS, READY, ERROR, SETUP, SAMPLES | A unit on the link: a 24-byte link message header (magic, version, type, channel, sequence number, payload size, send time), then a payload. HELLO: the robot app's request; HELLO_ACK: its acceptance; STATUS: progress and health; READY: the headset has been tracked for about a second (SAMPLES flow from the first tick, before it); ERROR: a refusal or failure, which closes the link; SETUP: setup records; SAMPLES: one tick's samples; PING, PONG, HEARTBEAT: liveness and clock (section 6). |
| tick; tick time, rate, age; stale | One `RemoteSessionHost.tick()` for the robot app the server serves: one `DeviceIOSession.update()`, reading each of its trackers once, then one SAMPLES link message. Tick time: the server machine's monotonic clock at its start; rate: ticks per second; age: now minus the newest SAMPLES' tick time, on the robot machine's clock; stale: age above the limit. |
| robot state | Readings of the robot, sent from the robot app to its readers: joint positions (with velocities and efforts where the robot has them), a gripper's opening, status readings, faults, and any other series the robot declares. |
| data series (series), record | A named sequence of small records over time, e.g. the series `arm`: one record of joint positions per reading, some tens a second. It is not video. In code a series is a sample stream and its name a topic; a robot-state topic is the series name itself, e.g. `arm`. |
| shape | The layout of a series' records. Standard shapes: `joints` (the existing `JointStateOutputRecord`; a gripper is one more named joint), `status` (`RobotStatusRecord`: named readings and faults) and `description`. Any other shape is one the robot defines in its description; its records are JSON objects. |
| robot description | What a robot is: its series, the joints of each joints series with name, kind and limits, and its grippers. An integrator writes it once as a TOML file; it travels as the one record of the reserved series `robot_description`. |
| reader | A program on the host's machine that imports `isaaccapture.robot_state` to read robot state, e.g. an agent's harness. |
| host | The program that keeps the `RobotStateStore` and serves the reader socket: the Teleop Session Server in remote mode, the robot app itself in a local session (`RobotStateHost`). A design word; the user page says "the program that serves robot state". |
| reader socket, taken path | Reader socket: the Unix socket on which a host hands snapshots of its store to reader programs; its default path is one per user per machine. A path is taken while another live program serves it. |
| sender | The object a publish call hands its record bytes to: the `RemoteSession` in remote mode, the `RobotStateHost` in a local session. |
| local session | A `TeleopSession` in `SessionMode.LIVE` or `SessionMode.REPLAY`: no Teleop Session Server and no link. |
| robot session | The time one robot app that sends robot state is connected to the Teleop Session Server, or is in a local session. A new one empties the store. |
| entry, early entry | Entry: `TeleopSession.__enter__`. Early entry: a remote entry that returns once the server has answered HELLO, without waiting for READY (`TeleopSessionConfig.wait_for_headset=False`). |
| no-data step | A `step()` in which every tracker reports no data. After an early entry every step is one until the server ticks. |
| ROBOT_STATE_SETUP, ROBOT_STATE_SAMPLES, ROBOT_STATE_RECORDS | The link messages of robot state, all from the robot app to the server (section 6). ROBOT_STATE_SETUP declares the series; ROBOT_STATE_SAMPLES carries records of series of which only the newest record matters; ROBOT_STATE_RECORDS carries records that must all arrive, in order (the description). |
| reading time, reading age, fresh | Reading time: the robot machine's monotonic clock when the robot app took the reading. Reading age: now minus the reading time, both on the server machine's clock. A record is fresh while its age is at most its series' `stale_after_s` (0: it never goes stale). These belong to robot state; tick time and tick age belong to SAMPLES. |

## 3. How a robot app uses it

On the server machine, run `python -m isaaccapture.teleop_session_server`; in the robot app:

```python
from isaaccapture.teleop_session_manager import SessionMode, TeleopSession, TeleopSessionConfig

config = TeleopSessionConfig(
    app_name="my_robot",
    pipeline=pipeline,                        # unchanged
    mode=SessionMode.REMOTE,
    remote_endpoint="server-machine:47600",
)
with TeleopSession(config) as session:
    while running:
        send_to_robot(session.step())         # step() never waits for the network
```

The endpoint (`remote_endpoint`) is `host[:port]`, `tcp://host[:port]` or `ws://host[:port][/path]` (default ports: TCP
47600, WebSocket 47601). Entering the `TeleopSession` connects, sends HELLO and returns at READY: the headset has
been tracked (`openxr/headset` CONNECTED) for about a second; tracked means awake, not necessarily worn. It must get
there within `remote_connect_timeout_s` (60 s; `None`: no limit). `plugins` must be empty in remote mode
(`ValueError`): plugins run on the server machine, started by hand or with a script.

With `wait_for_headset=False` the entry is an early entry: it returns at HELLO_ACK, and `remote_connect_timeout_s`
bounds connecting, the retries and HELLO_ACK only. Until the server ticks every `step()` is a no-data step; when a
headset is tracked the same session gets its data, nothing restarts, and `step()` logs the `is ready` line once. The
field is an explicit opt-in (section 12). A robot app that also names a robot description publishes from the moment
entry returns, with nobody in the headset:

```python
endpoint = settings.get("server")            # "server-machine:47600", or None for a local session
config = TeleopSessionConfig(
    app_name="my_robot", pipeline=pipeline,
    mode=SessionMode.REMOTE if endpoint else SessionMode.LIVE, remote_endpoint=endpoint,
    robot_description="six_joint_arm.toml", wait_for_headset=False)
with TeleopSession(config) as session:
    while running:
        command = session.step()             # tracker outputs are absent until a headset is tracked
        session.publish_robot_state("arm", read_joints(), time_ns=read_time_ns)

robot = RobotState.connect(robot="rebot_b601")   # on the host's machine
arm = robot.joints("arm") if robot.connected else None     # None also while there is no fresh reading
```

The pair `mode` and `remote_endpoint` is the one place where the robot app names its mode: `SessionMode.REMOTE`
requires an endpoint and the other modes refuse one.

`step()` uses the newest samples (the server ticks at `remote_tick_rate_hz`, 90 Hz) and reports their tick age in
`last_step_info.remote_tick_age_s` (`None` when the step got no fresh samples). Above `remote_max_tick_age_s` (0.25 s)
they are stale: trackers report no data until fresh ones arrive.

Both machines run Linux; the robot machine needs no CloudXR or OpenXR runtime. Remote mode carries head, hand,
controller and full-body trackers, and plugin trackers that read a `collection_id` (the name under which a plugin pushes
data into the OpenXR runtime). It raises `ValueError` for trackers with metadata (e.g. `TactileTracker`), whose metadata
the replay impl reads before any sample arrives, and, on entry, for any other tracker type. It leaves out
`PluginDeviceStatusTracker` and a tracker only a sink uses, without an error. It refuses keyboard, message-channel
(two-way headset messages) and tactile (`TactileSource`) inputs and the options that need local OpenXR or recording.
Sinks (pipeline outputs toward a device, such as haptics) run, but their data is dropped.

## 4. Components

```
 robot machine                          server machine (Linux)
 robot app                              Teleop Session Server (one process)
   TeleopSession (remote mode)            listeners: one robot app at a time
     RemoteSession                          │
     RemoteSessionClient ◄════ link ════► RemoteSessionHost: the robot app's trackers
                                            │ read through the server's OpenXR session
                                            ▼
                                          CloudXR runtime ◄══ headset; plugins (started by the operator)
```

- `src/core/remote_link/`: wire format, TCP and WebSocket transports, `Link` (one end of a link), and the clock offset
  (the estimated difference between the machines' monotonic clocks). Its sockets are `core::TcpSocket` of
  `src/core/transport/tcp`, so it is built where that library is: on Linux.
- `src/core/mcap/cpp/inc/mcap/sample_stream.hpp`, `tracker_channels.hpp`: `TrackerSampleStreamWriter`,
  `TrackerSampleStreamReader`, and `TrackerSampleSource`, which feeds a replay impl from a file or a sample stream.
- `src/core/deviceio_session/` (`cpp/inc/deviceio_session/remote_session*.hpp`, `python/session_bindings.cpp`,
  `py_utils/inc/deviceio_py_utils/session.hpp`): `RemoteSession` (like `DeviceIOSession`, the C++ session that updates
  every tracker once per `update()`, but over replay impls), `RemoteSessionClient`, `RemoteSessionHost` (the robot
  app's and the server's link ends). Python's `RemoteSession` holds the C++ `RemoteSession` and its
  `RemoteSessionClient`; the server uses the `RemoteSessionListener` and `RemoteConnection` bindings. The two link
  ends and the remote bindings are built where the remote link is; elsewhere the Python names of the remote classes
  are `None`.
- `src/python/isaaccapture/teleop_session_manager/` (`teleop_session.py`, `_remote.py`): remote mode.
- `src/python/isaaccapture/teleop_session_server/`: `__main__.py` (the server's loop: CloudXR, listeners, the OpenXR
  session, one robot app at a time), `_session.py` (HELLO and one robot app's connection), `_cloudxr.py` (CloudXR:
  started or attached to once, then only checked), `_common.py` (default ports, the busy and shutting-down texts,
  the retry delays, logging setup).

Python orchestrates and C++ carries the data; C++ threads never call into Python.

Robot state adds one path in the other direction, from the robot app to a reader:

```
 robot machine                                 server machine (Linux)
 robot app                                     Teleop Session Server (one process)
   TeleopSession.publish_robot_state()           RemoteSessionHost
     robot_state.records    numbers to a record    │ payloads of the robot-state link messages
     RobotStatePublisher    record to MCAP bytes   ▼
     RemoteSessionClient ═════ link ═══════════► RobotStateStore ◄── RobotState.from_store(): a reader in the server
                                                   │ snapshots
                                                   ▼
                                                 RobotStateLocalService ══ private local socket ══► reader program
                                                                                                    RobotState.connect()
```

- `src/core/schema/fbs/robot_description.fbs`, `robot_status.fbs`: the description and status records. Joints use the
  existing `joint_state.fbs`.
- `src/core/robot_state_publisher/`: `RobotStatePublisher`, the robot end. It turns declared series into MCAP Schema and
  Channel records and each record into an MCAP Message record, and builds and merges the payloads of the robot-state
  link messages.
- `src/core/robot_state_store/`: `RobotStateStore`, the server end. Per series it keeps the declaration, the newest
  record, its times and the clock sample that came with it, and it exports and imports snapshots. Its Python binding is
  `isaaccapture.robot_state._robot_state`.
- `src/core/remote_link/`: the three link message types. `src/core/deviceio_session/`: `RemoteSessionClient` sends
  them (`set_robot_state`, `start_robot_state`, `publish_robot_record`); `RemoteSessionHost` hands their payloads to
  the store attached with `attach_robot_state`.
- `src/python/isaaccapture/robot_state/`: `description.py` (the description file), `records.py` (numbers to record
  bytes and back), `reader.py` (`RobotState`, what a reader calls), `_local.py` (`RobotStateLocalService` and the
  connection between a reader program and the host), `_host.py` (`RobotStateHost`, the host inside a robot app in a
  local session; private, not exported).
- `src/python/isaaccapture/teleop_session_manager/`: `TeleopSessionConfig.robot_description` and `wait_for_headset`,
  `TeleopSession.publish_robot_state`, `publish_robot_record` and `robot_state_active`.
  `src/python/isaaccapture/teleop_session_server/`: the server owns the store and the `RobotStateLocalService`.

The two C++ modules carry bytes: they include no schema header and call no MCAP library, and read and write the three
MCAP record kinds themselves, so neither links `deviceio_session`, which holds the one MCAP implementation file. Typed
code (joints, status, description) is Python on top of the schema bindings.

## 5. Data path

```
 Teleop Session Server (server machine)               robot app (robot machine)
 trackers ─► DeviceIOSession.update()                 TeleopSession.step() ─► RemoteSession.update()
                  │ records into                                                    │ updates
                  ▼                                                                 ▼
          TrackerSampleStreamWriter                TrackerSampleStreamReader ─► replay impls ─► pipeline
                  │                                            ▲
                  ▼                                            │
          RemoteSessionHost.tick() ══ SETUP, SAMPLES ══► RemoteSessionClient
```

**Robot app, on entry.** For each tracker of the pipeline's sources (its inputs) and of `TeleopSessionConfig.trackers`,
`RemoteSession.create` builds a replay impl reading one shared `TrackerSampleStreamReader`. HELLO carries the topics the
impls read and a descriptor per tracker: type, constructor parameters (e.g. a `collection_id`) and vendor (the backend
that supplies the data).

**Teleop Session Server.** It builds the trackers from HELLO, and `RemoteSessionHost` runs a `DeviceIOSession` over
them on the server's OpenXR session, recording the requested topics into a `TrackerSampleStreamWriter`. It ticks at
the robot app's tick rate; each tick sends setup for new topics before its SAMPLES, even an empty one, so the data does
not turn stale. A plugin tracker, and a full-body tracker from the j-mex, Noitom or Xsens vendor, records only new
samples, and the head, hand and controller trackers and the PICO full-body tracker record nothing while the OpenXR
session is stopped, as it can be while the headset sleeps. A local reader sees no data in both cases, so when such a
tracker's output goes away the host adds a record without data to that tick, one for each side of the hands and
controllers. It watches every full-body tracker this way, whatever its vendor.

**Robot app, per `step()`.** The `TrackerSampleStreamReader` keeps each topic's newest record. `RemoteSession.update()`
first raises the server's ERROR or a lost link, then takes a snapshot of those records, empty when they are stale; each
replay impl reads its topics from it through a `TrackerSampleSource`. A topic's first read after its setup arrives
checks its schema (entering reads once, right after READY): an incompatible one raises; one that only gained fields is
accepted.

**Time.** Only the tick time is converted to the robot machine's clock, through the clock offset, and only for the
tick age. Each record holds a sample's payload and timestamps; replay impls hand out only the payload, so
the robot app never sees samples' timestamps, and a device time inside a payload stays on the server machine's clock.

### Robot state

```
 robot app (robot machine)                               Teleop Session Server (server machine)
 publish_robot_state("arm", numbers)
        │ checks them against the description
        ▼
 records.encode_reading ─► RobotStatePublisher
                                  │
                                  ▼
                           RemoteSessionClient ══ ROBOT_STATE_SETUP, ══► RemoteSessionHost ─► RobotStateStore
                                                  ROBOT_STATE_SAMPLES,                              │
                                                  ROBOT_STATE_RECORDS                               ▼
                                                                                   RobotState (reader): joints("arm")

 robot app in a local session (one machine)
 publish_robot_state("arm", numbers)
        │ checks them against the description
        ▼
 records.encode_reading ─► RobotStateHost ─► RobotStateStore ─► RobotStateLocalService ══► RobotState (reader)
```

**The description file.** `TeleopSessionConfig.robot_description` names a TOML file (or holds a loaded
`RobotDescription`). It lists the robot's series; for a joints series each joint with name, kind (`revolute`,
`prismatic`, `continuous`, `gripper`) and limits; the readings of a status series; the fields of any shape the robot
defines; and its grippers. `isaaccapture.robot_state.description` reads it with `tomllib` and refuses every key it does
not know, with the file's path and the reason (`RobotDescriptionError`). A six-joint arm and a two-arm robot differ only
in their files; neither needs library code.

| Shape | Record | Schema sent in ROBOT_STATE_SETUP | Delivery |
|---|---|---|---|
| `description` (series `robot_description`) | `core.RobotDescriptionRecord` | its FlatBuffers binary schema | every record, in order |
| `joints` | `core.JointStateOutputRecord`, one entry per joint in file order | its FlatBuffers binary schema | newest only |
| `status` | `core.RobotStatusRecord`: readings in file order, then the faults present at that moment | its FlatBuffers binary schema | newest only |
| one the robot defines, e.g. `force` | a JSON object with exactly the fields the file lists | a JSON Schema generated from those fields, named `<robot>.<shape>` | newest only |

The link and the store carry any schema name, schema encoding, schema bytes and message encoding untouched, so a
Teleop Session Server reads a shape it has never seen without being rebuilt: the reader decodes `json` into a dict and
hands any other encoding out as bytes with its schema.

**Robot app, on entry.** The description is loaded before any connection, so its errors come first. HELLO offers robot
state. When HELLO_ACK agrees, the robot app sends ROBOT_STATE_SETUP for every series and then the description, in
ROBOT_STATE_RECORDS, before it waits for READY. When HELLO_ACK does not agree (a Teleop Session Server built without
robot state ignores the offer), the robot app logs one warning and sends no robot-state link message. When the server
answers ERROR because its reader socket path is taken, entry raises that text ("One robot per reader socket path",
below). Entering returns at READY, or at HELLO_ACK for an early entry, as without robot state. The description is
sent at HELLO_ACK in either case; readings can be published once entry has returned, so an early entry is what lets
a robot app publish with nobody in the headset.

**Robot app, per reading.** `publish_robot_state(series, values, ...)` can be called from any thread while the session
is entered and does not depend on `step()`. Python checks the values against the description (the count, the kinds, the
optional velocities and efforts), adds the joint or reading names and the reading time, and builds the record; C++ wraps
it in an MCAP Message record and sends it at once, with the robot link's clock offset in the payload. The call returns
False, sending nothing, when the server did not agree or the link is down; `step()` raises the lost link as without
robot state. The publish calls hold no test of the mode: they hand the record bytes to the session's sender, which is
the `RemoteSession` here and a `RobotStateHost` in a local session.

**Local session (LIVE, REPLAY): the robot app is the host.** With a description, entry makes one private
`RobotStateHost` (`robot_state/_host.py`) before it opens the OpenXR session or the recording, so a reader sees the
description while entry still waits for a headset; the host is closed when the session exits or entry fails. Nothing
of robot state is created without a description or outside an entry. The host makes a new `RobotStateStore`, starts a
robot session, declares the series, puts the description record, and then opens a `RobotStateLocalService` at the
default reader socket path: the store is filled before the socket opens. A publish call puts its record straight
into the store (`put_record`), not through `RobotStatePublisher` bytes, so no record is merged or dropped and the
store's sequence counts every publish; in remote mode it counts the records that arrived. The refusal of a record above
1 MiB is therefore worded by the store here and by the `RemoteSession` there.

A publish call's True means the record is on its way to the readers: handed to the link of a server that agreed
(remote mode), or stored behind a reader socket that is served (local session). `robot_state_active` is True while the
server has agreed to robot state (remote mode; it stays True after the link is lost, until the session exits, while
the publish calls return False) or while the host serves the reader socket (local session). A host does not start at
a taken path: entry raises (see "One robot per reader socket path"). A host that cannot open the reader socket for
any other reason (the path is too long, the directory is not private, a file that is no socket lies at the path, no
Unix sockets, a thread that cannot start) is not active: it logs one warning per reason, stores nothing, and its
publish calls return False. Entry still succeeds and teleoperation goes on. A publish call never opens the socket
itself and never waits for it: at most once every 2 s (`RETRY_S`) a publish call asks, a thread of the host named
`isaaccapture-robot-state-socket-retry` makes the attempt, and the call that asked returns False. That thread lives
only while the socket is not served; `robot_state_active` itself asks for nothing. A robot app in a local session
has no option for the socket path; it follows `XDG_RUNTIME_DIR`.

**Teleop Session Server.** `RemoteSessionHost` hands each robot-state payload to the attached `RobotStateStore` with
the time it arrived. The store applies records in arrival order and keeps, per series, the newest one. It never calls
Python, so it can be filled on the link's receive thread. A record on a channel that no ROBOT_STATE_SETUP declared, or
from a payload built before the one the series' record came in, is dropped and counted. A payload the store cannot
parse is dropped and logged, once per robot session; the session goes on. A robot app that agrees robot state starts a
robot session, which empties the store; when it leaves, the store keeps its series and records but reports that no
robot app is connected.

**Reader.** `RobotState` is the one class a reader uses: `description()`, `series()`, `joints(name)`, `gripper(name)`,
`status(name)`, `record(name)`, and on each reading its age and whether it is fresh. Inside the server's process,
`RobotState.from_store()` (or `teleop_session_server.hosted_robot_state()`) reads the server's store directly. In a
program of its own, `RobotState.connect()` keeps a store of its own and fills it with snapshots of the host's. A
reader program and the host exchange robot state over a local socket that belongs to the isaaccapture
package. Its format is private and may change in any release; it is not an interface. Use the calls of
`isaaccapture.robot_state`. `RobotState.connect()` also reads from inside a robot app that hosts.

One default socket path serves the Teleop Session Server and every robot app in a local session of one user, and a
reader cannot tell which program answers. `RobotState.connect(robot="name")` therefore names the robot the reader
expects, by the description's `robot`: while another robot is served, `server_reachable` is True, `connected` False,
`description()` None and every read None, also with `allow_stale=True`, and the reader logs one warning naming both
robots. Every `connect()` reader logs which robot it reads, once per description. The guard is the name alone: a
simulated robot whose description carries the real robot's name reads as the real one.

**One owner per socket path.** `RobotStateLocalService.start()` takes an exclusive, non-blocking `flock` on
`<socket path>.lock` (mode 0600, never removed) before it looks at the socket file, and holds it until the service ends.
Probing a stale socket file, removing it and binding the path are thereby one step for all programs: two that start
at once cannot both own a path. The one that finds the path taken gets `ReaderSocketTaken`, a private subclass of
`OSError` with the text `another program serves robot state at <path>`: the lock is held by another process or by
another service of the same process, or a program without a lock holds the socket. Callers tell this cause by
the type, not by the text; every other failure of `start()` is a plain `OSError` or `RuntimeError`. A socket file
that the program is not permitted to connect to is such another failure (`PermissionError`), not a taken path:
whether a program serves it cannot be told, so nobody is refused for it. The service makes
the socket's directory with mode 0700 in one step, so a program that starts at the same moment never finds it open
to group or others. A service whose thread ended releases listener, socket file and lock by itself (`serving` turns
False), so the path is free for the next; a killed program's lock ends with it, and its socket file is replaced. A
fork hook (`os.register_at_fork`) closes the listener, the wake pair, the readers' connections and the lock
descriptor in the child, so a forked child neither serves nor keeps the path after its parent ended. A child made by
a fork that skips Python's hooks keeps them until it ends.

**One robot per reader socket path.** One headset cannot sensibly drive two robots, e.g. a real robot in remote mode
and a simulated robot in a local session on the server machine. A robot that would be the second one at a reader
socket path is therefore refused when it starts and does not teleoperate. "Second" means that at the moment it
starts the path is taken; which of the two is the real robot makes no difference.

- **Robot app in a local session.** `RobotStateHost.start()` raises `RuntimeError` with the `ReaderSocketTaken` as
  its cause when its first attempt finds the path taken, and leaves the host closed: no thread, no lock, no robot
  session a reader could see. `TeleopSession.__enter__` lets it through. Entry starts the host before the OpenXR
  session, the DeviceIO or replay session and every plugin, so nothing of the refused robot app has an effect
  outside its process. The text: `Another program on this machine already serves a robot's state at <path>: a
  Teleop Session Server or another robot app. One robot per machine is served; stop that program, then start this
  robot app again.` The same session object can be entered again once the path is free.
- **Robot app in remote mode.** For a HELLO that offers robot state the server tries its reader socket, unless it
  serves it already, before it attaches the store and before it sends HELLO_ACK. When it finds the path taken, the
  HELLO is refused as any HELLO the server cannot serve: ERROR with the text, the connection ended, one warning
  `Refused the robot app at <peer>: <text>` in the server's log, nothing of that robot app in the store. The server
  keeps running and takes the next robot app. The text: `Another program on the Teleop Session Server's machine
  already serves a robot's state at <path>. One robot per machine is served; stop that program, or connect this
  robot app without a robot description.` The robot app's entry raises it as `RuntimeError`, once; it does not
  connect again by itself.
- **No robot description.** A robot app that offers no robot state enters a local session and is served by a server
  as without robot state, whoever holds the path.
- **The server keeps the path.** It serves its reader socket from the first robot app that agreed robot state until
  it stops, so a harness stays connected across a change of robot app. While such a server runs, a robot app with a
  description in a local session on that machine is refused, also between two robot apps. A robot app the server
  refused did not agree robot state: the server does not take the path for it later.
- **Every other cause stays a warning.** A reader socket that cannot be opened for another reason refuses nobody:
  the robot app teleoperates (local session) or is served (remote mode), and the socket is tried again. A taken path
  that such a later attempt meets is a warning too: that program started while the path was not taken, and its robot
  already runs. That holds for a server that lost its socket (its service's thread ended) and finds another program
  there; it goes on serving its robot app and refuses a HELLO that offers robot state while that lasts.
- **Two on purpose.** Each gets its own path: `--robot-state-socket PATH` for a server, another `XDG_RUNTIME_DIR` for
  a robot app in a local session, and the same for their readers. There is no option that turns the rule off.
  The rule holds per path: two programs that see different values of `XDG_RUNTIME_DIR` (a server started as a
  system service sees none) have two default paths, and neither robot is refused.

A read returns None when the series has no record in this robot session, when the record is not fresh (unless the
caller passes `allow_stale=True`), while no robot app is connected, and while the server cannot be reached. A reader
never raises because the server is not running; `server_reachable` and `connected` say which of the two is missing.
A joint the robot app marked as not valid reads as nan in position, velocity and effort: its record carries 0, which
a reader could take for a position.

**Time.** A record carries its reading time on the robot machine's monotonic clock, and each payload carries the robot
link's clock offset at the moment it was built (the robot app PINGs; the server sends no PING). The store
converts the reading time to the server machine's clock with that offset and gives the reading age against the
monotonic clock of the machine it is on; a reader program runs on the server machine, so its clock is the same one.
Until the robot app's first PONG the offset is a one-way estimate: the age is then too large by the shortest one-way
delay, never too small, and `clock_two_way` on the reading says so. The age is never less than the time since the
record arrived, so a reading time ahead of the robot machine's clock cannot keep a record fresh. The reading time
itself stays on the robot machine's clock and is not comparable with a time taken on the server machine.

In a local session both clocks are on one machine but are read by different code: the publish call's times come from
Python's `time.monotonic_ns()`, the store ages records on its own monotonic clock. The host measures the difference
at each put and passes it as the offset, marked two-way, so the ages are right from the first record.

## 6. Wire protocol

`messages.hpp` and `message_header.hpp` in `src/core/remote_link/cpp/inc/remote_link/` define the format.

| Link message | Payload |
|---|---|
| HELLO | JSON: protocol number, Isaac Capture version, app name (only logged), tick rate, trackers, topics, and `"robot_state": {"version": 1}` only from a robot app with a robot description. The server refuses one it cannot serve, e.g. with another protocol number, an unknown tracker type or one that needs an OpenXR extension the session lacks, a non-empty `plugins` list, over 1 MiB, over 256 trackers or 1024 topics, or a text over 1024 characters, or a `robot_state` that is not an object with an integer `version` of at least 1, or one that offers robot state while the server's reader socket path is taken (section 5) |
| HELLO_ACK | JSON: `session_id`, `server_version`, and `"robot_state": {"version": 1}` only when HELLO offered robot state and the server has a store |
| STATUS, READY | JSON: stage, message, headset state |
| ERROR | Text, shown to the user as is |
| SETUP, SAMPLES | SETUP: MCAP schema and channel records. SAMPLES: tick sequence number and tick time, then the MCAP message records since the last SAMPLES |
| PING, PONG, HEARTBEAT | PONG: when the robot app's PING was sent and received; others empty |
| ROBOT_STATE_SETUP (40) | Robot app to server. MCAP schema and channel records of the declared series; each channel's metadata holds the series' `shape`, `stale_after_ns`, `delivery` (`latest` or `in_order`) and `rate_hz` |
| ROBOT_STATE_SAMPLES (41) | Robot app to server. A 32-byte prefix, then MCAP message records of series delivered newest only |
| ROBOT_STATE_RECORDS (42) | Robot app to server. The same prefix, then MCAP message records of series delivered in order (the description) |

**Delivery.** Every link message except SAMPLES (and ROBOT_STATE_SAMPLES, below) is delivered in order, and a SAMPLES
never overtakes one queued before
it, so SETUP arrives before the samples that use it. SAMPLES go to the socket only while less than 64 KiB is unsent
there (`TCP_NOTSENT_LOWAT`); meanwhile the sender keeps at most one unsent SAMPLES, merging newer ones into it (newest
record per topic), so a slow network drops older samples instead of queueing them. The other link messages queue. A
link message is due whole within 3 s, for the sender from the start of the send and for the receiver from its first
byte. One that is not sent whole in that time, or 64 MiB of them unsent, loses the link: the peer reads too slowly or
not at all. The sender logs that at WARNING, as `send failed: a link message of <n> bytes was not sent whole within
3000 ms`. A payload is at most 16 MiB, so a link message of the full size needs about 45 Mbit/s, and a 1 MiB robot
state record about 3 Mbit/s.

**Liveness and clock.** Each side sends a HEARTBEAT after 500 ms without sending and declares the link lost after 3 s
without receiving (the peer timeout; the robot app's starts with the first message, section 12). The robot app sends
PINGs, 10 at 50 ms intervals and then one a second; the exchange with the shortest of the last 32 round trips gives the
clock offset, and a one-way estimate stands in until the first PONG.

**Within one connection** SAMPLES can stop and start again: when the server takes the headset side down and brings it
back (section 7), it sends SETUP again, and the tick sequence numbers keep rising. Meanwhile STATUS stage `running`
carries a message and the headset entry of a headset that is not tracked, and before READY the stage can go from
`waiting_for_headset` back to `connecting_openxr`. READY is sent at most once per connection. This uses the link
message types and the STATUS keys that exist.

**Robot state: agreement.** The robot-state link messages are sent only after HELLO and HELLO_ACK both carried
`robot_state`. Types 43 to 47 are kept free for robot state.

| Robot app | Teleop Session Server | Result |
|---|---|---|
| no robot description | any | HELLO and HELLO_ACK hold the same bytes as without robot state; no robot-state link message |
| robot description | built without robot state | HELLO has the key, which that server ignores; HELLO_ACK lacks it; the robot app logs one warning, sends no robot-state link message, and its publish calls return False |
| built without robot state | has a store | neither HELLO nor HELLO_ACK has the key; the store is not attached |
| robot description | has a store | both have the key; the server first tries to serve its reader socket (a failure other than a taken path is a warning), then attaches the store, then sends HELLO_ACK; the robot app sends ROBOT_STATE_SETUP, then the description, right after HELLO_ACK |
| robot description | has a store, and its reader socket path is taken | HELLO has the key; the server answers ERROR and ends the connection; no HELLO_ACK, nothing in the store |

A server asked for a version above 1 answers with version 1; the robot app takes robot state as agreed only for an
answer of exactly 1. A peer built without robot state drops a link message type it does not know, and it never
receives one of the three.

**Robot state: payloads.** The MCAP records are the ones a file holds: a Schema and a Channel record per series in
ROBOT_STATE_SETUP (channel id and schema id count from 1 in declaration order), and Message records with the series'
record counter, the reading time as log time and the time of the publish call as publish time, both on the robot
machine's monotonic clock. The prefix of ROBOT_STATE_SAMPLES and ROBOT_STATE_RECORDS, little-endian:

| Offset | Type | Field |
|---|---|---|
| 0 | u64 | count of payloads of this type the robot app has built, from 1 |
| 8 | i64 | robot machine's monotonic clock when the payload was built, ns |
| 16 | i64 | clock offset, robot machine minus server machine, ns |
| 24 | u32 | flags: bit 0, the offset is valid; bit 1, it comes from a two-way exchange; other bits 0 |
| 28 | u32 | 0 |

**Robot state: delivery.** ROBOT_STATE_SETUP and ROBOT_STATE_RECORDS are delivered in order, so the declarations and
the description arrive whole. ROBOT_STATE_SAMPLES is delivered as SAMPLES is: while the socket cannot take it the
sender keeps one unsent payload and merges a newer one into it, keeping the newer prefix and the last record of each
series, so no series is lost and a slow network drops older readings instead of queueing them. Each publish call sends
its record at once; records of one series leave in the order they were published, also from several threads. A record
is at most 1 MiB and a robot app declares at most 256 series; the 16 MiB payload limit applies to a merged
ROBOT_STATE_SAMPLES too.

## 7. The Teleop Session Server

The server is one process, `python -m isaaccapture.teleop_session_server`, serving one robot app at a time.

**For as long as the server runs** it holds:

- the CloudXR runtime, which it attaches to or starts once, at its own start, and whose health it checks every second;
  a runtime it starts keeps running after the server exits. After its start the server only checks CloudXR and
  attaches to a runtime that was started meanwhile; it starts none (see "Without CloudXR"). With
  `--no-launch-cloudxr-runtime` it does none of this and uses the OpenXR runtime already configured; with
  `--no-headset` it uses neither CloudXR nor OpenXR;
- its listeners: TCP (`--listen`) and, with `--ws-listen`, WebSocket;
- one OpenXR session at a time, opened as soon as the runtime reports a headset and retried every second until then
  (while `xrGetSystem` fails with `XR_ERROR_FORM_FACTOR_UNAVAILABLE`), whether or not a robot app is connected. The
  server closes it when CloudXR stops or the session fails, and opens a new one by itself (see "Without CloudXR"). An
  OpenXR session's extensions (optional OpenXR features) are fixed when it is created, so the server requests those
  of every tracker kind it serves: head, hands, controllers, full body for each body vendor, and every plugin tracker
  it accepts, plus `XR_BD_body_tracking`, which CloudXR provides. A HELLO whose trackers need any other is refused;
- the capture of native output (`capture_native_output()`): what native code, such as the OpenXR runtime, writes
  straight to the process's stdout and stderr goes to a capture file, `<timestamp>.isaaccapture.<pid>.native.log` in
  the log directory (`ISAACCAPTURE_LOG_DIR`, by default `/tmp/isaaccapture-<uid>/logs`). Python's own output, such as
  the server's log records, stays on the terminal. `ISAACCAPTURE_NATIVE_CAPTURE=off` or `ISAACCAPTURE_LOGGING=off`
  turns the capture off;
- one `RobotStateStore` and, from the first robot app that agreed robot state until the server stops, a
  `RobotStateLocalService` that hands snapshots of the store to reader programs (see "Robot state" below). A server
  that never serves robot state creates no socket. A server that has one keeps the path also while no robot app is
  connected, so a robot app with a description in a local session on that machine is refused for that long.

**Per robot app**, from when the server serves it until it leaves, the server has:

- a `RemoteSessionHost` on the connection, created when the server serves the robot app; a held robot app (see "One
  robot app at a time") has none, and its connection is not read. The server answers HELLO with HELLO_ACK, or ERROR
  with the reason; a connection that sends no HELLO within 5 s is closed unanswered;
- the robot app's trackers, started on the OpenXR session once it exists and updated at the robot app's tick rate,
  clamped to 1-240 Hz; they are stopped before that OpenXR session is closed and started again on the next one;
- STATUS on every change and, once the trackers run, about once a second: stage `connecting_openxr` while no trackers
  run and READY was not sent, with the reason as its message (`waiting for the headset to connect to CloudXR`, or a
  reason of "Without CloudXR"); `waiting_for_headset` until `openxr/headset` has been CONNECTED for 1.1 s (longer than
  the 1 s a tracking loss takes to show), then READY (stage `ready`), sent once per connection, and `running`. After
  READY a headset that disconnects changes only the STATUS headset state. While no trackers run after READY, the
  stage stays `running`, the message is the reason and the headset entry is that of a headset that is not tracked
  (`AVAILABLE`, `DISCONNECTED`, `TRACKING_UNAVAILABLE`), sent on every change and about once a second;
- when its HELLO offers robot state: the server's store, attached to its `RemoteSessionHost` before HELLO_ACK is sent,
  which starts a robot session. Before that the server tries its reader socket, and refuses the robot app when the
  path is taken (section 5, "One robot per reader socket path").

When the robot app leaves, `RemoteSessionHost.close()` drops its trackers; the OpenXR session stays for the next one.
`close()` also ends the robot session, once: the store then reports that no robot app is connected.
`RemoteSessionHost.stop_session()` drops the trackers and keeps the rest: the link, the store and the tick numbering
stay, and `start_session()` may be called again. The server calls it while a robot app is served and the OpenXR
session must be closed (see "Without CloudXR").

**Plugins.** The server never starts, stops, finds or monitors plugins, and a robot app cannot request them: a HELLO
that lists plugins is refused. Operators start them on the server machine, by hand or with a script, e.g. the Manus
glove plugin (`src/plugins/manus`). A robot app's plugin trackers read whatever the running plugins push.

**Headset.** The server's OpenXR session draws nothing, so the headset gets no video: its web client must have
Headless ticked, and CloudXR must start with `TELEOP_CLIENT_WARMUP_END_TIMEOUT_MS=0`, or the client drops the stream
after about 30 s (user doc, "Headset settings"). Video from the robot (section 1) would change this.

**One robot app at a time.** A robot app that connects while another is served is held, its connection not yet read,
for up to 4 s: longer than the 3 s peer timeout, so a robot app that reconnects after its own link dropped is served.
If the served one leaves in that time, the held one is served; otherwise it gets ERROR `busy: ...`. One that connects
while another is held gets the busy ERROR at once. The served robot app keeps ticking meanwhile: refusals run beside
the loop, and while 8 are in progress a further connection is closed unanswered, which its robot app retries.

**Failures.** No failure of the headset side stops the server or ends a robot app's connection: a CloudXR that is
not installed, cannot be started or stops; an EULA that is not accepted while standard input is not a terminal; an
OpenXR session that cannot be opened or that fails; trackers that cannot be started or updated, e.g. on a plugin
sample that is not valid data for its tracker (a wrong `collection_id`). The server serves robot apps without headset
data meanwhile, tells the robot app the reason in STATUS, logs it and brings the headset side back by itself
(see "Without CloudXR"). The server exits with code 0 on SIGINT or SIGTERM. Before serving, it exits with code 1 when
a listener cannot bind, or when a person at a terminal answers "no" to CloudXR's EULA question or presses a key at
the launcher's notice that `--cloudxr-env-config` is ignored; with code 2 off Linux or on a wrong command line. When
serving a robot app fails in any other way, or its trackers cannot be stopped, that robot app gets ERROR `The Teleop
Session Server failed: <Type>: <error>` and its connection ends; the server keeps running. Any other error in the
server's loop ends it, after the `shutting down` ERRORs (section 12).

**Without CloudXR.** The server keeps why it has no OpenXR session, and each robot app's connection keeps why its
trackers do not run. That reason is the STATUS message the robot app gets and the start of the server's log line:

| When | Reason |
|---|---|
| No headset is connected to CloudXR | `waiting for the headset to connect to CloudXR` |
| At the server's start CloudXR cannot be started or attached to | `CloudXR is not available: <the launcher's error>` |
| At the server's start the EULA is not accepted and standard input is not a terminal | `CloudXR is not started: the NVIDIA CloudXR EULA is not accepted` |
| CloudXR stops | `The CloudXR runtime serving <run folder> has stopped` |
| A CloudXR that runs has no readable environment file | `A CloudXR runtime is serving <run folder>, but its environment file is missing or unreadable, so OpenXR cannot be pointed at it` |
| The OpenXR session cannot be opened, for another reason than a missing headset | `The Teleop Session Server could not open an OpenXR session: <error>` |
| The OpenXR session reports a failure, or a call on it raises | `The OpenXR session on the Teleop Session Server failed (<REASON>): <error>`, or the same without `(<REASON>)` |
| A tick fails | `The Teleop Session Server could not update the trackers: <error>` |
| The trackers cannot start | `The Teleop Session Server could not start the trackers: <error>` |

- **Log lines.** Each reason but the first and the last is logged as the warning `<reason>. Robot apps are
  served without headset data until this is fixed; the Teleop Session Server keeps checking and needs no restart`,
  followed by `. Start CloudXR with: python -m isaaccapture.cloudxr.service start` while the CloudXR check fails.
  The service's own install folder is `~/.cloudxr`, so a server that looks at another one names it in that command:
  `python -m isaaccapture.cloudxr.service start --cloudxr-install-dir <install folder>`, the folder as a full path
  and quoted for a shell. The logged command has no `--accept-eula`; `start` needs that option until the CloudXR
  EULA has been accepted once for the install folder. A reason of the CloudXR check is logged whenever the check's
  result changes, so every stop of CloudXR is logged; any other reason is logged once while the same failure repeats.
  Trackers that cannot start are logged once as the error `Robot app at <peer>: <reason>. It stays connected without
  tracker data; the server starts the trackers again by itself`, and `The trackers of the robot app at <peer> run
  again` follows when they do.
- **Tear-down, in this order.** `RemoteSessionHost.stop_session()` first: a head, hand, controller, full-body or
  plugin-fed tracker that had data gets a record without data, sent as one last SAMPLES, so that its old sample does
  not read as fresh later; then the `DeviceIOSession` and its trackers are destroyed while the OpenXR session still
  exists. Only then `OpenXRSession.close()`. The trackers hold function pointers into the OpenXR runtime's library,
  and the OpenXR loader unloads that library when the instance is destroyed, so a tracker destroyed afterwards would
  call into unloaded code. The loader also allows one instance per process, so the lost session is closed before a
  new one is opened. Trackers that cannot be stopped end that robot app's connection, which drops them, before the
  OpenXR session is closed. A tick that fails is final for its `DeviceIOSession`, so it leads to the same tear-down;
  CloudXR is checked at once, so that a stopped CloudXR is named instead of the tick's error.
- **What the robot app sees.** SAMPLES stop; after 0.25 s (`remote_max_tick_age_s`) every tracker reports no data,
  `remote_tick_age_s` is None and the robot app logs `RemoteSession: samples stale (tick age over 250 ms); trackers
  report no data` once. `step()` does not raise. STATUS carries the reason as described under "Per robot app".
- **Bring-back.** When the CloudXR check passes again, the server reads that runtime's environment file, sets the
  environment variables that differ, logs `Attached to the CloudXR runtime serving <run folder>` and `CloudXR is
  available again`, and tries the OpenXR session at once. On the new session the robot app's next step calls
  `start_session()` again: SETUP is sent again, SAMPLES carry rising tick numbers, and the robot app logs
  `RemoteSession: receiving fresh samples`. READY is not sent a second time; when it was never sent, it is sent once
  the headset has been tracked for 1.1 s on the new session.
- **Retry periods.** CloudXR is checked every second, and at once after a failed tick or a failed OpenXR session.
  While that check fails the server makes no OpenXR call. The OpenXR session is tried every second while no headset
  is connected, and at once when CloudXR is seen again. After any other failure the OpenXR session, and after a
  failed start the trackers, are tried again after 5 s, doubled up to 60 s while the same failure repeats.
- **Who starts CloudXR.** A person, or the machine's supervisor, with the command the warning names (see "Log
  lines"). The server calls the launcher once, at its start, and never afterwards: the launcher
  can ask the EULA question, pause for a notice and wait up to 30 s for the runtime, none of which may happen in the
  loop, and starting CloudXR again would undo a person who stopped it on purpose.
- **Not verified.** All of this is tested with stand-ins for CloudXR and the OpenXR session, on a real link with the
  real `stop_session()`. It has not run with a real CloudXR. Open until it has: whether every OpenXR call on a lost
  runtime returns an error at once; whether a second OpenXR instance works in one process after the first was lost,
  and whether repeating it leaks memory or open files; whether memory the runtime's client library shares with
  CloudXR can fault once CloudXR is gone. If one of these turns out badly, the headset side needs a process of its
  own (section 13); `--no-headset` is not affected.

**`--no-headset`.** The form for runs with no person, e.g. an agent that drives the robot. The server builds no
launcher, never checks CloudXR and never calls OpenXR, so neither needs to be on its machine, and it logs
`--no-headset: no headset is served; CloudXR and OpenXR are not used` at its start. HELLO is checked as with a
headset. A robot app gets HELLO_ACK and STATUS `connecting_openxr` with the message `this Teleop Session Server runs
without a headset (--no-headset)`, and never READY or SAMPLES. Robot state and the reader socket work as in every
other mode. Together with `--placeholder-openxr` it is a command line error (exit code 2): `--no-headset cannot be
combined with --placeholder-openxr`.

**A CloudXR that does not answer.** Not solved. A CloudXR that is alive but stuck never answers an OpenXR call, and
the runtime's client library sets no time limit on its wait (from the symbols it imports; not run), so the server's
loop can stand still inside that call. SIGINT and SIGTERM only set a flag that the loop reads, and the CloudXR check
does not help: a probe that times out counts as alive. The robot app stays connected, since the link's own threads
send its heartbeats, and gets no SAMPLES and no new STATUS. If the held call is `get_provider_snapshot()` or
`close()`, which keep the lock that lets one Python thread run at a time (the GIL), reader programs stop getting
robot state too: the reader socket is served by a Python thread. A held tick or a held open gives that lock up, so
readers go on. `--no-headset` is the one mode this cannot touch.

**Robot state.** The server hosts the receiving side and does not implement it: the store is a library class
(`RobotStateStore`), filled by `RemoteSessionHost` on the link's receive thread, and nothing in the server's loop reads
or writes robot state. The server creates the store, gives it to each robot app's connection, and starts the
`RobotStateLocalService` for the first HELLO that offers robot state, before it answers; that service runs on a
thread of its own, beside the loop, as the refusals do. Starting it is one attempt in the loop: taking the lock never
waits, and probing a socket file that a program without the lock left or holds waits at most 1 s. Together with the
separate link message types (section 6), hosting a library class keeps moving the receiving side into a program of
its own a change of where the class runs (section 12).

The reader socket is a Unix socket, by default `$XDG_RUNTIME_DIR/isaaccapture/robot_state.sock`, or
`/tmp/isaaccapture-<uid>/robot_state.sock` when `XDG_RUNTIME_DIR` is unset or not a directory; `--robot-state-socket`
names another path. Its directory must belong to the server's user and be closed to group and others (the server creates
it with mode 0700), the socket has mode 0600, and a client of another user is closed. The service serves at most 16
reader programs at a time, one connection each; it closes a further one and logs one warning, and that reader reports
`server_reachable` False and reads None until another has closed.

When the path is taken, by a second Teleop Session Server or by a robot app in a local session, the server refuses
the robot app whose HELLO offers robot state (section 5, "One robot per reader socket path"); readers at that path
go on reading the program that holds it. When the socket cannot be opened for any other reason, e.g. a directory
that is open to group or others, the server logs the warning `Reader programs cannot get robot state from this
Teleop Session Server: <reason>` and goes on: its robot app is served and still sends, and `hosted_robot_state()`
still reads. Once it has served a robot app that offered robot state, the server tries the socket again from its
health check, once a second, whenever no service serves, and logs the warning again only when its reason changes; a
taken path that such a retry meets is that warning, not a refusal of the robot app being served. Until the first
HELLO that offers robot state the socket does not exist, so a reader program reports `server_reachable` False
although the server runs.

**Robot state when the headset or CloudXR goes away.** A headset that disconnects and connects again leaves the server,
the link and the store running: after READY it changes only the STATUS headset state, and the robot app keeps
publishing. The same holds when CloudXR stops or crashes, when the OpenXR session fails, and when the trackers cannot
be started or updated (see "Without CloudXR"): the server treats a missing headset side as "no human input" and keeps
its link and its store. The robot app's `step()` does not raise and its publish calls go on; a reader program keeps
`connected` and `server_reachable` True and reads fresh records. Only tracker data is absent until the headset side
is back. Two limits stay. A CloudXR that does not answer can hold the server's loop, and with some calls the reader
socket too (see "A CloudXR that does not answer"). And robot state still shares the server's lifetime: while the
server itself is stopped, killed or crashed, no robot state reaches the server machine, a reader program sees
`server_reachable` False and reads None, the robot app's `step()` raises and its publish calls return False; the
robot app does not reconnect by itself (section 13).

**Robot state with no headset.** The server needs no headset to serve robot state: it answers HELLO, attaches the
store and takes the robot-state link messages while it has no OpenXR session (stage `connecting_openxr`), and an early
entry lets the robot app publish from then on. The server starts that robot app's trackers only once its OpenXR
session exists, which is when a headset has connected to CloudXR. If that start fails, the connection stays: STATUS
carries `The Teleop Session Server could not start the trackers: ...` as its message, the server logs it once and
starts the trackers again by itself (see "Without CloudXR"), and robot state keeps flowing. With the default entry
the robot app is told the same in STATUS and gives up at its timeout, with the reason in the `TimeoutError`
(section 9). A server started with `--no-headset` serves robot state with no CloudXR and no OpenXR runtime on its
machine. A robot app that stays connected without a headset holds the server's one place. How the server behaves
over hours with CloudXR up and no headset, where it tries to open its OpenXR session once a second, is not measured.

## 8. Status reporting

`get_status()` reports the server machine's OpenXR session from the newest STATUS: `openxr/runtime` and
`openxr/headset`. As in live mode, `openxr/headset` is CONNECTED while CloudXR reports a tracked head pose. It turns
DISCONNECTED at once when the OpenXR runtime stops the server's OpenXR session, and about a second after the tracked
head pose stops while the session runs; the server goes on with the same session when the runtime makes it ready
again. A headset taken off but awake stays CONNECTED, so neither it nor READY shows that an operator is present.
While no STATUS arrives, both keep the last one, until the link is lost after 3 s.
With a controller input source, `openxr/controller/left` and `/right` come from the controller samples the robot app
receives, as in live mode, so they turn DISCONNECTED about a second after the samples turn stale. Plugins do not
appear in it, and a plugin that stops raises no `PluginCrashException`: the server does not run plugins (section 7).

After an early entry the robot app may poll before the server's OpenXR session exists. While there is no STATUS yet,
or its stage is `connecting_openxr` and its headset entry is the empty one the server sends then, `get_status()` shows
`openxr/runtime` AVAILABLE and `openxr/headset` DISCONNECTED with the stage in its error text, e.g. `Teleop Session
Server: connecting_openxr (waiting for the headset to connect to CloudXR)`. The rule needs both the opt-in and that
stage: with the default entry, and for any other malformed entry, the status is a poll error.
`openxr/headset` is not aged, so it is for display; a robot app decides to move on tracker data present in this step
or on a deliberate operator input.

After READY a headset side that is down reads as `openxr/headset` DISCONNECTED (`TRACKING_UNAVAILABLE`), as for a
headset that is not tracked: the status text is built from the headset entry alone, so the reason is in the STATUS
message and in the server's log, not in `get_status()`. Before READY, after an early entry, the reason is in the
error text, as in the example above.

## 9. Errors and timeouts as the robot app sees them

| Situation | Result |
|---|---|
| A config, input or tracker that remote mode refuses; a `wss://` endpoint | `ValueError`, before any network traffic |
| Nothing accepts the connection, or the Teleop Session Server closes or resets it before sending anything (e.g. killed while the connection waited, or 8 refusals in progress) | Retried about every 0.5 s (an unreachable host's attempt takes up to 2 s) |
| No READY within `remote_connect_timeout_s` | `TimeoutError`: `Teleop Session Server at <endpoint> was not ready after <t> s: <stage>`, the stage being the last STATUS stage with its message in brackets, `no status from the server yet`, or `server did not answer` (with the last error, if any). While the headset side is down the stage reads `connecting_openxr (<reason>)` with a reason of section 7, e.g. `connecting_openxr (CloudXR is not started: the NVIDIA CloudXR EULA is not accepted)` |
| ERROR: busy, shutting down, refused HELLO or another failure (a killed server sends none) | `RuntimeError` with its text, from entering or `step()`, not retried; to wait out busy or a restart, retry entering |
| After entry: CloudXR stops, the OpenXR session fails, or the server cannot start or update the trackers | No exception. Every tracker reports no data, `step()` and the publish calls go on, and tracker data returns in the same session once the headset side is back |
| Failed name lookup, `tcp://` to a WebSocket port or vice versa, or a close after partial data | `RuntimeError`, at once (at a busy server, after its hold of up to 4 s) |
| Link lost after HELLO_ACK; incompatible topic schema | `RuntimeError` from entering or `step()`: `Remote session lost: ...` or `MCAP schema mismatch on '<topic>': ...` |
| `remote_connect_timeout_s=None`, and the server machine vanishes after accepting the connection, before answering | Nothing until TCP gives up, many minutes later (over `ws://` maybe never) |
| Ctrl-C while entering | `KeyboardInterrupt` within about 0.1 s, or after the TCP connect attempt in progress (at most 2 s, plus any host name lookup) |
| Early entry (`wait_for_headset=False`): no HELLO_ACK within `remote_connect_timeout_s` | `TimeoutError`: `... was not ready after <t> s: server did not answer`; READY is not waited for |
| Early entry: a topic's schema is incompatible | `RuntimeError` from a later `step()`, not from entering |
| LIVE with `wait_for_headset=False` and an OpenXR session of its own, while no headset has reached the OpenXR runtime since it started | `RuntimeError` at once: `No headset has reached the OpenXR runtime since it started, and a LIVE session cannot start without one yet (wait_for_headset=False). ...`, with the OpenXR error as its cause; entry is rolled back |
| LIVE or REPLAY with a robot description while another live program serves the reader socket path | `RuntimeError` at once, before the OpenXR session, the DeviceIO or replay session and any plugin: `Another program on this machine already serves a robot's state at <path>: a Teleop Session Server or another robot app. One robot per machine is served; stop that program, then start this robot app again.`, with `ReaderSocketTaken` as its cause; entry is rolled back and not retried |
| REMOTE with a robot description while another live program on the server machine serves the server's reader socket path | `RuntimeError` from entering, with the server's ERROR text: `Another program on the Teleop Session Server's machine already serves a robot's state at <path>. One robot per machine is served; stop that program, or connect this robot app without a robot description.`; not retried |
| LIVE or REPLAY with a robot description whose reader socket cannot be opened for any other reason | No exception: one warning per reason, `robot_state_active` False, publish calls return False. At most once every 2 s a publish call asks; a thread of the host named `isaaccapture-robot-state-socket-retry` makes the attempt, and the call that asked returns False |

## 10. Security model

The link has no authentication and no encryption: any machine that reaches its port can receive tracker data. It cannot
start programs there: plugins are started on the server machine itself. It can take the one robot-app slot, so the real
robot app gets `busy`, and read any `collection_id`. HELLO is bounded (section 6), and a plugin sample that is not valid
data for its tracker fails that robot app's tick, after which the server replaces its OpenXR session (section 7),
instead of crashing the server. Run the Teleop Session Server on a trusted network, open its ports only toward the
robot machine, and, since `wss://` is not supported, encrypt the link with a tunnel (VPN, SSH or stunnel).

Robot state widens what such a machine can do. Any machine that reaches the server's port and gets the robot-app slot
can offer robot state in its HELLO and then write a robot description and records into the store; a reader takes them
as the robot's, and nothing in the store or the reader tells them from the real robot app's. Doing so starts a robot
session, which empties what the real robot app sent. While the real robot app is served, the intruder is refused as
`busy`; it gets the slot whenever the robot app is not connected. A reader must therefore not let robot state alone
authorise an action on the robot. The link carries no robot state toward the robot app, so a machine on the link
cannot read robot state through it; tracker data it can read as described above. What it sends is bounded: the store
keeps one record per series and at most 256 series, refuses a record or a schema above 1 MiB, a payload is at most
16 MiB, and a payload the store cannot parse is dropped without ending the server; the reader verifies a FlatBuffers
record before decoding it.

On the server machine, robot state can be read by programs of the server's user (and by root): the reader socket's
directory has mode 0700, the socket mode 0600, and the service checks the user id of each client and closes one of
another user. The socket only hands out snapshots; a client cannot write robot state through it. It is not reachable
from another machine.

A robot app that hosts in a local session has no network side: its robot state does not leave its machine, and the
same socket rules apply with the robot app's user. The default socket path is shared by every host of one user on one
machine and the first owner keeps it, so any program of that user can serve the path before the real robot app does;
`connect(robot=...)` refuses another robot name, not a program that uses the same name. Such a program also keeps a
robot app with a description from starting, and a server from serving one: the robot app is refused with the path in
the text, so it does not run unnoticed without readers.

## 11. Testing

No automated test needs a headset or an OpenXR runtime. C++ `RemoteSession` tests write head and hand records into a
sample stream; tests over a link stream `KeyboardTracker` data, which needs no OpenXR (`TeleopSession` itself refuses
it), and pedal and Noitom full-body data from a fake tensor runtime (`tests/cpp/support/fake_tensor_runtime`).
Head, hand, controller and PICO full-body data come from a fake headset runtime in `test_remote_session_link.cpp`,
whose OpenXR session the tests stop and start again, as an OpenXR runtime can for a headset that sleeps and wakes;
the trackers run one in a session, all four in one session, and the head tracker beside a pedal.
C++ tests use an in-memory transport, `socketpair()` or loopback. Teleop Session Server tests use its test-only
`--placeholder-openxr` flag (no OpenXR session; READY at once), or run its loop in process with a scripted OpenXR
session, CloudXR runtime and robot apps on a virtual clock.

Robot-state tests need no robot either. The publisher's and the store's C++ tests check their MCAP bytes against the
MCAP library, in both directions. Session tests run client, host and store over a `socketpair()` and through the
Python bindings over loopback. `TeleopSession` and Teleop Session Server tests cover both sides of the agreement: a
HELLO and a HELLO_ACK without the key hold the same bytes as without robot state, and a peer that does not agree gets
no robot-state link message.
Reader tests fill a store by hand and run the reader socket under a temporary folder. The example
(`examples/robot_state`) is the end-to-end test: a stand-in robot publishes every series of a description through a
remote session to a Teleop Session Server started with `--no-headset`, and a stand-in harness reads it back
through `RobotState.connect()`, once for a six-joint arm and once for a two-arm robot. No robot-state test runs on a
robot, with a headset or with CloudXR.

Early entry and hosting in the robot app are tested the same way, without hardware. Early entry runs against a fake
`RemoteSession`, against a scripted server over loopback that stays silent before it ticks and sends READY, and
against the server's own loop with a scripted OpenXR session that first reports no headset. One C++ case steps every
tracker kind before its channels are declared. The LIVE `RuntimeError` is tested with the OpenXR constructor replaced
and the error text copied from `oxr_session.cpp`. Hosting is tested with a real store and reader socket under a
temporary folder, in LIVE and REPLAY with OpenXR and DeviceIO replaced, and one test runs the same publish calls and
the same wrong calls in LIVE, REPLAY and REMOTE and compares what they return and raise. The socket's owner rule is
tested with processes that start at once, also where the socket's directory does not exist yet, a killed owner and a
forked child. The refusal of a second robot is tested with the other program as a process of its own: a robot app
that enters LIVE and REPLAY beside it (OpenXR, DeviceIO, replay and the plugin manager replaced, and none of them
called), two robot apps that enter at once, a Teleop Session Server program that refuses a robot app and serves the
same one without a description, a local robot app beside a server that keeps the path, and an owner ended with
SIGKILL. None of this has run with CloudXR, a
headset or a real OpenXR runtime: the server with CloudXR up and no headset, LIVE with `wait_for_headset=False` on a
real runtime, and a server and a robot app on one machine with nobody in the headset are checks still to be run.

The server without CloudXR (section 7) is tested without CloudXR too. `RemoteSessionHost.stop_session()` has C++
cases over a `socketpair()` and binding tests over loopback, with `KeyboardTracker` and, in the C++ cases, with
pedal and Noitom data from the fake tensor runtime and head, hand, controller and PICO full-body data from the
fake headset runtime: the robot app turns stale, the link stays, a later `start_session()` streams again with a
higher tick number, and a tracker that had data from either runtime reads no data
afterwards. The server's loop runs in process on a virtual clock with a scripted CloudXR check, OpenXR session and
robot app: CloudXR down from the start, stopping and returning, stopping again soon after a return with a warning
each time, an OpenXR session that fails or cannot be opened, ticks and tracker starts that fail, trackers that
cannot be stopped, the order "trackers stop, then the OpenXR session closes", and `--no-headset`, which makes no
CloudXR and no OpenXR call. The server's start is tested with the launcher replaced: one that works, one that
fails, and one that stops at the EULA with and without a terminal; the start command of the warning is read back
with the CloudXR service's own parser, for the default install folder and for others. The same failures run over a
real link in process, with the real `RemoteSessionHost`, a `TeleopSession` robot app and a reader, beside a scripted
CloudXR check and OpenXR session. The server also runs as a program with `--no-headset`, with an EULA that is not
accepted and with no OpenXR runtime, each time with a robot app that publishes and a reader. With `--no-headset`
that test reads the files the server has mapped (`/proc/<pid>/maps`) and finds none with `openxr`, `cloudxr` or
`nvstream` in its name.

Still to be run, all with a real CloudXR: a server with a working CloudXR and a headset, to confirm that nothing
changed there; CloudXR stopped and started again, killed, and held so that it does not answer, while a robot app is
served; trackers that cannot start; a plugin across a restart of CloudXR. And, with two machines over 30 minutes: a
server started with `--no-headset` and a server with no OpenXR runtime. On the `--no-headset` run the mapped files
are checked by hand with `grep -c -i -E '/[^/]*(openxr|cloudxr|nvstream)[^/]*$' /proc/<pid>/maps`, which prints
`0`. The pattern matches a file's own name, not a folder on its path, so a checkout or a Python environment in a
folder named after CloudXR does not count. `<pid>` is the server's own: `pgrep -af
isaaccapture.teleop_session_server` prints each match with its command, and a shell that started the server is one
of them.

## 12. Decisions and reasons

**A sample stream, not MCAP files.** The server records with live mode's MCAP code, into memory, and the robot
app reads with the replay impls that replay files: no tracker needed new decoding or recording logic, and the schema
check that guards old recordings also guards a robot app and Teleop Session Server on different versions.

**`step()` never waits.** Waiting would tie the robot app's loop to network jitter; staleness already tells the pipeline
that data is missing.

**The robot app's peer timeout starts with the first message,** since a connection can wait up to 4 s while another
robot app is served.

**Connecting is retried only when nothing accepts the connection or it closes before any data.** That close is a typed
`PeerClosedError` (`RemotePeerClosedError` in Python), since matching text could mistake an ERROR for a close; a
connect attempt that nothing accepted cannot carry an ERROR and is recognised by its text. Anything else is a refusal or
would fail again.

**One process, one OpenXR session.** The OpenXR session outlives the robot apps, so a robot app that connects
does not wait for one to open; it is replaced only when CloudXR or the session fails (section 7). Alternative: a
child process per robot app, with its own OpenXR session and trackers.
Not chosen: with one robot app at a time its isolation gains little, the two processes would need their own
coordination (liveness, teardown, a child that outlives its parent), and every reconnect would reopen the OpenXR
session. The cost: a crash of the process ends the server, for a supervisor to restart. Data a robot app selects
cannot cause one: plugin trackers check each sample before decoding it, so a wrong `collection_id` fails only that
robot app's ticks.

**The server outlives CloudXR.** The server must not crash and must work without CloudXR: a remote agent drives a
robot with no person and no headset, and robot state is hosted in the same process. So a failure of the headset side
means "no human input", never a stop, and this is the server's only behaviour, not an option; `--no-headset` is the
one option added, for a machine with no CloudXR at all. The rule changes nothing while CloudXR runs well: log lines,
link messages and exit code are the same with and without it. The costs: the server does not exit with code 1 for a
headset reason, so a supervisor cannot use that exit to restart CloudXR; a robot app that waits for a headset learns
of a failure at its timeout, not at once; after READY the robot app is not shown the reason. Not built: the headset
side in a process of its own, which would also survive a CloudXR that does not answer; an option that makes the
server exit on a headset failure.

**Trackers stop before the OpenXR session closes.** A tracker calls into the OpenXR runtime's library, and the
OpenXR loader unloads that library when the instance is destroyed. Ending the connection would do the stop, at the
cost of the robot state it carries; `RemoteSessionHost.stop_session()` ends the trackers alone, so the connection
and the store stay and `start_session()` runs again on the next OpenXR session.

**CloudXR is started once and then only attached to.** The launcher runs at the server's start, where it may ask
the EULA question, pause for a notice and wait for the runtime. After that the server only probes the runtime and
reads its environment file, which cannot ask, pause or start anything. The cost: after CloudXR died a person or a
supervisor starts it; the server's warning names the command.

**Plugins outside the server.** Operators start plugins; the server never starts, stops, finds or monitors them.
Alternative: the robot app lists plugins in HELLO, and the server starts them for that connection. Not chosen: it
couples the robot app to plugin names and paths that exist only on the server machine; anyone who reaches the
unauthenticated port could start programs there with any arguments; and every reconnect would restart the devices. A
robot app's plugin trackers report no data while a plugin is not running, as in live mode.

**The stop path.** On SIGINT or SIGTERM, and when an unexpected error ends its loop (section 7), the server refuses
the held robot app and those in its listen backlog with the `shutting down` ERROR, while fewer than 8 refusals are in
progress (it closes the others unanswered, and their robot apps retry), and closes its listeners, so a robot app that
connects later is refused by the kernel and retries until a restarted server serves it. It sends the same ERROR to
the robot app it serves and closes that link gracefully, so the ERROR arrives instead of a reset, and closes that
robot app's trackers before the OpenXR session they read through, even when refusing the others fails. It waits for
the refusals in progress (each up to about 3 s) and exits with code 0 after a signal. A killed server sends nothing;
the robot app sees the link close.

**Sinks are not flushed.** Flushing a sink writes through a tracker to a device; a `RemoteSession` has no such tracker,
so flushing would fail and could make `step()` raise.

**Version check.** A different protocol number in HELLO is refused; a different Isaac Capture version only logs a
warning, since the per-topic schema check already rejects unreadable data. A different link header version is not
refused with an ERROR: the server cannot read the HELLO and closes the connection unanswered, so the robot app retries
until `remote_connect_timeout_s` and reports `server did not answer`.

**Robot state rides the remote teleop session, hosted by the Teleop Session Server.** In remote mode the link already
joins the two machines and already has a clock offset, liveness and a connect-time handshake. The receiving side sits
in the Teleop Session Server for the time being, and two rules keep moving it into a program of its own cheap: it is a
library class
(`RobotStateStore`) that the server hosts, not code in the server's loop; and robot state has its own link message
types and is never mixed into SETUP or SAMPLES. The move is then the same class in another small program and a second
link from the robot app; the description file, the records and the calls of an application and of a reader stay as
they are. The cost of hosting: robot state shares the server's lifetime. A CloudXR failure does not end the server;
a CloudXR that does not answer can hold it (section 7).

**In a local session the robot app is the host, with the same classes.** The store, the reader socket service and the
reader are the ones the server uses; `RobotStateHost` only joins them, and the publish calls hand their bytes to a
sender without a test of the mode. One robot app and one harness therefore run unchanged in LIVE, REPLAY and REMOTE,
no link message is added, and moving robot state to a connection of its own stays as cheap as before. Records go
straight into the store instead of through the publisher's bytes: there is no link to shape them for, at the cost
that the sequence and the wording of the 1 MiB refusal differ between the modes. Not built: a `session.robot_state`
property and a `robot_state_socket` field; `RobotState.connect()` reads inside the robot app too, and
`XDG_RUNTIME_DIR` moves the path.

**A second robot on one machine is refused at start.** One headset cannot sensibly drive two robots, so a robot
that finds the reader socket path taken when it starts does not teleoperate: entry raises in a local session, and
the server answers ERROR in remote mode. The alternative, the second robot teleoperating with its robot state not
served, a warning and a retry, would leave two robots under one headset and a harness reading one of them. The
refusal comes before the OpenXR session and before any plugin starts, and before the server attaches its store or
sends HELLO_ACK, so a refused robot app leaves nothing behind. The cause is a type (`ReaderSocketTaken`), since
matching text could mistake another failure for it. Which robot is refused is decided by the order of starting
alone, also when the second one is the real robot. The server keeps its path between robot apps, as it keeps its
OpenXR session, so a harness stays connected; the cost is that a local robot app with a description cannot run
beside a server that has served robot state, until that server stops. Two robots on purpose get a path each.

**No reader socket for any other reason means not active.** A host that cannot open the reader socket for a reason
other than a taken path keeps teleoperating with `robot_state_active` False and publish calls that return False,
and tries again; failing entry would stop a robot for a fault in its reporting. A taken path that a retry meets is
such a fault too, since that robot already runs. In a local session a True from a publish call therefore never
reports a record that no reader program can get. In remote mode a server whose reader socket cannot be opened for
such a reason still accepts the records, and `hosted_robot_state()` reads them.

**One default socket path, one owner, and a reader that can name its robot.** A reader that had to know whether a
server or a robot app serves it would not be written once. The cost is that the first program at the path keeps it
and a reader cannot see who answers; the lock file makes the owner unique, the robot that comes second is refused,
and `connect(robot=...)` lets a harness that commands a robot refuse another robot's state.

**Not waiting for a headset is an explicit opt-in.** `wait_for_headset` defaults to True, so a program that does not
set it has the same entry, link bytes and log lines as without the field; a robot app that forgets it still waits and
gets no hint. The alternative, a robot description that implies early entry, would change when an existing robot app's
`step()` first runs. Early entry changes nothing on the wire: the robot app only stops waiting for READY.

**After an early entry the pipeline runs with no tracker data, and the library adds no stop guard.** Every output
reaches the application from the first `step()`. Most retargeters write for absent input: `Se3AbsRetargeter` the pose
at the origin, `GripperRetargeter` an open gripper, the joint and hand retargeters zeros. Only `SO101ClutchRetargeter`,
`EePoseJumpGuard` and `JointStateRetargeter` with its clutch follow the teleop state, so a `teleop_control_pipeline`
does not hold the others back. An application that forwards every output would send the robot there at start. The
application moves the robot only on a deliberate operator input: tracker data present in this step, which it tests
with `is_none` on a source's own output placed among the pipeline's outputs, together with a held control. The robot
state page lists what every retargeter writes for absent input and shows that test where the field is described;
`tests/python/core/retargeting_engine/test_absent_input.py` holds the list.

**LIVE with no headset at the runtime raises instead of waiting.** With `wait_for_headset=False` a LIVE session makes
one `OpenXRSession(..., wait_for_system=False)`; the runtime's no-headset error becomes a `RuntimeError` that names the
three ways out. Waiting would break what the field says, and a warning before every healthy start would be noise.
Starting the OpenXR session later, when a headset arrives, is not built (section 13); the route that works is a
Teleop Session Server on the same machine and remote mode.

**Agreed in HELLO and HELLO_ACK, not by a new protocol number.** A robot app or a Teleop Session Server built without
robot state must see no difference, and a different protocol number is refused. A key that a server built without
robot state ignores, answered only by a server that has a store, gives both ends the same answer without refusing
either.

**The application hands over numbers.** The robot app names a series and passes numbers in the order of its
description file; the library checks the count, adds the names and the reading time, encodes and sends. It names no
socket, port, link message type or encoding, and neither does a reader.

**A description file and three standard shapes.** A new robot needs a file, not library code. Joints use the existing
`JointStateOutputRecord`, where a gripper is one more named joint, so robot state and the retargeting engine's joint
outputs share one record. Status and the description are new FlatBuffers tables in files of their own; no existing
schema changes. Anything else is a JSON record with fields the file declares, carried with a JSON Schema, so neither
end is rebuilt for a new shape. The file is TOML: every supported Python reads it with the standard library, so the
reader and the test environments need no extra package, and the repository's tracker list is TOML too.

**Each series carries its own freshness and delivery.** `TrackerSampleStreamReader` has one age limit for all topics
and keeps no channel metadata; the description is sent once and must never go stale, while an arm's joints go stale in
half a second. So each channel's metadata holds `stale_after_ns` and `delivery`, and the store keeps them. The
description goes in ROBOT_STATE_RECORDS because the link keeps only one unsent payload per newest-only type.

**MCAP records without the MCAP library.** The one MCAP implementation file lives in `deviceio_session`, and
`TrackerSampleStreamWriter` needs an MCAP writer. The publisher and the store read and write the Schema, Channel and
Message records themselves, so they depend on the logger only and can move to another program without
`deviceio_session`. Their tests check the bytes against the MCAP library.

**The robot app's clock offset travels with the data.** Only the robot app PINGs, so the server has no two-way offset
of its own. Each payload carries the robot link's offset; the server sends no PING and `Link` is unchanged. Ages are
then right to half the difference between the two directions' delays once the offset is two-way, and too large, never
too small, until then.

**A stale or unknown reading is None.** A reader that gets a value may act on it, so a read returns None for a record
that is not fresh, while no robot app is connected and while the server cannot be reached; `allow_stale=True` asks for
the record anyway. The store keeps a departed robot app's records, and a series that never goes stale would otherwise
read as fresh for ever.

**A private local socket between a reader program and the server.** Robot state is a few kilobytes some tens of times a
second, so a local connection is enough. The calls of `isaaccapture.robot_state` are the interface; what carries them is
not documented as a format, so it can change without touching a reader. A reader that cannot import the package would be
served by a small bridge program, which is not built, not by a second documented format. A reader and a server of
different package versions do not exchange robot state: the reader refuses a snapshot it cannot read, logs one warning
and reads None.

**A bad robot-state payload does not end the session.** The host drops it and logs it once per robot session. The
headset data on the same link is what keeps the robot moving; a fault in robot state must not stop it.

## 13. Not done yet

- Authentication and TLS on the link; `wss://` on the robot side.
- Device status that plugins report (`PluginDeviceStatusTracker`, e.g. Manus gloves) in `get_status()`.
- Sink data, e.g. haptics, toward the server machine's devices.
- A replay or synthetic Teleop Session Server mode, for headset-free tests of head and hand data over a link.
- Typed exceptions for refusals.
- Remote mode in `examples/`.
- Reconnecting after a lost link; message-channel inputs.
- Trackers with metadata (`TactileTracker`): reading the metadata once it arrives on the stream.
- MCAP recording (`mcap_config`) in remote mode.

The Teleop Session Server without CloudXR (section 7):

- A CloudXR that is alive but does not answer: it can hold the server's loop.
- The headset side in a process or a thread of its own, which the item above and a fault inside the runtime's
  library would need.
- The server starting CloudXR again by itself, and an option that makes the server exit with code 1 on a headset
  failure, for a supervisor that restarts both.
- Ticks that carry "no data" for every tracker while the headset side is down; SAMPLES stop instead, and the robot
  app's own age limit makes the trackers report no data.
- On the robot app side: showing the reason after READY, and telling the server that the robot app waits for a
  headset, so that a server started with `--no-headset` could refuse it at once.
- A CloudXR that is started again in another install folder: the server looks at the folder it was started with.
- A CloudXR that stops and is back with other settings between two checks, one second apart: its environment file
  is read again only after a check that failed.
- The launcher's notices when the server attaches later: a device profile or an environment file that differs is
  not reported then.
- Runs with a real CloudXR (section 11).

Robot state:

- Starting a LIVE session with no headset at the OpenXR runtime (a deferred OpenXR start): entry would return, and a
  helper thread would open the OpenXR session, start the trackers and the plugins when a headset arrives, and hand
  them to `step()`. Before it is built it needs a written hand-over (only the stepping thread touches the plugins, the
  exit stack and the status inventory; the exit order, with a time limit) and a run on a real runtime: how long one
  attempt takes and whether repeating it for hours is clean, how long tracker start-up pauses the loop, whether the
  runtime accepts a session created on one thread and updated on another, and what plugins do with no headset.
- Authentication or encryption of robot state, as of the link.
- Robot state toward the robot app, feedback to the headset's controllers, and a reader on the robot machine in
  remote mode.
- One place per robot name on one machine: each robot answers under its own name, and a harness asks for a robot by
  name. Until it exists, one robot per reader socket path is served and a second one is refused at start
  (section 5). Noted for later; not designed.
- A path option for a robot app that hosts (`XDG_RUNTIME_DIR` moves it), and a reader that can tell a server from a
  robot app or a simulated robot from a real one of the same name.
- The docstrings of the store's C++ binding (`robot_state_bindings.cpp`), which still say "on the server machine".
- A robot app that runs the CloudXR runtime in its own process and hosts robot state: the host adds a Python thread,
  and whether that meets the rule against new Python threads after the CloudXR service has started on Orin
  (`src/core/AGENTS.md`) is not checked. A robot app that starts CloudXR through the launcher runs it in another
  process and is not affected.
- A history of records (the store keeps the newest per series) and a reading time per joint.
- A gripper's position in space (a gripper is its opening, as a named joint) and standard shapes for force and pose.
- A C++ loader of the description file and typed C++ helpers: a C++ robot app builds its record bytes itself.
- FlatBuffers shapes of a robot's own in the description file (the link and the store carry them) and decoding such a
  record through its binary schema.
- Grading the robot app's declared schema against the server's with the schema compatibility check; the reader verifies
  each buffer and decodes by name.
- More than one robot app at a time.
- A bridge program for a reader that cannot import the package (section 12).
- Recording robot state to MCAP, alone or with the headset's data.
- The example on a real robot.
- An agent's commands and their answers, who controls the robot, stop, the handover and camera frames between
  machines are not part of robot state (section 1).
