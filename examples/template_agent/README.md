<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Template agent

A small agent loop around Isaac Capture, written to be read and then copied. A **robot app** reads an arm and
publishes its robot state through the library; a **harness** reads that state, and camera frames when you switch
them on, calls a policy and sends the next action back; the robot app applies it under a few rules. It runs on one
machine with no robot, camera, GPU or headset: the arm is simulated and the cameras can be made up. Beside it,
[`examples/robot_state`](../robot_state/README.md) is the page for robot state alone; this example is the whole loop
with one joints series. Test: `ctest --test-dir build -R template_agent_example_`.

Words: a **reading** is one robot state sample, **fresh** while its robot app is connected and it is not older than
its series allows. A **link message** is one message on a connection, a **camera frame** one picture of one camera,
a **pass** one round of the robot app's or the harness's loop. The **workstation** is the machine the Teleop Session
Server runs on (the library's docs say server machine); programs on it get robot state at its **reader socket**.
The **action connection** is the app's own TCP connection for actions; an **ACTION** is its one kind of link message.

```text
ROBOT MACHINE                                  WORKSTATION
robot app (app)                                Teleop Session Server (library, own process)
  S  arm.read()                     (app)        --no-headset: no CloudXR, no OpenXR
  TeleopSession REMOTE          (library) ====>  keeps the newest reading, stamps T4
     publish_robot_state()      (library)             | reader socket (library)
     stamps T1                                   harness (app, own process)
  A  arm.apply() / arm.hold()       (app)          cameras.newest()           (app)      T2, T3 per camera
     records how old each input was                RobotState.joints("arm")   (library)  T1, T4
        ^                                          policy(arm, frames) -> target (app)
        +-------- ACTION + T1..T4 ---------------  (action connection, app)

camera sender (app: another example) == camera frames ==> camera receiver (app: another example)
  stamps T2                                                stamps T3, decodes into shared GPU memory
                                                             | its local socket + shared GPU memory
                                                           harness: cameras.py reads both, in the harness process
```

Camera frames do not travel through Isaac Capture's library. Actions do not either. Every file here is app code.
**A line that calls Isaac Capture, or reads a field of an object it returned, ends with `# library`** (the first
line of a statement that spans several): `grep -rn "# library$" examples/template_agent/python` lists them all.

## Run it on one machine

```bash
uv pip install -e ./examples/template_agent --no-sources
python -m isaaccapture_examples.template_agent                      # until Ctrl+C
python -m isaaccapture_examples.template_agent --cameras stand-in   # three made-up cameras, still no GPU
python -m isaaccapture_examples.template_agent --duration-s 10 --ages-file ages.jsonl
```

The one command starts a Teleop Session Server (`--no-headset`, a loopback port the system picks, its reader socket
in a temporary folder) and the robot app, runs the harness itself, and ends them all again. It prints (the library's
own lines and each line's time and level are cut here; the last two lines are from a run with `--cameras stand-in`):

```text
[harness] Running without camera frames (no --cameras)
[robot_app] action 0 not applied (no ACTION yet)
action 9 on reading 18; no camera frames
[robot_app] action 10 applied; state_age_s=0.051 state_wait_s=0.020 down_s=0.030
action 9 on reading 18; cam0 frame 16 no picture; cam1 frame 16 no picture; cam2 frame 16 no picture
[robot_app] action 10 applied; state_age_s=0.050 state_wait_s=0.003 cam0_age_s=0.086 cam0_wait_s=0.039 cam1_age_s=0.086 cam1_wait_s=0.039 cam2_age_s=0.086 cam2_wait_s=0.039 down_s=0.047
```

The lines without a name in brackets are the harness's status line, once a second. "action 0" means that the robot
app has taken no ACTION yet. `--ages-file` makes the robot app write one **ages line** per ACTION it took, such as
`{"seq": 1, "applied": true, "reason": "", "state_sequence": 2, "state_age_s": 0.050452614, "state_wait_s": 0.02269132, "down_s": 0.027713973}`.
`reason` says why one was not applied. The command exits with 1 if it sent no ACTION or the robot app ended by itself.

## The files, box by box, and what to replace

| File under `python/isaaccapture_examples/template_agent/` | Its boxes and arrows of the picture (all app) | What it uses of the library |
| --- | --- | --- |
| `robot_app.py` | The robot machine: box S (`arm.read()`, marked `# S`), the session that carries robot state up, box A (`arm.apply()`, `arm.hold()`, marked `# A`) with the rules, and the ages | `load_robot_description`, the description's fields, `TeleopSessionConfig`, `TeleopSession`, `step()`, `publish_robot_state()` |
| `harness.py` | The harness: `cameras.newest()`, `RobotState.joints("arm")`, `policy()`, and the ACTION it builds | `RobotState.connect()`, `refresh()`, `joints()`, and the reading's `positions`, `sequence`, `publish_time_ns`, `receive_time_ns` |
| `action_link.py` | The ACTION arrow: the action connection (`LineLink`), and `input_ages()`, the arithmetic of the ages. A transport of your own keeps what the two loops import from this file: the class `LineLink` with `send()`, `newest()` and `close()`, and `input_ages()`. The loops dial and accept a TCP socket themselves and hand it to `LineLink` (`socket.create_connection()` in `robot_app.py`, `listen()` and `listener.accept()` in `harness.py`), so a transport that is not a TCP socket changes those lines too | nothing |
| `__main__.py` | The one command | starts the library's program `isaaccapture.teleop_session_server`, the Teleop Session Server box, and reads the address it prints |
| `arm.toml` | The robot description: robot `template_arm`, one joints series `arm`, 20 readings a second. The harness reads the robot of one name only, `ROBOT` in `harness.py` or its `--robot` option, so the two names go together | read by the library; the user page `docs/source/teleop/robot_state.rst` has the format |
| `cameras.py`, `stand_in_cameras.py` | Optional: the arrow from the camera receiver into the harness, and made-up cameras in the receiver's place | nothing |

`robot_app.py`, `harness.py` and `action_link.py` are the whole loop; read the two camera files last or not at all.
A **plug point** is a place that you replace with your own part. Replace four things, in this order: `policy()` in
`harness.py`; `arm.toml`, with your arm's joints, limits, speeds and another `robot` name, the same as `ROBOT` in
`harness.py`; `SimulatedArm` (see "Your arm"); and `action_link.py` for a transport of your own (its row says how).

## The two loops

The robot app, `robot_app.run()`, one thread:

1. `load_robot_description(arm.toml)`, then `movable_joints()`: an error, before any session, for a joint of `arm` without `min`, `max` or `max_velocity`, and for a series without `rate_hz`.
2. `TeleopSession(TeleopSessionConfig(mode=SessionMode.REMOTE, remote_endpoint=..., robot_description=..., wait_for_headset=False, pipeline=_NoHumanInput()))`. `pipeline` is required; `_NoHumanInput` is one without sources, because this robot app reads no headset. Entering the session waits up to 60 s for the server.
3. Every pass, a little under 20 a second: `session.step()` (raises `RuntimeError` when the server is lost); `arm.read()`; `session.publish_robot_state("arm", positions, valid=valid)`, which stamps T1; take the newest ACTION that arrived, or dial the harness once a second while there is no connection (the harness listens, so the robot machine opens no port); check that ACTION; hold the arm (tell it to stay where it is, under power) or move it, by the rules under "Your arm"; write the ages line; once a second one log line; wait one full period (`1 / rate_hz`).

The harness, `harness.run()`, one thread:

1. `RobotState.connect(socket_path, robot=robot, auto_refresh=False)`: it does not raise when no server runs, and it reads nothing while a robot of another name is served.
2. Every pass, 10 a second: `cameras.newest()` first, so that a wait in the camera part cannot make the reading old; `robot_state.refresh()`, one snapshot for the pass; `robot_state.joints("arm")`, which is `None` without a fresh reading; accept a robot app that dialed; `policy(arm, frames)`; build the ACTION and `link.send()` it; wait 0.1 s, and with cameras read the camera socket every 5 ms meanwhile ("Cameras", "One thread", says why).

An ACTION is sent in every harness pass that has a fresh reading and a robot app, also on an unchanged reading.
Without a fresh reading none is sent, and the robot app holds the arm when ACTIONs stop coming (its watchdog).

## The ACTION and T1 to T4

An ACTION is one line of JSON. Every time in it is whole nanoseconds. A time key names the machine (`robot`, `ws`
for the workstation, `camera` for the camera sender's machine) and the clock: `mono` is the monotonic clock, which
never goes back and cannot be compared between two machines; `wall` is the wall clock, which chrony steers.

| Key | Meaning | Comes from |
| --- | --- | --- |
| `seq` | the ACTION's number; it starts again at 1 with each harness | harness |
| `robot` | the robot the harness reads (`--robot`) | harness |
| `target` | a position for each joint of `arm`, in the description's order and units | `policy()` |
| `state.sequence` | which reading; the number starts again at 1 with each robot app | `Reading.sequence` (library) |
| `state.sent_robot_mono_ns` | **T1**: the time of the robot app's publish call. Not when the joints were measured (a driver with a slow read passes `time_ns=` to the publish call), not when the bytes left | `Reading.publish_time_ns` (library) |
| `state.received_ws_mono_ns` | **T4**: the reading arrived at the Teleop Session Server | `Reading.receive_time_ns` (library) |
| `cameras.<name>.source`, `.sender_session`, `.sequence` | who offered the camera frame, and which one it is. Each camera has its own T2 and T3: the cameras are not synchronized | the camera receiver |
| `cameras.<name>.sent_camera_wall_ns` | **T2**: the camera sender handed the encoded camera frame to its TCP queue; `null` when the sender's clock is not `realtime`. The picture was taken earlier, so a camera age is too small by that much. The receiver has two nearer times that the template does not carry: `sender_capture_ready_ns`, and the camera frame's own time `sensor_capture_realtime_ns` (the sensor's start of the camera frame on the sender's wall clock, with the flag `sensor_capture_valid`) | the receiver's `sender_tcp_enqueue_ns` |
| `cameras.<name>.received_ws_mono_ns` | **T3**: the camera receiver had read the whole camera frame, before decoding | the receiver's `receiver_rx_payload_done_mono_ns` |
| `sent_ws_mono_ns`, `sent_ws_wall_ns` | the harness's two clocks, read just before the send | harness |

On the workstation the library gives each reading `age_s`, `receive_age_s`, `fresh` and `clock_two_way`, with no
chrony. The template adds what only the robot machine can know: how old each input was when the robot app took the
ACTION that used it, at most one pass after its bytes arrived. An **age** is the time since an input was sent; a
**wait** is how long it lay on the workstation before the ACTION was sent.

| Number | Formula | Do the two machines' clocks have to agree? |
| --- | --- | --- |
| `state_age_s` | the robot's monotonic clock now - T1 | No |
| `state_wait_s` | `sent_ws_mono_ns` - T4 | No. `state_age_s - state_wait_s` is the reading's way up plus the ACTION's way down |
| `<camera>_age_s` | the robot's wall clock now - T2; left out without T2 | No, while the camera sender runs on the robot machine; yes, when it runs on another machine |
| `<camera>_wait_s` | `sent_ws_mono_ns` - T3 | No |
| `down_s`, the ACTION's way down | the robot's wall clock now - `sent_ws_wall_ns` | **Yes: chrony** |

## Two machines

`down_s` is only right when the two wall clocks agree. With chrony, the workstation serves the time and the robot
machine follows it. With the library's `src/core/timesync` tool, both wall clocks keep their offset: the workstation
only measures the other clock. Skip this step where the files in `examples/camera_streamer/argus_sender/deploy` set
chrony up the same way; else install chrony on both machines and give each one file (the paths are Ubuntu's):

```text
# Workstation, /etc/chrony/conf.d/template-agent.conf
allow <robot network>                                    # the robot machine may ask this machine for the time
local stratum 10                                         # serve also without a time source of its own
# Robot machine, /etc/chrony/conf.d/template-agent.conf
server <workstation address> iburst minpoll 2 maxpoll 4
makestep 1.0 3                                           # step a large first offset
```

```bash
sudo systemctl restart chrony   # both machines
chronyc tracking                # robot machine: "Reference ID" names the workstation, "System time" is the offset
# Workstation: one user runs both programs
python -m isaaccapture.teleop_session_server --no-headset --listen tcp://0.0.0.0:<server port>
python -m isaaccapture_examples.template_agent.harness --listen 0.0.0.0:<action port>
# Robot machine
python -m isaaccapture_examples.template_agent.robot_app --endpoint tcp://<workstation address>:<server port> \
    --harness <workstation address>:<action port> --ages-file ages.jsonl
```

Start order is free. The harness runs as the server's user, because the reader socket is closed to other users.
When the harness ends, the robot app logs `Lost the action connection: the peer closed the connection`, holds the
arm (`action 48 not applied (the action connection is down)`) and dials once a second for the next harness.

## Cameras (optional)

`--cameras stand-in` (the one command only) starts made-up cameras: real clock reads, no picture, no GPU. With a
socket path, `--cameras` reads the camera receiver of the camera streamer example, which the template never starts:

```bash
# Robot machine, in <camera streamer folder>: examples/camera_streamer of the ZED sender branch (commit 4deef30fd)
./zed_sender/run.sh --config zed_sender/configs/zed_multi.yaml
# Workstation: the receiver in <camera streamer folder>, then the harness as the receiver's user
./camera_receiver/run.sh camera_receiver/configs/receiver_auto.yaml --host <robot address> --port <camera port>
python -m isaaccapture_examples.template_agent.harness --listen 0.0.0.0:<action port> --cameras <receiver socket path>
```

- **How it works.** `cameras.py` runs inside the harness. It connects to the receiver's local socket (the receiver config's `ipc.socket_path`), asks for every **stream** (the camera frames of one camera, or of one eye, under a name) and maps the receiver's shared GPU memory. The receiver decides the cameras: three ZED cameras give `cam0`, `cam1`, `cam2`; a camera that sends both eyes gives `camN.left` and `camN.right`. The commands above need the ZED sender branch: this repository's own `examples/camera_streamer` has no `zed_sender` and no `receiver_auto.yaml`. Its receiver serves a fixed set of cameras, the streams its config file lists (`./camera_receiver/run.sh --host <robot address> --port <camera port>` reads `camera_receiver/configs/receiver.yaml`: `head.left`, `head.right`, `wrist1`, `wrist2`). By its code that receiver sends every link message and key the reader needs; that command was not run with the reader.
- **What a policy gets.** `frames[name]` is a `CameraFrame` with its times and `frame.gpu`, a CuPy `uint8` array of shape `(height * 3 / 2, width)` in NV12 (the brightness rows, then the colour rows at half height). It is the receiver's own memory, not a copy: valid until the next pass, and written over, with no lock, when five more camera frames of that camera have arrived. `cupy.array(frame.gpu)` makes a GPU copy that stays whole, `cupy.asnumpy(frame.gpu)` a copy in host memory: 86 kB at 320x180, 346 kB at 640x360, per camera and pass.
- **When something is missing.** No receiver, or one that left: one line `Running without camera frames: <reason>` and a new attempt once a second. A camera with no camera frame for 1 s is left out, never given with its last one. Camera frames that reach the harness more than 1 s after the receiver read them are left out too, with one line `Camera frames are left out: they arrive more than 1 s after the receiver read them`; "One thread" below names the cause. No CuPy, or GPU memory that cannot be opened: one line `Camera frames carry their times but no picture: <reason>`, `frame.gpu` is `None`, and every ACTION still names each camera frame and its times. The one command waits up to 10 s for the first camera frames before it starts the robot app.
- **What to install, and what is proven.** For times only, nothing. For pictures, CuPy in the harness's Python, and the harness on the receiver's machine and GPU. The camera streamer's own reader pins `cupy-cuda12x>=13.0,<14` beside `numpy>=1.26,<2`; `isaaccapture` runs in a Python with that CuPy and numpy 1.26, while CuPy beside numpy 2 is not proven. The reader ran against the made-up cameras, and with `tests/python/examples/template_agent/gpu_check.py` on one workstation GPU against the camera streamer's publishing class with real shared GPU memory, never with a real receiver or a camera. Run that check by hand on your workstation first; its `--camera-streamer` folder is that branch's too.
- **One thread.** The camera part shares the harness's one thread. Opening GPU memory for the first time makes one pass long (how long was not measured), and no ACTION is sent meanwhile. A policy must return well inside `--max-reading-age-s`. A policy's first GPU computation on a picture can take seconds, once. The receiver has one sending thread for all its readers, and its send waits on a reader that leaves about 13 `frame` link messages unread (counted on one machine, with link messages of 1,945 bytes). Its other readers, such as the camera streamer's own display, then get nothing: with three cameras, from 0.3 s after that reader's last read at 15 camera frames a second, from 0.15 s at 30. A reader that reads nothing is dropped about 2 s after that, and the harness then connects again. A reader that reads, but too seldom, is never dropped: every reader gets its camera frames later and later, and the harness gets its own more than 1 s late and hands out none. So the harness reads the camera socket every 5 ms while it waits at the end of a pass. It cannot read while the policy runs: keep streams x camera frames a second x the seconds of one policy call below about 13. With three cameras that is a policy call of 0.29 s at 15 a second and of 0.14 s at 30 (computed from the 13, not measured at the edge). Measured to hold, against the camera streamer's publishing class with made-up GPU memory: three cameras at 15 a second with a policy call of 0.25 s, three at 30 with 0.1 s, six streams at 30 with a policy that takes no time. A reader thread in `cameras.py` would take the limit away; the template has none, to stay at one thread.
- **What it relies on.** The receiver's link messages `hello` (`version` 2, `owner`), `subscribe`, `subscribed` and `streams` (per stream `name`, `width`, `height`, `pixel_format`, `gpu_id`, `epoch`, and per **slot**, a piece of its GPU memory that holds one camera frame, `slot`, `handle`, `nbytes`, `shape`, `strides`), `error`, and `frame` (`stream`, `slot`, `seq`, and in `metadata` `session_id`, `sender_wall_clock`, `sender_tcp_enqueue_ns`, `receiver_rx_payload_done_mono_ns`), as read at commit `4deef30fd` of the camera streamer, on that branch. The `epoch` changes when the receiver makes a stream again; the reader then maps its memory again. This repository's receiver sends no `streams` and no `epoch`, and the reader needs neither. The camera streamer calls its receiver and this socket "temporary integration", to be replaced by a shared camera publisher with "a receiver backend for remote sources" (`examples/camera_streamer/camera_receiver/README.md`, "Integration boundary"). The library's camera interface, `isaaccapture.camera`, is meant as the one place applications get camera frames from; it reads the camera plugins of one machine, and the media bridge plugins (`src/plugins/media_bridge/README.md`, off by default) bring the cameras of another machine to it as compressed video. This template does not use them: it reads the camera streamer's receiver.

## Your arm

One plug point: the class `SimulatedArm` in `robot_app.py`. `read()` returns the joint positions in the description's
order, `apply(positions)` commands them, `hold()` tells the arm to stay where it is, under power. The loop calls all
three from its one thread; each must return within one pass. A driver opens its bus in `__init__`. The first call it
gets is `read()`, then `hold()`, which puts a real arm under power; the last is `hold()`; nothing closes it. Replace
`policy` first (the demo policy moves joint 1 as soon as both programs run) and give `arm.toml` another `robot` name,
the only guard against a harness that reads another robot. Give `ROBOT` in `harness.py` the same name, or pass
`--robot`: else the harness reads nothing, and the one command exits with 1. The rules below are in the loop, before
the arm, so they stay when the class is replaced. Limits and speeds come from `arm.toml`; the rest are options.

| Rule | Physical meaning | `reason` in the log and the ages line |
| --- | --- | --- |
| No motion without limits: the robot app does not start when a joint of `arm` has no `min`, `max` or `max_velocity`, or the series has no `rate_hz` | An arm whose file has no limits is not driven at all | an error at the start |
| Joint limits: each target is cut to `[min, max]` of its joint | No target lies past the limits written in the file. An arm that starts outside its limits is walked back inside step by step; until then it is sent to positions that are still outside | none |
| Speed limit: a joint is sent at most `--speed-fraction` (0.2) of its `max_velocity` times one period away from its measured position, and passes are a full period apart (2.0 rad/s in the file: 0.4 rad/s, 0.02 rad or about 1.1 degrees a pass) | A far or wrong target makes the arm walk there, never faster than that speed. The first ACTION cannot jump the arm | none |
| Lost action connection (the peer closed it, sent a line that is not JSON, or sent more than 1 MiB that the loop has not read: a peer that floods is dropped within one pass, and one pass reads the connection at most 32 times, so a peer that sends small pieces cannot hold the loop), or an ACTION that cannot be used (another robot's name, a wrong count of targets, a number that is not finite, a key that is missing or cannot be read, a reading from the future) | The arm is held from the pass that sees it, until a usable ACTION arrives | `the action connection is down`, `no ACTION yet`, `the ACTION is for the robot '<name>'`, `the target is not one finite position for each joint`, `the ACTION cannot be read (<error>)`, `the reading is from the future` |
| Watchdog: the robot app took its newest usable ACTION more than `--watchdog-s` (0.3) ago | When ACTIONs stop coming without the connection closing (a harness that hangs, a silent network, a harness without fresh robot state), the arm keeps walking toward the last target for up to 0.3 s plus one pass (at 0.4 rad/s up to 0.14 rad, about 8 degrees, a joint; never past the target), then it is held | `no ACTION for 0.3 s` |
| Old reading: the reading the target was decided on is older than `--max-reading-age-s` (0.5), measured in every pass on the robot's own clock | The arm does not move on a decision made from a pose older than 0.5 s plus one pass | `the reading is 0.612 s old` |
| A joint that cannot be read (its position is not a finite number) | The arm is held, and the reading is published with that joint marked not valid | `the arm cannot be read` |
| Hold on the way out: Ctrl+C, SIGTERM, a lost server, an error of the loop | The arm is told to hold when the robot app ends in order | an error line, unless a signal ended it |

What the template does **not** have. A real arm needs each of these, and the template proves none:

- **It was never run on an arm.** No rule above is proven on hardware. The limits are only as right as the file.
- **No emergency stop.** Nothing here cuts motor power or sets a brake. Ctrl+C ends a program.
- **"Hold" keeps the arm under power.** It does not cut power. A driver that lets go of position control on hold lets the arm fall.
- **No watchdog outside this program.** The watchdog is a check in the Python loop it guards. If the robot app is killed, hangs, or one driver call does not return, nothing calls `hold()`. A position-controlled arm then goes to its last commanded position and stays; an arm driven by speed or torque keeps moving. The motor controller's own command timeout has to end the motion when commands stop coming.
- **A signal can cut a driver call.** Ctrl+C raises inside the loop, possibly inside `apply()`, between two motors; `hold()` follows at once. A first signal that comes while the robot app is already leaving can cut that last `hold()`.
- **No check of what the arm really did.** No check that the arm reached the position it was sent to, no force, torque or current limit, no reaction to a motor fault, no collision check against the arm itself, the table or a person. The gripper can crush.
- **No acceleration limit and no real-time loop.** The loop sleeps in Python. A late pass is a jerk.
- **No limit on the age of camera frames.** Camera ages are written down, not enforced.
- **No latch after a hold.** When usable ACTIONs return, the arm moves again with no person confirming.
- **Nothing proves an ACTION was decided on this arm's reading.** The guard is the `robot` name alone. Two robots with one name are not told apart.
- **No protection of the action connection.** Whichever program answers at the address given with `--harness` commands the arm. Trusted network or VPN only, as for the Teleop Session Server.
- **One harness and no person.** No takeover, no enable switch, no rule about who may command.
