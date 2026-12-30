<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Teleop Viz

Teleop Viz shows one Isaac Capture input device live. It draws the device in a
browser with [viser](https://viser.studio) and, with `--headset`, on a panel in
the XR headset. `--view` picks what to look at and `--input` picks the device
that feeds it. `--record` writes the session to an MCAP file. `--replay` shows
such a file again with no headset, CloudXR runtime, or device plugin.

| View | Shows | Default input |
| --- | --- | --- |
| `--view hand` | Both hands, the head, and the controllers | `optical` |
| `--view body` | The 24-joint body, the hands, and the head | `pico` |
| `--view gripper` | One gripper target that the input moves, opens, and closes | `controller` |

Coding agents start at [AGENTS.md](AGENTS.md), which has the exact commands
and the check for each. [HARDWARE_MATRIX.md](HARDWARE_MATRIX.md) lists what
has been tested on hardware and what has not.

A replay needs no GPU and no NVIDIA driver. A live run needs the CloudXR
runtime. `--headset` also needs a build with `BUILD_VIZ` on, which configure
turns off when it finds no Vulkan or no CUDA Toolkit.

Each command on this page is followed by a line that says whether it was run,
on which date, and at which commit.

## Install

On a new Ubuntu 24.04 machine, from nothing to the installed example:

```bash
sudo apt-get update
sudo apt-get install -y git curl build-essential cmake clang-format-14 ccache patchelf pkg-config glslang-tools \
    libegl-dev libwayland-dev libx11-dev libxcursor-dev libxext-dev libxi-dev \
    libxinerama-dev libxkbcommon-dev libxrandr-dev
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

git clone https://github.com/NVIDIA/IsaacCapture.git
cd IsaacCapture
cmake -B build
cmake --build build --parallel
cmake --install build

uv venv --python 3.11 --seed .venv
source .venv/bin/activate
uv pip install "isaaccapture[cloudxr,retargeters-lite]==$(cut -d. -f1,2 VERSION)+local" \
    --find-links=./install/wheels/ --reinstall-package isaaccapture
uv pip install -e ./examples/teleop_viz --no-sources
```

Ran 2026-11-25 at `643865d7f` in a bare Ubuntu 24.04 container with no GPU,
with the clone taken from a local copy of that commit. The three replays of
[Watch a generated recording](#watch-a-generated-recording) then ran to `eof`.

These are the steps of
[Build from source](https://nvidia.github.io/IsaacCapture/main/development/build_from_source/index.html)
with the wheel extras this example needs. That page is the reference for the
build flags and for another Python version. In a venv that is already set up
as in [Running an example](../README.md#running-an-example), the last line is
the whole install.

- **Wheel extras.** The example needs `cloudxr` and `retargeters-lite`, and
  the venv they made was 0.65 GB. The `[retargeters,cloudxr,ui]` set of the
  build page holds them too, adds torch, and made a 6.4 GB venv (both
  2026-11-25 at `643865d7f`).
- **Version.** A local build is `X.Y+local`, and `X.Y` is the first two
  numbers of the `VERSION` file, which the `cut` reads.
- **Keep `-e`.** The example looks for device plugins in `install/plugins`
  relative to its own source files, so a copy in `site-packages` finds only
  the plugins in the wheel.
- **viser.** Installed from the repository root, the venv has viser 1.1,
  because the root `pyproject.toml` drops viser's cap on `websockets`, which
  is below the version that CloudXR needs. `uv pip check` then reports that
  viser requires an older `websockets`. That report is expected, so leave the
  versions as they are. A resolve with no override picks viser 0.2, and the
  example runs on both.

## Watch a generated recording

A replay needs nothing but the file, so it is the first thing to try. The
test fixtures write a recording whose values are a function of the frame
number:

```bash
python tests/python/examples/teleop_viz/fixtures.py hand ~/Downloads/teleop_viz/generated_hand.mcap
python -m isaaccapture_examples.teleop_viz --view hand \
  --replay ~/Downloads/teleop_viz/generated_hand.mcap --loop
```

Ran 2026-11-22 at `b88939098`, the replay with `--port 8101` added.

Open the URL that viser prints, <http://localhost:8080> by default. Ctrl+C
stops the run. The terminal shows the following, here from the run on port
8101:

```text
╭────── viser (listening *:8101) ───────╮
│   HTTP      │ http://localhost:8101   │
│   Websocket │ ws://localhost:8101     │
╰───────────────────────────────────────╯
[teleop_viz] start view=hand input=- mode=replay headset=- viser_port=8101
[teleop_viz] frame frame=1 elapsed_s=0.00 hand_left=Y/26 hand_right=Y/26 head=Y controller_left=Y controller_right=Y
[teleop_viz] frame frame=60 elapsed_s=1.00 hand_left=Y/26 hand_right=Y/26 head=Y controller_left=Y controller_right=Y
[teleop_viz] exit frames=145 reason=interrupt
```

`fixtures.py` also takes `body` and `gripper`. All three recordings replay to
the end and exit with reason `eof` (ran 2026-11-22 at `b88939098`).

## Show a live device

A live run needs an OpenXR session, which the CloudXR runtime provides. The
example attaches to a running CloudXR service. If none is running, the
example starts a detached service, which keeps running after the example
exits. Pass `--accept-eula` to accept the CloudXR EULA without a prompt, and
stop that service with `python -m isaaccapture.cloudxr.service stop` (ran
2026-11-22 at `b88939098`).

The service that the example starts does not set up a headset on a USB cable.
For a wired headset, start the service yourself first:

```bash
python -m isaaccapture.cloudxr.service start --accept-eula --setup-oob --usb-local
```

Ran 2026-11-22 at `b88939098`. It needs `adb` and `coturn`, see
[USB-local mode](https://nvidia.github.io/IsaacCapture/main/references/oob_teleop_control.html).
While the headset is asleep and nobody wears it, the service logs that it is
waiting for the headset to wake and does not open the client page. For a
headset on Wi-Fi, follow the
[quick start](https://nvidia.github.io/IsaacCapture/main/teleop/quick_start.html).

Then run one view:

```bash
python -m isaaccapture_examples.teleop_viz --view hand --input optical
python -m isaaccapture_examples.teleop_viz --view body --input pico
python -m isaaccapture_examples.teleop_viz --view gripper --input controller
```

Each of the three started against a CloudXR runtime with no headset attached,
ran 30 frames, and exited 0 (2026-11-22 at `b88939098`). With a PICO 4 Ultra
worn, each showed its device in the browser or on the `--headset` panel
(2026-11-23 at `82dd3730f` and `def637849`). [HARDWARE_MATRIX.md](HARDWARE_MATRIX.md) has the
result for each input.

With the runtime up and no headset connected, a live run starts and shows
nothing. The hand, body, and controller fields of the status line stay
inactive, and the head is drawn only while its pose is valid and tracked.

## Inputs

`--input` defaults to the first input of the view. The gripper view takes
several, as in `--input controller,keyboard,gamepad`. It starts on the first
and switches between them while it runs.

| View | `--input` | Device | Beyond the wheel, it needs | Page |
| --- | --- | --- | --- | --- |
| hand | `optical` | Headset hand tracking (PICO, Quest) | A connected headset | [optical](inputs/optical.md) |
| hand | `manus` | Manus gloves | Plugin `manus_hand_plugin`, Manus SDK | [manus](inputs/manus.md) |
| hand | `wuji` | Wuji glove | Plugin `wuji_glove_plugin`, wuji SDK | [wuji](inputs/wuji.md) |
| hand | `haptikos` | Haptikos gloves | Plugin `haptikos_hands_plugin`, Haptikos SDK | [haptikos](inputs/haptikos.md) |
| hand | `sharpa` | Sharpa AvatarExo glove | Plugin `avatar_hand_plugin`, avatar-sdk | [sharpa](inputs/sharpa.md) |
| hand | `synthetic` | Hands synthesized from the controllers | Plugin `controller_synthetic_hands` | [synthetic](inputs/synthetic.md) |
| body | `pico` | PICO Motion Trackers | A connected PICO headset with trackers | [pico](inputs/pico.md) |
| body | `noitom` | Noitom mocap suit, through Axis Studio | Plugin `noitom_mocap` | [noitom](inputs/noitom.md) |
| body | `xsens` | Xsens MVN suit, through MVN Studio | Plugin `xsens_full_body` | [xsens](inputs/xsens.md) |
| gripper | `controller` | XR controller, the trigger closes | A connected headset | [controller](inputs/controller.md) |
| gripper | `hand` | Tracked hand, a pinch closes | A connected headset | [controller](inputs/controller.md) |
| gripper | `vive-tracker` | VIVE Ultimate Tracker | Plugin `vive_se3_tracker`, VIVEHub | [vive-tracker](inputs/vive-tracker.md) |
| gripper | `controller-se3` | Controller grip pose as an SE3 tracker | Plugin `controller_se3_tracker` | [controller-se3](inputs/controller-se3.md) |
| gripper | `keyboard` | Keys in the terminal | A terminal | [keyboard](inputs/keyboard.md) |
| gripper | `spacemouse` | 3Dconnexion SpaceMouse | A udev rule | [spacemouse](inputs/spacemouse.md) |
| gripper | `gamepad` | Gamepad | Nothing on a desktop session | [gamepad](inputs/gamepad.md) |

The wheel holds the `gamepad` and `spacemouse` plugins. Every other plugin
comes from `cmake --install build`, which puts it in `install/plugins`. The
example searches that directory when it runs from a source checkout, and
`--plugin-dir DIR` adds another. When a plugin is missing, the run exits with
status 2 and a message that names the plugin and how to build it.

The body view also draws hands. `--hand-input` picks the hand input that
feeds them, `optical` by default, and `--hand-input none` leaves them out.

## What the browser shows

- **Hand view.** The left hand is green and the right hand is blue, with
  joints as points and bones as lines. The head is a set of axes. Each
  controller is a point at its grip pose and a point at its aim pose.
- **Body view.** The body is orange. The ground grid sits at the lowest valid
  joint.
- **Gripper view.** The gripper is a wireframe at the target, red when closed
  and green when open, inside a grey workspace box. The controller or hand
  that places the target is drawn too.
- **Text.** The side panel names what is drawn, for example
  `left hand: 26 joints` or `input: keyboard (no data)`. With several gripper
  inputs, an `Input` control switches between them.

An inactive tracker, an invalid joint, and a bone with an invalid end are
hidden. The camera aims at the subject when it is first drawn. After that
the mouse has the camera, until the subject has gone further from that spot
than the camera stood from it. The camera then aims at the subject again.

An incremental gripper input (`keyboard`, `spacemouse`, `gamepad`) moves the
target at the rate it commands. The target starts at the centre of the
workspace box and stops at its faces. `--workspace` sets the box, and
[Headset panel](#headset-panel) gives the default of a `--headset` run. An absolute
input (`controller`, `hand`, an SE3 tracker) puts the target where the device
is. A switch between inputs never moves the target's pose. The opening follows
the grip state of the input that takes over.

## What the status line shows

The status line is the only thing on stdout. The viser box and the logs go to
stderr. A `start` line comes first, then a `frame` line for frame 1 and for
every 60th frame (`--status-every`), then an `exit` line.

In the text form, `Y` is true, `-` is false or absent, and `hand_left=Y/26`
means the left hand is active with 26 valid joints. `--status json` writes
the same events as one JSON object per line:

```json
{"event": "start", "view": "hand", "input": null, "mode": "replay", "headset": false, "viser_port": 8101}
{"event": "frame", "frame": 45, "elapsed_s": 0.025, "view": {"hand_left": {"active": true, "joints_valid": 26}, "hand_right": {"active": false, "joints_valid": 0}, "head": true, "controller_left": true, "controller_right": true}}
{"event": "exit", "frames": 300, "reason": "eof"}
```

| View | Fields of a `frame` line |
| --- | --- |
| hand | `hand_left`, `hand_right` (`active`, `joints_valid` of 26), `head`, `controller_left`, `controller_right` |
| body | `body` (`active`, `joints_valid` of 24), `hand_left`, `hand_right`, `head` |
| gripper | `mode` (the input in control), `modes`, `target` (`position`, `orientation_xyzw`, `opening` from 0 closed to 1 open), `input_active` |

`input` in the `start` line is null in a hand or body replay, which reads the
same channels for every input.

| Exit `reason` | The run stopped because |
| --- | --- |
| `eof` | The replay reached the end of the file |
| `frames`, `duration` | `--frames` or `--duration` ran out |
| `interrupt` | You pressed Ctrl+C |
| `headset_closed` | The XR session of `--headset` asked to close |

## Flags

`python -m isaaccapture_examples.teleop_viz --help` prints every flag and the
input tables. The ones you reach for first:

| Flag | Effect |
| --- | --- |
| `--frames N`, `--duration S` | Stop after N frames or S seconds |
| `--fps HZ` | Frame rate of the loop. The default is 60 live and the recording's own rate in a replay. 0 runs unpaced |
| `--status text\|json`, `--status-every N` | Format and rate of the status line |
| `--host`, `--port` | viser bind address and port, `0.0.0.0` and 8080 by default. `--host 127.0.0.1` keeps the view local |
| `--plugin-dir DIR` | Another directory to search for device plugins |
| `--hand-frame upright` | Draw each hand on its wrist, fingers up, for gloves that report no wrist pose in the world |
| `--side left\|right` | Gripper view. The controller or hand that places the target |
| `--collection-id ID` | Gripper view. The collection that an SE3 tracker input reads |
| `--accept-eula`, `--no-launch-cloudxr-runtime` | CloudXR launcher flags. The second uses the OpenXR runtime already configured in the process |

If the port is taken, viser 1.1 binds the next free port. The `viser_port`
field and the viser box both show the port it bound.

## Record and replay

`--record FILE` also writes the live session to an MCAP file and creates the
directory if needed. `--replay FILE` shows a recording and stops at its end.
`--loop` starts it over.

```bash
python -m isaaccapture_examples.teleop_viz --view hand \
  --record ~/Downloads/teleop_viz/hands.mcap --frames 60
python -m isaaccapture_examples.teleop_viz --view hand \
  --replay ~/Downloads/teleop_viz/hands.mcap
```

Recordings of hands, a gripper, and a body, made with a worn PICO 4 Ultra,
replayed to `eof` with the data in them (2026-11-23 at `82dd3730f` and `def637849`). Ctrl+C on
a `--headset` run can leave one frame more in the recording than the `exit`
event counts: the interrupt lands while the loop waits for the headset,
after the frame was recorded.

A recording of a person is human motion data. Keep it out of the repository,
for example in `~/Downloads/teleop_viz/`.

A hand or body replay ignores `--input`. A gripper replay reads the channels
of the inputs you name, so pass the `--input` and `--collection-id` that the
recording was made with. A replay that finds no data for the view still runs
to `eof`, with the fields inactive and a `data not found` warning on stderr.

A replay advances by the recording's own frame period on every frame, so a
recorded keyboard, SpaceMouse, or gamepad moves the gripper along the same
path at any `--fps`. A recording holds what the devices sent. A Tab press is
in it, and a switch made with the browser's Input control is not. With
`--loop` the gripper target starts each pass from the centre of the
workspace, and a grip toggle keeps the state it ended the last pass in.

## Headset panel

`--headset` also shows the view on a panel in the XR headset. It works in a
live run only. It needs an Isaac Capture wheel built with `-DBUILD_VIZ=ON` and
a working cupy, for example `pip install cupy-cuda12x` for CUDA 12. When one
is missing, the run exits with status 2 and names it.

```bash
python -m isaaccapture_examples.teleop_viz --view hand --headset
```

Against a CloudXR runtime with no headset attached, a `--headset` run created
the XR session, shared it with tracking, submitted and rendered 30 frames
without error, and exited 0
(2026-11-22 at `b88939098`). On a PICO 4 Ultra and a Quest 3 the panel was
clear and stable, and the loop ran at 55 to 57 Hz and at 71 Hz (2026-11-23 at
`82dd3730f` and `def637849`).

The panel is a 1024 by 768 picture of the same scene, with the labels in a
band along the bottom. The hand and gripper views are drawn as seen from the
head: the camera looks from the head's position toward the hands or the
gripper, so what is further ahead is higher in the picture and the
operator's right is on the right. Turning around does not change the
picture, and turning the head alone does not either. The body view is drawn
from behind the operator, above and to their right, and turns with the way
the head faces. The headset's frame rate paces the loop, so `--fps`
has no effect.

| Flag | Effect |
| --- | --- |
| `--panel-anchor head\|world` | `head` keeps the panel in front of the head. `world` leaves it in front of where the head was when it first moved. Default `head` |
| `--panel-distance M` | Metres from the head to the panel, 0.9 by default |
| `--panel-width M` | Width of the panel in metres, 0.6 by default |
| `--xr-wait S` | Seconds to wait for the headset to connect, 60 by default. 0 does not wait and a negative value waits until Ctrl+C |

A `--headset` run tracks in the panel's XR session, and the two sessions
measure from different origins. Without `--headset` a pose is measured from
the floor. With it, a pose is measured from where the head was when the
session started, so a controller at chest height reads about `y = -0.4` and
not `y = 1.2` (seen on a PICO 4 Ultra, 2026-11-23). The hand and body views
draw the same either way. The gripper view moves its default workspace box
to match, to `-0.4 -0.9 -0.75 0.4 -0.1 -0.05`. A recording made with
`--headset` keeps the head origin, so replay it with that `--workspace`.

With no headset connected the runtime reports one fixed head pose. A `world`
panel waits for a head pose that moved before it settles, so it ends up in
front of the person and not in front of that placeholder.

On an Ubuntu x86_64 workstation with two RTX 6000 Ada cards, drawing the
panel picture of a two-hand scene took 0.76 ms median and 0.86 ms at the 95th
percentile over 180 samples, and the cupy upload took 1.3 ms (2026-11-22).

## Tests

The venv of [Install](#install) has no pytest, so add it first:

```bash
uv pip install pytest
(cd tests/python/examples/teleop_viz && python -m pytest -q)
```

Ran 2026-11-25 at `643865d7f`. It reported `278 passed` on a workstation with
an NVIDIA GPU, and `275 passed, 3 skipped` in a container with no GPU, where
`test_headset_panel_gpu.py` skips.

```bash
ctest --test-dir build -R teleop_viz
```

CTest runs the same files, one test per file, and all passed on the
workstation (2026-11-25 at `643865d7f`). The build registers them only with
`BUILD_VIZ` on. In the container, where configure turned `BUILD_VIZ` off,
this command reported `No tests were found`.
