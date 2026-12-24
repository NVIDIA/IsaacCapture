<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Teleop Viz, agent playbook

Use this page when a user asks to see an Isaac Capture input device, for
example "show my hands". It gives the command for each device and the field
of the status line that proves the command worked. Run every command from
the repository root, in the venv that has the example installed.
[Install](README.md#install) has every command from a new machine to that
venv, in one block.

`P` below stands for `python -m isaaccapture_examples.teleop_viz`.

## How to run it as an agent

- Add `--status json`. Stdout then holds one JSON object per line and nothing
  else. The viser box and the logs go to stderr. The one exception is a live
  run that has to start the CloudXR service before the CloudXR EULA has been
  accepted: the service asks on stdout and waits on stdin. See "Before a live
  run".
- A run prints a `start` event, a `frame` event for frame 1 and every 60th
  frame, and an `exit` event. `--status-every N` changes the rate.
- For a check, add `--frames N` or `--duration S` so that the run ends. For a
  user who wants to watch, leave the run going and give them the URL from the
  viser box. Ctrl+C ends it with reason `interrupt`.
- A run that a script starts in the background with `&` ignores SIGINT. End
  it with `--duration S`, or with SIGTERM, which gives exit status 143 and no
  `exit` event. Stop every viewer you started, or tell the user which ones
  you left running and on which port.
- Pass a free `--port`. The default is 8080. If the port is taken, viser 1.1
  binds the next free port. Read the port from the `viser_port` field of the
  `start` event, not from your own flag.
- Exit status 0 is a finished run. Exit status 2 is a usage error, with the
  cause on the last line of stderr. Exit status 1 is a failed headset panel,
  or a live run that had to start the CloudXR service while the EULA was not
  accepted.

## Run the device-free check first

The check needs no headset, no CloudXR runtime, no plugin, and no GPU. It
proves that the install, the pipeline, the viser server, and the status line
work. A replay is the only device-free source: every `--input`, `synthetic`
included, reads a live device.

```bash
python tests/python/examples/teleop_viz/fixtures.py hand ~/Downloads/teleop_viz/generated_hand.mcap
python -m isaaccapture_examples.teleop_viz --view hand \
  --replay ~/Downloads/teleop_viz/generated_hand.mcap \
  --status json --status-every 45 --fps 0 --host 127.0.0.1 --port 8101 2>/dev/null | tail -n 1
```

Ran 2026-11-22 at `b88939098`, and 2026-11-25 at `643865d7f` in a container
with no GPU. `fixtures.py` creates the folder. The check passes when the last
line is:

```json
{"event": "exit", "frames": 300, "reason": "eof"}
```

With `--fps 0` the check ends in under a second, so it leaves no page to
open. To look at the picture, replace `--fps 0` with `--loop` and open the
port in the `start` event.

The recording changes with the frame number, so the `frame` events also show
that the view reads real data. Drop `| tail -n 1` to see them:

| View | `fixtures.py` argument | Frame 45 | Frame 90 |
| --- | --- | --- | --- |
| hand | `hand` | `hand_right.active` is false | `hand_left.joints_valid` is 24 |
| body | `body` | `body.active` is false | `body.joints_valid` is 22 |
| gripper | `gripper` | `target.opening` is 0.0 | `target.opening` is 1.0 |

The body and gripper rows use the same two commands with `body` or `gripper`
in place of `hand`, in the file name too. All three ran 2026-11-22 at
`b88939098`.

## Pick the command

A live run needs the CloudXR runtime, and any hand, body, or controller data
needs a person wearing the headset. See the next section before you run one.

| The user wants to see | Command | Proof in a `frame` event |
| --- | --- | --- |
| Hands from the headset | `P --view hand --input optical` | `hand_left.active` or `hand_right.active` is true and `joints_valid` is above 0 |
| Hands from gloves | `P --view hand --input manus`, or `wuji`, `haptikos`, `sharpa` | The same fields |
| Hands made from the controllers | `P --view hand --input synthetic` | The same fields, and `controller_left` or `controller_right` is true |
| The body, PICO Motion Trackers | `P --view body --input pico` | `body.active` is true and `body.joints_valid` is above 0 |
| The body, Xsens suit | `P --view body --input xsens --hand-input none` | `body.joints_valid` is 22, because MVN tracks no hand joints |
| The body, Noitom suit | `P --view body --input noitom` | `body.active` is true |
| A gripper on the controller | `P --view gripper --input controller` | `input_active` is true and `target.position` changes between events |
| A gripper on the hand | `P --view gripper --input hand` | The same fields |
| A gripper on the keyboard | `P --view gripper --input keyboard` | `target.position` changes while a move key is down, and `target.opening` flips when K is pressed |
| A gripper on a SpaceMouse or gamepad | `P --view gripper --input spacemouse`, or `gamepad` | `input_active` is true |
| A gripper on a VIVE tracker | `P --view gripper --input vive-tracker --collection-id vive_tracker_<serial>` | `input_active` is true |
| The same view in the headset | Add `--headset` | `headset` is true in the `start` event |
| A recording | Add `--record FILE`, then `P --view <view> --replay FILE` | The replay exits with reason `eof` and the fields are active |

Each `--input` name has a page in [inputs/](inputs/) with the hardware, the
build step, and what to expect. The gripper input `hand` is on the
`controller` page. `--side left` moves a gripper input to the
left controller or hand. `--input controller,keyboard` lists several gripper
inputs. The run starts on the first, and `mode` names the one in control.

On 2026-11-22 at `b88939098` these commands started against a CloudXR runtime
with no headset attached, ran 30 frames, and exited 0: `optical`,
`synthetic`, `pico`, the `xsens` row, and the gripper inputs `controller`,
`hand`, `keyboard`, `spacemouse`, `gamepad`, and `controller-se3`. The
keyboard moved the target in a pseudo-terminal. On 2026-11-23 at `82dd3730f` and
`def637849`, with a PICO 4 Ultra worn, the proof column was seen for `optical`,
`synthetic`, `manus`, `pico`, the gripper inputs `controller`, `hand`, and
`keyboard`, `--headset`, and the recording row. `optical`, `controller`,
and `--headset` were seen on a Quest 3 too. On 2026-11-25 at `212f6cf25` and
`04a9e4f01` the proof column was seen for `wuji`, with one right glove.
`haptikos`, `sharpa`, `noitom`, and `vive-tracker` were not built.
[HARDWARE_MATRIX.md](HARDWARE_MATRIX.md) holds the results.

## Before a live run

1. Check the runtime:

   ```bash
   python -m isaaccapture.cloudxr.service status
   ```

   Ran 2026-11-22 at `b88939098`, with no service up. It reported the
   CloudXR runtime as `not running` and exited with status 1.

2. If no runtime is running, a live run starts a detached CloudXR service,
   which keeps running after the example exits. Tell the user. Pass
   `--accept-eula` only when the user has accepted the CloudXR EULA. Stop the
   service with `python -m isaaccapture.cloudxr.service stop` (ran 2026-11-22
   at `b88939098`).
3. For a headset on a USB cable, the service must be started before the
   example, with
   `python -m isaaccapture.cloudxr.service start --accept-eula --setup-oob --usb-local`.
   That command needs `adb` and `coturn`. Ran 2026-11-22 at `b88939098`.
4. Ask the user to put the headset on. While the headset is asleep, the
   service logs that it is waiting for the headset to wake and does not open
   the client page.

When you hand a setup over, tell the user these three things about a live
run:

- It may start a detached CloudXR service that keeps running after the
  example exits, and `python -m isaaccapture.cloudxr.service stop` stops it.
- The CloudXR EULA is theirs to accept.
- With no headset worn, every field is inactive. That is not a bug.

## Known failures and their fix

| What you see | Cause | Fix |
| --- | --- | --- |
| A live run prints `frame` events with every `active` false and `head` false | No headset is connected, or nobody wears it. A runtime with no headset gives a session with no device data | Follow "Before a live run". This output alone is not a bug |
| Exit 1 after `Accept NVIDIA CloudXR EULA? [y/N]`, with a `start` event and no `exit` event | The run had to start the CloudXR service, the EULA was not accepted, and stdin is not a terminal. No service was started | Ask the user. Pass `--accept-eula` only when they have accepted |
| `uv pip check` reports that viser requires `websockets` below 17 | The repository root drops that cap so that viser 1.1 and CloudXR share one venv | Nothing. Do not downgrade viser |
| `No module named pytest` | The venv of the install has no pytest | `uv pip install pytest` |
| `ctest --test-dir build -R teleop_viz` reports `No tests were found` | The build registers these tests only with `BUILD_VIZ` on, and configure turned it off | Run them with pytest, see "Tests" in the README |
| Exit 2, `--input X needs the plugin 'Y', which is not installed` | The plugin is not in the wheel and not in `install/plugins` | Do what the message says after "To get it", then `cmake --install build`. Or pass `--plugin-dir DIR` |
| The same error after a build, with the example installed without `-e` | The example finds `install/plugins` relative to its source files | Reinstall with `-e`, or pass `--plugin-dir install/plugins` |
| Warning `stdin is not a terminal: the keyboard stays inactive` | `--input keyboard` reads keys from the terminal of the run. A pipe is not a terminal | Have the user run the command in their terminal, or run it in a pseudo-terminal |
| Exit 2, `--input vive-tracker needs --collection-id vive_tracker_<serial>` | Each tracker has its own collection | Read the id from `$XDG_RUNTIME_DIR/vive_se3_collections.txt` while the plugin runs |
| Exit 2, `--input takes one SE3 tracker per run` | `vive-tracker` and `controller-se3` share `--collection-id` | List one of them |
| Exit 2, `--headset needs isaaccapture.viz` or `needs a working cupy` | The wheel was built without `-DBUILD_VIZ=ON`, or cupy does not match CUDA | Install a wheel built with `-DBUILD_VIZ=ON`. Install cupy, for example `pip install cupy-cuda12x` |
| Exit 2, `--headset shows a live session` | `--headset` and `--replay` together | Drop one |
| Exit 1, `teleop_viz: the headset panel ...` on stderr | The XR display session did not open, or stopped | Check that the runtime is up. `--xr-wait -1` waits for the headset until Ctrl+C |
| Exit 2, `--replay FILE: no such file`, or `is not a readable MCAP file` | Wrong path, or the file is not MCAP | Fix the path |
| A replay exits `eof` with every field inactive and `data not found` on stderr | The file holds no channel for this view or input | Use the `--view`, `--input`, and `--collection-id` of the recording |
| The browser shows nothing at the port you passed | The port was taken and viser bound the next one | Open the port in the `viser_port` field of the `start` event |
| `body.joints_valid` is 22 with `--input xsens` | MVN has no finger tracking | Nothing. 22 of 24 is correct |
| The `manus` plugin logs `LIBUSB_ERROR_ACCESS` and then `No license found` | The udev rule for the dongle is not installed | The user runs `src/plugins/manus/install_udev_rules.sh` once on the host and replugs the dongle. It needs root, so do not run it yourself |
| `--input wuji` runs and the plugin never logs `connected` | The scan does not reach the glove: the host port has no address in the glove's subnet, or a firewall drops the replies | See "Network" in [inputs/wuji.md](inputs/wuji.md). The firewall rule needs root, so give the command to the user |
| With `--headset`, `target.position` has a negative `y` | A `--headset` run measures from the head, not from the floor | Nothing. See "Headset panel" in the README |
| The SpaceMouse stays inactive | `/dev/hidraw*` is root-only | The user runs `src/plugins/spacemouse/install_udev_rules.sh` once on the host and replugs the device. It needs root, so do not run it yourself |
| The gamepad stays inactive over SSH | No local seat grants access to the device | The user adds their account to the `input` group |

Seen on 2026-11-22 at `b88939098`: the live run with nothing active, the
missing-plugin error, the two SE3 tracker errors, `--headset` with
`--replay`, the two `--replay` file errors, the replay with no data, and the
taken port. Seen on 2026-11-23 at `82dd3730f` and `def637849`: the `manus`
udev row and the negative `y` row. Seen on 2026-11-25 at `212f6cf25`, with
the SDK's own scan and not with the example: the `wuji` row. Seen on
2026-11-25 at `643865d7f`, in a container with no GPU: the EULA, `uv pip
check`, pytest, and CTest rows. The other rows come from the code and the
plugin READMEs and were not reproduced.

## If you change the example or these docs

- Stdout carries the status line only. Send everything else to a logger
  under `isaaccapture.examples.teleop_viz` or to stderr.
- Write a result in [HARDWARE_MATRIX.md](HARDWARE_MATRIX.md) only after
  someone observed it, with the date and the commit. A cell that nobody has
  checked says `wired, not verified`.
- A recording of a person is human motion data. Keep it out of the
  repository, for example in `~/Downloads/teleop_viz/`.
- Run the tests as in [Tests](README.md#tests).
