<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Teleop Viz hardware matrix

One row per `--input`. A cell holds a result that someone observed, with its
date and commit. `wired, not verified` means the code path exists and nobody
has checked it on that hardware.

On 2026-11-23 a person wore a PICO 4 Ultra and then a Quest 3, each on a USB
cable, and looked at every result below that names a headset. On 2026-11-25
the same person wore the PICO 4 Ultra with a Wuji glove. The other inputs
have had no device data.

## Live inputs

The columns are:

- **Starts without the device.** The command ran against a CloudXR runtime
  with no headset attached. The runtime gives a headless OpenXR session, so
  no device data flows.
- **Desktop.** The device drives the view in the browser.
- **Headset.** The same with `--headset`, seen on the panel by a person
  wearing the headset. A `--headset` run also serves the browser view, and
  the Desktop cell stays unverified unless someone looked at it.

| View | `--input` | Starts without the device | Desktop | Headset |
| --- | --- | --- | --- | --- |
| hand | `optical` | 30 frames, exit 0 (2026-11-22, `b88939098`) | PICO 4 Ultra: both hands at 26 joints followed the person, 60 Hz (2026-11-23, `82dd3730f`) | PICO 4 Ultra: panel clear and stable with `--panel-anchor head` and `world`, 55 to 57 Hz (2026-11-23, `82dd3730f`). Quest 3: the same with `head`, 71 Hz (2026-11-23, `def637849`). Quest 3: the picture is drawn from the head and stayed the same while the person turned around (2026-11-23, `864b73213`) |
| hand | `manus` | Without the udev rule the plugin logged `LIBUSB_ERROR_ACCESS` and found no license (2026-11-23, `def637849`) | wired, not verified | PICO 4 Ultra, two Metaglove Pro Haptics: the fingers on the panel matched the gloves, both hands at 26 joints, 57 Hz (2026-11-23, `def637849`) |
| hand | `wuji` | With the glove unreachable the plugin started, found no glove, and the run drew the headset's own hand tracking (2026-11-23, `def637849`) | PICO 4 Ultra, one right glove on Ethernet: the right hand in the browser followed the glove, 21 joints, 60 Hz (2026-11-25, `04a9e4f01`). The browser of a `--headset` run showed it together with the panel (2026-11-25, `d2d1bda27`) | PICO 4 Ultra, one right glove on Ethernet: the fingers on the panel followed the glove, right hand at 21 joints, 52 Hz (2026-11-25, `212f6cf25`) |
| hand | `haptikos` | Plugin not built. Missing-plugin error, exit 2 (2026-11-22, `b88939098`) | wired, not verified | wired, not verified |
| hand | `sharpa` | Plugin not built. Missing-plugin error, exit 2 (2026-11-22, `b88939098`) | wired, not verified | wired, not verified |
| hand | `synthetic` | 30 frames, exit 0, plugin started (2026-11-22, `b88939098`) | wired, not verified | PICO 4 Ultra: both hands at 26 joints followed the controllers, 56 Hz (2026-11-23, `def637849`) |
| body | `pico` | 30 frames, exit 0 (2026-11-22, `b88939098`) | wired, not verified | PICO 4 Ultra with Motion Trackers: the body at 24 joints followed the person, with the hands, 54 Hz (2026-11-23, `def637849`) |
| body | `noitom` | Plugin not built. Missing-plugin error, exit 2 (2026-11-22, `b88939098`) | wired, not verified | wired, not verified |
| body | `xsens` | 30 frames, exit 0, plugin started, with `--hand-input none` (2026-11-22, `b88939098`) | wired, not verified | wired, not verified |
| gripper | `controller` | 30 frames, exit 0 (2026-11-22, `b88939098`) | PICO 4 Ultra: the target followed the right controller, and the trigger closed and opened it (2026-11-23, `82dd3730f`) | PICO 4 Ultra and Quest 3: the same on the panel, with the target in the workspace box (2026-11-23, `def637849`) |
| gripper | `hand` | 30 frames, exit 0 (2026-11-22, `b88939098`) | wired, not verified | PICO 4 Ultra: the target followed the right wrist, and a pinch closed and opened it (2026-11-23, `def637849`) |
| gripper | `vive-tracker` | Plugin not built. Missing-plugin error, exit 2 (2026-11-22, `b88939098`) | wired, not verified | wired, not verified |
| gripper | `controller-se3` | 30 frames, exit 0, plugin started (2026-11-22, `b88939098`) | wired, not verified | wired, not verified |
| gripper | `keyboard` | 30 frames, exit 0 (2026-11-22, `b88939098`) | Typed by a person in a terminal: the keys moved and turned the target, it stopped at the box faces, K closed and opened it, and Tab switched to `controller` and back with the target held (2026-11-23, `def637849`) | wired, not verified |
| gripper | `spacemouse` | 30 frames, exit 0, plugin started, no device plugged in (2026-11-22, `b88939098`) | wired, not verified | wired, not verified |
| gripper | `gamepad` | 30 frames, exit 0, plugin started, no device plugged in (2026-11-22, `b88939098`) | wired, not verified | wired, not verified |

`--view gripper --input controller,keyboard,gamepad` also ran 30 frames and
exited 0 (2026-11-22, `b88939098`). Each of these runs wrote pure JSON on
stdout with `--status json`.

## Runs that need no device

| What | Result |
| --- | --- |
| Replay of a generated recording, `--view hand`, `body`, and `gripper` | Each runs 300 frames and exits 0 with reason `eof` (2026-11-22, `b88939098`) |
| Test suite, `cd tests/python/examples/teleop_viz && python -m pytest -q` | `278 passed`, and `275 passed, 3 skipped` with no GPU (2026-11-25, `643865d7f`) |
| `--headset` against a CloudXR runtime with no headset attached | XR session created and shared with tracking, 30 frames submitted and rendered without error, exit 0, with `--panel-anchor head` and `world`. The runtime has no headset to show them on. Ctrl+C ended a longer run with reason `interrupt` (2026-11-22, `b88939098`) |
| Headset panel GPU path, offscreen (Pillow image, cupy upload, quad layer, render, readback) | Test passes (2026-11-22, `b88939098`) |
| Live `--record` with a worn headset, then `--replay` | Hand, gripper, body, and Manus recordings each replayed to `eof` with the data in them. The gripper replay printed the same status as the live run (2026-11-23, `82dd3730f` and `def637849`). Wuji recordings with and without `--headset` did the same (2026-11-25, `212f6cf25` and `04a9e4f01`) |
| `--replay` of a live Manus recording, watched in the browser | A person watched the replay and the hands looked right (2026-11-30, `f31563ae8`) |
| Ctrl+C on a live run | Every run ended with reason `interrupt` and exit status 0, and its plugin stopped with it. A `--headset` recording held one frame more than the `exit` event counted (2026-11-23, `def637849`) |

## Machine

Ubuntu x86_64 workstation, two RTX 6000 Ada cards, source build with
`BUILD_VIZ=ON`, Python 3.12. A PICO 4 Ultra and a Quest 3 were connected
over USB, one at a time. The CloudXR service was started with
`python -m isaaccapture.cloudxr.service start --accept-eula --setup-oob --usb-local`.
The Wuji glove was on a second Ethernet port of the workstation.

## Add a result

Run the command from the input's page in [inputs/](inputs/) on the hardware.
Replace the cell with what you saw, the date, and the short commit of the
checkout. Leave `wired, not verified` in every cell that you did not check.
