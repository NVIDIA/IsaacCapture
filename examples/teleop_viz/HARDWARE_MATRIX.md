<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Teleop Viz hardware matrix

One row per `--input`. A cell holds a result that someone observed, with its
date and commit. `wired, not verified` means the code path exists and nobody
has checked it on that hardware.

No input has been run with a person wearing the headset. No hand, body,
controller, glove, tracker, gamepad, or SpaceMouse data has flowed through
the example, and nobody has seen the panel in a headset.

## Live inputs

The columns are:

- **Starts without the device.** The command ran against a CloudXR runtime
  with no headset attached. The runtime gives a headless OpenXR session, so
  no device data flows.
- **Desktop.** The device drives the view in the browser.
- **Headset.** The same with `--headset`, seen on the panel by a person
  wearing the headset.

| View | `--input` | Starts without the device | Desktop | Headset |
| --- | --- | --- | --- | --- |
| hand | `optical` | 30 frames, exit 0 (2026-11-22, `b88939098`) | wired, not verified | wired, not verified |
| hand | `manus` | Plugin not built. Missing-plugin error, exit 2 (2026-11-22, `b88939098`) | wired, not verified | wired, not verified |
| hand | `wuji` | Plugin not built. Missing-plugin error, exit 2 (2026-11-22, `b88939098`) | wired, not verified | wired, not verified |
| hand | `haptikos` | Plugin not built. Missing-plugin error, exit 2 (2026-11-22, `b88939098`) | wired, not verified | wired, not verified |
| hand | `sharpa` | Plugin not built. Missing-plugin error, exit 2 (2026-11-22, `b88939098`) | wired, not verified | wired, not verified |
| hand | `synthetic` | 30 frames, exit 0, plugin started (2026-11-22, `b88939098`) | wired, not verified | wired, not verified |
| body | `pico` | 30 frames, exit 0 (2026-11-22, `b88939098`) | wired, not verified | wired, not verified |
| body | `noitom` | Plugin not built. Missing-plugin error, exit 2 (2026-11-22, `b88939098`) | wired, not verified | wired, not verified |
| body | `xsens` | 30 frames, exit 0, plugin started, with `--hand-input none` (2026-11-22, `b88939098`) | wired, not verified | wired, not verified |
| gripper | `controller` | 30 frames, exit 0 (2026-11-22, `b88939098`) | wired, not verified | wired, not verified |
| gripper | `hand` | 30 frames, exit 0 (2026-11-22, `b88939098`) | wired, not verified | wired, not verified |
| gripper | `vive-tracker` | Plugin not built. Missing-plugin error, exit 2 (2026-11-22, `b88939098`) | wired, not verified | wired, not verified |
| gripper | `controller-se3` | 30 frames, exit 0, plugin started (2026-11-22, `b88939098`) | wired, not verified | wired, not verified |
| gripper | `keyboard` | 30 frames, exit 0 (2026-11-22, `b88939098`) | In a pseudo-terminal, W moved the target forward to the workspace face, K closed the gripper, Tab switched input with the target held (2026-11-22, `b88939098`) | wired, not verified |
| gripper | `spacemouse` | 30 frames, exit 0, plugin started, no device plugged in (2026-11-22, `b88939098`) | wired, not verified | wired, not verified |
| gripper | `gamepad` | 30 frames, exit 0, plugin started, no device plugged in (2026-11-22, `b88939098`) | wired, not verified | wired, not verified |

`--view gripper --input controller,keyboard,gamepad` also ran 30 frames and
exited 0 (2026-11-22, `b88939098`). Each of these runs wrote pure JSON on
stdout with `--status json`.

## Runs that need no device

| What | Result |
| --- | --- |
| Replay of a generated recording, `--view hand`, `body`, and `gripper` | Each runs 300 frames and exits 0 with reason `eof` (2026-11-22, `b88939098`) |
| Test suite, `cd tests/python/examples/teleop_viz && python -m pytest -q` | `256 passed` (2026-11-22, `b88939098`) |
| `--headset` against a CloudXR runtime with no headset attached | XR session created and shared with tracking, 30 frames submitted and rendered without error, exit 0, with `--panel-anchor head` and `world`. The runtime has no headset to show them on. Ctrl+C ended a longer run with reason `interrupt` (2026-11-22, `b88939098`) |
| Headset panel GPU path, offscreen (Pillow image, cupy upload, quad layer, render, readback) | Test passes (2026-11-22, `b88939098`) |
| Live `--record` of 60 frames, then `--replay` | Replays to `eof`. The recording holds no hands, because nobody wore the headset (2026-11-22, `b88939098`) |

## Machine

Ubuntu x86_64 workstation, two RTX 6000 Ada cards, source build with
`BUILD_VIZ=ON`, Python 3.12. A PICO 4 Ultra was connected over USB and nobody
wore it. The CloudXR service was started with
`python -m isaaccapture.cloudxr.service start --accept-eula --setup-oob --usb-local`.

## Add a result

Run the command from the input's page in [inputs/](inputs/) on the hardware.
Replace the cell with what you saw, the date, and the short commit of the
checkout. Leave `wired, not verified` in every cell that you did not check.
