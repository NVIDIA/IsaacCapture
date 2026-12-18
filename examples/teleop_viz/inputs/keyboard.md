<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Keyboard (`--view gripper --input keyboard`)

The keyboard moves the gripper target while a key is down. No plugin runs
and no headset is needed.

## What it needs

- The CloudXR runtime, for the live session.
- A terminal on stdin. The example reads keys from the terminal that the
  command runs in, while that terminal has focus. It works over SSH. With
  stdin not a terminal, the example logs a warning and the keyboard stays
  inactive.

## Run it

```bash
python -m isaaccapture_examples.teleop_viz --view gripper --input keyboard
```

Verified 2026-11-22 at `b88939098` in a pseudo-terminal, against a CloudXR
runtime with no headset attached. Holding W moved the target forward until
it stopped at the workspace face, K closed the gripper, and Tab switched to
the next input with the target held in place. A person typing in a terminal
saw the same, and Tab to `controller` and back left the target where it was
(2026-11-23 at `def637849`).

## Keys

| Keys | Effect |
| --- | --- |
| W, S, A, D, Q, E | Forward, back, left, right, up, down |
| Z and X, T and G, C and V | Roll, pitch, yaw |
| K | Close or open the gripper |
| Tab | Switch to the next input of `--input` |

The target starts at the centre of the workspace box and stops at its faces.
A terminal with the kitty keyboard protocol reports key releases. Elsewhere
a key counts as held until its auto-repeat stops.
