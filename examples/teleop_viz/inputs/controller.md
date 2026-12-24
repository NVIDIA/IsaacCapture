<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# XR controller or tracked hand (`--view gripper --input controller`, `hand`)

Both inputs come from the headset and need no plugin. They are absolute. The
gripper target sits where the device is.

| `--input` | Places the target at | Closes the gripper |
| --- | --- | --- |
| `controller` | The grip pose of the controller | The trigger |
| `hand` | The wrist pose of the hand | A pinch |

## What it needs

- An XR headset connected to the CloudXR runtime, with controllers for
  `controller` or hand tracking for `hand`.
- Nothing to build.

## Run it

```bash
python -m isaaccapture_examples.teleop_viz --view gripper --input controller
python -m isaaccapture_examples.teleop_viz --view gripper --input hand
```

Each started with no headset attached, ran 30 frames, and exited 0
(2026-11-22 at `b88939098`). With a PICO 4 Ultra worn, the target followed
the right controller and the right wrist, and the trigger and a pinch closed
it. `controller` ran on a Quest 3 too (2026-11-23 at `def637849`).

`--side left` uses the left controller or hand. The default is `right`.

## What to expect

- `input_active` is true while the grip pose, or the wrist joint, is valid.
- `target.position` follows the device. `target.opening` is 1.00 open or
  0.00 closed, with nothing between: the trigger closes the gripper past
  half its travel.
- The browser draws the gripper wireframe, red when closed and green when
  open, and the controller or hand that places it.
