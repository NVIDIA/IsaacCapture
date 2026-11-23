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
(2026-11-22 at `cf68d3d20`). Not verified with a worn headset.

`--side left` uses the left controller or hand. The default is `right`.

## What to expect

- `input_active` is true while the grip pose, or the wrist joint, is valid.
- `target.position` follows the device, and `target.opening` goes from 1.00
  open to 0.00 closed.
- The browser draws the gripper wireframe, red when closed and green when
  open, and the controller or hand that places it.
