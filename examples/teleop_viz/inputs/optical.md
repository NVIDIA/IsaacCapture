<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Headset hand tracking (`--view hand --input optical`)

The headset tracks the hands with its cameras and CloudXR streams the joints.
No plugin runs. `optical` is the default input of the hand view and the
default `--hand-input` of the body view.

## What it needs

- An XR headset with hand tracking, such as a PICO or a Quest, connected to
  the CloudXR runtime. [Show a live device](../README.md#show-a-live-device)
  has the connection steps.
- Nothing to build.

## Run it

```bash
python -m isaaccapture_examples.teleop_viz --view hand --input optical
```

Started with no headset attached, ran 30 frames, and exited 0 (2026-11-22 at
`b88939098`). With a PICO 4 Ultra worn, and then a Quest 3, both hands showed
at 26 joints in the browser and on the `--headset` panel (2026-11-23 at
`82dd3730f` and `def637849`).

## What to expect

- The browser draws each tracked hand where the headset reports it. The left
  hand is green, the right hand is blue, and the head is a set of axes.
- The status line shows a hand with data as `hand_left=Y/26`. The number
  counts the valid joints out of 26. A hand with no data shows as `-/0` and
  is hidden.
- A tracked controller shows as two points and `controller_left=Y`.
- With no headset connected, every field stays `-`.
