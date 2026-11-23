<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# PICO Motion Trackers (`--view body --input pico`)

The PICO headset computes a 24-joint body from its Motion Trackers and
CloudXR streams it. No plugin runs. `pico` is the default input of the body
view.

## What it needs

- A PICO 4 Ultra Enterprise with PICO Motion Trackers, paired and calibrated
  in the Motion Tracker app, connected to the CloudXR runtime. Body tracking
  needs PICO's enterprise features. The
  [body tracking page](https://nvidia.github.io/IsaacCapture/main/device/body_tracking/index.html) has the setup and
  describes the limited Quest 3 support on the same path.
- Nothing to build.

## Run it

```bash
python -m isaaccapture_examples.teleop_viz --view body --input pico
```

Started with no headset attached, ran 30 frames, and exited 0 (2026-11-22 at
`b88939098`). With a PICO 4 Ultra and Motion Trackers worn, the body showed
at 24 joints on the `--headset` panel and followed the person (2026-11-23 at
`def637849`).

## What to expect

- The status line shows a body with data as `body=Y/24`. The number counts
  the valid joints out of 24. With no data it shows `body=-/0`.
- The browser draws the body in orange, and the ground grid sits at the
  lowest valid joint.
- The hands come from `--hand-input`, the headset's hand tracking by
  default. `--hand-input none` leaves them out.
