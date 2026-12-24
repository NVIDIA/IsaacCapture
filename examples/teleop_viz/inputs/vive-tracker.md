<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# VIVE Ultimate Tracker (`--view gripper --input vive-tracker`)

The `vive_se3_tracker` plugin publishes each tracker as an SE3 pose in its
own collection, `vive_tracker_<serial>`. The gripper target follows one.

## What it needs

- VIVE Ultimate Trackers and their dongle, with VIVEHub 1.0.1 or newer
  running and the trackers paired.
- The CloudXR runtime. The pose does not come from the headset.
- The plugin, which is not in the wheel:

```bash
cmake -B build -DVUT_SDK_DIR=/path/to/VIVEHub-Linux/sdk
cmake --build build --parallel
cmake --install build
```

Not run while writing this page. The steps come from the
[VIVE Ultimate Tracker page](https://nvidia.github.io/IsaacCapture/main/device/trackers/vive_ultimate_tracker.html).

## Run it

```bash
python -m isaaccapture_examples.teleop_viz --view gripper --input vive-tracker \
  --collection-id vive_tracker_<serial>
```

Not verified. The plugin was not built on the test machine, where this
command exits with status 2 and names the plugin (2026-11-22 at
`b88939098`). The plugin lists the live collection ids in
`$XDG_RUNTIME_DIR/vive_se3_collections.txt` while it runs.

## What to expect

`input_active` is true while the tracker is tracked, and `target.position`
follows it. A tracker sends no gripper command, so `target.opening` keeps
its value. The pose is in the VIVEHub frame, not the OpenXR space, so the
target does not line up with headset devices.
