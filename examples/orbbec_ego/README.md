<!--
SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Orbbec EGO

Structured replay for recordings made with the
[Orbbec EGO camera plugin](../../src/plugins/orbbec_ego/README.md). Replay reads
structured EGO records from the host session's MCAP. The video stays in
separate elementary stream files.

```text
EGO camera -> orbbec_ego_camera plugin -> CloudXR -> host session -> MCAP -> replay
```

## Prerequisites

- **To record:** an Orbbec EGO camera, the installed EGO plugin, and a CloudXR
  host session with MCAP recording configured. Follow the TeleopSession
  example in the plugin README.
- **To replay:** an MCAP recording and the Isaac Capture Python package.
  Replay can run offline without a camera, SDK, or CloudXR runtime.

## Run

In a venv set up as in [Running an example](../README.md#running-an-example):

```bash
uv pip install -e ./examples/orbbec_ego
python -m isaaccapture_examples.orbbec_ego.replay /path/to/metadata.mcap
```

Use the path from `McapRecordingConfig`. Replay prints records and a count per
stream, then exits nonzero when an expected stream has no records.

No sample recording ships with the repository, so there is no hardware-free
run: make a recording on the camera first, then replay it on any machine.

The [EGO device page](https://nvidia.github.io/IsaacCapture/main/device/cameras/orbbec_ego.html) covers recording workflows
and stream selection.

## Troubleshooting

- **`Replay incomplete; no records for: Accel, Gyro`:** the host declared IMU channels
  that contain no samples. Enable IMU in the plugin when recording these
  trackers. Replay skips IMU channels that the host omitted.
- **TeleopSession recording, streams missing:** use the tracker names in the
  plugin README's "TeleopSession: one MCAP with other trackers". Replay reads
  diagnostics when the `orbbec_ego_device/DeviceState` channel is present.
