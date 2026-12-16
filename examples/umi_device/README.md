<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Record and replay a UMI gripper

Use an activated environment with an Isaac Capture wheel that bundles the
`umi_gripper` plugin (see [example setup](../README.md)). From the checkout root:

```bash
uv pip install -e ./examples/umi_device --no-sources
python -m isaaccapture_examples.umi_device record run.mcap --config gripper.yaml --duration 10
python -m isaaccapture_examples.umi_device replay run.mcap
```

Use the [calibration for the connected gripper](../../src/plugins/umi_gripper/README.md#calibrate-per-device).
Recording starts or attaches to CloudXR and launches the bundled C++ plugin.
The plugin reads the YAML, selects the matching USB serial and converts
encoder angles to jaw openings in metres. To override discovery, pass `--port`
with the gripper's data port (USB interface `03`, not the debug console).

## Left and right

Run one recorder per device in separate terminals. Use different serials,
calibration files, collection IDs and output files. Each replay uses the same
collection ID as its recorder (default `umi_gripper`).

```bash
python -m isaaccapture_examples.umi_device record left.mcap --config left.yaml --collection-id umi_left
python -m isaaccapture_examples.umi_device record right.mcap --config right.yaml --collection-id umi_right
python -m isaaccapture_examples.umi_device replay left.mcap --collection-id umi_left
python -m isaaccapture_examples.umi_device replay right.mcap --collection-id umi_right
```

## Files and timing

`DeviceIOSession` records the raw `JointStateTracker` on
`<collection>/joint_state` (all samples) and `<collection>/joint_state_tracked`
(last sample per update with new data). Offline replay prints the tracked
openings without a device, calibration file or running XR service.

The only output is the MCAP. It contains the device ID, calibrated openings,
validity and timestamps, **not the calibration parameters**. Retain the YAML
separately if you need to trace how the openings were calculated.
Joint samples start with the first usable reading. Subsequent invalid samples
retain the last valid opening with `valid=false`; replay prints `invalid`
instead of displaying the held value. A change of device ID is an error.

The MCU clock is in nanoseconds. Local sample time estimates host receipt;
it is **not synchronized** to the MCU or another gripper. On timeout or
disconnect, the invalidation repeats the last observed MCU timestamp and
records the local time of detection. No fixed offset is applied. MCAP log
time is the runtime's availability time.

Use a fresh output path for each take. An interrupted run may leave a partial
MCAP. Check the recorder's exit status and reported raw and tracked counts.
