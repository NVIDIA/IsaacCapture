<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# UMI gripper (Linux)

This plugin reads the GEAR UMI handheld gripper's encoder. It reports the
full gap between the jaws, not a robot command. It does not capture video,
estimate wrist pose or write commands to the device.

The process needs read access to the gripper's USB CDC **data** interface
(`2e8a:000a`, interface `03`, typically in the `dialout` group) and Linux
sysfs. In a container, expose that `/dev/ttyACM*` device and its group.
Do not select the debug console. Only one reader should own the port.

## Calibrate per device

Use `plugins/umi_gripper/umi_gripper_plugin` from the native installation,
or locate the executable in a Linux Isaac Capture wheel:

```bash
plugins=$(python -c 'from isaaccapture.teleop_session_manager import BUNDLED_PLUGINS_DIR; print(BUNDLED_PLUGINS_DIR)')
"$plugins/umi_gripper/umi_gripper_plugin" calibrate --config=gripper.yaml
```

Use a new filename. If more than one device is attached, pass
`--gripper-serial=ID` (calibration only) or `--port=/dev/ttyACM…`.
Hold fully closed, then fully open, pressing Enter at each prompt and keeping
still while 60 healthy samples are collected. Calibration runs without OpenXR.

The YAML stores `gripper_serial` (16 uppercase hex digits),
`distance_zero_angle` (closed, degrees), `directions` (`+` or `-` toward
open) and `gear_radius` (mm). Keep it local. The gap is twice the radius
times the signed, wrapped angle from closed in radians. The default
`--gear-radius-mm=26` is nominal: check the result against a known gap
before relying on absolute accuracy.

## Read the gap

With the [teleop examples](../../../examples/teleop/README.md) installed:

```bash
python -m isaaccapture_examples.teleop.umi_gripper_printer_example --config gripper.yaml
```

When launching the plugin directly, pass `--config=gripper.yaml` and
optionally `--collection-id=umi_left`. Discovery uses the calibration
serial, even on reconnect. An explicit port must match that device.
`--plugin-root-id=ID` enables monitoring at `ID/gripper`.

The `joint_state` tensor in collection `umi_gripper` by default carries
`JointStateOutput` with the USB serial as `device_id` and one joint named
`gripper`. Its position is in **metres**. The plugin reports device status
but publishes no joint position until the first usable reading. After that,
invalid samples retain the last valid opening with `valid=false`. Always
check `valid` before using the position, even when it is nonzero.

Missing encoder health excludes a frame from calibration and results in
`DEGRADED` device status. After 250 ms without fresh samples, the plugin
reports `DEGRADED / NO_CURRENT_DATA` and invalidates the last reading once.
It keeps polling the same port and resumes on the next fresh frame. Only a
disconnect or I/O error closes the port and triggers a retry after 250 ms.

MCU timestamps are in nanoseconds (millisecond counters are unwrapped;
a reboot starts a new epoch). Local sample time estimates host receipt,
not a synchronized exposure time. On timeout or disconnect, the invalidation
retains the last observed MCU timestamp and uses the local time when the host
detected the loss. No fixed delay correction is applied.

## Record and replay

Use the [joint-state MCAP examples](../../../examples/mcap_record_replay/README.md#joint-states)
with a calibrated gripper. Stop the live printer first so it releases the port.
In an activated Isaac Capture environment, start CloudXR if it isn't already running:

```bash
python -m isaaccapture.cloudxr.service start --accept-eula
```

Start the publisher in the terminal where you set `plugins` during calibration:

```bash
source ~/.cloudxr/run/cloudxr.env
"$plugins/umi_gripper/umi_gripper_plugin" --config=gripper.yaml
```

In another activated terminal, install the examples and record the default collection:

```bash
uv pip install -e ./examples/mcap_record_replay --no-sources
source ~/.cloudxr/run/cloudxr.env
python -m isaaccapture_examples.mcap_record_replay.record_joint_state 10 run.mcap --collections umi_gripper
python -m isaaccapture_examples.mcap_record_replay.replay_joint_state run.mcap
```

For two grippers, launch one publisher per device with its own calibration
and `--collection-id=umi_left` or `--collection-id=umi_right`. Record both
in one file with `--collections umi_left,umi_right`.

Stop each publisher with Ctrl+C. If you started CloudXR for this recording,
stop it with `python -m isaaccapture.cloudxr.service stop`. Replay works
offline. The MCAP contains the device ID, calibrated openings in metres,
validity and timestamps, not the calibration parameters. Keep the YAML
separately for provenance.
