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

Use the calibration for the connected gripper. For example, the YAML below
shows the format, **not** calibration values to reuse:

```yaml
gripper_serial: "0123456789ABCDEF"
distance_zero_angle: 123.4  # closed angle in degrees
directions: "+"             # "+" or "-" toward open
gear_radius: 26.0           # millimetres
```

Recording starts or attaches to CloudXR and launches the bundled C++ plugin.
Only the plugin opens the serial port. To override discovery, pass `--port`
with the gripper's data port (USB interface `03`, not the debug console).
The example checks that `device_id` matches the calibration serial and that
the single `gripper` joint is valid, in metres.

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

Keep `run.mcap.json` with `run.mcap`. It records the collection, device ID,
calibration scalars, SHA-256, timing and sample counts. The plugin reads a
temporary copy of the exact YAML bytes hashed at startup. Edits to the
original file apply only to subsequent runs.

The MCU clock is in nanoseconds. Local sample time estimates host
receipt; it is **not synchronized** to the MCU or another gripper. No fixed
offset is applied. MCAP log time is the runtime's availability time.

Use a fresh path for both files. If startup fails before the MCAP is created,
the recorder removes its sidecar so you can retry. If a partial MCAP exists,
keep both files and choose a new output path. `complete` becomes `true` only
after clean shutdown, valid data and nonempty channels.
