<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Retargeters

## SE3 configuration

[`Se3AbsRetargeter`](Se3AbsRetargeter.md) and [`Se3RelRetargeter`](Se3RelRetargeter.md)
map hand or controller tracking to end-effector pose. Both use `Se3RetargeterConfig` with:

* `input_device`: `"hand_left"`, `"hand_right"`, `"controller_left"`, or
  `"controller_right"` (default `"hand_right"`).
* Rotation offsets (`Se3AbsRetargeter` only): `target_offset_roll`, `target_offset_pitch`,
  `target_offset_yaw` (degrees, intrinsic XYZ Euler).
* Position offsets (`Se3AbsRetargeter` only): `target_offset_x`, `target_offset_y`,
  `target_offset_z` (meters).
* Options: `zero_out_xy_rotation`, `use_wrist_rotation`, `use_wrist_position`.

## Hand retargeting examples

For a complete hand retargeting example (e.g. `HandsSource` + `DexHandRetargeter` or
`TriHandMotionControllerRetargeter`, connect and compute), see
`g1_trihand_retargeting_example.py` and `dex_bimanual_example.py` in the
[`examples/teleop/python/isaaccapture_examples/teleop`](../../../../examples/teleop/python/isaaccapture_examples/teleop) directory. With
`isaaccapture` installed as in [`examples/teleop/README.md`](../../../../examples/teleop/README.md), run them from the
repository root; each starts CloudXR if none is serving, and `--help` lists its options:

```console
$ uv pip install -e ./examples/teleop
$ python -m isaaccapture_examples.teleop.g1_trihand_retargeting_example --accept-eula
$ python -m isaaccapture_examples.teleop.dex_bimanual_example --accept-eula
```

`dex_bimanual_example` defaults to the placeholder hand files in
[`config/dex_retargeting`](../../../../examples/teleop/python/isaaccapture_examples/teleop/config/dex_retargeting),
whose joint values do not follow the hand. Pass your robot hand's files with
`--left-urdf`, `--right-urdf`, `--left-config`, and `--right-config`.
