<!--
SPDX-FileCopyrightText: Copyright (c) 2026 RealHand. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# RealHand L6 / O6 / L20 hands

Mesh-free hand kinematics and per-side vector-retargeting YAMLs for the official
Isaac Capture `DexHandRetargeter`. The example consumes standard OpenXR hand
tracking or controller triggers, without requiring a particular arm or glove.

## Installation

Build and install Isaac Capture following its
[source-build package guide](https://nvidia.github.io/IsaacCapture/main/development/build_from_source/index.html#build-from-source-install-package), then:

```bash
uv pip install -e ./examples/devices/realhand_hands
python -m isaaccapture_examples.realhand_hands.hand_example --help
```

In-tree installation and tests are opt-in with
`-DBUILD_EXAMPLE_REALHAND_HANDS=ON`.

## Run

```bash
python -m isaaccapture_examples.realhand_hands.hand_example --hand-model l6 --input-mode handtracking
python -m isaaccapture_examples.realhand_hands.hand_example --hand-model o6 --input-mode handtracking
python -m isaaccapture_examples.realhand_hands.hand_example --hand-model l20 --input-mode handtracking
```

`--input-mode controller` linearly scales each controller's trigger to that
side's closed posture.
`--dry-run` builds the graph without OpenXR. The standalone CLI launches CloudXR
and prints finger targets; it does not start Isaac Sim or command real hardware.

The default `--input-mode handtracking` reads `HandsSource`. Optical tracking
or any compatible device plugin can supply the stream. Start and calibrate a
glove plugin using its own device instructions. This package does not open
glove ports, read glove sensors or fit a glove calibration.

## Reuse

`hand_config.get_hand_config(model, side)` returns a public
`DexHandRetargeterConfig`. Both URDF and YAML are installed in the example's
wheel, not the core Isaac Capture package.
The unmodified official solver uses relative bone and fingertip vectors; there
is no contact snapping, gesture classification, or private solver access.

`hand_example.build_pipeline(mode, model)` returns `left_hand` and `right_hand`
joint outputs. Joint order and limits come from the packaged YAML and URDF.
`get_realhand_profile(model).joint_names(side)` provides the scalar joint order.
Official `JointRateLimiter` nodes limit target changes using graph time.
In controller mode, a hand output is absent until its first valid trigger
sample after startup or reset. Later missing or non-finite trigger samples
hold that hand's last emitted posture. Check `group.is_none` before reading.
The consuming simulator or controller binds these names to its robot joints.

The packaged URDFs are kinematic models for retargeting, not rendered or
collision-enabled simulation assets. Robot physics, self-collision and actuator
control belong to the consuming environment. No robot assets, drivers, or
confidential CAD files are downloaded by this example.

The optional complete simulation application and robot assets are available in
[RealHand Teleop on Hugging Face](https://huggingface.co/realhandinc/realhand-teleop).
They are not required to run the packaged retargeting models.
