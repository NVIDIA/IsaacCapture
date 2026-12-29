<!--
SPDX-FileCopyrightText: Copyright (c) 2026 RealHand. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# RealHand P7 dual-arm example

Controller or standard OpenXR hand wrists produce absolute left/right P7
end-effector targets through the official `Se3AbsRetargeter` and `EePoseRateLimiter`.
The example contains no glove or finger retargeting and requires no glove
implementation or dexterous-hand model.

## Installation

Build and install Isaac Capture using its
[source-build package guide](https://nvidia.github.io/IsaacCapture/main/development/build_from_source/index.html#build-from-source-install-package), then:

```bash
uv pip install -e ./examples/devices/realhand_p7
python -m isaaccapture_examples.realhand_p7.p7_bimanual_example --help
```

For in-tree installation and tests, configure with
`-DBUILD_EXAMPLE_REALHAND_P7=ON`. This optional example is disabled by default.

## Run

```bash
python -m isaaccapture_examples.realhand_p7.p7_bimanual_example --input-mode controller
python -m isaaccapture_examples.realhand_p7.p7_bimanual_example --input-mode handtracking
```

The standalone command launches CloudXR and prints the target poses; it does not
start a robot simulator or command real hardware. `--dry-run` validates the graph
without OpenXR. A standard hand source can come from optical tracking or a
separately installed compatible glove plugin, without changing the graph.

## Integration

`build_pipeline(mode)` returns the graph and its action order. Supply
`world_T_anchor` at each step; in Isaac Lab, `IsaacTeleopDevice` supplies this
stage-to-world transform. By default the CLI maps stage +X/right, +Y/up,
-Z/forward to P7 +X/right, +Y/forward, +Z/up. Override the 4x4 matrix with
`--world-t-anchor` followed by 16 row-major values. Tool rotation is a separate
wrist-to-end-effector alignment, not a substitute for an anchor.

The `action` output has 14 values: left XYZ + XYZW quaternion, then right XYZ +
XYZW quaternion. Check `arm_ready` (left, right) before consuming either pose.
An unready arm's slice contains NaNs until its first valid sample after startup
or reset. If tracking is lost after that, the arm holds its last emitted pose.
The consuming environment owns inverse kinematics, joint limits, collision
checking, and robot physics. It can combine these targets with independently
retargeted fingers. This example does not implement an arm driver or IK solver.

The optional complete simulation application and robot assets are available in
[RealHand Teleop on Hugging Face](https://huggingface.co/realhandinc/realhand-teleop).
They are not required to build this target-pose graph.
