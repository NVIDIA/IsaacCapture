<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SharpaHandRetargeter

`SharpaHandRetargeter` maps live hand-tracking poses from a [Manus glove](https://www.manus-meta.com/)
or any other OpenXR hand-tracking provider onto Sharpa hand joint angles, frame
by frame, via optimization-based inverse kinematics.

## At a glance

| Stage | What happens |
| --- | --- |
| Input | 26-joint OpenXR `HandInput` for the configured side (xyzw quats). |
| Repack | Drop OpenXR palm + non-thumb metacarpals to land on the canonical MANO 21-joint layout, and convert quaternions to wxyz. |
| IK | `robotic_grounding.retarget.hand_kinematics.SharpaHandKinematics` runs Pink IK on a Pinocchio model loaded from the Sharpa MJCF, with a FreeFlyer root that re-anchors the wrist each frame. |
| Warm-start | Previous-frame qpos is kept and reused (with the wrist re-pinned to the new tracker reading) to keep the IK locally smooth. A frame with an invalid joint among the 21 mapped joints zeros the output and resets the warm-start. |
| Output | Sharpa finger DOFs (everything Pinocchio reports past the FreeFlyer). |

The retargeter intentionally contains no IK math itself: the IK loop and
Pinocchio/Pink implementation live in `robotic_grounding` (V2D). This module
is the OpenXR-shaped adapter on top of it. It owns the OpenXR-to-MANO
normalization and the task constraints needed when only finger DOFs are emitted.

## Public V2D source and the `[grounding]` extra

The IK implementation comes from the public [Video to Data (V2D) v0.2.0
release](https://github.com/nvidia-isaac/video_to_data/releases/tag/v0.2.0).
When `BUILD_PYTHON_BINDINGS=ON`, CMake fetches the pinned public commit
and stages only the `robotic_grounding.retarget` modules used here,
the public Sharpa MJCFs and license notices, and generated mesh-free
variants. V2D's meshes, Git LFS pointers, and unrelated packages are not
included.

Every Isaac Capture Python wheel contains that small staged source bundle.
The implementation remains lazy-loaded, so importing other Isaac Capture
features does not import its heavier numerical stack. The
`[grounding]` extra installs that runtime stack:

```console
$ pip install "isaaccapture[grounding]"
```

For a source or editable install, CMake performs the same fetch and
staging automatically:

```console
$ pip install -e ".[grounding]"
```

There is no separate V2D wheel, authentication step, source setup script,
or CMake bundle option. A build configured with
`BUILD_PYTHON_BINDINGS=OFF` does not fetch V2D.

## Use it from Python

```python
from isaaccapture.retargeters import (
    SharpaHandRetargeter,
    SharpaHandRetargeterConfig,
)
```

The generated mesh-free Sharpa MJCFs ship inside `robotic_grounding`.
Resolve them with `importlib.resources`:

```python
from importlib.resources import files

xml_dir = files("robotic_grounding") / "assets" / "xmls" / "sharpawave"
right_mjcf = str(xml_dir / "right_sharpawave_nomesh.xml")

cfg = SharpaHandRetargeterConfig(hand_side="right", robot_asset_path=right_mjcf)
retargeter = SharpaHandRetargeter(cfg, name="sharpa_right")
```

Key `SharpaHandRetargeterConfig` fields:

* `robot_asset_path` — the generated mesh-free Sharpa MJCF path.
* `hand_side` — `"left"` or `"right"`.
* `hand_joint_names` — optional output ordering override; defaults to
  whatever finger joints Pinocchio discovers in the MJCF, in model order.
* `source_to_robot_scale` — MANO-to-robot length scale.
* `solver` / `max_iter` / `frequency` /
  `frame_tasks_converged_threshold` — Pink IK knobs forwarded to
  `SharpaHandKinematics`.

For bimanual control, see [`SharpaBiManualRetargeter`](SharpaBiManualRetargeter.md).
See [Manus to Sharpa](https://nvidia.github.io/IsaacCapture/main/references/retargeting/sharpa.html)
for the synthetic curl and live Quest examples.

## Validate

Run both checks after configuring and building with Python bindings:

**End-to-end pytest** -- exercises the full Pinocchio + Pink IK pipeline
through the Teleop wrapper (init, warm-start persistence, open vs. curled
hand, absent-hand zeros, etc.):

```console
$ ctest --test-dir build -R retargeting_test_sharpa_hand_retargeter --output-on-failure
...
100% tests passed, 0 tests failed out of 1
```

**Full retargeting suite** -- regression coverage in case the wrapper
introduced a typing or import regression elsewhere:

```console
$ ctest --test-dir build -R '^retargeting_' --output-on-failure
...
100% tests passed, 0 tests failed
```

## CI

Ubuntu, release-wheel, editable-install, and ROS 2 jobs use the same
CMake-managed public dependency. The ROS 2 replay matrix includes
`hand_retargeter:=pink_ik` and verifies that the installed wheel turns
a deterministic finger-curl trajectory into finite, ordered, nonzero,
changing Sharpa joint commands.

## Bumping public V2D

Update `VIDEO_TO_DATA_COMMIT` in `deps/v2d/CMakeLists.txt` to the
full commit for the desired public release. Configure a clean build so
FetchContent checks out that revision and the staging script validates
that mesh references are removed without changing joints or IK target
sites. Then run the Sharpa test and inspect the wheel contents before
submitting the change.
