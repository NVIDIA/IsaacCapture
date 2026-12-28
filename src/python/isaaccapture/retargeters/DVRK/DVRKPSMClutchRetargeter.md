<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# DVRKPSMClutchRetargeter

## Tool target

The clutch maps controller grip pose to a 7-D absolute tool target while
squeeze is held. Release holds the last target.

The clutch accepts a sample only when controller tracking is valid and every
pose value is finite.  If a pose sample is missing or invalid, the retargeter
holds the last safe target and clears its controller origin.  The next valid
sample with squeeze above threshold captures a fresh origin without moving the
tool.

## Reference frames

`DVRKPSMClutchConfig` does not prescribe a reference frame, but
`home_reference_T_ee`, controller input, and workspace bounds must all use the
same one.  This can be a PSM base frame for a single arm or a shared world frame
for a bimanual setup.  The home pose must lie within the workspace bounds so
the first clutch engagement remains continuous with the reset pose instead of
clipping to another target.

Translation and rotation follow the shared reference axes by default, regardless
of the home orientation or the controller orientation at engagement.  The
rotation delta is `q_now * inverse(q_origin)` and acts on the left of the tool
orientation captured at engagement.  Re-clutching captures fresh controller
and tool references without changing the held target.

`orientation_offset` optionally remaps the rotation axes by conjugating this
delta: `offset * delta * inverse(offset)`.  It leaves translation unchanged
and is therefore not a transform between tracking and robot reference frames.
Express the controller input in the chosen shared reference frame before
passing it to the retargeter.

Home rotation matrices allow an absolute orthonormality error of `1e-4` for
rounded configuration values and must have a positive determinant.

For a bimanual setup, express both controller streams and home poses in one
world frame.  Convert each target to that PSM's base frame immediately before
its IK solve.  Reusing one base transform for independently placed PSMs is
incorrect.

See the [dVRK README](README.md) for the shared squeeze threshold, per-arm IK,
Python pipeline and validation.
