<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# CylinderLayer

[Shared configuration](README.md#shared-configuration) · [Submitting frames](README.md#submitting-frames)

The texture curved onto the inside of a vertical cylinder arc. Every point on the surface sits at
the same distance from the cylinder's axis, which makes it the natural surface for wide-FOV camera
feeds — a flat quad wide enough for a 110° image would put its edges much farther from the eye than
its center. `CylinderLayerPlacement` describes the arc:

| Field | Default | Description |
| --- | --- | --- |
| `pose` | identity | Cylinder center; the arc bows out along the pose's `-z`, cylinder axis is `+y`. |
| `radius_m` | `1.0` | Radius in meters — the viewing distance to the surface. `0` / `+inf` = infinite. |
| `central_angle_rad` | `π/2` | Visible arc in radians, `(0, 2π)`. |
| `aspect_ratio` | `0` | Arc width / height. `0` derives it from `resolution` (square texels). |

XR only, and the runtime must support `XR_KHR_composition_layer_cylinder` (CloudXR does).
`add_cylinder_layer` raises `ValueError` otherwise.

See [EquirectLayer](EquirectLayer.md) for a panorama background with a camera feed on an arc.
