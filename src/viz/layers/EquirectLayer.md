<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# EquirectLayer

[Shared configuration](README.md#shared-configuration) · [Submitting frames](README.md#submitting-frames)

An equirectangular texture mapped onto the inside of a sphere centered on (by default) the
operator, for 360°/180° panoramas and VR-video sources. The `EquirectLayerPlacement` defaults
describe a full 360°×180° sphere at infinite radius, so a panorama needs no placement at all:

| Field | Default | Description |
| --- | --- | --- |
| `pose` | identity | Sphere center; the texture's horizontal center maps to the pose's `-z`. |
| `radius_m` | `0` | Radius in meters; `0` / `+inf` = infinite sphere. |
| `central_horizontal_angle_rad` | `2π` | Horizontal span (`π` for VR180). |
| `upper_vertical_angle_rad` / `lower_vertical_angle_rad` | `π/2` / `−π/2` | Vertical span from the horizon, upper > lower. |

XR only, like the [cylinder](CylinderLayer.md); the required extension here is
`XR_KHR_composition_layer_equirect2`.

Combining the sphere and cylinder — a panorama background with a camera feed on an arc in front of it, background
added first so it composites underneath:

```python
eq_cfg = viz.EquirectLayerConfig()
eq_cfg.name = "sky"
eq_cfg.resolution = viz.Resolution(4096, 2048)
sky = session.add_equirect_layer(eq_cfg)          # default = full sphere

cyl_cfg = viz.CylinderLayerConfig()
cyl_cfg.name = "cam"
cyl_cfg.resolution = viz.Resolution(1920, 1080)
cyl_cfg.placement = viz.CylinderLayerPlacement(radius_m=2.0)   # 2 m arc in front of the user
cam = session.add_cylinder_layer(cyl_cfg)

while running:
    sky.submit(panorama_rgba)
    cam.submit(camera_rgba)
    session.render()
```
