<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# QuadLayer

A flat plane — the default surface, and the right one for normal-FOV camera feeds. Beyond the
[Shared configuration](README.md#shared-configuration) fields, `QuadLayerConfig` adds the two composition knobs, which exist here
because the quad is the only layer that can be drawn either way:

| Field | Default | Description |
| --- | --- | --- |
| `generate_mipmaps` | `True` | Allocate + regenerate a capped mip chain each frame; sampler uses trilinear filtering. Only applies on the built-in compositor path. |
| `openxr_composition` | `True` | `True` = the OpenXR runtime composites the quad, `False` = the module's built-in compositor. On Jetson Orin in XR, set `False` (see [Jetson Orin, XR](https://nvidia.github.io/IsaacCapture/main/development/visualization.html#orin-openxr-composition)). See [Composition model](README.md#composition-model). |

Its placement is a `QuadLayerPlacement` — a `pose` plus `size_meters`. In window mode it
is optional: a quad with no placement fills its tile of the window (the whole window when it is
the only layer). In XR it is **required**: set it in the
config or with `set_placement()` before a submitted frame is rendered, or `render()` raises
`RuntimeError: ... requires Config::placement to be set`. `add_quad_layer()` does not reject
a missing placement, so a placement strategy can set it after the layer is created.

```python
layer = session.add_quad_layer(layer_cfg)

# Mono: pass exactly one buffer. Stereo: layer.submit(left, right).
layer.submit(rgba_array)            # optional: stream=<cuda stream ptr>

# 3D placement (XR). Pose is OpenXR stage space: position (x,y,z),
# orientation quaternion (w,x,y,z). size_meters is (width, height).
placement = viz.QuadLayerPlacement(
    viz.Pose3D(position=(0.0, 0.0, -1.5), orientation=(1.0, 0.0, 0.0, 0.0)),
    size_meters=(1.0, 0.5625),
)
layer.set_placement(placement)
layer.set_visible(True)
```

Lock-mode placement strategies (`world` / `head` / `lazy` / `gimbal`) are **application
policy** and ship in the sample, not in the module.
