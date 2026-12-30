<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# ProjectionLayer

A full-view RGBD layer for **in-loop** renderers — gsplat, nvblox, or neural reconstruction engines
that produce per-view `(color, depth)` buffers. Configure it with `ProjectionLayerConfig`:

| Field | Description |
| --- | --- |
| `name` | Layer name. |
| `view_resolution` | Per-view render resolution. **Must equal** `session.get_recommended_resolution()` — the layer's images are copied 1:1 into the presentation swapchains (per-eye in XR). A mismatch is rejected by `add_projection_layer`. |
| `color_format` | `PixelFormat.kRGBA8`. |
| `depth_format` | `PixelFormat.kD32F` (default) so the depth reaches the XR runtime for positional reprojection, or `None` to present color only. |
| `stereo` | `True` for per-eye buffers. A stereo (XR) display **requires** a stereo layer; a mono layer is rejected at `add_projection_layer`. |

Unlike `QuadLayer`, a projection layer is **direct-present**: each view's `(color, depth)` is
copied straight into the presentation swapchains (no shared render target). Because of that a session
holds *either* one `ProjectionLayer` *or* any number of texture layers, never both.

The renderer runs **in-loop** with the frame loop: read the predicted view poses from the
`FrameInfo` returned by `begin_frame()`, render against them, then `submit()` before
`end_frame()`:

```python
cfg = viz.ProjectionLayerConfig()
cfg.view_resolution = session.get_recommended_resolution()
cfg.stereo = session.is_xr_mode()
layer = session.add_projection_layer(cfg)

while running:
    info = session.begin_frame()
    if info.should_render:
        # Render against THIS frame's per-eye poses (info.views[i].pose + .fov):
        # one (RGBA8 color, D32F depth) pair of CUDA buffers per view.
        buffers = renderer.render(info.views)
        if layer.stereo:
            (left_color, left_depth), (right_color, right_depth) = buffers
            layer.submit(left_color, left_depth, right_color, right_depth, stream=cuda_stream)
        else:
            color, depth = buffers[0]
            layer.submit(color, depth, stream=cuda_stream)
    session.end_frame()
```

If the renderer is slower than display rate, the runtime / CloudXR paces the app via `xrWaitFrame`
and reprojects the last submitted frame at display rate. In XR, a visible layer that does **not**
submit for a frame presents nothing (the swapchains are cleared) rather than reproject stale RGBD
under a new pose.
