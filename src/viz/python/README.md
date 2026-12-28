<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Python API reference

All symbols are imported from the top-level module.

```python
import isaaccapture.viz as viz
```

## VizSession

- `create(config) -> VizSession` *(static)* — validate config + initialize Vulkan / display backend.
- `render() -> FrameInfo` — wait + composite + present.
- `begin_frame() -> FrameInfo` / `end_frame()` — explicit two-phase frame loop.
- `add_quad_layer(config) -> QuadLayer` — construct + register a layer; returns a non-owning handle.
- `add_cylinder_layer(config) -> CylinderLayer` / `add_equirect_layer(config) -> EquirectLayer` —
  shaped texture layers (`kXr` only; raise `ValueError` elsewhere).
- `readback_to_host() -> HostImage` — most recent frame as RGBA8 host pixels (`kOffscreen` only).
- `get_state() -> SessionState`, `should_close() -> bool`, `is_xr_mode() -> bool`.
- `get_recommended_resolution() -> Resolution` — runtime per-eye resolution (XR).
- `head_pose_now() -> Optional[Pose3D]` — current head pose (`kXr` only; `None` on tracking loss).
- `get_oxr_handles() -> Optional[tuple]` — `(instance, session, space, proc_addr)` as raw `uint64`.
- `get_frame_timing_stats() -> FrameTimingStats` / `get_gpu_timing() -> GpuFrameTiming`.
- `destroy()` — release all resources (idempotent).
- Properties `vk_device` / `vk_physical_device` / `vk_queue_family_index` — raw handles for
  wiring the module into a foreign Vulkan app. Most users won't touch these.

## QuadLayer / CylinderLayer / EquirectLayer

- `submit(left, right=None, stream=0)` — submit a frame (mono: `left` only; stereo: both).
- `set_placement(placement)` / `placement()` — placement swap, thread-safe vs the frame loop.
- `set_stereo_baseline_mm(mm)` / `stereo_baseline_mm` — live per-eye offset, thread-safe vs
  the frame loop; applies on the next frame. Inert while the layer is mono, since `stereo` is
  fixed at construction. Raises `ValueError` on a non-finite value.
- `set_stereo_convergence_deg(deg)` / `stereo_convergence_deg` (`CylinderLayer` /
  `EquirectLayer`) — the same idea as a per-eye yaw instead of a translation. Prefer it on a
  curved surface: translating one gives full disparity dead ahead and less toward the edges, and
  none at all at infinite radius, while a rotation is uniform across the arc and works at any
  radius.
  `QuadLayer` accepts `None` (fullscreen, window mode); the shaped layers validate and raise
  `ValueError` on bad shape parameters.
- `set_visible(visible)` / `is_visible()`.
- Properties `resolution`, `format`, `name` (plus `aspect_ratio` on `QuadLayer`).

## Data types

- `VizBuffer` — non-owning 2D pixel buffer descriptor. Device buffers expose
  `__cuda_array_interface__` (`cupy.asarray(buf)`); host buffers expose `__array_interface__`
  (`numpy.asarray(buf)`).
- `HostImage` — owning host pixel buffer returned by `readback_to_host`; wrap with
  `numpy.asarray`.
- `Resolution` `(width, height)`, `Pose3D` (`position`, `orientation` as
  `(w, x, y, z)`), `Fov`, `ViewInfo`.
- Enums `DisplayMode`, `PixelFormat` (`kRGBA8` / `kD32F`),
  `MemorySpace`, `SessionState`.
