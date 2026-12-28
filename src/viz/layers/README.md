<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Layers

Layers come in two families, and a session holds one family or the other:

* **Texture layers** — [`QuadLayer`](QuadLayer.md), [`CylinderLayer`](CylinderLayer.md), [`EquirectLayer`](EquirectLayer.md). A session can hold any
  number of them. All three take the same configuration, are fed by the same `submit()`, and are
  composited the same way; they differ *only* in the surface the texture is mapped onto — a flat
  plane, a curved arc, or a sphere. The three texture layer guides cover just that
  difference. The sections below apply to all three.
* **Projection layer** — one `ProjectionLayer`, a full-view RGBD layer for an in-loop renderer.
  A session holds at most one, and never alongside a texture layer. See [ProjectionLayer](ProjectionLayer.md).

Layers render in **insertion order** — the first added renders first (underneath). A layer is owned
by the session; `add_quad_layer` returns a **non-owning** handle, so don't keep it past the
session's lifetime.

## Composition model

In XR, each texture layer is handed to the OpenXR runtime as its own composition layer
(`XrCompositionLayerQuad` / `CylinderKHR` / `Equirect2KHR`) rather than drawn by the module; the
runtime places, samples, and reprojects it at display rate. That keeps text and fine detail sharp
under head motion, and it lets CloudXR stream color-only video when every visible layer is
runtime-composited and opaque — the headset then rebuilds the composition from the layer geometry
at lower bandwidth.

Three consequences, in rough order of how often they bite:

* **Runtime-composited layers carry no depth.** They blend in insertion order, so a foreground
  overlay added before a camera feed renders *behind* it no matter where the two sit in 3D. Add
  backgrounds — an `EquirectLayer` panorama, say — first.
* **Alpha is ignored unless you ask for it.** `alpha_blend` (default off) makes the runtime honor
  the texture's alpha channel — turn it on for translucent content such as a HUD. Keep it off on
  opaque camera feeds: as long as no visible layer uses source alpha, CloudXR can stream the layers
  themselves and let the headset rebuild the composition, rather than sending a fully composited
  stereo frame. That is less to encode and less on the wire every frame — lower bandwidth, and
  lower latency on a constrained link. A single visible alpha-blended layer disqualifies the whole
  frame.
* **Mipmaps only exist on the built-in path.** `generate_mipmaps` applies when the module does the
  drawing; the runtime samples native layers itself. On the default XR path the flag has no effect.

`QuadLayer` is the one layer with a choice, which is why `openxr_composition` and
`generate_mipmaps` appear on its config and on no other. Set `openxr_composition = False` to
draw the quad with the module's built-in compositor instead, where 3D-placed quads depth-test against
each other in a shared render target — the way out of the no-depth constraint above, and the
setting to use on Jetson Orin in XR (see [Jetson Orin, XR](https://nvidia.github.io/IsaacCapture/main/development/visualization.html#orin-openxr-composition)). Cylinder and
equirect layers have no such switch: they exist only as native runtime layers, and therefore only in
XR. Window and offscreen modes always use the built-in compositor.

## Shared configuration

`QuadLayerConfig`, `CylinderLayerConfig`, and `EquirectLayerConfig` all carry these fields:

| Field | Default | Description |
| --- | --- | --- |
| `name` | — | Layer name (used as the placement key in app config). |
| `resolution` | — | Source texture size, a `Resolution`. Submitted buffers must match it. |
| `format` | — | `PixelFormat` of the source. `kRGBA8` is the only value texture layers accept; anything else raises `ValueError`. |
| `placement` | — | Where and how big the surface is. Each layer has its own placement type describing its own geometry — see the texture layer guides above. |
| `stereo` | `False` | Per-eye stereo. When `True`, `submit` requires both eyes' buffers; view 0 (left) samples the left buffer, view 1 (right) the right. Memory doubles. |
| `stereo_baseline_mm` | `0` | Horizontal disparity between the per-eye surfaces (mm), along the placement's local +x axis. `0` → both eyes see the same surface in the world, and any parallax comes from the frames themselves. XR + stereo only, and no effect on an infinite-radius equirect sphere. |
| `alpha_blend` | `False` | Honor the texture's alpha channel (translucent content). Runtime composition only; ignored on the built-in compositor path. |

Stereo works the same way on every surface, following the VR-video convention: per-eye textures on
the *same* surface, with `stereo_baseline_mm` adding an optional per-eye pose shift on top.

## Submitting frames

Every texture layer (`QuadLayer` / `CylinderLayer` / `EquirectLayer`) takes content through
the same `submit()`. What a frame must be:

* **GPU-resident.** A `VizBuffer` in device memory, or any object exposing
  `__cuda_array_interface__` (CuPy, PyTorch, Numba). A host buffer is rejected — the teleop hot
  path never round-trips through system memory.
* **RGBA8**, matching the layer's `format`.
* **Exactly the layer's resolution.** Submitted dimensions are checked against `resolution`, not
  scaled — resize upstream.

Three properties of `submit()` decide how you structure the producer around it:

**It is a latest-wins mailbox, not a queue.** Each layer owns a small ring of device images.
`submit()` copies your pixels into a slot no in-flight frame is reading, then publishes it; the
renderer always picks up the most recent completed publish. A producer faster than the display
rate therefore **drops** frames rather than queueing or blocking, and a producer slower than the
display rate has its last frame re-presented. Neither side waits on the other, and no frame is
ever shown half-updated.

**It blocks until the copy completes.** `submit()` synchronizes `stream` before returning, so
your source buffer is free to reuse the moment it does — no fences to manage, no lifetime rules
past the call. The cost lands on the calling thread (see [Performance and diagnostics](../session/FrameLoop.md#performance-and-diagnostics)), not on
the render path, which is why capture threads should call `submit()` directly rather than
funnelling frames to the render thread.

**One producer per layer.** `submit()` is safe against the renderer consuming the same layer
concurrently, but *not* against a second thread submitting to the same layer. Give each producer
its own layer.

> [!WARNING]
> **Stereo submits carry a stream precondition.** `submit(left, right, stream=...)` copies both
> eyes on the single `stream` you pass. CUDA orders work only within one stream, so if either
> buffer was produced on a *different* stream, synchronize that stream first — either
> `cudaStreamSynchronize` on the producer stream, or record an event there and
> `cudaStreamWaitEvent` it on `stream`. Skip it and that eye can be copied mid-write: torn or
> stale pixels, with no error raised. The in-tree ZED and OAK-D sources synchronize per eye
> before publishing, which is what makes their plain `submit(left, right)` (stream 0) safe.
