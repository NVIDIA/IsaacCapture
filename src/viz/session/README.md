<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# VizSession

## Display modes

A session runs in exactly one display mode, set on the config:

| `DisplayMode` | Behavior |
| --- | --- |
| `kXr` | OpenXR + Vulkan. Per-eye swapchains, stereo rendering, depth composition layer. Requires a running OpenXR runtime (e.g. CloudXR). |
| `kWindow` | GLFW desktop window. Layers are aspect-fit tiled; stereo layers show the left eye. |
| `kOffscreen` | No display. Composite to an internal target and pull pixels back with `readback_to_host()`. Useful for tests and headless rendering. |

## Session configuration

`VizSessionConfig` fields:

| Field | Default | Description |
| --- | --- | --- |
| `mode` | `DisplayMode.kOffscreen` | `DisplayMode.kXr` / `kWindow` / `kOffscreen`. Set it explicitly; the default is offscreen. |
| `window_width` / `window_height` | `1024` | Render size for window and offscreen modes. Ignored in XR (the runtime dictates per-eye resolution; query it with `get_recommended_resolution()`). |
| `app_name` | `"isaaccapture.viz"` | OpenXR application name. |
| `required_extensions` | `[]` | Extra OpenXR instance extensions to enable when the module hosts the session and downstream components (e.g. `TeleopSession` trackers) need them. The module already enables its own rendering extensions. See [Sharing the XR session](SharingTheXRSession.md). |
| `xr_near_z` / `xr_far_z` | `0.05` / `100.0` | Near / far planes for the XR projection. |
| `xr_system_wait_seconds` | `0` | How long to wait for the OpenXR system (headset) to become available at create time. Zero fails fast when no headset is present. |
| `clear_color` | `(0, 0, 0, 0)` | Background color as an `(r, g, b, a)` sequence in `[0, 1]`. Transparent by default. |
| `gpu_timing` | `False` | Enable GPU timestamp queries, surfaced via `get_gpu_timing()`. |

Construct the session with the factory; never call the class directly:

```python
session = viz.VizSession.create(cfg)
```

## Session state

A session moves through `SessionState`:

`kUninitialized → kReady → kRunning → kStopping → kLost → kDestroyed`

- `kReady` after `create` — add layers and submit content.
- `kRunning` once the frame loop is active.
- `kStopping` (XR) — the runtime is stopping; `end_frame` submits empty frames.
- `kLost` (XR) — the session was lost; `render` / `begin_frame` raise. Destroy and recreate
  the `VizSession` (the module supports clean in-process recreation).
- `kDestroyed` after `destroy`.

Query it with `get_state()`; in window mode `should_close()` reports the window-close
request. OpenXR events are polled inside `begin_frame`, which drives the XR-specific transitions.

[Frame loop and diagnostics](FrameLoop.md) · [Sharing the XR session](SharingTheXRSession.md)
