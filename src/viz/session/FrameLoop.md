<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Frame loop

Two API levels drive the frame loop. Both release the GIL during blocking waits.

**Convenience** — `render()` does wait + composite + present in one call and returns a
`FrameInfo`. Internally it checks `should_render` and skips the GPU pass when the runtime
says the frame won't be visible; producers' `submit` writes still land in the back buffer.

```python
while running:
    cam_layer.submit(camera_frame)
    info = session.render()
```

**Explicit** — `begin_frame()` / `end_frame()`, when the app needs the
`FrameInfo` *before* submitting (e.g. to read the predicted view poses before rendering, or to
skip expensive decode when not visible):

```python
while running:
    info = session.begin_frame()
    if info.should_render:
        cam_layer.submit(decode_camera())   # skip decode when not visible
    session.end_frame()
```

`FrameInfo` carries `frame_index`, `predicted_display_time` (XR time in ns; 0 outside
XR), `delta_time` (CPU wall-clock seconds — usable without any XR knowledge), `should_render`,
`resolution`, and `views`. Each `ViewInfo` in `views` has `viewport`, `fov`, and
`pose` — 2 entries in XR stereo, 1 (identity pose) in window / offscreen.

## Performance and diagnostics

`get_frame_timing_stats()` is the first thing to reach for when the view stutters. It costs
nothing to call and needs no configuration:

| Field | Meaning |
| --- | --- |
| `render_fps` | Smoothed frame rate over a recent window — what you are actually achieving. |
| `target_fps` | What you should be achieving: the headset's display rate in XR (60 / 72 / 90 / 120), the vsync rate in window mode. |
| `missed_frames` | Cumulative count of frames whose GPU work didn't finish inside the budget. Rising while `render_fps` holds means you are on the edge; rising with `render_fps` below `target_fps` means you are over it. |
| `avg_frame_time_ms` | Mean total frame time. |
| `gpu_time_ms` | Last frame's GPU-side render time. |
| `stale_layers` | Layers whose producer missed the stale timeout this frame — the signal that a *capture* thread, not the compositor, is behind. Non-zero here points you upstream. |

`get_gpu_timing()` breaks the GPU side into `total_ms` / `render_pass_ms` / `post_pass_ms`.
It requires `gpu_timing = True` on `VizSessionConfig` (timestamp queries are off by default);
without it the fields read zero.

```python
last_missed = 0

while running:
    session.render()

    stats = session.get_frame_timing_stats()
    if stats.missed_frames > last_missed or stats.stale_layers:
        print(f"{stats.render_fps:.1f}/{stats.target_fps:.0f} fps, "
              f"gpu {stats.gpu_time_ms:.2f} ms, stale layers {stats.stale_layers}")
    last_missed = stats.missed_frames
```
