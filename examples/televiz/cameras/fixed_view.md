<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Fixed view

See the [fixed view walkthrough](https://nvidia.github.io/IsaacCapture/main/references/televiz/fixed_view.html)
for the first run and live cameras. For a camera captured on another machine,
see [Camera Streaming](https://nvidia.github.io/IsaacCapture/main/references/camera_streaming.html).

## Your own recording

In [configs/fixed/replay.yaml](../configs/fixed/replay.yaml) point `path` at a file OpenCV's FFmpeg
backend reads (mp4, mkv or webm). A missing or unreadable file fails at once.

```yaml
cameras:
  - name: replay
    type: video
    path: ../../cameras/test_data/recording.mp4   # relative to this YAML's directory
    loop: true                         # false = hold the last frame at end of file
    fps: 0                             # 0 = the file's native rate
    stereo: false                      # true = split a side-by-side recording into eyes
```

## Display surfaces

A camera list shows one surface per camera. The default is a flat plane; wide and
panoramic sources look better on a curved one. Set `shape` per camera under
`display.placements.<name>`:

| Shape | Behavior |
| --- | --- |
| `quad` (default) | Flat plane. All lock modes apply. |
| `cylinder` | Curved arc facing you: `cylinder_radius_m` (default 2.0) sets its distance and `cylinder_angle_deg` (default 90) its width. All lock modes apply. |
| `equirect` | Full 360°×180° sphere around you, for equirectangular panoramas. Lock modes don't apply. |

Curved shapes exist only in XR mode. Surfaces are composited by the OpenXR runtime
([OpenXR composition layers](https://nvidia.github.io/IsaacCapture/main/development/visualization.html#openxr-composition-layers)); for a flat plane,
`compositor: builtin` uses the visualization module's compositor instead, which a Jetson
Orin needs ([Jetson Orin, XR](https://nvidia.github.io/IsaacCapture/main/development/visualization.html#orin-openxr-composition)).

### Aiming an equirect

The middle of the texture points where the headset faced when it last recentered. Aim a camera
mounted facing another way with `equirect_yaw_deg`; positive turns left:

```yaml
display:
  placements:
    sky:
      shape: equirect
      equirect_yaw_deg: -90.0  # heading the middle of the feed points at
```

The right stick pans live, its click centers the panorama on your view, and `Y` restores the
YAML value.

## Placement and lock modes

Each camera's entry under `display.placements.<name>` sets where its surface sits.
`lock_mode` says how the surface follows you:

| Mode | Behavior |
| --- | --- |
| `lazy` | The default. Stays where it was placed, and glides back in front of you once you have looked away (`look_away_angle_deg`, 45° by default) or moved away. |
| `world` | Stays where it was placed. |
| `gimbal` | Follows your position but not your rotation: turn your head and it stays where it is, walk and it comes with you. |
| `head` | Stays in front of your eyes. |

The surface is `distance` metres away, and `size: [width, height]` in metres sets its size.

## Controller bindings

In the headset the controllers retune the view live, for every camera at once: the right hand
changes how the picture reads, the left its size and shape.

![Fixed view controller bindings. Left controller: the stick adjusts the active shape, Y resets the view, X cycles the shape. Right controller: the stick sets the stereo plane gap and its click recenters, B switches mono and stereo, A cycles the lock mode.](../../../docs/source/_static/televiz-controller-guide-fixed.png)

| Input | What it does |
| --- | --- |
| Right stick ←/→ | The gap between the two eyes' planes, for stereo pictures; on `equirect` it pans the panorama. |
| Right stick click | Recenter on your view. |
| `A` | Cycles the lock mode: `world` → `head` → `gimbal` → `lazy`. |
| `B` | Mono or stereo: both eyes see the left image, or each its own. |
| `X` | Cycles the shape: `quad` → `cylinder` → `equirect`. Not on a Jetson Orin, which shows a `quad` only. |
| `Y` | Reset: back to the YAML's values. |
| Left stick | Size and height of a `quad`, arc and height of a `cylinder`, span of an `equirect`. |

A change shows for about 2.5 seconds on a panel in the headset, and on the
[status panel](#status-panel). Nothing is written back to the YAML.

### Control settings

The settings are under `display.controls`.

```yaml
display:
  controls:
    enabled: true                      # false disables the bindings
    hud: true                          # false disables the in-headset readout
    shape_switching: true              # keep all three shapes resident for X
    deadzone: 0.2                      # stick rest-position tolerance
    plane_distance_rate_cm_per_s: 2.0  # held-stick ramp rates
    size_rate_m_per_s: 0.5
    offset_rate_m_per_s: 0.5
    angle_rate_deg_per_s: 40.0
```

[configs/fixed/zed.yaml](../configs/fixed/zed.yaml) shows the limits of each control.

### Stereo plane distance

A stereo layer draws each eye's image on its own plane. `stereo_plane_distance_cm` sets the
gap between them: at zero both eyes share one plane, and widening it pushes the scene back.

```yaml
display:
  placements:
    zed:
      distance: 1.0                  # how far away the planes are, in meters
      stereo_plane_distance_cm: 5.0  # how far apart they are, in centimeters
```

The right stick adjusts it in 0.1 cm steps, up to the headset's measured IPD. The status panel
shows the current and a suggested value (for example `5.0/5.2`). It is separate from the
camera's lens baseline, and has no effect on an equirect sphere.

### Recenter

Recentering puts the surfaces back in front of you: click the right stick. The fixed view
reads no keys; the space key recenters the [stabilized view](https://nvidia.github.io/IsaacCapture/main/references/televiz/stabilized_view.html#televiz-recenter).

## Configuration

In the list form each entry of `cameras` becomes its own surface (and, in split mode, its
own RTP port). [configs/fixed/](../configs/fixed/) has a commented YAML per source kind.

For a single local stereo camera on a flat plane, see
[Which view a config runs](../README.md#which-view-a-config-runs) for the setting
to add to your list to keep it fixed when cuVSLAM is installed.

### A camera list, abbreviated

```yaml
source: local | rtp
streaming:
  host: 192.168.1.100         # workstation IP (overridden at deploy time)
encoder: auto | native | gstreamer

cameras:
  - name: cam
    enabled: true
    type: v4l2                # v4l2 | oakd | zed | argus | video | synthetic
    width: 2560               # video: optional — defaults to the file's size
    height: 720               # (required when source: rtp)
    fps: 30
    stereo: false             # zed / oakd / argus / video / synthetic — per-eye capture + SBS in XR
    path: clip.mp4            # video only — file to replay, relative to this YAML
    loop: true                # video only — rewind at end of file
    sensor_id: 0              # argus mono only; use sensor_id_left/right for stereo
    sensor_mode: 0            # argus only
    repeat_capture: true      # argus only — use repeat requests when supported
    pair_emit_mode: both      # argus independent stereo only: either | both
    scene: room               # synthetic stereo only, optional — in place of the test pattern,
                              # draw a scene for a slowly turning pair of eyes: room, or the
                              # path of an MJCF file, relative to this YAML (Linux with EGL;
                              # local only: not sent over RTP)
    exposure: auto            # zed only, optional — auto | 0..100; also gain, white_balance
                              # (auto | 2800..6500), brightness, contrast, saturation,
                              # sharpness (0..8), gamma (1..9). Absent keys leave the camera
                              # as the last application set it.
    rtp:
      port: 5000              # left eye when stereo
      port_right: 5001        # required when stereo + source: rtp
      bitrate_mbps: 15
      # gop: 150              # default fps*5
      # gpu_id: 0             # multi-GPU pin

display:
  mode: xr | window           # default: xr
  window: { width, height }
  xr:
    near_z: 0.05              # default
    far_z: 100.0              # default
    system_wait_seconds: -1   # default; wait forever (0 fails fast)
  clear_color: [r, g, b, a]
  placements:
    cam:
      lock_mode: lazy         # world | head | lazy | gimbal
      distance: 1.5
      offset_x: 0.0
      offset_y: 0.0
      # size: [w_m, h_m]
      # stereo_plane_distance_cm: 0   # gap between the eyes' planes
      # shape: quad           # quad | cylinder | equirect (cylinder/equirect are XR-only)
      # equirect_yaw_deg: 0.0  # equirect: heading the middle of the feed points at
      # compositor: openxr    # openxr (default) | builtin — quads only
      # cylinder_radius_m: 2.0
      # cylinder_angle_deg: 90
```

## Status panel

In a terminal, the fixed view redraws a snapshot in place:

```text
televiz_cameras  xr · local · 1 camera
────────────────────────────────────────────────────────────────────
  render 58.0 fps (target 72)   missed 0   gpu 2.1 ms

  camera      shape          lock    eyes   size m  height m  planes cm   submit/s
  zed         cylinder       lazy    stereo 1.00    +0.00     5.0/5.2     64.0

  headset IPD 63 mm

  stereo planes: 5.0 cm  ·  suggested: 5.2 cm · IPD: 63 mm
```

`planes cm` shows the current and suggested stereo gaps, and `-` means a field does not
apply. When stderr is not a terminal, the viewer prints one line every five seconds with the
same numbers.
