<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

<a id="fixed-view"></a>

# Fixed view

The fixed view places any number of cameras in front of you, one surface per camera:
single-view cameras, recordings, panoramas, and cameras streamed from a robot to a
workstation. Nothing is tracked, so it needs no cuVSLAM: only the [setup](setup.md).

Its config is a **camera list**, in [examples/televiz/configs/fixed/](https://github.com/NVIDIA/IsaacCapture/tree/main/examples/televiz/configs/fixed). A camera list is the form of the `camera_viz` example of
earlier releases; its configs run here unchanged (in a headset on a Jetson Orin each camera
needs `compositor: builtin`):

```bash
python -m isaaccapture_examples.televiz examples/televiz/configs/fixed/multi_camera.yaml
```

<a id="recorded-camera-streaming"></a>

<a id="first-run-a-recording-no-camera"></a>

## First run: a recording, no camera

[configs/fixed/replay.yaml](https://github.com/NVIDIA/IsaacCapture/blob/main/examples/televiz/configs/fixed/replay.yaml) replays
a test clip through the same path a live camera uses. Fetch the clip with
Git LFS if your checkout holds only its pointer, then run:

```bash
git lfs pull --include="examples/televiz/cameras/test_data/recording.mp4"
python -m isaaccapture_examples.televiz examples/televiz/configs/fixed/replay.yaml                 # XR headset (default)
python -m isaaccapture_examples.televiz examples/televiz/configs/fixed/replay.yaml --mode window   # desktop window instead
```

In XR mode, open the printed client URL in the headset’s browser, accept the host’s
certificate, and click **Connect** ([5. Connect an XR headset](../../teleop/quick_start.md#connect-xr-headset)). On a Jetson Orin see
[On a Jetson](setup.md#televiz-jetson) first.

**You should see** the source come up, a live status panel, and the clip looping on a plane:

```default
[video] opening...
[video] connected
[video] streaming
televiz_cameras  xr · local · 1 camera
```

To play a file of your own, see [Your own recording](#your-own-recording).

<a id="camera-streaming-first-session"></a>

In the headset, check:

- **Playback:** one plane is visible and the clip loops, the same image in both eyes.
- **Lazy recentering:** look more than 45° away for about a second; the plane glides back in
  front of you.
- **Controllers:** right-stick click recenters, `A` changes the lock mode, `Y` restores
  the config.

Stay connected for two minutes: the picture keeps updating with no freezing, flicker or wrong
colors. If a check fails, see [Troubleshooting](setup.md#televiz-troubleshooting).

<a id="camera-streaming-live-camera"></a>

<a id="live-cameras"></a>

## Live cameras

Set the camera up first ([Cameras](setup.md#televiz-cameras)). Then keep `source: local`, edit the device,
resolution and frame rate in the camera’s config, and run it:

```bash
python -m isaaccapture_examples.televiz examples/televiz/configs/fixed/v4l2.yaml     # or oakd.yaml / zed.yaml / argus_shw5g.yaml
```

**You should see** the startup lines with the camera’s tag (`[v4l2]`, `[oakd]`, `[zed]`,
`[argus]`) and the live feed, one plane per entry of the list. A node without the configured
resolution logs `requested 1920x1080, got 1280x720` with `0.0 submit/s`.

`v4l2.yaml` defaults to a ZED Mini’s 2560×720 UVC mode, which shows the packed side-by-side
image on one plane. For per-eye stereo use `zed.yaml` (`type: zed`, `stereo: true`).

<a id="your-own-recording"></a>

## Your own recording

In [configs/fixed/replay.yaml](https://github.com/NVIDIA/IsaacCapture/blob/main/examples/televiz/configs/fixed/replay.yaml) point `path` at a file OpenCV’s FFmpeg
backend reads (mp4, mkv or webm). A missing or unreadable file fails at once:

```yaml
cameras:
  - name: replay
    type: video
    path: ../../cameras/test_data/recording.mp4   # relative to this YAML's directory
    loop: true                         # false = hold the last frame at end of file
    fps: 0                             # 0 = the file's native rate
    stereo: false                      # true = split a side-by-side recording into eyes
```

To show cameras that are captured on another machine, see [Camera Streaming](../camera_streaming.md).

<a id="televiz-untracked-view"></a>

<a id="display-surfaces"></a>

## Display surfaces

A camera list shows one surface per camera. The default is a flat plane; wide and
panoramic sources look better on a curved one. Set `shape` per camera under
`display.placements.<name>`:

| Shape            | Behavior                                                                                                                                              |
|------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------|
| `quad` (default) | Flat plane. All lock modes apply.                                                                                                                     |
| `cylinder`       | Curved arc facing you: `cylinder_radius_m` (default 2.0) sets its distance and<br/>`cylinder_angle_deg` (default 90) its width. All lock modes apply. |
| `equirect`       | Full 360°×180° sphere around you, for equirectangular panoramas. Lock modes don’t<br/>apply.                                                          |

Curved shapes exist only in XR mode. Surfaces are composited by the OpenXR runtime
([OpenXR composition layers](../../development/visualization.md#openxr-composition-layers)); for a flat plane,
`compositor: builtin` uses the visualization module’s compositor instead, which a Jetson
Orin needs ([Jetson Orin, XR](../../development/visualization.md#orin-openxr-composition)).

<a id="aiming-an-equirect"></a>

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

<a id="televiz-fixed-placement"></a>

<a id="placement-and-lock-modes"></a>

## Placement and lock modes

Each camera’s entry under `display.placements.<name>` sets where its surface sits.
`lock_mode` says how the surface follows you:

| Mode     | Behavior                                                                                                                                                     |
|----------|--------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `lazy`   | The default. Stays where it was placed, and glides back in front of you once you have<br/>looked away (`look_away_angle_deg`, 45° by default) or moved away. |
| `world`  | Stays where it was placed.                                                                                                                                   |
| `gimbal` | Follows your position but not your rotation: turn your head and it stays where it is,<br/>walk and it comes with you.                                        |
| `head`   | Stays in front of your eyes.                                                                                                                                 |

The surface is `distance` metres away, and `size: [width, height]` in metres sets its size.

<a id="camera-streaming-controls"></a>

<a id="controller-bindings"></a>

## Controller bindings

In the headset the controllers retune the view live, for every camera at once: the right hand
changes how the picture reads, the left its size and shape.

![Fixed view controller bindings. Left controller: the stick adjusts the active shape,
Y resets the view, X cycles the shape. Right controller: the stick sets the stereo
plane gap and its click recenters, B switches mono and stereo, A cycles the lock mode.](../../_images/televiz-controller-guide-fixed.png)

The fixed view’s bindings at a glance.

| Input             | What it does                                                                                             |
|-------------------|----------------------------------------------------------------------------------------------------------|
| Right stick ←/→   | The gap between the two eyes’ planes, for stereo pictures; on `equirect` it pans the<br/>panorama.       |
| Right stick click | Recenter on your view.                                                                                   |
| `A`               | Cycles the lock mode: `world` → `head` → `gimbal` → `lazy`.                                              |
| `B`               | Mono or stereo: both eyes see the left image, or each its own.                                           |
| `X`               | Cycles the shape: `quad` → `cylinder` → `equirect`. Not on a Jetson Orin, which<br/>shows a `quad` only. |
| `Y`               | Reset: back to the YAML’s values.                                                                        |
| Left stick        | Size and height of a `quad`, arc and height of a `cylinder`, span of an<br/>`equirect`.                  |

A change shows for about 2.5 seconds on a panel in the headset, and on the
[status panel](#televiz-status-panel). Nothing is written back to the YAML.

### Control settings

The settings are under
`display.controls`:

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

[configs/fixed/zed.yaml](https://github.com/NVIDIA/IsaacCapture/blob/main/examples/televiz/configs/fixed/zed.yaml) shows the
limits of each control.

<a id="stereo-plane-distance"></a>

### Stereo plane distance

A stereo layer draws each eye’s image on its own plane. `stereo_plane_distance_cm` sets the
gap between them: at zero both eyes share one plane, and widening it pushes the scene back.

```yaml
display:
  placements:
    zed:
      distance: 1.0                  # how far away the planes are, in meters
      stereo_plane_distance_cm: 5.0  # how far apart they are, in centimeters
```

The right stick adjusts it in 0.1 cm steps, up to the headset’s measured IPD. The status panel
shows the current and a suggested value (for example `5.0/5.2`). It is separate from the
camera’s lens baseline, and has no effect on an equirect sphere.

<a id="recenter"></a>

### Recenter

Recentering puts the surfaces back in front of you: click the right stick. The fixed view
reads no keys; the space key recenters the [stabilized view](stabilized_view.md#televiz-recenter).

<a id="televiz-list-configuration"></a>

<a id="configuration"></a>

## Configuration

In the list form each entry of `cameras` becomes its own surface (and, in split mode, its
own RTP port). [configs/fixed/](https://github.com/NVIDIA/IsaacCapture/tree/main/examples/televiz/configs/fixed) has a commented
YAML per source kind. Abbreviated:

#### NOTE
A list that holds **exactly one stereo camera** on a flat plane, opened on this machine
(`source: local`), runs the [stabilized view](stabilized_view.md) when cuVSLAM is
installed. `pose: {type: none}`
at the top level of the file keeps it fixed. The shipped `zed.yaml` and
`synthetic_room.yaml` set it; add it to your own list. `--check` prints which view a
file runs.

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

<a id="televiz-status-panel"></a>

<a id="status-panel"></a>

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
