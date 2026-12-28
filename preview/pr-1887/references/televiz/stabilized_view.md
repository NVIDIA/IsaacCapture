<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

<a id="stabilized-view"></a>

# Stabilized view

The stabilized view shows one stereo camera so that the picture stays where the camera is
looking. Televiz tracks the camera’s orientation with [cuVSLAM](https://github.com/nvidia-isaac/cuVSLAM) and shows the picture on a flat
plane that turns with the camera and moves with your head. When a robot turns its head, the
picture moves to where the robot now looks; when you turn your own head, it stays put.

The stabilization is 3DoF rotation only for now: the picture follows the camera’s turns, not its
moves from place to place, which one flat image cannot show.

It needs the [setup](setup.md) with [cuVSLAM added](setup.md#televiz-setup-stabilized).

<a id="televiz-first-run"></a>

<a id="first-run-a-drawn-room-no-camera"></a>

## First run: a drawn room, no camera

[configs/stabilized/synthetic.yaml](https://github.com/NVIDIA/IsaacCapture/blob/main/examples/televiz/configs/stabilized/synthetic.yaml) names no hardware:
the camera package draws a pair of eyes that turns slowly in a furnished room, and the tracker
follows it. Start without a display, which needs no headset and opens no window:

```bash
python -m isaaccapture_examples.televiz examples/televiz/configs/stabilized/synthetic.yaml \
    --mode none --max-runtime 10 --stats 5
```

**You should see** both stages at about 60 Hz. Each line starts with a time and its logger,
left out here, and other `INFO` lines come between:

```text
starting pipeline: camera:synthetic -> pose:cuvslam
camera:synthetic: 1280x720 rectified by the camera, 1280x720 out, fx=800.0 baseline=0.0630 m
pose:cuvslam tracks a 2x downsampled pair: 1280x720 -> 640x360
--- pipeline stats @ monotonic 1205058.7s ---
camera:synthetic   60.01 Hz  work   0.05 ms (p95   0.06)  wait   0.01 ms  age    0.0 ms (p95    0.1)  n=256
pose:cuvslam       60.01 Hz  work   0.38 ms (p95   0.48)  wait  16.22 ms  age    0.5 ms (p95    0.6)  n=256
```

Then run it in the headset, the default mode. On a Jetson Orin, run
[configs/stabilized/synthetic_orin.yaml](https://github.com/NVIDIA/IsaacCapture/blob/main/examples/televiz/configs/stabilized/synthetic_orin.yaml) in its place: it sets `composition:
builtin` under `render` ([On a Jetson](setup.md#televiz-jetson)):

```bash
python -m isaaccapture_examples.televiz examples/televiz/configs/stabilized/synthetic.yaml
```

The example attaches to the running CloudXR runtime, or starts one (accept the EULA on first
launch, or pass `--accept-eula`), and waits for the headset. Connect it as in
[5. Connect an XR headset](../../teleop/quick_start.md#connect-xr-headset).

**You should see** an image plane 2 m in front of you that starts to swing left and right after
two seconds, as the drawn camera turns.

In the headset, check:

- **The plane follows the camera:** it swings left and right as the drawn camera turns.
- **Head movement:** turn your head; the plane stays where it is.
- **Leaning:** lean or step sideways; the plane comes with you. The stabilization is rotation
  only.
- **Recenter:** press space in the terminal, or click the right stick; the plane comes back in
  front of you.

Stay connected for two minutes: the picture keeps updating with no freezing, flicker or wrong
colors. If a check fails, see [Troubleshooting](setup.md#televiz-troubleshooting).

<a id="televiz-stabilized-cameras"></a>

<a id="running-with-a-real-camera"></a>

## Running with a real camera

Set the camera up first ([Cameras](setup.md#televiz-cameras)), then start from its config in
[configs/stabilized/](https://github.com/NVIDIA/IsaacCapture/tree/main/examples/televiz/configs/stabilized):

| Camera                          | Config        | Notes                                                                                                                                                                                         |
|---------------------------------|---------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| A ZED stereo camera on USB      | `zed.yaml`    | The ZED SDK gives the calibration and the IMU.                                                                                                                                                |
| An OAK-D on USB 3               | `oakd.yaml`   | Tracks the gray pair and shows the colour camera’s picture (`mode: stereo_rgb`), which<br/>needs a model whose name ends in 97. `mode: stereo` shows the gray pair and runs on<br/>any OAK-D. |
| A side-by-side stereo recording | `replay.yaml` | No recording is shipped: name your own, with its calibration file.                                                                                                                            |

Check it once without a display, then run it in the headset:

```bash
python -m isaaccapture_examples.televiz examples/televiz/configs/stabilized/zed.yaml \
    --mode none --max-runtime 30 --stats 5
python -m isaaccapture_examples.televiz examples/televiz/configs/stabilized/zed.yaml
```

**You should see** an image plane 2 m in front of you, locked to the camera: turn your head and
it stays put, rotate the camera and it turns with it. With an IMU, hold the camera still for
the first two seconds while gravity is measured. A camera that delivers nothing ends the run
after 15 seconds with an error. When tracking is lost the picture stays where it is, and the
headset says `tracking lost` until it is back.

<a id="televiz-own-recording"></a>

<a id="your-own-recording"></a>

### Your own recording

A stereo recording is one video with the left and the right eye side by side,
unrectified. In [configs/stabilized/replay.yaml](https://github.com/NVIDIA/IsaacCapture/blob/main/examples/televiz/configs/stabilized/replay.yaml) set
`source.camera.path` to it and `source.calibration` to its calibration file, in the format
of [configs/stabilized/calibrations/calibration_params.yaml](https://github.com/NVIDIA/IsaacCapture/blob/main/examples/televiz/configs/stabilized/calibrations/calibration_params.yaml) (`K1`, `D1`, `K2`,
`D2`, `R` and `T` in OpenCV’s conventions, and one eye’s `image_width` and
`image_height`). Two recordings, one per eye, become one with:

```bash
ffmpeg -i left.mp4 -i right.mp4 -filter_complex hstack sbs.mp4
```

<a id="televiz-stabilize-a-list"></a>

<a id="stabilizing-a-fixed-view-config"></a>

### Stabilizing a fixed-view config

A [fixed view](fixed_view.md) config can run stabilized as it is, without rewriting it in
this view’s form. The file must list exactly one camera, a stereo one (a ZED, an OAK-D in a
stereo mode, or the drawn room), shown on a flat plane. The camera must be opened on this
machine (`source: local`, not `source: rtp`), because the tracker reads the stereo
calibration from the camera itself. Then:

1. Install cuVSLAM ([Add the stabilized view](setup.md#televiz-cuvslam)).
2. Delete the line `pose: {type: none}` from the file, if it has one. The shipped
   `configs/fixed/zed.yaml` and `synthetic_room.yaml` have it.

`--check` prints which view a file runs, and why.

<a id="televiz-placement"></a>

<a id="televiz-controls"></a>

<a id="televiz-recenter"></a>

<a id="placement-and-controls"></a>

## Placement and controls

Lock modes and the controller layout work as in the fixed view; see its
[placement and lock modes](fixed_view.md#televiz-fixed-placement) and
[controller bindings](fixed_view.md#camera-streaming-controls). The stabilized view differs in these
points:

![Stabilized view controller bindings. Left controller: the stick sets the picture's
size and height, Y resets the view, X switches the stabilization. Right controller:
the stick sets the stereo plane gap and its click recenters, B switches mono and
stereo, A cycles the lock mode.](../../_images/televiz-controller-guide-stabilized.png)

The stabilized view’s bindings at a glance.

- **Where the keys are:** in `placement`, for the one picture, and not per camera.
- **Default lock mode:** `gimbal`. In every mode but `head` the picture also turns with the
  camera; in `head` nothing is stabilized.
- **Size:** with `size` left out the picture covers the camera’s field of view, so what it
  shows keeps its true angular size.
- **X:** switches the stabilization off and on. Off, the picture no longer turns with the
  camera. The picture is always a flat plane, so there is no shape to cycle.
- **Left stick:** the picture’s size (←/→) and height (↑/↓).
- **Recenter:** the right stick’s click, or **space** in the run terminal or in the window.
  It also starts the tracker over, which clears drift and a tilted world: keep the camera
  still for a moment. After a recenter on the headset itself, recenter the example too.
- **Readout:** a change shows on the panel in the headset and in the log.

### Changing the bindings

The layout is the `bindings` section. Each line gives one function its
input, and `none` takes it away:

```yaml
bindings:
  recenter: right_thumbstick       # click
  lock_mode: right_primary         # A
  mono_stereo: right_secondary     # B
  reset: left_secondary            # Y
  stabilization: left_primary      # X
  size: left_thumbstick_x
  height: left_thumbstick_y
  stereo_gap: right_thumbstick_x
```

A button is `left_` or `right_` followed by `squeeze`, `trigger`, `primary`,
`secondary` or `thumbstick`; a stick axis ends in `thumbstick_x` or `thumbstick_y`.

#### NOTE
Controllers worn for teleoperation already give their buttons a meaning. In a config for
such a rig, leave `bindings` out, which binds nothing, or set `hold: left_squeeze` so
that every binding acts only while the left grip is held.

<a id="televiz-configuration"></a>

<a id="configuration"></a>

## Configuration

A single YAML drives the example. Every key is shown below with its
default. An unknown key is an error, and a relative path is resolved against the config file’s
directory. `--check` prints the resolved values, and
[configs/stabilized/](https://github.com/NVIDIA/IsaacCapture/tree/main/examples/televiz/configs/stabilized) has a commented YAML per camera.

### The whole configuration, with its defaults

```yaml
display:
  mode: xr                   # xr | window | none
  window_width: 1280         # window mode
  window_height: 720
  window_fov_deg: 70.0       # the window camera's vertical field of view
  cloudxr: {...}             # xr: variables for the CloudXR runtime, by name

source:
  camera: {...}              # one entry of a cameras: list
  calibration: ""            # stereo calibration YAML, for a camera that
                             # stores none
  rectify_alpha: 0.0         # for images the example rectifies. 0: zoom in
                             # until valid pixels fill the frame; 1: keep
                             # every source pixel; -1: use the rectification
                             # stored in the calibration file

pose:
  type: cuvslam              # cuvslam | none (none: display.mode none, or
                             # a cameras list shown in the fixed view)
  mode: slam                 # vo: odometry only, smooth but it drifts
                             # slam: odometry with loop closure
  downsample: 0              # of the pair the tracker reads; the picture
                             # keeps its resolution. 0: automatic, near
                             # VGA; 1: off; 2; 4
  sync: false                # slam: loop closure on the tracking thread
  camera: ""                 # in a cameras list: the camera to track

corrections:
  gravity_align_s: 2.0       # hold the first pose this long and level the
                             # world from the camera's IMU; 0 skips it, as
                             # does a camera without an IMU

placement:
  lock_mode: gimbal          # gimbal | world | lazy | head
  distance: 2.0              # metres from the viewer
  size: null                 # [width, height] in metres; null: the
                             # camera's field of view at that distance
  offset_x: 0.0              # metres to the right of straight ahead
  offset_y: 0.0              # metres up; both as the camera sees it, and
                             # in head mode as you do
  look_away_angle_deg: 45.0  # lazy: the picture this far from where you look,
  reposition_distance: 0.5   # or this many metres from where it would be
                             # seated now (0: the angle alone decides),
  reposition_delay_s: 0.5    # for this long, brings it back
  transition_duration_s: 0.3 # over this long
  stereo_plane_distance_cm: 0.0
                             # the gap between the two eyes' planes,
                             # within -10..10 and held at nine tenths of
                             # the distance between your eyes

render:
  stereo: true               # false: both eyes show the same image
  composition: openxr        # openxr: the runtime composites the plane
                             # builtin: the visualization module draws it,
                             # for a runtime that shows a native quad black
                             # (the CloudXR runtime on a Jetson Orin)

viewpoint:
  recenter_on_first_pose: true
  auto_relatch: false        # true: recenter when the headset's origin jumps
  auto_recenter_threshold_m: 0.0
                             # recenter when the head stays farther than
                             # this from the anchor; 0: off
  latch: gravity             # gravity: a recenter changes heading and
                             # position only, so it cannot tilt the world
                             # 6dof: match the full attitudes
  anchor_eye: left           # the eye placed at the camera's optical
                             # centre: left | right | midpoint

bindings:                    # none: no controller input
  hold: none                 # an input that must be held for the others
  recenter: none
  lock_mode: none
  mono_stereo: none
  reset: none
  stabilization: none
  size: none
  height: none
  stereo_gap: none

controls:
  hud: true                  # show a change on a panel in the headset
  deadzone: 0.2              # a stick this near its centre is at rest
  size_rate_m_per_s: 0.5     # what a stick held all the way changes
  offset_rate_m_per_s: 0.5   # in a second
  plane_distance_rate_cm_per_s: 2.0

pipeline:
  stats_interval_s: null     # seconds between statistics; --stats replaces it
  max_runtime_s: null        # --max-runtime replaces it
  stop_timeout_s: 5.0        # time the stages get to stop
```

A camera that is shown as the picture of its one colour sensor, such as the OAK-D of
`oakd.yaml`, needs `render.stereo: false`, and `anchor_eye: midpoint` puts that picture
between the eyes.

<a id="televiz-tracker-modes"></a>

<a id="tracker-modes"></a>

### Tracker modes

`pose.mode` chooses how cuVSLAM tracks the camera:

- `slam`, the default: visual odometry with loop closure, which keeps the orientation from
  drifting (within a degree over 15 minutes with the drawn room).
- `vo`: visual odometry alone. The orientation drifts one to two degrees a minute; a
  manual recenter puts the picture back in front of you.

<a id="televiz-statistics"></a>

<a id="statistics"></a>

## Statistics

With `--stats S`, or `pipeline.stats_interval_s` in the config, the view prints one
line per stage every `S` seconds:

```text
--- pipeline stats @ monotonic 1205058.7s ---
camera:synthetic   60.01 Hz  work   0.05 ms (p95   0.06)  wait   0.01 ms  age    0.0 ms (p95    0.1)  n=256
pose:cuvslam       60.01 Hz  work   0.38 ms (p95   0.48)  wait  16.22 ms  age    0.5 ms (p95    0.6)  n=256
```

`Hz` is the steps a stage completed per second, `work` the processing time of a step (mean
and 95th percentile), `wait` the rest of the step, `age` how old the frame is when the
stage is done with it, and `n` the number of steps counted. With a display a third line,
`render:quad`, gives the view; its `age` is the end-to-end latency.
