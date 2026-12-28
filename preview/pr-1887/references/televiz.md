<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

<a id="televiz"></a>

# Televiz

Televiz is an example that shows cameras in an XR headset. It has two views, and one setup
serves both.

**Fixed view**

![Televiz with several camera feeds, one plane per camera](../_images/camera_viz_2d.gif)

Any number of cameras, each on its own surface placed in front of you: single-view
cameras, recordings, panoramas, and cameras streamed from a robot.

[Fixed view](televiz/fixed_view.md)

**Stabilized view**

![Televiz in a headset: a camera's picture that turns as the camera turns](../_images/televiz_headset.gif)

One stereo camera. The picture stays where the camera is looking: when a robot turns
its head the picture moves with it, and when you turn your own head it stays put.

[Stabilized view](televiz/stabilized_view.md)

<a id="start-here"></a>

## Start here

1. [Set up](televiz/setup.md) the example. One environment runs both views.
2. Run a view’s first example, which needs no camera:
   [the fixed view](televiz/fixed_view.md#recorded-camera-streaming) or
   [the stabilized view](televiz/stabilized_view.md#televiz-first-run).
3. Set up [your camera](televiz/setup.md#televiz-cameras), then run it from the view’s page.

<a id="televiz-camera-lists"></a>

<a id="which-view-a-config-runs"></a>

## Which view a config runs

One command runs both views, and the config file decides which:

|               | Fixed view                                                                                                                           | Stabilized view                                                                                                              |
|---------------|--------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------|
| Config        | A camera list, in [examples/televiz/configs/fixed/](https://github.com/NVIDIA/IsaacCapture/tree/main/examples/televiz/configs/fixed) | [examples/televiz/configs/stabilized/](https://github.com/NVIDIA/IsaacCapture/tree/main/examples/televiz/configs/stabilized) |
| Holds         | Any number of cameras under `cameras`                                                                                                | One stereo camera under `source.camera`                                                                                      |
| Needs cuVSLAM | No                                                                                                                                   | Yes                                                                                                                          |
| Guide         | [Fixed view](televiz/fixed_view.md)                                                                            | [Stabilized view](televiz/stabilized_view.md)                                                               |

One exception: a camera list that holds exactly one stereo camera is stabilized when cuVSLAM
is installed, unless the file sets `pose: {type: none}`
([details](televiz/stabilized_view.md#televiz-stabilize-a-list)). `--check` says which view a file runs, and why.

The example lives at [examples/televiz/](https://github.com/NVIDIA/IsaacCapture/tree/main/examples/televiz) and draws with the
[visualization module](../development/visualization.md). It does not send robot commands or
record demonstrations; see [Next steps](#next-steps) for those.

#### NOTE
**Coming from** `camera_viz`? This example replaces it, and its fixed view is what
`camera_viz` showed. The script `examples/camera_viz/camera_viz.sh` is now
`examples/televiz/televiz.sh`, the module `isaaccapture_examples.camera_viz` is now
`isaaccapture_examples.televiz`, and `deploy` copies the sender to `~/televiz_cameras`
on the robot, no longer `~/camera_viz`. Your configs are read as before.

<a id="televiz-how-it-works"></a>

### How it works

A stabilized run is a pipeline of stages, each on its own thread, that hand each other the newest
result: `camera -> tracker -> view`. A camera list is run by the camera package’s viewer.

```text
examples/televiz/
├── configs/
│   ├── fixed/             — the camera lists, one YAML per source kind
│   └── stabilized/        — one YAML per camera, and an example calibration
├── python/isaaccapture_examples/televiz/
│   ├── app.py             — command line, CloudXR runtime, session, shutdown
│   ├── fetch_cuvslam.py   — downloads, builds and installs cuVSLAM
│   ├── pipeline/          — config, stage base, mailboxes, statistics
│   ├── sources/           — the camera stage and its rectification
│   ├── stages/            — the tracker stage and the corrections to its pose
│   └── render/            — the plane, its placement and controls, recenter, the window
├── televiz.sh             — setup / loopback / deploy / service-*
└── cameras/               — the camera package
    └── python/isaaccapture_examples/televiz_cameras/
        ├── viewer.py          — the viewer of a camera list
        ├── camera_streamer.py — robot-side RTP sender
        ├── sources/           — V4L2 / OAK-D / ZED / Argus / video / synthetic / RTP
        ├── transports/        — RTP sender and receiver
        ├── placements/        — the lock modes
        └── controls/          — controller bindings, shapes, the in-headset panel
```

- **The camera stage** opens `source.camera` through `build_stereo_camera` of the camera
  package and rectifies, on the camera’s GPU, images that the camera does not.
- **The tracker stage** runs cuVSLAM on the gray pair, downsampled to near VGA. The picture
  keeps its resolution.
- **The view stage** joins each image to the pose of the same timestamp and places one flat
  plane: a native OpenXR quad layer on a `VizSession` in the headset, drawn by the example in
  the window.
- **The viewer** adds one layer per enabled camera to a `VizSession` and submits each frame
  to it. Placement is application policy: the visualization module renders a layer at
  whatever pose the application sets.

<a id="next-steps"></a>

## Next steps

- [Stream cameras from a robot](camera_streaming.md#split-mode).
- [Share the XR session with teleoperation](../development/visualization.md#sharing-the-xr-session) and map inputs with
  the [retargeting interface](retargeting/index.md).
- Control a physical SO-101 and record demonstrations with
  [LeRobot](../integrations/lerobot/data_collection_real.md).
- Teleoperate a simulated SO-101 and record demonstrations with
  [Isaac Lab](../integrations/lerobot/data_collection_sim.md).
- Read about the compositor underneath in [Visualization Module](../development/visualization.md).

<!-- Links to sections of the former single-page guide: each goes on to the section's new page. -->

<script>
(function () {
  var moved =
    {"a-camera-list-s-configuration": "televiz/fixed_view.html#televiz-list-configuration",
    "aiming-an-equirect": "televiz/fixed_view.html#aiming-an-equirect",
    "camera-cloudxr-runtime": "televiz/setup.html#camera-cloudxr-runtime",
    "camera-streaming-controls": "televiz/fixed_view.html#camera-streaming-controls",
    "camera-streaming-external-venv": "televiz/setup.html#camera-streaming-external-venv",
    "camera-streaming-first-session": "televiz/fixed_view.html#camera-streaming-first-session",
    "camera-streaming-jetson-cuda": "televiz/setup.html#camera-streaming-jetson-cuda",
    "camera-streaming-live-camera": "televiz/fixed_view.html#camera-streaming-live-camera",
    "camera-streaming-oakd-usb": "televiz/setup.html#camera-streaming-oakd-usb",
    "camera-streaming-sources": "televiz/setup.html#camera-streaming-sources",
    "camera-streaming-troubleshooting": "televiz/setup.html#camera-streaming-troubleshooting",
    "camera-streaming-web-client": "televiz/setup.html#camera-streaming-web-client",
    "cloudxr-runtime-flags": "televiz/setup.html#camera-cloudxr-runtime", "command-overview":
    "televiz/setup.html#command-overview", "configuration":
    "televiz/stabilized_view.html#televiz-configuration", "controller-bindings":
    "televiz/fixed_view.html#camera-streaming-controls", "cuvslam":
    "televiz/setup.html#televiz-cuvslam", "display-modes":
    "televiz/setup.html#televiz-display-modes", "display-surfaces":
    "televiz/fixed_view.html#televiz-untracked-view",
    "first-run-a-drawn-room-no-camera-required":
    "televiz/stabilized_view.html#televiz-first-run", "first-run-without-tracking-a-recording":
    "televiz/fixed_view.html#recorded-camera-streaming", "how-it-works": "#televiz-how-it-works", "first-session-checklist":
    "televiz/fixed_view.html#camera-streaming-first-session", "jetson-argus-gmsl-cameras":
    "televiz/setup.html#jetson-argus-gmsl-cameras", "jetson-cuda-prerequisites":
    "televiz/setup.html#camera-streaming-jetson-cuda", "oak-d": "televiz/setup.html#oak-d",
    "oak-d-usb-permissions": "televiz/setup.html#camera-streaming-oakd-usb", "on-a-jetson":
    "televiz/setup.html#televiz-jetson", "placement-and-lock-modes":
    "televiz/fixed_view.html#televiz-fixed-placement", "recenter":
    "televiz/stabilized_view.html#televiz-recenter", "recorded-camera-streaming":
    "televiz/fixed_view.html#recorded-camera-streaming", "requirements":
    "televiz/setup.html#requirements", "running-with-a-real-camera":
    "televiz/stabilized_view.html#televiz-stabilized-cameras", "setup":
    "televiz/setup.html#televiz-setup", "setup-flags":
    "televiz/setup.html#televiz-cameras-setup", "statistics":
    "televiz/stabilized_view.html#televiz-statistics", "status-panel":
    "televiz/fixed_view.html#televiz-status-panel", "stereo-plane-distance":
    "televiz/fixed_view.html#stereo-plane-distance", "supported-sources":
    "televiz/setup.html#televiz-cameras", "televiz-cameras":
    "televiz/setup.html#televiz-cameras", "televiz-cameras-setup":
    "televiz/setup.html#televiz-cameras-setup", "televiz-configuration":
    "televiz/stabilized_view.html#televiz-configuration", "televiz-controls":
    "televiz/stabilized_view.html#televiz-controls", "televiz-cuvslam":
    "televiz/setup.html#televiz-cuvslam", "televiz-cuvslam-from-source":
    "televiz/setup.html#televiz-cuvslam-from-source", "televiz-display-modes":
    "televiz/setup.html#televiz-display-modes", "televiz-first-run":
    "televiz/stabilized_view.html#televiz-first-run", "televiz-headset-after-source-build":
    "televiz/setup.html#televiz-headset-after-source-build", "televiz-jetson":
    "televiz/setup.html#televiz-jetson", "televiz-list-configuration":
    "televiz/fixed_view.html#televiz-list-configuration", "televiz-own-recording":
    "televiz/stabilized_view.html#televiz-own-recording", "televiz-placement":
    "televiz/stabilized_view.html#televiz-placement", "televiz-recenter":
    "televiz/stabilized_view.html#televiz-recenter", "televiz-setup":
    "televiz/setup.html#televiz-setup", "televiz-setup-own-environment":
    "televiz/setup.html#televiz-setup-own-environment", "televiz-statistics":
    "televiz/stabilized_view.html#televiz-statistics", "televiz-status-panel":
    "televiz/fixed_view.html#televiz-status-panel", "televiz-tracker-modes":
    "televiz/stabilized_view.html#televiz-tracker-modes", "televiz-troubleshooting":
    "televiz/setup.html#televiz-troubleshooting", "televiz-untracked-view":
    "televiz/fixed_view.html#televiz-untracked-view",
    "tracked-or-untracked-which-one-a-config-runs": "#televiz-camera-lists", "tracker-modes":
    "televiz/stabilized_view.html#televiz-tracker-modes", "troubleshooting":
    "televiz/setup.html#televiz-troubleshooting", "untracked-usb-oak-d-zed-and-jetson-cameras":
    "televiz/fixed_view.html#camera-streaming-live-camera",
    "using-an-external-virtual-environment": "televiz/setup.html#televiz-setup-own-environment",
    "web-client-for-camera-visualization": "televiz/setup.html#camera-streaming-web-client",
    "your-own-recording": "televiz/stabilized_view.html#televiz-own-recording", "zed":
    "televiz/setup.html#zed", "sharing-the-xr-session-with-teleopsession":
    "../development/visualization.html#sharing-the-xr-session"};
  var section = window.location.hash.slice(1);
  if (Object.prototype.hasOwnProperty.call(moved, section)) {
    window.location.replace(moved[section]);
  }
})();
</script>
