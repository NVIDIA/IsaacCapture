<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# televiz

A stereo camera view for an XR headset that stays where the camera is
looking: the stabilized view. The camera's orientation is tracked with
[cuVSLAM](https://github.com/nvidia-isaac/cuVSLAM), and the picture is shown on
a flat plane that turns with the camera and moves with your head. For now the
stabilization is rotation only: the picture follows the camera's turns, not
its movement from place to place. That is what it does with one stereo
camera on something that moves on its own, such as a robot's head.

It also has a fixed view, which shows cameras without tracking them, each
simply placed in front of you: several at once, single-view cameras, recordings, and cameras streamed
from a robot to a workstation. Those cameras, the streaming and the setup
script are the example's camera package, in [cameras/](cameras/), which also
installs on a robot without the rest.

The [Televiz guide](https://nvidia.github.io/IsaacCapture/main/references/televiz.html)
covers setup, the first run without a camera, using your own camera or recording,
and troubleshooting.
[Camera Streaming](https://nvidia.github.io/IsaacCapture/main/references/camera_streaming.html)
covers cameras streamed from a robot to a workstation.

The guide sources ([televiz.rst](../../docs/source/references/televiz.rst), its pages in
[televiz/](../../docs/source/references/televiz/),
[camera_streaming.rst](../../docs/source/references/camera_streaming.rst)) are
included in this checkout for offline reading and documentation updates.

## Which view a config runs

One command runs both views, and the config file decides which.

| View | Config | Holds | Needs cuVSLAM |
| --- | --- | --- | --- |
| [Fixed](cameras/fixed_view.md) | A camera list in [configs/fixed/](configs/fixed/) | Any number of cameras under `cameras` | No |
| [Stabilized](stabilized_view.md) | [configs/stabilized/](configs/stabilized/) | One stereo camera under `source.camera` | Yes |

One exception is a camera list that holds **exactly one stereo camera**.
It is stabilized when cuVSLAM is installed, unless the file sets `pose: {type: none}`.
The camera (a ZED, an OAK-D in a stereo mode, or the drawn room) must be shown
on a flat plane and opened on this machine (`source: local`, not `source: rtp`)
because the tracker reads the calibration from the camera itself.
The shipped `zed.yaml` and `synthetic_room.yaml` in `configs/fixed/` set
`pose: {type: none}` at the top level to keep the view fixed.
See [Stabilizing a fixed-view config](https://nvidia.github.io/IsaacCapture/main/references/televiz/stabilized_view.html#televiz-stabilize-a-list).

`--check` says which view a file runs and why. See [Televiz commands](commands.md)
for setup flags, command options, display modes and CloudXR settings, and the
[camera package](cameras/README.md) for supported sources.

## How it works

A stabilized run is a pipeline of stages, each on its own thread, that hand each other the newest
result: `camera -> tracker -> view`. A camera list is run by the camera package's viewer.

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
  package and rectifies, on the camera's GPU, images that the camera does not.
- **The tracker stage** runs cuVSLAM on the gray pair, downsampled to near VGA. The picture
  keeps its resolution.
- **The view stage** joins each image to the pose of the same timestamp and places one flat
  plane: a native OpenXR quad layer on a `VizSession` in the headset, drawn by the example in
  the window.
- **The viewer** adds one layer per enabled camera to a `VizSession` and submits each frame
  to it. Placement is application policy: the visualization module renders a layer at
  whatever pose the application sets.

## External materials

The guide's setup has you run `fetch_cuvslam`, which downloads cuVSLAM
[17.0.1](https://github.com/nvidia-isaac/cuVSLAM/releases/tag/v17.0.1): its
wheel where the release has one for your Python and system (today Python 3.12
on Ubuntu 24.04, x86_64 or a Jetson Thor), and otherwise its C++ SDK and
source, from which it builds the Python package. Downloads are kept in
`~/cuvslam` (`--prefix` names another directory), and `--build` builds where
there is a wheel too.

cuVSLAM is not part of Isaac Capture and is not distributed with it. It is
licensed under the
[NVIDIA Community License](https://github.com/nvidia-isaac/cuVSLAM/blob/v17.0.1/LICENSE),
dated February 25, 2026, which includes a restriction to NVIDIA Platforms;
`--accept-license` accepts it. A ZED camera needs the ZED SDK, whose
`get_python_api.py` downloads its Python API. Each keeps its own license; the
Apache-2.0 license of Isaac Capture does not apply to it.

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or
interacts with external materials. Those retrieved materials are not
distributed with this software and are governed solely by separate terms,
conditions and licenses. You are solely responsible for finding, reviewing and
complying with all applicable terms, conditions, and licenses, and for
verifying the security, integrity and suitability of any retrieved materials
for your specific use case. This software is provided "AS IS", without warranty
of any kind. The author makes no representations or warranties regarding any
retrieved materials, and assumes no liability for any losses, damages,
liabilities or legal consequences from your use or inability to use this
software or any retrieved materials. Use this software and the retrieved
materials at your own risk.
