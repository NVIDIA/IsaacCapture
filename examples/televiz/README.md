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

`televiz.sh setup` builds the example's environment. The
[Televiz guide](https://nvidia.github.io/IsaacCapture/main/references/televiz.html)
is the primary documentation for setup, the first run without a camera,
supported cameras, display modes, configuration, and troubleshooting.
[Camera Streaming](https://nvidia.github.io/IsaacCapture/main/references/camera_streaming.html)
covers cameras streamed from a robot to a workstation.

The guide sources ([televiz.rst](../../docs/source/references/televiz.rst), its pages in
[televiz/](../../docs/source/references/televiz/),
[camera_streaming.rst](../../docs/source/references/camera_streaming.rst)) are
included in this checkout for offline reading and documentation updates.
Sample configurations are in [configs/fixed/](configs/fixed/), the camera lists of the
fixed view, and [configs/stabilized/](configs/stabilized/).

## External materials

The guide's setup has you run `fetch_cuvslam`, which downloads cuVSLAM
[17.0.1](https://github.com/nvidia-isaac/cuVSLAM/releases/tag/v17.0.1): its
wheel where the release has one for your Python and system, and otherwise its
C++ SDK and source, from which it builds the Python package.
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
