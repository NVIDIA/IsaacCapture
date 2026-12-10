<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# televiz_cameras

The camera package of the [televiz](..) example: its camera sources, the viewer
of the fixed view, which shows cameras without tracking, the RTP H.264 sender that streams them from
a robot to a workstation, and the setup script. View live cameras, recorded
video, or synthetic feeds in an XR headset or desktop window.

It is a package of its own because the sender runs on a robot without
`isaaccapture`: `../televiz.sh deploy` copies this folder and the camera lists of
`../configs/fixed`. On a workstation,
`televiz.sh setup` installs it together with televiz, which shows the cameras:
`python -m isaaccapture_examples.televiz <config>`.

The [Televiz guide](https://nvidia.github.io/IsaacCapture/main/references/televiz.html)
is the primary documentation for setup, commands, supported cameras, configuration,
controller bindings, and troubleshooting.
[Camera Streaming](https://nvidia.github.io/IsaacCapture/main/references/camera_streaming.html)
covers deployment to a robot and streaming from it.

The guide sources ([televiz.rst](../../../docs/source/references/televiz.rst), its pages in
[televiz/](../../../docs/source/references/televiz/),
[camera_streaming.rst](../../../docs/source/references/camera_streaming.rst)) are included
in this checkout for offline reading and documentation updates. Sample camera lists
are in [../configs/fixed/](../configs/fixed/).
