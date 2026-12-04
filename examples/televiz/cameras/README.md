<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# televiz_cameras

The camera package of the [televiz](..) example: its camera sources, the viewer
that shows cameras without tracking, the RTP H.264 sender that streams them from
a robot to a workstation, and the setup script. View live cameras, recorded
video, or synthetic feeds in an XR headset or desktop window.

It is a package of its own because the sender runs on a robot without
`isaaccapture`: `cameras.sh deploy` copies this folder alone. On a workstation,
`cameras.sh setup` installs it together with televiz, which is what
`cameras.sh run` starts.

The [Televiz guide](https://nvidia.github.io/IsaacCapture/main/references/televiz.html)
and its second half,
[Cameras and Streaming](https://nvidia.github.io/IsaacCapture/main/references/televiz_cameras.html),
are the primary documentation for setup, commands, supported cameras, configuration,
controller bindings, deployment, and troubleshooting.

The [guide source](../../../docs/source/references/televiz_cameras.rst) is included
in this checkout for offline reading and documentation updates. Sample configurations
are in [configs/](configs/).
