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
covers setup, running the example and troubleshooting.
[Camera Streaming](https://nvidia.github.io/IsaacCapture/main/references/camera_streaming.html)
covers deployment to a robot and streaming from it.

The guide sources ([televiz.rst](../../../docs/source/references/televiz.rst), its pages in
[televiz/](../../../docs/source/references/televiz/),
[camera_streaming.rst](../../../docs/source/references/camera_streaming.rst)) are included
in this checkout for offline reading and documentation updates. Sample camera lists
are in [../configs/fixed/](../configs/fixed/).

See [Televiz commands](../commands.md) for setup flags, the viewer and the
sender. The [fixed view guide](fixed_view.md) covers recordings, surfaces,
placement, controller bindings, camera lists and the status panel.

## Cameras

Attach the camera to the machine that runs the example. The stabilized view needs both eyes of
one capture and a stereo calibration, so it takes fewer cameras than the fixed view:

| Camera | `type` | Extra setup | Fixed view | Stabilized view |
| --- | --- | --- | --- | --- |
| ZED 2 / Mini / X One | `zed` | [ZED](https://nvidia.github.io/IsaacCapture/main/references/televiz/setup.html#zed) | Yes | Yes, except the X One: it gives one image |
| OAK-D | `oakd` | [OAK-D](https://nvidia.github.io/IsaacCapture/main/references/televiz/setup.html#oak-d) | Yes | Yes |
| USB / UVC camera, such as a RealSense's colour node | `v4l2` | [USB / UVC cameras](https://nvidia.github.io/IsaacCapture/main/references/televiz/setup.html#usb-uvc-cameras) | Yes | No: it gives one image |
| Jetson Argus / GMSL | `argus` | [Jetson Argus / GMSL cameras](https://nvidia.github.io/IsaacCapture/main/references/televiz/setup.html#jetson-argus-gmsl-cameras) | Yes | Not supported yet |
| Video file | `video` | None | Yes, any video | A side-by-side stereo recording with its calibration file ([Your own recording](https://nvidia.github.io/IsaacCapture/main/references/televiz/stabilized_view.html#televiz-own-recording)) |
| Drawn test source | `synthetic` | None | Yes | Yes: the first run |
| Camera streamed from a robot | The camera's own, with `source: rtp` | [Camera Streaming](https://nvidia.github.io/IsaacCapture/main/references/camera_streaming.html) | Yes | Not supported yet |

### Jetson Argus / GMSL cameras

[configs/fixed/argus_shw5g.yaml](../configs/fixed/argus_shw5g.yaml) is
for a SENSING SHW5G stereo pair on a Jetson AGX Thor: independent Argus sessions for sensors
`0` and `1`, `repeat_capture: true`, `pair_emit_mode: both` and `swap_uv: true`.
Some SENSING driver stacks also need `nvargus-daemon` run with
`enableCamInfiniteTimeout=1`.
