<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Agent notes — `camera_v4l2` plugin

**CRITICAL (non-optional):** Before editing this package, complete the mandatory **`AGENTS.md` preflight** in [`../../../AGENTS.md`](../../../AGENTS.md) (read every applicable `AGENTS.md` on your paths, not just this file).

The rules every camera plugin follows are under "Publishing cameras" in [`../../core/camera/AGENTS.md`](../../core/camera/AGENTS.md). Read them first; what follows is this plugin's own.

- **The kernel's headers and nothing else.** The plugin is built whenever plugins are, with no build option, and the Python wheel bundles it under `isaaccapture/plugins/camera_v4l2`, where a plugin's binary must not need a shared library the wheel does not ship ([`src/core/AGENTS.md`](../../core/AGENTS.md)). So it must not gain a library: no `libv4l2`, no vendor SDK. A format's value that older kernel headers lack is spelt out with `v4l2_fourcc`.
- **The plugin publishes pixels the driver delivers; it does not decode.** A compressed format (MJPEG, H.264) is not a format of this plugin. A new format is added to `FORMATS` with the copy that takes it to a pixel format of the camera library; `yuyv` is published as the camera sends it, not converted to RGB, which is a reader's choice.
- **One copy.** The driver fills its own buffers (`V4L2_MEMORY_MMAP`), and the frame is copied once into the slot readers look at. For a stereo format that copy is `split_pixel_pairs`; do not split into a buffer of the plugin's and copy again.
- **A camera comes up the same way every time.** A device keeps the format, size and rate its last user set. A camera that names no size gets the largest the device lists, and one that names no rate the highest the size has; do not fall back to what the device happens to be set to while the driver lists its sizes.
- **A camera the backend chose stays that device.** A camera found by `discover()`, or one that names no `device`, is kept under the port's link in `/dev/v4l/by-path` (`lasting_path_of`), because a node's number goes to whichever device the kernel finds next. A `device` the user wrote is opened as written.
- **A stereo camera is one device.** Both images come out of one buffer, with one frame number and one time, so they are one capture by construction. Two video nodes are two cameras; do not pair them here.
- **Any failure that needs the device leaves that camera out.** The reason goes back with the entry, and the plugin logs it. Only an option the backend does not accept throws, and it is checked before the device is opened, so the unit tests need no camera.
- **The camera streams from the moment it is opened.** `VIDIOC_STREAMON` is part of opening, so that what stops a camera from starting (a busy device, a USB bus without room) is the reason it is left out, logged once, and not an error of the camera's thread every two seconds.
- **A camera that is gone is reported lost, not recovered here.** An error from the device, or two seconds of streaming without a frame, ends the thread; the plugin closes the camera with the source and opens it again. The device is opened without blocking, and the thread waits in `poll` in short steps, so that `stop()` is prompt and a device that went away holds nothing.
- **Every buffer goes back to the driver**, whether its frame was published, dropped for want of a free slot, or incomplete.
- **Device tests take the camera exclusively.** A device streams for one process at a time, so the cases carry a CTest `RESOURCE_LOCK`, and each begins by skipping when no camera with its format is plugged in.
- **Colour comes from the driver.** `color_range` and `color_matrix` of a `yuyv` stream are the driver's, with V4L2's defaults for what it leaves open (`V4L2_MAP_YCBCR_ENC_DEFAULT`, `V4L2_MAP_QUANTIZATION_DEFAULT`); do not assume a range the driver did not state.
