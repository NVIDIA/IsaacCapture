<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Agent notes — `camera_zed` plugin

**CRITICAL (non-optional):** Before editing this package, complete the mandatory **`AGENTS.md` preflight** in [`../../../AGENTS.md`](../../../AGENTS.md) (read every applicable `AGENTS.md` on your paths, not just this file).

The rules every camera plugin follows are under "Publishing cameras" in [`../../core/camera/AGENTS.md`](../../core/camera/AGENTS.md). Read them first; what follows is this plugin's own.

- **The SDK works in the device's primary context.** `InitParameters::sdk_cuda_ctx` is set to it, because that is where the camera library's pools are. Left unset, the SDK makes a context of its own, and a slot's address means nothing there.
- **The SDK writes into the slot.** An `sl::Mat` is wrapped around the slot and `retrieveImage` fills it; do not retrieve into a buffer of the SDK's and copy. Keep the check that the SDK kept the wrapped buffer: one that it replaced would publish a slot nobody wrote.
- **Wait for the device before publishing**, whatever the SDK version does by itself: readers are other processes.
- **`fps` asks for more than any resolution has by default.** The SDK takes the closest rate a resolution has, which makes that the highest; a request of 0 gives 30 at every resolution, whatever the SDK's documentation says.
- **A code below `SUCCESS` comes with a frame**, which is published with `IMAGE_FLAG_SDK_WARNING`. `CAMERA_REBOOTING` is the exception: no frame, like the codes above `SUCCESS`.
- **Any failure to open a camera leaves that camera out.** The SDK's reason goes back with the entry, and the plugin logs it. Only an option the backend does not accept throws, and it is checked before the SDK is touched, so the unit tests need no camera.
- **The parameters are those of the rectified views**, which is what is published: `calibration_parameters`, not `calibration_parameters_raw`, and no distortion. `coordinate_units` is metres and `coordinate_system` is `IMAGE`, so what the SDK says of the right eye and the inertial sensor is already in the camera library's units and axes.
- **The inertial sensor is asked for its newest sample, on a thread of its own,** twice in a sample's time; a sample is new when its time is. Readers then have a sample within a few milliseconds of its time. The SDK's batch (`getSensorsDataBatch`) holds the same samples, but only after the next grab, a frame or two later, and it adds to the vector it is given without emptying it. Do not move to the batch for the sake of completeness: asking misses fewer than one sample in ten thousand (the README's "Measuring"). The angular velocity comes in degrees per second and is published in radians. The rate in the description is the sensor's nominal one, the same at every opening, because a camera that comes back has to describe the sensor it left with.
- **A grab that fails and is followed by one that succeeds leaves a gap, not a restart.** A new generation says the camera was let go of and opened again, and the camera library starts it when it lets go of a lost camera. Do not call `output.restart()` from the grab loop.
- **An error on one of the camera's threads marks the camera lost.** It is logged, and the plugin closes the camera and opens it again.
- **A camera that is gone is reported lost, not recovered here.** The codes with which the SDK says so, or ten grabs in a row without a frame, end the thread; the plugin closes the camera with the source and opens it again. Do not wait in the thread for the SDK to recover the camera by itself.
- **The SDK's own CMake package is not used.** It asks for CUDA through a find module CMake no longer ships; `CMakeLists.txt` looks up the headers and the library directly, and the SDK's headers are a `SYSTEM` include so that they stay out of the project's warning set.
- **Device tests take the camera exclusively.** One process opens a camera at a time, so the cases carry a CTest `RESOURCE_LOCK`, and each begins by skipping when the backend finds no camera.
