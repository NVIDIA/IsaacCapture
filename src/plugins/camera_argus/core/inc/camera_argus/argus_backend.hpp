// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <camera/camera_source.hpp>

namespace plugins::camera_argus
{

/**
 * @brief Cameras on a Jetson's CSI ports through Argus. A camera is one sensor, or a pair of
 * sensors that are triggered together and published as one frame set. Argus writes each image
 * into a hardware buffer of the camera's pool, so nothing is copied on the way to a reader.
 * Options: `device`, or `left` and `right`; `mode`, `fps`, `layout` (rows or blocks),
 * and optional fixed `exposure_us`, `analog_gain`, `digital_gain` controls.
 */
core::camera::Backend argus_backend();

} // namespace plugins::camera_argus
