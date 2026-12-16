// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <camera/camera_source.hpp>

namespace plugins::camera_zed
{

/**
 * @brief Stereolabs stereo cameras through the ZED SDK. A camera publishes its left and its
 * right image, rectified, as one frame set of two BGRA8 streams. Options: `serial`,
 * `resolution`, `fps`, `memory` (gpu or host) and `gpu`.
 */
core::camera::Backend zed_backend();

} // namespace plugins::camera_zed
