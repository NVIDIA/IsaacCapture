// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <camera/camera_source.hpp>

namespace plugins::camera_oak
{

/**
 * @brief Luxonis OAK cameras through DepthAI. A camera publishes the images of its left and
 * its right sensor, which are captured together, as one frame set of two GRAY8 streams.
 * Options: `device`, `width`, `height`, `fps`, `memory` (host or gpu) and `gpu`.
 */
core::camera::Backend oak_backend();

} // namespace plugins::camera_oak
