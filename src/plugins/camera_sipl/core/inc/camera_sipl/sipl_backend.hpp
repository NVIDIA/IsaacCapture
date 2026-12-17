// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <camera/camera_source.hpp>

namespace plugins::camera_sipl
{

/**
 * @brief Cameras on a Jetson's GMSL links through SIPL. A camera is one sensor, or a pair of
 * sensors that are triggered together and published as one frame set. SIPL's image processor
 * writes each image into a hardware buffer that readers read, so nothing is copied on the way.
 * Options: `platform_config_json` and `platform_config_name`; `device`, or `left` and `right`;
 * `layout` (rows or blocks) and `nito_dir`.
 */
core::camera::Backend sipl_backend();

} // namespace plugins::camera_sipl
