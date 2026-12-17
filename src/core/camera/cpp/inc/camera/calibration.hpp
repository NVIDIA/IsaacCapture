// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "types.hpp"

#include <cstdint>
#include <map>
#include <optional>
#include <string>

namespace core::camera
{

// What a calibration file says of one stream.
struct StreamCalibration
{
    // The image the intrinsics were measured on. They are for that size alone.
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::optional<Intrinsics> intrinsics;
    std::optional<Pose> pose;
};

// A camera's calibration by stream, each under its name after the camera's id: `left` for
// the stream `head/left`.
using Calibration = std::map<std::string, StreamCalibration>;

/**
 * @brief Read a camera's calibration file: the lens and the pose of its streams, for a camera
 * whose SDK gives none, or in place of what it gives.
 *
 * @code{.yaml}
 * streams:
 *   left:
 *     width: 1280                  # the image the intrinsics are for
 *     height: 720
 *     intrinsics:
 *       fx: 641.2
 *       fy: 640.8
 *       cx: 639.5
 *       cy: 359.5
 *       distortion_model: opencv   # none, opencv or fisheye; none when left out
 *       distortion: [0.01, -0.02, 0.0, 0.0, 0.001]
 *     pose:
 *       position: [0.0, 0.0, 0.0]
 *       orientation: [0.0, 0.0, 0.0, 1.0]
 * @endcode
 *
 * A stream has `intrinsics`, a `pose` or both; `width` and `height` go with `intrinsics`.
 * The numbers mean what Intrinsics and Pose say, and are checked as a description's are. An
 * orientation close to length one, as one written to a few decimals is, is scaled to it.
 *
 * @throws std::invalid_argument naming the file and the line that cannot be used.
 */
Calibration load_calibration_file(const std::string& path);

/**
 * @brief Put a calibration into a camera's description. What the file says of a stream takes
 * the place of what the camera said; what it leaves out stays.
 * @throws std::invalid_argument if the camera has no stream of a name the file has, or
 * publishes a stream in another size than its intrinsics are for.
 */
void apply_calibration(const Calibration& calibration, GroupDescription& group);

} // namespace core::camera
