// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <camera/camera_source.hpp>

namespace plugins::camera_replay
{

/**
 * @brief Recorded video played as cameras: raw Annex-B H.264 and HEVC files, decoded by the
 * hardware video decoder into nv12 images in CUDA memory. Options: `file` for a camera of one
 * stream, or `left` and `right` for a pair, whose pictures of the same index are published
 * as one frame set; `fps`, the rate they are played at; and `loop` (on, off or seamless).
 */
core::camera::Backend replay_backend();

} // namespace plugins::camera_replay
