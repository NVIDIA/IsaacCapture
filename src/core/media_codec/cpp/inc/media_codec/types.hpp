// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <camera/types.hpp>

#include <cstdint>
#include <memory>
#include <span>

namespace core::media_codec
{
enum class Codec
{
    H264,
    HEVC,
    AV1
};

struct Packet
{
    std::span<const std::uint8_t> bytes; // Complete access unit; borrowed only during decode().
    std::uint64_t capture_ns = 0; // Source clock, not receiver-qualified.
    std::uint64_t sequence = 0; // Source ordinal; decoder resets references on a gap.
    bool keyframe = false;
    bool discontinuity = false;
    bool needs_keyframe = false; // Output: no usable references remain.
};

struct Image
{
    camera::StreamDescription stream; // CUDA NV12 dimensions, plane layout and colour metadata.
    std::shared_ptr<const std::uint8_t> pixels; // Device allocation; retain through asynchronous use.
    std::uint64_t capture_ns = 0; // Unmodified source clock timestamp.
    std::uint64_t sequence = 0;
};
}
