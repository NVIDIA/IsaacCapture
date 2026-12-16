// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "types.hpp"

#include <camera/camera_reader.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace core::media_codec
{
struct EncoderOptions
{
    Codec codec = Codec::H264;
    std::uint32_t idr_frames = 0; // Zero selects one second at the camera frame rate.
    camera::ColorRange color_range = camera::ColorRange::UNKNOWN;
    camera::ColorMatrix color_matrix = camera::ColorMatrix::UNKNOWN;
};

EncoderOptions encoder_options_for_stream(const core::camera::StreamDescription&, EncoderOptions options = {});

struct EncodedAccessUnit
{
    std::vector<std::uint8_t> data;
    bool keyframe = false;
};

// Hold the camera lease through encode; DMA-BUF input is borrowed, other input is copied.
// encode must finish or cancel device reads before returning or throwing.
// encode returns one complete unit in the selected codec framing, without reordering.
// Unsupported dynamic bitrate changes throw rather than silently ignoring feedback.
class Encoder
{
public:
    virtual ~Encoder() = default;
    // Supply completed transport storage to reuse its allocation for the next access unit.
    virtual EncodedAccessUnit encode(const camera::ImageView& image,
                                     std::uint64_t timestamp_us,
                                     bool force_keyframe,
                                     std::vector<std::uint8_t> storage = {}) = 0;
    virtual void set_bitrate(std::uint32_t bitrate) = 0;
};

// The camera description selects input memory and colour semantics automatically.
std::unique_ptr<Encoder> make_encoder(const camera::StreamDescription& stream,
                                      std::uint32_t bitrate,
                                      EncoderOptions options = {});

}
