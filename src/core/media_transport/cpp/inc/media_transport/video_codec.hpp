// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <stdexcept>
#include <string_view>
namespace isaaccapture::media_transport
{
// Low-delay, 8-bit 4:2:0 only: one displayed frame per unit, no frame reordering.
// H264/HEVC use Annex B access units; AV1 uses low-overhead, size-delimited OBUs
// (not IVF). Every random-access unit must include its sequence/parameter headers.
enum class VideoCodec : std::uint8_t
{
    H264 = 1,
    HEVC = 2,
    AV1 = 3
};
inline const char* codec_name(VideoCodec codec)
{
    switch (codec)
    {
    case VideoCodec::H264:
        return "h264";
    case VideoCodec::HEVC:
        return "hevc";
    case VideoCodec::AV1:
        return "av1";
    }
    throw std::invalid_argument("Unknown video codec");
}
inline VideoCodec parse_codec(std::string_view name)
{
    if (name == "h264")
        return VideoCodec::H264;
    if (name == "hevc" || name == "h265")
        return VideoCodec::HEVC;
    if (name == "av1")
        return VideoCodec::AV1;
    throw std::invalid_argument("codec must be h264, hevc or av1");
}
}
