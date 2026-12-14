// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <media_transport/video_codec.hpp>

#include <cstdint>
#include <memory>
#include <vector>

// Normalize VUI on compressed access units only; never decode or copy camera pixels.
class VideoMetadata
{
public:
    VideoMetadata(isaaccapture::media_transport::VideoCodec codec, bool full_range, bool bt709);
    ~VideoMetadata();
    std::vector<std::uint8_t> apply(const std::vector<std::uint8_t>& bytes);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
