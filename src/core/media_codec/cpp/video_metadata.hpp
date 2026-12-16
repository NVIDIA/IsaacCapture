// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "inc/media_codec/types.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace core::media_codec
{
// Normalize VUI on compressed access units only; never decode or copy camera pixels.
class VideoMetadata
{
public:
    VideoMetadata(Codec codec, bool full_range, bool bt709);
    ~VideoMetadata();
    std::vector<std::uint8_t> apply(const std::vector<std::uint8_t>& bytes, std::vector<std::uint8_t> output = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}
