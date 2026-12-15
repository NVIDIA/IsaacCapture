// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "inc/media_codec/encoder.hpp"

namespace core::media_codec
{
class NvencEncoder final : public Encoder
{
public:
    NvencEncoder(std::uint32_t width, std::uint32_t height, std::uint32_t fps, std::uint32_t bitrate, EncoderOptions options);
    ~NvencEncoder() override;
    void prepare_input(const core::camera::ImageView&) override;
    std::vector<std::uint8_t> encode(std::uint64_t timestamp_us,
                                     bool force_keyframe,
                                     std::vector<std::uint8_t> storage = {}) override;
    bool keyframe(const std::vector<std::uint8_t>&) const override;
    void set_bitrate(std::uint32_t bitrate) override;

private:
    struct State;
    std::unique_ptr<State> state;
};
}
