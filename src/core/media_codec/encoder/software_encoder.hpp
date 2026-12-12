// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "inc/media_codec/encoder.hpp"
class SoftwareEncoder final : public Encoder
{
public:
    SoftwareEncoder(std::uint32_t width,
                    std::uint32_t height,
                    std::uint32_t fps,
                    std::uint32_t bitrate,
                    EncoderOptions options = {});
    ~SoftwareEncoder() override;
    void prepare_input(const core::camera::ImageView&) override;
    std::vector<std::uint8_t> encode(std::uint64_t timestamp_us, bool force_keyframe) override;
    bool keyframe(const std::vector<std::uint8_t>&) const override;
    void set_bitrate(std::uint32_t bitrate) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
