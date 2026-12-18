// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "device_watchdog.hpp"
#include "inc/media_codec/encoder.hpp"
#include "pixel_converter.hpp"
#include "video_metadata.hpp"

#include <camera/camera_reader.hpp>

#include <NvVideoEncoder.h>
#include <cstdint>
#include <memory>
#include <vector>

namespace core::media_codec
{
class V4L2Encoder final : public Encoder
{
public:
    V4L2Encoder(std::uint32_t width,
                std::uint32_t height,
                std::uint32_t fps,
                std::uint32_t bitrate,
                bool dmabuf = false,
                EncoderOptions options = {});
    ~V4L2Encoder() override;
    EncodedAccessUnit encode(const camera::ImageView& image,
                             std::uint64_t timestamp_us,
                             bool force_keyframe,
                             std::vector<std::uint8_t> storage = {}) override;
    void set_bitrate(std::uint32_t bitrate) override;

private:
    void prepare_input(const camera::ImageView& image);
    void cancel() noexcept;

    std::unique_ptr<NvVideoEncoder> encoder;
    DeviceWatchdog watchdog{ [this] { encoder->abort(); } };
    std::uint32_t width;
    std::uint32_t height;
    bool direct_dmabuf;
    EncoderOptions options;
    VideoMetadata metadata;
    bool last_keyframe = false;
    bool output_metadata_available = true;

    int input_fd = -1;
    std::uint32_t input_sizes[2]{};
    std::uint32_t current_bitrate = 0;
    std::vector<std::uint8_t> vps, sps, pps;
    std::vector<std::uint8_t> encoded_bytes, complete;
    std::unique_ptr<PixelConverter> converter;
};

}
