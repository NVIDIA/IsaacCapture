// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <camera/camera_reader.hpp>
#include <media_transport/video_codec.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct EncoderOptions
{
    isaaccapture::media_transport::VideoCodec codec = isaaccapture::media_transport::VideoCodec::H264;
    std::uint32_t idr_frames = 0; // Zero selects one second at the camera frame rate.
    bool full_range = false;
    bool bt709 = false;
    bool processed_dmabuf = false; // Processing outputs may need pinned staging on GPU encoders.
};

// Hold the camera lease through encode; DMA-BUF input is borrowed, other input is copied.
// encode must finish or cancel device reads before returning or throwing.
// encode returns one complete unit in the selected codec framing, without reordering.
// Unsupported dynamic bitrate changes throw rather than silently ignoring feedback.
class Encoder
{
public:
    virtual ~Encoder() = default;
    virtual void prepare_input(const core::camera::ImageView&) = 0;
    virtual std::vector<std::uint8_t> encode(std::uint64_t timestamp_us, bool force_keyframe) = 0;
    // Inspect the last encoded unit; software backends use encoder packet flags.
    virtual bool keyframe(const std::vector<std::uint8_t>& payload) const;
    virtual void set_bitrate(std::uint32_t bitrate) = 0;
};
std::unique_ptr<Encoder> make_encoder(const std::string& backend,
                                      std::uint32_t width,
                                      std::uint32_t height,
                                      std::uint32_t fps,
                                      std::uint32_t bitrate,
                                      bool dmabuf = false,
                                      EncoderOptions options = {});
