// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/media_codec/encoder.hpp"

#ifdef MEDIA_CODEC_ENCODER_V4L2
#    include "v4l2_encoder.hpp"
#else
#    include "nvenc_encoder.hpp"
#endif

#include <stdexcept>

namespace core::media_codec
{
EncoderOptions encoder_options_for_stream(const core::camera::StreamDescription& stream, EncoderOptions options)
{
    using namespace core::camera;
    if (stream.pixel_format != PixelFormat::NV12)
    {
        return options;
    }

    if (stream.color_matrix == ColorMatrix::BT2020)
    {
        throw std::invalid_argument("NV12 BT.2020 encoding is not supported");
    }

    if (stream.color_range != ColorRange::UNKNOWN)
    {
        if (options.color_range != ColorRange::UNKNOWN && options.color_range != stream.color_range)
        {
            throw std::invalid_argument("NV12 range override requires pixel conversion; use the camera range");
        }
        options.color_range = stream.color_range;
    }

    if (stream.color_matrix != ColorMatrix::UNKNOWN)
    {
        if (options.color_matrix != ColorMatrix::UNKNOWN && options.color_matrix != stream.color_matrix)
        {
            throw std::invalid_argument("NV12 matrix override requires pixel conversion; use the camera matrix");
        }
        options.color_matrix = stream.color_matrix;
    }

    return options;
}

std::unique_ptr<Encoder> make_encoder(std::uint32_t width,
                                      std::uint32_t height,
                                      std::uint32_t fps,
                                      std::uint32_t bitrate,
                                      [[maybe_unused]] bool dmabuf,
                                      EncoderOptions options)
{
    if (!width || !height || width % 2 || height % 2 || width > 8192 || height > 8192 || !fps || !bitrate)
    {
        throw std::invalid_argument("Encoder requires positive even dimensions up to 8192, fps and bitrate");
    }
    if (options.codec != Codec::H264 && options.codec != Codec::HEVC)
    {
        throw std::invalid_argument("Encoder supports H.264 and HEVC; AV1 hardware encoding is not implemented");
    }

    if (options.color_range == camera::ColorRange::UNKNOWN)
    {
        options.color_range = camera::ColorRange::LIMITED;
    }
    if (options.color_matrix == camera::ColorMatrix::UNKNOWN)
    {
        options.color_matrix = camera::ColorMatrix::BT601;
    }
    if (options.color_matrix == camera::ColorMatrix::BT2020)
    {
        throw std::invalid_argument("BT.2020 encoding is not supported");
    }

#ifdef MEDIA_CODEC_ENCODER_V4L2
    return std::make_unique<V4L2Encoder>(width, height, fps, bitrate, dmabuf, options);
#else
    if (dmabuf)
    {
        throw std::invalid_argument("Jetson DMA-BUF input requires MEDIA_CODEC_ENCODER_BACKEND=V4L2");
    }
    return std::make_unique<NvencEncoder>(width, height, fps, bitrate, options);
#endif
}

bool Encoder::keyframe(const std::vector<std::uint8_t>& bytes) const
{
    for (std::size_t i = 0; i + 4 < bytes.size(); ++i)
    {
        if (bytes[i] == 0 && bytes[i + 1] == 0 &&
            ((bytes[i + 2] == 1 && (bytes[i + 3] & 31) == 5) ||
             (bytes[i + 2] == 0 && bytes[i + 3] == 1 && (bytes[i + 4] & 31) == 5)))
        {
            return true;
        }
    }

    return false;
}

}
