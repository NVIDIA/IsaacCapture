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
        const bool full = stream.color_range == ColorRange::FULL;
        if (options.color_range_override && options.full_range != full)
        {
            throw std::invalid_argument("NV12 range override requires pixel conversion; use the camera range");
        }
        options.full_range = full;
    }

    if (stream.color_matrix != ColorMatrix::UNKNOWN)
    {
        const bool bt709 = stream.color_matrix == ColorMatrix::BT709;
        if (options.color_matrix_override && options.bt709 != bt709)
        {
            throw std::invalid_argument("NV12 matrix override requires pixel conversion; use the camera matrix");
        }
        options.bt709 = bt709;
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
