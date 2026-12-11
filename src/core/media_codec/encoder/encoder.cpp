// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "inc/media_codec/encoder.hpp"
#ifdef MEDIA_BRIDGE_V4L2
#    include "v4l2_encoder.hpp"
#endif
#ifdef MEDIA_BRIDGE_SOFTWARE_ENCODER
#    include "software_encoder.hpp"
#endif
#include <stdexcept>
std::unique_ptr<Encoder> make_encoder(const std::string& backend,
                                      std::uint32_t width,
                                      std::uint32_t height,
                                      std::uint32_t fps,
                                      std::uint32_t bitrate,
                                      [[maybe_unused]] bool dmabuf,
                                      EncoderOptions options)
{
#ifdef MEDIA_BRIDGE_V4L2
    if (backend == "v4l2" && options.codec != isaaccapture::media_transport::VideoCodec::H264 &&
        options.codec != isaaccapture::media_transport::VideoCodec::HEVC)
        throw std::invalid_argument(
            "V4L2 supports H.264 and HEVC; select --encoder software for AV1 (Thor does not support AV1 encoding)");
    if (backend == "v4l2")
        return std::make_unique<V4L2Encoder>(width, height, fps, bitrate, dmabuf, options);
#endif
#ifdef MEDIA_BRIDGE_SOFTWARE_ENCODER
    if (backend == "software")
        return std::make_unique<SoftwareEncoder>(width, height, fps, bitrate, options);
#endif
    throw std::invalid_argument("Encoder unavailable in this build: " + backend);
}

bool Encoder::keyframe(const std::vector<std::uint8_t>& bytes) const
{
    for (std::size_t i = 0; i + 4 < bytes.size(); ++i)
        if (bytes[i] == 0 && bytes[i + 1] == 0 &&
            ((bytes[i + 2] == 1 && (bytes[i + 3] & 31) == 5) ||
             (bytes[i + 2] == 0 && bytes[i + 3] == 1 && (bytes[i + 4] & 31) == 5)))
            return true;
    return false;
}
