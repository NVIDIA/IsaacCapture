// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/media_transport/transport.hpp"
#ifdef BUILD_MEDIA_TRANSPORT_TCP
#    include "backends/tcp/backend.hpp"
#endif
#ifdef BUILD_MEDIA_TRANSPORT_LIVEKIT
#    include "backends/livekit/backend.hpp"
#endif
#include <stdexcept>

namespace core::media_transport
{
void validate_video_config(const VideoConfig& v)
{
    if (v.track.empty() || v.track.size() > 256 || v.track.find('\0') != std::string::npos || !v.width || !v.height ||
        v.width > 8192 || v.height > 8192 || v.width % 2 || v.height % 2 || !v.fps || v.fps > 240 || !v.bitrate_bps ||
        (v.codec != VideoCodec::H264 && v.codec != VideoCodec::HEVC && v.codec != VideoCodec::AV1))
    {
        throw std::invalid_argument("Invalid video track configuration");
    }
}

std::unique_ptr<Transport> make_transport(const std::string& backend)
{
#ifdef BUILD_MEDIA_TRANSPORT_TCP
    if (backend == "tcp")
    {
        return make_tcp_transport();
    }
#endif
#ifdef BUILD_MEDIA_TRANSPORT_LIVEKIT
    if (backend == "livekit")
    {
        return make_livekit_transport();
    }
#endif
    throw std::invalid_argument("Transport backend not built: " + backend);
}
} // namespace core::media_transport
