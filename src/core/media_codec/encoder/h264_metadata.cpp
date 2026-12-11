// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "h264_metadata.hpp"
extern "C"
{
#include <libavcodec/bsf.h>
#include <libavutil/opt.h>
}
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace
{
void check(int status)
{
    if (status < 0)
    {
        char error[AV_ERROR_MAX_STRING_SIZE];
        av_strerror(status, error, sizeof error);
        throw std::runtime_error(std::string("H.264 colour metadata: ") + error);
    }
}
}
struct H264Metadata::Impl
{
    AVBSFContext* context = nullptr;
    AVPacket* packet = nullptr;
    ~Impl()
    {
        av_packet_free(&packet);
        av_bsf_free(&context);
    }
};
H264Metadata::H264Metadata(bool full_range, bool bt709) : impl(std::make_unique<Impl>())
{
    const auto* filter = av_bsf_get_by_name("h264_metadata");
    if (!filter)
        throw std::runtime_error("FFmpeg h264_metadata filter is required for encoder colour signalling");
    check(av_bsf_alloc(filter, &impl->context));
    impl->context->par_in->codec_type = AVMEDIA_TYPE_VIDEO;
    impl->context->par_in->codec_id = AV_CODEC_ID_H264;
    impl->context->time_base_in = AVRational{ 1, 1000000 };
    check(av_opt_set_int(impl->context->priv_data, "video_full_range_flag", full_range, 0));
    // Conversion selects a YUV matrix, not camera primaries or transfer; leave those unspecified.
    check(av_opt_set_int(impl->context->priv_data, "matrix_coefficients", bt709 ? 1 : 6, 0));
    check(av_bsf_init(impl->context));
    impl->packet = av_packet_alloc();
    if (!impl->packet)
        throw std::bad_alloc();
}
H264Metadata::~H264Metadata() = default;
std::vector<std::uint8_t> H264Metadata::apply(const std::vector<std::uint8_t>& bytes)
{
    if (bytes.empty() || bytes.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::runtime_error("Invalid H.264 access unit size");
    check(av_new_packet(impl->packet, static_cast<int>(bytes.size())));
    std::memcpy(impl->packet->data, bytes.data(), bytes.size());
    check(av_bsf_send_packet(impl->context, impl->packet));
    check(av_bsf_receive_packet(impl->context, impl->packet));
    std::vector<std::uint8_t> result(impl->packet->data, impl->packet->data + impl->packet->size);
    av_packet_unref(impl->packet);
    const auto extra = av_bsf_receive_packet(impl->context, impl->packet);
    if (extra != AVERROR(EAGAIN))
    {
        av_packet_unref(impl->packet);
        throw std::runtime_error("H.264 metadata filter must return exactly one access unit per input");
    }
    return result;
}
