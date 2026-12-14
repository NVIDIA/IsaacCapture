// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "software_encoder.hpp"
extern "C"
{
#include <libavcodec/avcodec.h>
#include <libavutil/opt.h>
#include <libswscale/swscale.h>
}
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace
{
void check(int status, const char* action)
{
    if (status < 0)
    {
        char error[AV_ERROR_MAX_STRING_SIZE];
        av_strerror(status, error, sizeof error);
        throw std::runtime_error(std::string(action) + ": " + error);
    }
}
AVPixelFormat format(core::camera::PixelFormat value)
{
    using core::camera::PixelFormat;
    switch (value)
    {
    case PixelFormat::NV12:
        return AV_PIX_FMT_NV12;
    case PixelFormat::GRAY8:
        return AV_PIX_FMT_GRAY8;
    case PixelFormat::BGRA8:
        return AV_PIX_FMT_BGRA;
    case PixelFormat::RGBA8:
        return AV_PIX_FMT_RGBA;
    default:
        throw std::invalid_argument("Software encoder accepts host NV12, GRAY8, BGRA8 or RGBA8");
    }
}
}
struct SoftwareEncoder::Impl
{
    AVCodecContext* context = nullptr;
    AVFrame* frame = nullptr;
    AVPacket* packet = nullptr;
    SwsContext* converter = nullptr;
    int width, height, fps;
    std::uint32_t bitrate;
    EncoderOptions options;
    bool copied = false, key = false;
    Impl(std::uint32_t w, std::uint32_t h, std::uint32_t rate, std::uint32_t b, EncoderOptions opts)
        : width(static_cast<int>(w)), height(static_cast<int>(h)), fps(static_cast<int>(rate)), bitrate(b), options(opts)
    {
    }
    ~Impl()
    {
        sws_freeContext(converter);
        av_packet_free(&packet);
        av_frame_free(&frame);
        avcodec_free_context(&context);
    }
    void open()
    {
        using isaaccapture::media_transport::VideoCodec;
        const char* name = nullptr;
        switch (options.codec)
        {
        case VideoCodec::H264:
            name = "libx264";
            break;
        case VideoCodec::HEVC:
            name = "libx265";
            break;
        case VideoCodec::AV1:
            name = "libaom-av1";
            break;
        default:
            throw std::invalid_argument("Unknown encoder codec");
        }
        const auto* codec = avcodec_find_encoder_by_name(name);
        if (!codec)
            throw std::runtime_error(std::string("Software encoding requires FFmpeg with ") + name);
        avcodec_free_context(&context);
        context = avcodec_alloc_context3(codec);
        if (!context)
            throw std::bad_alloc();
        context->width = width;
        context->height = height;
        context->pix_fmt = AV_PIX_FMT_YUV420P;
        context->time_base = AVRational{ 1, 1000000 };
        context->framerate = AVRational{ fps, 1 };
        context->bit_rate = bitrate;
        context->rc_max_rate = bitrate;
        context->rc_buffer_size = std::max<std::uint32_t>(1, bitrate / fps);
        context->gop_size = options.idr_frames ? options.idr_frames : fps;
        context->color_range = options.full_range ? AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
        context->colorspace = options.bt709 ? AVCOL_SPC_BT709 : AVCOL_SPC_SMPTE170M;
        context->max_b_frames = 0;
        context->thread_count = 1;
        if (options.codec == VideoCodec::H264)
        {
            check(av_opt_set(context->priv_data, "preset", "ultrafast", 0), "x264 preset");
            check(av_opt_set(context->priv_data, "tune", "zerolatency", 0), "x264 tune");
            check(av_opt_set(context->priv_data, "profile", "baseline", 0), "x264 profile");
            check(av_opt_set_int(context->priv_data, "forced-idr", 1, 0), "x264 forced IDR");
            check(av_opt_set(context->priv_data, "x264-params", "annexb=1:repeat-headers=1:scenecut=0", 0),
                  "x264 framing");
        }
        else if (options.codec == VideoCodec::HEVC)
        {
            check(av_opt_set(context->priv_data, "preset", "ultrafast", 0), "x265 preset");
            check(av_opt_set(context->priv_data, "tune", "zerolatency", 0), "x265 tune");
            check(av_opt_set_int(context->priv_data, "forced-idr", 1, 0), "x265 forced IDR");
            check(av_opt_set(
                      context->priv_data, "x265-params",
                      "annexb=1:repeat-headers=1:open-gop=0:bframes=0:rc-lookahead=0:scenecut=0:frame-threads=1:pools=none",
                      0),
                  "x265 framing");
        }
        else
        {
            check(av_opt_set_int(context->priv_data, "usage", 1, 0), "AV1 realtime");
            check(av_opt_set_int(context->priv_data, "cpu-used", 8, 0), "AV1 speed");
            check(av_opt_set_int(context->priv_data, "lag-in-frames", 0, 0), "AV1 no lookahead");
            check(av_opt_set_int(context->priv_data, "auto-alt-ref", 0, 0), "AV1 no hidden references");
        }
        check(avcodec_open2(context, codec, nullptr), "Open software encoder");
    }
};
SoftwareEncoder::SoftwareEncoder(
    std::uint32_t width, std::uint32_t height, std::uint32_t fps, std::uint32_t bitrate, EncoderOptions options)
    : impl(std::make_unique<Impl>(width, height, fps, bitrate, options))
{
    if (!width || !height || width % 2 || height % 2 || width > 8192 || height > 8192 || !fps || fps > 240 || !bitrate)
        throw std::invalid_argument("Invalid software encoder dimensions/rate/bitrate");
    impl->open();
    impl->frame = av_frame_alloc();
    impl->packet = av_packet_alloc();
    if (!impl->frame || !impl->packet)
        throw std::bad_alloc();
    impl->frame->format = AV_PIX_FMT_YUV420P;
    impl->frame->width = impl->width;
    impl->frame->height = impl->height;
    check(av_frame_get_buffer(impl->frame, 32), "Allocate software encoder input");
}
SoftwareEncoder::~SoftwareEncoder() = default;
void SoftwareEncoder::set_bitrate(std::uint32_t bitrate)
{
    if (!bitrate)
        throw std::invalid_argument("Bitrate must be positive");
    if (impl->bitrate != bitrate)
    {
        if (impl->options.codec != isaaccapture::media_transport::VideoCodec::H264)
            throw std::invalid_argument("Dynamic bitrate changes are not supported by this software codec");
        impl->bitrate = bitrate;
        // FFmpeg's libx264 wrapper reconfigures ABR/VBV from these fields per frame.
        impl->context->bit_rate = bitrate;
        impl->context->rc_max_rate = bitrate;
        impl->context->rc_buffer_size = std::max<std::uint32_t>(1, bitrate / impl->fps);
    }
}
void SoftwareEncoder::prepare_input(const core::camera::ImageView& image)
{
    if (!image.stream || image.stream->on_gpu())
        throw std::invalid_argument(
            "Software encoder requires host camera memory; configure the camera plugin for host output");
    if (image.stream->width != static_cast<unsigned>(impl->width) ||
        image.stream->height != static_cast<unsigned>(impl->height))
        throw std::invalid_argument("Camera dimensions changed; restart sender");
    const auto pixel_format = format(image.stream->pixel_format);
    const std::uint8_t* planes[4]{};
    int pitches[4]{};
    const int count = pixel_format == AV_PIX_FMT_NV12 ? 2 : 1;
    for (int i = 0; i < count; ++i)
    {
        const auto pitch = image.stream->planes[i].stride_bytes;
        const auto rows = i == 0 ? impl->height : impl->height / 2;
        const auto row_bytes = static_cast<std::size_t>(impl->width) *
                               ((pixel_format == AV_PIX_FMT_BGRA || pixel_format == AV_PIX_FMT_RGBA) ? 4 : 1);
        const auto bytes = image.plane(i);
        if (pitch < row_bytes || pitch > static_cast<unsigned>(std::numeric_limits<int>::max()) ||
            bytes.size() < (rows - 1) * std::size_t(pitch) + row_bytes)
            throw std::invalid_argument("Invalid software encoder input extent");
        pitches[i] = static_cast<int>(pitch);
        // CameraReader exposes bytes; FFmpeg expects unsigned pixel storage.
        planes[i] = reinterpret_cast<const std::uint8_t*>(bytes.data());
    }
    check(av_frame_make_writable(impl->frame), "Make software input writable");
    impl->converter =
        sws_getCachedContext(impl->converter, impl->width, impl->height, pixel_format, impl->width, impl->height,
                             AV_PIX_FMT_YUV420P, SWS_FAST_BILINEAR, nullptr, nullptr, nullptr);
    if (!impl->converter)
        throw std::runtime_error("Cannot create software pixel converter");
    const auto* coefficients = sws_getCoefficients(impl->options.bt709 ? SWS_CS_ITU709 : SWS_CS_ITU601);
    const bool rgb =
        pixel_format == AV_PIX_FMT_BGRA || pixel_format == AV_PIX_FMT_RGBA || pixel_format == AV_PIX_FMT_GRAY8;
    check(sws_setColorspaceDetails(impl->converter, coefficients, rgb || impl->options.full_range, coefficients,
                                   impl->options.full_range, 0, 1 << 16, 1 << 16),
          "Set colour conversion");
    if (sws_scale(impl->converter, planes, pitches, 0, impl->height, impl->frame->data, impl->frame->linesize) !=
        impl->height)
        throw std::runtime_error("Incomplete software pixel conversion");
    impl->copied = true;
}
std::vector<std::uint8_t> SoftwareEncoder::encode(std::uint64_t timestamp_us, bool force_keyframe)
{
    if (!impl->copied || timestamp_us > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
        throw std::invalid_argument("Software encoder requires copied input and a valid timestamp");
    impl->frame->pts = static_cast<std::int64_t>(timestamp_us);
    impl->frame->pict_type = force_keyframe ? AV_PICTURE_TYPE_I : AV_PICTURE_TYPE_NONE;
    check(avcodec_send_frame(impl->context, impl->frame), "Encode software frame");
    impl->copied = false;
    std::vector<std::uint8_t> result;
    impl->key = false;
    for (;;)
    {
        const int status = avcodec_receive_packet(impl->context, impl->packet);
        if (status == AVERROR(EAGAIN))
            break;
        check(status, "Receive software access unit");
        if (!result.empty() || impl->packet->pts != static_cast<std::int64_t>(timestamp_us))
            throw std::runtime_error("Software codec violated the one-frame, no-reordering contract");
        impl->key = impl->key || (impl->packet->flags & AV_PKT_FLAG_KEY);
        result.insert(result.end(), impl->packet->data, impl->packet->data + impl->packet->size);
        av_packet_unref(impl->packet);
    }
    if (result.empty())
        throw std::runtime_error("Software encoder unexpectedly buffered a frame");
    return result;
}

bool SoftwareEncoder::keyframe(const std::vector<std::uint8_t>&) const
{
    return impl->key;
}
