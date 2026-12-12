// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "inc/media_codec/decoder.hpp"

#include <media_profiling/video_timing.hpp>
#ifdef MEDIA_BRIDGE_GPU
#    include <cuda.h>
#endif
extern "C"
{
#include <libavcodec/avcodec.h>
#include <libavutil/hwcontext.h>
#ifdef MEDIA_BRIDGE_GPU
#    include <libavutil/hwcontext_cuda.h>
#endif
#include <libavutil/imgutils.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}
#ifdef MEDIA_BRIDGE_GPU
#    include <cuda_runtime_api.h>
#endif
#include <algorithm>
#include <cstring>
#include <iterator>
#include <map>
#include <stdexcept>
#include <vector>
struct EncodedDecoder::State
{
    AVCodecContext* codec = nullptr;
    AVCodecParserContext* parser = nullptr;
    AVPacket* packet = nullptr;
    AVFrame* frame = nullptr;
    SwsContext* scale = nullptr;
    bool gpu = false;
    AVBufferRef* device = nullptr;
    std::vector<std::pair<std::size_t, std::shared_ptr<const std::uint8_t>>> pool;
    bool waiting_key = true;
    std::optional<std::uint64_t> previous;
    std::int64_t sequence = 0;
    struct Metadata
    {
        std::optional<EncodedMetadata> metadata;
        std::uint64_t arrival, decode_begin;
    };
    std::map<std::int64_t, Metadata> pending;
    ~State()
    {
        av_parser_close(parser);
        sws_freeContext(scale);
        av_frame_free(&frame);
        av_packet_free(&packet);
        avcodec_free_context(&codec);
        av_buffer_unref(&device);
    }
};
EncodedDecoder::EncodedDecoder(bool gpu, isaaccapture::media_transport::VideoCodec selected)
    : state(std::make_unique<State>())
{
    using isaaccapture::media_transport::VideoCodec;
    AVCodecID id;
    switch (selected)
    {
    case VideoCodec::H264:
        id = AV_CODEC_ID_H264;
        break;
    case VideoCodec::HEVC:
        id = AV_CODEC_ID_HEVC;
        break;
    case VideoCodec::AV1:
        id = AV_CODEC_ID_AV1;
        break;
    default:
        throw std::invalid_argument("Unknown decoder codec");
    }
    // libdav1d is CPU-only; use the CUVID backend for AV1 CUDA output.
    const auto* codec =
        gpu && selected == VideoCodec::AV1 ? avcodec_find_decoder_by_name("av1_cuvid") : avcodec_find_decoder(id);
    if (!codec)
        throw std::runtime_error("Selected video decoder unavailable");
    state->codec = avcodec_alloc_context3(codec);
    state->frame = av_frame_alloc();
    state->packet = av_packet_alloc();
    if (!state->codec || !state->frame || !state->packet)
        throw std::bad_alloc();
    state->gpu = gpu;
    if (gpu)
    {
        state->parser = av_parser_init(id);
        if (!state->parser)
            throw std::runtime_error("Selected video parser unavailable");
        state->parser->flags |= PARSER_FLAG_COMPLETE_FRAMES;
    }
    if (gpu)
    {
#ifndef MEDIA_BRIDGE_GPU
        throw std::runtime_error("GPU decode is not built; enable MEDIA_BRIDGE_GPU");
#else
        // Attach FFmpeg to the runtime primary context; av_hwdevice_ctx_create
        // otherwise insists on scheduling flags incompatible with an active GL context.
        if (cudaSetDevice(0) != cudaSuccess || cudaFree(nullptr) != cudaSuccess)
            throw std::runtime_error("Cannot initialize CUDA device 0");
        state->device = av_hwdevice_ctx_alloc(AV_HWDEVICE_TYPE_CUDA);
        if (!state->device)
            throw std::bad_alloc();
        auto* hw =
            reinterpret_cast<AVCUDADeviceContext*>(reinterpret_cast<AVHWDeviceContext*>(state->device->data)->hwctx);
        if (cuCtxGetCurrent(&hw->cuda_ctx) != CUDA_SUCCESS || !hw->cuda_ctx || av_hwdevice_ctx_init(state->device) < 0)
            throw std::runtime_error("Cannot attach NVDEC to the CUDA primary context");
        state->codec->hw_device_ctx = av_buffer_ref(state->device);
        if (!state->codec->hw_device_ctx)
            throw std::bad_alloc();
        state->codec->get_format = [](AVCodecContext*, const AVPixelFormat* formats)
        {
            for (; *formats != AV_PIX_FMT_NONE; ++formats)
                if (*formats == AV_PIX_FMT_CUDA)
                    return *formats;
            return AV_PIX_FMT_NONE; // Never silently fall back to host decoding.
        };
#endif
    }
    state->codec->pkt_timebase = AVRational{ 1, 1000000 };
    state->codec->thread_count = 1;
    state->codec->flags |= AV_CODEC_FLAG_LOW_DELAY;
    if (avcodec_open2(state->codec, codec, nullptr) < 0)
        throw std::runtime_error("Cannot open selected video decoder");
}
EncodedDecoder::~EncodedDecoder() = default;
bool EncodedDecoder::decode(EncodedEvent& event,
                            std::uint64_t& decode_begin,
                            [[maybe_unused]] isaaccapture::media_transport::DecodedFrame& output)
{
    auto& s = *state;
    event.needs_keyframe = false;
    if (event.discontinuity)
    {
        avcodec_flush_buffers(s.codec);
        s.pending.clear();
        s.previous.reset();
        s.waiting_key = true;
    }
    const auto sequence_id = event.metadata && event.metadata->user_data ?
                                 timing::access_unit_sequence(*event.metadata->user_data) :
                                 std::nullopt;
    if (sequence_id)
    {
        const auto id = *sequence_id;
        // A dropped access unit can invalidate codec references; resume only at a random-access frame.
        if (s.previous && id != *s.previous + 1)
        {
            avcodec_flush_buffers(s.codec);
            s.pending.clear();
            s.waiting_key = true;
        }
        s.previous = id;
    }
    if (event.encoded_payload.empty() || event.encoded_payload.size() > 16 * 1024 * 1024)
        throw std::runtime_error("Invalid encoded access unit size");
    av_packet_unref(s.packet);
    if (av_new_packet(s.packet, static_cast<int>(event.encoded_payload.size())) < 0)
        throw std::bad_alloc();
    std::memcpy(s.packet->data, event.encoded_payload.data(), event.encoded_payload.size());
    if (s.parser)
    {
        std::uint8_t* parsed = nullptr;
        int parsed_size = 0;
        if (av_parser_parse2(s.parser, s.codec, &parsed, &parsed_size, s.packet->data, s.packet->size, AV_NOPTS_VALUE,
                             AV_NOPTS_VALUE, 0) < 0)
            throw DecodeError("Cannot parse video access unit");
        // LiveKit's 16-pixel shutdown placeholder is below NVDEC's minimum.
        // Parse its dimensions without decoding/uploading CPU pixels or emitting per-frame failures.
        if (s.parser->width > 0 && (s.parser->width < 48 || s.parser->height < 16))
        {
            if (!s.waiting_key)
                avcodec_flush_buffers(s.codec);
            s.pending.clear();
            s.waiting_key = true;
            return false;
        }
    }
    if (s.waiting_key && !event.encoded_keyframe)
    {
        event.needs_keyframe = true;
        return false;
    }
    s.waiting_key = false;
    const auto sequence = ++s.sequence;
    s.packet->pts = sequence;
    s.pending.emplace(sequence, State::Metadata{ event.metadata, event.native_available_ns, decode_begin });
    if (s.pending.size() > 64)
        throw DecodeError("Decoder metadata queue exhausted");
    if (avcodec_send_packet(s.codec, s.packet) < 0)
        throw DecodeError("Selected video decoder rejected access unit");
    const int result = avcodec_receive_frame(s.codec, s.frame);
    if (result == AVERROR(EAGAIN))
        return false;
    if (result < 0)
        throw DecodeError("Video decode failed");
    const auto found = s.pending.find(s.frame->pts);
    if (found == s.pending.end())
        throw std::runtime_error("Decoded frame has no matching identity");
    event.metadata = found->second.metadata;
    event.native_available_ns = found->second.arrival;
    decode_begin = found->second.decode_begin;
    // Low-delay streams never reorder: earlier missing outputs cannot arrive later.
    s.pending.erase(s.pending.begin(), std::next(found));
    const int w = s.frame->width, h = s.frame->height;
    if (w <= 0 || h <= 0 || w > 8192 || h > 8192)
        throw std::runtime_error("Invalid decoded dimensions");
    if (s.gpu)
    {
#ifdef MEDIA_BRIDGE_GPU
        auto check = [](cudaError_t e)
        {
            if (e != cudaSuccess)
                throw std::runtime_error(std::string("GPU decode: ") + cudaGetErrorString(e));
        };
        if (s.frame->format != AV_PIX_FMT_CUDA || !s.frame->hw_frames_ctx || w % 2 || h % 2 ||
            reinterpret_cast<AVHWFramesContext*>(s.frame->hw_frames_ctx->data)->sw_format != AV_PIX_FMT_NV12)
            throw std::runtime_error("GPU output requires even-sized NV12");
        if (s.frame->colorspace != AVCOL_SPC_UNSPECIFIED && s.frame->colorspace != AVCOL_SPC_BT709 &&
            s.frame->colorspace != AVCOL_SPC_BT470BG && s.frame->colorspace != AVCOL_SPC_SMPTE170M)
            throw std::runtime_error("GPU viewer supports BT.601/BT.709 NV12 only");
        check(cudaSetDevice(0));
        const std::size_t bytes = std::size_t(w) * h * 3 / 2;
        std::shared_ptr<const std::uint8_t> buffer;
        for (auto& slot : s.pool)
            if (slot.first == bytes && slot.second.use_count() == 1)
            {
                buffer = slot.second;
                break;
            }
        if (!buffer)
        {
            // Resolution changes may retire idle buffers, never a consumer's active lease.
            std::erase_if(
                s.pool, [bytes](const auto& slot) { return slot.first != bytes && slot.second.use_count() == 1; });
            if (s.pool.size() >= 16)
                throw std::runtime_error("GPU frame lease pool exhausted; consumer retained frames");
            void* ptr = nullptr;
            check(cudaMalloc(&ptr, bytes));
            buffer = { static_cast<const std::uint8_t*>(ptr), [](const std::uint8_t* p)
                       {
                           cudaSetDevice(0);
                           cudaFree(const_cast<std::uint8_t*>(p));
                       } };
            s.pool.emplace_back(bytes, buffer);
        }
        auto* dest = const_cast<std::uint8_t*>(buffer.get());
        check(cudaMemcpy2D(dest, w, s.frame->data[0], s.frame->linesize[0], w, h, cudaMemcpyDeviceToDevice));
        check(cudaMemcpy2D(
            dest + std::size_t(w) * h, w, s.frame->data[1], s.frame->linesize[1], w, h / 2, cudaMemcpyDeviceToDevice));
        // Consumers and IPC readers use other streams; complete our default-stream copies first.
        check(cudaStreamSynchronize(nullptr));
        output.memory = isaaccapture::media_transport::DecodedFrame::Memory::CudaNv12;
        output.pixels = std::move(buffer);
        output.width = w;
        output.height = h;
        output.pitch = w;
        output.byte_size = bytes;
        output.full_range = s.frame->color_range == AVCOL_RANGE_JPEG;

        // Match swscale's default BT.601 when the encoded stream omits color metadata.
        output.bt709 = s.frame->colorspace == AVCOL_SPC_BT709;
        event.encoded_payload.clear();
        av_frame_unref(s.frame);
        return true;
#endif
    }
    const auto* format = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(s.frame->format));
    if (!format || format->comp[0].depth != 8 || format->log2_chroma_w != 1 || format->log2_chroma_h != 1)
        throw DecodeError("Video requires 8-bit 4:2:0 output");
    s.scale = sws_getCachedContext(s.scale, w, h, static_cast<AVPixelFormat>(s.frame->format), w, h, AV_PIX_FMT_RGBA,
                                   SWS_FAST_BILINEAR, nullptr, nullptr, nullptr);
    if (!s.scale)
        throw std::runtime_error("Cannot convert decoded video to RGBA");
    // A cached context does not track per-frame color metadata.
    const int matrix = s.frame->colorspace == AVCOL_SPC_UNSPECIFIED ? SWS_CS_DEFAULT : s.frame->colorspace;
    const int* coefficients = sws_getCoefficients(matrix);
    if (sws_setColorspaceDetails(
            s.scale, coefficients, s.frame->color_range == AVCOL_RANGE_JPEG, coefficients, 1, 0, 1 << 16, 1 << 16) < 0)
        throw std::runtime_error("Cannot configure decoded video color conversion");
    const auto bytes = std::size_t(w) * h * 4;
    std::shared_ptr<const std::uint8_t> pixels;
    for (const auto& slot : s.pool)
        if (slot.first == bytes && slot.second.use_count() == 1)
        {
            pixels = slot.second;
            break;
        }
    if (!pixels)
    {
        std::erase_if(s.pool, [bytes](const auto& slot) { return slot.first != bytes && slot.second.use_count() == 1; });
        if (s.pool.size() >= 16)
            throw std::runtime_error("CPU frame lease pool exhausted; consumer retained frames");
        pixels = { new std::uint8_t[bytes], std::default_delete<const std::uint8_t[]>() };
        s.pool.emplace_back(bytes, pixels);
    }
    output.width = w;
    output.height = h;
    output.byte_size = bytes;
    output.pixels = pixels;
    std::uint8_t* dest[] = { const_cast<std::uint8_t*>(pixels.get()), nullptr, nullptr, nullptr };
    int stride[] = { w * 4, 0, 0, 0 };
    if (sws_scale(s.scale, s.frame->data, s.frame->linesize, 0, h, dest, stride) != h)
        throw std::runtime_error("Incomplete decoded image");
    event.encoded_payload.clear();
    av_frame_unref(s.frame);
    return true;
}
