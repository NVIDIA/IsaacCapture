// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "v4l2_encoder.hpp"

#include <log_bridge/logger.hpp>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <nvbufsurface.h>
#include <stdexcept>
#include <string>

namespace core::media_codec
{
namespace
{

void check(int result, const char* operation)
{
    if (result < 0)
    {
        throw std::runtime_error(std::string("V4L2 encoder: ") + operation + ": " + std::strerror(errno));
    }
}

#ifdef V4L2_CID_MPEG_VIDEO_CUDA_MEM_TYPE
// Some Orin headers define the control IDs without the Thor MMAPI wrapper methods.
template <typename EncoderType>
bool gpu_enabled(EncoderType& encoder)
{
    if constexpr (requires { encoder.isGPUEnabled(); })
    {
        return encoder.isGPUEnabled();
    }

    return false;
}

template <typename EncoderType>
void configure_input_memory(EncoderType& encoder)
{
    if constexpr (requires { encoder.setCudaMemType(V4L2_CUDA_MEM_TYPE_PINNED); })
    {
        if (gpu_enabled(encoder))
        {
            check(encoder.setCudaMemType(V4L2_CUDA_MEM_TYPE_PINNED), "host-accessible input memory");
        }
    }
}

#endif

}

V4L2Encoder::V4L2Encoder(
    std::uint32_t w, std::uint32_t h, std::uint32_t fps, std::uint32_t bitrate, bool dmabuf, EncoderOptions options)
    : encoder(NvVideoEncoder::createVideoEncoder("media_bridge_video", 0)),
      width(w),
      height(h),
      direct_dmabuf(dmabuf),
      options(options),
      metadata(options.codec,
               (options.color_range == camera::ColorRange::FULL),
               (options.color_matrix == camera::ColorMatrix::BT709))
{
    if (!w || !h || w % 2 || h % 2 || w > 8192 || h > 8192)
    {
        throw std::runtime_error("NV12 encoding requires positive even dimensions up to 8192");
    }

    if (!fps || fps > 240 || bitrate < fps)
    {
        throw std::runtime_error("Invalid encoder frame rate or bitrate");
    }

    if (!encoder)
    {
        throw std::runtime_error("Cannot open Jetson hardware encoder");
    }

    const bool hevc = options.codec == Codec::HEVC;
    check(encoder->setCapturePlaneFormat(hevc ? V4L2_PIX_FMT_H265 : V4L2_PIX_FMT_H264, w, h, 4 * 1024 * 1024),
          hevc ? "HEVC format (requires hardware/driver support)" : "H264 format");
#ifdef V4L2_CID_MPEG_VIDEO_CUDA_MEM_TYPE
    // Thor's installed MMAPI rejects setCudaMemType after setOutputPlaneFormat,
    // despite the published ordering guidance; keep this before output format setup.
    if (!direct_dmabuf)
    {
        configure_input_memory(*encoder);
    }
#endif
    check(encoder->setOutputPlaneFormat(
              V4L2_PIX_FMT_NV12M, w, h,
              (options.color_matrix == camera::ColorMatrix::BT709) ? V4L2_COLORSPACE_REC709 : V4L2_COLORSPACE_SMPTE170M),
          "NV12 input");
    check(encoder->setProfile(hevc ? static_cast<std::uint32_t>(V4L2_MPEG_VIDEO_H265_PROFILE_MAIN) :
                                     static_cast<std::uint32_t>(V4L2_MPEG_VIDEO_H264_PROFILE_BASELINE)),
          "8-bit codec profile");
    check(encoder->setRateControlMode(V4L2_MPEG_VIDEO_BITRATE_MODE_CBR), "CBR");
    set_bitrate(bitrate);
    // MMAPI permits VBV sizing only before buffer allocation. Size it to one frame
    // at the initial bitrate; runtime bitrate feedback must not resize this reservoir.
    check(encoder->setVirtualBufferSize(bitrate / fps), "one-frame rate-control buffer");
    check(encoder->setFrameRate(fps, 1), "frame rate");
    check(encoder->setIDRInterval(options.idr_frames ? options.idr_frames : fps), "IDR interval");
    check(encoder->setIFrameInterval(options.idr_frames ? options.idr_frames : fps), "I frame interval");
    check(encoder->setNumBFrames(0), "disable frame reordering");
    const auto optional_control = [](int result, const char* name)
    {
        if (result < 0)
        {
            isaaccapture::Logger::get("isaaccapture.media_bridge.encoder")
                ->warn("Optional encoder control {} unavailable: {}", name, std::strerror(errno));
        }
    };
    optional_control(encoder->setMaxPerfMode(1), "maximum performance");
    optional_control(encoder->setHWPresetType(V4L2_ENC_HW_PRESET_ULTRAFAST), "ultrafast preset");
    optional_control(encoder->setNumReferenceFrames(1), "single reference frame");
    check(encoder->setInsertSpsPpsAtIdrEnabled(true), "SPS/PPS");
    // JetPack 6.2 accepts the range control but can still emit limited-range VUI.
    // Normalize the compressed SPS with the bounded SPS metadata writer; verify emitted flags, not ioctl success.
    check(encoder->setInsertVuiEnabled(true), "insert colour VUI");
    check(encoder->setExtendedColorFormat((options.color_range == camera::ColorRange::FULL)), "colour range");
    check(encoder->output_plane.setupPlane(
              direct_dmabuf ? V4L2_MEMORY_DMABUF : V4L2_MEMORY_MMAP, 2, !direct_dmabuf, false),
          "input buffers");
    check(encoder->capture_plane.setupPlane(V4L2_MEMORY_MMAP, 2, true, false), "encoded buffers");
    check(encoder->output_plane.setStreamStatus(true), "start input");
    check(encoder->capture_plane.setStreamStatus(true), "start output");
    for (std::uint32_t i = 0; i < encoder->capture_plane.getNumBuffers(); ++i)
    {
        v4l2_buffer buffer{};
        v4l2_plane planes[MAX_PLANES]{};
        buffer.index = i;
        buffer.m.planes = planes;
        check(encoder->capture_plane.qBuffer(buffer, nullptr), "queue encoded buffer");
    }
    worker = std::thread(&V4L2Encoder::dequeue_worker, this);
}

V4L2Encoder::~V4L2Encoder()
{
    cancel();
}

void V4L2Encoder::set_bitrate(std::uint32_t bitrate)
{
    if (!encoder)
    {
        throw std::logic_error("Encoder is closed");
    }

    if (bitrate == current_bitrate)
    {
        return;
    }

    check(encoder->setBitrate(bitrate), "bitrate");
    current_bitrate = bitrate;
}

void V4L2Encoder::cancel() noexcept
{
    {
        std::lock_guard lock(completion_mutex);
        stopping = true;
    }
    completion_changed.notify_all();
    // Blocking DQBUF holds no MMAPI control mutex. STREAMOFF releases both dequeues
    // before their thread and borrowed camera input can be destroyed.
    if (encoder)
    {
        encoder->abort();
    }
    if (worker.joinable())
    {
        worker.join();
    }
    encoder.reset();
}

void V4L2Encoder::dequeue_worker()
{
    for (;;)
    {
        {
            std::unique_lock lock(completion_mutex);
            completion_changed.wait(lock, [&] { return submitted || stopping; });
            if (stopping)
            {
                return;
            }
            submitted = false;
        }
        v4l2_buffer output{};
        std::array<v4l2_plane, MAX_PLANES> planes{};
        output.m.planes = planes.data();
        output.length = encoder->capture_plane.getNumPlanes();
        NvBuffer* frame = nullptr;
        int error = 0;
        int result;
        // MMAPI's retry argument is a count, not a timeout. Blocking-mode drivers
        // can still return EAGAIN; the caller deadline and STREAMOFF bound this wait.
        do
        {
            result = encoder->capture_plane.dqBuffer(output, &frame, nullptr, static_cast<std::uint32_t>(-1));
        } while (result < 0 && errno == EINTR);
        if (result < 0)
        {
            error = errno;
        }
        if (!error)
        {
            v4l2_buffer input{};
            std::array<v4l2_plane, MAX_PLANES> input_planes{};
            input.m.planes = input_planes.data();
            input.length = encoder->output_plane.getNumPlanes();
            do
            {
                result = encoder->output_plane.dqBuffer(input, nullptr, nullptr, static_cast<std::uint32_t>(-1));
            } while (result < 0 && errno == EINTR);
            if (result < 0)
            {
                error = errno;
            }
        }
        {
            std::lock_guard lock(completion_mutex);
            completed_buffer = output;
            completed_planes = planes;
            completed_frame = frame;
            completion_error = error;
            completed = true;
        }
        completion_changed.notify_all();
    }
}

void V4L2Encoder::wait_for_output(v4l2_buffer& output, v4l2_plane* planes, NvBuffer*& frame)
{
    std::unique_lock lock(completion_mutex);
    completed = false;
    submitted = true;
    completion_changed.notify_all();
    if (!completion_changed.wait_for(lock, std::chrono::seconds(2), [&] { return completed || stopping; }))
    {
        throw std::runtime_error("V4L2 encoder: timed out waiting for encoded frame");
    }
    if (stopping)
    {
        throw std::runtime_error("V4L2 encoder: stopped while waiting for encoded frame");
    }
    if (completion_error)
    {
        throw std::runtime_error("V4L2 encoder: dequeue failed: " + std::string(std::strerror(completion_error)));
    }
    output = completed_buffer;
    std::copy(completed_planes.begin(), completed_planes.end(), planes);
    output.m.planes = planes;
    frame = completed_frame;
}

void V4L2Encoder::prepare_input(const core::camera::ImageView& image)
{
    if (!encoder)
    {
        throw std::logic_error("Encoder is closed");
    }

    if (!image.stream || image.stream->width != width || image.stream->height != height)
    {
        throw std::runtime_error("Camera dimensions changed; restart sender");
    }

    auto required = options;
    encoder_options_for_stream(*image.stream, required);
    if (direct_dmabuf)
    {
        if (image.stream->memory != core::camera::MemoryKind::DMABUF ||
            image.stream->pixel_format != core::camera::PixelFormat::NV12 || image.dmabuf < 0)
        {
            throw std::runtime_error("Direct encoder input requires an NV12 DMA-BUF");
        }
        NvBufSurface* surface = nullptr;
        check(NvBufSurfaceFromFd(image.dmabuf, reinterpret_cast<void**>(&surface)), "resolve camera DMA-BUF");
        if (!surface || surface->batchSize != 1 || !surface->surfaceList ||
            surface->surfaceList[0].planeParams.num_planes != 2 || surface->surfaceList[0].width != width ||
            surface->surfaceList[0].height != height)
        {
            throw std::runtime_error("Invalid camera DMA-BUF surface");
        }
        input_fd = image.dmabuf;

        for (unsigned p = 0; p < 2; ++p)
        {
            input_sizes[p] = surface->surfaceList[0].planeParams.psize[p];
        }
        return;
    }

    if (image.stream->memory == core::camera::MemoryKind::DMABUF &&
        image.stream->dmabuf_layout != core::camera::DmabufLayout::ROWS)
    {
        throw std::runtime_error("V4L2 sender currently copies CUDA rows; configure the camera plugin with layout: rows");
    }

    auto* input = encoder->output_plane.getNthBuffer(0);
    if (!input || input->n_planes != 2)
    {
        throw std::runtime_error("Unexpected encoder input plane count");
    }

    if (image.stream->on_gpu() || image.stream->pixel_format != core::camera::PixelFormat::NV12)
    {
        if (image.stream->on_gpu() && image.cuda_device_index != 0)
        {
            throw std::runtime_error("Jetson sender currently requires camera buffers on CUDA device 0");
        }
        if (!converter)
        {
            converter = std::make_unique<PixelConverter>(width, height, (options.color_range == camera::ColorRange::FULL),
                                                         (options.color_matrix == camera::ColorMatrix::BT709));
        }
        const void* source[2]{};
        std::size_t pitches[2]{};
        const auto format = image.stream->pixel_format;
        const unsigned planes = format == core::camera::PixelFormat::NV12 ? 2 : 1;
        for (unsigned p = 0; p < planes; ++p)
        {
            pitches[p] = image.stream->planes[p].stride_bytes;
            if (image.stream->on_gpu())
            {
                source[p] = reinterpret_cast<const void*>(image.cuda_plane(p));
            }
            else
            {
                const auto bytes = image.plane(p);
                const auto row_bytes =
                    std::size_t(width) *
                    (format == core::camera::PixelFormat::BGRA8 || format == core::camera::PixelFormat::RGBA8 ? 4 : 1);
                const auto rows = p == 0 ? height : height / 2;
                if (pitches[p] < row_bytes || bytes.size() < (rows - 1) * pitches[p] + row_bytes)
                {
                    throw std::runtime_error("Invalid camera plane extent");
                }
                source[p] = bytes.data();
            }
        }
        for (unsigned p = 0; p < 2; ++p)
        {
            auto& dest = input->planes[p];
            const auto rows = p == 0 ? height : height / 2;
            if (!dest.data || dest.fmt.stride < width || dest.length < std::size_t(rows) * dest.fmt.stride)
            {
                throw std::runtime_error("Invalid encoder plane extent");
            }
            std::memset(dest.data, 0, dest.length);
            dest.bytesused = rows * dest.fmt.stride;
        }
        unsigned conversion_format;
        switch (format)
        {
        case core::camera::PixelFormat::BGRA8:
            conversion_format = PixelConverter::BGRA;
            break;
        case core::camera::PixelFormat::RGBA8:
            conversion_format = PixelConverter::RGBA;
            break;
        case core::camera::PixelFormat::GRAY8:
            conversion_format = PixelConverter::GRAY;
            break;
        case core::camera::PixelFormat::NV12:
            conversion_format = PixelConverter::NV12;
            break;
        default:
            throw std::runtime_error("Unsupported camera pixel format");
        }
        converter->copy(source, pitches, conversion_format, image.stream->on_gpu(), input->planes[0].data,
                        input->planes[0].fmt.stride, input->planes[1].data, input->planes[1].fmt.stride);

        return;
    }

    for (std::uint32_t p = 0; p < 2; ++p)
    {
        const auto source = image.plane(p);
        const auto source_stride = image.stream->planes[p].stride_bytes;
        auto& dest = input->planes[p];
        const auto rows = p == 0 ? height : height / 2;
        if (!dest.data || source_stride < width || source.size() < (rows - 1) * source_stride + width ||
            dest.fmt.stride < width || dest.length < rows * dest.fmt.stride)
        {
            throw std::runtime_error("Invalid NV12 plane extent");
        }
        std::memset(dest.data, 0, dest.length);
        for (std::uint32_t y = 0; y < rows; ++y)
        {
            std::memcpy(dest.data + y * dest.fmt.stride, source.data() + y * source_stride, width);
        }
        dest.bytesused = rows * dest.fmt.stride;
    }
}

EncodedAccessUnit V4L2Encoder::encode(const camera::ImageView& image,
                                      std::uint64_t timestamp_us,
                                      bool force_keyframe,
                                      std::vector<std::uint8_t> storage)
try
{
    prepare_input(image);

    if (force_keyframe)
    {
#ifdef V4L2_CID_MPEG_VIDEO_CUDA_MEM_TYPE
        if (gpu_enabled(*encoder))
        {
            v4l2_ext_control control{};
            control.id = V4L2_CID_MPEG_VIDEOENC_FORCE_IDR_FRAME;
            control.value = 1;
            v4l2_ext_controls controls{};
            controls.ctrl_class = V4L2_CTRL_CLASS_MPEG;
            controls.count = 1;
            controls.controls = &control;
            check(encoder->setExtControls(controls), "force GPU IDR");
        }
        else
#endif
            check(encoder->forceIDR(), "force IDR");
    }

    v4l2_buffer input{};
    v4l2_plane input_planes[MAX_PLANES]{};
    input.m.planes = input_planes;
    input.timestamp.tv_sec = timestamp_us / 1000000;
    input.timestamp.tv_usec = timestamp_us % 1000000;
    input.flags = V4L2_BUF_FLAG_TIMESTAMP_COPY;
    auto* owned = encoder->output_plane.getNthBuffer(0);
    for (std::uint32_t p = 0; p < owned->n_planes; ++p)
    {
        input_planes[p].bytesused = direct_dmabuf ? input_sizes[p] : owned->planes[p].bytesused;
        if (direct_dmabuf)
        {
            input_planes[p].m.fd = input_fd;
        }
    }

    check(encoder->output_plane.qBuffer(input, nullptr), "submit input");

    NvBuffer* returned = nullptr;
    v4l2_buffer output{};
    v4l2_plane output_planes[MAX_PLANES]{};
    output.m.planes = output_planes;
    output.length = encoder->capture_plane.getNumPlanes();
    wait_for_output(output, output_planes, returned);
    if (!returned || output_planes[0].data_offset >= output_planes[0].bytesused ||
        output_planes[0].bytesused > returned->planes[0].length)
    {
        throw std::runtime_error("Invalid encoded frame extent");
    }

    bool inter_frame =
        (output.flags & (V4L2_BUF_FLAG_PFRAME | V4L2_BUF_FLAG_BFRAME)) && !(output.flags & V4L2_BUF_FLAG_KEYFRAME);
    // Orin R36.4.3 can omit P/B flags. Its output metadata avoids scanning
    // and copying the compressed payload just to classify those frames.
    if (!(output.flags & (V4L2_BUF_FLAG_KEYFRAME | V4L2_BUF_FLAG_PFRAME | V4L2_BUF_FLAG_BFRAME)) &&
        output_metadata_available)
    {
        v4l2_ctrl_videoenc_outputbuf_metadata frame_metadata{};
        if (encoder->getMetadata(output.index, frame_metadata) == 0)
        {
            inter_frame = !frame_metadata.KeyFrame;
        }
        else
        {
            output_metadata_available = false;
        }
    }
    if (inter_frame)
    {
        storage.assign(returned->planes[0].data + output_planes[0].data_offset,
                       returned->planes[0].data + output_planes[0].bytesused);
        check(encoder->capture_plane.qBuffer(output, nullptr), "return encoded buffer");
        last_keyframe = false;
        return { std::move(storage), false };
    }

    auto& bytes = encoded_bytes;
    bytes.assign(
        returned->planes[0].data + output_planes[0].data_offset, returned->planes[0].data + output_planes[0].bytesused);
    check(encoder->capture_plane.qBuffer(output, nullptr), "return encoded buffer");
    // Drivers may omit repeated parameter sets despite the control. Late joiners
    // need an ordered, complete set (VPS/SPS/PPS for HEVC) before their first IDR.
    const bool hevc = options.codec == Codec::HEVC;
    bool idr = false;
    bool has_vps = false;
    bool has_sps = false;
    bool has_pps = false;
    auto start_code = [&bytes](std::size_t i) -> std::size_t
    {
        if (i + 3 <= bytes.size() && bytes[i] == 0 && bytes[i + 1] == 0)
        {
            if (bytes[i + 2] == 1)
            {
                return 3;
            }
            if (i + 4 <= bytes.size() && bytes[i + 2] == 0 && bytes[i + 3] == 1)
            {
                return 4;
            }
        }
        return 0;
    };
    for (std::size_t i = 0; i < bytes.size();)
    {
        const auto prefix = start_code(i);
        if (!prefix || i + prefix == bytes.size())
        {
            ++i;
            continue;
        }
        auto end = i + prefix + 1;
        while (end < bytes.size() && !start_code(end))
        {
            ++end;
        }
        const auto type = hevc ? (bytes[i + prefix] >> 1) & 63 : bytes[i + prefix] & 31;
        idr |= hevc ? (type == 19 || type == 20) : type == 5;
        const bool is_vps = hevc && type == 32;
        const bool is_sps = type == (hevc ? 33 : 7);
        const bool is_pps = type == (hevc ? 34 : 8);
        if (is_vps || is_sps || is_pps)
        {
            auto& saved = is_vps ? vps : is_sps ? sps : pps;
            saved.assign(bytes.begin() + i, bytes.begin() + end);
            has_vps |= is_vps;
            has_sps |= is_sps;
            has_pps |= is_pps;
        }
        i = end;
    }

    last_keyframe = idr;
    if (idr && (!has_sps || !has_pps || (hevc && !has_vps)))
    {
        if (sps.empty() || pps.empty() || (hevc && vps.empty()))
        {
            throw std::runtime_error("IDR frame has no complete cached parameter sets");
        }
        complete.clear();
        if (hevc)
        {
            complete.insert(complete.end(), vps.begin(), vps.end());
        }
        complete.insert(complete.end(), sps.begin(), sps.end());
        complete.insert(complete.end(), pps.begin(), pps.end());
        complete.insert(complete.end(), bytes.begin(), bytes.end());
        return { metadata.apply(complete, std::move(storage)), last_keyframe };
    }

    return { metadata.apply(bytes, std::move(storage)), last_keyframe };
}

catch (...)
{
    // Stop device reads before the caller unwinds and releases borrowed camera memory.
    cancel();
    throw;
}

}
