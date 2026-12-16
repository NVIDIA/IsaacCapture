// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/media_codec/decoder.hpp"

#include <camera/cuda_pool.hpp>

#include <NvVideoDecoder.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <cuda.h>
#include <cudaEGL.h>
#include <fcntl.h>
#include <map>
#include <nvbufsurface.h>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace core::media_codec
{
namespace
{
using namespace std::chrono_literals;

void check(int result, const char* operation)
{
    if (result < 0)
    {
        throw DecodeError(std::string(operation) + ": " + std::strerror(errno));
    }
}

void cuda_check(CUresult result, const char* operation)
{
    if (result != CUDA_SUCCESS)
    {
        const char* name = nullptr;
        cuGetErrorName(result, &name);
        throw DecodeError(std::string(operation) + ": " + (name ? name : "CUDA error"));
    }
}

struct ContextScope
{
    explicit ContextScope(CUcontext context)
    {
        cuda_check(cuCtxPushCurrent(context), "Push decoder context");
    }

    ~ContextScope()
    {
        CUcontext previous = nullptr;
        cuCtxPopCurrent(&previous);
    }
};

struct EglMapping
{
    NvBufSurface* surface = nullptr;
    CUgraphicsResource resource = nullptr;
    ~EglMapping()
    {
        if (resource)
        {
            cuGraphicsUnregisterResource(resource);
        }
        if (surface)
        {
            NvBufSurfaceUnMapEglImage(surface, 0);
        }
    }
};
}

struct Decoder::State
{
    Codec codec;
    CUcontext context = nullptr;
    std::shared_ptr<void> context_owner;
    std::unique_ptr<NvVideoDecoder> decoder;
    camera::StreamDescription stream;
    v4l2_rect crop{};
    bool configured = false;
    bool waiting_key = true;
    std::optional<std::uint64_t> previous;
    std::uint64_t stamp = 0;
    struct Metadata
    {
        std::uint64_t capture_ns, sequence;
    };
    std::map<std::uint64_t, Metadata> pending;
    std::vector<std::pair<std::size_t, std::shared_ptr<const std::uint8_t>>> pool;

    explicit State(Codec value) : codec(value)
    {
    }

    ~State()
    {
        if (context)
        {
            if (cuCtxPushCurrent(context) == CUDA_SUCCESS)
            {
                decoder.reset();
                pool.clear();
                CUcontext previous_context = nullptr;
                cuCtxPopCurrent(&previous_context);
            }
        }
    }

    void reset()
    {
        decoder.reset();
        configured = false;
        waiting_key = true;
        pending.clear();
        decoder.reset(NvVideoDecoder::createVideoDecoder("media_codec_decode", O_NONBLOCK));
        if (!decoder)
        {
            throw DecodeError("Create Jetson V4L2 decoder failed");
        }
        check(decoder->subscribeEvent(V4L2_EVENT_RESOLUTION_CHANGE, 0, 0), "Subscribe decoder format");
        check(decoder->setOutputPlaneFormat(
                  codec == Codec::H264 ? V4L2_PIX_FMT_H264 : V4L2_PIX_FMT_H265, 16 * 1024 * 1024),
              "Set decoder input");
        // The bridge encoders produce complete access units without B-frame reordering.
        check(decoder->setFrameInputMode(0), "Set complete-frame input");
        check(decoder->disableDPB(), "Set low-latency decode");
        check(decoder->enableMetadataReporting(), "Enable decode error reporting");
        check(decoder->output_plane.setupPlane(V4L2_MEMORY_MMAP, 1, true, false), "Allocate decoder input");
        check(decoder->output_plane.setStreamStatus(true), "Start decoder input");
    }

    void configure()
    {
        v4l2_format format{};
        v4l2_crop visible{};
        check(decoder->capture_plane.getFormat(format), "Read decoder format");
        check(decoder->capture_plane.getCrop(visible), "Read decoder crop");
        crop = visible.c;
        if (!crop.width || !crop.height || crop.width > 8192 || crop.height > 8192 || crop.width % 2 ||
            crop.height % 2 || crop.left < 0 || crop.top < 0 || crop.left % 2 || crop.top % 2 ||
            std::uint64_t(crop.left) + crop.width > format.fmt.pix_mp.width ||
            std::uint64_t(crop.top) + crop.height > format.fmt.pix_mp.height ||
            format.fmt.pix_mp.pixelformat != V4L2_PIX_FMT_NV12M)
        {
            throw DecodeError("Jetson decoder requires even 8-bit NV12 output up to 8192");
        }
        decoder->capture_plane.deinitPlane();
        check(decoder->setCapturePlaneFormat(
                  format.fmt.pix_mp.pixelformat, format.fmt.pix_mp.width, format.fmt.pix_mp.height),
              "Set decoder capture format");
        int minimum = 0;
        check(decoder->getMinimumCapturePlaneBuffers(minimum), "Read decoder buffer count");
        if (minimum < 1 || minimum > 32)
        {
            throw DecodeError("Invalid decoder buffer count");
        }
        check(decoder->capture_plane.setupPlane(V4L2_MEMORY_MMAP, minimum + 2, false, false), "Allocate decoder output");
        check(decoder->capture_plane.setStreamStatus(true), "Start decoder output");
        for (unsigned i = 0; i < decoder->capture_plane.getNumBuffers(); ++i)
        {
            v4l2_plane planes[MAX_PLANES]{};
            v4l2_buffer buffer{};
            buffer.index = i;
            buffer.m.planes = planes;
            check(decoder->capture_plane.qBuffer(buffer, nullptr), "Queue decoder output");
        }
        stream = {};
        stream.width = crop.width;
        stream.height = crop.height;
        stream.memory = camera::MemoryKind::CUDA;
        stream.cuda_device = camera::cuda_device_uuid(0);
        stream.pixel_format = camera::PixelFormat::NV12;
        stream.plane_count = 2;
        stream.planes[0] = { 0, crop.width };
        stream.planes[1] = { crop.width * crop.height, crop.width };
        stream.slot_bytes = std::size_t(crop.width) * crop.height * 3 / 2;
        const auto& f = format.fmt.pix_mp;
        stream.color_range =
            f.quantization == V4L2_QUANTIZATION_FULL_RANGE ? camera::ColorRange::FULL : camera::ColorRange::LIMITED;
        stream.color_matrix = f.colorspace == V4L2_COLORSPACE_REC709 ? camera::ColorMatrix::BT709 :
                              f.colorspace == V4L2_COLORSPACE_BT2020 ? camera::ColorMatrix::BT2020 :
                                                                       camera::ColorMatrix::BT601;
        configured = true;
    }

    void dequeue(NvV4l2ElementPlane& plane, v4l2_buffer& buffer, NvBuffer*& result)
    {
        const auto deadline = std::chrono::steady_clock::now() + 2s;
        while (plane.dqBuffer(buffer, &result, nullptr, 0) < 0)
        {
            if (errno != EAGAIN && errno != EINTR)
            {
                check(-1, "Dequeue decoder buffer");
            }
            if (&plane == &decoder->capture_plane)
            {
                // Resolution notification can arrive after the first output poll.
                v4l2_event event{};
                if (decoder->dqEvent(event, 0) == 0 && event.type == V4L2_EVENT_RESOLUTION_CHANGE)
                {
                    configure();
                }
            }
            if (std::chrono::steady_clock::now() >= deadline)
            {
                throw DecodeError("Jetson decoder timed out");
            }
            std::this_thread::sleep_for(1ms);
        }
    }

    bool copy(NvBuffer& buffer, const Metadata& metadata, Image& output)
    {
        const auto bytes = stream.slot_bytes;
        std::shared_ptr<const std::uint8_t> pixels;
        for (auto& slot : pool)
        {
            if (slot.first == bytes && slot.second.use_count() == 1)
            {
                pixels = slot.second;
                break;
            }
        }
        if (!pixels)
        {
            std::erase_if(
                pool, [bytes](const auto& slot) { return slot.first != bytes && slot.second.use_count() == 1; });
            if (pool.size() >= 16)
            {
                return false;
            }
            CUdeviceptr pointer = 0;
            cuda_check(cuMemAlloc(&pointer, bytes), "Allocate decoded CUDA image");
            pixels = { reinterpret_cast<const std::uint8_t*>(pointer), [owner = context_owner](const std::uint8_t* p)
                       {
                           if (cuCtxPushCurrent(static_cast<CUcontext>(owner.get())) == CUDA_SUCCESS)
                           {
                               cuMemFree(reinterpret_cast<CUdeviceptr>(p));
                               CUcontext previous = nullptr;
                               cuCtxPopCurrent(&previous);
                           }
                       } };
            pool.emplace_back(bytes, pixels);
        }
        NvBufSurface* surface = nullptr;
        check(NvBufSurfaceFromFd(buffer.planes[0].fd, reinterpret_cast<void**>(&surface)), "Import decoded surface");
        check(NvBufSurfaceMapEglImage(surface, 0), "Map decoded EGL image");
        EglMapping mapping;
        mapping.surface = surface;
        cuda_check(cuGraphicsEGLRegisterImage(&mapping.resource, surface->surfaceList[0].mappedAddr.eglImage,
                                              CU_GRAPHICS_MAP_RESOURCE_FLAGS_READ_ONLY),
                   "Register decoded EGL image");
        CUeglFrame frame{};
        cuda_check(cuGraphicsResourceGetMappedEglFrame(&frame, mapping.resource, 0, 0), "Read decoded CUDA planes");
        if (frame.planeCount != 2)
        {
            throw DecodeError("Expected two decoded NV12 planes");
        }
        for (unsigned p = 0; p < 2; ++p)
        {
            CUDA_MEMCPY2D transfer{};
            transfer.srcXInBytes = crop.left;
            transfer.srcY = crop.top / (p ? 2 : 1);
            if (frame.frameType == CU_EGL_FRAME_TYPE_ARRAY)
            {
                transfer.srcMemoryType = CU_MEMORYTYPE_ARRAY;
                transfer.srcArray = frame.frame.pArray[p];
            }
            else
            {
                transfer.srcMemoryType = CU_MEMORYTYPE_DEVICE;
                transfer.srcDevice = reinterpret_cast<CUdeviceptr>(frame.frame.pPitch[p]);
                transfer.srcPitch = surface->surfaceList[0].planeParams.pitch[p];
            }
            transfer.dstMemoryType = CU_MEMORYTYPE_DEVICE;
            transfer.dstDevice = reinterpret_cast<CUdeviceptr>(pixels.get()) + stream.planes[p].offset_bytes;
            transfer.dstPitch = stream.width;
            transfer.WidthInBytes = stream.width;
            transfer.Height = stream.height / (p ? 2 : 1);
            cuda_check(cuMemcpy2D(&transfer), "Copy decoded CUDA plane");
        }
        output = { stream, std::move(pixels), metadata.capture_ns, metadata.sequence };
        return true;
    }
};

Decoder::Decoder(Codec codec) : state(std::make_unique<State>(codec))
{
    if (codec != Codec::H264 && codec != Codec::HEVC)
    {
        throw std::invalid_argument("Jetson decoder supports H.264 and HEVC");
    }
    cuda_check(cuInit(0), "Initialize decoder CUDA");
    cuda_check(cuDevicePrimaryCtxRetain(&state->context, 0), "Retain decoder context");
    state->context_owner = { state->context, [](void*) { cuDevicePrimaryCtxRelease(0); } };
    ContextScope scope(state->context);
    state->reset();
}

Decoder::~Decoder() = default;

bool Decoder::decode(Packet& packet, Image& output)
{
    auto& s = *state;
    ContextScope scope(s.context);
    packet.needs_keyframe = false;
    if (packet.bytes.empty() || packet.bytes.size() > 16 * 1024 * 1024)
    {
        throw DecodeError("Invalid encoded access unit size");
    }
    try
    {
        if (!s.decoder || packet.discontinuity || (s.previous && packet.sequence != *s.previous + 1))
        {
            s.reset();
        }
        s.previous = packet.sequence;
        if (s.waiting_key && !packet.keyframe)
        {
            packet.needs_keyframe = true;
            return false;
        }
        s.waiting_key = false;
        auto* input = s.decoder->output_plane.getNthBuffer(0);
        if (packet.bytes.size() > input->planes[0].length)
        {
            throw DecodeError("Access unit exceeds decoder input capacity");
        }
        // MMAPI qBuffer takes MMAP bytesused from NvBuffer, not the v4l2_plane argument.
        input->planes[0].bytesused = packet.bytes.size();
        std::memcpy(input->planes[0].data, packet.bytes.data(), packet.bytes.size());
        v4l2_buffer queued{};
        v4l2_plane planes[MAX_PLANES]{};
        queued.m.planes = planes;
        planes[0].bytesused = packet.bytes.size();
        queued.flags = V4L2_BUF_FLAG_TIMESTAMP_COPY;
        const auto stamp = ++s.stamp;
        queued.timestamp.tv_sec = stamp / 1000000;
        queued.timestamp.tv_usec = stamp % 1000000;
        s.pending.emplace(stamp, State::Metadata{ packet.capture_ns, packet.sequence });
        check(s.decoder->output_plane.qBuffer(queued, nullptr), "Submit encoded access unit");
        v4l2_event event{};
        if (!s.configured)
        {
            check(s.decoder->dqEvent(event, 2000), "Wait for decoder format");
            if (event.type != V4L2_EVENT_RESOLUTION_CHANGE)
            {
                throw DecodeError("Unexpected decoder event");
            }
            s.configure();
        }
        else if (s.decoder->dqEvent(event, 0) == 0 && event.type == V4L2_EVENT_RESOLUTION_CHANGE)
        {
            s.configure();
        }
        NvBuffer* returned = nullptr;
        v4l2_buffer captured{};
        v4l2_plane capture_planes[MAX_PLANES]{};
        captured.m.planes = capture_planes;
        s.dequeue(s.decoder->capture_plane, captured, returned);
        v4l2_ctrl_videodec_outputbuf_metadata status{};
        check(s.decoder->getMetadata(captured.index, status), "Read decoder status");
        if (!returned || (captured.flags & V4L2_BUF_FLAG_ERROR) ||
            (status.bValidFrameStatus && status.FrameDecStats.DecodeError))
        {
            throw DecodeError("Jetson decoder reported a damaged frame");
        }
        const auto received = std::uint64_t(captured.timestamp.tv_sec) * 1000000 + captured.timestamp.tv_usec;
        const auto found = s.pending.find(received);
        if (found == s.pending.end())
        {
            throw DecodeError("Decoded frame has no matching timestamp");
        }
        const auto metadata = found->second;
        s.pending.erase(found);
        const bool ready = s.copy(*returned, metadata, output);
        check(s.decoder->capture_plane.qBuffer(captured, nullptr), "Return decoder output");
        s.dequeue(s.decoder->output_plane, queued, returned);
        return ready;
    }
    catch (...)
    {
        // A failed dequeue/copy may leave buffers in flight. Recreate the session before reuse.
        s.decoder.reset();
        s.pending.clear();
        s.previous.reset();
        s.waiting_key = true;
        packet.needs_keyframe = true;
        throw;
    }
}
}
