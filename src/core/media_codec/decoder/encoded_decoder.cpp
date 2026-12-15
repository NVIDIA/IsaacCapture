// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved. SPDX-License-Identifier: Apache-2.0

#include "inc/media_codec/decoder.hpp"

#include <camera/cuda_pool.hpp>

#include <algorithm>
#include <cuda.h>
#include <dlfcn.h>
#include <exception>
#include <map>
#include <nvcuvid.h>
#include <string>
#include <vector>

namespace core::media_codec
{
namespace
{
void check(CUresult result, const char* operation)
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
        check(cuCtxPushCurrent(context), "Push CUDA context");
    }

    ~ContextScope()
    {
        CUcontext previous = nullptr;
        cuCtxPopCurrent(&previous);
    }
};

// Load only when decoding is requested: Jetson sender-only installations need
// no libnvcuvid.
struct NvdecApi
{
    std::shared_ptr<void> library{ dlopen("libnvcuvid.so.1", RTLD_NOW | RTLD_LOCAL), [](void* p)
                                   {
                                       if (p)
                                       {
                                           dlclose(p);
                                       }
                                   } };

    template <typename T>
    T symbol(const char* name)
    {
        auto address = library ? dlsym(library.get(), name) : nullptr;
        if (!address)
        {
            throw DecodeError(std::string("NVIDIA driver NVDEC API unavailable: ") + name);
        }
        return reinterpret_cast<T>(address);
    }

#define NVDEC_ENTRY(name) decltype(&::name) name = symbol<decltype(&::name)>(#name)
    NVDEC_ENTRY(cuvidCreateVideoParser);
    NVDEC_ENTRY(cuvidDestroyVideoParser);
    NVDEC_ENTRY(cuvidParseVideoData);
    NVDEC_ENTRY(cuvidGetDecoderCaps);
    NVDEC_ENTRY(cuvidCreateDecoder);
    NVDEC_ENTRY(cuvidDestroyDecoder);
    NVDEC_ENTRY(cuvidDecodePicture);
    NVDEC_ENTRY(cuvidMapVideoFrame64);
    NVDEC_ENTRY(cuvidUnmapVideoFrame64);
#undef NVDEC_ENTRY
};
} // namespace

struct Decoder::State
{
    NvdecApi api;
    CUcontext context = nullptr;
    std::shared_ptr<void> context_owner;
    CUvideoparser parser = nullptr;
    CUvideodecoder decoder = nullptr;
    cudaVideoCodec codec;
    CUVIDEOFORMAT format{};
    int width = 0;
    int height = 0;
    bool waiting_key = true;
    std::optional<std::uint64_t> previous;
    std::int64_t sequence = 0;
    std::exception_ptr callback_error;

    struct Metadata
    {
        std::uint64_t capture_ns;
        std::uint64_t sequence;
    };

    std::map<std::int64_t, Metadata> pending;
    std::vector<std::pair<std::size_t, std::shared_ptr<const std::uint8_t>>> pool;
    std::optional<Image> ready;
    std::optional<Metadata> ready_metadata;

    ~State()
    {
        if (context)
        {
            CUcontext old = nullptr;
            if (cuCtxPushCurrent(context) == CUDA_SUCCESS)
            {
                if (parser)
                {
                    api.cuvidDestroyVideoParser(parser);
                }
                if (decoder)
                {
                    api.cuvidDestroyDecoder(decoder);
                }
                cuCtxPopCurrent(&old);
            }
        }
    }

    template <typename F>
    int callback(F function) noexcept
    {
        try
        {
            return function();
        }
        catch (...)
        {
            callback_error = std::current_exception();
            return 0;
        }
    }

    void reset()
    {
        if (parser)
        {
            api.cuvidDestroyVideoParser(parser);
            parser = nullptr;
        }
        if (decoder)
        {
            api.cuvidDestroyDecoder(decoder);
            decoder = nullptr;
        }
        pending.clear();
        ready.reset();
        ready_metadata.reset();
        waiting_key = true;
        callback_error = nullptr;
        CUVIDPARSERPARAMS parameters{};
        parameters.CodecType = codec;
        parameters.ulMaxNumDecodeSurfaces = 1;
        parameters.ulMaxDisplayDelay = 0;
        parameters.ulClockRate = 1000000;
        parameters.pUserData = this;
        parameters.pfnSequenceCallback = [](void* data, CUVIDEOFORMAT* f)
        {
            auto& self = *static_cast<State*>(data);
            return self.callback([&] { return self.configure(*f); });
        };
        parameters.pfnDecodePicture = [](void* data, CUVIDPICPARAMS* picture)
        {
            auto& self = *static_cast<State*>(data);
            return self.callback(
                [&]
                {
                    if (picture->field_pic_flag)
                    {
                        throw DecodeError("Interlaced video is unsupported");
                    }
                    check(self.api.cuvidDecodePicture(self.decoder, picture), "NVDEC decode");
                    return 1;
                });
        };
        parameters.pfnDisplayPicture = [](void* data, CUVIDPARSERDISPINFO* picture)
        {
            auto& self = *static_cast<State*>(data);
            return self.callback([&] { return self.display(*picture); });
        };
        check(api.cuvidCreateVideoParser(&parser, &parameters), "Create NVDEC parser");
    }

    int configure(const CUVIDEOFORMAT& f)
    {
        const int w = f.display_area.right - f.display_area.left;
        const int h = f.display_area.bottom - f.display_area.top;
        if (w < 48 || h < 16 || w > 8192 || h > 8192 || w % 2 || h % 2 || f.chroma_format != cudaVideoChromaFormat_420 ||
            f.bit_depth_luma_minus8 || f.bit_depth_chroma_minus8 || !f.progressive_sequence)
        {
            throw DecodeError(
                "NVDEC requires progressive 8-bit 4:2:0 video, even "
                "dimensions 48x16 through 8192x8192");
        }
        const auto matrix = f.video_signal_description.matrix_coefficients;
        if (matrix != 0 && matrix != 1 && matrix != 2 && matrix != 5 && matrix != 6)
        {
            throw DecodeError("NVDEC output supports BT.601/BT.709 only");
        }
        CUVIDDECODECAPS caps{};
        caps.eCodecType = codec;
        caps.eChromaFormat = f.chroma_format;
        check(api.cuvidGetDecoderCaps(&caps), "Query NVDEC capabilities");
        if (!caps.bIsSupported || f.coded_width > caps.nMaxWidth || f.coded_height > caps.nMaxHeight ||
            f.coded_width < caps.nMinWidth || f.coded_height < caps.nMinHeight || !(caps.nOutputFormatMask & 1))
        {
            throw DecodeError("GPU cannot decode the negotiated video format");
        }
        if (decoder)
        {
            check(api.cuvidDestroyDecoder(decoder), "Destroy NVDEC decoder");
            decoder = nullptr;
        }
        CUVIDDECODECREATEINFO info{};
        info.CodecType = codec;
        info.ChromaFormat = f.chroma_format;
        info.ulWidth = f.coded_width;
        info.ulHeight = f.coded_height;
        info.ulNumDecodeSurfaces = std::max(2U, static_cast<unsigned>(f.min_num_decode_surfaces));
        info.ulNumOutputSurfaces = 1;
        info.OutputFormat = cudaVideoSurfaceFormat_NV12;
        info.DeinterlaceMode = cudaVideoDeinterlaceMode_Weave;
        info.ulCreationFlags = cudaVideoCreate_PreferCUVID;
        info.ulTargetWidth = w;
        info.ulTargetHeight = h;
        info.display_area.left = f.display_area.left;
        info.display_area.top = f.display_area.top;
        info.display_area.right = f.display_area.right;
        info.display_area.bottom = f.display_area.bottom;
        check(api.cuvidCreateDecoder(&decoder, &info), "Create NVDEC decoder");
        width = w;
        height = h;
        format = f;
        return static_cast<int>(info.ulNumDecodeSurfaces);
    }

    int display(const CUVIDPARSERDISPINFO& picture)
    {
        const auto found = pending.find(picture.timestamp);
        if (found == pending.end())
        {
            throw DecodeError("NVDEC output has no matching frame metadata");
        }
        const auto metadata = found->second;
        pending.erase(found);
        const std::size_t bytes = std::size_t(width) * height * 3 / 2;
        std::shared_ptr<const std::uint8_t> buffer;
        for (auto& slot : pool)
        {
            if (slot.first == bytes && slot.second.use_count() == 1)
            {
                buffer = slot.second;
                break;
            }
        }
        if (!buffer)
        {
            std::erase_if(
                pool, [bytes](const auto& slot) { return slot.first != bytes && slot.second.use_count() == 1; });
            // Keep codec reference state even when consumers retain every output
            // lease.
            if (pool.size() >= 16)
            {
                return 1;
            }
            CUdeviceptr pointer = 0;
            check(cuMemAlloc(&pointer, bytes), "Allocate decoded frame lease");
            // Pixel leases retain the primary context after the decoder/session is
            // destroyed.
            buffer = { reinterpret_cast<const std::uint8_t*>(pointer), [owner = context_owner](const std::uint8_t* p)
                       {
                           CUcontext previous = nullptr;
                           if (cuCtxPushCurrent(static_cast<CUcontext>(owner.get())) == CUDA_SUCCESS)
                           {
                               cuMemFree(reinterpret_cast<CUdeviceptr>(p));
                               cuCtxPopCurrent(&previous);
                           }
                       } };
            pool.emplace_back(bytes, buffer);
        }
        CUVIDPROCPARAMS processing{};
        processing.progressive_frame = picture.progressive_frame;
        processing.top_field_first = picture.top_field_first;
        processing.unpaired_field = 1;
        CUdeviceptr mapped = 0;
        unsigned pitch = 0;
        check(api.cuvidMapVideoFrame64(decoder, picture.picture_index, &mapped, &pitch, &processing), "Map NVDEC frame");
        try
        {
            CUDA_MEMCPY2D copy{};
            copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
            copy.srcDevice = mapped;
            copy.srcPitch = pitch;
            copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
            copy.dstDevice = reinterpret_cast<CUdeviceptr>(buffer.get());
            copy.dstPitch = width;
            copy.WidthInBytes = width;
            copy.Height = height * 3 / 2;
            check(cuMemcpy2D(&copy), "Copy NVDEC frame to owned GPU lease");
        }
        catch (...)
        {
            api.cuvidUnmapVideoFrame64(decoder, mapped);
            throw;
        }
        check(api.cuvidUnmapVideoFrame64(decoder, mapped), "Unmap NVDEC frame");
        if (ready)
        {
            throw DecodeError("Expected one decoded image per access unit");
        }
        ready.emplace();
        ready->pixels = std::move(buffer);
        auto& stream = ready->stream;
        stream.width = width;
        stream.height = height;
        stream.memory = camera::MemoryKind::CUDA;
        stream.pixel_format = camera::PixelFormat::NV12;
        stream.cuda_device = camera::cuda_device_uuid(0);
        stream.plane_count = 2;
        stream.planes[0] = { 0, static_cast<std::uint32_t>(width) };
        stream.planes[1] = { static_cast<std::uint32_t>(width * height), static_cast<std::uint32_t>(width) };
        stream.slot_bytes = bytes;
        stream.color_range = format.video_signal_description.video_full_range_flag ? camera::ColorRange::FULL :
                                                                                     camera::ColorRange::LIMITED;
        stream.color_matrix = format.video_signal_description.matrix_coefficients == 1 ? camera::ColorMatrix::BT709 :
                                                                                         camera::ColorMatrix::BT601;
        ready->capture_ns = metadata.capture_ns;
        ready->sequence = metadata.sequence;
        ready_metadata = metadata;
        return 1;
    }
};

Decoder::Decoder(Codec selected) : state(std::make_unique<State>())
{
    switch (selected)
    {
    case Codec::H264:
        state->codec = cudaVideoCodec_H264;
        break;
    case Codec::HEVC:
        state->codec = cudaVideoCodec_HEVC;
        break;
    case Codec::AV1:
        state->codec = cudaVideoCodec_AV1;
        break;
    default:
        throw std::invalid_argument("Unknown decoder codec");
    }
    check(cuInit(0), "Initialize CUDA");
    check(cuDevicePrimaryCtxRetain(&state->context, 0), "Retain CUDA primary context");
    state->context_owner = { state->context, [](void*) { cuDevicePrimaryCtxRelease(0); } };
    ContextScope scope(state->context);
    state->reset();
}

Decoder::~Decoder() = default;

bool Decoder::decode(Packet& event, Image& output)
{
    auto& s = *state;
    ContextScope scope(s.context);
    event.needs_keyframe = false;
    if (event.discontinuity || (s.previous && event.sequence != *s.previous + 1))
    {
        s.reset();
        s.previous.reset();
    }
    s.previous = event.sequence;
    if (event.bytes.empty() || event.bytes.size() > 16 * 1024 * 1024)
    {
        throw DecodeError("Invalid encoded access unit size");
    }
    if (s.waiting_key && !event.keyframe)
    {
        event.needs_keyframe = true;
        return false;
    }
    s.waiting_key = false;
    const auto sequence = ++s.sequence;
    s.pending.emplace(sequence, State::Metadata{ event.capture_ns, event.sequence });
    if (s.pending.size() > 64)
    {
        throw DecodeError("NVDEC metadata queue exhausted");
    }
    CUVIDSOURCEDATAPACKET packet{};
    packet.payload = event.bytes.data();
    packet.payload_size = event.bytes.size();
    packet.flags = CUVID_PKT_TIMESTAMP | CUVID_PKT_ENDOFPICTURE;
    packet.timestamp = sequence;
    const auto result = s.api.cuvidParseVideoData(s.parser, &packet);
    if (s.callback_error)
    {
        std::rethrow_exception(s.callback_error);
    }
    check(result, "Parse NVDEC access unit");
    if (!s.ready)
    {
        return false;
    }
    output = std::move(*s.ready);
    s.ready.reset();
    s.ready_metadata.reset();
    return true;
}
} // namespace core::media_codec
