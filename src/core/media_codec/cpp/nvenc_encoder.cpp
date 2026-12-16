// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "nvenc_encoder.hpp"

#include "pixel_converter.hpp"

#include <algorithm>
#include <cuda.h>
#include <dlfcn.h>
#include <nvEncodeAPI.h>
#include <stdexcept>
#include <string>

namespace core::media_codec
{
namespace
{
void check(NVENCSTATUS result, const char* operation)
{
    if (result != NV_ENC_SUCCESS)
    {
        throw std::runtime_error(std::string("NVENC: ") + operation + " failed: " + std::to_string(result));
    }
}

void check_cuda(CUresult result, const char* operation)
{
    if (result != CUDA_SUCCESS)
    {
        const char* detail = nullptr;
        cuGetErrorString(result, &detail);
        throw std::runtime_error(std::string("NVENC: ") + operation + ": " + (detail ? detail : "CUDA error"));
    }
}

class ContextScope
{
public:
    explicit ContextScope(CUcontext context)
    {
        check_cuda(cuCtxPushCurrent(context), "set context");
    }

    ~ContextScope()
    {
        CUcontext previous = nullptr;
        cuCtxPopCurrent(&previous);
    }
};
}

struct NvencEncoder::State
{
    std::uint32_t width, height, fps;
    EncoderOptions options;
    void* library = nullptr;
    CUcontext context = nullptr;
    CUdevice device = 0;
    NV_ENCODE_API_FUNCTION_LIST api{};
    void* encoder = nullptr;
    CUdeviceptr pixels = 0;
    std::size_t pitch = 0;
    NV_ENC_REGISTERED_PTR registered = nullptr;
    NV_ENC_OUTPUT_PTR bitstream = nullptr;
    NV_ENC_CONFIG config{};
    NV_ENC_INITIALIZE_PARAMS init{};
    std::unique_ptr<PixelConverter> converter;
    bool prepared = false;
    bool last_keyframe = false;

    State(std::uint32_t w, std::uint32_t h, std::uint32_t rate, std::uint32_t bps, EncoderOptions opts)
        : width(w), height(h), fps(rate), options(opts)
    {
        try
        {
            check_cuda(cuInit(0), "initialize CUDA");
            check_cuda(cuDeviceGet(&device, 0), "select CUDA device");
            check_cuda(cuDevicePrimaryCtxRetain(&context, device), "retain CUDA context");
            ContextScope scope(context);
            library = dlopen("libnvidia-encode.so.1", RTLD_NOW | RTLD_LOCAL);
            if (!library)
            {
                throw std::runtime_error("NVENC: NVIDIA driver libnvidia-encode.so.1 is unavailable");
            }
            const auto create =
                reinterpret_cast<decltype(&NvEncodeAPICreateInstance)>(dlsym(library, "NvEncodeAPICreateInstance"));
            if (!create)
            {
                throw std::runtime_error("NVENC: NvEncodeAPICreateInstance is unavailable");
            }
            api.version = NV_ENCODE_API_FUNCTION_LIST_VER;
            check(create(&api), "load API");
            NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS open{};
            open.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
            open.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
            open.device = context;
            open.apiVersion = NVENCAPI_VERSION;
            check(api.nvEncOpenEncodeSessionEx(&open, &encoder), "open session");
            configure(bps);
            check_cuda(cuMemAllocPitch(&pixels, &pitch, width, std::size_t(height) * 3 / 2, 16), "allocate NV12");
            NV_ENC_REGISTER_RESOURCE resource{};
            resource.version = NV_ENC_REGISTER_RESOURCE_VER;
            resource.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
            resource.width = width;
            resource.height = height;
            resource.pitch = static_cast<std::uint32_t>(pitch);
            resource.resourceToRegister = reinterpret_cast<void*>(pixels);
            resource.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
            resource.bufferUsage = NV_ENC_INPUT_IMAGE;
            check(api.nvEncRegisterResource(encoder, &resource), "register CUDA input");
            registered = resource.registeredResource;
            NV_ENC_CREATE_BITSTREAM_BUFFER output{};
            output.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
            check(api.nvEncCreateBitstreamBuffer(encoder, &output), "create bitstream");
            bitstream = output.bitstreamBuffer;
            converter = std::make_unique<PixelConverter>(width, height, (options.color_range == camera::ColorRange::FULL),
                                                         (options.color_matrix == camera::ColorMatrix::BT709));
        }
        catch (...)
        {
            shutdown();
            throw;
        }
    }

    ~State()
    {
        shutdown();
    }

    void shutdown() noexcept
    {
        const bool pushed = context && cuCtxPushCurrent(context) == CUDA_SUCCESS;
        converter.reset();
        if (encoder)
        {
            if (registered)
            {
                api.nvEncUnregisterResource(encoder, registered);
            }
            if (bitstream)
            {
                api.nvEncDestroyBitstreamBuffer(encoder, bitstream);
            }
            api.nvEncDestroyEncoder(encoder);
            encoder = nullptr;
        }
        if (pixels)
        {
            cuMemFree(pixels);
            pixels = 0;
        }
        if (pushed)
        {
            CUcontext previous = nullptr;
            cuCtxPopCurrent(&previous);
        }
        if (context)
        {
            cuDevicePrimaryCtxRelease(device);
            context = nullptr;
        }
        if (library)
        {
            dlclose(library);
            library = nullptr;
        }
    }

    void apply_rate(std::uint32_t bitrate)
    {
        config.rcParams.averageBitRate = bitrate;
        config.rcParams.maxBitRate = bitrate;
        config.rcParams.vbvBufferSize = std::max(1u, bitrate / fps);
        config.rcParams.vbvInitialDelay = config.rcParams.vbvBufferSize;
    }

    void configure(std::uint32_t bitrate)
    {
        const auto codec = options.codec == Codec::HEVC ? NV_ENC_CODEC_HEVC_GUID : NV_ENC_CODEC_H264_GUID;
        const auto preset = NV_ENC_PRESET_P1_GUID;
        const auto tuning = NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY;
        NV_ENC_PRESET_CONFIG defaults{};
        defaults.version = NV_ENC_PRESET_CONFIG_VER;
        defaults.presetCfg.version = NV_ENC_CONFIG_VER;
        check(api.nvEncGetEncodePresetConfigEx(encoder, codec, preset, tuning, &defaults), "query codec/preset");
        config = defaults.presetCfg;
        config.version = NV_ENC_CONFIG_VER;
        config.gopLength = options.idr_frames ? options.idr_frames : fps;
        config.frameIntervalP = 1;
        config.rcParams.rateControlMode = NV_ENC_PARAMS_RC_CBR;
        config.rcParams.enableLookahead = 0;
        config.rcParams.lookaheadDepth = 0;
        config.rcParams.zeroReorderDelay = 1;
        apply_rate(bitrate);
        if (options.codec == Codec::HEVC)
        {
            config.profileGUID = NV_ENC_HEVC_PROFILE_MAIN_GUID;
            auto& hevc = config.encodeCodecConfig.hevcConfig;
            hevc.idrPeriod = config.gopLength;
            hevc.repeatSPSPPS = 1;
            hevc.chromaFormatIDC = 1;
            hevc.inputBitDepth = hevc.outputBitDepth = NV_ENC_BIT_DEPTH_8;
        }
        else
        {
            config.profileGUID = NV_ENC_H264_PROFILE_BASELINE_GUID;
            auto& h264 = config.encodeCodecConfig.h264Config;
            h264.idrPeriod = config.gopLength;
            h264.repeatSPSPPS = 1;
            h264.chromaFormatIDC = 1;
            h264.inputBitDepth = h264.outputBitDepth = NV_ENC_BIT_DEPTH_8;
        }
        auto& vui = options.codec == Codec::HEVC ? config.encodeCodecConfig.hevcConfig.hevcVUIParameters :
                                                   config.encodeCodecConfig.h264Config.h264VUIParameters;
        vui.videoSignalTypePresentFlag = 1;
        vui.videoFormat = NV_ENC_VUI_VIDEO_FORMAT_UNSPECIFIED;
        vui.videoFullRangeFlag = (options.color_range == camera::ColorRange::FULL);
        vui.colourDescriptionPresentFlag = 1;
        vui.colourPrimaries = static_cast<NV_ENC_VUI_COLOR_PRIMARIES>(2);
        vui.transferCharacteristics = static_cast<NV_ENC_VUI_TRANSFER_CHARACTERISTIC>(2);
        vui.colourMatrix =
            static_cast<NV_ENC_VUI_MATRIX_COEFFS>((options.color_matrix == camera::ColorMatrix::BT709) ? 1 : 6);
        init.version = NV_ENC_INITIALIZE_PARAMS_VER;
        init.encodeGUID = codec;
        init.presetGUID = preset;
        init.tuningInfo = tuning;
        init.encodeWidth = init.darWidth = init.maxEncodeWidth = width;
        init.encodeHeight = init.darHeight = init.maxEncodeHeight = height;
        init.frameRateNum = fps;
        init.frameRateDen = 1;
        init.enablePTD = 1;
        init.encodeConfig = &config;
        check(api.nvEncInitializeEncoder(encoder, &init), "initialize encoder");
    }
};

NvencEncoder::NvencEncoder(
    std::uint32_t width, std::uint32_t height, std::uint32_t fps, std::uint32_t bitrate, EncoderOptions options)
    : state(std::make_unique<State>(width, height, fps, bitrate, options))
{
}

NvencEncoder::~NvencEncoder() = default;

void NvencEncoder::prepare_input(const core::camera::ImageView& image)
{
    auto& s = *state;
    s.prepared = false;
    if (!image.stream || image.stream->width != s.width || image.stream->height != s.height)
    {
        throw std::invalid_argument("NVENC: camera dimensions do not match encoder");
    }
    using namespace core::camera;
    if (image.stream->memory == MemoryKind::DMABUF || (image.stream->on_gpu() && image.cuda_device_index != 0))
    {
        throw std::invalid_argument("NVENC: use host pixels or CUDA rows on device 0; Jetson DMA-BUF requires V4L2");
    }
    auto required = s.options;
    encoder_options_for_stream(*image.stream, required);
    unsigned format;
    switch (image.stream->pixel_format)
    {
    case PixelFormat::NV12:
        format = PixelConverter::NV12;
        break;
    case PixelFormat::GRAY8:
        format = PixelConverter::GRAY;
        break;
    case PixelFormat::BGRA8:
        format = PixelConverter::BGRA;
        break;
    case PixelFormat::RGBA8:
        format = PixelConverter::RGBA;
        break;
    default:
        throw std::invalid_argument("NVENC: unsupported camera pixel format");
    }
    const unsigned planes = format == PixelConverter::NV12 ? 2 : 1;
    if (image.stream->plane_count != planes)
    {
        throw std::invalid_argument("NVENC: invalid camera plane count");
    }
    const void* source[2]{};
    std::size_t pitches[2]{};
    for (unsigned p = 0; p < planes; ++p)
    {
        pitches[p] = image.stream->planes[p].stride_bytes;
        const auto size = plane_size_of(image.stream->pixel_format, s.width, s.height, p);
        if (pitches[p] < size.row_bytes)
        {
            throw std::invalid_argument("NVENC: invalid camera pitch");
        }
        if (image.stream->on_gpu())
        {
            source[p] = reinterpret_cast<const void*>(image.cuda_plane(p));
        }
        else
        {
            const auto bytes = image.plane(p);
            if (bytes.size() < (size.rows - 1) * pitches[p] + size.row_bytes)
            {
                throw std::invalid_argument("NVENC: invalid camera plane extent");
            }
            source[p] = bytes.data();
        }
    }
    ContextScope scope(s.context);
    // The registered NV12 surface is device memory. GPU inputs never pass through host pixels.
    s.converter->copy(source, pitches, format, image.stream->on_gpu(), reinterpret_cast<void*>(s.pixels), s.pitch,
                      reinterpret_cast<void*>(s.pixels + s.pitch * s.height), s.pitch, true);
    s.prepared = true;
}

EncodedAccessUnit NvencEncoder::encode(const camera::ImageView& image,
                                       std::uint64_t timestamp_us,
                                       bool force_keyframe,
                                       std::vector<std::uint8_t> storage)
{
    prepare_input(image);
    auto& s = *state;
    if (!s.prepared)
    {
        throw std::logic_error("NVENC: prepare_input must precede encode");
    }
    s.prepared = false;
    s.last_keyframe = false;
    ContextScope scope(s.context);
    NV_ENC_MAP_INPUT_RESOURCE map{};
    map.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
    map.registeredResource = s.registered;
    check(s.api.nvEncMapInputResource(s.encoder, &map), "map input");
    struct MapGuard
    {
        State& state;
        NV_ENC_INPUT_PTR input;
        ~MapGuard()
        {
            state.api.nvEncUnmapInputResource(state.encoder, input);
        }
    } mapped{ s, map.mappedResource };
    NV_ENC_PIC_PARAMS picture{};
    picture.version = NV_ENC_PIC_PARAMS_VER;
    picture.inputBuffer = map.mappedResource;
    picture.bufferFmt = map.mappedBufferFmt;
    picture.inputWidth = s.width;
    picture.inputHeight = s.height;
    picture.inputPitch = static_cast<std::uint32_t>(s.pitch);
    picture.outputBitstream = s.bitstream;
    picture.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
    picture.inputTimeStamp = timestamp_us;
    if (force_keyframe)
    {
        picture.encodePicFlags = NV_ENC_PIC_FLAG_FORCEIDR | NV_ENC_PIC_FLAG_OUTPUT_SPSPPS;
    }
    check(s.api.nvEncEncodePicture(s.encoder, &picture), "encode picture");
    NV_ENC_LOCK_BITSTREAM output{};
    output.version = NV_ENC_LOCK_BITSTREAM_VER;
    output.outputBitstream = s.bitstream;
    check(s.api.nvEncLockBitstream(s.encoder, &output), "lock bitstream");
    struct LockGuard
    {
        State& state;
        ~LockGuard()
        {
            state.api.nvEncUnlockBitstream(state.encoder, state.bitstream);
        }
    } locked{ s };
    if (!output.bitstreamBufferPtr || !output.bitstreamSizeInBytes)
    {
        throw std::runtime_error("NVENC: empty access unit");
    }
    s.last_keyframe = output.pictureType == NV_ENC_PIC_TYPE_IDR;
    const auto* bytes = static_cast<const std::uint8_t*>(output.bitstreamBufferPtr);
    storage.assign(bytes, bytes + output.bitstreamSizeInBytes);
    return { std::move(storage), s.last_keyframe };
}


void NvencEncoder::set_bitrate(std::uint32_t bitrate)
{
    if (!bitrate)
    {
        throw std::invalid_argument("NVENC: bitrate must be positive");
    }
    auto& s = *state;
    if (bitrate == s.config.rcParams.averageBitRate)
    {
        return;
    }
    ContextScope scope(s.context);
    const auto old = s.config.rcParams;
    s.apply_rate(bitrate);
    NV_ENC_RECONFIGURE_PARAMS update{};
    update.version = NV_ENC_RECONFIGURE_PARAMS_VER;
    update.reInitEncodeParams = s.init;
    const auto status = s.api.nvEncReconfigureEncoder(s.encoder, &update);
    if (status != NV_ENC_SUCCESS)
    {
        s.config.rcParams = old;
        check(status, "change bitrate");
    }
}
}
