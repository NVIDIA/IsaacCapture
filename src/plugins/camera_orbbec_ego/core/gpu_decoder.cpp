// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/camera_orbbec_ego/gpu_decoder.hpp"

#include <camera/cuda_pool.hpp>
#include <log_bridge/logger.hpp>

#include <cuda_runtime_api.h>
#include <nppi_color_conversion.h>
#include <nvjpeg.h>
#include <stdexcept>
#include <string>

namespace plugins::camera_orbbec_ego::detail
{
namespace
{
void check(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

void check(nvjpegStatus_t status)
{
    if (status != NVJPEG_STATUS_SUCCESS)
        throw std::runtime_error("nvJPEG error " + std::to_string(status));
}

int device_index(const core::camera::CudaDeviceUuid& uuid)
{
    for (std::uint32_t i = 0; i < core::camera::cuda_device_count(); ++i)
        if (core::camera::cuda_device_uuid(i) == uuid)
            return static_cast<int>(i);
    throw std::runtime_error("EGO CUDA device is no longer visible");
}
} // namespace

struct GpuDecoder::Impl
{
    cudaStream_t stream{};
    cudaEvent_t ready{};
    nvjpegHandle_t handle{};
    nvjpegJpegDecoder_t decoder{};
    nvjpegJpegState_t state{};
    nvjpegDecodeParams_t params{};
    nvjpegJpegStream_t bitstream{};
    nvjpegBufferPinned_t pinned{};
    nvjpegBufferDevice_t workspace{};
    NppStreamContext context{};
    nvjpegImage_t yuv{};
    NppiSize size{};

    Impl() = default;
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    ~Impl()
    {
        if (state)
            nvjpegJpegStateDestroy(state);
        if (workspace)
            nvjpegBufferDeviceDestroy(workspace);
        if (pinned)
            nvjpegBufferPinnedDestroy(pinned);
        if (bitstream)
            nvjpegJpegStreamDestroy(bitstream);
        if (params)
            nvjpegDecodeParamsDestroy(params);
        if (decoder)
            nvjpegDecoderDestroy(decoder);
        if (handle)
            nvjpegDestroy(handle);
        if (yuv.channel[0])
            cudaFree(yuv.channel[0]);
        if (ready)
            cudaEventDestroy(ready);
        if (stream)
            cudaStreamDestroy(stream);
    }

    void init(const core::camera::StreamDescription& image)
    {
        const int device = device_index(image.cuda_device);
        check(cudaSetDevice(device));
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&ready, cudaEventBlockingSync | cudaEventDisableTiming));

        check(nvjpegCreateSimple(&handle));
        check(nvjpegDecoderCreate(handle, NVJPEG_BACKEND_GPU_HYBRID, &decoder));
        check(nvjpegDecoderStateCreate(handle, decoder, &state));
        check(nvjpegDecodeParamsCreate(handle, &params));
        check(nvjpegDecodeParamsSetOutputFormat(params, NVJPEG_OUTPUT_YUV));
        check(nvjpegJpegStreamCreate(handle, &bitstream));
        check(nvjpegBufferPinnedCreate(handle, nullptr, &pinned));
        check(nvjpegBufferDeviceCreate(handle, nullptr, &workspace));
        check(nvjpegStateAttachPinnedBuffer(state, pinned));
        check(nvjpegStateAttachDeviceBuffer(state, workspace));

        // EGO JPEGs use 4:2:2. nvJPEG's direct NV12 output requires 4:2:0 input.
        size = { static_cast<int>(image.width), static_cast<int>(image.height) };
        const auto pixels = static_cast<std::size_t>(image.width) * image.height;
        check(cudaMalloc(reinterpret_cast<void**>(&yuv.channel[0]), 2 * pixels));
        yuv.channel[1] = yuv.channel[0] + pixels;
        yuv.channel[2] = yuv.channel[1] + pixels / 2;
        yuv.pitch[0] = image.width;
        yuv.pitch[1] = yuv.pitch[2] = image.width / 2;

        cudaDeviceProp properties{};
        check(cudaGetDeviceProperties(&properties, device));
        context.hStream = stream;
        context.nCudaDeviceId = device;
        context.nMultiProcessorCount = properties.multiProcessorCount;
        context.nMaxThreadsPerMultiProcessor = properties.maxThreadsPerMultiProcessor;
        context.nMaxThreadsPerBlock = properties.maxThreadsPerBlock;
        context.nSharedMemPerBlock = properties.sharedMemPerBlock;
        context.nCudaDevAttrComputeCapabilityMajor = properties.major;
        context.nCudaDevAttrComputeCapabilityMinor = properties.minor;
        check(cudaStreamGetFlags(stream, &context.nStreamFlags));
    }

    bool decode(std::span<const std::uint8_t> jpeg, unsigned char* destination)
    {
        const auto status = nvjpegJpegStreamParse(handle, jpeg.data(), jpeg.size(), 0, 0, bitstream);
        if (status == NVJPEG_STATUS_JPEG_NOT_SUPPORTED)
            return false;
        check(status);
        unsigned int width = 0, height = 0;
        check(nvjpegJpegStreamGetFrameDimensions(bitstream, &width, &height));
        if (width != static_cast<unsigned>(size.width) || height != static_cast<unsigned>(size.height))
            throw std::runtime_error("EGO JPEG dimensions do not match the selected profile");
        nvjpegChromaSubsampling_t sampling{};
        check(nvjpegJpegStreamGetChromaSubsampling(bitstream, &sampling));
        if (sampling != NVJPEG_CSS_422)
            return false;
        int unsupported = 1;
        check(nvjpegDecoderJpegSupported(decoder, bitstream, params, &unsupported));
        if (unsupported)
            return false;

        try
        {
            check(nvjpegDecodeJpeg(handle, decoder, state, bitstream, &yuv, params, stream));
            int pitches[] = { size.width, size.width / 2, size.width / 2 };
            const auto converted =
                nppiYCbCr422ToYCbCr420_8u_P3P2R_Ctx(yuv.channel, pitches, destination, size.width,
                                                    destination + size.width * size.height, size.width, size, context);
            if (converted != NPP_SUCCESS)
                throw std::runtime_error("EGO NV12 conversion failed with NPP status " + std::to_string(converted));
            check(cudaEventRecord(ready, stream));
            check(cudaEventSynchronize(ready));
        }
        catch (...)
        {
            // The host may reuse an abandoned slot as soon as this call returns.
            cudaStreamSynchronize(stream);
            throw;
        }
        return true;
    }
};

GpuDecoder::GpuDecoder(const core::camera::StreamDescription& stream)
{
    try
    {
        m_impl = std::make_unique<Impl>();
        m_impl->init(stream);
        isaaccapture::Logger::get("isaaccapture.camera.OrbbecEgo")
            ->info("stream '{}': initialized nvJPEG GPU hybrid decoder and NPP NV12 conversion", stream.id);
    }
    catch (const std::runtime_error& error)
    {
        m_impl.reset();
        isaaccapture::Logger::get("isaaccapture.camera.OrbbecEgo")
            ->warn("stream '{}': using SDK decode and upload because GPU decoder setup failed: {}", stream.id,
                   error.what());
    }
}

GpuDecoder::~GpuDecoder() = default;

bool GpuDecoder::decode(std::span<const std::uint8_t> jpeg, core::camera::CudaAddress destination)
{
    return m_impl && m_impl->decode(jpeg, reinterpret_cast<unsigned char*>(destination));
}
} // namespace plugins::camera_orbbec_ego::detail
