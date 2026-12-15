// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "pixel_converter.hpp"

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace core::media_codec
{
namespace
{

void check(cudaError_t result)
{
    if (result != cudaSuccess)
    {
        throw std::runtime_error(std::string("Camera pixel conversion: ") + cudaGetErrorString(result));
    }
}

__device__ unsigned char bounded(int value)
{
    return static_cast<unsigned char>(max(0, min(255, value)));
}

// Average chroma over each 2x2 block before 4:2:0 subsampling.
__global__ void to_nv12(const unsigned char* src,
                        std::size_t pitch,
                        unsigned char* dst,
                        unsigned width,
                        unsigned height,
                        unsigned format,
                        bool full_range,
                        bool bt709)
{
    const unsigned x = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    const unsigned y = (blockIdx.y * blockDim.y + threadIdx.y) * 2;
    if (x >= width || y >= height)
    {
        return;
    }

    int rs = 0;
    int gs = 0;
    int bs = 0;
    for (unsigned dy = 0; dy < 2; ++dy)
    {
        for (unsigned dx = 0; dx < 2; ++dx)
        {
            const auto* pixel = src + (y + dy) * pitch + (x + dx) * (format == PixelConverter::GRAY ? 1 : 4);
            const int r = format == PixelConverter::GRAY ? pixel[0] : pixel[format == PixelConverter::BGRA ? 2 : 0];
            const int g = format == PixelConverter::GRAY ? pixel[0] : pixel[1];
            const int b = format == PixelConverter::GRAY ? pixel[0] : pixel[format == PixelConverter::BGRA ? 0 : 2];
            const float kr = bt709 ? .2126f : .299f, kb = bt709 ? .0722f : .114f;
            const float luma = kr * r + (1.f - kr - kb) * g + kb * b;
            dst[(y + dy) * width + x + dx] = bounded(__float2int_rn(full_range ? luma : 16.f + luma * (219.f / 255.f)));
            rs += r;
            gs += g;
            bs += b;
        }
    }

    const auto offset = std::size_t(width) * height + (y / 2) * width + x;
    const float kr = bt709 ? .2126f : .299f, kb = bt709 ? .0722f : .114f;
    const float luma = (kr * rs + (1.f - kr - kb) * gs + kb * bs) / 4.f;
    const float scale = full_range ? 1.f : 224.f / 255.f;
    dst[offset] = bounded(__float2int_rn(128.f + scale * (bs / 4.f - luma) / (2.f * (1.f - kb))));
    dst[offset + 1] = bounded(__float2int_rn(128.f + scale * (rs / 4.f - luma) / (2.f * (1.f - kr))));
}

}

struct PixelConverter::Impl
{
    unsigned width, height;
    bool full_range;
    bool bt709;
    unsigned char* upload = nullptr;
    unsigned char* output = nullptr;
    cudaStream_t stream = nullptr;

    Impl(unsigned w, unsigned h, bool full, bool matrix709) : width(w), height(h), full_range(full), bt709(matrix709)
    {
    }

    ~Impl()
    {
        if (stream)
        {
            cudaStreamSynchronize(stream);
        }
        cudaFree(upload);
        cudaFree(output);
        if (stream)
        {
            cudaStreamDestroy(stream);
        }
    }
};

PixelConverter::PixelConverter(unsigned width, unsigned height, bool full_range, bool bt709)
    : impl(std::make_unique<Impl>(width, height, full_range, bt709))
{
    if (!width || !height || width % 2 || height % 2 || width > 8192 || height > 8192)
    {
        throw std::invalid_argument("Pixel conversion requires positive even dimensions up to 8192");
    }

    check(cudaSetDevice(0));
    check(cudaStreamCreateWithFlags(&impl->stream, cudaStreamNonBlocking));
    check(cudaMalloc(&impl->upload, std::size_t(width) * height * 4));
    check(cudaMalloc(&impl->output, std::size_t(width) * height * 3 / 2));
}

PixelConverter::~PixelConverter() = default;

void PixelConverter::copy(const void* const source[2],
                          const std::size_t pitches[2],
                          unsigned format,
                          bool device,
                          void* y,
                          std::size_t y_pitch,
                          void* uv,
                          std::size_t uv_pitch,
                          bool destination_device)
{
    const auto w = impl->width, h = impl->height;
    const std::size_t row = std::size_t(w) * (format == BGRA || format == RGBA ? 4 : 1);
    if (format < BGRA || format > GRAY || !source[0] || !y || !uv || pitches[0] < row || y_pitch < w || uv_pitch < w ||
        (format == NV12 && (!source[1] || pitches[1] < w)))
    {
        throw std::invalid_argument("Invalid pixel conversion planes or format");
    }

    check(cudaSetDevice(0));
    try
    {
        if (format == NV12)
        {
            const auto kind = destination_device ? (device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice) :
                                                   (device ? cudaMemcpyDeviceToHost : cudaMemcpyHostToHost);
            check(cudaMemcpy2DAsync(y, y_pitch, source[0], pitches[0], w, h, kind, impl->stream));
            check(cudaMemcpy2DAsync(uv, uv_pitch, source[1], pitches[1], w, h / 2, kind, impl->stream));
        }
        else
        {
            const auto* pixels = static_cast<const unsigned char*>(source[0]);
            auto pitch = pitches[0];
            if (!device)
            {
                check(cudaMemcpy2DAsync(impl->upload, row, pixels, pitch, row, h, cudaMemcpyHostToDevice, impl->stream));
                pixels = impl->upload;
                pitch = row;
            }
            to_nv12<<<dim3((w / 2 + 15) / 16, (h / 2 + 15) / 16), dim3(16, 16), 0, impl->stream>>>(
                pixels, pitch, impl->output, w, h, format, impl->full_range, impl->bt709);
            check(cudaGetLastError());
            check(cudaMemcpy2DAsync(y, y_pitch, impl->output, w, w, h,
                                    destination_device ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost, impl->stream));
            check(cudaMemcpy2DAsync(uv, uv_pitch, impl->output + std::size_t(w) * h, w, w, h / 2,
                                    destination_device ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost, impl->stream));
        }
        check(cudaStreamSynchronize(impl->stream));
    }
    catch (...)
    {
        // Finish queued source reads even on failure before the caller releases its lease.
        cudaStreamSynchronize(impl->stream);
        throw;
    }
}

}
