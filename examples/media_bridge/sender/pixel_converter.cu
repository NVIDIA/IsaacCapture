// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "pixel_converter.hpp"

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace
{
void check(cudaError_t result)
{
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("Camera pixel conversion: ") + cudaGetErrorString(result));
}
__device__ unsigned char bounded(int value)
{
    return static_cast<unsigned char>(max(0, min(255, value)));
}
// BT.601 limited-range YUV; average chroma over each 2x2 block before 4:2:0 subsampling.
__global__ void to_nv12(
    const unsigned char* src, std::size_t pitch, unsigned char* dst, unsigned width, unsigned height, unsigned format)
{
    const unsigned x = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    const unsigned y = (blockIdx.y * blockDim.y + threadIdx.y) * 2;
    if (x >= width || y >= height)
        return;
    int rs = 0, gs = 0, bs = 0;
    for (unsigned dy = 0; dy < 2; ++dy)
        for (unsigned dx = 0; dx < 2; ++dx)
        {
            const auto* pixel = src + (y + dy) * pitch + (x + dx) * (format == PixelConverter::GRAY ? 1 : 4);
            const int r = format == PixelConverter::GRAY ? pixel[0] : pixel[format == PixelConverter::BGRA ? 2 : 0];
            const int g = format == PixelConverter::GRAY ? pixel[0] : pixel[1];
            const int b = format == PixelConverter::GRAY ? pixel[0] : pixel[format == PixelConverter::BGRA ? 0 : 2];
            dst[(y + dy) * width + x + dx] = bounded(((66 * r + 129 * g + 25 * b + 128) >> 8) + 16);
            rs += r;
            gs += g;
            bs += b;
        }
    const auto offset = std::size_t(width) * height + (y / 2) * width + x;
    dst[offset] = bounded(((-38 * rs - 74 * gs + 112 * bs + 512) >> 10) + 128);
    dst[offset + 1] = bounded(((112 * rs - 94 * gs - 18 * bs + 512) >> 10) + 128);
}
}
struct PixelConverter::Impl
{
    unsigned width, height;
    unsigned char* upload = nullptr;
    unsigned char* output = nullptr;
    cudaStream_t stream = nullptr;
    Impl(unsigned w, unsigned h) : width(w), height(h)
    {
    }
    ~Impl()
    {
        if (stream)
            cudaStreamSynchronize(stream);
        cudaFree(upload);
        cudaFree(output);
        if (stream)
            cudaStreamDestroy(stream);
    }
};
PixelConverter::PixelConverter(unsigned width, unsigned height) : impl(std::make_unique<Impl>(width, height))
{
    if (!width || !height || width % 2 || height % 2 || width > 8192 || height > 8192)
        throw std::invalid_argument("Pixel conversion requires positive even dimensions up to 8192");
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
                          std::size_t uv_pitch)
{
    const auto w = impl->width, h = impl->height;
    const std::size_t row = std::size_t(w) * (format == BGRA || format == RGBA ? 4 : 1);
    if (format < BGRA || format > GRAY || !source[0] || !y || !uv || pitches[0] < row || y_pitch < w || uv_pitch < w ||
        (format == NV12 && (!source[1] || pitches[1] < w)))
        throw std::invalid_argument("Invalid pixel conversion planes or format");
    check(cudaSetDevice(0));
    try
    {
        if (format == NV12)
        {
            const auto kind = device ? cudaMemcpyDeviceToHost : cudaMemcpyHostToHost;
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
                pixels, pitch, impl->output, w, h, format);
            check(cudaGetLastError());
            check(cudaMemcpy2DAsync(y, y_pitch, impl->output, w, w, h, cudaMemcpyDeviceToHost, impl->stream));
            check(cudaMemcpy2DAsync(
                uv, uv_pitch, impl->output + std::size_t(w) * h, w, w, h / 2, cudaMemcpyDeviceToHost, impl->stream));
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
