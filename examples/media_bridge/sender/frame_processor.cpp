// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "frame_processor.hpp"

#include <gpu_ops/gpu_step.hpp>

#include <cudaEGL.h>
#include <cuda_runtime.h>
#include <map>
#include <nvbufsurface.h>
#include <stdexcept>

namespace
{
void check(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("GPU processing: ") + cudaGetErrorString(status));
}
void driver(CUresult status)
{
    if (status != CUDA_SUCCESS)
    {
        const char* message = nullptr;
        cuGetErrorString(status, &message);
        throw std::runtime_error(std::string("GPU surface import: ") + (message ? message : "unknown error"));
    }
}
struct SurfaceMap
{
    NvBufSurface* surface = nullptr;
    CUgraphicsResource resource = nullptr;
    CUeglFrame frame{};
    bool mapped = false;
    void open(NvBufSurface* value, unsigned width, unsigned height)
    {
        surface = value;
        if (!surface || surface->batchSize != 1 || !surface->surfaceList)
            throw std::runtime_error("GPU processing requires one NV12 surface");
        const auto& plane = surface->surfaceList[0];
        if (plane.width != width || plane.height != height ||
            (plane.colorFormat != NVBUF_COLOR_FORMAT_NV12 && plane.colorFormat != NVBUF_COLOR_FORMAT_NV12_ER) ||
            plane.planeParams.num_planes != 2)
            throw std::runtime_error("GPU processing surface does not match NV12 stream dimensions");
        if (!surface->surfaceList[0].mappedAddr.eglImage)
        {
            if (NvBufSurfaceMapEglImage(surface, 0) != 0)
                throw std::runtime_error("Cannot map processing surface to EGL");
            mapped = true;
        }
        driver(cuGraphicsEGLRegisterImage(
            &resource, surface->surfaceList[0].mappedAddr.eglImage, CU_GRAPHICS_MAP_RESOURCE_FLAGS_NONE));
        driver(cuGraphicsResourceGetMappedEglFrame(&frame, resource, 0, 0));
        if (frame.planeCount != 2 || frame.width != width || frame.height != height ||
            (frame.frameType == CU_EGL_FRAME_TYPE_PITCH && frame.pitch < width))
            throw std::runtime_error("GPU processing requires two NV12 planes");
    }
    ~SurfaceMap()
    {
        if (resource)
            cuGraphicsUnregisterResource(resource);
        if (mapped)
            NvBufSurfaceUnMapEglImage(surface, 0);
    }
};
}
struct FrameProcessor::Impl
{
    core::camera::StreamDescription source, output;
    camera_bridge::GpuPipeline pipeline;
    cudaStream_t stream = nullptr;
    NvBufSurface* destination = nullptr;
    std::unique_ptr<SurfaceMap> destination_map;
    // CameraReader retains imported slot FDs for its lifetime; rebuild with a new reader.
    std::map<int, std::unique_ptr<SurfaceMap>> sources;
    unsigned char* scratch = nullptr;
    ~Impl()
    {
        if (stream)
            cudaStreamSynchronize(stream);
        sources.clear();
        destination_map.reset();
        if (destination)
            NvBufSurfaceDestroy(destination);
        cudaFree(scratch);
        if (stream)
            cudaStreamDestroy(stream);
    }
};
FrameProcessor::FrameProcessor(const core::camera::StreamDescription& source,
                               const std::vector<std::string>& steps,
                               bool full_range)
    : impl(std::make_unique<Impl>())
{
    using namespace core::camera;
    if (source.pixel_format != PixelFormat::NV12 || !source.width || !source.height || source.width % 2 ||
        source.height % 2 || source.width > 8192 || source.height > 8192)
        throw std::invalid_argument("GPU steps currently require NV12 input with even dimensions up to 8192");
    check(cudaSetDevice(0));
    check(cudaFree(nullptr));
    impl->source = source;
    impl->output = source;
    impl->pipeline.set_full_range(full_range);
    for (const auto& spec : steps)
    {
        impl->pipeline.add(camera_bridge::make_gpu_step(spec));
    }
    const auto error = impl->pipeline.prepare({ source.width, source.height });
    if (!error.empty())
        throw std::runtime_error(source.id + ": " + error);
    const auto size = impl->pipeline.output_size();
    if (size.width > 8192 || size.height > 8192)
        throw std::invalid_argument("Processed dimensions exceed encoder limit 8192");
    NvBufSurfaceCreateParams params{};
    params.gpuId = 0;
    params.width = size.width;
    params.height = size.height;
    params.layout = NVBUF_LAYOUT_PITCH;
    params.colorFormat = full_range ? NVBUF_COLOR_FORMAT_NV12_ER : NVBUF_COLOR_FORMAT_NV12;
    params.memType = NVBUF_MEM_SURFACE_ARRAY;
    if (NvBufSurfaceCreate(&impl->destination, 1, &params) != 0)
        throw std::runtime_error("Cannot allocate GPU processing output");
    impl->destination_map = std::make_unique<SurfaceMap>();
    impl->destination_map->open(impl->destination, size.width, size.height);
    if (impl->destination_map->frame.frameType != CU_EGL_FRAME_TYPE_PITCH)
        throw std::runtime_error("Processing output must have CUDA row addresses");
    impl->output.width = size.width;
    impl->output.height = size.height;
    impl->output.memory = MemoryKind::DMABUF;
    impl->output.dmabuf_layout = DmabufLayout::ROWS;
    impl->output.intrinsics.reset(); // A pixel remap invalidates the source lens model.
    impl->output.slot_count = 1;
    impl->output.block_height_log2 = {};
    const auto& planes = impl->destination->surfaceList[0].planeParams;
    impl->output.slot_bytes = impl->destination->surfaceList[0].dataSize;
    for (unsigned p = 0; p < 2; ++p)
        impl->output.planes[p] = { planes.offset[p], planes.pitch[p] };
    check(cudaStreamCreateWithFlags(&impl->stream, cudaStreamNonBlocking));
    check(cudaMalloc(&impl->scratch, std::size_t(source.width) * source.height * 3 / 2));
}
FrameProcessor::~FrameProcessor() = default;
const core::camera::StreamDescription& FrameProcessor::description() const
{
    return impl->output;
}
core::camera::ImageView FrameProcessor::process(const core::camera::ImageView& image)
{
    using namespace core::camera;
    if (!image.stream || image.stream->width != impl->source.width || image.stream->height != impl->source.height ||
        image.stream->pixel_format != PixelFormat::NV12 || image.stream->memory != impl->source.memory)
        throw std::runtime_error("Camera processing input changed; restart sender");
    if (image.stream->on_gpu() && image.cuda_device_index != 0)
        throw std::runtime_error("GPU processing requires CUDA device 0");
    check(cudaSetDevice(0));
    try
    {
        const auto w = impl->source.width, h = impl->source.height;
        camera_bridge::Nv12Planes input{ impl->scratch, impl->scratch + std::size_t(w) * h, w, w };
        if (image.stream->memory == MemoryKind::DMABUF)
        {
            auto& map = impl->sources[image.dmabuf];
            if (!map)
            {
                auto candidate = std::make_unique<SurfaceMap>();
                NvBufSurface* surface = nullptr;
                if (image.dmabuf < 0 || NvBufSurfaceFromFd(image.dmabuf, reinterpret_cast<void**>(&surface)) != 0)
                    throw std::runtime_error("Cannot resolve source DMA-BUF");
                candidate->open(surface, w, h);
                map = std::move(candidate);
            }
            auto& frame = map->frame;
            if (frame.frameType == CU_EGL_FRAME_TYPE_PITCH)
                input = { static_cast<const uint8_t*>(frame.frame.pPitch[0]),
                          static_cast<const uint8_t*>(frame.frame.pPitch[1]), frame.pitch, frame.pitch };
            else
            {
                check(cudaMemcpy2DFromArrayAsync(impl->scratch, w, reinterpret_cast<cudaArray_t>(frame.frame.pArray[0]),
                                                 0, 0, w, h, cudaMemcpyDeviceToDevice, impl->stream));
                check(cudaMemcpy2DFromArrayAsync(impl->scratch + std::size_t(w) * h, w,
                                                 reinterpret_cast<cudaArray_t>(frame.frame.pArray[1]), 0, 0, w, h / 2,
                                                 cudaMemcpyDeviceToDevice, impl->stream));
            }
        }
        else if (image.stream->on_gpu())
        {
            if (image.stream->planes[0].stride_bytes < w || image.stream->planes[1].stride_bytes < w)
                throw std::runtime_error("Invalid CUDA processing source pitch");
            input = { reinterpret_cast<const uint8_t*>(image.cuda_plane(0)),
                      reinterpret_cast<const uint8_t*>(image.cuda_plane(1)), image.stream->planes[0].stride_bytes,
                      image.stream->planes[1].stride_bytes };
        }
        else
        {
            for (unsigned p = 0; p < 2; ++p)
            {
                const auto bytes = image.plane(p);
                const auto pitch = image.stream->planes[p].stride_bytes;
                const auto rows = p == 0 ? h : h / 2;
                if (pitch < w || bytes.size() < (rows - 1) * pitch + w)
                    throw std::runtime_error("Invalid processing source plane");
                check(cudaMemcpy2DAsync(impl->scratch + (p ? std::size_t(w) * h : 0), w, bytes.data(), pitch, w, rows,
                                        cudaMemcpyHostToDevice, impl->stream));
            }
        }
        auto& frame = impl->destination_map->frame;
        check(impl->pipeline.enqueue(input,
                                     { static_cast<uint8_t*>(frame.frame.pPitch[0]),
                                       static_cast<uint8_t*>(frame.frame.pPitch[1]), frame.pitch, frame.pitch },
                                     impl->stream));
        check(cudaStreamSynchronize(impl->stream));
        ImageView result{};
        result.stream = &impl->output;
        result.info = image.info;
        for (unsigned p = 0; p < 2; ++p)
            result.cuda_planes[p] = reinterpret_cast<CudaAddress>(frame.frame.pPitch[p]);
        result.dmabuf = static_cast<int>(impl->destination->surfaceList[0].bufferDesc);
        return result;
    }
    catch (...)
    {
        cudaStreamSynchronize(impl->stream);
        throw;
    }
}
