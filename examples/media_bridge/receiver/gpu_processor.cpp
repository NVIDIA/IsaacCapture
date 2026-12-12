// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "gpu_processor.hpp"

#include <gpu_ops/gpu_step.hpp>

#include <stdexcept>
#include <utility>

namespace mt = isaaccapture::media_transport;
namespace
{
void checked(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("Host GPU processing: ") + cudaGetErrorString(status));
}
// Pitched NV12 storage shared by the processor and downstream frame leases.
struct Buffer
{
    std::uint8_t* data = nullptr;
    std::size_t pitch = 0;
    ~Buffer()
    {
        if (data)
            cudaFree(data);
    }
};
}
// Rebuilt when the decoded dimensions or range change; old output leases remain valid.
struct GpuProcessor::State
{
    camera_bridge::GpuPipeline pipeline;
    camera_bridge::ImageSize input;
    bool full_range;
    cudaStream_t stream = nullptr;
    std::vector<std::shared_ptr<Buffer>> buffers;
    State(camera_bridge::ImageSize size, bool range, const std::vector<std::string>& steps)
        : input(size), full_range(range)
    {
        for (const auto& step : steps)
            pipeline.add(camera_bridge::make_gpu_step(step));
        pipeline.set_full_range(range);
        auto error = pipeline.prepare(size);
        if (!error.empty())
            throw std::invalid_argument("Host GPU processing: " + error);
        const auto output = pipeline.output_size();
        if (!output.width || !output.height || output.width > 8192 || output.height > 8192 || output.width % 2 ||
            output.height % 2)
            throw std::invalid_argument("Host GPU processing output must have even dimensions up to 8192");
        checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    ~State()
    {
        if (stream)
        {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
    }
};
GpuProcessor::GpuProcessor(std::vector<std::string> specs) : steps(std::move(specs))
{
    for (const auto& step : steps)
        (void)camera_bridge::make_gpu_step(step);
}
GpuProcessor::~GpuProcessor() = default;
mt::DecodedFrame GpuProcessor::process(const mt::DecodedFrame& frame)
{
    if (steps.empty())
        return frame;
    if (frame.memory != mt::DecodedFrame::Memory::CudaNv12 || frame.device != 0 || !frame.pixels || frame.width <= 0 ||
        frame.height <= 0 || frame.width > 8192 || frame.height > 8192 || frame.width % 2 || frame.height % 2 ||
        frame.pitch < static_cast<std::size_t>(frame.width) || frame.pitch > 32768 ||
        frame.byte_size < std::size_t(frame.pitch) * frame.height * 3 / 2)
        throw std::invalid_argument("Host GPU processing requires valid device-0 CUDA NV12 frames");
    checked(cudaSetDevice(0));
    const camera_bridge::ImageSize size{ static_cast<std::uint32_t>(frame.width),
                                         static_cast<std::uint32_t>(frame.height) };
    if (!state || !(state->input == size) || state->full_range != frame.full_range)
        state = std::make_unique<State>(size, frame.full_range, steps);
    const auto output = state->pipeline.output_size();
    std::shared_ptr<Buffer> buffer;
    // Only the pool owning this allocation means no consumer can still read it.
    for (const auto& candidate : state->buffers)
        if (candidate.use_count() == 1)
        {
            buffer = candidate;
            break;
        }
    if (!buffer)
    {
        // The synchronous viewer normally retains only the prior result plus this one.
        // Exhaustion is a lifetime/backpressure error, not permission to overwrite a lease.
        if (state->buffers.size() == 8)
            throw std::runtime_error("Host GPU processing output leases exhausted");
        buffer = std::make_shared<Buffer>();
        checked(cudaMallocPitch(
            reinterpret_cast<void**>(&buffer->data), &buffer->pitch, output.width, output.height * 3 / 2));
        state->buffers.push_back(buffer);
    }
    const auto* source = frame.pixels.get();
    const auto status = state->pipeline.enqueue(
        { source, source + std::size_t(frame.pitch) * frame.height, frame.pitch, frame.pitch },
        { buffer->data, buffer->data + buffer->pitch * output.height, buffer->pitch, buffer->pitch }, state->stream);
    // Even failed launches may follow successful queued reads of the source lease.
    const auto completed = cudaStreamSynchronize(state->stream);
    checked(status);
    checked(completed);
    auto result = frame;
    result.width = output.width;
    result.height = output.height;
    result.pitch = buffer->pitch;
    result.byte_size = buffer->pitch * output.height * 3 / 2;
    result.pixels = std::shared_ptr<const std::uint8_t>(buffer, buffer->data);
    return result;
}
