// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "xr_display.hpp"

#include <viz/layers/quad_layer.hpp>
#include <viz/session/viz_session.hpp>

#include <array>
#include <chrono>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace
{
void check_cuda(cudaError_t result)
{
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("XR image upload: ") + cudaGetErrorString(result));
}

struct UploadBuffer
{
    void* data = nullptr;
    ~UploadBuffer()
    {
        if (data)
            cudaFree(data);
    }
};
}

struct XrDisplay::Impl
{
    // Destroy upload buffers before the session tears down its graphics context.
    std::unique_ptr<viz::VizSession> session;
    std::array<UploadBuffer, 2> buffers;
    viz::QuadLayer* layer = nullptr;
    uint32_t width = 0, height = 0;

    Impl()
    {
        viz::VizSession::Config config;
        config.mode = viz::DisplayMode::kXr;
        config.app_name = "Isaac Capture Media Bridge";
        session = viz::VizSession::create(config);
        check_cuda(cudaSetDevice(session->get_cuda_device_id()));
    }

    void upload(const isaaccapture::media_transport::DecodedFrame& left,
                const isaaccapture::media_transport::DecodedFrame& right)
    {
        if (left.width <= 0 || left.height <= 0 || left.width > 8192 || left.height > 8192 ||
            left.width != right.width || left.height != right.height)
            throw std::runtime_error("XR stereo requires equal nonzero eye dimensions");
        const size_t bytes = static_cast<size_t>(left.width) * left.height * 4;
        if (!left.pixels || !right.pixels || left.byte_size < bytes || right.byte_size < bytes)
            throw std::runtime_error("XR stereo received an incomplete RGBA image");
        if (layer && (width != static_cast<uint32_t>(left.width) || height != static_cast<uint32_t>(left.height)))
            throw std::runtime_error("XR stream dimensions changed; restart the receiver");
        if (!layer)
        {
            width = left.width;
            height = left.height;
            for (auto& buffer : buffers)
                check_cuda(cudaMalloc(&buffer.data, static_cast<size_t>(width) * height * 4));
            viz::QuadLayer::Config config;
            config.name = "Stereo camera";
            config.resolution = { width, height };
            config.stereo = true;
            config.generate_mipmaps = false;
            viz::QuadLayer::Config::Placement placement;
            placement.pose.position = { 0.0f, 0.0f, -2.0f };
            placement.size_meters = { 2.0f, 2.0f * height / width };
            config.placement = placement;
            layer = session->add_layer<viz::QuadLayer>(*session->get_vk_context(), session->get_render_pass(), config);
        }
        // The stock SDK supplies host RGBA. Synchronous uploads keep its frame owners
        // alive until CUDA has finished reading; the layer submits both eyes atomically.
        check_cuda(cudaMemcpy(buffers[0].data, left.pixels.get(), bytes, cudaMemcpyHostToDevice));
        check_cuda(cudaMemcpy(buffers[1].data, right.pixels.get(), bytes, cudaMemcpyHostToDevice));
        viz::VizBuffer l{
            buffers[0].data,          width, height, viz::PixelFormat::kRGBA8, static_cast<size_t>(width) * 4,
            viz::MemorySpace::kDevice
        };
        viz::VizBuffer r = l;
        r.data = buffers[1].data;
        layer->submit(l, r);
    }
};

XrDisplay::XrDisplay() : impl_(std::make_unique<Impl>())
{
}
XrDisplay::~XrDisplay() = default;
void XrDisplay::upload(const isaaccapture::media_transport::DecodedFrame& left,
                       const isaaccapture::media_transport::DecodedFrame& right)
{
    impl_->upload(left, right);
}
std::uint64_t XrDisplay::present()
{
    const auto info = impl_->session->begin_frame();
    const auto submit =
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    impl_->session->end_frame();
    return info.should_render ? static_cast<std::uint64_t>(submit) : 0;
}
bool XrDisplay::closed() const
{
    const auto state = impl_->session->get_state();
    return state == viz::SessionState::kStopping || state == viz::SessionState::kLost || impl_->session->should_close();
}
