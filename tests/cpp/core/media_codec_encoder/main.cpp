// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <camera/camera_reader.hpp>
#include <media_codec/decoder.hpp>
#include <media_codec/encoder.hpp>

#include <cmath>
#include <cuda_runtime_api.h>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{
namespace mc = core::media_codec;
namespace camera = core::camera;

void require(bool condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

void cuda_check(cudaError_t result)
{
    if (result != cudaSuccess)
    {
        throw std::runtime_error(cudaGetErrorString(result));
    }
}

struct DeviceBuffer
{
    unsigned char* data = nullptr;
    explicit DeviceBuffer(std::size_t size)
    {
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&data), size));
    }
    ~DeviceBuffer()
    {
        cudaFree(data);
    }
};

void roundtrip(mc::Codec codec, camera::PixelFormat format, bool gpu, bool full_range)
{
    constexpr unsigned width = 320, height = 240;
    const bool nv12 = format == camera::PixelFormat::NV12;
    const unsigned components = format == camera::PixelFormat::RGBA8 ? 4 : 1;
    const std::size_t pitch = width * components + 64;
    camera::StreamDescription stream;
    stream.width = width;
    stream.height = height;
    stream.pixel_format = format;
    stream.memory = gpu ? camera::MemoryKind::CUDA : camera::MemoryKind::HOST;
    stream.plane_count = nv12 ? 2 : 1;
    stream.planes[0] = { 0, static_cast<std::uint32_t>(pitch) };
    if (nv12)
    {
        stream.planes[1] = { static_cast<std::uint32_t>(pitch * height), static_cast<std::uint32_t>(pitch) };
    }
    stream.slot_bytes = pitch * height * (nv12 ? 3 : 2) / 2;
    stream.color_range = full_range ? camera::ColorRange::FULL : camera::ColorRange::LIMITED;
    stream.color_matrix = camera::ColorMatrix::BT709;
    std::vector<std::byte> host(stream.slot_bytes, std::byte{ 128 });
    for (unsigned y = 0; y < height; ++y)
    {
        for (unsigned x = 0; x < width; ++x)
        {
            const unsigned luma = x < width / 2 ? 64 : 192;
            for (unsigned c = 0; c < components; ++c)
            {
                host[y * pitch + x * components + c] = std::byte(c == 3 ? 255 : luma);
            }
        }
    }
    DeviceBuffer device(host.size());
    if (gpu)
    {
        cuda_check(cudaMemcpy(device.data, host.data(), host.size(), cudaMemcpyHostToDevice));
    }
    camera::ImageView view;
    view.stream = &stream;
    if (gpu)
    {
        view.cuda_planes[0] = reinterpret_cast<camera::CudaAddress>(device.data);
        if (nv12)
        {
            view.cuda_planes[1] = reinterpret_cast<camera::CudaAddress>(device.data + pitch * height);
        }
    }
    else
    {
        view.data = host;
    }
    mc::EncoderOptions options;
    options.codec = codec;
    options.color_range = stream.color_range;
    options.color_matrix = camera::ColorMatrix::BT709;
    options.idr_frames = 30;
    auto encoder = mc::make_encoder(width, height, 30, 2000000, false, options);
    mc::Decoder decoder(codec);
    bool rejected = false;
    try
    {
        encoder->encode(0, false);
    }
    catch (const std::logic_error&)
    {
        rejected = true;
    }
    require(rejected, "Encoding without prepared input must fail");
    // Backends may close the device after an encode failure to cancel borrowed input reads.
    encoder = mc::make_encoder(width, height, 30, 2000000, false, options);
    std::vector<std::uint8_t> bytes;
    bytes.reserve(1024 * 1024);
    const auto* storage = bytes.data();
    for (unsigned i = 0; i < 60; ++i)
    {
        if (i == 10)
        {
            encoder->set_bitrate(1000000);
        }
        encoder->prepare_input(view);
        if (i == 0 && gpu)
        {
            // prepare_input owns a completed device copy; a released camera slot may be overwritten.
            cuda_check(cudaMemset(device.data, 0, host.size()));
        }
        bytes = encoder->encode(i * 33333, i == 0 || i == 17, std::move(bytes));
        require(bytes.data() == storage, "Encoder discarded reusable output storage");
        if (i == 0 && gpu)
        {
            cuda_check(cudaMemcpy(device.data, host.data(), host.size(), cudaMemcpyHostToDevice));
        }
        require(!bytes.empty(), "Empty encoded frame");
        const bool key = encoder->keyframe(bytes);
        if (i == 0 || i == 17)
        {
            require(key, "Requested IDR was not produced");
        }
        mc::Packet packet{ bytes, 1234000 + i, i, key };
        mc::Image image;
        std::shared_ptr<std::uint8_t> output;
        auto acquire = [&](const mc::Image& decoded) -> mc::Decoder::Destination
        {
            image = decoded;
            void* pointer = nullptr;
            cuda_check(cudaMalloc(&pointer, decoded.stream.slot_bytes));
            output = { static_cast<std::uint8_t*>(pointer), [](std::uint8_t* p) { cudaFree(p); } };
            return { reinterpret_cast<camera::CudaAddress>(pointer), decoded.stream.slot_bytes };
        };
        require(decoder.decode(packet, acquire), "NVENC output did not decode synchronously");
        require(image.stream.width == width && image.stream.height == height, "Image dimensions changed");
        require(image.capture_ns == packet.capture_ns && image.sequence == i, "Metadata was reordered");
        require(image.stream.color_range == stream.color_range && image.stream.color_matrix == stream.color_matrix,
                "Colour signalling did not survive encoding");
        for (const unsigned x : { width / 4, width * 3 / 4 })
        {
            unsigned char luma = 0;
            const auto offset =
                image.stream.planes[0].offset_bytes + image.stream.planes[0].stride_bytes * (height / 2) + x;
            cuda_check(cudaMemcpy(&luma, output.get() + offset, 1, cudaMemcpyDeviceToHost));
            const double value = x < width / 2 ? 64 : 192;
            const double expected = nv12 || full_range ? value : 16 + value * 219 / 255;
            require(std::abs(luma - expected) < 8, "Decoded pixels differ from input/conversion");
        }
    }
    encoder->prepare_input(view);
    auto invalid = view;
    invalid.stream = nullptr;
    rejected = false;
    try
    {
        encoder->prepare_input(invalid);
    }
    catch (const std::exception&)
    {
        rejected = true;
    }
    require(rejected, "Invalid camera view was accepted");
    rejected = false;
    try
    {
        encoder->encode(0, false);
    }
    catch (const std::logic_error&)
    {
        rejected = true;
    }
    require(rejected, "Failed preparation left a stale frame ready");
}

void resolution_change(mc::Codec codec)
{
    mc::Decoder decoder(codec);
    std::shared_ptr<std::uint8_t> retained;
    for (unsigned phase = 0; phase < 3; ++phase)
    {
        const unsigned width = phase == 1 ? 640 : 320, height = 240;
        camera::StreamDescription stream;
        stream.width = width;
        stream.height = height;
        stream.pixel_format = camera::PixelFormat::NV12;
        stream.memory = camera::MemoryKind::HOST;
        stream.plane_count = 2;
        stream.planes[0] = { 0, width };
        stream.planes[1] = { width * height, width };
        stream.slot_bytes = width * height * 3 / 2;
        std::vector<std::byte> pixels(stream.slot_bytes, std::byte{ 128 });
        camera::ImageView view;
        view.stream = &stream;
        view.data = pixels;
        mc::EncoderOptions options;
        options.codec = codec;
        auto encoder = mc::make_encoder(width, height, 30, 2000000, false, options);
        encoder->prepare_input(view);
        auto bytes = encoder->encode(phase * 33333, true);
        mc::Packet packet{ bytes, 4000 + phase, phase, true };
        mc::Image image;
        std::shared_ptr<std::uint8_t> output;
        auto acquire = [&](const mc::Image& decoded) -> mc::Decoder::Destination
        {
            image = decoded;
            void* pointer = nullptr;
            cuda_check(cudaMalloc(&pointer, decoded.stream.slot_bytes));
            output = { static_cast<std::uint8_t*>(pointer), [](std::uint8_t* p) { cudaFree(p); } };
            return { reinterpret_cast<camera::CudaAddress>(pointer), decoded.stream.slot_bytes };
        };
        require(decoder.decode(packet, acquire), "Resolution change produced no image");
        require(image.stream.width == width && image.sequence == phase, "Resolution change metadata mismatch");
        if (phase == 0)
            retained = output;
    }
    unsigned char value = 0;
    cuda_check(cudaMemcpy(&value, retained.get(), 1, cudaMemcpyDeviceToHost));
    require(std::abs(int(value) - 128) < 8, "Resolution change invalidated an caller output");
}

}

int main()
{
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
    {
        return 77;
    }
    try
    {
        for (const auto codec : { mc::Codec::H264, mc::Codec::HEVC })
        {
            resolution_change(codec);
            roundtrip(codec, camera::PixelFormat::NV12, true, false);
            roundtrip(codec, camera::PixelFormat::NV12, false, true);
            roundtrip(codec, camera::PixelFormat::GRAY8, true, false);
            roundtrip(codec, camera::PixelFormat::RGBA8, false, true);
        }
        std::cout << "Hardware encoder/decoder: pixels, metadata, IDRs and bitrate changes passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
