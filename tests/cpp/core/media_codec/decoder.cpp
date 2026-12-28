// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_test_macros.hpp>
#include <media_codec/decoder.hpp>

#include <cuda_runtime_api.h>
#include <iterator>
#include <vector>
// Generated gray 320x240 Annex-B IDR, with x264's encoder-info SEI removed.
constexpr char fixture[] =
    "\x00\x00\x00\x01\x67\x42\xc0\x0d\xda\x05\x07\xec"
    "\x04\x40\x00\x00\x03\x00\x40\x00"
    "\x00\x0f\x23\xc5\x0a\xa8\x00\x00\x00\x01\x68\xce"
    "\x0f\xc8\x00\x00\x01\x65\x88\x84"
    "\x3a\x26\x28\x0c\x9c\x9c\x9c\x9c\x9c\x9c\x9c\x9c"
    "\x9c\x9c\x9c\x9c\x9c\x9c\x9c\x9c"
    "\x9c\x9c\x9d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d"
    "\x75\xd7\x5d\x75\xd7\x5d\x75\xd7"
    "\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7"
    "\x5d\x75\xd7\x5d\x75\xd7\x5d\x75"
    "\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75"
    "\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d"
    "\x75\xd7\x5e\x00\x00\x01\x65\x03\x28\x88\x43\xa2"
    "\x62\x80\xc9\xc9\xc9\xc9\xc9\xc9"
    "\xc9\xc9\xc9\xc9\xc9\xc9\xc9\xc9\xc9\xc9\xc9\xc9"
    "\xc9\xd7\x5d\x75\xd7\x5d\x75\xd7"
    "\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7"
    "\x5d\x75\xd7\x5d\x75\xd7\x5d\x75"
    "\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75"
    "\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d"
    "\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d"
    "\x75\xe0\x00\x00\x01\x65\x01\x92"
    "\x22\x10\xe8\x98\xa0\x32\x72\x72\x72\x72\x72\x72"
    "\x72\x72\x72\x72\x72\x72\x72\x72"
    "\x72\x72\x72\x72\x75\xd7\x5d\x75\xd7\x5d\x75\xd7"
    "\x5d\x75\xd7\x5d\x75\xd7\x5d\x75"
    "\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75"
    "\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d"
    "\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d"
    "\x75\xd7\x5d\x75\xd7\x5d\x75\xd7"
    "\x5d\x75\xd7\x5d\x78";

TEST_CASE("Decoder caller ownership, backpressure and recovery", "[media_codec][gpu]")
{
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
    {
        SKIP("CUDA device unavailable");
    }
    using namespace core::media_codec;
    std::vector<std::uint8_t> bytes(fixture, std::end(fixture) - 1);
    auto decoder = std::make_unique<Decoder>(Codec::H264);
    void* destination = nullptr;
    INFO("Cannot allocate caller output");
    REQUIRE(cudaMalloc(&destination, 320 * 240 * 3 / 2) == cudaSuccess);
    std::shared_ptr<void> storage(destination, [](void* p) { cudaFree(p); });
    Image image;
    bool discard = false;
    auto acquire = [&](const Image& decoded) -> Decoder::Destination
    {
        image = decoded;
        return discard ?
                   Decoder::Destination{} :
                   Decoder::Destination{ reinterpret_cast<core::camera::CudaAddress>(storage.get()), 320 * 240 * 3 / 2 };
    };
    for (unsigned i = 0; i < 18; ++i)
    {
        discard = i == 16;
        Packet packet{ bytes, 1234, i, true };
        INFO("Destination backpressure did not recover");
        REQUIRE(decoder->decode(packet, acquire) == !discard);
        INFO("Decoded image metadata mismatch");
        REQUIRE(image.capture_ns == 1234);
        REQUIRE(image.sequence == i);
        REQUIRE(image.stream.width == 320);
    }
    decoder.reset();
    std::uint8_t value = 0;
    INFO("Caller output expired with decoder");
    REQUIRE(cudaMemcpy(&value, storage.get(), 1, cudaMemcpyDeviceToHost) == cudaSuccess);
    decoder = std::make_unique<Decoder>(Codec::H264);
    Packet packet{ bytes, 5678, 30, false, true };
    REQUIRE_FALSE(decoder->decode(packet, acquire));
    REQUIRE(packet.needs_keyframe);
    packet.keyframe = true;
    packet.discontinuity = false;
    REQUIRE(decoder->decode(packet, acquire));
    REQUIRE(image.capture_ns == 5678);
    packet.sequence++;
    REQUIRE_THROWS_AS(decoder->decode(packet,
                                      [&](const Image&) -> Decoder::Destination {
                                          return { reinterpret_cast<core::camera::CudaAddress>(storage.get()), 1 };
                                      }),
                      DecodeError);
    packet.sequence++;
    INFO("Decoder did not recover after destination failure");
    REQUIRE(decoder->decode(packet, acquire));
}
