// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved. SPDX-License-Identifier: Apache-2.0
#include <media_codec/decoder.hpp>

#include <cuda_runtime_api.h>
#include <iostream>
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

int main()
{
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
    {
        return 77;
    }
    try
    {
        using namespace core::media_codec;
        std::vector<std::uint8_t> bytes(fixture, std::end(fixture) - 1);
        auto decoder = std::make_unique<Decoder>(Codec::H264);
        std::vector<Image> leases;
        for (unsigned i = 0; i < 18; ++i)
        {
            Packet packet{ bytes, 1234, i, true };
            Image image;
            const bool ready = decoder->decode(packet, image);
            if (ready != (i != 16))
            {
                throw std::runtime_error("Lease pressure did not recover");
            }
            if (ready && (image.capture_ns != 1234 || image.sequence != i || image.stream.width != 320))
            {
                throw std::runtime_error("Decoded image metadata mismatch");
            }
            if (i < 16)
            {
                leases.push_back(std::move(image));
            }
            if (i == 16)
            {
                leases.erase(leases.begin());
            }
        }
        decoder.reset();
        std::uint8_t value = 0;
        if (cudaMemcpy(&value, leases.back().pixels.get(), 1, cudaMemcpyDeviceToHost) != cudaSuccess)
        {
            throw std::runtime_error("Frame lease expired with decoder");
        }
        decoder = std::make_unique<Decoder>(Codec::H264);
        Packet packet{ bytes, 5678, 30, false, true };
        Image image;
        if (decoder->decode(packet, image) || !packet.needs_keyframe)
        {
            throw std::runtime_error("Missing keyframe request");
        }
        packet.keyframe = true;
        packet.discontinuity = false;
        if (!decoder->decode(packet, image) || image.capture_ns != 5678)
        {
            throw std::runtime_error("Recovery failed");
        }
        std::cout << "NVDEC image leases, metadata and recovery passed\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
