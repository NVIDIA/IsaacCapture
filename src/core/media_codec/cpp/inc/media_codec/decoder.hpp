// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "types.hpp"

#include <functional>
#include <memory>
#include <stdexcept>

namespace core::media_codec
{
class DecodeError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

/// One hardware session per track. Decode every access unit before newest-frame publication.
/// Jetson V4L2 accepts 8-bit H.264/HEVC without B-frame reordering; SDK NVDEC also accepts AV1.
/// Output belongs to the caller. No CPU fallback.
class Decoder
{
public:
    explicit Decoder(Codec codec);
    ~Decoder();
    Decoder(const Decoder&) = delete;
    Decoder& operator=(const Decoder&) = delete;
    struct Destination
    {
        camera::CudaAddress cuda = 0;
        std::size_t bytes = 0;
    };
    // Called synchronously with decoded format/metadata. Return {} to discard the image
    // while maintaining codec references (format discovery or publication backpressure).
    using Acquire = std::function<Destination(const Image&)>;

    /// Writes into the acquired CUDA destination; all writes finish before return.
    /// The caller retains its slot through this call and releases it on failure.
    /// False means no image was written. A gap requires a keyframe; errors throw.
    bool decode(Packet& packet, const Acquire& acquire);

private:
    struct State;
    std::unique_ptr<State> state;
};
}
