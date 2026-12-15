// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <media_codec/types.hpp>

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
/// Returned CUDA pixels own their lifetime independently of this session. No CPU fallback.
class Decoder
{
public:
    explicit Decoder(Codec codec);
    ~Decoder();
    Decoder(const Decoder&) = delete;
    Decoder& operator=(const Decoder&) = delete;
    /// False means no image or output-pool pressure. A gap requires a keyframe; errors throw.
    bool decode(Packet& packet, Image& output);

private:
    struct State;
    std::unique_ptr<State> state;
};
}
