// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <media_transport/transport.hpp>

#include <memory>
#include <stdexcept>
class DecodeError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};
struct EncodedMetadata
{
    std::optional<std::uint32_t> frame_id;
    std::optional<std::uint64_t> user_timestamp_us;
    std::optional<std::vector<std::uint8_t>> user_data;
};
struct EncodedEvent
{
    std::vector<std::uint8_t> encoded_payload;
    bool encoded_keyframe = false;
    bool discontinuity = false;
    bool needs_keyframe = false; // Decoder output: upstream should request a random-access frame.
    std::uint64_t native_available_ns = 0;
    std::optional<EncodedMetadata> metadata;
};
// One decoder per track. Decode every access unit before newest-frame delivery.
// false means no complete image yet; errors throw. Returned pixels own their lifetime.
// Metadata and arrival/decode-begin are correlated back into event/begin; the
// subscriber attaches them to its delivery frame and stamps decode completion.
class Decoder
{
public:
    virtual ~Decoder() = default;
    virtual bool decode(EncodedEvent&, std::uint64_t& decode_begin, isaaccapture::media_transport::DecodedFrame&) = 0;
};
// FFmpeg implementation, selecting CPU RGBA or CUDA NV12 output at construction.
class EncodedDecoder final : public Decoder
{
public:
    explicit EncodedDecoder(
        bool gpu, isaaccapture::media_transport::VideoCodec codec = isaaccapture::media_transport::VideoCodec::H264);
    ~EncodedDecoder() override;
    EncodedDecoder(const EncodedDecoder&) = delete;
    EncodedDecoder& operator=(const EncodedDecoder&) = delete;
    bool decode(EncodedEvent& event,
                std::uint64_t& decode_begin,
                isaaccapture::media_transport::DecodedFrame& output) override;

private:
    struct State;
    std::unique_ptr<State> state;
};
