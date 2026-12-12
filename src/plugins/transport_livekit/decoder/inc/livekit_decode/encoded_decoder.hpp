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
// A decoder per track. Decode every access unit before applying newest-frame delivery.
class EncodedDecoder
{
public:
    explicit EncodedDecoder(bool gpu);
    ~EncodedDecoder();
    EncodedDecoder(const EncodedDecoder&) = delete;
    EncodedDecoder& operator=(const EncodedDecoder&) = delete;
    bool decode(EncodedEvent& event, std::uint64_t& decode_begin, isaaccapture::media_transport::DecodedFrame& output);

private:
    struct State;
    std::unique_ptr<State> state;
};
