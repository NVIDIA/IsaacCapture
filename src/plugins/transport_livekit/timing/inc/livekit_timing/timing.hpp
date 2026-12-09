// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <media_transport/transport.hpp>

#include <chrono>
#include <string_view>
namespace timing
{
inline std::uint64_t now()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline std::vector<std::uint8_t> pack(const isaaccapture::media_transport::FrameTiming& t)
{
    std::vector<std::uint8_t> data{ 'M', 'B', 'T', 1 };
    auto put = [&](std::uint64_t n)
    {
        for (unsigned i = 0; i < 8; ++i)
            data.push_back(n >> (i * 8));
    };
    put(t.boot_id);
    for (auto n : t.sender_ns)
        put(n);
    return data;
}
// Access-unit continuity is independent of camera identity: capture may skip before encoding.
inline std::vector<std::uint8_t> envelope(std::uint64_t sequence, std::vector<std::uint8_t> timing_data)
{
    std::vector<std::uint8_t> data{ 'M', 'B', 'S', 1 };
    for (unsigned i = 0; i < 8; ++i)
        data.push_back(sequence >> (i * 8));
    data.insert(data.end(), timing_data.begin(), timing_data.end());
    return data;
}
inline std::optional<std::uint64_t> access_unit_sequence(const std::vector<std::uint8_t>& data)
{
    if ((data.size() != 12 && data.size() != 72) || data[0] != 'M' || data[1] != 'B' || data[2] != 'S' || data[3] != 1)
        return {};
    std::uint64_t sequence = 0;
    for (unsigned i = 0; i < 8; ++i)
        sequence |= std::uint64_t(data[4 + i]) << (8 * i);
    return sequence;
}
inline std::optional<isaaccapture::media_transport::FrameTiming> unpack(const std::vector<std::uint8_t>& data)
{
    if (access_unit_sequence(data))
        return unpack(std::vector<std::uint8_t>(data.begin() + 12, data.end()));
    if (data.size() != 60 || data[0] != 'M' || data[1] != 'B' || data[2] != 'T' || data[3] != 1)
        return {};
    std::size_t at = 4;
    auto get = [&]
    {
        std::uint64_t n = 0;
        for (unsigned i = 0; i < 8; ++i)
            n |= std::uint64_t(data[at++]) << (8 * i);
        return n;
    };
    isaaccapture::media_transport::FrameTiming t;
    t.boot_id = get();
    for (auto& n : t.sender_ns)
        n = get();
    for (std::size_t i = 0; i < t.sender_ns.size(); ++i)
        if (!t.sender_ns[i] || (i && t.sender_ns[i] < t.sender_ns[i - 1]))
            return {};
    return t;
}
}
