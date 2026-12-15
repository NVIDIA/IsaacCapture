// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/umi_gripper/protocol.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>

namespace plugins::umi
{
namespace
{
using Bytes = std::span<const uint8_t>;
constexpr std::array<uint8_t, 2> kSync{ 0xa5, 0x5a };
constexpr int64_t kMs = 1'000'000;

uint64_t little_endian(Bytes bytes)
{
    uint64_t result = 0;
    for (auto it = bytes.rbegin(); it != bytes.rend(); ++it)
        result = (result << 8) | *it;
    return result;
}

uint16_t checksum(Bytes bytes)
{
    uint16_t crc = 0;
    for (auto byte : bytes)
    {
        crc ^= static_cast<uint16_t>(byte << 8);
        for (int bit = 0; bit < 8; ++bit)
            crc = static_cast<uint16_t>((crc << 1) ^ ((crc & 0x8000) ? 0x1021 : 0));
    }
    return crc;
}

std::optional<Frame> decode(Bytes header, Bytes payload)
{
    const auto version = header[2];
    Frame frame{ version, {}, 0, 0, 0 };
    if (version != 0x10)
    {
        constexpr char digits[] = "0123456789ABCDEF";
        for (auto byte : header.subspan(4, 8))
        {
            frame.board += digits[byte >> 4];
            frame.board += digits[byte & 15];
        }
    }
    const auto ticks = little_endian(header.subspan(version == 0x10 ? 4 : 12, version == 0x13 ? 8 : 4));
    if (ticks > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
        return std::nullopt;
    frame.raw_ns = static_cast<int64_t>(ticks) * (version == 0x13 ? 1 : kMs);

    bool angle_seen = false;
    bool health_seen = false;
    while (!payload.empty())
    {
        if (payload.size() < 4)
            return std::nullopt;
        const auto type = payload[0];
        const auto id = payload[1];
        const auto size = little_endian(payload.subspan(2, 2));
        if (size > payload.size() - 4)
            return std::nullopt;
        const auto body = payload.subspan(4, size);
        payload = payload.subspan(4 + size);
        if (id != 0)
            continue;
        if (type == 1)
        {
            if (size != 4 || angle_seen)
                return std::nullopt;
            frame.angle_deg = std::bit_cast<float>(static_cast<uint32_t>(little_endian(body)));
            angle_seen = true;
        }
        else if (type == 0xf0)
        {
            if (size < 8)
                return std::nullopt;
            if (body[0] != 1)
                continue;
            if (health_seen)
                return std::nullopt;
            frame.health = body[1];
            health_seen = true;
        }
    }
    if (!angle_seen || !std::isfinite(frame.angle_deg))
        return std::nullopt;
    return frame;
}
} // namespace

std::vector<Frame> Decoder::feed(Bytes bytes)
{
    pending_.insert(pending_.end(), bytes.begin(), bytes.end());
    Bytes rest(pending_);
    std::vector<Frame> frames;
    while (rest.size() >= 2)
    {
        auto sync = std::search(rest.begin(), rest.end(), kSync.begin(), kSync.end());
        if (sync == rest.end())
        {
            rest = rest.last(rest.back() == kSync[0] ? 1 : 0);
            break;
        }
        rest = rest.subspan(static_cast<size_t>(sync - rest.begin()));
        if (rest.size() < 4)
            break;
        const auto version = rest[2];
        const size_t header = version == 0x10 ? 10 : (version == 0x13 ? 22 : 18);
        if (version >= 0x10 && version <= 0x13 && (rest[3] & 0xf0) == 0x10)
        {
            if (rest.size() < header)
                break;
            const auto length = little_endian(rest.subspan(header - 2, 2));
            // The gripper sends small encoder/health TLVs. Bound waits after a false sync.
            if (length <= 256)
            {
                const auto end = header + length;
                if (rest.size() < end + 2)
                    break;
                if (checksum(rest.subspan(2, end - 2)) == little_endian(rest.subspan(end, 2)))
                {
                    if (auto sample = decode(rest.first(header), rest.subspan(header, length)))
                        frames.push_back(std::move(*sample));
                    else
                        ++rejected;
                    rest = rest.subspan(end + 2);
                    continue;
                }
            }
        }
        ++rejected;
        rest = rest.subspan(1);
    }
    pending_.erase(pending_.begin(), pending_.end() - static_cast<std::ptrdiff_t>(rest.size()));
    return frames;
}

std::optional<int64_t> Clock::observe(const Frame& frame)
{
    constexpr int64_t wrap = (1LL << 32) * kMs;
    if (previous_)
    {
        auto delta = frame.raw_ns - *previous_;
        if (delta == 0)
        {
            ++duplicates;
            return std::nullopt;
        }
        if (delta < 0)
        {
            if (frame.version < 0x13 && *previous_ > wrap - 1000 * kMs && frame.raw_ns < 1000 * kMs)
            {
                epoch_ += wrap;
                delta += wrap;
            }
            else
            {
                epoch_ = 0;
                ++resets;
            }
        }
        // At 120 Hz the millisecond clock normally advances by 8 or 9 ticks.
        if (delta > 13 * kMs)
            ++gaps;
    }
    previous_ = frame.raw_ns;
    return epoch_ + frame.raw_ns;
}
} // namespace plugins::umi
