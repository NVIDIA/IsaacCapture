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
constexpr size_t kVersionOffset = kSync.size();
constexpr size_t kSourceOffset = kVersionOffset + 1;
constexpr uint8_t kSourceTypeMask = 0xf0;
constexpr uint8_t kGripperSourceType = 0x10;
// Bound the wait for a complete packet after a false sync.
constexpr size_t kMaxPayloadBytes = 256;

constexpr size_t kTlvHeaderSize = 4;
constexpr uint8_t kEncoderType = 0x01;
constexpr uint8_t kHealthType = 0xf0;
constexpr uint8_t kEncoderId = 0;
constexpr size_t kMinHealthBytes = 8;

constexpr int64_t kMs = 1'000'000;
constexpr int64_t kWrapWindowNs = 1'000 * kMs;
// At 120 Hz the millisecond clock normally advances by 8 or 9 ticks.
constexpr int64_t kGapThresholdNs = 13 * kMs;

constexpr uint8_t kVersion10 = 0x10;
constexpr uint8_t kVersion11 = 0x11;
constexpr uint8_t kVersion12 = 0x12;
constexpr uint8_t kVersion13 = 0x13;
constexpr size_t kBoardIdSize = 8;

struct HeaderLayout
{
    uint8_t version;
    size_t header_size;
    std::optional<size_t> board_offset;
    size_t tick_offset;
    size_t tick_width;
    int64_t ns_per_tick;
};

constexpr HeaderLayout kLayouts[] = {
    { kVersion10, 10, std::nullopt, 4, 4, kMs },
    { kVersion11, 18, 4, 12, 4, kMs },
    { kVersion12, 18, 4, 12, 4, kMs },
    { kVersion13, 22, 4, 12, 8, 1 },
};

const HeaderLayout* find_layout(uint8_t version)
{
    for (const auto& layout : kLayouts)
    {
        if (layout.version == version)
            return &layout;
    }
    return nullptr;
}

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

std::optional<Frame> decode(const HeaderLayout& layout, Bytes header, Bytes payload)
{
    Frame frame{ layout.version, std::nullopt, 0, 0, std::nullopt };
    if (layout.board_offset)
    {
        constexpr char digits[] = "0123456789ABCDEF";
        auto& board = frame.board.emplace();
        board.reserve(2 * kBoardIdSize);
        for (auto byte : header.subspan(*layout.board_offset, kBoardIdSize))
        {
            board += digits[byte >> 4];
            board += digits[byte & 15];
        }
    }
    const auto ticks = little_endian(header.subspan(layout.tick_offset, layout.tick_width));
    if (ticks > static_cast<uint64_t>(std::numeric_limits<int64_t>::max() / layout.ns_per_tick))
        return std::nullopt;
    frame.raw_ns = static_cast<int64_t>(ticks) * layout.ns_per_tick;

    bool angle_seen = false;
    while (!payload.empty())
    {
        if (payload.size() < kTlvHeaderSize)
            return std::nullopt;
        const auto type = payload[0];
        const auto id = payload[1];
        const auto size = little_endian(payload.subspan(2, 2));
        if (size > payload.size() - kTlvHeaderSize)
            return std::nullopt;
        const auto body = payload.subspan(kTlvHeaderSize, size);
        payload = payload.subspan(kTlvHeaderSize + size);
        if (id != kEncoderId)
            continue;
        if (type == kEncoderType)
        {
            if (size != sizeof(float) || angle_seen)
                return std::nullopt;
            frame.angle_deg = std::bit_cast<float>(static_cast<uint32_t>(little_endian(body)));
            angle_seen = true;
        }
        else if (type == kHealthType)
        {
            if (size < kMinHealthBytes)
                return std::nullopt;
            if (body[0] != kEncoderType)
                continue;
            if (frame.health.has_value())
                return std::nullopt;
            frame.health = body[1];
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
        if (rest.size() <= kSourceOffset)
            break;
        const auto* layout = find_layout(rest[kVersionOffset]);
        if (layout && (rest[kSourceOffset] & kSourceTypeMask) == kGripperSourceType)
        {
            const auto header = layout->header_size;
            if (rest.size() < header)
                break;
            const auto length = little_endian(rest.subspan(header - 2, 2));
            if (length <= kMaxPayloadBytes)
            {
                const auto end = header + length;
                if (rest.size() < end + 2)
                    break;
                if (checksum(rest.subspan(2, end - 2)) == little_endian(rest.subspan(end, 2)))
                {
                    if (auto sample = decode(*layout, rest.first(header), rest.subspan(header, length)))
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
            const auto* layout = find_layout(frame.version);
            const auto wrap = layout && layout->tick_width == sizeof(uint32_t) ? (1LL << 32) * layout->ns_per_tick : 0;
            if (wrap && *previous_ > wrap - kWrapWindowNs && frame.raw_ns < kWrapWindowNs)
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
        if (delta > kGapThresholdNs)
            ++gaps;
    }
    previous_ = frame.raw_ns;
    return epoch_ + frame.raw_ns;
}
} // namespace plugins::umi
