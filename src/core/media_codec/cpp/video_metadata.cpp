// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "video_metadata.hpp"

#include <algorithm>
#include <stdexcept>

namespace core::media_codec
{
namespace
{
// Only SPS syntax is walked; slice data is never interpreted or copied into
// host pixels.
class Bits
{
public:
    std::vector<bool> data;
    std::size_t position = 0;

    explicit Bits(const std::vector<std::uint8_t>& bytes)
    {
        unsigned zeros = 0;
        for (auto b : bytes)
        {
            if (zeros == 2 && b == 3)
            {
                zeros = 0;
                continue;
            }
            for (int bit = 7; bit >= 0; --bit)
            {
                data.push_back((b >> bit) & 1);
            }
            zeros = b == 0 ? zeros + 1 : 0;
        }
    }

    unsigned read(unsigned count = 1)
    {
        if (count > 32 || count > data.size() - std::min(position, data.size()))
        {
            throw std::runtime_error("Truncated encoder SPS");
        }
        unsigned value = 0;
        while (count--)
        {
            value = (value << 1) | data[position++];
        }
        return value;
    }

    void skip(unsigned count)
    {
        while (count > 32)
        {
            read(32);
            count -= 32;
        }
        read(count);
    }

    unsigned ue()
    {
        unsigned zeros = 0;
        while (!read())
        {
            if (++zeros > 30)
            {
                throw std::runtime_error("Invalid encoder SPS code");
            }
        }
        return ((1U << zeros) - 1) + read(zeros);
    }

    int se()
    {
        const auto code = ue();
        return code & 1 ? static_cast<int>((code + 1) / 2) : -static_cast<int>(code / 2);
    }

    void bounded(unsigned count)
    {
        if (count > 256)
        {
            throw std::runtime_error("Unsupported encoder SPS table size");
        }
    }

    std::vector<std::uint8_t> bytes()
    {
        std::vector<std::uint8_t> output;
        unsigned zeros = 0;
        for (std::size_t i = 0; i < data.size(); i += 8)
        {
            unsigned value = 0;
            for (unsigned j = 0; j < 8; ++j)
            {
                value = (value << 1) | (i + j < data.size() && data[i + j]);
            }
            if (zeros == 2 && value <= 3)
            {
                output.push_back(3);
                zeros = 0;
            }
            output.push_back(static_cast<std::uint8_t>(value));
            zeros = value == 0 ? zeros + 1 : 0;
        }
        return output;
    }
};

void h264_vui(Bits& b)
{
    const auto profile = b.read(8);
    b.skip(16);
    b.ue();
    if (profile == 100 || profile == 110 || profile == 122 || profile == 244 || profile == 44 || profile == 83 ||
        profile == 86 || profile == 118 || profile == 128 || profile == 138 || profile == 139 || profile == 134 ||
        profile == 135)
    {
        const auto chroma = b.ue();
        if (chroma == 3)
        {
            b.skip(1);
        }
        b.ue();
        b.ue();
        b.skip(1);
        if (b.read())
        {
            for (unsigned i = 0; i < (chroma == 3 ? 12U : 8U); ++i)
            {
                if (b.read())
                {
                    int last = 8, next = 8;
                    for (unsigned j = 0; j < (i < 6 ? 16U : 64U); ++j)
                    {
                        if (next)
                        {
                            next = (last + b.se() + 256) % 256;
                        }
                        last = next ? next : last;
                    }
                }
            }
        }
    }
    b.ue();
    const auto order = b.ue();
    if (order == 0)
    {
        b.ue();
    }
    else if (order == 1)
    {
        b.skip(1);
        b.se();
        b.se();
        const auto count = b.ue();
        b.bounded(count);
        for (unsigned i = 0; i < count; ++i)
        {
            b.se();
        }
    }
    b.ue();
    b.skip(1);
    b.ue();
    b.ue();
    if (!b.read())
    {
        b.skip(1);
    }
    b.skip(1);
    if (b.read())
    {
        for (unsigned i = 0; i < 4; ++i)
        {
            b.ue();
        }
    }
}

void hevc_vui(Bits& b)
{
    b.skip(4);
    const auto layers = b.read(3);
    b.skip(1);
    b.skip(96);
    unsigned profiles[8]{}, levels[8]{};
    for (unsigned i = 0; i < layers; ++i)
    {
        profiles[i] = b.read();
        levels[i] = b.read();
    }
    if (layers)
    {
        b.skip((8 - layers) * 2);
    }
    for (unsigned i = 0; i < layers; ++i)
    {
        if (profiles[i])
        {
            b.skip(88);
        }
        if (levels[i])
        {
            b.skip(8);
        }
    }
    b.ue();
    if (b.ue() == 3)
    {
        b.skip(1);
    }
    b.ue();
    b.ue();
    if (b.read())
    {
        for (unsigned i = 0; i < 4; ++i)
        {
            b.ue();
        }
    }
    b.ue();
    b.ue();
    const auto poc_bits = b.ue() + 4;
    for (unsigned i = b.read() ? 0 : layers; i <= layers; ++i)
    {
        b.ue();
        b.ue();
        b.ue();
    }
    for (unsigned i = 0; i < 6; ++i)
    {
        b.ue();
    }
    if (b.read() && b.read())
    {
        for (unsigned size = 0; size < 4; ++size)
        {
            for (unsigned matrix = 0; matrix < 6; matrix += size == 3 ? 3 : 1)
            {
                if (!b.read())
                {
                    b.ue();
                }
                else
                {
                    if (size > 1)
                    {
                        b.se();
                    }
                    for (unsigned i = 0; i < std::min(64U, 1U << (4 + 2 * size)); ++i)
                    {
                        b.se();
                    }
                }
            }
        }
    }
    b.skip(2);
    if (b.read())
    {
        b.skip(8);
        b.ue();
        b.ue();
        b.skip(1);
    }
    const auto sets = b.ue();
    b.bounded(sets);
    std::vector<unsigned> deltas;
    for (unsigned set = 0; set < sets; ++set)
    {
        unsigned count = 0;
        if (set && b.read())
        {
            b.skip(1);
            b.ue();
            for (unsigned j = 0; j <= deltas.back(); ++j)
            {
                const bool used = b.read();
                if (used || b.read())
                {
                    ++count;
                }
            }
        }
        else
        {
            const auto negative = b.ue(), positive = b.ue();
            count = negative + positive;
            b.bounded(count);
            for (unsigned j = 0; j < count; ++j)
            {
                b.ue();
                b.skip(1);
            }
        }
        b.bounded(count);
        deltas.push_back(count);
    }
    if (b.read())
    {
        const auto count = b.ue();
        b.bounded(count);
        if (poc_bits > 32)
        {
            throw std::runtime_error("Invalid HEVC POC width");
        }
        for (unsigned i = 0; i < count; ++i)
        {
            b.skip(poc_bits);
            b.skip(1);
        }
    }
    b.skip(2);
}

std::vector<std::uint8_t> normalize(std::vector<std::uint8_t> rbsp, bool hevc, bool full, bool bt709)
{
    Bits b(rbsp);
    if (hevc)
    {
        hevc_vui(b);
    }
    else
    {
        h264_vui(b);
    }
    // The encoder is configured to insert VUI. Reject an unexpected SPS rather
    // than silently mislabel pixels.
    if (!b.read())
    {
        throw std::runtime_error("NVENC omitted requested colour VUI");
    }
    if (b.read() && b.read(8) == 255)
    {
        b.skip(32);
    }
    if (b.read())
    {
        b.skip(1);
    }
    const auto begin = b.position;
    unsigned format = 5, primaries = 2, transfer = 2;
    if (b.read())
    {
        format = b.read(3);
        b.skip(1);
        if (b.read())
        {
            primaries = b.read(8);
            transfer = b.read(8);
            b.skip(8);
        }
    }
    std::vector<bool> signal;
    auto put = [&](unsigned value, unsigned count)
    {
        while (count)
        {
            signal.push_back((value >> --count) & 1);
        }
    };
    put(1, 1);
    put(format, 3);
    put(full, 1);
    put(1, 1);
    put(primaries, 8);
    put(transfer, 8);
    put(bt709 ? 1 : 6, 8);
    b.data.erase(b.data.begin() + begin, b.data.begin() + b.position);
    b.data.insert(b.data.begin() + begin, signal.begin(), signal.end());
    // Re-align RBSP trailing bits after the inserted signal description.
    while (!b.data.empty() && !b.data.back())
    {
        b.data.pop_back();
    }
    return b.bytes();
}
} // namespace

struct VideoMetadata::Impl
{
    bool hevc;
    bool full;
    bool bt709;
};

VideoMetadata::VideoMetadata(Codec codec, bool full_range, bool bt709)
    : impl(std::make_unique<Impl>(Impl{ codec == Codec::HEVC, full_range, bt709 }))
{

    if (codec != Codec::H264 && codec != Codec::HEVC)
    {
        throw std::invalid_argument("Unsupported VUI codec");
    }
}

VideoMetadata::~VideoMetadata() = default;

std::vector<std::uint8_t> VideoMetadata::apply(const std::vector<std::uint8_t>& input, std::vector<std::uint8_t> output)
{
    output.clear();
    output.reserve(input.size());
    auto start = [&](std::size_t from)
    {
        for (auto i = from; i + 3 < input.size(); ++i)
        {
            if (!input[i] && !input[i + 1] && (input[i + 2] == 1 || (!input[i + 2] && input[i + 3] == 1)))
            {
                return i;
            }
        }
        return input.size();
    };
    auto offset = start(0);
    output.insert(output.end(), input.begin(), input.begin() + offset);
    while (offset < input.size())
    {
        const auto header = offset + (input[offset + 2] == 1 ? 3 : 4);
        const auto end = start(header);
        const bool sps = header < end && (impl->hevc ? ((input[header] >> 1) & 63) == 33 : (input[header] & 31) == 7);
        const auto payload = header + (impl->hevc ? 2 : 1);
        if (sps && payload < end)
        {
            output.insert(output.end(), input.begin() + offset, input.begin() + payload);
            const auto normalized =
                normalize({ input.begin() + payload, input.begin() + end }, impl->hevc, impl->full, impl->bt709);
            output.insert(output.end(), normalized.begin(), normalized.end());
        }
        else
        {
            output.insert(output.end(), input.begin() + offset, input.begin() + end);
        }
        offset = end;
    }
    return output;
}

}
