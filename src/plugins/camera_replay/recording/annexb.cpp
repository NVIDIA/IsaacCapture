// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/camera_replay_recording/annexb.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace plugins::camera_replay
{

namespace
{

constexpr std::array<std::uint8_t, 3> START_CODE = { 0, 0, 1 };

// What a NAL unit is to the access unit it is in.
enum class Role
{
    BEFORE_PICTURE, // a delimiter, a parameter set or an SEI: after a picture it begins the next unit
    FIRST_SLICE, // the first slice of a picture
    OTHER_SLICE, // a further slice of the picture
    WITH_PICTURE, // stays with the picture it follows: filler, an end of sequence, a suffix SEI
};

struct Nal
{
    Role role = Role::WITH_PICTURE;
    bool keyframe = false; // a slice of an IDR or IRAP picture
};

// ITU-T H.264, 7.4.1.2.3. `nal` starts at the one-byte header.
Nal h264_nal(std::span<const std::uint8_t> nal)
{
    const unsigned type = nal[0] & 0x1f;
    if (type == 14 || type == 15 || type == 20 || type == 21)
    {
        // The prefix, the subset parameter set and the slices of a further view or layer.
        throw std::invalid_argument("is layered H.264 (MVC or SVC), which is not played");
    }
    if (type == 1 || type == 5)
    {
        // The slice header starts with first_mb_in_slice, an Exp-Golomb code: 0 is the bit 1.
        const bool first = nal.size() > 1 && (nal[1] & 0x80) != 0;
        return { first ? Role::FIRST_SLICE : Role::OTHER_SLICE, type == 5 };
    }
    // SEI, parameter sets and the delimiter (6 to 9), and the types the standard lists with them.
    const bool before = (type >= 6 && type <= 9) || (type >= 16 && type <= 18);
    return { before ? Role::BEFORE_PICTURE : Role::WITH_PICTURE, false };
}

// ITU-T H.265, 7.4.2.4.4. `nal` starts at the two-byte header.
Nal hevc_nal(std::span<const std::uint8_t> nal)
{
    const unsigned type = (nal[0] >> 1) & 0x3f;
    // nuh_layer_id: a unit of a further layer, as a second view of MV-HEVC is.
    if (nal.size() > 1 && (((nal[0] & 0x01) << 5) | (nal[1] >> 3)) != 0)
    {
        throw std::invalid_argument("is layered HEVC, which is not played");
    }
    if (type < 32)
    {
        // A slice segment's header starts with first_slice_segment_in_pic_flag.
        const bool first = nal.size() > 2 && (nal[2] & 0x80) != 0;
        return { first ? Role::FIRST_SLICE : Role::OTHER_SLICE, type >= 16 && type <= 23 };
    }
    // Parameter sets and the delimiter (32 to 35), the prefix SEI (39), and the types the
    // standard lists with them.
    const bool before =
        (type >= 32 && type <= 35) || type == 39 || (type >= 41 && type <= 44) || (type >= 48 && type <= 55);
    return { before ? Role::BEFORE_PICTURE : Role::WITH_PICTURE, false };
}

} // namespace

std::vector<AccessUnit> split_access_units(std::span<const std::uint8_t> stream, Codec codec)
{
    if (stream.empty())
    {
        throw std::invalid_argument("is empty");
    }
    const auto start_code_from = [&](std::size_t from)
    {
        return static_cast<std::size_t>(
            std::search(stream.begin() + from, stream.end(), START_CODE.begin(), START_CODE.end()) - stream.begin());
    };

    // Only zero bytes come before the first start code: anything else is another kind of file.
    std::size_t code = start_code_from(0);
    if (code == stream.size() ||
        std::any_of(stream.begin(), stream.begin() + code, [](std::uint8_t byte) { return byte != 0; }))
    {
        throw std::invalid_argument("does not begin with an Annex-B start code");
    }

    std::vector<AccessUnit> units;
    AccessUnit unit; // the one being gathered
    bool has_picture = false;
    std::size_t boundary = 0; // where the NAL unit at `code` begins: the end of the one before
    while (code < stream.size())
    {
        // The zero bytes before a start code are its own, or padding: they go with what follows.
        const std::size_t header = code + START_CODE.size();
        const std::size_t next = start_code_from(header);
        std::size_t end = next;
        while (next < stream.size() && end > header && stream[end - 1] == 0)
        {
            --end;
        }
        const std::span<const std::uint8_t> bytes = stream.subspan(header, end - header);
        const Nal nal = bytes.empty() ? Nal{} : codec == Codec::H264 ? h264_nal(bytes) : hevc_nal(bytes);
        if (has_picture && (nal.role == Role::BEFORE_PICTURE || nal.role == Role::FIRST_SLICE))
        {
            unit.size = boundary - unit.offset;
            units.push_back(unit);
            unit = { boundary, 0, false };
            has_picture = false;
        }
        if (nal.role == Role::FIRST_SLICE || nal.role == Role::OTHER_SLICE)
        {
            has_picture = true;
            unit.keyframe = unit.keyframe || nal.keyframe;
        }
        boundary = end;
        code = next;
    }
    if (has_picture)
    {
        unit.size = stream.size() - unit.offset;
        units.push_back(unit);
    }

    if (units.empty())
    {
        throw std::invalid_argument("holds no picture");
    }
    if (!units.front().keyframe)
    {
        throw std::invalid_argument("does not begin with a keyframe");
    }
    return units;
}

} // namespace plugins::camera_replay
