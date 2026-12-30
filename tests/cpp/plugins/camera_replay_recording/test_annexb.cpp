// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <camera_replay_recording/annexb.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <vector>

using namespace plugins::camera_replay;
using Catch::Matchers::ContainsSubstring;

namespace
{

using Bytes = std::vector<std::uint8_t>;

// A NAL unit behind a start code: `zeros` zero bytes and a one.
Bytes nal(std::initializer_list<std::uint8_t> bytes, std::size_t zeros = 3)
{
    Bytes unit(zeros, 0);
    unit.push_back(1);
    unit.insert(unit.end(), bytes);
    return unit;
}

Bytes stream_of(std::initializer_list<Bytes> units)
{
    Bytes stream;
    for (const Bytes& unit : units)
    {
        stream.insert(stream.end(), unit.begin(), unit.end());
    }
    return stream;
}

// H.264 NAL units by their one-byte header. A slice's next byte starts with first_mb_in_slice:
// its first bit is set for the first slice of a picture.
Bytes h264_sps(std::size_t zeros = 3)
{
    return nal({ 0x67, 0x64, 0x00, 0x0d }, zeros);
}
Bytes h264_pps(std::size_t zeros = 3)
{
    return nal({ 0x68, 0xeb, 0xc3 }, zeros);
}
Bytes h264_sei(std::size_t zeros = 3)
{
    return nal({ 0x06, 0x05, 0x01, 0xaa, 0x80 }, zeros);
}
Bytes h264_delimiter(std::size_t zeros = 3)
{
    return nal({ 0x09, 0xf0 }, zeros);
}
Bytes h264_idr(bool first = true, std::size_t zeros = 3)
{
    return nal({ 0x65, static_cast<std::uint8_t>(first ? 0x88 : 0x45), 0x84, 0x0b }, zeros);
}
Bytes h264_slice(bool first = true, std::size_t zeros = 3)
{
    return nal({ 0x41, static_cast<std::uint8_t>(first ? 0x9a : 0x4a), 0x38, 0xf8, 0x1f }, zeros);
}

// HEVC NAL units by their type, in a two-byte header. A slice segment's next byte starts with
// first_slice_segment_in_pic_flag.
Bytes hevc(unsigned type, std::initializer_list<std::uint8_t> payload = { 0x0c, 0x01 })
{
    Bytes unit = nal({ static_cast<std::uint8_t>(type << 1), 0x01 });
    unit.insert(unit.end(), payload);
    return unit;
}
Bytes hevc_slice(unsigned type, bool first = true)
{
    return hevc(type, { static_cast<std::uint8_t>(first ? 0xaf : 0x2f), 0x78, 0x44 });
}
constexpr unsigned HEVC_TRAIL = 1;
constexpr unsigned HEVC_IDR = 19;
constexpr unsigned HEVC_CRA = 21;
constexpr unsigned HEVC_VPS = 32;
constexpr unsigned HEVC_SPS = 33;
constexpr unsigned HEVC_PPS = 34;
constexpr unsigned HEVC_DELIMITER = 35;
constexpr unsigned HEVC_END_OF_SEQUENCE = 36;
constexpr unsigned HEVC_PREFIX_SEI = 39;
constexpr unsigned HEVC_SUFFIX_SEI = 40;

// The units follow one another and end where the last picture's unit does.
void require_in_a_row(const std::vector<AccessUnit>& units, std::size_t end)
{
    std::size_t offset = 0;
    for (const AccessUnit& unit : units)
    {
        REQUIRE(unit.offset == offset);
        REQUIRE(unit.size > 0);
        offset += unit.size;
    }
    REQUIRE(offset == end);
}

} // namespace

TEST_CASE("an H.264 stream is split at the first slice of each picture", "[unit][camera_replay]")
{
    // Start codes of four bytes, of three, and as encoders mix them.
    const std::size_t first_zeros = GENERATE(3, 2);
    const std::size_t other_zeros = GENERATE(3, 2);
    const Bytes head = stream_of({ h264_sps(first_zeros), h264_pps(other_zeros), h264_idr(true, other_zeros) });
    const Bytes second = h264_slice(true, first_zeros);
    const Bytes third = h264_slice(true, first_zeros);
    const Bytes stream = stream_of({ head, second, third });

    const std::vector<AccessUnit> units = split_access_units(stream, Codec::H264);
    REQUIRE(units.size() == 3);
    REQUIRE(units[0].size == head.size());
    REQUIRE(units[1].size == second.size());
    REQUIRE(units[2].size == third.size());
    require_in_a_row(units, stream.size());
    REQUIRE(units[0].keyframe);
    REQUIRE_FALSE(units[1].keyframe);
    REQUIRE_FALSE(units[2].keyframe);
}

TEST_CASE("parameter sets, SEI and delimiters go with the picture they precede", "[unit][camera_replay]")
{
    const Bytes first = stream_of({ h264_delimiter(), h264_sps(), h264_pps(), h264_sei(), h264_idr() });
    const Bytes second = stream_of({ h264_delimiter(), h264_sei(), h264_slice() });
    const Bytes third = stream_of({ h264_sei(), h264_slice() });
    const Bytes fourth = stream_of({ h264_sps(), h264_pps(), h264_idr() });
    const Bytes stream = stream_of({ first, second, third, fourth });

    const std::vector<AccessUnit> units = split_access_units(stream, Codec::H264);
    REQUIRE(units.size() == 4);
    REQUIRE(units[0].size == first.size());
    REQUIRE(units[1].size == second.size());
    REQUIRE(units[2].size == third.size());
    REQUIRE(units[3].size == fourth.size());
    require_in_a_row(units, stream.size());
    REQUIRE(units[0].keyframe);
    REQUIRE_FALSE(units[1].keyframe);
    REQUIRE_FALSE(units[2].keyframe);
    REQUIRE(units[3].keyframe);
}

TEST_CASE("the slices of one picture, and what ends it, stay in one access unit", "[unit][camera_replay]")
{
    // Filler (12) and an end of sequence (10) follow a picture's slices and belong to it.
    const Bytes first = stream_of({ h264_sps(), h264_pps(), h264_idr(), h264_idr(false), h264_idr(false) });
    const Bytes second = stream_of({ h264_slice(), h264_slice(false), nal({ 0x0c, 0xff, 0x80 }), nal({ 0x0a }) });
    const Bytes third = stream_of({ h264_idr(), h264_idr(false) });
    const Bytes stream = stream_of({ first, second, third });

    const std::vector<AccessUnit> units = split_access_units(stream, Codec::H264);
    REQUIRE(units.size() == 3);
    REQUIRE(units[0].size == first.size());
    REQUIRE(units[1].size == second.size());
    REQUIRE(units[2].size == third.size());
    REQUIRE(units[2].keyframe);
}

TEST_CASE("an HEVC stream is split at the first slice segment of each picture", "[unit][camera_replay]")
{
    const Bytes first =
        stream_of({ hevc(HEVC_VPS), hevc(HEVC_SPS), hevc(HEVC_PPS), hevc_slice(HEVC_IDR), hevc_slice(HEVC_IDR, false) });
    // A suffix SEI and an end of sequence belong to the picture before them.
    const Bytes second = stream_of({ hevc_slice(HEVC_TRAIL), hevc(HEVC_SUFFIX_SEI), hevc(HEVC_END_OF_SEQUENCE) });
    const Bytes third = stream_of({ hevc(HEVC_DELIMITER), hevc(HEVC_PREFIX_SEI), hevc_slice(HEVC_CRA) });
    const Bytes fourth = stream_of({ hevc(HEVC_PREFIX_SEI), hevc_slice(HEVC_TRAIL), hevc_slice(HEVC_TRAIL, false) });
    const Bytes stream = stream_of({ first, second, third, fourth });

    const std::vector<AccessUnit> units = split_access_units(stream, Codec::HEVC);
    REQUIRE(units.size() == 4);
    REQUIRE(units[0].size == first.size());
    REQUIRE(units[1].size == second.size());
    REQUIRE(units[2].size == third.size());
    REQUIRE(units[3].size == fourth.size());
    require_in_a_row(units, stream.size());
    REQUIRE(units[0].keyframe);
    REQUIRE_FALSE(units[1].keyframe);
    REQUIRE(units[2].keyframe);
    REQUIRE_FALSE(units[3].keyframe);
}

TEST_CASE("an HEVC keyframe is a picture of an IRAP type", "[unit][camera_replay]")
{
    // The IRAP types are 16 to 23: the BLA, IDR and CRA pictures and two reserved ones.
    for (unsigned type = 0; type < 32; ++type)
    {
        const Bytes stream = stream_of({ hevc(HEVC_VPS), hevc(HEVC_SPS), hevc(HEVC_PPS), hevc_slice(type) });
        if (type >= 16 && type <= 23)
        {
            REQUIRE(split_access_units(stream, Codec::HEVC).front().keyframe);
        }
        else
        {
            REQUIRE_THROWS_WITH(split_access_units(stream, Codec::HEVC), ContainsSubstring("keyframe"));
        }
    }
}

TEST_CASE("the zero bytes before a start code go with what follows it", "[unit][camera_replay]")
{
    // Zero bytes before the first start code, padding between two pictures, and after the last.
    const Bytes first = stream_of({ Bytes{ 0, 0 }, h264_sps(), h264_pps(), h264_idr() });
    const Bytes second = stream_of({ Bytes{ 0, 0, 0 }, h264_slice() });
    const Bytes third = stream_of({ h264_slice(true, 2), Bytes{ 0, 0, 0, 0 } });
    const Bytes stream = stream_of({ first, second, third });

    const std::vector<AccessUnit> units = split_access_units(stream, Codec::H264);
    REQUIRE(units.size() == 3);
    REQUIRE(units[0].size == first.size());
    REQUIRE(units[1].size == second.size());
    REQUIRE(units[2].size == third.size());
    require_in_a_row(units, stream.size());
}

TEST_CASE("what follows the last picture and holds none is left out", "[unit][camera_replay]")
{
    const Bytes pictures = stream_of({ h264_sps(), h264_pps(), h264_idr(), h264_slice() });
    const Bytes stream = stream_of({ pictures, h264_sps(), h264_pps(), nal({}) });

    const std::vector<AccessUnit> units = split_access_units(stream, Codec::H264);
    REQUIRE(units.size() == 2);
    require_in_a_row(units, pictures.size());
}

TEST_CASE("a stream no camera can play is refused with the reason", "[unit][camera_replay]")
{
    REQUIRE_THROWS_WITH(split_access_units({}, Codec::H264), ContainsSubstring("is empty"));

    // No start code at all, and one that something else comes before: another kind of file.
    const Bytes text = { 'm', 'o', 'o', 'v', 0x00, 0x00, 0x02 };
    REQUIRE_THROWS_WITH(
        split_access_units(text, Codec::H264), ContainsSubstring("does not begin with an Annex-B start code"));
    const Bytes boxed = stream_of({ Bytes{ 0x00, 0x00, 0x00, 0x18, 'f', 't', 'y', 'p' }, h264_sps(), h264_idr() });
    REQUIRE_THROWS_WITH(
        split_access_units(boxed, Codec::H264), ContainsSubstring("does not begin with an Annex-B start code"));

    const Bytes parameters = stream_of({ h264_sps(), h264_pps() });
    REQUIRE_THROWS_WITH(split_access_units(parameters, Codec::H264), ContainsSubstring("holds no picture"));

    const Bytes midway = stream_of({ h264_sps(), h264_pps(), h264_slice(), h264_idr() });
    REQUIRE_THROWS_WITH(split_access_units(midway, Codec::H264), ContainsSubstring("does not begin with a keyframe"));
    REQUIRE_THROWS_AS(split_access_units(midway, Codec::H264), std::invalid_argument);
    const Bytes trailing = stream_of({ hevc(HEVC_VPS), hevc(HEVC_SPS), hevc(HEVC_PPS), hevc_slice(HEVC_TRAIL) });
    REQUIRE_THROWS_WITH(split_access_units(trailing, Codec::HEVC), ContainsSubstring("does not begin with a keyframe"));
}

TEST_CASE("a stream with further layers or views is refused, not split as more pictures", "[unit][camera_replay]")
{
    // MV-HEVC, the format of spatial video: the second view's units have nuh_layer_id 1.
    Bytes second_view = hevc_slice(HEVC_TRAIL);
    second_view[5] = 0x09;
    const Bytes spatial = stream_of(
        { hevc(HEVC_VPS), hevc(HEVC_SPS), hevc(HEVC_PPS), hevc_slice(HEVC_IDR), second_view, hevc_slice(HEVC_TRAIL) });
    REQUIRE_THROWS_WITH(
        split_access_units(spatial, Codec::HEVC), ContainsSubstring("is layered HEVC, which is not played"));

    // H.264: the prefix unit of SVC and MVC (14), a subset parameter set (15), and the slices
    // of a further view or layer (20, 21).
    for (const std::uint8_t header : { 0x6e, 0x6f, 0x74, 0x75 })
    {
        const Bytes layered =
            stream_of({ h264_sps(), h264_pps(), nal({ header, 0x80, 0x40 }), h264_idr(), h264_slice() });
        REQUIRE_THROWS_WITH(split_access_units(layered, Codec::H264), ContainsSubstring("is layered H.264"));
    }
}
