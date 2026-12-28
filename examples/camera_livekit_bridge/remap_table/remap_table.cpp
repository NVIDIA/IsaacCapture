// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/remap_table/remap_table.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <utility>

namespace camera_bridge
{

namespace
{

// The file layout, little-endian. GPU_PROCESSING.md describes it.
constexpr char kMagic[] = "ICRMAP01";
constexpr size_t kMagicBytes = sizeof(kMagic) - 1;
constexpr size_t kHeaderSizeAt = 8;
constexpr size_t kSourceWidthAt = 12;
constexpr size_t kSourceHeightAt = 16;
constexpr size_t kOutputWidthAt = 20;
constexpr size_t kOutputHeightAt = 24;
constexpr size_t kFlagsAt = 28;
constexpr size_t kHashAt = 32;
constexpr uint32_t kHeaderBytes = 48;
constexpr size_t kEntryBytes = 8;
// The largest width or height a table may name. Up to here a float holds every sample position exactly, which the
// inside test of the per-pixel functions needs, and a size fits the int they count in.
constexpr uint32_t kMaxSize = 1U << 24;
// The byte count of the largest table fits 64 bits, so it is computed unchecked.
static_assert(uint64_t{ kMaxSize } * kMaxSize <= (UINT64_MAX - kHeaderBytes) / kEntryBytes, "kMaxSize is too large");

constexpr uint8_t kVideoRangeBlack = 16;
constexpr uint8_t kFullRangeBlack = 0;
constexpr uint8_t kNeutralChroma = 128;

uint32_t read_u32(const uint8_t* p)
{
    return static_cast<uint32_t>(p[0]) | static_cast<uint32_t>(p[1]) << 8 | static_cast<uint32_t>(p[2]) << 16 |
           static_cast<uint32_t>(p[3]) << 24;
}

uint64_t read_u64(const uint8_t* p)
{
    return static_cast<uint64_t>(read_u32(p)) | static_cast<uint64_t>(read_u32(p + 4)) << 32;
}

float read_f32(const uint8_t* p)
{
    const uint32_t bits = read_u32(p);
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

void write_u32(uint8_t* p, uint32_t value)
{
    for (int i = 0; i < 4; ++i)
        p[i] = static_cast<uint8_t>(value >> (8 * i));
}

void write_u64(uint8_t* p, uint64_t value)
{
    write_u32(p, static_cast<uint32_t>(value));
    write_u32(p + 4, static_cast<uint32_t>(value >> 32));
}

void write_f32(uint8_t* p, float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    write_u32(p, bits);
}

std::string dimensions(const RemapSize& size)
{
    return std::to_string(size.width) + "x" + std::to_string(size.height);
}

bool even_and_positive(const RemapSize& size)
{
    return size.width != 0 && size.height != 0 && size.width % 2 == 0 && size.height % 2 == 0;
}

bool within_limit(const RemapSize& size)
{
    return size.width <= kMaxSize && size.height <= kMaxSize;
}

struct Header
{
    RemapSize source;
    RemapSize output;
    uint64_t hash = 0;
};

// The payload of a header read_header() accepted, in bytes.
uint64_t payload_size(const Header& header)
{
    return static_cast<uint64_t>(header.output.width) * header.output.height * kEntryBytes;
}

// The checks that need only the header. `size` is how much of the file is at hand, the whole of it or its start.
std::string read_header(const uint8_t* bytes, size_t size, const std::string& name, Header& header)
{
    if (size < kMagicBytes || std::memcmp(bytes, kMagic, kMagicBytes) != 0)
        return "'" + name + "' is not a remap table: it does not start with " + kMagic;
    const std::string file = "remap table '" + name + "'";
    if (size < kHeaderBytes)
        return file + " ends inside its header";
    const uint32_t header_bytes = read_u32(bytes + kHeaderSizeAt);
    if (header_bytes != kHeaderBytes)
        return file + " has a header of " + std::to_string(header_bytes) + " bytes, and this reader knows the " +
               std::to_string(kHeaderBytes) + "-byte one";
    if (read_u32(bytes + kFlagsAt) != 0)
        return file + " has flags this reader does not know";
    header.source = { read_u32(bytes + kSourceWidthAt), read_u32(bytes + kSourceHeightAt) };
    header.output = { read_u32(bytes + kOutputWidthAt), read_u32(bytes + kOutputHeightAt) };
    if (!even_and_positive(header.source) || !even_and_positive(header.output))
        return file + " has a zero or odd size (source " + dimensions(header.source) + ", output " +
               dimensions(header.output) + ")";
    if (!within_limit(header.source) || !within_limit(header.output))
        return file + " has a size above " + std::to_string(kMaxSize) + " (source " + dimensions(header.source) +
               ", output " + dimensions(header.output) + ")";
    header.hash = read_u64(bytes + kHashAt);
    return {};
}

// The chroma plane of an NV12 picture: half its size each way. The chroma table is clamped to this plane and the
// sampler tests against it, so both take it from here.
RemapSize chroma_plane(const RemapSize& picture)
{
    return { picture.width / 2, picture.height / 2 };
}

// `position` moved onto an axis of `samples` sample positions, 0 to samples - 1. Comparisons and no arithmetic, so a
// position already on the axis comes back bit for bit.
float clamped_to_axis(float position, uint32_t samples)
{
    const float last = static_cast<float>(samples) - 1.0F;
    if (position < 0.0F)
        return 0.0F;
    return position > last ? last : position;
}

} // namespace

std::string remap_table_name(const std::string& path)
{
    // The last component, also of a path that ends in slashes.
    const auto last = path.find_last_not_of('/');
    if (last == std::string::npos)
        return path;
    const auto slash = path.find_last_of('/', last);
    const auto first = slash == std::string::npos ? 0 : slash + 1;
    return path.substr(first, last - first + 1);
}

uint64_t remap_table_hash(const uint8_t* bytes, size_t size)
{
    uint64_t hash = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < size; ++i)
    {
        hash ^= bytes[i];
        hash *= 0x100000001b3ULL;
    }
    return hash;
}

std::vector<uint8_t> encode_remap_table(const RemapSize& source,
                                        const RemapSize& output,
                                        const std::vector<RemapEntry>& luma)
{
    std::vector<uint8_t> bytes(kHeaderBytes + luma.size() * kEntryBytes, 0);
    std::memcpy(bytes.data(), kMagic, kMagicBytes);
    write_u32(bytes.data() + kHeaderSizeAt, kHeaderBytes);
    write_u32(bytes.data() + kSourceWidthAt, source.width);
    write_u32(bytes.data() + kSourceHeightAt, source.height);
    write_u32(bytes.data() + kOutputWidthAt, output.width);
    write_u32(bytes.data() + kOutputHeightAt, output.height);
    uint8_t* payload = bytes.data() + kHeaderBytes;
    for (size_t i = 0; i < luma.size(); ++i)
    {
        write_f32(payload + i * kEntryBytes, luma[i].sx);
        write_f32(payload + i * kEntryBytes + 4, luma[i].sy);
    }
    write_u64(bytes.data() + kHashAt, remap_table_hash(payload, luma.size() * kEntryBytes));
    return bytes;
}

std::string decode_remap_table(const uint8_t* bytes, size_t size, const std::string& name, RemapTable& table)
{
    Header header;
    const std::string refused = read_header(bytes, size, name, header);
    if (!refused.empty())
        return refused;
    const std::string file = "remap table '" + name + "'";
    const size_t payload_bytes = size - kHeaderBytes;
    if (payload_bytes != payload_size(header))
        return file + " is " + std::to_string(size) + " bytes, which is not the length of a " +
               dimensions(header.output) + " table";
    const uint8_t* payload = bytes + kHeaderBytes;
    if (remap_table_hash(payload, payload_bytes) != header.hash)
        return file + " is damaged: its payload does not match its hash";

    std::vector<RemapEntry> luma(payload_bytes / kEntryBytes);
    for (size_t i = 0; i < luma.size(); ++i)
        luma[i] = { read_f32(payload + i * kEntryBytes), read_f32(payload + i * kEntryBytes + 4) };
    table.source = header.source;
    table.output = header.output;
    table.chroma = derive_chroma_table(header.source, header.output, luma);
    table.luma = std::move(luma);
    return {};
}

std::string load_remap_table(const std::string& path, RemapTable& table)
{
    const std::string name = remap_table_name(path);
    const std::string unopened = "cannot open remap table '" + name + "'";
    // Asked before the open: opening a named pipe waits for a writer, which would hold the bridge's start.
    std::error_code error;
    const std::filesystem::file_status status = std::filesystem::status(path, error);
    if (!std::filesystem::exists(status))
        return unopened;
    if (!std::filesystem::is_regular_file(status))
        return "remap table '" + name + "' is not a regular file";
    std::ifstream file(path, std::ios::binary);
    if (!file)
        return unopened;
    const std::string unreadable = "cannot read remap table '" + name + "'";
    // The header first, then no further than one piece past the length it gives: a wrong file, a device or a
    // directory is refused without being read whole, and no size a file merely claims is allocated.
    std::vector<uint8_t> bytes(kHeaderBytes);
    file.read(reinterpret_cast<char*>(bytes.data()), kHeaderBytes);
    bytes.resize(static_cast<size_t>(file.gcount()));
    Header header;
    const std::string refused = read_header(bytes.data(), bytes.size(), name, header);
    if (!refused.empty())
        return file.bad() ? unreadable : refused;
    const uint64_t expected = kHeaderBytes + payload_size(header);
    // The file's own length before its payload is buffered, so a header that names more than the file holds costs
    // no read. The loop keeps its own bound for a file that changes while it is read.
    const std::uintmax_t length = std::filesystem::file_size(path, error);
    if (!error && length != expected)
        return "remap table '" + name + "' is " + std::to_string(length) + " bytes, which is not the length of a " +
               dimensions(header.output) + " table";
    std::array<char, 1 << 16> piece{};
    while (file && bytes.size() <= expected)
    {
        file.read(piece.data(), static_cast<std::streamsize>(piece.size()));
        bytes.insert(bytes.end(), piece.data(), piece.data() + file.gcount());
    }
    if (file.bad())
        return unreadable;
    if (file)
        return "remap table '" + name + "' is longer than a " + dimensions(header.output) + " table";
    return decode_remap_table(bytes.data(), bytes.size(), name, table);
}

RemapEntry derive_chroma_entry(const RemapSize& source, const RemapEntry& upper, const RemapEntry& lower)
{
    const int width = static_cast<int>(source.width);
    const int height = static_cast<int>(source.height);
    if (!remap_inside(upper.sx, upper.sy, width, height) || !remap_inside(lower.sx, lower.sy, width, height))
    {
        const float none = std::numeric_limits<float>::quiet_NaN();
        return { none, none };
    }
    const float sx = 0.5F * (upper.sx + lower.sx);
    const float sy = 0.5F * (upper.sy + lower.sy);
    const RemapSize plane = chroma_plane(source);
    // Halving sy alone is a quarter of a chroma row off: chroma row j sits at luma row 2j + 0.5.
    return { clamped_to_axis(0.5F * sx, plane.width), clamped_to_axis(0.5F * (sy - 0.5F), plane.height) };
}

std::vector<RemapEntry> derive_chroma_table(const RemapSize& source,
                                            const RemapSize& output,
                                            const std::vector<RemapEntry>& luma)
{
    const size_t width = output.width;
    const size_t chroma_width = chroma_plane(output).width;
    const size_t chroma_height = chroma_plane(output).height;
    if (luma.size() != width * output.height)
        return {};
    std::vector<RemapEntry> chroma(chroma_width * chroma_height);
    for (size_t cy = 0; cy < chroma_height; ++cy)
        for (size_t cx = 0; cx < chroma_width; ++cx)
            chroma[cy * chroma_width + cx] =
                derive_chroma_entry(source, luma[2 * cy * width + 2 * cx], luma[(2 * cy + 1) * width + 2 * cx]);
    return chroma;
}

RemapJobs remap_nv12_jobs(const RemapTableView& table,
                          const RemapPlanes& source,
                          const RemapPlanesOut& destination,
                          bool full_range)
{
    RemapJobs jobs;
    jobs.luma.table = table.luma;
    jobs.luma.src = source.y;
    jobs.luma.src_pitch = source.y_pitch;
    jobs.luma.src_width = static_cast<int>(table.source.width);
    jobs.luma.src_height = static_cast<int>(table.source.height);
    jobs.luma.dst = destination.y;
    jobs.luma.dst_pitch = destination.y_pitch;
    jobs.luma.dst_width = static_cast<int>(table.output.width);
    jobs.luma.dst_height = static_cast<int>(table.output.height);
    jobs.luma.fill = full_range ? kFullRangeBlack : kVideoRangeBlack;

    jobs.chroma.table = table.chroma;
    jobs.chroma.src = source.uv;
    jobs.chroma.src_pitch = source.uv_pitch;
    jobs.chroma.src_width = static_cast<int>(chroma_plane(table.source).width);
    jobs.chroma.src_height = static_cast<int>(chroma_plane(table.source).height);
    jobs.chroma.dst = destination.uv;
    jobs.chroma.dst_pitch = destination.uv_pitch;
    jobs.chroma.dst_width = static_cast<int>(chroma_plane(table.output).width);
    jobs.chroma.dst_height = static_cast<int>(chroma_plane(table.output).height);
    jobs.chroma.fill = kNeutralChroma;
    return jobs;
}

void remap_nv12_reference(const RemapTable& table,
                          const RemapPlanes& source,
                          const RemapPlanesOut& destination,
                          bool full_range)
{
    const RemapJobs jobs = remap_nv12_jobs(
        { table.luma.data(), table.chroma.data(), table.source, table.output }, source, destination, full_range);
    for (int y = 0; y < jobs.luma.dst_height; ++y)
        for (int x = 0; x < jobs.luma.dst_width; ++x)
            remap_luma_pixel(jobs.luma, x, y);
    for (int cy = 0; cy < jobs.chroma.dst_height; ++cy)
        for (int cx = 0; cx < jobs.chroma.dst_width; ++cx)
            remap_chroma_pixel(jobs.chroma, cx, cy);
}

} // namespace camera_bridge
