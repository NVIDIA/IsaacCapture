// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The remap table file and the CPU reference of the rectify step. No CUDA device is needed: the reference runs the
// per-pixel functions the kernels call.

#include <remap_table/remap_table.hpp>
#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

namespace
{

using camera_bridge::RemapEntry;
using camera_bridge::RemapSize;
using camera_bridge::RemapTable;

int g_failures = 0;

void check(bool condition, const std::string& what)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << what << "\n";
        ++g_failures;
    }
}

constexpr uint8_t kPad = 0xEE;
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

// A host NV12 picture whose rows are longer than the picture. Every byte starts as kPad, which no test picture or
// fill uses, so an unwritten byte and a touched padding byte both show.
struct Picture
{
    RemapSize size;
    size_t pitch;
    std::vector<uint8_t> y;
    std::vector<uint8_t> uv;

    Picture(const RemapSize& s, size_t padding)
        : size(s), pitch(s.width + padding), y(pitch * s.height, kPad), uv(pitch * (s.height / 2), kPad)
    {
    }
    camera_bridge::RemapPlanes in() const
    {
        return { y.data(), uv.data(), pitch, pitch };
    }
    camera_bridge::RemapPlanesOut out()
    {
        return { y.data(), uv.data(), pitch, pitch };
    }
    uint8_t& luma(uint32_t x, uint32_t row)
    {
        return y[row * pitch + x];
    }
    uint8_t& u(uint32_t cx, uint32_t cy)
    {
        return uv[cy * pitch + 2 * cx];
    }
    uint8_t& v(uint32_t cx, uint32_t cy)
    {
        return uv[cy * pitch + 2 * cx + 1];
    }
    bool padding_intact() const
    {
        for (uint32_t row = 0; row < size.height; ++row)
            for (size_t x = size.width; x < pitch; ++x)
                if (y[row * pitch + x] != kPad)
                    return false;
        for (uint32_t row = 0; row < size.height / 2; ++row)
            for (size_t x = size.width; x < pitch; ++x)
                if (uv[row * pitch + x] != kPad)
                    return false;
        return true;
    }
    bool fully_written() const
    {
        for (uint32_t row = 0; row < size.height; ++row)
            for (uint32_t x = 0; x < size.width; ++x)
                if (y[row * pitch + x] == kPad)
                    return false;
        for (uint32_t row = 0; row < size.height / 2; ++row)
            for (uint32_t x = 0; x < size.width; ++x)
                if (uv[row * pitch + x] == kPad)
                    return false;
        return true;
    }
};

// Structure in both planes, every value below kPad.
Picture pattern(const RemapSize& size, size_t padding)
{
    Picture picture(size, padding);
    for (uint32_t row = 0; row < size.height; ++row)
        for (uint32_t x = 0; x < size.width; ++x)
            picture.luma(x, row) = static_cast<uint8_t>((x * 7 + row * 13 + 3) % 200);
    for (uint32_t cy = 0; cy < size.height / 2; ++cy)
        for (uint32_t cx = 0; cx < size.width / 2; ++cx)
        {
            picture.u(cx, cy) = static_cast<uint8_t>(20 + (cx * 5 + cy * 3) % 180);
            picture.v(cx, cy) = static_cast<uint8_t>(30 + (cx * 11 + cy * 17) % 170);
        }
    return picture;
}

using Mapping = std::function<RemapEntry(uint32_t, uint32_t)>;

std::vector<RemapEntry> entries(const RemapSize& output, const Mapping& mapping)
{
    std::vector<RemapEntry> luma;
    for (uint32_t row = 0; row < output.height; ++row)
        for (uint32_t x = 0; x < output.width; ++x)
            luma.push_back(mapping(x, row));
    return luma;
}

// Every table a test samples through has been written and read back, so the reader is on the path.
RemapTable table_of(const RemapSize& source, const RemapSize& output, const Mapping& mapping)
{
    const std::vector<uint8_t> bytes = camera_bridge::encode_remap_table(source, output, entries(output, mapping));
    RemapTable table;
    const std::string refused = camera_bridge::decode_remap_table(bytes.data(), bytes.size(), "test.icrmap", table);
    check(refused.empty(), "a written table is read back: " + refused);
    return table;
}

RemapEntry identity(uint32_t x, uint32_t row)
{
    return { static_cast<float>(x), static_cast<float>(row) };
}

bool same(const RemapEntry& entry, float sx, float sy)
{
    return entry.sx == sx && entry.sy == sy;
}

uint64_t hash_of(const std::string& text)
{
    return camera_bridge::remap_table_hash(reinterpret_cast<const uint8_t*>(text.data()), text.size());
}

// A 2x2 table for a 4x4 source, byte by byte as the format lays it out: entries (0, 0), (1.5, 0), (0, 2.25), (3, 3).
const std::vector<uint8_t> kLiteralFile = {
    'I',  'C',  'R',  'M',  'A',  'P',  '0',  '1', // magic
    0x30, 0x00, 0x00, 0x00, // header size 48
    0x04, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, // source 4x4
    0x02, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, // output 2x2
    0x00, 0x00, 0x00, 0x00, // flags
    0xE8, 0x92, 0x47, 0x21, 0xCB, 0x51, 0xA0, 0xC8, // FNV-1a 64 of the payload, 0xC8A051CB214792E8
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // reserved
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // (0, 0)
    0x00, 0x00, 0xC0, 0x3F, 0x00, 0x00, 0x00, 0x00, // (1.5, 0)
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x40, // (0, 2.25)
    0x00, 0x00, 0x40, 0x40, 0x00, 0x00, 0x40, 0x40, // (3, 3)
};

void test_hash()
{
    // Published FNV-1a 64-bit test vectors.
    check(hash_of("") == 0xcbf29ce484222325ULL, "the hash of nothing is the offset basis");
    check(hash_of("a") == 0xaf63dc4c8601ec8cULL, "the hash of 'a'");
    check(hash_of("foobar") == 0x85944171f73967e8ULL, "the hash of 'foobar'");
}

void test_literal_file()
{
    RemapTable table;
    const std::string refused =
        camera_bridge::decode_remap_table(kLiteralFile.data(), kLiteralFile.size(), "literal.icrmap", table);
    check(refused.empty(), "the literal file is read: " + refused);
    check(table.source == RemapSize{ 4, 4 } && table.output == RemapSize{ 2, 2 }, "the literal file's sizes");
    check(table.luma.size() == 4 && same(table.luma[0], 0.0F, 0.0F) && same(table.luma[1], 1.5F, 0.0F) &&
              same(table.luma[2], 0.0F, 2.25F) && same(table.luma[3], 3.0F, 3.0F),
          "the literal file's entries");
    // The one chroma sample: the mean of (0, 0) and (0, 2.25) is luma (0, 1.125), chroma (0, (1.125 - 0.5) / 2).
    check(table.chroma.size() == 1 && same(table.chroma[0], 0.0F, 0.3125F), "the literal file's chroma entry");
    check(camera_bridge::encode_remap_table(table.source, table.output, table.luma) == kLiteralFile,
          "the writer produces the literal file");
}

// The refusal for `bytes`, checked to be one sentence that names the file and to leave the table alone.
std::string refusal(const std::vector<uint8_t>& bytes, const std::string& expected_word)
{
    RemapTable table;
    table.source = { 2, 2 };
    const std::string reason = camera_bridge::decode_remap_table(bytes.data(), bytes.size(), "cam.icrmap", table);
    check(!reason.empty(), "refused: " + expected_word);
    check(reason.find("'cam.icrmap'") != std::string::npos, "the refusal names the file: " + reason);
    check(reason.find(expected_word) != std::string::npos, "the refusal says '" + expected_word + "': " + reason);
    check(reason.find('\n') == std::string::npos && reason.size() < 140, "the refusal is one short sentence: " + reason);
    check(table.source == RemapSize{ 2, 2 } && table.luma.empty(), "a refusal leaves the table unchanged");
    return reason;
}

void put_u32(std::vector<uint8_t>& bytes, size_t at, uint32_t value)
{
    for (int i = 0; i < 4; ++i)
        bytes[at + i] = static_cast<uint8_t>(value >> (8 * i));
}

// The largest width or height a table may name.
constexpr uint32_t kLimit = 1U << 24;

void test_refusals()
{
    const RemapSize source{ 8, 6 };
    const RemapSize output{ 4, 2 };
    const std::vector<uint8_t> good = camera_bridge::encode_remap_table(source, output, entries(output, identity));
    RemapTable table;
    check(camera_bridge::decode_remap_table(good.data(), good.size(), "cam.icrmap", table).empty(), "a good file");

    refusal({}, "not a remap table");
    refusal({ 'I', 'C', 'R' }, "not a remap table");
    std::vector<uint8_t> bad = good;
    bad[7] = '2';
    refusal(bad, "not a remap table");
    refusal(std::vector<uint8_t>(good.begin(), good.begin() + 20), "header");

    bad = good;
    bad[8] = 56;
    refusal(bad, "header of 56 bytes");
    bad = good;
    bad[28] = 1;
    refusal(bad, "flags");

    // Offsets of the four sizes: each refused when zero, when odd and when above the limit.
    for (const size_t at : { 12, 16, 20, 24 })
    {
        bad = good;
        bad[at] = 0;
        refusal(bad, "zero or odd");
        bad = good;
        bad[at] = static_cast<uint8_t>(good[at] + 1);
        refusal(bad, "zero or odd");
        // The first even size above the limit, the first an int cannot hold, and the largest even one.
        for (const uint32_t above : { kLimit + 2, 1U << 31, 0xFFFFFFFEU })
        {
            bad = good;
            put_u32(bad, at, above);
            refusal(bad, "above 16777216");
        }
    }
    // The limit itself is a size: a source that large is read, and an identity's chroma entries come out as they
    // do for any source.
    bad = good;
    put_u32(bad, 12, kLimit);
    put_u32(bad, 16, kLimit);
    RemapTable largest;
    const std::string at_limit = camera_bridge::decode_remap_table(bad.data(), bad.size(), "cam.icrmap", largest);
    check(at_limit.empty() && largest.source == RemapSize{ kLimit, kLimit },
          "a source at the limit is read: " + at_limit);
    check(largest.chroma.size() == 2 && same(largest.chroma[0], 0.0F, 0.0F) && same(largest.chroma[1], 1.0F, 0.0F),
          "a source at the limit gives the identity's chroma entries");
    // At the limit a float still holds every position, so the last sample is inside and the next one is not.
    const int limit = static_cast<int>(kLimit);
    const float last = static_cast<float>(kLimit - 1);
    const float past = static_cast<float>(kLimit);
    check(camera_bridge::remap_inside(last, last, limit, limit), "the last sample of a plane at the limit is inside");
    check(!camera_bridge::remap_inside(past, 0.0F, limit, limit) && !camera_bridge::remap_inside(0.0F, past, limit, limit),
          "one past the last sample of a plane at the limit is outside");

    bad = good;
    bad.pop_back();
    refusal(bad, "length");
    bad = good;
    bad.push_back(0);
    refusal(bad, "length");
    bad = good;
    bad.resize(good.size() + 8, 0);
    refusal(bad, "length");
    // An output size the payload does not hold, with every size still even.
    refusal(camera_bridge::encode_remap_table(source, { 4, 4 }, entries(output, identity)), "length");
    // The largest output a header may name, over this payload.
    bad = good;
    put_u32(bad, 20, kLimit);
    put_u32(bad, 24, kLimit);
    refusal(bad, "length");

    bad = good;
    bad[48 + 5] ^= 0x01;
    refusal(bad, "hash");
    bad = good;
    bad[32] ^= 0x80;
    refusal(bad, "hash");
}

void test_files()
{
    const char* base = std::getenv("TMPDIR");
    std::string directory = std::string(base != nullptr && *base != '\0' ? base : "/tmp") + "/remap_table_XXXXXX";
    if (mkdtemp(directory.data()) == nullptr)
    {
        check(false, "cannot make a scratch directory");
        return;
    }
    const std::string name = "camera,left=1:a.icrmap";
    const std::string path = directory + "/" + name;
    const RemapSize source{ 8, 6 };
    const RemapSize output{ 4, 2 };
    const std::vector<uint8_t> bytes = camera_bridge::encode_remap_table(source, output, entries(output, identity));
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()), bytes.size());

    RemapTable table;
    const std::string refused = camera_bridge::load_remap_table(path, table);
    check(refused.empty(), "a file is loaded: " + refused);
    check(table.source == source && table.output == output && table.luma.size() == 8 && table.chroma.size() == 2,
          "the loaded table's sizes");
    // The checks below index the loaded table and compare later refusals with it.
    if (!refused.empty() || table.luma.size() != 8)
    {
        std::remove(path.c_str());
        rmdir(directory.c_str());
        return;
    }
    check(same(table.luma[5], 1.0F, 1.0F), "the loaded table's entries");
    check(camera_bridge::remap_table_name(path) == name && camera_bridge::remap_table_name(name) == name,
          "a refusal's name for a file is its base name");
    check(camera_bridge::remap_table_name("/tables/head/") == "head" && camera_bridge::remap_table_name("/") == "/" &&
              camera_bridge::remap_table_name("").empty(),
          "a path that ends in a slash is named by its last component");

    // A refused file leaves the table as it was, and the sentence names the base name without the directory.
    const auto refused_file = [&](const std::vector<uint8_t>& content, const std::string& expected_word)
    {
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(content.data()), content.size());
        const std::string reason = camera_bridge::load_remap_table(path, table);
        check(reason.find(expected_word) != std::string::npos, "a file refused for its " + expected_word + ": " + reason);
        check(reason.find("'" + name + "'") != std::string::npos && reason.find(directory) == std::string::npos,
              "the refusal names the base name and not the directory: " + reason);
        check(table.output == output && table.luma.size() == 8, "a refused file leaves the table unchanged");
    };
    std::vector<uint8_t> changed = bytes;
    changed[48] ^= 0x01;
    refused_file(changed, "hash");
    changed = bytes;
    changed.resize(bytes.size() - 16);
    refused_file(changed, "length");
    changed = bytes;
    changed.resize(bytes.size() + 8, 0);
    refused_file(changed, "length");
    // Far more bytes than the sizes account for.
    changed = bytes;
    changed.resize(bytes.size() + 300000, 0);
    refused_file(changed, "is 300112 bytes, which is not the length of a 4x2 table");
    changed.assign(300000, 0x55);
    refused_file(changed, "not a remap table");
    changed.assign(bytes.begin(), bytes.begin() + 30);
    refused_file(changed, "header");
    // A source size an int cannot hold.
    changed = bytes;
    put_u32(changed, 12, 1U << 31);
    refused_file(changed, "above 16777216");
    // The largest output a header may name, in a file that ends after this payload.
    changed = bytes;
    put_u32(changed, 20, kLimit);
    put_u32(changed, 24, kLimit);
    refused_file(changed, "length");

    // A table several times the size the loader reads at once.
    const RemapSize large{ 256, 128 };
    const std::vector<uint8_t> long_file = camera_bridge::encode_remap_table(large, large, entries(large, identity));
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(long_file.data()), long_file.size());
    const std::string large_refused = camera_bridge::load_remap_table(path, table);
    check(large_refused.empty() && table.output == large && table.luma.size() == 256 * 128 &&
              same(table.luma.back(), 255.0F, 127.0F) && same(table.chroma.back(), 127.0F, 63.0F),
          "a large file is loaded whole: " + large_refused);

    std::remove(path.c_str());
    const std::string missing = camera_bridge::load_remap_table(path, table);
    check(missing == "cannot open remap table '" + name + "'", "a missing file is refused: " + missing);
    for (const std::string& not_a_file : { directory, directory + "/" })
    {
        const std::string reason = camera_bridge::load_remap_table(not_a_file, table);
        check(!reason.empty() && reason.find('/') == std::string::npos, "a directory is refused by its name: " + reason);
    }

    // A named pipe nobody writes to. Opening it would wait for ever, so the alarm ends a reader that tries.
    if (mkfifo(path.c_str(), 0600) == 0)
    {
        alarm(10);
        const std::string pipe = camera_bridge::load_remap_table(path, table);
        alarm(0);
        check(pipe == "remap table '" + name + "' is not a regular file", "a named pipe is refused unopened: " + pipe);
        std::remove(path.c_str());
    }
    else
        check(false, "cannot make a named pipe");
    rmdir(directory.c_str());
}

void test_chroma_derivation()
{
    const RemapSize source{ 16, 16 };
    const RemapSize output{ 8, 6 };
    const auto unchanged = camera_bridge::derive_chroma_table(output, output, entries(output, identity));
    bool exact = unchanged.size() == 12;
    for (uint32_t cy = 0; exact && cy < 3; ++cy)
        for (uint32_t cx = 0; cx < 4; ++cx)
            exact = exact && same(unchanged[cy * 4 + cx], static_cast<float>(cx), static_cast<float>(cy));
    check(exact, "an identity luma table gives an identity chroma table, with no quarter-row offset");

    // Luma (x/2 + 3, y/2 + 2): chroma sample (cx, cy) averages (cx + 3, cy + 2) and (cx + 3, cy + 2.5), which is
    // luma (cx + 3, cy + 2.25) and chroma ((cx + 3) / 2, (cy + 1.75) / 2).
    const auto scaled =
        camera_bridge::derive_chroma_table(source, output,
                                           entries(output,
                                                   [](uint32_t x, uint32_t row) {
                                                       return RemapEntry{ 0.5F * x + 3.0F, 0.5F * row + 2.0F };
                                                   }));
    exact = scaled.size() == 12;
    for (uint32_t cy = 0; exact && cy < 3; ++cy)
        for (uint32_t cx = 0; cx < 4; ++cx)
            exact = exact && same(scaled[cy * 4 + cx], 0.5F * cx + 1.5F, 0.5F * cy + 0.875F);
    check(exact, "the chroma entry is the mean of its two luma entries in chroma coordinates");

    // Either luma entry of a pair naming no source pixel makes the chroma entry name none.
    const auto mapping = [](uint32_t x, uint32_t row)
    {
        if (x == 0 && row == 0)
            return RemapEntry{ -0.5F, 0.0F }; // the upper entry of chroma (0, 0)
        if (x == 2 && row == 1)
            return RemapEntry{ 2.0F, kNaN }; // the lower entry of chroma (1, 0)
        if (x == 4 && row == 1)
            return RemapEntry{ 16.0F, 1.0F }; // one past the last source column
        if (x == 1 || x == 3)
            return RemapEntry{ kNaN, kNaN }; // odd columns take no part in chroma
        return identity(x, row);
    };
    const auto holes = camera_bridge::derive_chroma_table(source, output, entries(output, mapping));
    check(std::isnan(holes[0].sx) && std::isnan(holes[0].sy), "an outside upper entry gives no chroma source");
    check(std::isnan(holes[1].sx) && std::isnan(holes[1].sy), "a NaN lower entry gives no chroma source");
    check(std::isnan(holes[2].sx) && std::isnan(holes[2].sy), "an entry past the last column gives no chroma source");
    check(same(holes[3], 3.0F, 0.0F) && same(holes[4], 0.0F, 1.0F), "the other chroma entries are kept");

    check(camera_bridge::derive_chroma_table(source, output, std::vector<RemapEntry>(5)).empty(),
          "a luma table of the wrong length gives no chroma table");
}

bool names_none(const RemapEntry& entry)
{
    return std::isnan(entry.sx) && std::isnan(entry.sy);
}

// The chroma entry at the source's borders. The source chroma plane spans luma columns 0 to width - 2 and luma rows
// 0.5 to height - 1.5, so a luma position on the right, top or bottom border lies past the plane's last sample.
void test_chroma_entry()
{
    const RemapSize source{ 16, 12 };
    const float last_column = 7.0F;
    const float last_row = 5.0F;
    // Both luma entries at (sx, sy), which is chroma (sx / 2, (sy - 0.5) / 2) before the clamp.
    const auto at = [&source](float sx, float sy) {
        return camera_bridge::derive_chroma_entry(source, { sx, sy }, { sx, sy });
    };
    check(same(at(0.0F, 6.5F), 0.0F, 3.0F), "the left border is the first chroma column");
    check(same(at(15.0F, 6.5F), last_column, 3.0F), "the right border, half a sample past the last column, reads it");
    check(same(at(8.0F, 0.0F), 4.0F, 0.0F), "the top border, a quarter of a sample above the first row, reads it");
    check(same(at(8.0F, 11.0F), 4.0F, last_row), "the bottom border, a quarter of a sample below the last row, reads it");
    check(same(at(0.0F, 0.0F), 0.0F, 0.0F) && same(at(15.0F, 0.0F), last_column, 0.0F) &&
              same(at(0.0F, 11.0F), 0.0F, last_row) && same(at(15.0F, 11.0F), last_column, last_row),
          "the corners of the source read the corners of the chroma plane");
    check(same(at(14.0F, 0.5F), last_column, 0.0F) && same(at(14.0F, 10.5F), last_column, last_row) &&
              same(at(13.5F, 1.0F), 6.75F, 0.25F) && same(at(13.5F, 10.0F), 6.75F, 4.75F),
          "positions on and next to the plane's last samples are kept");

    const RemapEntry inside{ 8.0F, 6.0F };
    bool none = true;
    for (const RemapEntry& outside : { RemapEntry{ -0.25F, 6.0F }, RemapEntry{ 15.25F, 6.0F }, RemapEntry{ 8.0F, -0.25F },
                                       RemapEntry{ 8.0F, 11.25F }, RemapEntry{ kNaN, 6.0F }, RemapEntry{ 8.0F, kInf } })
        none = none && names_none(camera_bridge::derive_chroma_entry(source, outside, inside)) &&
               names_none(camera_bridge::derive_chroma_entry(source, inside, outside)) &&
               names_none(camera_bridge::derive_chroma_entry(source, outside, outside));
    check(none, "a luma entry past any border, or not finite, leaves the chroma sample without a source");

    // Quarter-pixel luma positions over the whole source, each paired with a second entry up to a pixel away. The
    // position before the clamp is written out here; the sizes are those the sampler tests an entry against.
    const camera_bridge::RemapJobs jobs =
        camera_bridge::remap_nv12_jobs({ nullptr, nullptr, source, source }, {}, {}, false);
    int kept = 0;
    int moved = 0;
    bool kept_exactly = true;
    bool moved_to_nearest = true;
    bool accepted = true;
    for (int row = 0; row <= 44; ++row)
        for (int column = 0; column <= 60; ++column)
            for (const RemapEntry& step :
                 { RemapEntry{ 0.0F, 0.0F }, RemapEntry{ 0.25F, 0.5F }, RemapEntry{ -0.5F, 1.0F } })
            {
                const RemapEntry upper{ 0.25F * static_cast<float>(column), 0.25F * static_cast<float>(row) };
                const RemapEntry lower{ upper.sx + step.sx, upper.sy + step.sy };
                if (!camera_bridge::remap_inside(lower.sx, lower.sy, 16, 12))
                    continue;
                const RemapEntry entry = camera_bridge::derive_chroma_entry(source, upper, lower);
                const float x = 0.5F * (0.5F * (upper.sx + lower.sx));
                const float y = 0.5F * (0.5F * (upper.sy + lower.sy) - 0.5F);
                accepted = accepted && camera_bridge::remap_inside(
                                           entry.sx, entry.sy, jobs.chroma.src_width, jobs.chroma.src_height);
                if (x >= 0.0F && x <= last_column && y >= 0.0F && y <= last_row)
                {
                    ++kept;
                    kept_exactly = kept_exactly && same(entry, x, y);
                    continue;
                }
                ++moved;
                moved_to_nearest =
                    moved_to_nearest &&
                    same(entry, std::min(std::max(x, 0.0F), last_column), std::min(std::max(y, 0.0F), last_row)) &&
                    std::abs(entry.sx - x) <= 0.5F && std::abs(entry.sy - y) <= 0.25F;
            }
    check(kept > 0 && kept_exactly, "a position already in the chroma plane is not moved");
    check(moved > 0 && moved_to_nearest,
          "a position past the chroma plane moves to the nearest sample, at most half a sample across and a quarter down");
    check(accepted, "the sampler's own test accepts every entry derived from two luma entries inside the source");
}

// What the step writes at the source's borders: the edge chroma sample, repeated, wherever both luma entries of a
// chroma sample are picture.
void test_chroma_edges()
{
    const RemapSize source_size{ 16, 16 };
    Picture source(source_size, 3);
    std::fill(source.y.begin(), source.y.end(), 77);
    // U tells the chroma column and V the chroma row; neither is ever the fill's 128, nor is a blend used below.
    const auto u_of = [](uint32_t cx) { return static_cast<uint8_t>(40 + 10 * cx); };
    const auto v_of = [](uint32_t cy) { return static_cast<uint8_t>(50 + 20 * cy); };
    for (uint32_t cy = 0; cy < 8; ++cy)
        for (uint32_t cx = 0; cx < 8; ++cx)
        {
            source.u(cx, cy) = u_of(cx);
            source.v(cx, cy) = v_of(cy);
        }
    // A 2x2 output, so one chroma sample: its upper luma entries read `upper` and its lower ones `lower`. The bytes
    // are the two luma rows, then U and V.
    const auto bytes_of = [&](const RemapEntry& upper, const RemapEntry& lower)
    {
        Picture result({ 2, 2 }, 1);
        const auto mapping = [&](uint32_t, uint32_t row) { return row == 0 ? upper : lower; };
        camera_bridge::remap_nv12_reference(table_of(source_size, { 2, 2 }, mapping), source.in(), result.out(), false);
        return std::vector<uint8_t>{ result.luma(0, 0), result.luma(0, 1), result.u(0, 0), result.v(0, 0) };
    };
    const auto bytes_at = [&](float sx, float sy) { return bytes_of({ sx, sy }, { sx, sy }); };
    const auto picture = [](uint8_t u, uint8_t v) { return std::vector<uint8_t>{ 77, 77, u, v }; };
    // V where luma row 8 falls, chroma row 3.75: a quarter of row 3's 110 and three quarters of row 4's 130.
    const uint8_t v_middle = 125;

    check(bytes_at(8.0F, 0.0F) == picture(u_of(4), v_of(0)) && bytes_at(8.0F, 0.25F) == picture(u_of(4), v_of(0)),
          "top border: chroma repeats the first chroma row");
    check(bytes_at(8.0F, 15.0F) == picture(u_of(4), v_of(7)) && bytes_at(8.0F, 14.75F) == picture(u_of(4), v_of(7)),
          "bottom border: chroma repeats the last chroma row");
    check(bytes_at(15.0F, 8.0F) == picture(u_of(7), v_middle) && bytes_at(14.5F, 8.0F) == picture(u_of(7), v_middle),
          "right border: chroma repeats the last chroma column");
    check(bytes_at(0.0F, 8.0F) == picture(u_of(0), v_middle), "left border: chroma is the first chroma column");
    check(bytes_at(0.0F, 0.0F) == picture(u_of(0), v_of(0)) && bytes_at(15.0F, 0.0F) == picture(u_of(7), v_of(0)) &&
              bytes_at(0.0F, 15.0F) == picture(u_of(0), v_of(7)) && bytes_at(15.0F, 15.0F) == picture(u_of(7), v_of(7)),
          "corners: chroma repeats the corner chroma sample");

    const std::vector<uint8_t> fill{ 16, 16, 128, 128 };
    check(bytes_at(-0.25F, 8.0F) == fill && bytes_at(15.25F, 8.0F) == fill && bytes_at(8.0F, -0.25F) == fill &&
              bytes_at(8.0F, 15.25F) == fill,
          "past any border both planes take the fill");
    check(bytes_of({ 8.0F, 15.0F }, { 8.0F, 15.5F }) == std::vector<uint8_t>{ 77, 16, 128, 128 } &&
              bytes_of({ 15.5F, 8.0F }, { 15.0F, 8.0F }) == std::vector<uint8_t>{ 16, 77, 128, 128 },
          "one luma entry past the border: its partner is sampled and their chroma sample takes the fill");
}

// A view that reaches every border of the source and names a source pixel everywhere, as a rectification without
// borders does: no sample of either plane takes the fill.
void test_view_to_the_borders()
{
    const RemapSize source_size{ 16, 12 };
    const RemapSize output{ 32, 24 };
    Picture source(source_size, 5);
    std::fill(source.y.begin(), source.y.end(), 120);
    for (uint32_t cy = 0; cy < source_size.height / 2; ++cy)
        for (uint32_t cx = 0; cx < source_size.width / 2; ++cx)
        {
            source.u(cx, cy) = 60;
            source.v(cx, cy) = 200;
        }
    // Output column 31 reads source column 15 and output row 23 source row 11, exactly.
    const auto stretched = [](uint32_t x, uint32_t row) {
        return RemapEntry{ static_cast<float>(x * 15) / 31.0F, static_cast<float>(row * 11) / 23.0F };
    };
    const RemapTable table = table_of(source_size, output, stretched);
    check(same(table.luma.front(), 0.0F, 0.0F) && same(table.luma.back(), 15.0F, 11.0F), "the view spans the source");
    check(std::none_of(table.chroma.begin(), table.chroma.end(), names_none), "every chroma entry names a source sample");
    for (const bool full_range : { false, true })
    {
        Picture result(output, 3);
        camera_bridge::remap_nv12_reference(table, source.in(), result.out(), full_range);
        bool one_colour = true;
        for (uint32_t row = 0; row < output.height; ++row)
            for (uint32_t x = 0; x < output.width; ++x)
                one_colour = one_colour && result.luma(x, row) == 120;
        for (uint32_t cy = 0; cy < output.height / 2; ++cy)
            for (uint32_t cx = 0; cx < output.width / 2; ++cx)
                one_colour = one_colour && result.u(cx, cy) == 60 && result.v(cx, cy) == 200;
        check(one_colour, "a one-colour source seen to its borders gives a one-colour picture, with no fill");
        check(result.padding_intact(), "a view to the borders leaves the row padding alone");
    }
}

void test_identity()
{
    const RemapSize size{ 16, 12 };
    const Picture source = pattern(size, 7);
    Picture result(size, 3);
    camera_bridge::remap_nv12_reference(table_of(size, size, identity), source.in(), result.out(), false);
    bool luma_equal = true;
    bool chroma_equal = true;
    for (uint32_t row = 0; row < size.height; ++row)
        for (uint32_t x = 0; x < size.width; ++x)
            luma_equal = luma_equal && result.y[row * result.pitch + x] == source.y[row * source.pitch + x];
    for (uint32_t row = 0; row < size.height / 2; ++row)
        for (uint32_t x = 0; x < size.width; ++x)
            chroma_equal = chroma_equal && result.uv[row * result.pitch + x] == source.uv[row * source.pitch + x];
    check(luma_equal, "an identity table reproduces the luma plane byte for byte");
    check(chroma_equal, "an identity table reproduces the chroma plane byte for byte");
    check(result.padding_intact(), "an identity remap leaves the row padding alone");
}

void test_whole_pixel_shift()
{
    // Output (x, y) reads source (x + 2, y - 2): a whole chroma sample each way, so chroma shifts exactly too.
    const RemapSize size{ 16, 12 };
    Picture source = pattern(size, 5);
    Picture result(size, 9);
    const auto shifted = [](uint32_t x, uint32_t row) {
        return RemapEntry{ static_cast<float>(x) + 2.0F, static_cast<float>(row) - 2.0F };
    };
    camera_bridge::remap_nv12_reference(table_of(size, size, shifted), source.in(), result.out(), false);
    bool luma_ok = true;
    bool chroma_ok = true;
    for (uint32_t row = 0; row < size.height; ++row)
        for (uint32_t x = 0; x < size.width; ++x)
        {
            const bool inside = x + 2 < size.width && row >= 2;
            luma_ok = luma_ok && result.luma(x, row) == (inside ? source.luma(x + 2, row - 2) : 16);
        }
    for (uint32_t cy = 0; cy < size.height / 2; ++cy)
        for (uint32_t cx = 0; cx < size.width / 2; ++cx)
        {
            const bool inside = cx + 1 < size.width / 2 && cy >= 1;
            chroma_ok = chroma_ok && result.u(cx, cy) == (inside ? source.u(cx + 1, cy - 1) : 128) &&
                        result.v(cx, cy) == (inside ? source.v(cx + 1, cy - 1) : 128);
        }
    check(luma_ok, "a whole-pixel shift moves luma and fills what it uncovers");
    check(chroma_ok, "a whole-pixel shift moves chroma by half as many samples and fills what it uncovers");
    check(result.fully_written() && result.padding_intact(), "the shifted picture is written, its padding is not");
}

// A 4x4 source for the hand-computed cases.
Picture small_source()
{
    Picture picture({ 4, 4 }, 3);
    const uint8_t luma[4][4] = { { 10, 13, 20, 21 }, { 30, 40, 50, 61 }, { 70, 75, 80, 90 }, { 100, 110, 120, 135 } };
    for (uint32_t row = 0; row < 4; ++row)
        for (uint32_t x = 0; x < 4; ++x)
            picture.luma(x, row) = luma[row][x];
    picture.u(0, 0) = 100;
    picture.u(1, 0) = 110;
    picture.u(0, 1) = 120;
    picture.u(1, 1) = 140;
    picture.v(0, 0) = 50;
    picture.v(1, 0) = 53;
    picture.v(0, 1) = 60;
    picture.v(1, 1) = 71;
    return picture;
}

Picture remap_small(float dx, float dy)
{
    const Picture source = small_source();
    Picture result({ 4, 4 }, 5);
    const auto mapping = [dx, dy](uint32_t x, uint32_t row) {
        return RemapEntry{ static_cast<float>(x) + dx, static_cast<float>(row) + dy };
    };
    camera_bridge::remap_nv12_reference(table_of({ 4, 4 }, { 4, 4 }, mapping), source.in(), result.out(), false);
    check(result.fully_written() && result.padding_intact(), "the small picture is written, its padding is not");
    return result;
}

bool luma_is(Picture& picture, const uint8_t expected[4][4])
{
    for (uint32_t row = 0; row < 4; ++row)
        for (uint32_t x = 0; x < 4; ++x)
            if (picture.luma(x, row) != expected[row][x])
                return false;
    return true;
}

bool chroma_is(Picture& picture, const uint8_t expected[2][4])
{
    for (uint32_t cy = 0; cy < 2; ++cy)
        for (uint32_t i = 0; i < 4; ++i)
            if (picture.uv[cy * picture.pitch + i] != expected[cy][i])
                return false;
    return true;
}

void test_half_pixel_shift()
{
    // Half a pixel right: the mean of horizontal neighbours, a half rounding up; the last column has no neighbour.
    Picture right = remap_small(0.5F, 0.0F);
    const uint8_t right_luma[4][4] = { { 12, 17, 21, 16 }, { 35, 45, 56, 16 }, { 73, 78, 85, 16 }, { 105, 115, 128, 16 } };
    check(luma_is(right, right_luma), "half a pixel right: luma");
    // Chroma (cx, cy) reads chroma (cx + 0.25, cy): 102.5 and 50.75 round up, 125 is exact, 62.75 rounds up. The
    // second column is the last, so a quarter past it repeats it.
    const uint8_t right_chroma[2][4] = { { 103, 51, 110, 53 }, { 125, 63, 140, 71 } };
    check(chroma_is(right, right_chroma), "half a pixel right: chroma moves a quarter of a sample");

    // Half a pixel down: the mean of vertical neighbours; the last row has none.
    Picture down = remap_small(0.0F, 0.5F);
    const uint8_t down_luma[4][4] = { { 20, 27, 35, 41 }, { 50, 58, 65, 76 }, { 85, 93, 100, 113 }, { 16, 16, 16, 16 } };
    check(luma_is(down, down_luma), "half a pixel down: luma");
    // Chroma row 0 reads chroma row 0.25: 105, 52.5, 117.5 and 57.5. Row 1 pairs with the last luma row, which has
    // no source.
    const uint8_t down_chroma[2][4] = { { 105, 53, 118, 58 }, { 128, 128, 128, 128 } };
    check(chroma_is(down, down_chroma), "half a pixel down: chroma moves a quarter of a sample");

    // Half a pixel both ways: the mean of four, 23.25, 30.75, 38 and 106.25 among them.
    Picture diagonal = remap_small(0.5F, 0.5F);
    check(diagonal.luma(0, 0) == 23 && diagonal.luma(1, 0) == 31 && diagonal.luma(2, 0) == 38 &&
              diagonal.luma(2, 2) == 106 && diagonal.luma(3, 0) == 16 && diagonal.luma(0, 3) == 16,
          "half a pixel both ways: luma");

    // A quarter right: 10.75, 14.75 and 20.25.
    Picture quarter = remap_small(0.25F, 0.0F);
    check(quarter.luma(0, 0) == 11 && quarter.luma(1, 0) == 15 && quarter.luma(2, 0) == 20, "a quarter pixel right");
}

void test_fill()
{
    const RemapSize size{ 8, 4 };
    Picture source = pattern(size, 4);
    // Row 0 holds entries that name no source pixel and one that names the last; the other rows are kept.
    const std::vector<RemapEntry> row0 = { { -0.25F, 0.0F }, { kNaN, 1.0F }, { 1.0F, kNaN }, { kInf, 0.0F },
                                           { -kInf, 0.0F },  { 8.0F, 0.0F }, { 7.0F, 3.0F }, { 0.0F, 3.5F } };
    const auto mapping = [&row0](uint32_t x, uint32_t row) { return row == 0 ? row0[x] : identity(x, row); };
    for (const bool full_range : { false, true })
    {
        const std::string range = full_range ? "full range: " : "video range: ";
        const uint8_t black = full_range ? 0 : 16;
        Picture result(size, 6);
        camera_bridge::remap_nv12_reference(table_of(size, size, mapping), source.in(), result.out(), full_range);
        bool filled = true;
        for (const uint32_t x : { 0U, 1U, 2U, 3U, 4U, 5U, 7U })
            filled = filled && result.luma(x, 0) == black;
        check(filled, range + "outside, NaN and infinite entries take the luma fill");
        check(result.luma(6, 0) == source.luma(7, 3), range + "the last source pixel is still sampled");
        bool kept = true;
        for (uint32_t row = 1; row < size.height; ++row)
            for (uint32_t x = 0; x < size.width; ++x)
                kept = kept && result.luma(x, row) == source.luma(x, row);
        check(kept, range + "the other rows are unchanged");
        // Chroma row 0 pairs luma rows 0 and 1 at even columns, and three pairs miss an entry. Chroma row 1 pairs two
        // kept rows.
        bool chroma_ok = true;
        for (uint32_t cx = 0; cx < size.width / 2; ++cx)
            chroma_ok = chroma_ok && (cx == 3 || (result.u(cx, 0) == 128 && result.v(cx, 0) == 128)) &&
                        result.u(cx, 1) == source.u(cx, 1) && result.v(cx, 1) == source.v(cx, 1);
        check(chroma_ok, range + "chroma takes its fill without a source and is unchanged with one");
        // The fourth pair, (7, 3) and (6, 1), averages to chroma (3.25, 0.75): past the last column, so that column
        // at a quarter of row 0 and three quarters of row 1, a half rounding up.
        const auto mix = [](uint32_t a, uint32_t b) { return static_cast<uint8_t>((a + 3 * b + 2) / 4); };
        check(result.u(3, 0) == mix(source.u(3, 0), source.u(3, 1)) &&
                  result.v(3, 0) == mix(source.v(3, 0), source.v(3, 1)),
              range + "a pair of source pixels that averages past the last chroma column is sampled at it");
        check(result.fully_written() && result.padding_intact(), range + "written, padding left alone");

        Picture nothing(size, 2);
        const auto nowhere = [](uint32_t, uint32_t) { return RemapEntry{ kNaN, kNaN }; };
        camera_bridge::remap_nv12_reference(table_of(size, size, nowhere), source.in(), nothing.out(), full_range);
        bool all_black = true;
        for (uint32_t row = 0; row < size.height; ++row)
            for (uint32_t x = 0; x < size.width; ++x)
                all_black = all_black && nothing.luma(x, row) == black;
        for (uint32_t row = 0; row < size.height / 2; ++row)
            for (uint32_t x = 0; x < size.width; ++x)
                all_black = all_black && nothing.uv[row * nothing.pitch + x] == 128;
        check(all_black, range + "a table that names no source pixel gives a black picture");
        check(nothing.padding_intact(), range + "a black picture leaves the padding alone");
    }
}

void test_size_change()
{
    // Half size: output (x, y) reads source (2x, 2y). Chroma (cx, cy) then reads chroma (2cx, 2cy + 0.25).
    const RemapSize source_size{ 16, 12 };
    const RemapSize half{ 8, 6 };
    Picture source = pattern(source_size, 7);
    Picture smaller(half, 5);
    const auto subsample = [](uint32_t x, uint32_t row) {
        return RemapEntry{ 2.0F * static_cast<float>(x), 2.0F * static_cast<float>(row) };
    };
    const RemapTable table = table_of(source_size, half, subsample);
    check(table.output == half && table.luma.size() == 48 && table.chroma.size() == 12, "a half-size table's sizes");
    camera_bridge::remap_nv12_reference(table, source.in(), smaller.out(), false);
    bool luma_ok = true;
    bool chroma_ok = true;
    for (uint32_t row = 0; row < half.height; ++row)
        for (uint32_t x = 0; x < half.width; ++x)
            luma_ok = luma_ok && smaller.luma(x, row) == source.luma(2 * x, 2 * row);
    for (uint32_t cy = 0; cy < half.height / 2; ++cy)
        for (uint32_t cx = 0; cx < half.width / 2; ++cx)
        {
            // Three quarters of one row and a quarter of the next, a half rounding up.
            const auto mix = [](uint32_t a, uint32_t b) { return static_cast<uint8_t>((3 * a + b + 2) / 4); };
            chroma_ok = chroma_ok && smaller.u(cx, cy) == mix(source.u(2 * cx, 2 * cy), source.u(2 * cx, 2 * cy + 1)) &&
                        smaller.v(cx, cy) == mix(source.v(2 * cx, 2 * cy), source.v(2 * cx, 2 * cy + 1));
        }
    check(luma_ok, "a smaller output samples the luma the table names");
    check(chroma_ok, "a smaller output samples chroma at the table's chroma positions");
    check(smaller.fully_written() && smaller.padding_intact(), "the smaller picture is written, its padding is not");

    // Double size: every output byte is written and the even samples are the source's.
    const RemapSize twice{ 32, 24 };
    Picture larger(twice, 3);
    const auto stretch = [](uint32_t x, uint32_t row) {
        return RemapEntry{ 0.5F * static_cast<float>(x), 0.5F * static_cast<float>(row) };
    };
    camera_bridge::remap_nv12_reference(table_of(source_size, twice, stretch), source.in(), larger.out(), false);
    bool even_ok = true;
    for (uint32_t row = 0; row < source_size.height; ++row)
        for (uint32_t x = 0; x < source_size.width; ++x)
            even_ok = even_ok && larger.luma(2 * x, 2 * row) == source.luma(x, row);
    check(even_ok, "a larger output keeps the source at the positions that land on a pixel");
    check(larger.fully_written() && larger.padding_intact(), "the larger picture is written, its padding is not");
}

} // namespace

int main()
{
    test_hash();
    test_literal_file();
    test_refusals();
    test_files();
    test_chroma_derivation();
    test_chroma_entry();
    test_chroma_edges();
    test_view_to_the_borders();
    test_identity();
    test_whole_pixel_shift();
    test_half_pixel_shift();
    test_fill();
    test_size_change();

    if (g_failures != 0)
    {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "remap_table: all checks passed\n";
    return 0;
}
