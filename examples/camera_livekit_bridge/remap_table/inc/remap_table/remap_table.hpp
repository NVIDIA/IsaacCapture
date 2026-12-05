// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "remap_pixel.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace camera_bridge
{

/// A picture size in luma pixels.
struct RemapSize
{
    uint32_t width = 0;
    uint32_t height = 0;
    bool operator==(const RemapSize& other) const
    {
        return width == other.width && height == other.height;
    }
};

/**
 * @brief A remap table: for every pixel of the output picture, where in the source picture it is sampled.
 *
 * A separate planning tool writes the file and folds undistortion, crop and resize into it; nothing here interprets
 * a lens model or a calibration file. GPU_PROCESSING.md describes the file format.
 */
struct RemapTable
{
    RemapSize source; ///< the picture the table samples
    RemapSize output; ///< the picture it produces
    /// One entry per output luma pixel, row-major, in source luma coordinates. This is the file's payload.
    std::vector<RemapEntry> luma;
    /// One entry per output chroma sample, row-major, in source chroma coordinates. Derived from `luma`.
    std::vector<RemapEntry> chroma;
};

/// What a refusal calls the file at `path`: its base name, never its directory.
std::string remap_table_name(const std::string& path);

/// FNV-1a 64-bit, the hash a table file carries of its payload.
uint64_t remap_table_hash(const uint8_t* bytes, size_t size);

/// The bytes of a table file. It checks nothing, so a test can write a file the reader must refuse.
std::vector<uint8_t> encode_remap_table(const RemapSize& source,
                                        const RemapSize& output,
                                        const std::vector<RemapEntry>& luma);

/// Reads the bytes of a table file into `table`, chroma table included. Returns an empty string, or one sentence
/// that says why the bytes are refused and calls the file `name`; `table` is then unchanged.
std::string decode_remap_table(const uint8_t* bytes, size_t size, const std::string& name, RemapTable& table);

/// Reads the table file at `path`. Returns an empty string, or one sentence that names the file by its base name:
/// it cannot be read, it is not a regular file, or decode_remap_table() refuses it. Only a regular file is opened,
/// and its payload is read only when the file has the length its header gives.
std::string load_remap_table(const std::string& path, RemapTable& table);

/**
 * @brief Where an output chroma sample reads the source chroma plane, from the two luma entries it sits between.
 *
 * Chroma sample (cx, cy) sits at luma position (2cx, 2cy + 0.5): `upper` is the luma entry at (2cx, 2cy) and `lower`
 * the one at (2cx, 2cy + 1). When either names no pixel of `source`, the result names no chroma sample. Otherwise
 * their mean (sx, sy) is (sx / 2, (sy - 0.5) / 2) in chroma coordinates, clamped into the source chroma plane: that
 * plane ends short of the luma plane's border, and a position in between repeats the edge chroma sample.
 */
RemapEntry derive_chroma_entry(const RemapSize& source, const RemapEntry& upper, const RemapEntry& lower);

/// The chroma table of a luma table: derive_chroma_entry() for every output chroma sample. Empty when `luma` does
/// not hold output.width x output.height entries.
std::vector<RemapEntry> derive_chroma_table(const RemapSize& source,
                                            const RemapSize& output,
                                            const std::vector<RemapEntry>& luma);

/// The two planes of an NV12 picture to read, in host or device memory. Pitches are in bytes.
struct RemapPlanes
{
    const uint8_t* y = nullptr;
    const uint8_t* uv = nullptr;
    size_t y_pitch = 0;
    size_t uv_pitch = 0;
};

struct RemapPlanesOut
{
    uint8_t* y = nullptr;
    uint8_t* uv = nullptr;
    size_t y_pitch = 0;
    size_t uv_pitch = 0;
};

/// A table's entries wherever they are stored: host memory for the CPU reference, device memory for the kernels.
struct RemapTableView
{
    const RemapEntry* luma = nullptr;
    const RemapEntry* chroma = nullptr;
    RemapSize source;
    RemapSize output;
};

struct RemapJobs
{
    RemapPlaneJob luma;
    RemapPlaneJob chroma;
};

/// The luma and chroma jobs of one picture. The fill is black in the picture's range: luma 16 for video range and 0
/// for full range, chroma 128 for both.
RemapJobs remap_nv12_jobs(const RemapTableView& table,
                          const RemapPlanes& source,
                          const RemapPlanesOut& destination,
                          bool full_range);

/// The CPU reference of the rectify step: every output sample, through the per-pixel functions its kernels call.
void remap_nv12_reference(const RemapTable& table,
                          const RemapPlanes& source,
                          const RemapPlanesOut& destination,
                          bool full_range);

} // namespace camera_bridge
