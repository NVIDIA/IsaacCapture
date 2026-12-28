// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <math.h>

// The per-pixel work of a table-driven remap. This header includes no CUDA header and is compiled for the host and,
// under a CUDA compiler, for the device as well, so the kernels and their CPU reference run the same code.
#if defined(__CUDACC__)
#    define CAMERA_BRIDGE_REMAP_FN __host__ __device__ __forceinline__
#else
#    define CAMERA_BRIDGE_REMAP_FN inline
#endif

namespace camera_bridge
{

/// Where one output sample reads the source plane: a position in samples, x to the right and y down, with integer
/// coordinates at sample centres. A position outside the plane, or not finite, names no source sample.
struct RemapEntry
{
    float sx;
    float sy;
};

/// One plane of a remap: the table, the plane read and the plane written. Sizes count samples of that plane, so for
/// chroma they are half the luma sizes and each sample is an interleaved U,V pair.
struct RemapPlaneJob
{
    const RemapEntry* table; // dst_width x dst_height entries, row-major
    const uint8_t* src;
    size_t src_pitch;
    int src_width;
    int src_height;
    uint8_t* dst;
    size_t dst_pitch;
    int dst_width;
    int dst_height;
    uint8_t fill; // written where the table names no source sample
};

/// True when (sx, sy) is a position in a width x height plane. A positive predicate, so NaN is outside. Exact while
/// neither size is above 2^24, where a float still holds `width - 1`; the table reader refuses larger ones.
CAMERA_BRIDGE_REMAP_FN bool remap_inside(float sx, float sy, int width, int height)
{
    return sx >= 0.0F && sx <= static_cast<float>(width - 1) && sy >= 0.0F && sy <= static_cast<float>(height - 1);
}

// One explicit fused multiply-add per interpolation. A compiler left to choose fuses `a + t * (b - a)` on some
// targets and not on others, and the host and the device would then round differently next to a half.
CAMERA_BRIDGE_REMAP_FN float remap_lerp(float a, float b, float t)
{
    return fmaf(t, b - a, a);
}

/// Bilinear sample of one byte channel at a position remap_inside() accepted. `stride` is the byte distance between
/// neighbouring samples of the channel: 1 for luma, 2 for interleaved chroma.
CAMERA_BRIDGE_REMAP_FN float remap_bilinear(
    const uint8_t* plane, size_t pitch, int stride, int width, int height, float sx, float sy)
{
    const int x0 = static_cast<int>(floorf(sx));
    const int y0 = static_cast<int>(floorf(sy));
    const int x1 = x0 + 1 < width ? x0 + 1 : width - 1;
    const int y1 = y0 + 1 < height ? y0 + 1 : height - 1;
    const float fx = sx - static_cast<float>(x0);
    const float fy = sy - static_cast<float>(y0);
    const uint8_t* r0 = plane + static_cast<size_t>(y0) * pitch;
    const uint8_t* r1 = plane + static_cast<size_t>(y1) * pitch;
    const float top = remap_lerp(static_cast<float>(r0[x0 * stride]), static_cast<float>(r0[x1 * stride]), fx);
    const float bottom = remap_lerp(static_cast<float>(r1[x0 * stride]), static_cast<float>(r1[x1 * stride]), fx);
    return remap_lerp(top, bottom, fy);
}

/// Rounds half up and clamps to a byte.
CAMERA_BRIDGE_REMAP_FN uint8_t remap_to_byte(float value)
{
    return static_cast<uint8_t>(fminf(fmaxf(value + 0.5F, 0.0F), 255.0F));
}

/// Writes output luma sample (x, y).
CAMERA_BRIDGE_REMAP_FN void remap_luma_pixel(const RemapPlaneJob& job, int x, int y)
{
    const size_t column = static_cast<size_t>(x);
    const RemapEntry entry = job.table[static_cast<size_t>(y) * static_cast<size_t>(job.dst_width) + column];
    const bool inside = remap_inside(entry.sx, entry.sy, job.src_width, job.src_height);
    job.dst[static_cast<size_t>(y) * job.dst_pitch + column] =
        inside ?
            remap_to_byte(remap_bilinear(job.src, job.src_pitch, 1, job.src_width, job.src_height, entry.sx, entry.sy)) :
            job.fill;
}

/// Writes output chroma sample (cx, cy), both of its bytes.
CAMERA_BRIDGE_REMAP_FN void remap_chroma_pixel(const RemapPlaneJob& job, int cx, int cy)
{
    const size_t column = static_cast<size_t>(cx);
    const RemapEntry entry = job.table[static_cast<size_t>(cy) * static_cast<size_t>(job.dst_width) + column];
    uint8_t* out = job.dst + static_cast<size_t>(cy) * job.dst_pitch + 2 * column;
    if (!remap_inside(entry.sx, entry.sy, job.src_width, job.src_height))
    {
        out[0] = job.fill;
        out[1] = job.fill;
        return;
    }
    out[0] = remap_to_byte(remap_bilinear(job.src, job.src_pitch, 2, job.src_width, job.src_height, entry.sx, entry.sy));
    out[1] =
        remap_to_byte(remap_bilinear(job.src + 1, job.src_pitch, 2, job.src_width, job.src_height, entry.sx, entry.sy));
}

} // namespace camera_bridge
