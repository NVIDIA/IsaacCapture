# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUDA kernels of the camera stage."""

# One thread per output pixel: sample the raw RGBA bilinearly through the
# rectification map and write rectified RGBA plus BT.601 gray. The source
# row stride is honored, so a non-contiguous view works.
RGBA_RECTIFY_KERNEL_SRC = r"""
extern "C" __global__ void rectify_rgba(
        const unsigned char* __restrict__ src,   // (SRCH, SRCW, 4) raw RGBA
        const long long src_stride0,             // row stride in bytes
        const float* __restrict__ mapx,
        const float* __restrict__ mapy,
        const int SRCW, const int SRCH,
        const int DSTW, const int DSTH,
        unsigned char* __restrict__ out_gray,    // (DSTH, DSTW)
        unsigned char* __restrict__ out_rgba) {  // (DSTH, DSTW, 4)
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= DSTW || y >= DSTH) return;
    const int didx = y * DSTW + x;

    const float sx = mapx[didx];
    const float sy = mapy[didx];

    float r = 0.0f, g = 0.0f, b = 0.0f;
    if (sx >= 0.0f && sy >= 0.0f && sx <= (SRCW - 1) && sy <= (SRCH - 1)) {
        const int x0 = (int)sx, y0 = (int)sy;
        const int x1 = (x0 + 1 < SRCW) ? x0 + 1 : SRCW - 1;
        const int y1 = (y0 + 1 < SRCH) ? y0 + 1 : SRCH - 1;
        const float ax = sx - x0, ay = sy - y0;
        const unsigned char* p00 = src + (long long)y0 * src_stride0 + (long long)x0 * 4;
        const unsigned char* p01 = src + (long long)y0 * src_stride0 + (long long)x1 * 4;
        const unsigned char* p10 = src + (long long)y1 * src_stride0 + (long long)x0 * 4;
        const unsigned char* p11 = src + (long long)y1 * src_stride0 + (long long)x1 * 4;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const float top = p00[c] * (1.0f - ax) + p01[c] * ax;
            const float bot = p10[c] * (1.0f - ax) + p11[c] * ax;
            const float v = top * (1.0f - ay) + bot * ay;
            if (c == 0) r = v; else if (c == 1) g = v; else b = v;
        }
    }
    const int o = didx * 4;
    out_rgba[o + 0] = (unsigned char)(r + 0.5f);
    out_rgba[o + 1] = (unsigned char)(g + 0.5f);
    out_rgba[o + 2] = (unsigned char)(b + 0.5f);
    out_rgba[o + 3] = 255;
    const float yl = 0.299f * r + 0.587f * g + 0.114f * b;  // BT.601 luma
    out_gray[didx] = (unsigned char)(yl < 0 ? 0 : (yl > 255 ? 255 : yl));
}
"""

# For a camera that hands out rectified images: copy the RGBA into a buffer
# the stage owns and write the same BT.601 gray, with no remap. The source
# row stride is honored, so a non-contiguous view works.
RGBA_GRAY_KERNEL_SRC = r"""
extern "C" __global__ void copy_rgba_gray(
        const unsigned char* __restrict__ src,   // (H, W, 4) RGBA
        const long long src_stride0,             // row stride in bytes
        const int W, const int H,
        unsigned char* __restrict__ out_gray,    // (H, W)
        unsigned char* __restrict__ out_rgba) {  // (H, W, 4)
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const unsigned char* p = src + (long long)y * src_stride0 + (long long)x * 4;
    const int didx = y * W + x;
    const int o = didx * 4;
    out_rgba[o + 0] = p[0];
    out_rgba[o + 1] = p[1];
    out_rgba[o + 2] = p[2];
    out_rgba[o + 3] = 255;
    const float yl = 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];  // BT.601 luma
    out_gray[didx] = (unsigned char)(yl > 255 ? 255 : yl);
}
"""
