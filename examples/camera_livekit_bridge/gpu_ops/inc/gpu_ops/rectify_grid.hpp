// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace camera_bridge
{

// The rectify kernels' thread block, and the most blocks CUDA takes along x or y of a launch grid. This header
// includes no CUDA header, so the limit is tested on the host.
constexpr unsigned kRectifyBlockX = 32;
constexpr unsigned kRectifyBlockY = 8;
constexpr unsigned kCudaMaxGridBlocks = 65535;

/// The largest output the rectify kernels can be launched for. The table reader accepts larger sizes.
constexpr uint32_t kRectifyMaxOutputWidth = kCudaMaxGridBlocks * kRectifyBlockX;
constexpr uint32_t kRectifyMaxOutputHeight = kCudaMaxGridBlocks * kRectifyBlockY;

/// Blocks needed to cover `pixels` with blocks of `block` threads.
constexpr unsigned rectify_grid_blocks(uint32_t pixels, unsigned block)
{
    return pixels / block + (pixels % block != 0 ? 1U : 0U);
}

/// True when a `width` x `height` output fits one launch grid; otherwise the launch would fail on every frame.
constexpr bool rectify_output_fits_grid(uint32_t width, uint32_t height)
{
    return width <= kRectifyMaxOutputWidth && height <= kRectifyMaxOutputHeight;
}

} // namespace camera_bridge
