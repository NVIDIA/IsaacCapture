// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The largest output the rectify step takes: one more row or column needs more blocks than a launch grid has.

#include <gpu_ops/rectify_grid.hpp>

#include <iostream>
#include <string>

namespace
{

using camera_bridge::kCudaMaxGridBlocks;
using camera_bridge::kRectifyBlockX;
using camera_bridge::kRectifyBlockY;
using camera_bridge::kRectifyMaxOutputHeight;
using camera_bridge::kRectifyMaxOutputWidth;
using camera_bridge::rectify_grid_blocks;
using camera_bridge::rectify_output_fits_grid;

int g_failures = 0;

void check(bool condition, const std::string& what)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << what << "\n";
        ++g_failures;
    }
}

} // namespace

int main()
{
    check(rectify_grid_blocks(1, kRectifyBlockY) == 1, "one row needs one block");
    check(rectify_grid_blocks(kRectifyBlockY, kRectifyBlockY) == 1, "a full block of rows needs one block");
    check(rectify_grid_blocks(kRectifyBlockY + 1, kRectifyBlockY) == 2, "one row more needs a second block");
    // Near the top of uint32_t the count must not wrap, as `pixels + block - 1` would.
    check(rectify_grid_blocks(UINT32_MAX, kRectifyBlockX) == UINT32_MAX / kRectifyBlockX + 1,
          "the block count does not wrap at the largest size");

    // A table two pixels wide and 524,282 high needs 65,536 blocks of rows, one more than a grid has.
    check(kRectifyMaxOutputHeight == 524280, "the tallest output is 65,535 blocks of 8 rows");
    check(rectify_grid_blocks(524280, kRectifyBlockY) == kCudaMaxGridBlocks, "the tallest output fills the grid");
    check(rectify_grid_blocks(524282, kRectifyBlockY) == kCudaMaxGridBlocks + 1, "two rows more need a block too many");
    check(rectify_output_fits_grid(2, 524280), "the tallest output fits");
    check(!rectify_output_fits_grid(2, 524282), "a taller output is refused");

    check(kRectifyMaxOutputWidth == 2097120, "the widest output is 65,535 blocks of 32 columns");
    check(rectify_output_fits_grid(2097120, 2), "the widest output fits");
    check(!rectify_output_fits_grid(2097122, 2), "a wider output is refused");

    check(rectify_output_fits_grid(2560, 1984), "a camera-sized output fits");
    // The chroma plane is half the luma plane and uses the same blocks, so the luma limit covers it.
    check(rectify_grid_blocks(kRectifyMaxOutputHeight / 2, kRectifyBlockY) <= kCudaMaxGridBlocks,
          "the chroma plane of the tallest output fits");

    if (g_failures != 0)
    {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "rectify_grid: all checks passed\n";
    return 0;
}
