// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include <cstddef>
#include <memory>

namespace core::media_codec
{
// Synchronous at the camera lease boundary: no source reads survive copy().
class PixelConverter
{
public:
    enum Format : unsigned
    {
        BGRA = 1,
        RGBA = 2,
        NV12 = 3,
        GRAY = 4
    };

    PixelConverter(unsigned width, unsigned height, bool full_range = false, bool bt709 = false);
    ~PixelConverter();
    void copy(const void* const source[2],
              const std::size_t pitches[2],
              unsigned format,
              bool device,
              void* y,
              std::size_t y_pitch,
              void* uv,
              std::size_t uv_pitch,
              bool destination_device = false);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}
