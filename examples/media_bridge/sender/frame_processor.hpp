// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <camera/camera_reader.hpp>

#include <memory>
#include <string>
#include <vector>

// Owns GPU scratch and an encoder-compatible NV12 DMA-BUF. Each selected track has
// its own processor. process() finishes source reads before returning or throwing;
// its result remains valid until the next process() or destruction, after encode().
class FrameProcessor
{
public:
    // Single-threaded, ordered NAME=ARGS steps; full_range selects NV12 range.
    // Throws on incompatible input, invalid steps or device/allocation failures.
    FrameProcessor(const core::camera::StreamDescription& source, const std::vector<std::string>& steps, bool full_range);
    ~FrameProcessor();
    const core::camera::StreamDescription& description() const;
    core::camera::ImageView process(const core::camera::ImageView& image);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
