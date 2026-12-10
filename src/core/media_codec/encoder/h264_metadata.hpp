// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <memory>
#include <vector>

// Normalize VUI on compressed access units only; never decode or copy camera pixels.
class H264Metadata
{
public:
    H264Metadata(bool full_range, bool bt709);
    ~H264Metadata();
    std::vector<std::uint8_t> apply(const std::vector<std::uint8_t>& bytes);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
