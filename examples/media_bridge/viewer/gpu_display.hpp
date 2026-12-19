// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <camera/camera_reader.hpp>

#include <memory>
#include <string>

class GpuDisplay
{
public:
    explicit GpuDisplay(std::size_t tracks);
    ~GpuDisplay();
    void upload(std::size_t index, const core::camera::ImageView& image);
    std::uint64_t present();
    bool closed();
    void title(const std::string& value);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
