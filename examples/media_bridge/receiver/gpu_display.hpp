// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <media_transport/transport.hpp>

#include <memory>
#include <string>
#include <vector>

// CUDA NV12 -> OpenGL textures. IPC launches an isolated viewer with the same executable.
class GpuDisplay
{
public:
    GpuDisplay(const std::vector<std::string>& tracks, bool ipc);
    ~GpuDisplay();
    void upload(std::size_t index, const isaaccapture::media_transport::DecodedFrame& frame);
    std::uint64_t present();
    bool closed();
    void report_title(const std::string& title);
    static int child(int fd, std::size_t tracks);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
