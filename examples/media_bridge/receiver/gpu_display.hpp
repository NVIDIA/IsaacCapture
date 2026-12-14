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
    /// Create the window locally, or re-exec /proc/self/exe as an isolated IPC viewer.
    GpuDisplay(const std::vector<std::string>& tracks, bool ipc);
    ~GpuDisplay();
    /// Copy one NV12 frame; GPU reads and any IPC acknowledgment complete before returning.
    void upload(std::size_t index, const isaaccapture::media_transport::DecodedFrame& frame);
    /// Present all uploaded tracks; return receiver CLOCK_MONOTONIC nanoseconds before swap.
    std::uint64_t present();
    /// Process window events and report an operator close request.
    bool closed();
    /// Replace the operator-visible window title.
    void report_title(const std::string& title);
    /// Re-executed viewer entry point; fd is the inherited private control socket.
    static int child(int fd, std::size_t tracks);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
