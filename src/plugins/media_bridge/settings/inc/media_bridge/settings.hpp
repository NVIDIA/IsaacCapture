// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <media_transport/transport.hpp>

#include <atomic>
#include <csignal>
#include <string>
#include <vector>

namespace plugins::media_bridge
{
struct CameraSettings
{
    std::string group;
    std::string publisher = "client-camera";
    std::vector<std::string> tracks;
};

struct Settings
{
    std::string backend = "tcp";
    core::media_transport::Connection connection;
    std::string endpoint;
    core::media_transport::VideoCodec codec = core::media_transport::VideoCodec::H264;
    std::uint32_t bitrate = 15000000;
    std::uint32_t idr_frames = 30;
    std::vector<CameraSettings> cameras;
};

std::string config_path(int argc, const char* const* argv);

Settings load_settings(const std::string& path, bool receiver);
}
