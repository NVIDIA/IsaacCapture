// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <camera/camera_source.hpp>
#include <media_transport/transport.hpp>

#include <memory>
#include <string>
#include <vector>

namespace plugins::media_bridge
{
struct ReceiverSettings
{
    std::unique_ptr<core::media_transport::Transport> transport;
    core::media_transport::Connection connection;
    std::string publisher;
    std::vector<std::string> tracks;
};

ReceiverSettings receiver_settings(const core::camera::CameraConfig& config);
}
