// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "settings.hpp"

#include <camera/options.hpp>

#include <fstream>
#include <set>
#include <sstream>
#include <utility>

namespace plugins::media_bridge
{
ReceiverSettings receiver_settings(const core::camera::CameraConfig& config)
{
    core::camera::OptionReader options(config);
    const auto backend = options.text("transport", "tcp");
    core::media_transport::Connection connection;
    connection.url = options.text("url", "");
    const auto token_file = options.text("token_file", "");
    auto publisher = options.text("publisher", "");
    const auto source_camera = options.text("camera", "");
    const auto selected = options.text("streams", "");
    options.finish();
    if (publisher.empty())
    {
        options.fail("publisher is required and must match the sender participant identity");
    }
    if (connection.url.empty() || source_camera.empty() || selected.empty())
    {
        options.fail("url, camera and comma-separated streams are required; transport stream discovery is not available");
    }
    if (source_camera.find('/') != std::string::npos)
    {
        options.fail("camera must be an unqualified camera id");
    }
    std::vector<std::string> tracks;
    std::set<std::string> names;
    std::istringstream list(selected);
    for (std::string track; std::getline(list, track, ',');)
    {
        const auto begin = track.find_first_not_of(" \t");
        const auto end = track.find_last_not_of(" \t");
        if (begin == std::string::npos)
        {
            options.fail("empty stream");
        }
        track = track.substr(begin, end - begin + 1);
        if (track.find('/') != std::string::npos || !names.insert(track).second)
        {
            options.fail("streams must have distinct unqualified names");
        }
        tracks.push_back(source_camera + "/" + track);
    }
    if (tracks.empty() || selected.back() == ',')
    {
        options.fail("streams must not be empty or end with a comma");
    }
    if (!token_file.empty())
    {
        std::ifstream file(token_file);
        if (!std::getline(file, connection.token) || connection.token.empty())
        {
            options.fail("cannot read token_file");
        }
    }
    return { core::media_transport::make_transport(backend), std::move(connection), std::move(publisher),
             std::move(tracks) };
}
}
