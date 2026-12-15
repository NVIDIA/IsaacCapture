// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/media_bridge/settings.hpp"

#include <fstream>
#include <set>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

namespace plugins::media_bridge
{
std::string config_path(int argc, const char* const* argv)
{
    std::string path;
    bool root_seen = false;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg.starts_with("--config=") && path.empty() && arg.size() > 9)
        {
            path = arg.substr(9);
        }
        else if (arg.starts_with("--plugin-root-id=") && !root_seen)
        {
            // The launcher supplies a tracker namespace; video-only plugins do not use it.
            root_seen = true;
        }
        else
        {
            throw std::invalid_argument("Expected one --config=PATH and optional --plugin-root-id=ID");
        }
    }
    if (path.empty())
    {
        throw std::invalid_argument("Missing --config=PATH");
    }
    return path;
}

Settings load_settings(const std::string& path, bool receiver)
{
    const auto yaml = YAML::LoadFile(path);
    Settings settings;
    settings.backend = yaml["backend"].as<std::string>("tcp");
    settings.connection.url = yaml["url"].as<std::string>();
    settings.endpoint = yaml["endpoint"].as<std::string>("");
    if (yaml["token_file"])
    {
        std::ifstream input(yaml["token_file"].as<std::string>());
        if (!input || !std::getline(input, settings.connection.token) || settings.connection.token.empty())
        {
            throw std::invalid_argument("Cannot read token_file");
        }
    }
    const auto codec = yaml["codec"].as<std::string>("h264");
    if (codec == "hevc")
    {
        settings.codec = core::media_transport::VideoCodec::HEVC;
    }
    else if (codec == "av1")
    {
        settings.codec = core::media_transport::VideoCodec::AV1;
    }
    else if (codec != "h264")
    {
        throw std::invalid_argument("codec must be h264, hevc or av1");
    }
    if (!receiver && settings.codec == core::media_transport::VideoCodec::AV1)
    {
        throw std::invalid_argument("The NVENC sender currently implements H.264 and HEVC, not AV1");
    }
    settings.bitrate = yaml["bitrate"].as<std::uint32_t>(15000000);
    settings.idr_frames = yaml["idr_frames"].as<std::uint32_t>(30);
    if (settings.bitrate == 0)
    {
        throw std::invalid_argument("bitrate must be positive");
    }
    if (!yaml["cameras"].IsSequence() || yaml["cameras"].size() == 0)
    {
        throw std::invalid_argument("cameras must be a nonempty sequence");
    }
    std::set<std::string> groups;
    for (const auto& camera : yaml["cameras"])
    {
        CameraSettings entry;
        entry.group = camera["group"].as<std::string>();
        entry.publisher = camera["publisher"].as<std::string>("client-camera");
        if (entry.group.empty() || !groups.insert(entry.group).second)
        {
            throw std::invalid_argument("Camera groups must be nonempty and unique");
        }
        if (camera["tracks"])
        {
            entry.tracks = camera["tracks"].as<std::vector<std::string>>();
        }
        if (receiver && entry.tracks.empty())
        {
            throw std::invalid_argument("Receiver cameras require tracks");
        }
        std::set<std::string> tracks;
        for (const auto& track : entry.tracks)
        {
            if (track.empty() || !tracks.insert(track).second)
            {
                throw std::invalid_argument("Tracks must be nonempty and unique");
            }
        }
        settings.cameras.push_back(std::move(entry));
    }
    return settings;
}
}
