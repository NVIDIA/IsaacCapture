// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "config.hpp"

#include <cstdlib>
#include <filesystem>
#include <set>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

namespace
{
std::string expand(std::string value)
{
    std::string result;
    std::size_t from = 0;
    while (true)
    {
        const auto begin = value.find("${", from);
        if (begin == std::string::npos)
        {
            result += value.substr(from);
            break;
        }
        result += value.substr(from, begin - from);
        const auto end = value.find('}', begin + 2);
        if (end == std::string::npos)
            throw std::invalid_argument("Unclosed environment variable in sender config");
        const auto name = value.substr(begin + 2, end - begin - 2);
        if (name.empty() || name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_") !=
                                std::string::npos)
            throw std::invalid_argument("Use ${NAME} for sender config environment variables");
        const char* resolved = std::getenv(name.c_str());
        if (!resolved || !*resolved)
            throw std::invalid_argument("Set " + name + " before loading the sender config");
        result += resolved;
        from = end + 1;
    }
    if (result.find('\0') != std::string::npos)
        throw std::invalid_argument("NUL in sender config");
    return result;
}
}
std::vector<std::string> sender_arguments(int argc, char** argv)
{
    std::string file;
    std::vector<std::string> cli;
    std::set<std::string> overrides;
    const std::set<std::string> switches = { "--help",         "--list",           "--all-streams",
                                             "--check-config", "--segment-output", "--latency" };
    for (int i = 1; i < argc; ++i)
    {
        const std::string key = argv[i];
        if (key == "--config")
        {
            if (!file.empty() || ++i == argc)
                throw std::invalid_argument("Supply exactly one --config FILE");
            file = argv[i];
        }
        else
        {
            overrides.insert(key);
            cli.push_back(key);
            if (!switches.count(key))
            {
                if (++i == argc)
                    throw std::invalid_argument("Missing value for " + key);
                cli.emplace_back(argv[i]);
            }
        }
    }
    std::vector<std::string> result = { argv[0] };
    if (!file.empty())
    {
        const auto root = YAML::LoadFile(file);
        if (!root.IsMap())
            throw std::invalid_argument("Sender config must be a YAML mapping");
        if (root["latency"] && root["profiling"])
            throw std::invalid_argument("Use profiling or legacy latency in a sender profile, not both");
        const std::set<std::string> sequences = { "group", "stream", "clock-peer", "gpu-step" };
        const std::set<std::string> scalars = { "url",       "token-file", "transport-plugin", "ca-file",
                                                "encoder",   "codec",      "seconds",          "camera-timeout",
                                                "bitrate",   "idr-frames", "color-range",      "color-matrix",
                                                "timestamp", "track",      "output",           "profiling" };
        const std::set<std::string> paths = { "token-file", "transport-plugin", "ca-file", "output" };
        const auto base = std::filesystem::absolute(file).parent_path();
        auto path = [&](const std::string& text)
        { return (base / std::filesystem::path(text)).lexically_normal().string(); };
        auto add = [&](const std::string& key, const YAML::Node& node)
        {
            if (!node.IsScalar())
                throw std::invalid_argument("Expected scalar value for " + key);
            auto value = expand(node.as<std::string>());
            if (value.empty())
                throw std::invalid_argument("Empty config value for " + key);
            if (paths.count(key))
                value = path(value);
            if (key == "gpu-step")
            {
                const auto equals = value.find('=');
                const auto head = value.substr(0, equals);
                if (equals != std::string::npos && (head == "rectify" || head.ends_with(":rectify")))
                {
                    if (equals + 1 == value.size())
                        throw std::invalid_argument("rectify requires a table path");
                    value = value.substr(0, equals + 1) + path(value.substr(equals + 1));
                }
            }
            result.push_back("--" + key);
            result.push_back(value);
        };
        std::set<std::string> keys;
        for (const auto& entry : root)
        {
            const auto key = entry.first.as<std::string>();
            if (!keys.insert(key).second)
                throw std::invalid_argument("Duplicate sender config key: " + key);
            if (!scalars.count(key) && !sequences.count(key) && key != "all-streams" && key != "latency" &&
                key != "track-map")
                throw std::invalid_argument("Unknown sender config key: " + key);
            // Explicit CLI profiling or legacy latency overrides either YAML spelling.
            // YAML may specify only one spelling; verbose and on both enable sender markers.
            if (overrides.count("--" + key) || (key == "profiling" && overrides.count("--latency")))
                continue;
            if (key == "all-streams")
            {
                if (entry.second.as<bool>() && !overrides.count("--stream"))
                    result.push_back("--all-streams");
            }
            else if (key == "latency")
            {
                if (!overrides.count("--profiling"))
                {
                    result.push_back("--profiling");
                    result.push_back(entry.second.as<bool>() ? "on" : "off");
                }
            }
            else if (key == "track-map")
            {
                if (!entry.second.IsMap())
                    throw std::invalid_argument("track-map must map camera stream IDs to published track names");
                for (const auto& mapping : entry.second)
                {
                    const auto source = mapping.first.as<std::string>();
                    if (source.find('=') != std::string::npos)
                        throw std::invalid_argument("track-map source cannot contain '='");
                    add(key, YAML::Node(source + "=" + mapping.second.as<std::string>()));
                }
            }
            else if (sequences.count(key))
            {
                if (key == "stream" && overrides.count("--all-streams"))
                    continue;
                if (!entry.second.IsSequence())
                    throw std::invalid_argument(key + " must be a YAML sequence");
                for (const auto& value : entry.second)
                    add(key, value);
            }
            else
                add(key, entry.second);
        }
    }
    result.insert(result.end(), cli.begin(), cli.end());
    return result;
}
