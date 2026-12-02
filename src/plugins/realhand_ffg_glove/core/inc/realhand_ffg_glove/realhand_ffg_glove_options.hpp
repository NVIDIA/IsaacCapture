// SPDX-FileCopyrightText: Copyright (c) 2026 RealHand. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "realhand_ffg_glove_plugin.hpp"

#include <plugin_utils/wrist_source_config.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace plugins::realhand_ffg_glove
{
struct PluginOptions
{
    std::vector<std::string> ports;
    std::vector<int> baudrates;
    std::string root_id = "realhand_ffg_glove";
    RealHandFFGGloveConfig config;
};

inline std::vector<std::string> split_csv(const std::string& value)
{
    std::vector<std::string> result;
    std::stringstream stream(value);
    std::string item;
    while (std::getline(stream, item, ','))
    {
        if (!item.empty())
        {
            result.push_back(item);
        }
    }
    return result;
}

inline std::vector<int> parse_baudrates(const std::string& value)
{
    std::vector<int> result;
    for (const auto& item : split_csv(value))
    {
        int baudrate = 0;
        const auto parsed = std::from_chars(item.data(), item.data() + item.size(), baudrate);
        if (parsed.ec != std::errc{} || parsed.ptr != item.data() + item.size() ||
            std::find(kDefaultBaudrates.begin(), kDefaultBaudrates.end(), baudrate) == kDefaultBaudrates.end())
        {
            throw std::invalid_argument("--baudrates supports 2000000,1000000,921600,460800; got '" + item + "'");
        }
        result.push_back(baudrate);
    }
    if (result.empty())
    {
        throw std::invalid_argument("--baudrates requires a supported baud rate; got '" + value + "'");
    }
    return result;
}

inline plugin_utils::WristSourceMode parse_wrist_source(const std::string& source)
{
    using plugin_utils::WristSourceMode;
    for (const auto mode : { WristSourceMode::Auto, WristSourceMode::Controller, WristSourceMode::HandTracking })
    {
        if (source == plugin_utils::to_string(mode))
            return mode;
    }
    throw std::invalid_argument("--wrist-source must be auto, controller, or hand_tracking; got '" + source + "'");
}

inline PluginOptions parse_options(const std::vector<std::string>& arguments)
{
    PluginOptions options;
    if (const char* value = std::getenv("REALHAND_FFG_GLOVE_CALIBRATION"); value && *value)
        options.config.calibration_path = value;
    if (const char* value = std::getenv("REALHAND_FFG_GLOVE_PORTS"); value && *value)
        options.ports = split_csv(value);
    auto& wrist = options.config.wrist;
    bool explicit_mode = false;
    bool explicit_left = false;
    bool explicit_right = false;
    for (const auto& argument : arguments)
    {
        if (argument.starts_with("--ports="))
            options.ports = split_csv(argument.substr(8));
        else if (argument.starts_with("--baudrates="))
            options.baudrates = parse_baudrates(argument.substr(12));
        else if (argument.starts_with("--plugin-root-id="))
            options.root_id = argument.substr(17);
        else if (argument.starts_with("--calibration="))
            options.config.calibration_path = argument.substr(14);
        else if (argument.starts_with("--wrist-source="))
        {
            wrist.mode = parse_wrist_source(argument.substr(15));
            explicit_mode = true;
        }
        else if (argument.starts_with("--left-aim-to-wrist="))
        {
            wrist.left_aim_to_wrist = plugin_utils::parse_pose("--left-aim-to-wrist", argument.substr(20));
            explicit_left = true;
        }
        else if (argument.starts_with("--right-aim-to-wrist="))
        {
            wrist.right_aim_to_wrist = plugin_utils::parse_pose("--right-aim-to-wrist", argument.substr(21));
            explicit_right = true;
        }
        else if (argument.starts_with("--hand-scale="))
        {
            const auto value = argument.substr(13);
            const auto* end = value.data() + value.size();
            const auto parsed = std::from_chars(value.data(), end, options.config.hand_scale);
            if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(options.config.hand_scale) ||
                options.config.hand_scale < 0.5f || options.config.hand_scale > 2.0f)
                throw std::invalid_argument("--hand-scale must be finite and between 0.5 and 2.0; got '" + value + "'");
        }
        else
            throw std::invalid_argument("unknown argument: " + argument);
    }
    if (!explicit_mode)
        wrist.mode = plugin_utils::wrist_source_mode_from_env("REALHAND_FFG_GLOVE_WRIST_SOURCE", wrist.mode);
    if (!explicit_left)
        wrist.left_aim_to_wrist =
            plugin_utils::pose_from_env("REALHAND_FFG_GLOVE_AIM_TO_WRIST_LEFT", wrist.left_aim_to_wrist);
    if (!explicit_right)
        wrist.right_aim_to_wrist =
            plugin_utils::pose_from_env("REALHAND_FFG_GLOVE_AIM_TO_WRIST_RIGHT", wrist.right_aim_to_wrist);
    return options;
}
} // namespace plugins::realhand_ffg_glove
