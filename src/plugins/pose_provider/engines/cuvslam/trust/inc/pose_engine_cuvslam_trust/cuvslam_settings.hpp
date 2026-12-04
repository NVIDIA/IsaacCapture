// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The cuVSLAM adapter's engine settings and their parser, on plain values so that they can be tested without cuVSLAM.
#pragma once

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <string>
#include <string_view>
#include <system_error>

namespace pose_provider
{

/** @brief Which cuVSLAM pose the adapter publishes. */
enum class CuvslamMode
{
    Odometry, //!< Stereo visual odometry.
    Slam, //!< SLAM on the odometry's results: the odometry's pose, moved by map corrections.
};

/**
 * @brief Settings parsed from ResolvedPoseSetup::engine_settings: `key=value` entries separated by `;` or
 * newlines. An empty payload keeps every default.
 */
struct CuvslamSettings
{
    CuvslamMode mode = CuvslamMode::Odometry;
    std::size_t image_capacity = 2; //!< Accepted image groups not yet finished, including the one in flight.
    std::size_t pose_capacity = 16; //!< Queued estimates.
};

namespace cuvslam_detail
{

inline std::string trim(std::string_view text)
{
    const auto first = text.find_first_not_of(" \t\r");
    if (first == std::string_view::npos)
    {
        return {};
    }
    const auto last = text.find_last_not_of(" \t\r");
    return std::string(text.substr(first, last - first + 1));
}

/** @brief Whether @p text is a positive integer and nothing else; if so, stores it in @p out. */
inline bool parse_positive(const std::string& text, std::size_t& out)
{
    std::size_t number = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), number);
    if (text.empty() || error != std::errc() || end != text.data() + text.size() || number == 0)
    {
        return false;
    }
    out = number;
    return true;
}

} // namespace cuvslam_detail

/** @brief Parses @p text into @p out, which is left unchanged on failure; returns the reason on failure. */
inline std::string parse_cuvslam_settings(const std::string& text, CuvslamSettings& out)
{
    CuvslamSettings parsed;
    std::size_t start = 0;
    while (start < text.size())
    {
        const std::size_t end = std::min(text.find_first_of(";\n", start), text.size());
        const std::string entry = cuvslam_detail::trim(std::string_view(text).substr(start, end - start));
        start = end + 1;
        if (entry.empty())
        {
            continue;
        }
        const std::size_t equals = entry.find('=');
        if (equals == std::string::npos)
        {
            return "cuVSLAM settings: expected key=value, got '" + entry + "'";
        }
        const std::string key = cuvslam_detail::trim(std::string_view(entry).substr(0, equals));
        const std::string value = cuvslam_detail::trim(std::string_view(entry).substr(equals + 1));
        if (key == "mode")
        {
            if (value == "odometry")
            {
                parsed.mode = CuvslamMode::Odometry;
            }
            else if (value == "slam")
            {
                parsed.mode = CuvslamMode::Slam;
            }
            else
            {
                return "cuVSLAM settings: 'mode' needs odometry or slam";
            }
        }
        else if (key == "image_capacity" || key == "pose_capacity")
        {
            if (!cuvslam_detail::parse_positive(
                    value, key == "image_capacity" ? parsed.image_capacity : parsed.pose_capacity))
            {
                return "cuVSLAM settings: '" + key + "' needs a positive integer";
            }
        }
        else
        {
            return "cuVSLAM settings: unknown key '" + key + "'";
        }
    }
    out = parsed;
    return {};
}

} // namespace pose_provider
