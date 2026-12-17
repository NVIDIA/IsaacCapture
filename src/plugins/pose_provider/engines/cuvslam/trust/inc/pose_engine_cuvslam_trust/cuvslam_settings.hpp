// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The cuVSLAM adapter's engine settings, their parser and their report for the run log, on plain values so that they
// can be tested without cuVSLAM.
#pragma once

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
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
 * newlines. An empty payload keeps every default. SLAM's configuration is fixed, not set by a key.
 */
struct CuvslamSettings
{
    CuvslamMode mode = CuvslamMode::Odometry;
    std::size_t image_capacity = 2; //!< Accepted image groups not yet finished, including the one in flight.
    std::size_t pose_capacity = 16; //!< Queued estimates.

    // SLAM closes loops on its own thread, so its loop closures depend on that thread's timing.
    static constexpr bool kSlamSyncMode = false;
    // In 17.0.1, GetPose(), and Track() on a keyframe, wait while SLAM's thread closes a loop and optimizes its pose
    // graph, which takes longer the larger the graph. Merging spares the newest 20 keyframes and repeats until the
    // graph fits, so a limit near 20 can leave it nothing to merge, and it never returns.
    static constexpr uint32_t kSlamMaxMapSize = 40;
    // At most one loop closure a second, the value cuVSLAM documents for real-time mapping: each stalls tracking as
    // above and moves the published pose in one step.
    static constexpr uint32_t kSlamThrottlingTimeMs = 1000;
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

/**
 * @brief The run log's account of @p settings, as `key=value` entries separated by `;`: the mode and the queue
 * capacities, defaults included, and in SLAM mode the values CuvslamSettings fixes for SLAM.
 */
inline std::string format_cuvslam_settings(const CuvslamSettings& settings)
{
    std::string text = std::string("mode=") + (settings.mode == CuvslamMode::Slam ? "slam" : "odometry") +
                       ";image_capacity=" + std::to_string(settings.image_capacity) +
                       ";pose_capacity=" + std::to_string(settings.pose_capacity);
    if (settings.mode == CuvslamMode::Slam)
    {
        text += std::string(";slam_execution=") + (CuvslamSettings::kSlamSyncMode ? "sync" : "async") +
                ";max_map_size=" + std::to_string(CuvslamSettings::kSlamMaxMapSize) +
                ";throttling_time_ms=" + std::to_string(CuvslamSettings::kSlamThrottlingTimeMs);
    }
    return text;
}

} // namespace pose_provider
