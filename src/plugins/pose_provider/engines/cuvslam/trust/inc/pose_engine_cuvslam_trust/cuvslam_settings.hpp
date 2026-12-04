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

/**
 * @brief Settings parsed from ResolvedPoseSetup::engine_settings: `key=value` entries separated by `;` or
 * newlines. An empty payload keeps every default.
 */
struct CuvslamSettings
{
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
        std::size_t number = 0;
        const auto [end_of_number, error] = std::from_chars(value.data(), value.data() + value.size(), number);
        if (value.empty() || error != std::errc() || end_of_number != value.data() + value.size() || number == 0)
        {
            return "cuVSLAM settings: '" + key + "' needs a positive integer";
        }
        if (key == "image_capacity")
        {
            parsed.image_capacity = number;
        }
        else if (key == "pose_capacity")
        {
            parsed.pose_capacity = number;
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
