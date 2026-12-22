// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <camera/camera_source.hpp>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace plugins::camera_orbbec_ego
{
core::camera::Backend ego_backend();

#ifdef ORBBEC_EGO_HAS_LIBYUV
namespace detail
{
void decode_host(const core::camera::StreamDescription& stream,
                 std::span<const std::uint8_t> jpeg,
                 std::span<std::byte> slot);
}
#endif

struct Settings
{
    std::string device;
    std::uint32_t width;
    std::uint32_t height;
    std::uint32_t fps;
    std::uint32_t imu;
    std::optional<core::camera::CudaDeviceUuid> cuda_device;
    std::optional<bool> auto_exposure;
    std::optional<std::int32_t> exposure;
    std::optional<std::int32_t> gain;
    std::optional<bool> auto_white_balance;
    std::optional<std::int32_t> white_balance;
    std::optional<std::int32_t> brightness;
    std::optional<std::int32_t> contrast;
    std::optional<std::int32_t> saturation;
    std::optional<std::int32_t> sharpness;
    std::optional<std::int32_t> power_frequency;

    core::camera::GroupDescription describe(const std::string& id) const;
};

Settings settings_for(const core::camera::CameraConfig& camera);

// A configured or previously selected device stays pinned even when another camera is free.
inline core::camera::OpenedCamera open_matching_device(const std::string& wanted,
                                                       const std::set<std::string>& reserved,
                                                       std::uint32_t count,
                                                       const auto& identity_at,
                                                       const auto& open)
{
    std::string reason = "no matching Orbbec EGO camera";
    for (std::uint32_t index = 0; index < count; ++index)
    {
        std::string serial;
        try
        {
            serial = identity_at(index);
            if (serial.empty() || (wanted.empty() ? reserved.contains(serial) : wanted != serial))
                continue;
            return { open(index, serial), {} };
        }
        catch (const std::invalid_argument&)
        {
            throw;
        }
        catch (const std::exception& error)
        {
            reason = error.what();
            if (!wanted.empty() && serial == wanted)
                break;
        }
    }
    return { nullptr, reason };
}

std::vector<std::string> parse_stereo_calibration(const std::string& yaml, core::camera::GroupDescription& group);
std::optional<core::camera::Pose> parse_imu_calibration(const std::string& yaml);
} // namespace plugins::camera_orbbec_ego
