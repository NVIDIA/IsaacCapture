// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "inc/camera_orbbec_ego/ego_backend.hpp"

#include <libobsensor/ObSensor.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace plugins::camera_orbbec_ego
{
inline constexpr int EGO_PID = 0x1201;
inline constexpr std::array EYES{ OB_FRAME_COLOR_LEFT, OB_FRAME_COLOR_RIGHT };

std::shared_ptr<ob::Context> make_context();
std::string identity(const ob::DeviceList& devices, std::uint32_t index);
std::shared_ptr<ob::Config> configure_video(const ob::Device& device,
                                            const Settings& settings,
                                            core::camera::GroupDescription& group);
void read_profile_intrinsics(const ob::VideoStreamProfile& profile, core::camera::StreamDescription& stream);
std::vector<std::string> read_calibration(const ob::Device& device, core::camera::GroupDescription& group);

class AppliedControls
{
public:
    AppliedControls(const ob::Device& device, const Settings& settings);
    ~AppliedControls() noexcept;
    AppliedControls(const AppliedControls&) = delete;
    AppliedControls& operator=(const AppliedControls&) = delete;

    void apply(const ob::Pipeline& video);

private:
    struct Control
    {
        OBPropertyID id;
        const char* name;
        std::optional<std::int32_t> requested;
        std::int32_t original;

        bool is_mode() const;
        void write(const ob::Device& device, std::int32_t value) const;
    };

    const ob::Device& m_device;
    std::vector<Control> m_controls;
    std::size_t m_attempted = 0;
};
} // namespace plugins::camera_orbbec_ego
