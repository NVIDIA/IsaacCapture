// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "device_controls.hpp"
#include "diagnostics.hpp"
#include "ego_camera_impl.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <utility>

namespace plugins::ego
{

using detail::make_video_config;

void EgoCamera::Impl::reapply_controls(std::string_view operation)
{
    check_cancelled();
    for (const auto& setting : requested_controls_)
    {
        check_cancelled();
        const auto item = find_property(device_, setting.name);
        validate_property_value(device_, item, setting.value);
        if ((item.permission & OB_PERMISSION_READ) != 0)
        {
            // Bitrate cannot be rewritten while streaming; retain controls already at the requested value.
            const double tolerance = item.type == OB_FLOAT_PROPERTY ? std::max(1.0, std::abs(setting.value) * 1e-6) : 0.0;
            if (std::abs(read_property(device_, item) - setting.value) <= tolerance)
                continue;
        }
        write_property(device_, item, setting.value);
        if ((item.permission & OB_PERMISSION_READ) != 0)
            verify_property_readback(device_, item, setting.value, operation);
    }
}

void EgoCamera::Impl::prepare_controls(const std::vector<PropertySetting>& settings)
{
    requested_controls_.clear();
    std::vector<PropertySetting> originals;
    for (const auto& setting : settings)
    {
        const auto expected = std::find_if(requested_controls_.begin(), requested_controls_.end(),
                                           [&setting](const auto& current) { return current.name == setting.name; });
        if (expected == requested_controls_.end())
            requested_controls_.push_back(setting);
        else
            *expected = setting;
        const auto item = find_property(device_, setting.name);
        if ((item.permission & OB_PERMISSION_WRITE) == 0)
            throw std::invalid_argument(std::string(item.name) + " is read-only");
        if (!config_.persist_controls && (item.permission & OB_PERMISSION_READ) == 0)
        {
            throw std::invalid_argument(std::string(item.name) +
                                        " is write-only; use --persist-controls to acknowledge it cannot be restored");
        }
        if (!config_.persist_controls &&
            std::none_of(originals.begin(), originals.end(),
                         [&setting](const PropertySetting& original) { return original.name == setting.name; }))
        {
            originals.push_back({ setting.name, read_property(device_, item) });
        }
    }

    const auto readiness = std::make_shared<detail::VideoStartupReadiness>(initial_video_profiles_);
    Pipeline preflight("control preflight pipeline stop");
    preflight.open(device_);
    // EGO encoded streams can time out in SDK pull mode while callback delivery works.
    preflight.start(make_video_config(active_profiles_, streams_),
                    [readiness](std::shared_ptr<ob::FrameSet> frame_set)
                    {
                        if (frame_set)
                            readiness->observe(*frame_set);
                    });
    readiness->wait(config_.stop_requested);
    preflight.stop();

    for (const auto& setting : settings)
        validate_property_value(device_, find_property(device_, setting.name), setting.value);
    // Streaming can reset controls, and an SDK write can change a value before it reports an error.
    applied_controls_->remember(std::move(originals));
    for (const auto& setting : settings)
    {
        const auto item = find_property(device_, setting.name);
        write_property(device_, item, setting.value);
        if ((item.permission & OB_PERMISSION_READ) != 0)
            verify_property_readback(device_, item, setting.value, "set");
        detail::log_info() << "Set " << item.name << "=" << setting.value << std::endl;
    }
}

void EgoCamera::Impl::verify_active_controls()
{
    for (const auto& setting : requested_controls_)
    {
        const auto item = find_property(device_, setting.name);
        if ((item.permission & OB_PERMISSION_READ) == 0)
            continue;
        verify_property_readback(device_, item, setting.value, "active-profile");
    }
}

void EgoCamera::Impl::AppliedControls::remember(std::vector<PropertySetting> originals)
{
    originals_ = std::move(originals);
}

} // namespace plugins::ego
