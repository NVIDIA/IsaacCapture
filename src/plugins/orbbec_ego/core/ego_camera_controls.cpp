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

using detail::describe_profiles;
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

    class PreflightPipeline
    {
    public:
        explicit PreflightPipeline(const std::shared_ptr<ob::Device>& device)
            : pipeline_(std::make_unique<ob::Pipeline>(device))
        {
        }

        ~PreflightPipeline()
        {
            if (const auto error = stop(); !error.empty())
                detail::log_warning() << error;
        }

        void start(const std::shared_ptr<ob::Config>& config,
                   const std::shared_ptr<detail::VideoStartupReadiness>& readiness)
        {
            // EGO encoded streams can time out in SDK pull mode while callback delivery works.
            pipeline_->start(config,
                             [readiness](std::shared_ptr<ob::FrameSet> frame_set)
                             {
                                 if (frame_set)
                                     readiness->observe(*frame_set);
                             });
            started_ = true;
        }

        std::string stop() noexcept
        {
            return stop_pipeline_noexcept(pipeline_, started_, "control preflight");
        }

    private:
        std::unique_ptr<ob::Pipeline> pipeline_;
        bool started_ = false;
    };

    const auto readiness = std::make_shared<detail::VideoStartupReadiness>(initial_video_profiles_);
    PreflightPipeline preflight(device_);
    preflight.start(make_video_config(active_profiles_, streams_), readiness);
    readiness->wait(config_.stop_requested);
    if (const auto error = preflight.stop(); !error.empty())
        throw std::runtime_error(error);

    for (const auto& setting : settings)
        validate_property_value(device_, find_property(device_, setting.name), setting.value);
    // Streaming can reset controls, and an SDK write can change a value before it reports an error.
    applied_controls_.remember(std::move(originals));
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
        try
        {
            verify_property_readback(device_, item, setting.value, "active-profile");
        }
        catch (const std::exception& error)
        {
            throw std::runtime_error("Ego uid=" + selected_device_uid_ + " firmware=" + selected_firmware_ +
                                     " active profiles [" + describe_profiles(active_profiles_) +
                                     "] changed a requested control: " + error.what());
        }
    }
}

EgoCamera::Impl::AppliedControls::~AppliedControls() noexcept
{
    try
    {
        if (const auto failure = restore(); !failure.empty())
            detail::log_error() << failure;
    }
    catch (const std::exception& error)
    {
        detail::log_error() << "Ego control restoration failed: " << error.what();
    }
    catch (...)
    {
        detail::log_error() << "Ego control restoration failed: unknown error";
    }
}

void EgoCamera::Impl::AppliedControls::remember(std::vector<PropertySetting> originals)
{
    originals_ = std::move(originals);
}

std::string EgoCamera::Impl::AppliedControls::restore()
{
    if (originals_.empty())
        return {};
    const auto originals = std::exchange(originals_, {});
    camera_.reacquire_device();
    std::string restore_error;
    for (auto it = originals.rbegin(); it != originals.rend(); ++it)
    {
        try
        {
            const auto item = find_property(camera_.device_, it->name);
            write_property(camera_.device_, item, it->value, false);
            verify_property_readback(camera_.device_, item, it->value, "restore");
            detail::log_info() << "Restored " << item.name << "=" << it->value << std::endl;
        }
        catch (const std::exception& error)
        {
            if (!restore_error.empty())
                restore_error += "; ";
            restore_error += "failed to restore " + it->name + ": " + error.what();
        }
    }
    return restore_error;
}

} // namespace plugins::ego
