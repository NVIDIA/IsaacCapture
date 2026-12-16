// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/umi_gripper/umi_gripper_connection.hpp"

#include <log_bridge/logger.hpp>

#include <algorithm>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace plugins::umi
{
namespace
{
constexpr auto kLogger = "isaaccapture.plugins.umi_gripper";
constexpr int64_t kSampleTimeoutNs = 250'000'000;
constexpr int64_t kRetryIntervalNs = 250'000'000;
} // namespace

UmiGripperConnection::UmiGripperConnection(Calibration calibration,
                                           std::optional<std::string> port,
                                           std::function<int64_t()> now_ns,
                                           DiscoveryPaths paths)
    : calibration_(std::move(calibration)), port_(std::move(port)), now_ns_(std::move(now_ns)), paths_(std::move(paths))
{
    status_.path = "/gripper";
}

void UmiGripperConnection::set_status(core::PluginDeviceState state, core::PluginDeviceReason reason, std::string error)
{
    if (!error.empty() && (state != status_.state || reason != status_.reason || error != status_.error))
        isaaccapture::Logger::get(kLogger)->warn("Gripper {}: {}", calibration_.serial(), error);
    status_.state = state;
    status_.reason = reason;
    status_.error = std::move(error);
}

std::chrono::nanoseconds UmiGripperConnection::retry_delay() const
{
    return std::chrono::nanoseconds(reader_ ? 0 : std::max<int64_t>(0, next_open_ns_ - now_ns_()));
}

void UmiGripperConnection::open_device()
{
    try
    {
        if (auto device = discover(port_, calibration_.serial(), paths_))
        {
            reader_.emplace(*device);
            // Report silence even if the first frame never arrives.
            sample_deadline_ns_ = now_ns_() + kSampleTimeoutNs;
            set_status(core::PluginDeviceState_DEGRADED, core::PluginDeviceReason_NO_CURRENT_DATA);
            isaaccapture::Logger::get(kLogger)->info(
                "Reading {} on {}; host arrival estimates sample time", calibration_.serial(), device->path);
            return;
        }
        set_status(core::PluginDeviceState_DISCONNECTED, core::PluginDeviceReason_NO_HARDWARE_SIGNAL,
                   "Waiting for UMI data interface");
    }
    catch (const std::invalid_argument& e)
    {
        set_status(core::PluginDeviceState_FAILED, core::PluginDeviceReason_DEVICE_ERROR, e.what());
    }
    catch (const std::system_error& e)
    {
        if (e.code() == std::errc::no_such_file_or_directory)
            set_status(core::PluginDeviceState_DISCONNECTED, core::PluginDeviceReason_NO_HARDWARE_SIGNAL, e.what());
        else
            set_status(core::PluginDeviceState_FAILED, core::PluginDeviceReason_DEVICE_ERROR, e.what());
    }
    next_open_ns_ = now_ns_() + kRetryIntervalNs;
}

void UmiGripperConnection::close_device()
{
    rejected_ += reader_->rejected();
    reader_.reset();
    const auto now = now_ns_();
    next_open_ns_ = now + kRetryIntervalNs;
    invalidate_sample(now);
}

void UmiGripperConnection::invalidate_sample(int64_t now_ns)
{
    sample_deadline_ns_.reset();
    // The live tracker caches its final sample when the collection goes quiet.
    if (last_frame_device_ns_ && last_valid_opening_m_)
        samples_.push_back({ *last_valid_opening_m_, false, now_ns, *last_frame_device_ns_ });
    last_frame_device_ns_.reset();
}

void UmiGripperConnection::process_frame(const Frame& frame)
{
    const auto device_ns = clock_.observe(frame);
    if (!device_ns)
        return;

    const auto opening = frame.can_stream_angle() ? calibration_.opening_m(frame.angle_deg) : std::nullopt;
    const auto received_ns = now_ns_();
    sample_deadline_ns_ = received_ns + kSampleTimeoutNs;
    last_frame_device_ns_ = *device_ns;
    if (opening)
        last_valid_opening_m_ = opening;
    if (last_valid_opening_m_)
    {
        samples_.push_back({ *last_valid_opening_m_, opening.has_value(), received_ns, *device_ns });
        ++sample_count_;
    }

    if (!frame.health)
        set_status(core::PluginDeviceState_DEGRADED, core::PluginDeviceReason_DEVICE_ERROR, "Missing encoder health");
    else if (!frame.encoder_healthy())
        set_status(core::PluginDeviceState_DEGRADED, core::PluginDeviceReason_DEVICE_ERROR,
                   "Encoder health code " + std::to_string(*frame.health));
    else if (!opening)
        set_status(core::PluginDeviceState_DEGRADED, core::PluginDeviceReason_CALIBRATION_FAILED,
                   "Angle outside calibrated travel");
    else
        set_status(core::PluginDeviceState_CONNECTED, core::PluginDeviceReason_NONE);
}

std::span<const GripperSample> UmiGripperConnection::poll()
{
    samples_.clear();
    if (!reader_ && now_ns_() >= next_open_ns_)
        open_device();
    if (!reader_)
        return {};

    try
    {
        for (const auto& frame : reader_->read_frames())
            process_frame(frame);
    }
    catch (const std::system_error& e)
    {
        close_device();
        set_status(core::PluginDeviceState_DISCONNECTED, core::PluginDeviceReason_NO_HARDWARE_SIGNAL, e.what());
        return samples_;
    }
    const auto now = now_ns_();
    if (sample_deadline_ns_ && now >= *sample_deadline_ns_)
    {
        invalidate_sample(now);
        set_status(core::PluginDeviceState_DEGRADED, core::PluginDeviceReason_NO_CURRENT_DATA, "Stale UMI data");
    }
    return samples_;
}

ConnectionStats UmiGripperConnection::stats() const
{
    return { sample_count_, rejected_ + (reader_ ? reader_->rejected() : 0), clock_.duplicates, clock_.gaps,
             clock_.resets };
}
} // namespace plugins::umi
