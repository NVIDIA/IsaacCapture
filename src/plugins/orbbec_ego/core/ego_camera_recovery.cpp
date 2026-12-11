// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "calibration.hpp"
#include "diagnostics.hpp"
#include "ego_camera_impl.hpp"

#include <oxr_utils/os_time.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <thread>
#include <tuple>
#include <utility>

namespace plugins::ego
{

using detail::adopt_ego_device;
using detail::describe_profiles;
using detail::FatalReconnectError;
using detail::has_sensor;
using detail::make_video_config;
using detail::RecoverableCaptureError;
using detail::select_profile;
using detail::to_ob_sensor;

namespace
{
constexpr auto kReconnectPollInterval = std::chrono::milliseconds(20);
constexpr auto kReconnectImuObservationWindow = std::chrono::seconds(5);
constexpr auto kReconnectImuMaxSampleAge = std::chrono::milliseconds(500);

auto intrinsics_geometry(const core::OrbbecEgoCameraIntrinsicsT& eye)
{
    const auto& c = *eye.coefficients;
    return std::tuple{ eye.width, eye.height, eye.fx, eye.fy, eye.cx, eye.cy, eye.model, c.k1(),
                       c.k2(),    c.k3(),     c.k4(), c.k5(), c.k6(), c.p1(), c.p2() };
}

bool same_geometry(const core::OrbbecEgoCameraIntrinsicsT& a, const core::OrbbecEgoCameraIntrinsicsT& b)
{
    return intrinsics_geometry(a) == intrinsics_geometry(b);
}

bool same_geometry(const core::OrbbecEgoExtrinsicsT& a, const core::OrbbecEgoExtrinsicsT& b)
{
    const auto position = [](const core::Point& p) { return std::array{ p.x(), p.y(), p.z() }; };
    const auto rotation = [](const core::Quaternion& q, float sign) {
        return std::array{ sign * q.x(), sign * q.y(), sign * q.z(), sign * q.w() };
    };
    const auto& qa = a.pose->orientation();
    const auto& qb = b.pose->orientation();
    return position(a.pose->position()) == position(b.pose->position()) &&
           (rotation(qa, 1) == rotation(qb, 1) || rotation(qa, 1) == rotation(qb, -1));
}
} // namespace

void verify_reconnected_calibration(const core::OrbbecEgoCalibrationT& initial, const core::OrbbecEgoCalibrationT& current)
{
    // The published table describes only the geometry available at startup, including its original source.
    const char* missing = nullptr;
    const auto check = [&missing](const char* name, const auto& saved, const auto& observed)
    {
        if (!saved)
            return;
        if (!observed)
            missing = name;
        else if (!same_geometry(*saved, *observed))
            throw FatalReconnectError(std::string("camera calibration changed: ") + name);
    };
    check("color_left", initial.color_left, current.color_left);
    check("color_right", initial.color_right, current.color_right);
    check("left_to_right", initial.left_to_right, current.left_to_right);
    check("accel_to_left", initial.accel_to_left, current.accel_to_left);
    check("gyro_to_left", initial.gyro_to_left, current.gyro_to_left);
    if (missing)
        throw RecoverableCaptureError(std::string("cannot verify missing calibration field ") + missing);
}

bool EgoCamera::Impl::device_list_contains_uid(const std::shared_ptr<ob::DeviceList>& devices, const std::string& uid)
{
    if (!devices)
        return false;
    for (uint32_t index = 0; index < devices->getCount(); ++index)
    {
        try
        {
            // Read the removal snapshot without trying to open a disconnected device.
            const auto* candidate_uid = devices->getUid(index);
            if (candidate_uid && uid == candidate_uid)
                return true;
        }
        catch (const std::exception& error)
        {
            detail::log_warning()
                << "Ego could not read UID for removed device at index " << index << ": " << error.what();
        }
    }
    return false;
}

bool EgoCamera::Impl::is_selected_physical_device(const std::shared_ptr<ob::DeviceInfo>& info) const
{
    if (!info)
        return false;
    // SDK 2.9.0 EGO UIDs include the USB enumeration address and can change after a physical reconnect.
    if (!selected_device_serial_.empty())
    {
        return info->getSerialNumber() == selected_device_serial_ && info->getVid() == selected_device_vid_ &&
               info->getPid() == selected_device_pid_;
    }
    return info->getUid() == selected_device_uid_;
}

std::shared_ptr<ob::Device> EgoCamera::Impl::find_selected_device()
{
    const auto devices = context_->queryDeviceList();
    for (uint32_t index = 0; index < devices->getCount(); ++index)
    {
        const auto candidate = devices->getDevice(index);
        if (!is_selected_physical_device(candidate->getDeviceInfo()))
            continue;
        if (std::all_of(streams_.begin(), streams_.end(),
                        [&candidate](const StreamConfig& stream)
                        { return has_sensor(candidate, to_ob_sensor(stream.camera)); }))
        {
            return candidate;
        }
    }
    return nullptr;
}

void EgoCamera::Impl::reset_stream_readiness()
{
    accel_ready_.store(false, std::memory_order_release);
    gyro_ready_.store(false, std::memory_order_release);
    active_accel_ready_.store(false, std::memory_order_release);
    active_gyro_ready_.store(false, std::memory_order_release);
    last_accel_arrival_ns_.store(0, std::memory_order_release);
    last_gyro_arrival_ns_.store(0, std::memory_order_release);
    video_liveness_.reset();
}

void EgoCamera::Impl::stop_capture_for_reconnect()
{
    stop_capture_producers();
    drain_video_frames(false);
    flush_imu(core::OrbbecEgoImuSensor_Accel);
    flush_imu(core::OrbbecEgoImuSensor_Gyro);
    drain_events();
    active_profiles_.clear();
    device_.reset();
    reset_stream_readiness();
}

void EgoCamera::Impl::begin_recovery(const std::string& reason)
{
    publish_capture_status(
        device_changes_->removed() ? CaptureAvailability::Absent : CaptureAvailability::Recovering, reason);
    if (config_.reconnect_timeout_seconds == 0)
        throw RecoverableCaptureError(reason + "; automatic reconnect is disabled");
    if (recovering_)
        return;
    recovering_ = true;
    recovery_device_present_ = !device_changes_->removed();
    recovery_reason_ = reason;
    recovery_last_error_.clear();
    const auto now = std::chrono::steady_clock::now();
    recovery_deadline_ = now + std::chrono::seconds(config_.reconnect_timeout_seconds);
    next_reconnect_attempt_ = now;
    publish_recovery_event(core::OrbbecEgoRecoveryStage_Started, reason);
    detail::log_error() << "Ego device serial=" << selected_device_serial_ << " uid=" << selected_device_uid_
                        << " capture interrupted (" << reason << "); waiting up to "
                        << config_.reconnect_timeout_seconds << " seconds for the same physical device" << std::endl;
    stop_capture_for_reconnect();
}

void EgoCamera::Impl::validate_reconnect_imu() const
{
    const int64_t now = core::os_monotonic_now_ns();
    const auto is_recent = [now](const std::atomic<int64_t>& arrival)
    {
        const auto last_sample = arrival.load(std::memory_order_acquire);
        return last_sample != 0 && std::chrono::nanoseconds(now - last_sample) <= kReconnectImuMaxSampleAge;
    };
    std::string stalled;
    if (!is_recent(last_accel_arrival_ns_))
        stalled += " Accel";
    if (!is_recent(last_gyro_arrival_ns_))
        stalled += " Gyro";
    if (!stalled.empty())
    {
        throw std::runtime_error("No recent IMU samples at the end of reconnect observation:" + stalled);
    }
}

void EgoCamera::Impl::check_reconnect_deadline(std::chrono::steady_clock::time_point now)
{
    if (now < recovery_deadline_)
        return;
    std::string reason = "Ego device serial=" + selected_device_serial_ + " did not recover within " +
                         std::to_string(config_.reconnect_timeout_seconds) + " seconds";
    if (!recovery_last_error_.empty())
        reason += "; last restart error: " + recovery_last_error_;
    fail_reconnect(std::move(reason));
}

void EgoCamera::Impl::fail_reconnect(std::string reason)
{
    try
    {
        // Report the failure before teardown so a polling host can record it.
        publish_recovery_event(core::OrbbecEgoRecoveryStage_Failed, device_context() + ": " + reason);
    }
    catch (const std::exception& report_error)
    {
        reason += "; failed to publish recovery event: " + std::string(report_error.what());
    }
    try
    {
        stop_capture_for_reconnect();
    }
    catch (const std::exception& cleanup_error)
    {
        reason += "; cleanup failed: " + std::string(cleanup_error.what());
    }
    throw std::runtime_error(reason);
}

void EgoCamera::Impl::attempt_reconnect()
{
    check_cancelled();
    const auto now = std::chrono::steady_clock::now();
    // The search timeout limits finding the device. The restarted streams have their own readiness deadlines.
    if (!reconnect_imu_deadline_)
    {
        check_reconnect_deadline(now);
        if (now < next_reconnect_attempt_)
        {
            std::this_thread::sleep_until(std::min(now + kReconnectPollInterval, next_reconnect_attempt_));
            return;
        }
        next_reconnect_attempt_ = now + std::chrono::milliseconds(config_.reconnect_interval_milliseconds);
        ++auxiliary_stats_.reconnect_attempts;
    }
    try
    {
        if (reconnect_imu_deadline_)
        {
            if (device_changes_->removed())
                throw RecoverableCaptureError("Ego device removed during reconnect observation");
            rethrow_async_error();
            const auto deadline = *reconnect_imu_deadline_;
            if (now < deadline)
            {
                std::this_thread::sleep_until(std::min(now + kReconnectPollInterval, deadline));
                return;
            }
            validate_reconnect_imu();
            reconnect_imu_deadline_.reset();
            finish_reconnect();
            return;
        }

        if (!start_reconnect_pipelines())
            return;
        if (config_.enable_imu)
        {
            // IMU can deliver initial samples and then stall after video starts.
            reconnect_imu_deadline_ = std::chrono::steady_clock::now() + kReconnectImuObservationWindow;
            return;
        }
        finish_reconnect();
    }
    catch (const CaptureCancelled&)
    {
        throw;
    }
    catch (const FatalReconnectError& error)
    {
        fail_reconnect("Ego reconnect cannot safely continue: " + std::string(error.what()));
    }
    catch (...)
    {
        recovery_last_error_ = describe_capture_error(std::current_exception());
        const auto sink_failure = sink_->metadata_error();
        if (device_changes_->removed())
            recovery_device_present_ = false;
        detail::log_error() << "Ego reconnect attempt " << auxiliary_stats_.reconnect_attempts << " failed for "
                            << device_context() << ": " << recovery_last_error_ << std::endl;
        if (sink_failure.empty())
            check_reconnect_deadline(std::chrono::steady_clock::now());
        try
        {
            stop_capture_for_reconnect();
        }
        catch (const std::exception& cleanup_error)
        {
            recovery_last_error_ += "; cleanup failed: " + std::string(cleanup_error.what());
        }
        if (!sink_failure.empty())
            throw std::runtime_error("Ego metadata publication failed during reconnect: " + sink_failure);
    }
}

bool EgoCamera::Impl::start_reconnect_pipelines()
{
    auto recovered_device = find_selected_device();
    if (!recovered_device)
    {
        recovery_device_present_ = false;
        publish_capture_status(CaptureAvailability::Absent, recovery_reason_);
        return false;
    }
    recovery_device_present_ = true;
    publish_capture_status(CaptureAvailability::Recovering, recovery_reason_);
    const auto recovered_info = recovered_device->getDeviceInfo();
    const auto recovered_uid = recovered_info->getUid();
    const auto firmware = recovered_info->getFirmwareVersion();
    if (firmware != selected_firmware_)
        throw FatalReconnectError("firmware changed from " + selected_firmware_ + " to " + firmware);
    if (recovered_uid != selected_device_uid_)
    {
        detail::log_info()
            << "Ego device serial=" << selected_device_serial_ << " re-enumerated from uid=" << selected_device_uid_
            << " to uid=" << recovered_uid << std::endl;
    }
    device_ = adopt_ego_device(std::move(recovered_device));
    selected_device_uid_ = recovered_uid;
    device_changes_->track(recovered_uid);
    for (const auto& stream : streams_)
    {
        const auto profile = select_profile(device_, stream, config_);
        validate_resolved_stream_config(stream, profile->getFps());
        active_profiles_.emplace(stream.camera, profile);
    }
    const auto resolved_profiles = detail::video_profiles(active_profiles_);
    if (resolved_profiles != initial_video_profiles_)
    {
        throw FatalReconnectError("resolved profiles changed to [" + describe_profiles(resolved_profiles) + "]");
    }

    reset_stream_readiness();
    producers_.emplace(*device_changes_);
    accepting_callbacks_.store(true, std::memory_order_release);
    const auto pipeline_config = make_video_config(active_profiles_, streams_);
    start_device_state();
    if (config_.enable_imu)
        start_imu();
    wait_for_auxiliary_readiness();
    producers_->video.open(device_);
    start_video(pipeline_config);
    return true;
}

void EgoCamera::Impl::finish_reconnect()
{
    try
    {
        reapply_controls("reconnect");
    }
    catch (const CaptureCancelled&)
    {
        throw;
    }
    catch (const std::exception& error)
    {
        throw FatalReconnectError("failed to restore requested controls: " + std::string(error.what()));
    }
    verify_active_controls();

    verify_reconnected_calibration(initial_calibration_, read_calibration());

    // A failed attempt may leave published records in this epoch.
    ++capture_epoch_;
    auxiliary_stats_.capture_epoch = capture_epoch_;
    // A restart may reset device counters; reset continuity checks and encoded-video gates.
    for (auto& [_, stats] : stats_)
        stats.epoch_frame_count = 0;
    sink_->begin_capture_epoch();
    capture_epoch_started_ns_ = core::os_monotonic_now_ns();
    capture_active_.store(true, std::memory_order_release);
    wait_for_active_auxiliary_readiness();
    publish_periodic_device_state();
    ++auxiliary_stats_.successful_reconnects;
    recovering_ = false;
    publish_recovery_event(core::OrbbecEgoRecoveryStage_Recovered, recovery_reason_);
    publish_capture_status(CaptureAvailability::Streaming);
    detail::log_info()
        << "Ego device " << selected_device_uid_ << " recovered as capture epoch " << capture_epoch_ << std::endl;
}

void EgoCamera::Impl::reacquire_device()
{
    const auto devices = context_->queryDeviceList();
    for (uint32_t index = 0; index < devices->getCount(); ++index)
    {
        const auto candidate = devices->getDevice(index);
        if (is_selected_physical_device(candidate->getDeviceInfo()))
        {
            selected_device_uid_ = candidate->getDeviceInfo()->getUid();
            device_ = adopt_ego_device(candidate);
            return;
        }
    }
    throw std::runtime_error("Ego device " + selected_device_uid_ + " disconnected before controls restored");
}

} // namespace plugins::ego
