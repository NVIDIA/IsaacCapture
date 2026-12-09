// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#if ORBBEC_EGO_ENABLE_PREVIEW
#    include "preview.hpp"
#endif

#include "cancellation.hpp"
#include "device_controls.hpp"
#include "diagnostics.hpp"
#include "ego_camera_impl.hpp"
#include "frame_sink.hpp"

#include <oxr_utils/os_time.hpp>

#include <iostream>
#include <utility>

namespace plugins::ego
{

using detail::adopt_ego_device;
using detail::describe_profiles;
using detail::has_sensor;
using detail::make_video_config;
using detail::RecoverableCaptureError;
using detail::select_profile;
using detail::to_ob_sensor;

namespace
{

bool already_inactive(const ob::Error& error)
{
    // Only confirmed device removal can make this SDK call-sequence error benign.
    return error.getStatus() == OB_ERROR_WRONG_API_CALL_SEQUENCE &&
           error.getExceptionType() == OB_EXCEPTION_TYPE_WRONG_API_CALL_SEQUENCE && error.what() &&
           std::string_view(error.what()).starts_with("Device is deactivated/disconnected! DeviceComponentId:");
}

void log_sdk_release(std::string_view operation, const auto& release, bool device_removed = false) noexcept
{
    try
    {
        try
        {
            release();
        }
        catch (const std::exception& error)
        {
            const auto* sdk_error = dynamic_cast<const ob::Error*>(&error);
            if (device_removed && sdk_error && already_inactive(*sdk_error))
                detail::log_info()
                    << "Ego " << operation << " already inactive after confirmed removal: " << error.what();
            else
                detail::log_error() << "Ego " << operation << " failed: " << error.what();
        }
        catch (...)
        {
            detail::log_error() << "Ego " << operation << " failed: unknown error";
        }
    }
    catch (...)
    {
        // Resource destructors must not replace an exception already unwinding.
    }
}

const char* prepare_sdk_logging()
{
    static std::once_flag once;
    std::call_once(once,
                   []
                   {
                       const auto logger = isaaccapture::Logger::get("isaaccapture.plugins.orbbec_ego.sdk");
                       // Global severity resets every SDK sink; disable native sinks after it.
                       ob::Context::setLoggerSeverity(OB_LOG_SEVERITY_DEBUG);
                       ob::Context::setLoggerToConsole(OB_LOG_SEVERITY_NONE);
                       ob::Context::setLoggerToFile(OB_LOG_SEVERITY_NONE, "");
                       ob::Context::setLoggerToCallback(
                           OB_LOG_SEVERITY_DEBUG,
                           [logger](OBLogSeverity severity, const char* message)
                           {
                               const auto level = severity == OB_LOG_SEVERITY_DEBUG ? spdlog::level::debug :
                                                  severity == OB_LOG_SEVERITY_INFO  ? spdlog::level::info :
                                                  severity == OB_LOG_SEVERITY_WARN  ? spdlog::level::warn :
                                                  severity == OB_LOG_SEVERITY_FATAL ? spdlog::level::critical :
                                                                                      spdlog::level::err;
                               // Vendor callbacks must not unwind into the SDK.
                               try
                               {
                                   std::string line = message ? message : "";
                                   while (!line.empty() && (line.back() == '\n' || line.back() == '\r'))
                                       line.pop_back();
                                   logger->log(level, "{}", line);
                               }
                               catch (...)
                               {
                               }
                           });
                   });
    return "";
}

} // namespace

namespace detail
{

std::shared_ptr<EgoSdkDevice> adopt_ego_device(std::shared_ptr<ob::Device> device)
{
#if __has_include(<libobsensor/hpp/DataAcquisitionDevice.hpp>)
    return EgoSdkDevice::fromDevice(std::move(device));
#else
    return device;
#endif
}

} // namespace detail

EgoCamera::Impl::Impl(const CaptureConfig& config, const std::vector<StreamConfig>& streams, std::unique_ptr<FrameSink> sink)
    : config_(config),
      context_(std::make_unique<ob::Context>(prepare_sdk_logging())),
      streams_(streams),
      sink_(std::move(sink))
{
}

void EgoCamera::Impl::start()
{
    const auto& config = config_;
#if !ORBBEC_EGO_ENABLE_PREVIEW
    if (config_.preview)
    {
        throw std::runtime_error(
            "SDL preview is not available in this build. Reconfigure with -DORBBEC_EGO_ENABLE_PREVIEW=ON.");
    }
#endif
#if defined(__linux__) || defined(__ANDROID__)
    context_->setUvcBackendType(OB_UVC_BACKEND_TYPE_LIBUVC);
#endif
    publish_capture_status(CaptureAvailability::Unknown);
    check_cancelled();
    const auto devices = context_->queryDeviceList();
    if (devices->getCount() == 0)
    {
        publish_capture_status(CaptureAvailability::Absent);
        throw std::runtime_error("No Ego devices found. Check USB connection and udev permissions.");
    }

    for (uint32_t index = 0; index < devices->getCount(); ++index)
    {
        check_cancelled();
        const auto candidate = devices->getDevice(index);
        if (!config.device_uid.empty() && candidate->getDeviceInfo()->getUid() != config.device_uid)
            continue;
        bool supports_requested_streams = true;
        for (const auto& stream : streams_)
            supports_requested_streams = supports_requested_streams && has_sensor(candidate, to_ob_sensor(stream.camera));
        if (supports_requested_streams)
        {
            // Adopt the EGO callback owner before pipelines; newer SDK
            // wrappers transfer the base device handle.
            device_ = adopt_ego_device(candidate);
            break;
        }
    }
    if (!device_)
        throw std::runtime_error("No Ego device matches the requested UID and ColorLeft/ColorRight sensors.");
    const auto selected_info = device_->getDeviceInfo();
    selected_device_uid_ = selected_info->getUid();
    selected_device_serial_ = selected_info->getSerialNumber();
    selected_device_vid_ = selected_info->getVid();
    selected_device_pid_ = selected_info->getPid();
    selected_firmware_ = selected_info->getFirmwareVersion();
    publish_capture_status(CaptureAvailability::Starting);

    try
    {
        for (const auto& stream : streams_)
        {
            const auto profile = select_profile(device_, stream, config);
            active_profiles_.emplace(stream.camera, profile);
        }
        initial_video_profiles_ = detail::video_profiles(active_profiles_);
        for (const auto& stream : streams_)
            validate_resolved_stream_config(stream, initial_video_profiles_.at(stream.camera).fps);
        const auto pipeline_config = make_video_config(active_profiles_, streams_);

        std::vector<PropertySetting> settings = config.properties;
        if (config.bitrate != 0)
            settings.push_back({ "OB_PROP_COLOR_BITRATE_INT", static_cast<double>(config.bitrate) });
        if (config.dynamic_bitrate.has_value())
            settings.push_back({ "OB_PROP_COLOR_DYNAMIC_BITRATE_ENABLE_BOOL", *config.dynamic_bitrate ? 1.0 : 0.0 });
        if (!settings.empty())
            prepare_controls(settings);
        capture_device_snapshot();
        producers_.emplace(*device_changes_);
        producers_->video.open(device_);
#if ORBBEC_EGO_ENABLE_PREVIEW
        if (config_.preview)
            preview_ = std::make_unique<Preview>();
#endif
        publish_calibration();
        start_device_state();
        if (config_.enable_imu)
            start_imu();
        wait_for_auxiliary_readiness();
        start_video(pipeline_config);
        // SDK stream startup can reset image controls; reapply before capture begins.
        reapply_controls("startup");
        verify_active_controls();
        capture_epoch_started_ns_ = core::os_monotonic_now_ns();
        capture_active_.store(true, std::memory_order_release);
        publish_periodic_device_state();
        wait_for_active_auxiliary_readiness();
        device_changes_->start(*context_, selected_device_uid_);
        publish_capture_status(CaptureAvailability::Streaming);
        detail::log_info() << "Ego pipeline started for " << selected_device_uid_ << std::endl;
    }
    catch (const CaptureCancelled&)
    {
        throw;
    }
    catch (...)
    {
        const auto reason = device_context() + " startup failed: " + describe_capture_error(std::current_exception());
        publish_capture_status(CaptureAvailability::Failed, reason);
        detail::log_error() << reason;
        throw;
    }
}

std::string EgoCamera::Impl::device_context() const
{
    return "Ego uid=" + selected_device_uid_ + " firmware=" + selected_firmware_ + " profiles [" +
           describe_profiles(initial_video_profiles_) + "]";
}

EgoCamera::Impl::~Impl() = default;

EgoCamera::Impl::Pipeline::~Pipeline() noexcept
{
    log_sdk_release(
        name_, [this] { stop(); }, device_changes_ && device_changes_->removed());
}

void EgoCamera::Impl::Pipeline::open(const std::shared_ptr<ob::Device>& device)
{
    pipeline_ = std::make_unique<ob::Pipeline>(device);
}

void EgoCamera::Impl::Pipeline::start(const std::shared_ptr<ob::Config>& config, ob::Pipeline::FrameSetCallback callback)
{
    pipeline_->start(config, std::move(callback));
    started_ = true;
}

OBCalibrationParam EgoCamera::Impl::Pipeline::calibration(const std::shared_ptr<ob::Config>& config) const
{
    return pipeline_->getCalibrationParam(config);
}

void EgoCamera::Impl::Pipeline::stop()
{
    auto pipeline = std::move(pipeline_);
    if (!std::exchange(started_, false))
        return;
    const auto started = std::chrono::steady_clock::now();
    pipeline->stop();
    pipeline.reset();
    detail::log_info()
        << "Ego " << name_ << " completed in "
        << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count() << " ms";
}

EgoCamera::Impl::DeviceStateRegistration::~DeviceStateRegistration() noexcept
{
    if (!device_)
        return;
    log_sdk_release(
        "device-state callback clear",
        [this]
        {
            {
                // Wait for a running callback before clearing the SDK registration.
                std::lock_guard lock(callback_->mutex);
                callback_->callback = {};
            }
            device_->clearEgoStateCallback();
        },
        device_changes_.removed());
}

void EgoCamera::Impl::DeviceStateRegistration::start(const std::shared_ptr<detail::EgoSdkDevice>& device,
                                                     std::function<void(const OBEgoStateReport&)> callback)
{
    callback_ = std::make_shared<CallbackState>();
    callback_->callback = std::move(callback);
    device_ = device;
    device_->setEgoStateCallback(
        [state = callback_](const OBEgoStateReport& report)
        {
            std::lock_guard lock(state->mutex);
            if (state->callback)
                state->callback(report);
        });
}

EgoCamera::Impl::DeviceChangeRegistration::~DeviceChangeRegistration() noexcept
{
    if (context_)
        log_sdk_release("device-change callback unregister", [this] { context_->unregisterDeviceChangedCallback(id_); });
}

void EgoCamera::Impl::DeviceChangeRegistration::start(ob::Context& context, const std::string& uid)
{
    track(uid);
    id_ = context.registerDeviceChangedCallback(
        [state = state_](const std::shared_ptr<ob::DeviceList>& removed, const std::shared_ptr<ob::DeviceList>&)
        {
            std::lock_guard lock(state->mutex);
            if (device_list_contains_uid(removed, state->uid))
                state->removed.store(true, std::memory_order_release);
        });
    context_ = &context;
}

void EgoCamera::Impl::DeviceChangeRegistration::track(const std::string& uid)
{
    std::lock_guard lock(state_->mutex);
    state_->uid = uid;
    state_->removed.store(false, std::memory_order_release);
}

bool EgoCamera::Impl::DeviceChangeRegistration::removed() const
{
    return state_->removed.load(std::memory_order_acquire);
}

EgoCamera::Impl::AppliedControls::~AppliedControls() noexcept
{
    if (originals_.empty())
        return;
    log_sdk_release("control restoration",
                    [this]
                    {
                        camera_.reacquire_device();
                        for (auto it = originals_.rbegin(); it != originals_.rend(); ++it)
                        {
                            log_sdk_release("control property restore",
                                            [this, &it]
                                            {
                                                const auto item = find_property(camera_.device_, it->name);
                                                write_property(camera_.device_, item, it->value, false);
                                                verify_property_readback(camera_.device_, item, it->value, "restore");
                                                detail::log_info() << "Restored " << item.name << "=" << it->value;
                                            });
                        }
                    });
}

void EgoCamera::Impl::stop_capture_producers() noexcept
{
    // Freeze callbacks before stopping producers so SDK stop latency cannot
    // turn post-stop frames into queue overflow or a longer recording tail.
    accepting_callbacks_.store(false, std::memory_order_release);
    capture_active_.store(false, std::memory_order_release);
    producers_.reset();
    reconnect_imu_deadline_.reset();
}

void EgoCamera::Impl::check_cancelled() const
{
    check_capture_cancelled(config_.stop_requested);
}

void EgoCamera::Impl::close()
{
    if (std::exchange(closed_, true))
        return;
    const auto shutdown_started = std::chrono::steady_clock::now();
    stop_capture_producers();
    device_changes_.reset();

    std::exception_ptr failure;
    try
    {
        drain_video_frames(false);
    }
    catch (...)
    {
        failure = std::current_exception();
    }
    try
    {
        sink_->close_media();
    }
    catch (...)
    {
        if (!failure)
            failure = std::current_exception();
    }
    applied_controls_.reset();
    active_profiles_.clear();
    device_.reset();
    context_.reset();

    try
    {
        flush_imu(core::OrbbecEgoImuSensor_Accel);
        flush_imu(core::OrbbecEgoImuSensor_Gyro);
        drain_events();
        if (!failure)
            failure = async_error().exception;
        auto reason = failure ? describe_capture_error(failure) : capture_error_;
        if (reason.empty() && recovering_)
        {
            reason = "Ego capture stopped before device recovery completed";
            detail::log_warning() << reason;
        }
        publish_periodic_device_state(reason, true);
    }
    catch (...)
    {
        if (!failure)
            failure = std::current_exception();
    }

    try
    {
        sink_->close_metadata();
    }
    catch (...)
    {
        if (!failure)
            failure = std::current_exception();
    }
    if (failure)
        std::rethrow_exception(failure);
    detail::log_info()
        << "Ego shutdown completed in "
        << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - shutdown_started).count()
        << " ms.";
}

void EgoCamera::Impl::update()
{
    if (closed_)
        return;
#if ORBBEC_EGO_ENABLE_PREVIEW
    if (preview_)
    {
        preview_->update();
        if (preview_->closed())
            return;
    }
#endif
    try
    {
        update_capture();
    }
    catch (const CaptureCancelled&)
    {
        throw;
    }
    catch (...)
    {
        capture_error_ = describe_capture_error(std::current_exception());
        publish_capture_status(CaptureAvailability::Failed, device_context() + ": " + capture_error_);
        throw;
    }
}

void EgoCamera::Impl::update_capture()
{
    if (recovering_)
    {
        publish_capture_status(
            recovery_device_present_ ? CaptureAvailability::Recovering : CaptureAvailability::Absent, recovery_reason_);
        attempt_reconnect();
        return;
    }
    const bool device_removed = device_changes_->removed();
    // Only removal and liveness failures select the recovery path here.
    if (!device_removed)
        rethrow_async_error();
    try
    {
        if (device_removed)
            throw RecoverableCaptureError("SDK reported removal of UID " + selected_device_uid_);
        if (const auto error = sink_->metadata_error(); !error.empty())
            throw std::runtime_error("Ego metadata publication failed: " + error);
        drain_events();
        drain_video_frames();
        validate_video_liveness();
        validate_auxiliary_liveness();
        publish_capture_status(CaptureAvailability::Streaming);
        if (std::chrono::steady_clock::now() - last_device_poll_ >= std::chrono::seconds(5))
            publish_periodic_device_state();
        drain_events();
        if (const auto error = sink_->metadata_error(); !error.empty())
            throw std::runtime_error("Ego metadata publication failed: " + error);
    }
    catch (const RecoverableCaptureError& error)
    {
        begin_recovery(error.what());
    }
}

void EgoCamera::Impl::print_stats() const
{
    uint64_t dropped_video_frame_sets = 0;
    AuxiliaryStats auxiliary_stats;
    auxiliary_stats.accel_samples = auxiliary_stats_.accel_samples;
    auxiliary_stats.gyro_samples = auxiliary_stats_.gyro_samples;
    {
        std::lock_guard<std::mutex> lock(video_queue_mutex_);
        dropped_video_frame_sets = auxiliary_stats_.dropped_video_frame_sets;
    }
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        auxiliary_stats.publish_queue_peak = auxiliary_stats_.publish_queue_peak;
        auxiliary_stats.dropped_events = auxiliary_stats_.dropped_events;
    }
    for (const auto& [stream, stats] : stats_)
    {
        detail::log_info()
            << "  " << core::EnumNameOrbbecEgoCameraStream(stream) << ": " << stats.frame_count << " frames, "
            << stats.byte_count << " bytes, " << stats.sequence_gaps << " sequence gaps" << std::endl;
    }
    detail::log_info()
        << "  IMU: accel=" << auxiliary_stats.accel_samples << " gyro=" << auxiliary_stats.gyro_samples
        << " samples; queue_peak=" << auxiliary_stats.publish_queue_peak
        << " dropped=" << auxiliary_stats.dropped_events << " video_frame_sets_dropped=" << dropped_video_frame_sets
        << "; capture_epoch=" << auxiliary_stats_.capture_epoch
        << " reconnect_attempts=" << auxiliary_stats_.reconnect_attempts
        << " successful_reconnects=" << auxiliary_stats_.successful_reconnects << std::endl;
}

const std::map<core::OrbbecEgoCameraStream, StreamStats>& EgoCamera::Impl::stats() const
{
    return stats_;
}

const AuxiliaryStats& EgoCamera::Impl::auxiliary_stats() const
{
    return auxiliary_stats_;
}

bool EgoCamera::Impl::preview_closed() const
{
#if ORBBEC_EGO_ENABLE_PREVIEW
    return preview_ && preview_->closed();
#else
    return false;
#endif
}

EgoCamera::EgoCamera(const CaptureConfig& config, const std::vector<StreamConfig>& streams, std::unique_ptr<FrameSink> sink)
{
    detail::validate_stereo_streams(streams);
    impl_ = std::make_unique<Impl>(config, streams, std::move(sink));
    impl_->start();
}

EgoCamera::~EgoCamera() = default;

void EgoCamera::update()
{
    impl_->update();
}

void EgoCamera::close()
{
    impl_->close();
}

void EgoCamera::print_stats() const
{
    impl_->print_stats();
}

const std::map<core::OrbbecEgoCameraStream, StreamStats>& EgoCamera::stats() const
{
    return impl_->stats();
}

const AuxiliaryStats& EgoCamera::auxiliary_stats() const
{
    return impl_->auxiliary_stats();
}

bool EgoCamera::preview_closed() const
{
    return impl_->preview_closed();
}

void EgoCamera::list_capabilities(const CaptureConfig& config)
{
    ob::Context context(prepare_sdk_logging());
#if defined(__linux__) || defined(__ANDROID__)
    context.setUvcBackendType(OB_UVC_BACKEND_TYPE_LIBUVC);
#endif
    const auto devices = context.queryDeviceList();
    for (uint32_t index = 0; index < devices->getCount(); ++index)
    {
        const auto device = devices->getDevice(index);
        if (config.device_uid.empty() || device->getDeviceInfo()->getUid() == config.device_uid)
        {
            print_capabilities(device);
            return;
        }
    }
    throw std::runtime_error("No matching Ego device found");
}

} // namespace plugins::ego
