// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "device_diagnostics.hpp"
#include "frame_liveness.hpp"
#include "inc/ego_camera/ego_camera.hpp"
#include "video_profile.hpp"

#include <libobsensor/ObSensor.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace plugins::ego
{

class Preview;

namespace detail
{
// SDK 2.9 builds place EGO callbacks on Device or DataAcquisitionDevice.
// Keep handle adoption and destruction matched to the selected SDK headers.
#if __has_include(<libobsensor/hpp/DataAcquisitionDevice.hpp>)
using EgoSdkDevice = ob::DataAcquisitionDevice;
#else
using EgoSdkDevice = ob::Device;
#endif

std::shared_ptr<EgoSdkDevice> adopt_ego_device(std::shared_ptr<ob::Device> device);

class RecoverableCaptureError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

class FatalReconnectError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

using ActiveProfiles = std::map<core::OrbbecEgoCameraStream, std::shared_ptr<ob::VideoStreamProfile>>;

OBFrameType to_ob_frame(core::OrbbecEgoCameraStream stream);
OBSensorType to_ob_sensor(core::OrbbecEgoCameraStream stream);
bool has_sensor(const std::shared_ptr<ob::Device>& device, OBSensorType sensor);
std::shared_ptr<ob::VideoStreamProfile> select_profile(const std::shared_ptr<ob::Device>& device,
                                                       const StreamConfig& stream,
                                                       const CaptureConfig& config);
std::shared_ptr<ob::Config> make_video_config(const ActiveProfiles& profiles, const std::vector<StreamConfig>& streams);
VideoProfiles video_profiles(const ActiveProfiles& profiles);
std::string describe_profiles(const VideoProfiles& profiles);
} // namespace detail

class EgoCamera::Impl
{
public:
    Impl(const CaptureConfig& config, const std::vector<StreamConfig>& streams, std::unique_ptr<FrameSink> sink);
    ~Impl();
    void start();
    void close();
    void update();
    void print_stats() const;
    const std::map<core::OrbbecEgoCameraStream, StreamStats>& stats() const;
    const AuxiliaryStats& auxiliary_stats() const;
    bool preview_closed() const;

private:
    struct ImuEvent
    {
        core::OrbbecEgoImuBatchT batch;
        int64_t local_ns = 0;
        int64_t device_ns = 0;
    };
    struct CalibrationEvent
    {
        core::OrbbecEgoCalibrationT calibration;
        int64_t local_ns = 0;
    };
    struct DeviceStateEvent
    {
        core::OrbbecEgoDeviceStateT state;
        int64_t local_ns = 0;
    };
    using PublishEvent = std::variant<ImuEvent, CalibrationEvent, DeviceStateEvent>;

    struct AsyncError
    {
        std::exception_ptr exception;
        std::string_view source;
    };

    struct PendingImu
    {
        std::vector<core::OrbbecEgoImuSample> samples;
        uint64_t sequence = 0;
        int64_t first_local_ns = 0;
        std::optional<float> latest_temperature_c;
    };

    static constexpr size_t kMaxQueuedEvents = 4096;

    class DeviceChangeRegistration;

    class Pipeline
    {
    public:
        explicit Pipeline(const char* name, const DeviceChangeRegistration* device_changes = nullptr)
            : name_(name), device_changes_(device_changes)
        {
        }
        ~Pipeline() noexcept;
        Pipeline(const Pipeline&) = delete;
        Pipeline& operator=(const Pipeline&) = delete;

        void open(const std::shared_ptr<ob::Device>& device);
        void start(const std::shared_ptr<ob::Config>& config, ob::Pipeline::FrameSetCallback callback);
        OBCalibrationParam calibration(const std::shared_ptr<ob::Config>& config) const;
        void stop();

    private:
        const char* name_;
        const DeviceChangeRegistration* device_changes_;
        std::unique_ptr<ob::Pipeline> pipeline_;
        bool started_ = false;
    };

    class DeviceStateRegistration
    {
    public:
        explicit DeviceStateRegistration(const DeviceChangeRegistration& device_changes)
            : device_changes_(device_changes)
        {
        }
        ~DeviceStateRegistration() noexcept;
        DeviceStateRegistration(const DeviceStateRegistration&) = delete;
        DeviceStateRegistration& operator=(const DeviceStateRegistration&) = delete;

        void start(const std::shared_ptr<detail::EgoSdkDevice>& device,
                   std::function<void(const OBEgoStateReport&)> callback);

    private:
        struct CallbackState
        {
            std::mutex mutex;
            std::function<void(const OBEgoStateReport&)> callback;
        };
        const DeviceChangeRegistration& device_changes_;
        std::shared_ptr<CallbackState> callback_;
        std::shared_ptr<detail::EgoSdkDevice> device_;
    };

    class DeviceChangeRegistration
    {
    public:
        DeviceChangeRegistration() = default;
        ~DeviceChangeRegistration() noexcept;
        DeviceChangeRegistration(const DeviceChangeRegistration&) = delete;
        DeviceChangeRegistration& operator=(const DeviceChangeRegistration&) = delete;

        void start(ob::Context& context, const std::string& uid);
        void track(const std::string& uid);
        bool removed() const;

    private:
        struct RemovalState
        {
            std::mutex mutex;
            std::string uid;
            std::atomic<bool> removed{ false };
        };
        std::shared_ptr<RemovalState> state_ = std::make_shared<RemovalState>();
        ob::Context* context_ = nullptr;
        OBCallbackId id_ = 0;
    };

    struct CaptureProducers
    {
        explicit CaptureProducers(const DeviceChangeRegistration& device_changes)
            : imu("IMU pipeline stop", &device_changes),
              video("video pipeline stop", &device_changes),
              device_state(device_changes)
        {
        }

        Pipeline imu;
        Pipeline video;
        DeviceStateRegistration device_state;
    };

    // Capture lifecycle and shutdown.
    void check_cancelled() const;
    void update_capture();
    void stop_capture_producers() noexcept;

    // Video capture.
    void start_video(const std::shared_ptr<ob::Config>& pipeline_config);
    void wait_for_video_delivery();
    void validate_video_liveness() const;
    void receive_video_frame_set(std::shared_ptr<ob::FrameSet> frame_set);
    void drain_video_frames(bool wait_for_frame = true);
    void report_dropped_video_frame_sets(uint64_t dropped);
    void process_frame_set(const std::shared_ptr<ob::FrameSet>& frame_set, int64_t arrival_time_local_common_clock_ns);

    // Device identity and recovery.
    static bool device_list_contains_uid(const std::shared_ptr<ob::DeviceList>& devices, const std::string& uid);
    bool is_selected_physical_device(const std::shared_ptr<ob::DeviceInfo>& info) const;
    std::shared_ptr<ob::Device> find_selected_device();
    void reacquire_device();
    void reset_stream_readiness();
    void stop_capture_for_reconnect();
    void begin_recovery(const std::string& reason);
    void attempt_reconnect();
    std::shared_ptr<ob::Config> start_reconnect_pipelines();
    void validate_reconnect_imu() const;
    void finish_reconnect(const std::shared_ptr<ob::Config>& pipeline_config);

    // Device controls.
    void prepare_controls(const std::vector<PropertySetting>& settings);
    void reapply_controls(std::string_view operation);
    void verify_active_controls();

    class AppliedControls
    {
    public:
        explicit AppliedControls(Impl& camera) : camera_(camera)
        {
        }
        ~AppliedControls() noexcept;
        AppliedControls(const AppliedControls&) = delete;
        AppliedControls& operator=(const AppliedControls&) = delete;

        void remember(std::vector<PropertySetting> originals);

    private:
        Impl& camera_;
        std::vector<PropertySetting> originals_;
    };

    // Auxiliary event publication.
    template <typename Event>
    void enqueue(Event&& event)
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (events_.size() >= kMaxQueuedEvents)
        {
            ++auxiliary_stats_.dropped_events;
            if (!async_error_.exception)
                async_error_.exception = std::make_exception_ptr(
                    std::runtime_error("Ego metadata queue is full; capture stopped to avoid silent loss"));
            return;
        }
        events_.emplace_back(std::forward<Event>(event));
        auxiliary_stats_.publish_queue_peak = std::max<uint64_t>(auxiliary_stats_.publish_queue_peak, events_.size());
    }

    void set_async_error(std::exception_ptr error, std::string_view source);
    AsyncError async_error() const;
    void rethrow_async_error() const;
    std::string describe_capture_error(const std::exception_ptr& error) const;
    std::string device_context() const;
    void drain_events();
    void publish_capture_status(CaptureAvailability availability, const std::string& error = {}) noexcept;
    DiagnosticOrigin diagnostic_origin(int64_t observed_at_ns) const;
    void publish_recovery_event(core::OrbbecEgoRecoveryStage stage, const std::string& reason);
    void capture_device_snapshot();
    void publish_calibration(const std::shared_ptr<ob::Config>& pipeline_config);
    void start_device_state();
    void publish_periodic_device_state(const std::string& final_error = {}, bool direct = false);

    // IMU capture.
    void add_imu_sample(core::OrbbecEgoImuSensor sensor,
                        const OBFloat3D& value,
                        std::optional<float> temperature,
                        uint64_t timestamp_us);
    void flush_imu(core::OrbbecEgoImuSensor sensor);
    void start_imu();
    void wait_for_auxiliary_readiness();
    void wait_for_active_auxiliary_readiness();
    void validate_auxiliary_liveness() const;

    CaptureConfig config_;
    std::unique_ptr<ob::Context> context_;
    std::shared_ptr<detail::EgoSdkDevice> device_;
    std::vector<StreamConfig> streams_;
    detail::ActiveProfiles active_profiles_;
    std::unique_ptr<FrameSink> sink_;
#if ORBBEC_EGO_ENABLE_PREVIEW
    std::unique_ptr<Preview> preview_;
#endif
    std::map<core::OrbbecEgoCameraStream, StreamStats> stats_;
    VideoLiveness video_liveness_;
    std::vector<PropertySetting> requested_controls_;
    AuxiliaryStats auxiliary_stats_;
    uint64_t reported_dropped_video_frame_sets_ = 0;
    int64_t last_drop_warning_ns_ = 0;
    PendingImu accel_pending_;
    PendingImu gyro_pending_;
    mutable std::mutex queue_mutex_;
    mutable std::mutex video_queue_mutex_;
    std::condition_variable video_queue_cv_;
    std::deque<std::pair<std::shared_ptr<ob::FrameSet>, int64_t>> video_frame_sets_;
    std::deque<PublishEvent> events_;
    AsyncError async_error_;
    std::string selected_device_uid_;
    std::string selected_device_serial_;
    uint16_t selected_device_vid_ = 0;
    uint16_t selected_device_pid_ = 0;
    std::string selected_firmware_;
    detail::VideoProfiles initial_video_profiles_;
    std::string recovery_reason_;
    std::string recovery_last_error_;
    std::chrono::steady_clock::time_point last_device_poll_{};
    std::chrono::steady_clock::time_point recovery_deadline_{};
    std::chrono::steady_clock::time_point next_reconnect_attempt_{};
    struct ReconnectImuObservation
    {
        std::chrono::steady_clock::time_point deadline;
        std::shared_ptr<ob::Config> pipeline_config;
    };
    std::optional<ReconnectImuObservation> reconnect_imu_observation_;
    int64_t capture_epoch_started_ns_ = 0;
    uint32_t capture_epoch_ = 0;
    std::atomic<bool> accepting_callbacks_{ true };
    std::atomic<bool> capture_active_{ false };
    std::atomic<bool> accel_ready_{ false };
    std::atomic<bool> gyro_ready_{ false };
    std::atomic<bool> active_accel_ready_{ false };
    std::atomic<bool> active_gyro_ready_{ false };
    std::atomic<int64_t> last_accel_arrival_ns_{ 0 };
    std::atomic<int64_t> last_gyro_arrival_ns_{ 0 };
    std::mutex auxiliary_readiness_mutex_;
    std::condition_variable auxiliary_readiness_wake_;
    bool recovering_ = false;
    bool recovery_device_present_ = false;
    bool closed_ = false;
    std::string capture_error_;
    // Producers borrow the removal listener and callback state. Controls restore while the SDK context is alive.
    std::optional<AppliedControls> applied_controls_{ std::in_place, *this };
    std::optional<DeviceChangeRegistration> device_changes_{ std::in_place };
    std::optional<CaptureProducers> producers_;
};

} // namespace plugins::ego
