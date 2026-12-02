// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "diagnostics.hpp"
#include "metadata_sink.hpp"

#include <oxr/oxr_session.hpp>
#include <oxr_utils/os_time.hpp>
#include <plugin_utils/plugin_device_status_publisher.hpp>

#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <stop_token>
#include <thread>
#include <utility>

namespace plugins::ego
{
namespace
{
constexpr auto kStatusPublishInterval = std::chrono::milliseconds(250);

class DeviceStatusSink final : public IMetadataSink
{
public:
    DeviceStatusSink(std::shared_ptr<core::OpenXRSession> session, const std::string& plugin_root_id)
        : session_(std::move(session)),
          publisher_(std::make_unique<plugin_utils::PluginDeviceStatusPublisher>(session_->get_handles(), plugin_root_id)),
          latest_status_{ CaptureAvailability::Unknown, core::os_monotonic_now_ns(), {} },
          worker_([this](std::stop_token stop) { publish_loop(stop); })
    {
    }

    void on_frame_metadata(const CapturedFrame&) override
    {
    }

    void on_capture_status(const CaptureStatus& status) override
    {
        std::lock_guard lock(mutex_);
        if (worker_.get_stop_token().stop_requested() || status.observed_at_ns < latest_status_.observed_at_ns)
            return;
        status_changed_ = status_changed_ || status.availability != latest_status_.availability ||
                          status.error != latest_status_.error;
        latest_status_ = status;
        if (status_changed_)
            wake_.notify_one();
    }

    void close() override
    {
        worker_.request_stop();
        if (worker_.joinable())
            worker_.join();
        publisher_.reset();
        session_.reset();
    }

private:
    void publish_loop(std::stop_token stop)
    {
        auto next_status = std::chrono::steady_clock::now();
        while (true)
        {
            CaptureStatus status;
            {
                std::unique_lock lock(mutex_);
                wake_.wait_until(lock, stop, next_status, [this] { return status_changed_; });
                if (stop.stop_requested())
                    return;
                status = latest_status_;
                status_changed_ = false;
            }
            next_status = std::chrono::steady_clock::now() + kStatusPublishInterval;
            publish_status(status);
        }
    }

    void publish_status(const CaptureStatus& status)
    {
        try
        {
            plugin_utils::PluginDeviceStatusEntry entry{ .path = "/camera/ego",
                                                         .reason = core::PluginDeviceReason_NO_CURRENT_DATA,
                                                         .error = status.error };
            switch (status.availability)
            {
            case CaptureAvailability::Unknown:
                entry.state = core::PluginDeviceState_UNKNOWN;
                break;
            case CaptureAvailability::Absent:
                entry.state = core::PluginDeviceState_DISCONNECTED;
                entry.reason = core::PluginDeviceReason_NO_HARDWARE_SIGNAL;
                break;
            case CaptureAvailability::Starting:
            case CaptureAvailability::Recovering:
                entry.state = core::PluginDeviceState_DEGRADED;
                break;
            case CaptureAvailability::Streaming:
                entry.state = core::PluginDeviceState_CONNECTED;
                entry.reason = core::PluginDeviceReason_NONE;
                break;
            case CaptureAvailability::Failed:
                entry.state = core::PluginDeviceState_FAILED;
                entry.reason = core::PluginDeviceReason_DEVICE_ERROR;
                break;
            }
            // A blocked capture owner must age out; publishing is not a new observation.
            publisher_->publish_if_changed({ entry }, status.observed_at_ns);
            publish_warning_emitted_ = false;
        }
        catch (const std::exception& error)
        {
            if (!publish_warning_emitted_)
                detail::log_warning() << "Ego device status unavailable; capture continues: " << error.what();
            publish_warning_emitted_ = true;
        }
    }

    std::shared_ptr<core::OpenXRSession> session_;
    std::unique_ptr<plugin_utils::PluginDeviceStatusPublisher> publisher_;
    CaptureStatus latest_status_;
    bool status_changed_ = true;
    bool publish_warning_emitted_ = false;
    std::mutex mutex_;
    std::condition_variable_any wake_;
    std::jthread worker_;
};
} // namespace

std::unique_ptr<IMetadataSink> make_device_status_sink(std::shared_ptr<core::OpenXRSession> session,
                                                       const std::string& plugin_root_id)
{
    return std::make_unique<DeviceStatusSink>(std::move(session), plugin_root_id);
}
} // namespace plugins::ego
