// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "diagnostics.hpp"
#include "metadata_sink.hpp"

#include <deviceio_trackers/orbbec_ego_device_state_tracker.hpp>
#include <deviceio_trackers/orbbec_ego_frame_metadata_tracker.hpp>
#include <deviceio_trackers/orbbec_ego_imu_tracker.hpp>
#include <oxr/oxr_session.hpp>
#include <oxr_utils/os_time.hpp>
#include <pusherio/schema_pusher.hpp>
#include <schema/serialized.hpp>
#include <schema/tracker_metadata.hpp>

#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

namespace plugins::ego
{

namespace
{
constexpr size_t kMaxQueuedEvents = 4096;
constexpr auto kCalibrationPublishInterval = std::chrono::seconds(1);
class SchemaMetadataSink final : public IMetadataSink
{
public:
    SchemaMetadataSink(std::shared_ptr<core::OpenXRSession> session,
                       const std::vector<StreamConfig>& streams,
                       const std::string& collection_prefix,
                       bool enable_imu)
        : session_(std::move(session))
    {
        // Sizes come from the generated trackers; a reader with a different size gets no data.
        for (const auto& stream : streams)
        {
            const std::string name = core::EnumNameOrbbecEgoCameraStream(stream.camera);
            const auto collection = collection_prefix + "/" + name;
            if (core::tracker_metadata_collection_id(collection).size() >= XR_MAX_TENSOR_IDENTIFIER_SIZE)
                throw std::invalid_argument("EGO camera metadata collection name is too long: " + collection);
            pushers_.emplace(
                stream.camera, make_pusher(collection, "frame_metadata", "Ego frame metadata",
                                           core::OrbbecEgoFrameMetadataTracker::DEFAULT_MAX_FLATBUFFER_SIZE));
        }
        if (enable_imu)
        {
            constexpr size_t imu_size = core::OrbbecEgoImuTracker::DEFAULT_MAX_FLATBUFFER_SIZE;
            imu_pushers_.emplace(core::OrbbecEgoImuSensor_Accel,
                                 make_pusher(collection_prefix + "/Accel", "imu_batch", "Ego accelerometer", imu_size));
            imu_pushers_.emplace(core::OrbbecEgoImuSensor_Gyro,
                                 make_pusher(collection_prefix + "/Gyro", "imu_batch", "Ego gyroscope", imu_size));
        }
        device_state_pusher_ = make_pusher(collection_prefix + "/DeviceState", "device_state", "Ego device state",
                                           core::OrbbecEgoDeviceStateTracker::DEFAULT_MAX_FLATBUFFER_SIZE);
        publisher_ = std::thread([this] { publish_loop(); });
    }

    ~SchemaMetadataSink() override
    {
        try
        {
            close();
        }
        catch (const std::exception& error)
        {
            detail::log_error() << "Ego SchemaPusher shutdown failed: " << error.what() << std::endl;
        }
        catch (...)
        {
            detail::log_error() << "Ego SchemaPusher shutdown failed: unknown error" << std::endl;
        }
    }

    void on_frame_metadata(const CapturedFrame& frame) override
    {
        const auto it = pushers_.find(frame.metadata.stream);
        if (it == pushers_.end())
            return;

        enqueue<core::OrbbecEgoFrameMetadata>(*it->second, frame.metadata, frame.sample_time_local_common_clock_ns,
                                              frame.sample_time_raw_device_clock_ns);
    }

    void on_imu_batch(const core::OrbbecEgoImuBatchT& batch, int64_t local_ns, int64_t device_ns) override
    {
        if (const auto found = imu_pushers_.find(batch.sensor); found != imu_pushers_.end())
            enqueue<core::OrbbecEgoImuBatch>(*found->second, batch, local_ns, device_ns);
    }

    void set_calibration(const core::OrbbecEgoCalibrationT& value) override
    {
        if (!calibration_pushers_.empty())
            throw std::logic_error("EGO camera tracker calibration is already set");
        const auto sample = core::pack<core::OrbbecEgoCalibration>(value);
        for (const auto& [_, frame] : pushers_)
            calibration_pushers_.push_back(make_pusher(
                core::tracker_metadata_collection_id(frame->config().collection_id),
                std::string(core::TRACKER_METADATA_TENSOR_IDENTIFIER), "EGO camera calibration", sample.buffer().size()));
        push_calibration(sample);
        enqueue_task(
            [this, sample]
            {
                calibration_ = sample;
                next_calibration_push_ = std::chrono::steady_clock::now() + kCalibrationPublishInterval;
            });
    }

    void on_device_state(const core::OrbbecEgoDeviceStateT& state, int64_t local_ns, std::optional<int64_t> device_ns) override
    {
        if (device_state_pusher_)
            enqueue(*device_state_pusher_, state, local_ns, device_ns);
    }

    void close() override
    {
        {
            std::lock_guard<std::mutex> lock(publish_mutex_);
            stopping_ = true;
        }
        publish_wake_.notify_all();
        if (publisher_.joinable())
            publisher_.join();
        pushers_.clear();
        imu_pushers_.clear();
        calibration_pushers_.clear();
        device_state_pusher_.reset();
        session_.reset();
        const auto failure = error();
        if (!failure.empty())
            throw std::runtime_error("Ego SchemaPusher failed: " + failure);
    }

    std::string error() const override
    {
        std::lock_guard<std::mutex> lock(publish_mutex_);
        return publish_error_;
    }

private:
    std::unique_ptr<core::SchemaPusher> make_pusher(const std::string& collection,
                                                    const std::string& tensor,
                                                    const std::string& name,
                                                    size_t max_flatbuffer_size)
    {
        detail::log_info() << "  Metadata: " << collection << std::endl;
        return std::make_unique<core::SchemaPusher>(
            session_->get_handles(), core::SchemaPusherConfig{ .collection_id = collection,
                                                               .max_flatbuffer_size = max_flatbuffer_size,
                                                               .tensor_identifier = tensor,
                                                               .localized_name = name,
                                                               .app_name = "OrbbecEgoCameraPlugin" });
    }

    template <typename TableT>
    void enqueue(core::SchemaPusher& pusher,
                 const typename TableT::NativeTableType& value,
                 int64_t local_ns,
                 std::optional<int64_t> device_ns)
    {
        const auto payload = core::pack<TableT>(value);
        enqueue_task(
            [&pusher, payload, local_ns, device_ns]()
            {
                const auto bytes = payload.buffer();
                // XR_NVX1_push_tensor encodes an unavailable raw device timestamp as zero.
                pusher.push_buffer(bytes.data(), bytes.size(), local_ns, device_ns.value_or(0));
            });
    }

    // Diagnostics are best effort: an over-size push would fail every later push and stop
    // capture, so a long reason is shortened to fit, and an event that still does not fit is dropped.
    void enqueue(core::SchemaPusher& pusher,
                 const core::OrbbecEgoDeviceStateT& value,
                 int64_t local_ns,
                 std::optional<int64_t> device_ns)
    {
        constexpr size_t limit = core::OrbbecEgoDeviceStateTracker::DEFAULT_MAX_FLATBUFFER_SIZE;
        const size_t size = core::pack<core::OrbbecEgoDeviceState>(value).buffer().size();
        if (size <= limit)
        {
            enqueue<core::OrbbecEgoDeviceState>(pusher, value, local_ns, device_ns);
            return;
        }
        core::OrbbecEgoDeviceStateT shortened = value;
        std::string* reason = nullptr;
        if (auto* summary = shortened.event.AsOrbbecEgoCaptureSummary())
            reason = &summary->reason;
        else if (auto* recovery = shortened.event.AsOrbbecEgoRecoveryEvent())
            reason = &recovery->reason;
        constexpr std::string_view marker = "...";
        const size_t excess = size - limit + marker.size() + 16;
        if (reason && reason->size() > excess)
        {
            size_t keep = reason->size() - excess;
            while (keep > 0 && (static_cast<unsigned char>((*reason)[keep]) & 0xC0) == 0x80)
                --keep;
            reason->resize(keep);
            reason->append(marker);
            if (core::pack<core::OrbbecEgoDeviceState>(shortened).buffer().size() <= limit)
            {
                enqueue<core::OrbbecEgoDeviceState>(pusher, shortened, local_ns, device_ns);
                return;
            }
        }
        detail::log_warning() << "Ego device state event of " << size << " bytes exceeds the " << limit
                              << "-byte live limit; dropped from live publication" << std::endl;
    }

    void enqueue_task(std::function<void()> task)
    {
        std::lock_guard<std::mutex> lock(publish_mutex_);
        if (stopping_)
            throw std::runtime_error("Ego SchemaPusher is already closed");
        if (!publish_error_.empty())
            throw std::runtime_error("Ego SchemaPusher failed: " + publish_error_);
        if (tasks_.size() >= kMaxQueuedEvents)
            throw std::runtime_error("Ego SchemaPusher queue is full; capture stopped to avoid silent loss");
        if (tasks_.size() + 1 >= kMaxQueuedEvents * 85 / 100 && !warning_emitted_)
        {
            warning_emitted_ = true;
            detail::log_warning()
                << "Warning: Ego SchemaPusher queue reached 85%; capture will stop if it fills." << std::endl;
        }
        tasks_.push_back(std::move(task));
        publish_wake_.notify_one();
    }

    void push_calibration(const core::Serialized<core::OrbbecEgoCalibration>& sample)
    {
        const auto bytes = sample.buffer();
        const auto now = core::os_monotonic_now_ns();
        for (const auto& pusher : calibration_pushers_)
            pusher->push_buffer(bytes.data(), bytes.size(), now, 0);
    }

    void publish_loop()
    {
        while (true)
        {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(publish_mutex_);
                publish_wake_.wait_until(lock, next_calibration_push_, [this] { return stopping_ || !tasks_.empty(); });
                if (stopping_ && tasks_.empty())
                    return;
                if (!stopping_ && std::chrono::steady_clock::now() >= next_calibration_push_)
                {
                    task = [this] { push_calibration(calibration_); };
                    next_calibration_push_ = std::chrono::steady_clock::now() + kCalibrationPublishInterval;
                }
                else
                {
                    task = std::move(tasks_.front());
                    tasks_.pop_front();
                }
            }
            try
            {
                task();
            }
            catch (const std::exception& error)
            {
                std::lock_guard<std::mutex> lock(publish_mutex_);
                publish_error_ = error.what();
                next_calibration_push_ = std::chrono::steady_clock::time_point::max();
                tasks_.clear();
                detail::log_error() << "Ego SchemaPusher failure: " << publish_error_ << std::endl;
            }
        }
    }

    std::shared_ptr<core::OpenXRSession> session_;
    std::map<core::OrbbecEgoCameraStream, std::unique_ptr<core::SchemaPusher>> pushers_;
    std::map<core::OrbbecEgoImuSensor, std::unique_ptr<core::SchemaPusher>> imu_pushers_;
    std::vector<std::unique_ptr<core::SchemaPusher>> calibration_pushers_;
    core::Serialized<core::OrbbecEgoCalibration> calibration_;
    std::chrono::steady_clock::time_point next_calibration_push_ = std::chrono::steady_clock::time_point::max();
    std::unique_ptr<core::SchemaPusher> device_state_pusher_;
    mutable std::mutex publish_mutex_;
    std::condition_variable publish_wake_;
    std::deque<std::function<void()>> tasks_;
    std::thread publisher_;
    bool stopping_ = false;
    bool warning_emitted_ = false;
    std::string publish_error_;
};

}

std::unique_ptr<IMetadataSink> make_schema_metadata_sink(std::shared_ptr<core::OpenXRSession> session,
                                                         const std::vector<StreamConfig>& streams,
                                                         const std::string& prefix,
                                                         bool enable_imu)
{
    return std::make_unique<SchemaMetadataSink>(std::move(session), streams, prefix, enable_imu);
}

} // namespace plugins::ego
