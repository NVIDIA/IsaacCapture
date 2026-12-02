// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "metadata_sink.hpp"

#include "cancellation.hpp"
#include "diagnostics.hpp"
#include "frame_sink.hpp"

#include <oxr/oxr_session.hpp>
#include <plugin_utils/plugin_device_status_publisher.hpp>
#include <pusherio/schema_pusher.hpp>

#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

namespace plugins::ego
{

namespace
{
class CompositeMetadataSink final : public IMetadataSink
{
public:
    explicit CompositeMetadataSink(std::vector<std::unique_ptr<IMetadataSink>> sinks) : sinks_(std::move(sinks))
    {
    }

    void on_frame_metadata(const CapturedFrame& frame) override
    {
        for_each([&](auto& sink) { sink.on_frame_metadata(frame); });
    }

    void on_imu_batch(const core::OrbbecEgoImuBatchT& batch, int64_t local_ns, int64_t device_ns) override
    {
        for_each([&](auto& sink) { sink.on_imu_batch(batch, local_ns, device_ns); });
    }

    void on_calibration(const core::OrbbecEgoCalibrationT& calibration, int64_t local_ns, int64_t device_ns) override
    {
        for_each([&](auto& sink) { sink.on_calibration(calibration, local_ns, device_ns); });
    }

    void on_device_state(const core::OrbbecEgoDeviceStateT& state, int64_t local_ns, int64_t device_ns) override
    {
        for_each([&](auto& sink) { sink.on_device_state(state, local_ns, device_ns); });
    }

    void on_capture_status(const CaptureStatus& status) override
    {
        for_each([&](auto& sink) { sink.on_capture_status(status); });
    }

    void close() override
    {
        std::exception_ptr failure;
        for_each(
            [&failure](auto& sink)
            {
                try
                {
                    sink.close();
                }
                catch (...)
                {
                    if (!failure)
                        failure = std::current_exception();
                }
            });
        if (failure)
            std::rethrow_exception(failure);
    }

    std::string error() const override
    {
        for (const auto& sink : sinks_)
        {
            if (auto failure = sink->error(); !failure.empty())
                return failure;
        }
        return {};
    }

private:
    template <typename Function>
    void for_each(Function function)
    {
        for (auto& sink : sinks_)
            function(*sink);
    }

    std::vector<std::unique_ptr<IMetadataSink>> sinks_;
};
} // namespace

std::unique_ptr<IMetadataSink> compose_metadata_sinks(std::vector<std::unique_ptr<IMetadataSink>> sinks)
{
    return std::make_unique<CompositeMetadataSink>(std::move(sinks));
}

std::unique_ptr<IMetadataSink> attach_device_status_sink(
    std::unique_ptr<IMetadataSink> schema_sink, const std::function<std::unique_ptr<IMetadataSink>()>& create_status_sink)
{
    std::unique_ptr<IMetadataSink> status_sink;
    try
    {
        status_sink = create_status_sink();
    }
    catch (const std::runtime_error& error)
    {
        // A status transport failure can leave monitoring unavailable while metadata is still healthy.
        detail::log_warning() << "Ego device status unavailable at startup; capture continues: " << error.what();
        return schema_sink;
    }

    std::vector<std::unique_ptr<IMetadataSink>> sinks;
    sinks.push_back(std::move(schema_sink));
    sinks.push_back(std::move(status_sink));
    return compose_metadata_sinks(std::move(sinks));
}

std::unique_ptr<FrameSink> create_frame_sink(const std::vector<StreamConfig>& streams,
                                             const std::string& collection_prefix,
                                             const std::string& plugin_root_id,
                                             const std::function<bool()>& stop_requested)
{
    if (collection_prefix.empty())
        throw std::invalid_argument("--collection-prefix is required for capture");
    if (!plugin_root_id.empty())
        plugin_utils::PluginDeviceStatusPublisher::make_collection_id(plugin_root_id);
    detail::validate_frame_outputs(streams);
    auto session =
        std::make_shared<core::OpenXRSession>("OrbbecEgoCameraPlugin", core::SchemaPusher::get_required_extensions(),
                                              true, [&stop_requested] { check_capture_cancelled(stop_requested); });
    auto metadata_sink = make_schema_metadata_sink(session, streams, collection_prefix);
    if (!plugin_root_id.empty())
    {
        metadata_sink = attach_device_status_sink(
            std::move(metadata_sink), [&] { return make_device_status_sink(session, plugin_root_id); });
    }
    return std::make_unique<FrameSink>(streams, std::move(metadata_sink));
}

} // namespace plugins::ego
