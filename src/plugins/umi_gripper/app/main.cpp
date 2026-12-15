// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "calibrate.hpp"

#include <log_bridge/logger.hpp>
#include <oxr_utils/os_time.hpp>
#include <plugin_utils/openxr_plugin_session.hpp>
#include <plugin_utils/plugin_device_status_publisher.hpp>
#include <schema/joint_state_generated.h>
#include <umi_gripper/calibration.hpp>

#include <chrono>
#include <csignal>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace
{
using namespace plugins::umi;
using namespace std::chrono_literals;
volatile std::sig_atomic_t stopping = 0;
constexpr auto kLogger = "isaaccapture.plugins.umi_gripper";
constexpr auto kPath = "/gripper";
constexpr int64_t kSampleTimeoutNs = 250'000'000;

struct Options
{
    bool calibration = false;
    std::string config;
    std::string serial;
    std::string port;
    std::string collection = "umi_gripper";
    std::string root;
    std::optional<double> radius_mm;
};

Options parse(int argc, char** argv)
{
    Options options;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg(argv[i]);
        if (arg == "calibrate")
        {
            options.calibration = true;
            continue;
        }
        const auto split = arg.find('=');
        if (split == std::string::npos || split + 1 == arg.size())
            throw std::invalid_argument("Expected --name=value: " + arg);
        const auto flag = arg.substr(0, split);
        const auto value = arg.substr(split + 1);
        if (flag == "--config")
            options.config = value;
        else if (flag == "--port")
            options.port = value;
        else if (flag == "--gripper-serial")
            options.serial = value;
        else if (flag == "--collection-id")
            options.collection = value;
        else if (flag == "--plugin-root-id")
            options.root = value;
        else if (flag == "--gear-radius-mm")
        {
            size_t consumed;
            options.radius_mm = std::stod(value, &consumed);
            if (consumed != value.size())
                throw std::invalid_argument("Invalid gear radius");
            validate_gear_radius_mm(*options.radius_mm);
        }
        else
            throw std::invalid_argument("Unknown UMI option: " + flag);
    }
    if (options.radius_mm && !options.calibration)
        throw std::invalid_argument("--gear-radius-mm requires calibrate");
    if (options.config.empty())
        throw std::invalid_argument("Pass --config=PATH for this gripper's calibration");
    return options;
}

void publish(core::ISchemaPushChannel& channel,
             const std::string& serial,
             std::optional<double> opening,
             int64_t local_ns,
             int64_t device_ns)
{
    flatbuffers::FlatBufferBuilder buffer(256);
    const auto joint = core::CreateJointStateDirect(
        buffer, "gripper", static_cast<float>(opening.value_or(0.0)), 0, 0, opening.has_value());
    const auto joints = buffer.CreateVector(&joint, 1);
    buffer.Finish(core::CreateJointStateOutput(buffer, joints, buffer.CreateString(serial)));
    channel.push_buffer(buffer.GetBufferPointer(), buffer.GetSize(), local_ns, device_ns);
}

void stream(const Options& options, const Calibration& calibration, core::IPluginSession& session)
{
    auto channel = session.create_schema_push_channel({ .collection_id = options.collection,
                                                        .max_flatbuffer_size = 4096,
                                                        .tensor_identifier = "joint_state",
                                                        .localized_name = "UMI Gripper",
                                                        .app_name = "UmiGripperPlugin" });
    std::optional<plugin_utils::PluginDeviceStatusPublisher> monitor;
    if (!options.root.empty())
        monitor.emplace(session, options.root);

    auto logger = isaaccapture::Logger::get(kLogger);
    plugin_utils::PluginDeviceStatusEntry status{ .path = kPath };
    auto report = [&](core::PluginDeviceState state, core::PluginDeviceReason reason, std::string error = {})
    {
        plugin_utils::PluginDeviceStatusEntry next{ kPath, state, reason, std::move(error) };
        if (next != status && !next.error.empty())
            logger->warn("{}", next.error);
        status = std::move(next);
    };

    std::optional<Reader> reader;
    Clock clock;
    int64_t sample_deadline_ns = 0;
    bool has_sample = false;
    size_t rejected = 0;
    size_t pushed = 0;
    auto close_reader = [&]
    {
        rejected += reader->rejected();
        reader.reset();
        // The live tracker caches its final sample when the collection goes quiet.
        if (has_sample)
            publish(*channel, calibration.serial, std::nullopt, core::os_monotonic_now_ns(), 0);
        has_sample = false;
    };
    while (!stopping)
    {
        std::vector<Frame> frames;
        try
        {
            if (!reader)
            {
                if (auto device = discover(options.port, calibration.serial))
                {
                    reader.emplace(*device);
                    sample_deadline_ns = core::os_monotonic_now_ns() + kSampleTimeoutNs;
                    logger->info("Reading {} on {}; host arrival estimates sample time", device->serial, device->path);
                    report(core::PluginDeviceState_DEGRADED, core::PluginDeviceReason_NO_CURRENT_DATA);
                }
                else
                    report(core::PluginDeviceState_DISCONNECTED, core::PluginDeviceReason_NO_HARDWARE_SIGNAL,
                           "Waiting for UMI data interface");
            }
            if (reader)
                frames = reader->read_frames();
        }
        catch (const std::system_error& e)
        {
            // The session monitor pairs DISCONNECTED only with NO_HARDWARE_SIGNAL.
            if (reader)
            {
                close_reader();
                report(core::PluginDeviceState_DISCONNECTED, core::PluginDeviceReason_NO_HARDWARE_SIGNAL, e.what());
            }
            else
                report(core::PluginDeviceState_FAILED, core::PluginDeviceReason_DEVICE_ERROR, e.what());
        }

        for (const auto& frame : frames)
        {
            if (!frame.board.empty() && frame.board != calibration.serial)
                throw std::runtime_error("UMI packet identity does not match calibration");
            const auto raw_ns = clock.observe(frame);
            if (!raw_ns)
                continue;
            const auto opening = frame.can_stream_angle() ? calibration.opening_m(frame.angle_deg) : std::nullopt;
            const auto received_ns = core::os_monotonic_now_ns();
            sample_deadline_ns = received_ns + kSampleTimeoutNs;
            publish(*channel, calibration.serial, opening, received_ns, *raw_ns);
            has_sample = true;
            ++pushed;
            if (!frame.health)
                report(core::PluginDeviceState_DEGRADED, core::PluginDeviceReason_DEVICE_ERROR, "Missing encoder health");
            else if (!frame.encoder_healthy())
                report(core::PluginDeviceState_DEGRADED, core::PluginDeviceReason_DEVICE_ERROR,
                       "Encoder health code " + std::to_string(*frame.health));
            else if (!opening)
                report(core::PluginDeviceState_DEGRADED, core::PluginDeviceReason_CALIBRATION_FAILED,
                       "Angle outside calibrated travel");
            else
                report(core::PluginDeviceState_CONNECTED, core::PluginDeviceReason_NONE);
        }
        const auto now = core::os_monotonic_now_ns();
        if (reader && now >= sample_deadline_ns)
        {
            close_reader();
            report(core::PluginDeviceState_DEGRADED, core::PluginDeviceReason_NO_CURRENT_DATA, "Stale UMI data");
        }
        if (monitor)
            monitor->publish_if_changed({ status }, now);
        if (!reader)
            std::this_thread::sleep_for(250ms);
    }
    logger->info("{} samples, {} rejected, {} duplicate timestamps, {} gaps, {} resets", pushed,
                 rejected + (reader ? reader->rejected() : 0), clock.duplicates, clock.gaps, clock.resets);
}
} // namespace

int main(int argc, char** argv)
try
{
    if (argc == 2 && std::string_view(argv[1]) == "--help")
    {
        std::cout << "umi_gripper_plugin [calibrate [--gear-radius-mm=26]] --config=PATH "
                     "[--gripper-serial=ID] [--port=PATH] [--collection-id=ID] [--plugin-root-id=ID]\n";
        return 0;
    }
    const auto options = parse(argc, argv);
    if (options.calibration)
    {
        const auto device = discover(options.port, options.serial);
        if (!device)
            throw std::runtime_error("No matching UMI data interface; check port and USB permissions");
        calibrate(*device, options.config, options.radius_mm.value_or(26.0));
        return 0;
    }
    const auto calibration = Calibration::load(options.config);
    if (!options.serial.empty() && options.serial != calibration.serial)
        throw std::invalid_argument("Requested serial differs from the calibration");
    std::signal(SIGINT, [](int) { stopping = 1; });
    std::signal(SIGTERM, [](int) { stopping = 1; });
    auto session = plugin_utils::make_openxr_plugin_session_factory("UmiGripperPlugin")({ .schema_push = true }, {});
    stream(options, calibration, *session);
    return 0;
}
catch (const std::exception& e)
{
    isaaccapture::Logger::get(kLogger)->error("{}", e.what());
    return 1;
}
