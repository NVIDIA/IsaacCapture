// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "calibrate.hpp"

#include <log_bridge/logger.hpp>
#include <oxr_utils/os_time.hpp>
#include <plugin_utils/openxr_plugin_session.hpp>
#include <plugin_utils/plugin_device_status_publisher.hpp>
#include <schema/joint_state_generated.h>
#include <umi_gripper/calibration.hpp>
#include <umi_gripper/umi_gripper_connection.hpp>

#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

namespace
{
using namespace plugins::umi;
volatile std::sig_atomic_t stopping = 0;
constexpr auto kLogger = "isaaccapture.plugins.umi_gripper";
constexpr double kDefaultGearRadiusMm = 26.0;

struct Options
{
    bool calibration = false;
    std::string config;
    std::optional<std::string> serial;
    std::optional<std::string> port;
    std::string collection = "umi_gripper";
    std::optional<std::string> root;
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
            char* end = nullptr;
            errno = 0;
            options.radius_mm = std::strtod(value.c_str(), &end);
            if (errno == ERANGE || end != value.c_str() + value.size())
                throw std::invalid_argument("Invalid --gear-radius-mm value '" + value + "'; expected a number");
            validate_gear_radius_mm(*options.radius_mm);
        }
        else
            throw std::invalid_argument("Unknown UMI option: " + flag);
    }
    if (options.radius_mm && !options.calibration)
        throw std::invalid_argument("--gear-radius-mm requires calibrate");
    if (options.serial && !options.calibration)
        throw std::invalid_argument("--gripper-serial requires calibrate; streaming uses the serial from --config");
    if (options.config.empty())
        throw std::invalid_argument("Pass --config=PATH for this gripper's calibration");
    return options;
}

void publish(core::ISchemaPushChannel& channel, const std::string& serial, const GripperSample& sample)
{
    flatbuffers::FlatBufferBuilder buffer(256);
    const auto joint =
        core::CreateJointStateDirect(buffer, "gripper", static_cast<float>(sample.opening_m), 0, 0, sample.valid);
    const auto joints = buffer.CreateVector(&joint, 1);
    buffer.Finish(core::CreateJointStateOutput(buffer, joints, buffer.CreateString(serial)));
    channel.push_buffer(buffer.GetBufferPointer(), buffer.GetSize(), sample.local_ns, sample.device_ns);
}

void stream(const Options& options, const Calibration& calibration, core::IPluginSession& session)
{
    auto channel = session.create_schema_push_channel({ .collection_id = options.collection,
                                                        .max_flatbuffer_size = 4096,
                                                        .tensor_identifier = "joint_state",
                                                        .localized_name = "UMI Gripper",
                                                        .app_name = "UmiGripperPlugin" });
    std::optional<plugin_utils::PluginDeviceStatusPublisher> monitor;
    if (options.root)
        monitor.emplace(session, *options.root);

    UmiGripperConnection connection(calibration, options.port, core::os_monotonic_now_ns);
    while (!stopping)
    {
        for (const auto& sample : connection.poll())
            publish(*channel, calibration.serial(), sample);
        if (monitor)
        {
            const auto& status = connection.status();
            monitor->publish_if_changed(
                { { status.path, status.state, status.reason, status.error } }, core::os_monotonic_now_ns());
        }
        std::this_thread::sleep_for(connection.retry_delay());
    }
    const auto stats = connection.stats();
    isaaccapture::Logger::get(kLogger)->info(
        "Gripper {}: {} samples, {} rejected, {} duplicate timestamps, {} gaps, {} resets", calibration.serial(),
        stats.samples, stats.rejected, stats.duplicates, stats.gaps, stats.resets);
}
} // namespace

int main(int argc, char** argv)
try
{
    for (int i = 1; i < argc; ++i)
    {
        if (std::string_view(argv[i]) != "--help")
            continue;
        std::cout << "umi_gripper_plugin --config=PATH [--port=PATH] [--collection-id=ID] [--plugin-root-id=ID]\n"
                     "umi_gripper_plugin calibrate --config=PATH [--port=PATH] [--gripper-serial=ID] [--gear-radius-mm="
                  << kDefaultGearRadiusMm << "]\n";
        return 0;
    }
    const auto options = parse(argc, argv);
    if (options.calibration)
    {
        const auto device = discover(options.port, options.serial);
        if (!device)
            throw std::runtime_error("No matching UMI data interface; check port and USB permissions");
        calibrate(*device, options.config, options.radius_mm.value_or(kDefaultGearRadiusMm));
        return 0;
    }
    const auto calibration = Calibration::load(options.config);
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
