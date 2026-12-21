// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "device.hpp"

#include <camera/cuda_pool.hpp>
#include <camera/options.hpp>
#include <log_bridge/logger.hpp>

#include <limits>
#include <mutex>
#include <stdexcept>
#include <string_view>

namespace plugins::camera_orbbec_ego
{
namespace
{
void configure_sdk_logging()
{
    const auto logger = isaaccapture::Logger::get("isaaccapture.camera.OrbbecEgo");
    const auto forward = [logger](OBLogSeverity severity, const char* message) noexcept
    {
        std::string_view text = message ? message : "";
        while (text.ends_with('\n') || text.ends_with('\r'))
            text.remove_suffix(1);
        if (text.empty())
            return;

        try
        {
            if (severity == OB_LOG_SEVERITY_WARN)
                logger->warn("[SDK] {}", text);
            else if (severity == OB_LOG_SEVERITY_ERROR)
                logger->error("[SDK] {}", text);
            else if (severity == OB_LOG_SEVERITY_FATAL)
                logger->critical("[SDK] {}", text);
        }
        catch (...)
        {
            // Logging failures must not escape into the SDK.
        }
    };
    ob::Context::setLoggerToConsole(OB_LOG_SEVERITY_OFF);
    ob::Context::setLoggerToFile(OB_LOG_SEVERITY_OFF, "");
    ob::Context::setLoggerToCallback(OB_LOG_SEVERITY_WARN, forward);
}
} // namespace

Settings settings_for(const core::camera::CameraConfig& camera)
{
    core::camera::OptionReader options(camera);
    const auto mode = [&](const std::string& key) -> std::optional<bool>
    {
        if (!camera.options.contains(key))
            return {};
        const auto value = options.text(key, "");
        if (value != "true" && value != "false")
            options.fail(key + " must be true or false");
        return value == "true";
    };
    const auto integer = [&](const std::string& key,
                             std::uint32_t maximum =
                                 std::numeric_limits<std::int32_t>::max()) -> std::optional<std::int32_t>
    {
        if (!camera.options.contains(key))
            return {};
        return options.number(key, 0, 0, maximum);
    };
    Settings settings{
        .device = options.text("device", ""),
        .width = options.number("width", 1600, 2, 8192),
        .height = options.number("height", 1300, 2, 8192),
        .fps = options.number("fps", 30, 1, 120),
        .imu = options.number("imu", 0, 0, 1000),
        .cuda_device = {},
        .auto_exposure = mode("auto_exposure"),
        .exposure = integer("exposure"),
        .gain = integer("gain"),
        .auto_white_balance = mode("auto_white_balance"),
        .white_balance = integer("white_balance"),
        .brightness = integer("brightness"),
        .contrast = integer("contrast"),
        .saturation = integer("saturation"),
        .sharpness = integer("sharpness"),
        .power_frequency = integer("power_frequency", OB_POWER_LINE_FREQ_MODE_AUTO),
    };
    const auto memory = options.text("memory", "host");
    const auto gpu = options.number("gpu", 0, 0, 255);
    options.finish();
    if (settings.width % 2 || settings.height % 2)
        options.fail("width and height must be even");
    if (settings.imu != 0 && settings.imu != 400 && settings.imu != 1000)
        options.fail("imu must be 0, 400 or 1000 Hz");
    if (settings.exposure || settings.gain)
    {
        if (settings.auto_exposure == true)
            options.fail("exposure and gain require auto_exposure=false");
        settings.auto_exposure = false;
    }
    if (settings.white_balance)
    {
        if (settings.auto_white_balance == true)
            options.fail("white_balance requires auto_white_balance=false");
        settings.auto_white_balance = false;
    }
    if (memory == "gpu")
    {
        try
        {
            settings.cuda_device = core::camera::cuda_device_uuid(gpu);
        }
        catch (const std::runtime_error& error)
        {
            options.fail(error.what());
        }
    }
    else if (memory != "host")
    {
        options.fail("option 'memory' must be host or gpu, got '" + memory + "'");
    }
    else if (camera.options.contains("gpu"))
    {
        options.fail("option 'gpu' requires memory=gpu");
    }
    return settings;
}

core::camera::GroupDescription Settings::describe(const std::string& id) const
{
    core::camera::GroupDescription group;
    group.id = id;
    for (const auto* eye : { "/left", "/right" })
    {
        auto& stream = group.streams.emplace_back();
        stream.id = id + eye;
        stream.width = width;
        stream.height = height;
        stream.frame_rate = fps;
        stream.pixel_format = core::camera::PixelFormat::NV12;
        if (cuda_device)
        {
            stream.memory = core::camera::MemoryKind::CUDA;
            stream.cuda_device = *cuda_device;
        }
        stream.plane_count = 2;
        stream.planes[0] = { 0, width };
        stream.planes[1] = { width * height, width };
        stream.slot_bytes = width * height * 3 / 2;
    }
    if (imu)
        group.imu.emplace().rate = imu;
    return group;
}

std::shared_ptr<ob::Context> make_context()
{
    // All SDK contexts share one callback, including during device discovery.
    static std::once_flag logging;
    std::call_once(logging, configure_sdk_logging);
    auto context = std::make_shared<ob::Context>("");
    // Force libuvc for both eyes. SDK 2.10.6 truncates oversized metadata with libuvc but drops frames with V4L2.
    context->setUvcBackendType(OB_UVC_BACKEND_TYPE_LIBUVC);
    return context;
}

std::string identity(const ob::DeviceList& devices, std::uint32_t index)
{
    const std::string serial = devices.getSerialNumber(index);
    return serial.empty() ? devices.getUid(index) : serial;
}

std::shared_ptr<ob::Config> configure_video(const ob::Device& device,
                                            const Settings& settings,
                                            core::camera::GroupDescription& group)
{
    auto config = std::make_shared<ob::Config>();
    constexpr std::array sensors{ OB_SENSOR_COLOR_LEFT, OB_SENSOR_COLOR_RIGHT };
    for (std::size_t i = 0; i < sensors.size(); ++i)
    {
        const auto profiles = device.getSensor(sensors[i])->getStreamProfileList();
        const auto profile =
            profiles->getVideoStreamProfile(settings.width, settings.height, OB_FORMAT_MJPG, settings.fps);
        if (!profile || profile->getWidth() != settings.width || profile->getHeight() != settings.height ||
            profile->getFormat() != OB_FORMAT_MJPG || profile->getFps() != settings.fps)
            throw std::runtime_error("EGO does not provide the requested stereo profile");
        config->enableStream(profile);
        read_profile_intrinsics(*profile, group.streams.at(i));
    }
    // MJPEG eyes can arrive in separate frame sets.
    config->setFrameAggregateOutputMode(OB_FRAME_AGGREGATE_OUTPUT_ANY_SITUATION);
    return config;
}
} // namespace plugins::camera_orbbec_ego
