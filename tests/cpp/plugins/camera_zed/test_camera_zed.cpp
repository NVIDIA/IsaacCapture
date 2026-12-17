// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <camera/camera_reader.hpp>
#include <camera/options.hpp>
#include <camera_plugin_test_support/camera_plugin_process.hpp>
#include <camera_zed/zed_backend.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <array>
#include <csignal>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace camera_plugin_test_support;
using namespace core::camera;
using namespace plugins::camera_zed;
using Catch::Matchers::ContainsSubstring;

namespace
{

PluginProcess zed_plugin(const std::vector<std::string>& arguments)
{
    return PluginProcess(CAMERA_ZED_EXECUTABLE, arguments);
}

std::vector<OpenedCamera> open_zed(const std::string& argument)
{
    const Backend backend = zed_backend();
    const CameraConfig config = parse_camera_argument(argument, backend.name);
    return backend.open({ &config, 1 });
}

// Both eyes of the camera `head` as the plugin describes them.
void require_two_eyes(const GroupDescription& group, bool on_gpu)
{
    REQUIRE(group.id == "head");
    REQUIRE(group.streams.size() == 2);
    REQUIRE(group.streams[0].id == "head/left");
    REQUIRE(group.streams[1].id == "head/right");
    for (const StreamDescription& stream : group.streams)
    {
        REQUIRE(stream.pixel_format == PixelFormat::BGRA8);
        REQUIRE(stream.on_gpu() == on_gpu);
        REQUIRE(stream.width >= 16);
        REQUIRE(stream.planes[0].stride_bytes == stream.width * 4);
        REQUIRE(stream.frame_rate > 0.0);
        // A rectified view: a pinhole that looks through the image, with no distortion.
        REQUIRE(stream.intrinsics.has_value());
        REQUIRE(stream.intrinsics->distortion_model == DistortionModel::NONE);
        REQUIRE(stream.intrinsics->fx > stream.width / 4.0);
        REQUIRE(stream.intrinsics->fx == stream.intrinsics->fy);
        REQUIRE(stream.intrinsics->cx > 0.0);
        REQUIRE(stream.intrinsics->cx < stream.width);
        REQUIRE(stream.intrinsics->cy > 0.0);
        REQUIRE(stream.intrinsics->cy < stream.height);
        REQUIRE(stream.pose.has_value());
        // Both eyes have the same sensor, and the SDK's time for an image is no moment of
        // its exposure.
        REQUIRE(stream.shutter == group.streams[0].shutter);
        REQUIRE(stream.capture_moment == CaptureMoment::UNKNOWN);
    }
    // The left eye is the camera's reference frame, and the right eye is a baseline to its
    // right, looking the same way.
    REQUIRE(group.streams[0].pose->position == std::array<double, 3>{ 0.0, 0.0, 0.0 });
    const Pose& right = *group.streams[1].pose;
    REQUIRE(right.position[0] > 0.02);
    REQUIRE(right.position[0] < 0.25);
    REQUIRE(right.position[1] == 0.0);
    REQUIRE(right.position[2] == 0.0);
    REQUIRE(right.orientation == std::array<double, 4>{ 0.0, 0.0, 0.0, 1.0 });
}

} // namespace

TEST_CASE("the ZED backend refuses options it does not accept before it opens a camera", "[unit][camera_zed]")
{
    REQUIRE(zed_backend().name == "zed");
    REQUIRE_THROWS_WITH(
        open_zed("head:resolution=4k"), ContainsSubstring("camera 'head' (zed backend)") && ContainsSubstring("hd720"));
    REQUIRE_THROWS_WITH(open_zed("head:memory=disk"), ContainsSubstring("gpu or host"));
    REQUIRE_THROWS_WITH(open_zed("head:fps=0"), ContainsSubstring("fps"));
    REQUIRE_THROWS_WITH(open_zed("head:colour=red"), ContainsSubstring("colour"));
    REQUIRE_THROWS_WITH(open_zed("head:gpu=255"), ContainsSubstring("255"));
    REQUIRE_THROWS_WITH(open_zed("head:imu=maybe"), ContainsSubstring("on or off"));
}

TEST_CASE("a ZED camera is read on the GPU from another process", "[device][camera_zed]")
{
    if (zed_backend().discover().empty())
    {
        SKIP("no ZED camera is plugged in");
    }
    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    PluginProcess plugin = zed_plugin({ "--endpoint=" + endpoint, "--camera=head:imu=on" });
    std::optional<CameraReader> reader = open_when_ready(endpoint, "head", { .window = 2 });
    REQUIRE(reader.has_value());
    require_two_eyes(reader->group(), true);
    REQUIRE(reader->group().streams[0].memory == MemoryKind::CUDA);
    require_frames_of_a_camera(*reader);
    // Asked to, a camera that has an inertial sensor publishes its samples, and says where
    // the sensor is. The first ZED has none.
    if (reader->group().imu)
    {
        REQUIRE(reader->group().imu->pose.has_value());
        require_inertial_samples(*reader);
    }
    REQUIRE(plugin.stop(SIGTERM) == 0);
}

TEST_CASE("a ZED camera is read in host memory", "[device][camera_zed]")
{
    if (zed_backend().discover().empty())
    {
        SKIP("no ZED camera is plugged in");
    }
    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    // A resolution the USB cameras and the ZED X both have.
    PluginProcess plugin = zed_plugin({ "--endpoint=" + endpoint, "--camera=head:memory=host,resolution=hd1080" });
    std::optional<CameraReader> reader = open_when_ready(endpoint, "head", { .window = 2 });
    REQUIRE(reader.has_value());
    require_two_eyes(reader->group(), false);
    REQUIRE(reader->group().streams[0].width == 1920);
    // Not asked to, the camera publishes no inertial sensor.
    REQUIRE_FALSE(reader->group().imu.has_value());
    require_frames_of_a_camera(*reader);
    REQUIRE(plugin.stop(SIGTERM) == 0);
}

TEST_CASE("the ZED plugin finds a camera that is plugged in, and runs without one that is not", "[device][camera_zed]")
{
    const std::vector<CameraConfig> found = zed_backend().discover();
    if (found.empty())
    {
        SKIP("no ZED camera is plugged in");
    }
    REQUIRE(found[0].backend == "zed");
    REQUIRE(found[0].id == "zed-" + found[0].options.at("serial"));

    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    {
        // Not told which cameras to serve, the plugin serves what it finds.
        PluginProcess plugin = zed_plugin({ "--endpoint=" + endpoint, "--auto" });
        REQUIRE(open_when_ready(endpoint, found[0].id).has_value());
        REQUIRE(plugin.stop(SIGTERM) == 0);
    }
    {
        // A camera that is not there is left out, and the one that is there is served.
        PluginProcess plugin = zed_plugin({ "--endpoint=" + endpoint, "--camera=ghost:serial=1", "--camera=head" });
        REQUIRE(open_when_ready(endpoint, "head").has_value());
        const std::vector<GroupListing> groups = CameraReader::list({ .endpoint = endpoint });
        REQUIRE(groups.size() == 1);
        REQUIRE(groups[0].group.id == "head");
        REQUIRE(plugin.stop(SIGTERM) == 0);
    }
    {
        // With no camera it could open, the plugin runs all the same and keeps looking: it
        // answers, and publishes nothing.
        PluginProcess plugin = zed_plugin({ "--endpoint=" + endpoint, "--camera=ghost:serial=1" });
        const std::optional<std::vector<GroupListing>> groups = listed_when_serving(endpoint);
        REQUIRE(groups.has_value());
        REQUIRE(groups->empty());
        REQUIRE(plugin.stop(SIGTERM) == 0);
    }
}
