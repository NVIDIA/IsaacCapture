// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <camera/camera_reader.hpp>
#include <camera/cuda_pool.hpp>
#include <camera/options.hpp>
#include <camera_oak/oak_backend.hpp>
#include <camera_plugin_test_support/camera_plugin_process.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace camera_plugin_test_support;
using namespace core::camera;
using namespace plugins::camera_oak;
using namespace std::chrono_literals;
using Catch::Matchers::ContainsSubstring;

namespace
{

PluginProcess oak_plugin(const std::vector<std::string>& arguments)
{
    return PluginProcess(CAMERA_OAK_EXECUTABLE, arguments);
}

// Whether a device is there to be opened. One that the plugin of the case before has just let
// go of takes a moment to come back, so it is looked for more than once.
bool device_is_there()
{
    const auto deadline = std::chrono::steady_clock::now() + 3s;
    while (oak_backend().discover().empty())
    {
        if (std::chrono::steady_clock::now() > deadline)
        {
            return false;
        }
        std::this_thread::sleep_for(100ms);
    }
    return true;
}

std::vector<OpenedCamera> open_oak(const std::string& argument)
{
    const Backend backend = oak_backend();
    const CameraConfig config = parse_camera_argument(argument, backend.name);
    return backend.open({ &config, 1 });
}

// What a stream says of its lens: the pinhole of the image as it is published, which looks
// through the image, and the lens's distortion as the device was calibrated with it.
void require_a_lens(const StreamDescription& stream)
{
    REQUIRE(stream.intrinsics.has_value());
    const Intrinsics& lens = *stream.intrinsics;
    REQUIRE(lens.fx > stream.width / 8.0);
    REQUIRE(lens.fy > stream.height / 8.0);
    REQUIRE(lens.cx > 0.0);
    REQUIRE(lens.cx < stream.width);
    REQUIRE(lens.cy > 0.0);
    REQUIRE(lens.cy < stream.height);
    REQUIRE((lens.distortion_model == DistortionModel::OPENCV || lens.distortion_model == DistortionModel::FISHEYE));
    REQUIRE_FALSE(lens.distortion.empty());
    REQUIRE(stream.pose.has_value());
}

// The stereo pair of the camera `head` as the plugin describes it.
void require_stereo_pair(const GroupDescription& group, bool on_gpu)
{
    REQUIRE(group.id == "head");
    REQUIRE(group.streams.size() == 2);
    REQUIRE(group.streams[0].id == "head/left");
    REQUIRE(group.streams[1].id == "head/right");
    for (const StreamDescription& stream : group.streams)
    {
        REQUIRE(stream.pixel_format == PixelFormat::GRAY8);
        REQUIRE(stream.on_gpu() == on_gpu);
        REQUIRE(stream.width == 640);
        REQUIRE(stream.height == 400);
        REQUIRE(stream.planes[0].stride_bytes == 640);
        REQUIRE(stream.slot_bytes == 640 * 400);
        REQUIRE(stream.frame_rate == 60.0);
        require_a_lens(stream);
        // The sensors of a pair have a global shutter, and DepthAI's time for an image marks
        // the end of its exposure.
        REQUIRE(stream.shutter == Shutter::GLOBAL);
        REQUIRE(stream.capture_moment == CaptureMoment::EXPOSURE_END);
    }
    // The left sensor is the reference frame of the device's cameras, and the right one is
    // a baseline to its right, looking nearly the same way.
    REQUIRE(group.streams[0].pose->position == std::array<double, 3>{ 0.0, 0.0, 0.0 });
    const Pose& right = *group.streams[1].pose;
    REQUIRE(right.position[0] > 0.02);
    REQUIRE(right.position[0] < 0.25);
    REQUIRE(std::abs(right.position[1]) < 0.01);
    REQUIRE(std::abs(right.position[2]) < 0.01);
    REQUIRE(right.orientation[3] > 0.99);
}

} // namespace

TEST_CASE("the OAK backend refuses options it does not accept before it opens a device", "[unit][camera_oak]")
{
    REQUIRE(oak_backend().name == "oak");
    REQUIRE_THROWS_WITH(open_oak("head:sensor=depth"),
                        ContainsSubstring("camera 'head' (oak backend)") && ContainsSubstring("stereo or color"));
    REQUIRE_THROWS_WITH(open_oak("head:memory=disk"), ContainsSubstring("host or gpu"));
    REQUIRE_THROWS_WITH(open_oak("head:gpu=0"), ContainsSubstring("names the device of memory=gpu"));
    // No such device, or no CUDA in this build or on this machine: refused either way.
    REQUIRE_THROWS_AS(open_oak("head:memory=gpu,gpu=255"), std::invalid_argument);
    REQUIRE_THROWS_WITH(open_oak("head:fps=120"), ContainsSubstring("fps"));
    REQUIRE_THROWS_WITH(open_oak("head:width=4000"), ContainsSubstring("width"));
    REQUIRE_THROWS_WITH(open_oak("head:sensor=color,width=641"), ContainsSubstring("even width"));
    REQUIRE_THROWS_WITH(open_oak("head:colour=red"), ContainsSubstring("colour"));
    REQUIRE_THROWS_WITH(open_oak("head:imu=5000"), ContainsSubstring("imu"));
}

TEST_CASE("an OAK camera's stereo pair is read from another process", "[device][camera_oak]")
{
    if (!device_is_there())
    {
        SKIP("no OAK camera is plugged in and free");
    }
    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    PluginProcess plugin = oak_plugin({ "--endpoint=" + endpoint, "--camera=head" });
    std::optional<CameraReader> reader = open_when_ready(endpoint, "head", { .window = 2 });
    REQUIRE(reader.has_value());
    require_stereo_pair(reader->group(), false);
    // Not asked to, the camera publishes no inertial sensor.
    REQUIRE_FALSE(reader->group().imu.has_value());
    // The two eyes of a frame set carry one sequence number of the device: they are a pair.
    require_frames_of_a_camera(*reader);
    REQUIRE(plugin.stop(SIGTERM) == 0);
}

TEST_CASE("an OAK camera's stereo pair is read on the GPU", "[device][gpu][camera_oak]")
{
    if (!cuda_unavailable().empty())
    {
        SKIP(cuda_unavailable());
    }
    if (!device_is_there())
    {
        SKIP("no OAK camera is plugged in and free");
    }
    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    PluginProcess plugin = oak_plugin({ "--endpoint=" + endpoint, "--camera=head:memory=gpu" });
    std::optional<CameraReader> reader = open_when_ready(endpoint, "head", { .window = 2 });
    REQUIRE(reader.has_value());
    require_stereo_pair(reader->group(), true);
    require_frames_of_a_camera(*reader);
    REQUIRE(plugin.stop(SIGTERM) == 0);
}

TEST_CASE("one OAK device serves its stereo pair and its colour sensor as two cameras", "[device][camera_oak]")
{
    if (!device_is_there())
    {
        SKIP("no OAK camera is plugged in and free");
    }
    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    {
        // The pair's camera is given the device's inertial sensor, which one camera has.
        PluginProcess plugin = oak_plugin({ "--endpoint=" + endpoint, "--camera=head:imu=200",
                                            "--camera=face:sensor=color,width=1280,height=800,fps=30" });
        std::optional<CameraReader> face = open_when_ready(endpoint, "face", { .window = 2 });
        REQUIRE(face.has_value());
        const GroupDescription& group = face->group();
        REQUIRE(group.streams.size() == 1);
        const StreamDescription& color = group.streams[0];
        REQUIRE(color.id == "face/color");
        REQUIRE(color.pixel_format == PixelFormat::NV12);
        REQUIRE(color.plane_count == 2);
        REQUIRE(color.planes[1].offset_bytes == 1280 * 800);
        REQUIRE(color.slot_bytes == 1280 * 800 * 3 / 2);
        REQUIRE(color.frame_rate == 30.0);
        // The colour sensor sits between the two of the pair.
        require_a_lens(color);
        REQUIRE(color.pose->position[0] > 0.0);
        REQUIRE_FALSE(group.imu.has_value());
        require_frames_of_a_camera(*face);

        // The pair of the same device is served beside it.
        std::optional<CameraReader> head = open_when_ready(endpoint, "head", { .window = 2 });
        REQUIRE(head.has_value());
        require_stereo_pair(head->group(), false);
        require_frames_of_a_camera(*head);
        REQUIRE(head->group().imu.has_value());
        REQUIRE(head->group().imu->rate == 200.0);
        require_inertial_samples(*head);
        REQUIRE(plugin.stop(SIGTERM) == 0);
    }
    {
        // A sensor is one camera's, the inertial one too: a second camera that asks for it is
        // left out.
        PluginProcess plugin = oak_plugin({ "--endpoint=" + endpoint, "--camera=head:imu=200", "--camera=again",
                                            "--camera=face:sensor=color,imu=200" });
        REQUIRE(open_when_ready(endpoint, "head").has_value());
        const std::vector<GroupListing> groups = CameraReader::list({ .endpoint = endpoint });
        REQUIRE(groups.size() == 1);
        REQUIRE(groups[0].group.id == "head");
        REQUIRE(plugin.stop(SIGTERM) == 0);
    }
}

TEST_CASE("the OAK plugin finds a device that is plugged in, and runs without one that is not", "[device][camera_oak]")
{
    if (!device_is_there())
    {
        SKIP("no OAK camera is plugged in and free");
    }
    const std::vector<CameraConfig> found = oak_backend().discover();
    REQUIRE_FALSE(found.empty());
    REQUIRE(found[0].backend == "oak");
    REQUIRE(found[0].id == "oak-" + found[0].options.at("device"));

    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    {
        // Not told which cameras to serve, the plugin serves what it finds.
        PluginProcess plugin = oak_plugin({ "--endpoint=" + endpoint, "--auto" });
        REQUIRE(open_when_ready(endpoint, found[0].id).has_value());
        REQUIRE(plugin.stop(SIGTERM) == 0);
    }
    {
        // A device that is not there is left out, and the one that is there is served.
        PluginProcess plugin = oak_plugin({ "--endpoint=" + endpoint, "--camera=ghost:device=none", "--camera=head" });
        REQUIRE(open_when_ready(endpoint, "head").has_value());
        const std::vector<GroupListing> groups = CameraReader::list({ .endpoint = endpoint });
        REQUIRE(groups.size() == 1);
        REQUIRE(groups[0].group.id == "head");
        REQUIRE(plugin.stop(SIGTERM) == 0);
    }
    {
        // With no device it could open, the plugin runs all the same and keeps looking: it
        // answers, and publishes nothing.
        PluginProcess plugin = oak_plugin({ "--endpoint=" + endpoint, "--camera=ghost:device=none" });
        const std::optional<std::vector<GroupListing>> groups = listed_when_serving(endpoint);
        REQUIRE(groups.has_value());
        REQUIRE(groups->empty());
        REQUIRE(plugin.stop(SIGTERM) == 0);
    }
}
