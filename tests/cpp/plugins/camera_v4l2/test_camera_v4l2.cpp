// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <camera/camera_reader.hpp>
#include <camera/options.hpp>
#include <camera_plugin_test_support/camera_plugin_process.hpp>
#include <camera_v4l2/v4l2_backend.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <linux/videodev2.h>

#include <csignal>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace camera_plugin_test_support;
using namespace core::camera;
using namespace plugins::camera_v4l2;
using Catch::Matchers::ContainsSubstring;

namespace
{

PluginProcess v4l2_plugin(const std::vector<std::string>& arguments)
{
    return PluginProcess(CAMERA_V4L2_EXECUTABLE, arguments);
}

std::vector<OpenedCamera> open_v4l2(const std::string& argument)
{
    const Backend backend = v4l2_backend();
    const CameraConfig config = parse_camera_argument(argument, backend.name);
    return backend.open({ &config, 1 });
}

// The first camera found that offers `format`, opened to see; nothing when there is none.
std::optional<CameraConfig> camera_with(const std::string& format)
{
    for (CameraConfig camera : v4l2_backend().discover())
    {
        camera.id = "head";
        camera.options["format"] = format;
        if (v4l2_backend().open({ &camera, 1 })[0].source)
        {
            return camera;
        }
    }
    return std::nullopt;
}

std::string argument_of(const CameraConfig& camera)
{
    return "--camera=" + camera.id + ":device=" + camera.options.at("device") + ",format=" + camera.options.at("format");
}

} // namespace

TEST_CASE("the V4L2 backend refuses options it does not accept before it opens a device", "[unit][camera_v4l2]")
{
    REQUIRE(v4l2_backend().name == "v4l2");
    // The device named here does not exist: the options are refused first.
    const std::string camera = "head:device=/dev/no-such-video-device,";
    REQUIRE_THROWS_WITH(open_v4l2(camera + "format=mjpeg"),
                        ContainsSubstring("camera 'head' (v4l2 backend)") && ContainsSubstring("grey, yuyv or y8i"));
    REQUIRE_THROWS_WITH(open_v4l2(camera + "width=640"), ContainsSubstring("go together"));
    REQUIRE_THROWS_WITH(open_v4l2(camera + "height=480"), ContainsSubstring("go together"));
    REQUIRE_THROWS_WITH(open_v4l2(camera + "width=0,height=480"), ContainsSubstring("width"));
    REQUIRE_THROWS_WITH(open_v4l2(camera + "fps=0"), ContainsSubstring("fps"));
    REQUIRE_THROWS_WITH(open_v4l2(camera + "colour=red"), ContainsSubstring("colour"));
}

TEST_CASE("a device that is not there, or is no camera, leaves the camera out with the reason", "[unit][camera_v4l2]")
{
    const std::vector<OpenedCamera> missing = open_v4l2("head:device=/dev/no-such-video-device,format=GREY");
    REQUIRE(missing.size() == 1);
    REQUIRE(missing[0].source == nullptr);
    REQUIRE_THAT(missing[0].absent, ContainsSubstring("/dev/no-such-video-device"));

    const std::vector<OpenedCamera> no_camera = open_v4l2("head:device=/dev/null");
    REQUIRE(no_camera.size() == 1);
    REQUIRE(no_camera[0].source == nullptr);
    REQUIRE_THAT(no_camera[0].absent, ContainsSubstring("/dev/null is not a V4L2 device"));
}

TEST_CASE("an image of pixel pairs is split into its left and right image", "[unit][camera_v4l2]")
{
    // Three pairs a row and two bytes of padding, two rows: left counts up from 1, right from 101.
    constexpr std::uint32_t WIDTH = 3;
    constexpr std::uint32_t HEIGHT = 2;
    constexpr std::size_t STRIDE = 8;
    std::vector<std::byte> pairs(STRIDE * HEIGHT, std::byte{ 0xee });
    for (std::uint32_t pixel = 0; pixel < WIDTH * HEIGHT; ++pixel)
    {
        const std::size_t at = (pixel / WIDTH) * STRIDE + (pixel % WIDTH) * 2;
        pairs[at] = static_cast<std::byte>(1 + pixel);
        pairs[at + 1] = static_cast<std::byte>(101 + pixel);
    }
    std::vector<std::byte> left(WIDTH * HEIGHT);
    std::vector<std::byte> right(WIDTH * HEIGHT);
    split_pixel_pairs(pairs, STRIDE, WIDTH, HEIGHT, left, right);
    for (std::uint32_t pixel = 0; pixel < WIDTH * HEIGHT; ++pixel)
    {
        REQUIRE(left[pixel] == static_cast<std::byte>(1 + pixel));
        REQUIRE(right[pixel] == static_cast<std::byte>(101 + pixel));
    }

    // The last row need not have its padding; less than its pixels, or a half without room,
    // is refused.
    const std::span<const std::byte> whole(pairs);
    REQUIRE_NOTHROW(split_pixel_pairs(whole.first(STRIDE + WIDTH * 2), STRIDE, WIDTH, HEIGHT, left, right));
    REQUIRE_THROWS_AS(split_pixel_pairs(whole.first(STRIDE + WIDTH * 2 - 1), STRIDE, WIDTH, HEIGHT, left, right),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(split_pixel_pairs(pairs, WIDTH * 2 - 1, WIDTH, HEIGHT, left, right), std::invalid_argument);
    std::vector<std::byte> small(WIDTH * HEIGHT - 1);
    REQUIRE_THROWS_AS(split_pixel_pairs(pairs, STRIDE, WIDTH, HEIGHT, left, small), std::invalid_argument);
}

TEST_CASE("a driver's colour fields say how a yuyv image's values are read", "[unit][camera_v4l2]")
{
    using plugins::camera_v4l2::color_matrix_of;
    using plugins::camera_v4l2::color_range_of;

    // A driver that names no colour space says nothing, whatever its other fields hold.
    v4l2_pix_format format{};
    format.priv = V4L2_PIX_FMT_PRIV_MAGIC;
    format.ycbcr_enc = V4L2_YCBCR_ENC_709;
    format.quantization = V4L2_QUANTIZATION_FULL_RANGE;
    REQUIRE(color_matrix_of(format) == ColorMatrix::UNKNOWN);
    REQUIRE(color_range_of(format) == ColorRange::UNKNOWN);

    // A colour space alone stands for its defaults: sRGB, which a webcam names, is BT.601 in
    // the limited range, and Rec. 709 is BT.709.
    format = {};
    format.priv = V4L2_PIX_FMT_PRIV_MAGIC;
    format.colorspace = V4L2_COLORSPACE_SRGB;
    REQUIRE(color_matrix_of(format) == ColorMatrix::BT601);
    REQUIRE(color_range_of(format) == ColorRange::LIMITED);
    format.colorspace = V4L2_COLORSPACE_REC709;
    REQUIRE(color_matrix_of(format) == ColorMatrix::BT709);

    // What the driver names outright takes the default's place, each field by itself.
    format.colorspace = V4L2_COLORSPACE_SRGB;
    format.ycbcr_enc = V4L2_YCBCR_ENC_709;
    format.quantization = V4L2_QUANTIZATION_FULL_RANGE;
    REQUIRE(color_matrix_of(format) == ColorMatrix::BT709);
    REQUIRE(color_range_of(format) == ColorRange::FULL);

    // An encoding the library has no name for leaves the matrix unknown and the range known.
    format.ycbcr_enc = V4L2_YCBCR_ENC_SMPTE240M;
    format.quantization = V4L2_QUANTIZATION_LIM_RANGE;
    REQUIRE(color_matrix_of(format) == ColorMatrix::UNKNOWN);
    REQUIRE(color_range_of(format) == ColorRange::LIMITED);

    // A driver whose answer does not carry the extended fields: what is in their place is
    // not read, and the colour space's defaults stand.
    format.priv = 0;
    format.ycbcr_enc = V4L2_YCBCR_ENC_BT2020;
    format.quantization = V4L2_QUANTIZATION_FULL_RANGE;
    REQUIRE(color_matrix_of(format) == ColorMatrix::BT601);
    REQUIRE(color_range_of(format) == ColorRange::LIMITED);
}

TEST_CASE("a grey V4L2 camera is read from another process", "[device][camera_v4l2]")
{
    const std::optional<CameraConfig> camera = camera_with("grey");
    if (!camera)
    {
        SKIP("no V4L2 camera with a grey format is plugged in");
    }
    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    PluginProcess plugin = v4l2_plugin({ "--endpoint=" + endpoint, argument_of(*camera) });
    std::optional<CameraReader> reader = open_when_ready(endpoint, "head", { .window = 2 });
    REQUIRE(reader.has_value());
    const GroupDescription& group = reader->group();
    REQUIRE(group.streams.size() == 1);
    REQUIRE(group.streams[0].id == "head/0");
    REQUIRE(group.streams[0].pixel_format == PixelFormat::GRAY8);
    REQUIRE_FALSE(group.streams[0].on_gpu());
    REQUIRE(group.streams[0].planes[0].stride_bytes == group.streams[0].width);
    require_frames_of_a_camera(*reader);
    REQUIRE(plugin.stop(SIGTERM) == 0);
}

TEST_CASE("a colour V4L2 camera is read as yuyv from another process", "[device][camera_v4l2]")
{
    const std::optional<CameraConfig> camera = camera_with("yuyv");
    if (!camera)
    {
        SKIP("no V4L2 camera with the yuyv format is plugged in");
    }
    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    PluginProcess plugin = v4l2_plugin({ "--endpoint=" + endpoint, argument_of(*camera) });
    std::optional<CameraReader> reader = open_when_ready(endpoint, "head", { .window = 2 });
    REQUIRE(reader.has_value());
    const GroupDescription& group = reader->group();
    REQUIRE(group.streams.size() == 1);
    const StreamDescription& stream = group.streams[0];
    REQUIRE(stream.id == "head/0");
    REQUIRE(stream.pixel_format == PixelFormat::YUYV);
    REQUIRE(stream.width % 2 == 0);
    REQUIRE(stream.plane_count == 1);
    REQUIRE(stream.planes[0].stride_bytes == stream.width * 2);
    REQUIRE(stream.slot_bytes == std::uint64_t{ stream.width } * 2 * stream.height);
    require_frames_of_a_camera(*reader);
    REQUIRE(plugin.stop(SIGTERM) == 0);
}

TEST_CASE("a stereo V4L2 camera is read as a left and a right image of one capture", "[device][camera_v4l2]")
{
    const std::optional<CameraConfig> camera = camera_with("y8i");
    if (!camera)
    {
        SKIP("no V4L2 camera with the y8i format is plugged in");
    }
    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    PluginProcess plugin = v4l2_plugin({ "--endpoint=" + endpoint, argument_of(*camera) });
    std::optional<CameraReader> reader = open_when_ready(endpoint, "head", { .window = 2 });
    REQUIRE(reader.has_value());
    const GroupDescription& group = reader->group();
    REQUIRE(group.streams.size() == 2);
    REQUIRE(group.streams[0].id == "head/left");
    REQUIRE(group.streams[1].id == "head/right");
    for (const StreamDescription& stream : group.streams)
    {
        REQUIRE(stream.pixel_format == PixelFormat::GRAY8);
        REQUIRE(stream.width == group.streams[0].width);
        REQUIRE(stream.height == group.streams[0].height);
        REQUIRE(stream.slot_bytes == std::uint64_t{ stream.width } * stream.height);
    }
    // Both images carry the one number of the driver's buffer they came in.
    require_frames_of_a_camera(*reader);
    REQUIRE(plugin.stop(SIGTERM) == 0);
}

TEST_CASE("the V4L2 plugin finds a camera that is plugged in, and runs without one that is not", "[device][camera_v4l2]")
{
    // The first camera found that can be opened: one may be in use by another program.
    const Backend backend = v4l2_backend();
    std::optional<CameraConfig> free;
    for (const CameraConfig& camera : backend.discover())
    {
        REQUIRE(camera.backend == "v4l2");
        // A camera is named after its node, and its device is that node, under the name of
        // the port it is plugged into where the system keeps one.
        const std::string node = std::filesystem::canonical(camera.options.at("device")).string();
        REQUIRE_THAT(node, ContainsSubstring("/dev/video"));
        REQUIRE(camera.id == "v4l2-" + node.substr(5));
        if (!free && backend.open({ &camera, 1 })[0].source)
        {
            free = camera;
        }
    }
    if (!free)
    {
        SKIP("no V4L2 camera the plugin reads is plugged in and free");
    }
    const std::vector<CameraConfig> found = { *free };

    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    {
        // Not told which cameras to serve, the plugin serves what it finds.
        PluginProcess plugin = v4l2_plugin({ "--endpoint=" + endpoint, "--auto" });
        REQUIRE(open_when_ready(endpoint, found[0].id).has_value());
        REQUIRE(plugin.stop(SIGTERM) == 0);
    }
    {
        // A camera that is not there is left out, and the one that is there is served.
        PluginProcess plugin = v4l2_plugin({ "--endpoint=" + endpoint, "--camera=ghost:device=/dev/no-such-video-device",
                                             "--camera=head:device=" + found[0].options.at("device") });
        REQUIRE(open_when_ready(endpoint, "head").has_value());
        const std::vector<GroupListing> groups = CameraReader::list({ .endpoint = endpoint });
        REQUIRE(groups.size() == 1);
        REQUIRE(groups[0].group.id == "head");
        REQUIRE(plugin.stop(SIGTERM) == 0);
    }
    {
        // With no camera it could open, the plugin runs all the same and keeps looking: it
        // answers, and publishes nothing.
        PluginProcess plugin =
            v4l2_plugin({ "--endpoint=" + endpoint, "--camera=ghost:device=/dev/no-such-video-device" });
        const std::optional<std::vector<GroupListing>> groups = listed_when_serving(endpoint);
        REQUIRE(groups.has_value());
        REQUIRE(groups->empty());
        REQUIRE(plugin.stop(SIGTERM) == 0);
    }
}
