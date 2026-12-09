// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <camera/camera_reader.hpp>
#include <camera/options.hpp>
#include <camera_argus/argus_backend.hpp>
#include <camera_plugin_test_support/camera_plugin_process.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace camera_plugin_test_support;
using namespace core::camera;
using namespace plugins::camera_argus;
using namespace std::chrono_literals;
using Catch::Matchers::ContainsSubstring;

namespace
{

PluginProcess argus_plugin(const std::vector<std::string>& arguments)
{
    return PluginProcess(CAMERA_ARGUS_EXECUTABLE, arguments);
}

std::vector<OpenedCamera> open_argus(const std::string& argument)
{
    const Backend backend = argus_backend();
    const CameraConfig config = parse_camera_argument(argument, backend.name);
    return backend.open({ &config, 1 });
}

// Whether a plugin that was just started serves its camera `head`. A plugin opens its cameras
// before it answers, so its first answer says: a camera whose sensor Argus does not list, or
// that something else has, is not in it. The device cases use sensors 0 and 1, which on a
// board with a stereo camera are its two; the test itself does not ask Argus, which with
// Argus in the plugin's process would be a second owner of the cameras. A plugin that does
// not answer at all did not start, which no board without cameras explains.
bool serves_its_camera(const std::string& endpoint)
{
    const std::optional<std::vector<GroupListing>> listed = listed_when_serving(endpoint);
    REQUIRE(listed.has_value());
    return !listed->empty();
}

constexpr const char* NO_CAMERA =
    "the plugin has no camera to serve: Argus does not list the sensors 0 and 1, or "
    "something else has them";

// A camera that was just opened, once its first frame set has come: Argus takes seconds to
// start a sensor, longer than the checks that follow wait for a frame set.
std::optional<CameraReader> open_once_it_delivers(const std::string& endpoint, const ReaderOptions& options)
{
    std::optional<CameraReader> reader = open_when_ready(endpoint, "head", options);
    REQUIRE(reader.has_value());
    REQUIRE(reader->next(30s).has_value());
    return reader;
}

// What every stream of an Argus camera says of itself.
void require_an_argus_stream(const StreamDescription& stream, DmabufLayout layout)
{
    REQUIRE(stream.pixel_format == PixelFormat::NV12);
    REQUIRE(stream.memory == MemoryKind::DMABUF);
    REQUIRE(stream.dmabuf_layout == layout);
    REQUIRE(stream.on_gpu());
    REQUIRE(stream.plane_count == 2);
    REQUIRE(stream.width >= 640);
    REQUIRE(stream.height >= 480);
    REQUIRE(stream.planes[0].stride_bytes >= stream.width);
    REQUIRE(stream.frame_rate >= 1.0);
    // Argus stamps the start of frame; it does not say what the sensor or its lens is.
    REQUIRE(stream.capture_moment == CaptureMoment::EXPOSURE_END);
    REQUIRE(stream.shutter == Shutter::UNKNOWN);
    // Argus writes luma in full range, and does not say which matrix its chroma is in.
    REQUIRE(stream.color_range == ColorRange::FULL);
    REQUIRE(stream.color_matrix == ColorMatrix::UNKNOWN);
    REQUIRE_FALSE(stream.intrinsics.has_value());
    REQUIRE_FALSE(stream.pose.has_value());
}

} // namespace

TEST_CASE("the Argus backend refuses options it does not accept before it asks Argus for anything", "[unit][camera_argus]")
{
    REQUIRE(argus_backend().name == "argus");
    // The sensors are the board's, and which of them are a pair is for the configuration to say.
    REQUIRE_FALSE(argus_backend().discover);
    REQUIRE_THROWS_WITH(open_argus("head:left=0"),
                        ContainsSubstring("camera 'head' (argus backend)") && ContainsSubstring("'left' and 'right'"));
    REQUIRE_THROWS_WITH(open_argus("head:right=1"), ContainsSubstring("'left' and 'right'"));
    REQUIRE_THROWS_WITH(open_argus("head:device=0,left=0,right=1"), ContainsSubstring("'left' and 'right'"));
    REQUIRE_THROWS_WITH(open_argus("head:left=2,right=2"), ContainsSubstring("the same sensor"));
    REQUIRE_THROWS_WITH(open_argus("head:layout=diagonal"), ContainsSubstring("rows or blocks"));
    REQUIRE_THROWS_WITH(open_argus("head:device=100"), ContainsSubstring("device"));
    REQUIRE_THROWS_WITH(open_argus("head:mode=100"), ContainsSubstring("mode"));
    REQUIRE_THROWS_WITH(open_argus("head:fps=1000"), ContainsSubstring("fps"));
    REQUIRE_THROWS_WITH(open_argus("head:memory=host"), ContainsSubstring("memory"));
    for (const std::string& value : { "0", "-1", "1.5", "nan", "4294967296", "9000us" })
        REQUIRE_THROWS_WITH(open_argus("head:exposure_us=" + value), ContainsSubstring("exposure_us"));
    for (const std::string& key : { "analog_gain", "digital_gain" })
        for (const std::string& value : { "0", "-1", "nan", "inf", "1e100", "1.3x", "" })
            REQUIRE_THROWS_WITH(open_argus("head:" + key + "=" + value), ContainsSubstring(key));


    // A sensor is one camera's.
    const Backend backend = argus_backend();
    const std::vector<CameraConfig> cameras = { parse_camera_argument("head:left=0,right=1", backend.name),
                                                parse_camera_argument("wrist:device=1", backend.name) };
    REQUIRE_THROWS_WITH(backend.open(cameras), ContainsSubstring("camera 'wrist'") && ContainsSubstring("sensor 1") &&
                                                   ContainsSubstring("camera 'head'"));
}

TEST_CASE("a sensor Argus does not have leaves its camera out, with the reason", "[unit][camera_argus]")
{
    // No board has sixty sensors, and one where Argus cannot be reached has none: either way
    // the camera is not there, which the plugin waits for.
    const std::vector<OpenedCamera> opened = open_argus("head:device=60");
    REQUIRE(opened.size() == 1);
    REQUIRE(opened[0].source == nullptr);
    REQUIRE_FALSE(opened[0].absent.empty());
}

TEST_CASE("one sensor of an Argus camera is read from another process, where Argus wrote it", "[device][camera_argus]")
{
    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    PluginProcess plugin = argus_plugin({ "--endpoint=" + endpoint, "--camera=head:device=0" });
    if (!serves_its_camera(endpoint))
    {
        SKIP(NO_CAMERA);
    }
    std::optional<CameraReader> reader = open_once_it_delivers(endpoint, { .window = 2 });
    const GroupDescription& group = reader->group();
    REQUIRE(group.id == "head");
    REQUIRE(group.streams.size() == 1);
    REQUIRE(group.streams[0].id == "head/0");
    require_an_argus_stream(group.streams[0], DmabufLayout::ROWS);
    REQUIRE_FALSE(group.imu.has_value());
    require_frames_of_a_camera(*reader);

    // An image is a hardware buffer of the reader's as well, one per slot.
    std::set<int> buffers;
    for (int i = 0; i < 40; ++i)
    {
        const std::optional<FrameSet> frames = reader->next(5s);
        REQUIRE(frames.has_value());
        REQUIRE(frames->image(0).dmabuf >= 0);
        buffers.insert(frames->image(0).dmabuf);
    }
    REQUIRE(buffers.size() > 1);
    REQUIRE(buffers.size() <= group.streams[0].slot_count);
    REQUIRE(plugin.stop(SIGTERM) == 0);
}

TEST_CASE("an Argus camera that names its mode's own rate is served at it", "[device][camera_argus]")
{
    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    double rate = 0.0;
    {
        PluginProcess plugin = argus_plugin({ "--endpoint=" + endpoint, "--camera=head:device=0" });
        if (!serves_its_camera(endpoint))
        {
            SKIP(NO_CAMERA);
        }
        const std::optional<CameraReader> reader = open_when_ready(endpoint, "head");
        REQUIRE(reader.has_value());
        rate = reader->group().streams.at(0).frame_rate;
        REQUIRE(plugin.stop(SIGTERM) == 0);
    }
    if (std::abs(rate - std::round(rate)) > 1e-3)
    {
        SKIP("the mode's fastest rate is not a whole number of images per second, which is what 'fps' takes");
    }
    // Argus gives a mode's durations in whole nanoseconds, which a whole rate does not divide into.
    PluginProcess plugin =
        argus_plugin({ "--endpoint=" + endpoint, "--camera=head:device=0,fps=" + std::to_string(std::lround(rate)) });
    REQUIRE(serves_its_camera(endpoint));
    const std::optional<CameraReader> reader = open_once_it_delivers(endpoint, { .window = 2 });
    REQUIRE(std::abs(reader->group().streams.at(0).frame_rate - rate) < 1e-3);
    REQUIRE(plugin.stop(SIGTERM) == 0);
}

TEST_CASE("a pair of sensors is published as frame sets of one moment", "[device][camera_argus]")
{
    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    PluginProcess plugin = argus_plugin({ "--endpoint=" + endpoint, "--camera=head:left=0,right=1" });
    if (!serves_its_camera(endpoint))
    {
        SKIP(NO_CAMERA);
    }
    std::optional<CameraReader> reader = open_once_it_delivers(endpoint, { .window = 2 });
    const GroupDescription& group = reader->group();
    REQUIRE(group.streams.size() == 2);
    REQUIRE(group.streams[0].id == "head/left");
    REQUIRE(group.streams[1].id == "head/right");
    for (const StreamDescription& stream : group.streams)
    {
        require_an_argus_stream(stream, DmabufLayout::ROWS);
    }
    // Argus numbers the captures of each sensor by itself.
    require_frames_of_a_camera(*reader, false);

    // The two images of a frame set began within half a frame of each other, and each
    // sensor's captures are numbered one after another.
    const double half_frame_ns = 0.5e9 / group.streams[0].frame_rate;
    std::optional<std::uint64_t> previous;
    std::uint64_t missing = 0;
    for (int i = 0; i < 120; ++i)
    {
        const std::optional<FrameSet> frames = reader->next(5s);
        REQUIRE(frames.has_value());
        const ImageInfo left = frames->image(0).info;
        const ImageInfo right = frames->image(1).info;
        REQUIRE(left.device_time_ns > 0);
        REQUIRE(std::abs(static_cast<double>(right.device_time_ns - left.device_time_ns)) <= half_frame_ns);
        if (previous && frames->skipped() == 0)
        {
            missing += left.device_frame_id - *previous - 1;
        }
        previous = left.device_frame_id;
    }
    // A camera that keeps its rate loses next to nothing before publication.
    REQUIRE(missing <= 2);
    REQUIRE(plugin.stop(SIGTERM) == 0);
}

TEST_CASE("an Argus camera in blocks is handed out as buffers for the board's hardware", "[device][camera_argus]")
{
    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    PluginProcess plugin = argus_plugin({ "--endpoint=" + endpoint, "--camera=head:device=0,layout=blocks" });
    if (!serves_its_camera(endpoint))
    {
        SKIP(NO_CAMERA);
    }
    std::optional<CameraReader> reader = open_once_it_delivers(endpoint, { .window = 2 });
    require_an_argus_stream(reader->group().streams.at(0), DmabufLayout::BLOCKS);
    std::uint64_t sequence = 0;
    for (int i = 0; i < 60; ++i)
    {
        const std::optional<FrameSet> frames = reader->next(5s);
        REQUIRE(frames.has_value());
        REQUIRE(frames->sequence() > sequence);
        sequence = frames->sequence();
        const ImageView image = frames->image(0);
        REQUIRE(image.dmabuf >= 0);
        REQUIRE_THROWS_AS(image.cuda_plane(0), std::logic_error);
        REQUIRE(frames->timeline().capture_ns != TIME_UNKNOWN);
    }
    REQUIRE(plugin.stop(SIGTERM) == 0);
}

TEST_CASE("a reader that holds frame sets does not starve an Argus camera, and the sensor is free after a stop",
          "[device][camera_argus]")
{
    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    for (int run = 0; run < 2; ++run)
    {
        // The second run finds the sensor free again: the first plugin let go of it.
        PluginProcess plugin = argus_plugin({ "--endpoint=" + endpoint, "--camera=head:device=0" });
        if (!serves_its_camera(endpoint))
        {
            REQUIRE(run == 0);
            SKIP(NO_CAMERA);
        }
        std::optional<CameraReader> reader =
            open_once_it_delivers(endpoint, { .window = 2, .order = DeliveryOrder::IN_ORDER });
        // Argus keeps buffers of its own in hand, so a reader that would hold more than the
        // pool has left for readers is refused, and told why.
        REQUIRE_THROWS_WITH(
            CameraReader::open("head", { .window = 4, .order = DeliveryOrder::IN_ORDER }, { .endpoint = endpoint }),
            ContainsSubstring("does not fit the pool") && ContainsSubstring("for the backend"));

        // The reader takes its whole window and keeps it for three seconds. The camera then
        // has only the buffers the plugin keeps back for Argus, and goes on capturing with them.
        std::optional<FrameSet> first = reader->next(5s);
        std::optional<FrameSet> second = reader->next(5s);
        REQUIRE(first.has_value());
        REQUIRE(second.has_value());
        const std::uint32_t generation = second->generation();
        const std::int64_t held_at_ns = second->image(0).info.device_time_ns;
        const auto frame_ns = static_cast<std::int64_t>(1e9 / reader->group().streams[0].frame_rate);
        std::this_thread::sleep_for(3s);
        first.reset();
        second.reset();
        std::int64_t previous_ns = 0;
        for (int i = 0; i < 30; ++i)
        {
            const std::optional<FrameSet> frames = reader->next(5s);
            REQUIRE(frames.has_value());
            // The same run of the camera: it was not lost for want of buffers and opened again.
            REQUIRE(frames->generation() == generation);
            const std::int64_t at_ns = frames->image(0).info.device_time_ns;
            if (i == 0)
            {
                REQUIRE(at_ns - held_at_ns > 2'500'000'000); // it went on capturing meanwhile
            }
            else
            {
                REQUIRE(at_ns - previous_ns < 2 * frame_ns); // and still does, frame after frame
            }
            previous_ns = at_ns;
        }
        REQUIRE(plugin.stop(SIGTERM) == 0);
    }
}

TEST_CASE("a second plugin on a sensor leaves the first one's camera alone, and has the sensor once it is free",
          "[device][camera_argus]")
{
    TemporaryDirectory first_directory;
    TemporaryDirectory second_directory;
    PluginProcess first = argus_plugin({ "--endpoint=" + first_directory.socket_path(), "--camera=head:device=0" });
    if (!serves_its_camera(first_directory.socket_path()))
    {
        SKIP(NO_CAMERA);
    }
    std::optional<CameraReader> watching = open_once_it_delivers(first_directory.socket_path(), { .window = 2 });

    // The second plugin runs and answers. As a client of the board's daemon it is told that
    // the sensor is taken and serves no camera yet; with Argus in its own process nothing
    // tells it, and its camera delivers nothing. Either way the first plugin's camera goes on.
    PluginProcess second = argus_plugin({ "--endpoint=" + second_directory.socket_path(), "--camera=head:device=0" });
    REQUIRE(listed_when_serving(second_directory.socket_path()).has_value());
    // What the camera lost is a gap in its capture numbers that the reader did not skip
    // itself: it read nothing while the second plugin started.
    std::optional<std::uint64_t> previous;
    std::uint64_t lost = 0;
    for (int i = 0; i < 90; ++i)
    {
        const std::optional<FrameSet> frames = watching->next(5s);
        REQUIRE(frames.has_value());
        const std::uint64_t capture = frames->image(0).info.device_frame_id;
        if (previous)
        {
            REQUIRE(capture > *previous);
            REQUIRE(capture - *previous > frames->skipped());
            lost += capture - *previous - 1 - frames->skipped();
        }
        previous = capture;
    }
    REQUIRE(lost == 0);
    watching.reset();

    // Once the first plugin has let go of the sensor, the second one's camera delivers: the
    // plugin looked for it again, or opened again the one that delivered nothing.
    REQUIRE(first.stop(SIGTERM) == 0);
    std::optional<CameraReader> reader = open_once_it_delivers(second_directory.socket_path(), { .window = 2 });
    require_frames_of_a_camera(*reader);
    REQUIRE(second.stop(SIGTERM) == 0);
}
