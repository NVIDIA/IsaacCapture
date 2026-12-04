// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <camera/camera_host.hpp>
#include <camera/camera_reader.hpp>
#include <camera/options.hpp>
#include <camera_plugin_test_support/camera_plugin_process.hpp>
#include <camera_sipl/sipl_backend.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <sys/stat.h>

#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <deque>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace camera_plugin_test_support;
using namespace core::camera;
using namespace plugins::camera_sipl;
using namespace std::chrono_literals;
using Catch::Matchers::ContainsSubstring;

namespace
{

// The rig the cases run on, as the build was told: tests/cpp/plugins/camera_sipl/CMakeLists.txt.
const std::string RIG = std::string("platform_config_json=") + CAMERA_SIPL_TEST_PLATFORM_CONFIG_JSON +
                        ",platform_config_name=" + CAMERA_SIPL_TEST_PLATFORM_CONFIG_NAME;
const std::string LEFT = CAMERA_SIPL_TEST_LEFT;
const std::string RIGHT = CAMERA_SIPL_TEST_RIGHT;
const std::string ONE_SENSOR = "head:" + RIG + ",device=" + LEFT;
const std::string PAIR = "head:" + RIG + ",left=" + LEFT + ",right=" + RIGHT;

PluginProcess sipl_plugin(const std::vector<std::string>& arguments)
{
    return PluginProcess(CAMERA_SIPL_EXECUTABLE, arguments);
}

std::vector<OpenedCamera> open_sipl(const std::vector<std::string>& arguments)
{
    const Backend backend = sipl_backend();
    std::vector<CameraConfig> cameras;
    for (const std::string& argument : arguments)
    {
        cameras.push_back(parse_camera_argument(argument, backend.name));
    }
    return backend.open(cameras);
}

// Whether a plugin that was just started serves a camera. A plugin opens its cameras before
// it answers, which takes SIPL some seconds, so its first answer says: cameras that SIPL
// could not bring up are not in it. A plugin that does not answer at all did not start, which
// no board without cameras explains.
bool serves_a_camera(const std::string& endpoint)
{
    const std::optional<std::vector<GroupListing>> listed = listed_when_serving(endpoint);
    REQUIRE(listed.has_value());
    return !listed->empty();
}

constexpr const char* NO_CAMERA =
    "the plugin has no camera to serve: SIPL could not bring up the rig's sensors, or "
    "something else has them";

// A camera that was just opened, once its first frame set has come.
std::optional<CameraReader> open_once_it_delivers(const std::string& endpoint,
                                                  const ReaderOptions& options,
                                                  const std::string& group = "head")
{
    std::optional<CameraReader> reader = open_when_ready(endpoint, group, options);
    REQUIRE(reader.has_value());
    REQUIRE(reader->next(30s).has_value());
    return reader;
}

// What every stream of a SIPL camera says of itself.
void require_a_sipl_stream(const StreamDescription& stream, DmabufLayout layout)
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
    // SIPL stamps the start of frame; it does not say what the sensor or its lens is.
    REQUIRE(stream.capture_moment == CaptureMoment::EXPOSURE_END);
    REQUIRE(stream.shutter == Shutter::UNKNOWN);
    // The image processor writes BT.709 in full range.
    REQUIRE(stream.color_range == ColorRange::FULL);
    REQUIRE(stream.color_matrix == ColorMatrix::BT709);
    REQUIRE_FALSE(stream.intrinsics.has_value());
    REQUIRE_FALSE(stream.pose.has_value());
}

// Which buffer a DMA-BUF descriptor is of: descriptors of one buffer share it.
ino_t buffer_of(int descriptor)
{
    struct stat status = {};
    REQUIRE(::fstat(descriptor, &status) == 0);
    return status.st_ino;
}

} // namespace

TEST_CASE("the SIPL backend refuses options it does not accept before it asks SIPL for anything", "[unit][camera_sipl]")
{
    REQUIRE(sipl_backend().name == "sipl");
    // The sensors are the board's, and which of them are a pair is for the configuration to say.
    REQUIRE_FALSE(sipl_backend().discover);
    const std::string head = "head:" + RIG;
    REQUIRE_THROWS_WITH(open_sipl({ "head:device=0" }),
                        ContainsSubstring("camera 'head' (sipl backend)") && ContainsSubstring("platform_config_json"));
    REQUIRE_THROWS_WITH(
        open_sipl({ "head:platform_config_json=/some/file.json" }), ContainsSubstring("platform_config_name"));
    REQUIRE_THROWS_WITH(open_sipl({ head + ",left=0" }), ContainsSubstring("'left' and 'right'"));
    REQUIRE_THROWS_WITH(open_sipl({ head + ",right=1" }), ContainsSubstring("'left' and 'right'"));
    REQUIRE_THROWS_WITH(open_sipl({ head + ",device=0,left=0,right=1" }), ContainsSubstring("'left' and 'right'"));
    REQUIRE_THROWS_WITH(open_sipl({ head + ",left=2,right=2" }), ContainsSubstring("the same sensor"));
    REQUIRE_THROWS_WITH(open_sipl({ head + ",layout=diagonal" }), ContainsSubstring("rows or blocks"));
    REQUIRE_THROWS_WITH(open_sipl({ head + ",device=100" }), ContainsSubstring("device"));
    REQUIRE_THROWS_WITH(open_sipl({ head + ",memory=host" }), ContainsSubstring("memory"));

    // A sensor is one camera's, and the cameras are sensors of one configuration.
    REQUIRE_THROWS_WITH(
        open_sipl({ head + ",left=0,right=1", "wrist:" + RIG + ",device=1" }),
        ContainsSubstring("camera 'wrist'") && ContainsSubstring("sensor 1") && ContainsSubstring("camera 'head'"));
    REQUIRE_THROWS_WITH(
        open_sipl({ head + ",device=0", "wrist:platform_config_json=/another.json,platform_config_name=OTHER,device=1" }),
        ContainsSubstring("camera 'wrist'") && ContainsSubstring("one SIPL configuration"));
    REQUIRE_THROWS_WITH(open_sipl({ head + ",device=0", "wrist:" + RIG + ",device=1,layout=blocks" }),
                        ContainsSubstring("one SIPL configuration"));
}

TEST_CASE("a platform file, a configuration, a sensor or a tuning file that is not there stops the plugin",
          "[unit][camera_sipl]")
{
    // What the files say is read before a camera is touched, and what is wrong with it is
    // wrong with the configuration as written: none of this waits for a camera.
    REQUIRE_THROWS_WITH(open_sipl({ "head:platform_config_json=/no/such/platform.json,platform_config_name=NONE" }),
                        ContainsSubstring("/no/such/platform.json"));
    REQUIRE_THROWS_AS(open_sipl({ std::string("head:platform_config_json=") + CAMERA_SIPL_TEST_PLATFORM_CONFIG_JSON +
                                  ",platform_config_name=NO_SUCH_CONFIGURATION" }),
                      std::invalid_argument);
    // The refusal names the sensors the configuration does have.
    REQUIRE_THROWS_WITH(open_sipl({ "head:" + RIG + ",device=60" }),
                        ContainsSubstring("has no sensor 60") && ContainsSubstring(LEFT + " ("));
    REQUIRE_THROWS_WITH(open_sipl({ ONE_SENSOR + ",nito_dir=/no/such/directory" }),
                        ContainsSubstring("tuning file") && ContainsSubstring("/no/such/directory"));
}

TEST_CASE("one sensor of a SIPL camera is read from another process, where the image processor wrote it",
          "[device][camera_sipl]")
{
    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    PluginProcess plugin = sipl_plugin({ "--endpoint=" + endpoint, "--camera=" + ONE_SENSOR });
    if (!serves_a_camera(endpoint))
    {
        SKIP(NO_CAMERA);
    }
    std::optional<CameraReader> reader = open_once_it_delivers(endpoint, { .window = 2 });
    const GroupDescription& group = reader->group();
    REQUIRE(group.id == "head");
    REQUIRE(group.streams.size() == 1);
    REQUIRE(group.streams[0].id == "head/0");
    require_a_sipl_stream(group.streams[0], DmabufLayout::ROWS);
    REQUIRE_FALSE(group.imu.has_value());
    require_frames_of_a_camera(*reader);

    // An image is a hardware buffer of the reader's as well, one per slot, and a camera that
    // keeps its rate loses nothing before publication: the sensor numbers its frames.
    std::set<int> buffers;
    std::optional<std::uint64_t> previous;
    std::uint64_t missing = 0;
    for (int i = 0; i < 60; ++i)
    {
        const std::optional<FrameSet> frames = reader->next(5s);
        REQUIRE(frames.has_value());
        REQUIRE(frames->image(0).dmabuf >= 0);
        buffers.insert(frames->image(0).dmabuf);
        const std::uint64_t number = frames->image(0).info.device_frame_id;
        if (previous && frames->skipped() == 0)
        {
            REQUIRE(number > *previous);
            missing += number - *previous - 1;
        }
        previous = number;
    }
    REQUIRE(buffers.size() > 1);
    REQUIRE(buffers.size() <= group.streams[0].slot_count);
    REQUIRE(missing <= 2);
    REQUIRE(plugin.stop(SIGTERM) == 0);
}

TEST_CASE("a pair of SIPL sensors is published as frame sets of one moment", "[device][camera_sipl]")
{
    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    PluginProcess plugin = sipl_plugin({ "--endpoint=" + endpoint, "--camera=" + PAIR });
    if (!serves_a_camera(endpoint))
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
        require_a_sipl_stream(stream, DmabufLayout::ROWS);
    }
    // Each sensor numbers its own frames, from when it started.
    require_frames_of_a_camera(*reader, false);

    // The two images of a frame set began within half a frame of each other, and each
    // sensor's frames are numbered one after another.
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
    REQUIRE(missing <= 2);
    REQUIRE(plugin.stop(SIGTERM) == 0);
}

TEST_CASE("a SIPL camera in blocks is handed out as buffers for the board's hardware", "[device][camera_sipl]")
{
    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    // The pair's second sensor alone: the plugin opens that one and no other, under its own index.
    PluginProcess plugin =
        sipl_plugin({ "--endpoint=" + endpoint, "--camera=head:" + RIG + ",device=" + RIGHT + ",layout=blocks" });
    if (!serves_a_camera(endpoint))
    {
        SKIP(NO_CAMERA);
    }
    std::optional<CameraReader> reader = open_once_it_delivers(endpoint, { .window = 2 });
    require_a_sipl_stream(reader->group().streams.at(0), DmabufLayout::BLOCKS);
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

TEST_CASE("two cameras of the plugin are sensors of one configuration and are served together", "[device][camera_sipl]")
{
    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    PluginProcess plugin = sipl_plugin({ "--endpoint=" + endpoint, "--camera=left_eye:" + RIG + ",device=" + LEFT,
                                         "--camera=right_eye:" + RIG + ",device=" + RIGHT });
    if (!serves_a_camera(endpoint))
    {
        SKIP(NO_CAMERA);
    }
    REQUIRE(listed_when_serving(endpoint)->size() == 2);
    std::optional<CameraReader> left = open_once_it_delivers(endpoint, { .window = 2 }, "left_eye");
    std::optional<CameraReader> right = open_once_it_delivers(endpoint, { .window = 2 }, "right_eye");
    for (int i = 0; i < 60; ++i)
    {
        REQUIRE(left->next(5s).has_value());
        REQUIRE(right->next(5s).has_value());
    }
    REQUIRE(plugin.stop(SIGTERM) == 0);
}

TEST_CASE("a reader that holds frame sets does not starve a SIPL camera, and the cameras are free after a stop",
          "[device][camera_sipl]")
{
    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    for (int run = 0; run < 2; ++run)
    {
        // The second run finds the cameras free again: the first plugin let go of them.
        PluginProcess plugin = sipl_plugin({ "--endpoint=" + endpoint, "--camera=" + ONE_SENSOR });
        if (!serves_a_camera(endpoint))
        {
            REQUIRE(run == 0);
            SKIP(NO_CAMERA);
        }
        // A reader that takes every frame set in order: the pool keeps its window's worth for
        // it to catch up on, besides what it holds, and that is the whole pool here.
        std::optional<CameraReader> reader =
            open_once_it_delivers(endpoint, { .window = 3, .order = DeliveryOrder::IN_ORDER });
        // SIPL keeps buffers of its own in hand, so a reader that would hold more than the
        // pool has left for readers is refused, and told why.
        REQUIRE_THROWS_WITH(
            CameraReader::open("head", { .window = 4, .order = DeliveryOrder::IN_ORDER }, { .endpoint = endpoint }),
            ContainsSubstring("does not fit the pool") && ContainsSubstring("for the backend"));

        std::deque<FrameSet> held;
        std::uint64_t skipped = 0;
        for (int i = 0; i < 120; ++i)
        {
            // Two frame sets stay with the reader while it reads the next: its whole window.
            std::optional<FrameSet> frames = reader->next(5s);
            REQUIRE(frames.has_value());
            skipped += i == 0 ? 0 : frames->skipped();
            held.push_back(std::move(*frames));
            if (held.size() > 2)
            {
                held.pop_front();
            }
        }
        REQUIRE(skipped == 0);
        held.clear();
        REQUIRE(plugin.stop(SIGTERM) == 0);
    }
}

TEST_CASE("SIPL cameras that are stopped and started again go on in the buffers they had", "[device][camera_sipl]")
{
    // In this process, since it is the plugin's own cameras that stop and start: SIPL is shut
    // down and brought up again around the buffers readers were given, which is also what a
    // camera that was lost comes back to.
    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    const Backend backend = sipl_backend();
    const CameraConfig config = parse_camera_argument(PAIR, backend.name);
    std::vector<OpenedCamera> opened = backend.open({ &config, 1 });
    REQUIRE(opened.size() == 1);
    if (!opened[0].source)
    {
        SKIP(opened[0].absent);
    }
    CameraHost host(endpoint);
    host.add_camera(std::move(opened[0].source), 8);

    std::set<ino_t> before;
    std::set<ino_t> after;
    // A frame set of the first run stays with the test over the second: its reader's view of
    // the buffers, which CUDA has, is there while SIPL is given the same buffers again.
    std::optional<FrameSet> kept;
    std::vector<std::byte> kept_left;
    std::vector<std::byte> kept_right;
    for (std::set<ino_t>* buffers : { &before, &after })
    {
        host.start();
        std::optional<CameraReader> reader = open_once_it_delivers(endpoint, { .window = 2 });
        for (int i = 0; i < 60; ++i)
        {
            std::optional<FrameSet> frames = reader->next(5s);
            REQUIRE(frames.has_value());
            REQUIRE(frames->image_count() == 2);
            buffers->insert(buffer_of(frames->image(0).dmabuf));
            buffers->insert(buffer_of(frames->image(1).dmabuf));
            if (i == 59 && !kept)
            {
                kept = std::move(frames);
                kept_left = pixels_of(kept->image(0));
                kept_right = pixels_of(kept->image(1));
            }
        }
        reader.reset();
        host.stop();
        if (buffers == &before)
        {
            // The frame set was held while SIPL stopped, and SIPL wrote neither of its images
            // in that time. A host that has stopped serves no reader, so from here on the
            // frame set holds nothing, and the second run may write these buffers.
            REQUIRE(kept.has_value());
            const bool left_as_it_was = pixels_of(kept->image(0)) == kept_left;
            const bool right_as_it_was = pixels_of(kept->image(1)) == kept_right;
            REQUIRE(left_as_it_was);
            REQUIRE(right_as_it_was);
        }
    }
    REQUIRE(is_a_picture(kept_left));
    REQUIRE(before.size() > 2);
    for (const ino_t buffer : after)
    {
        REQUIRE(before.contains(buffer));
    }
}

TEST_CASE("SIPL cameras that are lost come back into their buffers, and leave what a reader holds alone",
          "[device][camera_sipl]")
{
    // In this process, with the plugin's own steps for cameras that are lost: they are let go
    // of and opened again while the host serves and a reader stays connected. Opening cameras
    // while SIPL has some open is what loses those, since SIPL opens the plugin's cameras together.
    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    const Backend backend = sipl_backend();
    const CameraConfig config = parse_camera_argument(PAIR, backend.name);
    std::vector<OpenedCamera> opened = backend.open({ &config, 1 });
    REQUIRE(opened.size() == 1);
    if (!opened[0].source)
    {
        SKIP(opened[0].absent);
    }
    CameraHost host(endpoint);
    host.add_camera(std::move(opened[0].source), 8);
    host.start();
    std::optional<CameraReader> reader = open_once_it_delivers(endpoint, { .window = 2 });

    // A frame set the reader keeps from before the loss to the end.
    std::optional<FrameSet> held = reader->next(5s);
    REQUIRE(held.has_value());
    const std::uint32_t generation = held->generation();
    const std::vector<std::byte> held_left = pixels_of(held->image(0));
    const std::vector<std::byte> held_right = pixels_of(held->image(1));
    const std::set<ino_t> held_buffers = { buffer_of(held->image(0).dmabuf), buffer_of(held->image(1).dmabuf) };
    std::set<ino_t> before;
    for (int i = 0; i < 60; ++i)
    {
        const std::optional<FrameSet> frames = reader->next(5s);
        REQUIRE(frames.has_value());
        before.insert(buffer_of(frames->image(0).dmabuf));
        before.insert(buffer_of(frames->image(1).dmabuf));
    }

    // Lost, and let go of.
    opened = backend.open({ &config, 1 });
    REQUIRE(opened.size() == 1);
    REQUIRE_FALSE(opened[0].source);
    REQUIRE(host.release_lost() == std::vector<std::string>{ "head" });

    // Back: a new run of the group, in the buffers the cameras left with, and never in one of
    // the two the reader still holds.
    opened = backend.open({ &config, 1 });
    REQUIRE(opened.size() == 1);
    REQUIRE(opened[0].source);
    host.add_camera(std::move(opened[0].source), 8);
    for (int i = 0; i < 60; ++i)
    {
        std::optional<FrameSet> frames = reader->next(i == 0 ? 30s : 5s);
        REQUIRE(frames.has_value());
        if (i == 0 && frames->generation() == generation)
        {
            // The reader reads in order: a frame set that was published between its last read
            // and the loss was sent to it then, in the room its window had, and comes first.
            frames.reset();
            frames = reader->next(30s);
            REQUIRE(frames.has_value());
        }
        REQUIRE(frames->generation() == generation + 1);
        for (std::size_t image = 0; image < 2; ++image)
        {
            const ino_t buffer = buffer_of(frames->image(image).dmabuf);
            REQUIRE(before.contains(buffer));
            REQUIRE_FALSE(held_buffers.contains(buffer));
        }
    }
    const bool left_as_it_was = pixels_of(held->image(0)) == held_left;
    const bool right_as_it_was = pixels_of(held->image(1)) == held_right;
    REQUIRE(left_as_it_was);
    REQUIRE(right_as_it_was);
    REQUIRE(is_a_picture(held_left));
    held.reset();
    reader.reset();
    host.stop();
}
