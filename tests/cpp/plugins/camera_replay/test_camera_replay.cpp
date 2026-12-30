// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <camera/camera_host.hpp>
#include <camera/camera_reader.hpp>
#include <camera/cuda_pool.hpp>
#include <camera/options.hpp>
#include <camera_plugin_test_support/camera_plugin_process.hpp>
#include <camera_replay/replay_backend.hpp>
#include <camera_replay_recording/annexb.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

using namespace camera_plugin_test_support;
using namespace core::camera;
using namespace plugins::camera_replay;
using namespace std::chrono_literals;
using Catch::Matchers::ContainsSubstring;

namespace
{

// The recordings of CMakeLists.txt: FRAMES flat frames each, whose luma says which frame it is.
constexpr std::uint64_t FRAMES = 12;
constexpr std::uint32_t WIDTH = 320;
constexpr std::uint32_t HEIGHT = 240;

// A recording, where the build put it: beside this executable, also on a machine it was copied to.
std::string recording(const std::string& name)
{
    std::error_code ignored;
    const std::filesystem::path beside = std::filesystem::read_symlink("/proc/self/exe", ignored).parent_path();
    return (beside / "camera_replay_recordings" / name).string();
}

std::vector<OpenedCamera> open_replay(const Backend& backend, const std::string& argument)
{
    const CameraConfig config = parse_camera_argument(argument, backend.name);
    return backend.open({ &config, 1 });
}

std::vector<OpenedCamera> open_replay(const std::string& argument)
{
    return open_replay(replay_backend(), argument);
}

std::vector<std::uint8_t> read(const std::string& path)
{
    std::ifstream file(path, std::ios::binary);
    REQUIRE(file.good());
    return { std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>() };
}

// A file beside the test's socket, removed with the test's directory.
std::string write(const TemporaryDirectory& directory, const std::string& name, const std::vector<std::uint8_t>& bytes)
{
    const std::string path = (std::filesystem::path(directory.socket_path()).parent_path() / name).string();
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    REQUIRE(file.good());
    return path;
}

std::int64_t due_ns(std::uint64_t frame, std::uint64_t fps)
{
    return static_cast<std::int64_t>(frame * 1'000'000'000 / fps);
}

// The `count` frame numbers that end with `last`, in order: what a reader gets of a camera
// that plays up to `last`, from whichever frame the reader was first there for. Empty for a
// count that is none or more than there are frames, which no reading equals.
std::vector<std::uint64_t> run_to(std::uint64_t last, std::size_t count)
{
    if (count == 0 || count > last + 1)
    {
        return {};
    }
    std::vector<std::uint64_t> run(count);
    std::iota(run.begin(), run.end(), last + 1 - count);
    return run;
}

// The frame's flat color, give or take what the encoder lost: the luma the recording has for
// the frame, and its chroma, U before V.
void require_flat(const ImageView& image, int luma)
{
    const std::vector<std::byte> pixels = pixels_of(image);
    const std::size_t luma_bytes = std::size_t{ WIDTH } * HEIGHT;
    REQUIRE(pixels.size() == luma_bytes * 3 / 2);
    const auto near = [&](std::size_t at, int value) { return std::abs(std::to_integer<int>(pixels[at]) - value) <= 2; };
    for (const std::size_t at : { std::size_t{ 0 }, luma_bytes / 2 + WIDTH / 2, luma_bytes - 1 })
    {
        if (!near(at, luma))
        {
            FAIL("luma byte " << at << " is " << std::to_integer<int>(pixels[at]) << ", not " << luma);
        }
    }
    for (const std::size_t at : { luma_bytes, pixels.size() - 2 })
    {
        if (!near(at, 100) || !near(at + 1, 160))
        {
            FAIL("chroma at byte " << at << " is " << std::to_integer<int>(pixels[at]) << ", "
                                   << std::to_integer<int>(pixels[at + 1]) << ", not 100, 160");
        }
    }
}

} // namespace

TEST_CASE("a recorded pair is played as one camera, frame by frame, and restarts at its end", "[gpu][camera_replay]")
{
    if (!cuda_unavailable().empty())
    {
        SKIP(cuda_unavailable());
    }
    REQUIRE(replay_backend().name == "replay");
    constexpr std::uint64_t FPS = 60;
    std::vector<OpenedCamera> opened =
        open_replay("head:left=" + recording("pair_left.h264") + ",right=" + recording("pair_right.h264") +
                    ",fps=" + std::to_string(FPS));
    REQUIRE(opened.size() == 1);
    INFO(opened[0].absent);
    REQUIRE(opened[0].source != nullptr);

    // What a stream is comes from the recording's first frame.
    const GroupDescription group = opened[0].source->describe();
    REQUIRE(group.id == "head");
    REQUIRE(group.streams.size() == 2);
    REQUIRE(group.streams[0].id == "head/left");
    REQUIRE(group.streams[1].id == "head/right");
    for (const StreamDescription& stream : group.streams)
    {
        REQUIRE(stream.pixel_format == PixelFormat::NV12);
        REQUIRE(stream.memory == MemoryKind::CUDA);
        REQUIRE(stream.cuda_device == cuda_device_uuid(0));
        REQUIRE(stream.width == WIDTH);
        REQUIRE(stream.height == HEIGHT);
        REQUIRE(stream.frame_rate == static_cast<double>(FPS));
        REQUIRE(stream.plane_count == 2);
        REQUIRE(stream.planes[0].offset_bytes == 0);
        REQUIRE(stream.planes[0].stride_bytes == WIDTH);
        REQUIRE(stream.planes[1].offset_bytes == WIDTH * HEIGHT);
        REQUIRE(stream.planes[1].stride_bytes == WIDTH);
        REQUIRE(stream.slot_bytes == WIDTH * HEIGHT * 3 / 2);
        // A recording knows nothing of its lens: a calibration file says it.
        REQUIRE_FALSE(stream.intrinsics.has_value());
        REQUIRE_FALSE(stream.pose.has_value());
    }

    const TemporaryDirectory directory;
    CameraHost host(directory.socket_path());
    host.add_camera(std::move(opened[0].source));
    host.start();
    CameraReader reader = CameraReader::open(
        "head", { .window = 2, .order = DeliveryOrder::IN_ORDER }, { .endpoint = directory.socket_path() });

    // Three times through the recording and more.
    std::optional<std::uint64_t> previous_frame;
    std::int64_t previous_capture_ns = 0;
    std::uint32_t previous_generation = 0;
    std::uint32_t loops = 0;
    for (int i = 0; i < 40; ++i)
    {
        const std::optional<FrameSet> frames = reader.next(2s);
        REQUIRE(frames.has_value());
        REQUIRE(frames->image_count() == 2);

        // The frames of one index are one frame set: one number, one time, and each eye's own picture.
        const ImageInfo& left = frames->image(0).info;
        const ImageInfo& right = frames->image(1).info;
        const std::uint64_t frame = left.device_frame_id;
        const std::uint64_t index = frame % FRAMES;
        REQUIRE(right.device_frame_id == frame);
        REQUIRE(left.device_time_ns == due_ns(index, FPS));
        REQUIRE(right.device_time_ns == due_ns(index, FPS));
        require_flat(frames->image(0), 40 + 16 * static_cast<int>(index));
        require_flat(frames->image(1), 48 + 16 * static_cast<int>(index));

        // Each frame is captured at its place on one schedule, and published after.
        const FrameTimeline& timeline = frames->timeline();
        REQUIRE(timeline.capture_ns <= timeline.sdk_ready_ns);
        REQUIRE(timeline.sdk_ready_ns <= timeline.published_ns);
        if (previous_frame)
        {
            REQUIRE(frame > *previous_frame);
            // Whole frame periods apart, to the nanosecond a period is rounded to. A machine
            // that stalled for a second makes the camera start its schedule again: one long
            // step, and periods that are rounded from the new start.
            const std::int64_t step = timeline.capture_ns - previous_capture_ns;
            const std::int64_t periods = due_ns(frame, FPS) - due_ns(*previous_frame, FPS);
            REQUIRE((std::abs(step - periods) <= 1 || step > periods + 1'000'000'000));
            // The recording's first frame does not follow its last: a new generation.
            const auto began = static_cast<std::uint32_t>(frame / FRAMES - *previous_frame / FRAMES);
            REQUIRE(frames->generation() == previous_generation + began);
            loops += began;
        }
        previous_frame = frame;
        previous_capture_ns = timeline.capture_ns;
        previous_generation = frames->generation();
    }
    REQUIRE(loops >= 3);
    host.stop();
}

TEST_CASE("a seamless loop goes on as if the first frame followed the last", "[gpu][camera_replay]")
{
    if (!cuda_unavailable().empty())
    {
        SKIP(cuda_unavailable());
    }
    constexpr std::uint64_t FPS = 60;
    std::vector<OpenedCamera> opened = open_replay("ring:file=" + recording("single.h265") + ",fps=60,loop=seamless");
    INFO(opened[0].absent);
    REQUIRE(opened[0].source != nullptr);

    const TemporaryDirectory directory;
    CameraHost host(directory.socket_path());
    host.add_camera(std::move(opened[0].source));
    host.start();
    CameraReader reader = CameraReader::open(
        "ring", { .window = 2, .order = DeliveryOrder::IN_ORDER }, { .endpoint = directory.socket_path() });

    // Readers are not told of the loop: the generation stays and the recording's clock goes on.
    std::optional<std::uint64_t> previous;
    for (int i = 0; i < 40; ++i)
    {
        const std::optional<FrameSet> frames = reader.next(2s);
        REQUIRE(frames.has_value());
        const ImageInfo& image = frames->image(0).info;
        REQUIRE((!previous || image.device_frame_id > *previous));
        REQUIRE(frames->generation() == 0);
        REQUIRE(image.device_time_ns == due_ns(image.device_frame_id, FPS));
        require_flat(frames->image(0), 40 + 16 * static_cast<int>(image.device_frame_id % FRAMES));
        previous = image.device_frame_id;
    }
    REQUIRE(*previous >= 3 * FRAMES);
    host.stop();
}

TEST_CASE("a recording that is not looped ends its camera, which stays away", "[gpu][camera_replay]")
{
    if (!cuda_unavailable().empty())
    {
        SKIP(cuda_unavailable());
    }
    const Backend backend = replay_backend();
    const std::string camera = "tail:file=" + recording("single.h265") + ",fps=10,loop=off";
    std::vector<OpenedCamera> opened = open_replay(backend, camera);
    INFO(opened[0].absent);
    REQUIRE(opened[0].source != nullptr);
    const GroupDescription group = opened[0].source->describe();
    REQUIRE(group.streams.size() == 1);
    REQUIRE(group.streams[0].id == "tail/0");
    REQUIRE(group.streams[0].width == WIDTH);
    REQUIRE(group.streams[0].height == HEIGHT);
    REQUIRE(group.streams[0].frame_rate == 10.0);

    const TemporaryDirectory directory;
    CameraHost host(directory.socket_path());
    host.add_camera(std::move(opened[0].source));
    host.start();
    CameraReader reader = CameraReader::open(
        "tail", { .window = 2, .order = DeliveryOrder::IN_ORDER }, { .endpoint = directory.socket_path() });

    // From the frame the reader was there for, every frame comes once, in order, up to the
    // last, and then none. Frames published before the reader subscribed are not kept for it.
    std::vector<std::uint64_t> came;
    while (const std::optional<FrameSet> frames = reader.next(1s))
    {
        const std::uint64_t frame = frames->image(0).info.device_frame_id;
        REQUIRE(frame < FRAMES);
        REQUIRE(frames->generation() == 0);
        REQUIRE(frames->skipped() == 0);
        require_flat(frames->image(0), 40 + 16 * static_cast<int>(frame));
        came.push_back(frame);
    }
    REQUIRE_FALSE(came.empty());
    REQUIRE(came == run_to(FRAMES - 1, came.size()));

    // The camera is gone: the host lets go of it, and the backend does not play it again.
    std::vector<std::string> gone;
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (gone.empty() && std::chrono::steady_clock::now() < deadline)
    {
        gone = host.release_lost();
        std::this_thread::sleep_for(10ms);
    }
    REQUIRE(gone == std::vector<std::string>{ "tail" });
    opened = open_replay(backend, camera);
    REQUIRE(opened.size() == 1);
    REQUIRE(opened[0].source == nullptr);
    REQUIRE_THAT(opened[0].absent, ContainsSubstring("played to the end"));
    REQUIRE_FALSE(reader.next(100ms).has_value());
    host.stop();
}

TEST_CASE("a recording the decoder does not take is refused, and one that fails in play stops its camera",
          "[gpu][camera_replay]")
{
    if (!cuda_unavailable().empty())
    {
        SKIP(cuda_unavailable());
    }
    const TemporaryDirectory directory;

    // A keyframe to the splitter and nothing to the decoder: wrong as written, so it is thrown.
    const std::string hollow = write(
        directory, "hollow.h264", { 0, 0, 0, 1, 0x67, 0x64, 0, 0, 0, 1, 0x68, 0xeb, 0, 0, 0, 1, 0x65, 0x88, 0x84 });
    REQUIRE_THROWS_WITH(open_replay("head:file=" + hollow), ContainsSubstring("camera 'head' (replay backend)") &&
                                                                ContainsSubstring(hollow) &&
                                                                ContainsSubstring("cannot be decoded"));
    REQUIRE_THROWS_AS(open_replay("head:file=" + hollow), std::invalid_argument);

    // The recording with a frame put in after its sixth that the decoder gives no image for.
    constexpr std::uint64_t DAMAGED = 6;
    std::vector<std::uint8_t> stream = read(recording("pair_left.h264"));
    const std::vector<AccessUnit> units = split_access_units(stream, Codec::H264);
    REQUIRE(units.size() == FRAMES);
    const std::vector<std::uint8_t> no_picture = { 0, 0, 0, 1, 0x41, 0x9a, 0xff, 0xff, 0xff, 0xff, 0x80 };
    stream.insert(
        stream.begin() + static_cast<std::ptrdiff_t>(units[DAMAGED].offset), no_picture.begin(), no_picture.end());
    const std::string damaged = write(directory, "damaged.h264", stream);

    std::vector<OpenedCamera> opened = open_replay("head:file=" + damaged + ",fps=10,loop=off");
    INFO(opened[0].absent);
    REQUIRE(opened[0].source != nullptr);
    CameraHost host(directory.socket_path());
    host.add_camera(std::move(opened[0].source));
    host.start();
    CameraReader reader = CameraReader::open(
        "head", { .window = 2, .order = DeliveryOrder::IN_ORDER }, { .endpoint = directory.socket_path() });

    std::vector<std::uint64_t> came;
    while (const std::optional<FrameSet> frames = reader.next(1s))
    {
        came.push_back(frames->image(0).info.device_frame_id);
    }
    // The decoder gives no image for that frame, or refuses it: the camera stops there and
    // is not lost. A decoder that conceals the damage gives an image, and then the
    // recording plays to its end. What must not happen is a frame passed over: either way
    // the frames come once each, in order, from the one the reader was there for.
    REQUIRE_FALSE(came.empty());
    const std::vector<std::uint64_t> to_the_damage = run_to(DAMAGED - 1, came.size());
    const std::vector<std::uint64_t> to_the_end = run_to(FRAMES, came.size());
    REQUIRE((came == to_the_damage || came == to_the_end));
    if (came == to_the_damage)
    {
        REQUIRE(host.release_lost().empty());
    }
    host.stop();
}

TEST_CASE("a recording of one frame is a still picture, which does not restart its camera", "[gpu][camera_replay]")
{
    if (!cuda_unavailable().empty())
    {
        SKIP(cuda_unavailable());
    }
    const TemporaryDirectory directory;
    std::vector<std::uint8_t> stream = read(recording("pair_left.h264"));
    stream.resize(split_access_units(stream, Codec::H264).front().size);
    const std::string still = write(directory, "still.h264", stream);

    std::vector<OpenedCamera> opened = open_replay("head:file=" + still + ",fps=60");
    INFO(opened[0].absent);
    REQUIRE(opened[0].source != nullptr);
    CameraHost host(directory.socket_path());
    host.add_camera(std::move(opened[0].source));
    host.start();
    CameraReader reader = CameraReader::open(
        "head", { .window = 2, .order = DeliveryOrder::IN_ORDER }, { .endpoint = directory.socket_path() });
    std::optional<std::uint64_t> previous;
    for (int i = 0; i < 12; ++i)
    {
        const std::optional<FrameSet> frames = reader.next(2s);
        REQUIRE(frames.has_value());
        const ImageInfo& image = frames->image(0).info;
        REQUIRE((!previous || image.device_frame_id > *previous));
        REQUIRE(frames->generation() == 0);
        REQUIRE(image.device_time_ns == 0);
        require_flat(frames->image(0), 40);
        previous = image.device_frame_id;
    }
    host.stop();
}

TEST_CASE("the replay plugin is read from another process, by a reader that takes the newest frames",
          "[integration][gpu][camera_replay]")
{
    if (!cuda_unavailable().empty())
    {
        SKIP(cuda_unavailable());
    }
    constexpr std::uint64_t FPS = 60;
    const TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    PluginProcess plugin(CAMERA_REPLAY_EXECUTABLE,
                         { "--endpoint=" + endpoint, "--camera=head:left=" + recording("pair_left.h264") +
                                                         ",right=" + recording("pair_right.h264") + ",fps=60" });
    std::optional<CameraReader> reader = open_when_ready(endpoint, "head");
    REQUIRE(reader.has_value());
    REQUIRE(reader->group().streams.size() == 2);
    REQUIRE(reader->group().streams[0].memory == MemoryKind::CUDA);

    // The images are read on the device, in this process: each is the frame its number says,
    // in both eyes, also across the recording's end, where the generation goes up.
    std::set<std::uint32_t> generations;
    std::optional<std::uint64_t> previous;
    for (int i = 0; i < 60; ++i)
    {
        const std::optional<FrameSet> frames = reader->next(2s);
        REQUIRE(frames.has_value());
        REQUIRE(frames->image_count() == 2);
        const std::uint64_t frame = frames->image(0).info.device_frame_id;
        REQUIRE(frames->image(1).info.device_frame_id == frame);
        REQUIRE((!previous || frame > *previous));
        REQUIRE(frames->generation() == frame / FRAMES);
        REQUIRE(frames->image(0).info.device_time_ns == due_ns(frame % FRAMES, FPS));
        require_flat(frames->image(0), 40 + 16 * static_cast<int>(frame % FRAMES));
        require_flat(frames->image(1), 48 + 16 * static_cast<int>(frame % FRAMES));
        generations.insert(frames->generation());
        previous = frame;
    }
    REQUIRE(generations.size() >= 3);
    REQUIRE(plugin.stop(SIGTERM) == 0);
}
