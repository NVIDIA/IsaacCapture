// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The CameraReader camera input against a Publisher with host or CUDA pools behind an Endpoint on a socket of the
// test's own.

#include <camera/cuda_pool.hpp>
#include <camera/endpoint.hpp>
#include <camera/endpoint_path.hpp>
#include <camera/host_pool.hpp>
#include <camera/message_socket.hpp>
#include <camera/messages.hpp>
#include <camera/publisher.hpp>
#include <camera/types.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <pose_camera_input/camera_input.hpp>
#include <pose_camera_reader/camera_reader_input.hpp>
#include <pose_provider_testing/fake_camera_input.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <poll.h>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

using namespace pose_provider;
using namespace std::chrono_literals;
using Catch::Matchers::ContainsSubstring;
using pose_provider::testing::readable;

namespace
{

namespace camera = core::camera;

constexpr uint32_t kWidth = 8;
constexpr uint32_t kHeight = 4;
constexpr uint32_t kOffset = 16; // Bytes before the first plane in each slot.
constexpr uint32_t kStride = 32; // Padded rows, wide enough for BGRA8.
// With room for NV12's chroma rows after its luma.
constexpr uint64_t kSlotBytes = kOffset + kStride * (kHeight + kHeight / 2);
constexpr uint32_t kSlots = 4;
constexpr auto kWait = 5s;

class TemporaryDirectory
{
public:
    TemporaryDirectory()
    {
        std::string pattern = (std::filesystem::temp_directory_path() / "pose_camera_XXXXXX").string();
        REQUIRE(::mkdtemp(pattern.data()) != nullptr);
        path_ = pattern;
    }

    ~TemporaryDirectory()
    {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }

    TemporaryDirectory(const TemporaryDirectory&) = delete;
    TemporaryDirectory& operator=(const TemporaryDirectory&) = delete;

    const std::filesystem::path& path() const
    {
        return path_;
    }

    std::string socket_path() const
    {
        return (path_ / "camera.sock").string();
    }

private:
    std::filesystem::path path_;
};

// This user's endpoint directory for one test, as the camera library's own tests make it: XDG_RUNTIME_DIR points at a
// temporary directory, and what the variable held is put back afterwards.
class EndpointDirectory
{
public:
    EndpointDirectory()
    {
        if (const char* previous = std::getenv("XDG_RUNTIME_DIR"))
        {
            previous_ = previous;
        }
        ::setenv("XDG_RUNTIME_DIR", runtime_.path().c_str(), 1);
        camera::prepare_endpoint_directory(camera::default_endpoint_path("test"));
    }

    ~EndpointDirectory()
    {
        if (previous_)
        {
            ::setenv("XDG_RUNTIME_DIR", previous_->c_str(), 1);
        }
        else
        {
            ::unsetenv("XDG_RUNTIME_DIR");
        }
    }

    EndpointDirectory(const EndpointDirectory&) = delete;
    EndpointDirectory& operator=(const EndpointDirectory&) = delete;

private:
    TemporaryDirectory runtime_;
    std::optional<std::string> previous_;
};

// Streams GROUP/cam0 and GROUP/cam1 at 60 Hz, the first plane kOffset bytes into its slot and NV12's chroma after its
// luma, rows padded.
camera::GroupDescription stereo_group(const std::string& id, camera::PixelFormat format = camera::PixelFormat::GRAY8)
{
    camera::GroupDescription group;
    group.id = id;
    group.session_id = 42;
    for (const char* name : { "cam0", "cam1" })
    {
        camera::StreamDescription stream;
        stream.id = id + "/" + name;
        stream.pixel_format = format;
        stream.width = kWidth;
        stream.height = kHeight;
        stream.plane_count = camera::plane_count_of(format);
        stream.planes[0] = { kOffset, kStride };
        stream.planes[1] = { kOffset + kStride * kHeight, kStride };
        stream.slot_bytes = kSlotBytes;
        stream.slot_count = kSlots;
        stream.frame_rate = 60.0;
        group.streams.push_back(stream);
    }
    return group;
}

// Stands in for a camera plugin: one group behind an endpoint on the given path, in host memory, or in CUDA memory on
// the device of a group whose first stream is described there.
struct Plugin
{
    explicit Plugin(const std::string& path, const camera::GroupDescription& description = stereo_group("head"))
        : group(publisher.add_group(description)), endpoint(publisher, path)
    {
        std::vector<int> descriptors{ first.descriptor(), second.descriptor() };
        if (description.streams[0].memory == camera::MemoryKind::CUDA)
        {
            device = description.streams[0].cuda_device;
            for (std::size_t i = 0; i < cuda.size(); ++i)
            {
                descriptors[i] = cuda[i].emplace(device, kSlots, kSlotBytes).descriptor();
            }
        }
        endpoint.set_group_memory(group, descriptors);
        endpoint.start();
    }

    // One frame set: 0xee before each plane, then that stream's byte of `pixels`. The second stream's capture number
    // is `capture`, which moves on by one, and the first's 1000 more. Returns the second's; skipping `capture` ahead
    // drops captures before publication. Device times and image flags are in stream order.
    uint64_t publish(int64_t capture_ns = 0,
                     std::array<int64_t, 2> device_ns = { 0, 0 },
                     std::array<uint32_t, 2> flags = { 0, 0 })
    {
        std::array<camera::ImageInfo, 2> images{};
        const std::array<camera::HostPool*, 2> pools{ &first, &second };
        for (std::size_t i = 0; i < pools.size(); ++i)
        {
            const std::optional<uint32_t> slot = publisher.acquire_slot(group, i);
            REQUIRE(slot.has_value());
            const std::span<std::byte> bytes = pools[i]->slot(*slot);
            std::fill(bytes.begin(), bytes.begin() + kOffset, std::byte{ 0xee });
            std::fill(bytes.begin() + kOffset, bytes.end(), pixels[i]);
            // A group in CUDA memory is written through the host pool's slot.
            if (cuda[i])
            {
                camera::copy_to_cuda(device, cuda[i]->slot(*slot), bytes);
            }
            images[i].slot = *slot;
            images[i].device_frame_id = capture + (i == 0 ? 1000 : 0);
            images[i].device_time_ns = device_ns[i];
            images[i].flags = flags[i];
        }
        publisher.publish(group, images, camera::FrameTimeline{ capture_ns });
        return capture++;
    }

    // Whether the endpoint's thread comes to count this many readers within kWait.
    bool readers_become(std::size_t count) const
    {
        const auto deadline = std::chrono::steady_clock::now() + kWait;
        while (endpoint.reader_count() != count && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::yield();
        }
        return endpoint.reader_count() == count;
    }

    // Whether the publisher comes to have sent this many frame sets to readers within kWait.
    bool events_become(uint64_t count) const
    {
        const auto deadline = std::chrono::steady_clock::now() + kWait;
        while (publisher.stats(group).events_sent != count && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::yield();
        }
        return publisher.stats(group).events_sent == count;
    }

    uint64_t capture = 100; // Far from the frame sets' sequences, which count from 1.
    std::array<std::byte, 2> pixels{ std::byte{ 0x10 }, std::byte{ 0x60 } };
    camera::Publisher publisher;
    camera::GroupId group;
    camera::HostPool first{ kSlots, kSlotBytes, "pose_camera_0" };
    camera::HostPool second{ kSlots, kSlotBytes, "pose_camera_1" };
    camera::CudaDeviceUuid device{};
    std::array<std::optional<camera::CudaPool>, 2> cuda;
    camera::Endpoint endpoint;
};

// Group "head" from the plugin at @p path, its second stream as the left eye: roles never follow stream order.
std::string named_source(const std::string& path)
{
    return "head:left=head/cam1,right=head/cam0,endpoint=" + path;
}

// Waits for the input's descriptor before every poll(). An event that does not make it readable, and a descriptor that
// stays readable without one, fail at kWait.
CameraEvent next_event(ICameraInput& input)
{
    const auto deadline = std::chrono::steady_clock::now() + kWait;
    for (;;)
    {
        const auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
        REQUIRE(left.count() > 0);
        pollfd entry{ input.wait_fd(), POLLIN, 0 };
        REQUIRE(::poll(&entry, 1, static_cast<int>(left.count())) == 1);
        CameraEvent event;
        if (input.poll(event))
        {
            return event;
        }
    }
}

template <typename Event>
Event expect(ICameraInput& input)
{
    CameraEvent event = next_event(input);
    REQUIRE(std::holds_alternative<Event>(event));
    return std::get<Event>(std::move(event));
}

std::string failure(ICameraInput& input)
{
    return expect<InputFailed>(input).reason;
}

// Nothing to take, and nothing wakes the descriptor.
void idle(ICameraInput& input)
{
    CameraEvent event;
    CHECK_FALSE(input.poll(event));
    CHECK_FALSE(readable(input.wait_fd()));
}

// Waits for the descriptor, then expects nothing to take, as after a subscription is handed over before the group's
// first frame set, or after a frame set that is skipped.
void idle_after_wake(ICameraInput& input)
{
    pollfd entry{ input.wait_fd(), POLLIN, 0 };
    REQUIRE(::poll(&entry, 1, static_cast<int>(std::chrono::milliseconds(kWait).count())) == 1);
    idle(input);
}

// The input's first event within @p period, polling it each time its descriptor wakes, or nullopt.
std::optional<CameraEvent> event_within(ICameraInput& input, std::chrono::milliseconds period)
{
    const auto deadline = std::chrono::steady_clock::now() + period;
    for (;;)
    {
        const auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
        pollfd entry{ input.wait_fd(), POLLIN, 0 };
        if (left.count() <= 0 || ::poll(&entry, 1, static_cast<int>(left.count())) != 1)
        {
            return std::nullopt;
        }
        CameraEvent event;
        if (input.poll(event))
        {
            return event;
        }
    }
}

// Takes one connection and closes it unanswered, as a plugin that goes away while it is asked.
void turn_away(camera::MessageListener& listener)
{
    REQUIRE(listener.accept(kWait).has_value());
}

// Answers one request for what is published with @p group alone, unchecked, so @p group may be one a Publisher would
// refuse. It stops listening before it answers, so the asker's next attempt finds no camera plugin however late this
// thread runs.
void list_unchecked(std::optional<camera::MessageListener>& listener, const camera::GroupDescription& group)
{
    std::optional<camera::MessageSocket> socket = listener->accept(kWait);
    REQUIRE(socket.has_value());
    listener.reset();
    std::vector<std::byte> buffer(camera::MAX_MESSAGE_BYTES);
    REQUIRE(socket->receive(buffer, kWait).status == camera::ReceiveStatus::MESSAGE);
    camera::HandshakeResponse response;
    response.groups.push_back({ group, {} });
    camera::MessageEncoder encoder;
    REQUIRE(socket->send(encoder.encode(response)) == camera::SendStatus::SENT);
}

} // namespace

TEST_CASE("parse_camera_source reads a group, its two streams or their defaults, and the plugin, and nothing else",
          "[unit][pose_provider]")
{
    const CameraSource plain = parse_camera_source("head:left=head/a,right=head/b");
    CHECK(plain.group == "head");
    CHECK(plain.left_stream == "head/a");
    CHECK(plain.right_stream == "head/b");
    CHECK(plain.instance.empty());
    CHECK(plain.endpoint.empty());

    const CameraSource reordered = parse_camera_source("head:instance=stereo_1,right=b,left=a");
    CHECK(reordered.left_stream == "a");
    CHECK(reordered.right_stream == "b");
    CHECK(reordered.instance == "stereo_1");
    CHECK(parse_camera_source("head:left=a,right=b,endpoint=/run/cam:1.sock").endpoint == "/run/cam:1.sock");

    const CameraSource defaults = parse_camera_source("head");
    CHECK(defaults.left_stream == "head/left");
    CHECK(defaults.right_stream == "head/right");
    const CameraSource one_default = parse_camera_source("head:instance=stereo_1,right=b");
    CHECK(one_default.left_stream == "head/left");
    CHECK(one_default.right_stream == "b");

    for (const char* text :
         { "", ":left=a,right=b", "head:", "head:left=head/right", "head:left=a,right=a", "head:left=a,right=b,side=c",
           "head:left=a,left=b,right=c", "head:left=,right=b", "head:left=a,right=b,",
           "head:left=a,right=b,instance=x,endpoint=/x.sock", "head:left=a,right=b,instance=a/b" })
    {
        INFO(text);
        CHECK_THROWS_AS(parse_camera_source(text), std::invalid_argument);
    }
    CHECK_THROWS_WITH(parse_camera_source("head:left=head/right"),
                      "camera source 'head:left=head/right' gives the same stream 'head/right' as left and right (right "
                      "by default)");
    CHECK_THROWS_WITH(parse_camera_source("head:left=a,right=a"),
                      "camera source 'head:left=a,right=a' gives the same stream 'a' as left and right");
}

TEST_CASE("The input keeps trying until its camera plugin is there, then describes the configured pair first",
          "[unit][pose_provider]")
{
    TemporaryDirectory directory;
    const std::string path = directory.socket_path();
    std::optional<camera::MessageListener> listener(std::in_place, path);
    listener->listen();
    const std::unique_ptr<ICameraInput> input = make_camera_reader_input(named_source(path));
    // The first answer lists another group only, so that attempt cannot succeed; the plugin starts after it.
    list_unchecked(listener, stereo_group("tail"));
    // The left eye's rate is not known.
    camera::GroupDescription group = stereo_group("head");
    group.streams[1].frame_rate = 0.0;
    Plugin plugin(path, group);
    // The group is described with its first frame set, whose frame follows.
    const uint64_t first = plugin.publish();

    const SourceDescription description = expect<SourceDescription>(*input);
    CHECK(description.backend.empty());
    CHECK(description.device_id.empty());
    CHECK(description.session_id == "42");
    CHECK(description.left.id == "head/cam1");
    CHECK(description.right.id == "head/cam0");
    for (const camera::StreamDescription* stream : { &description.left, &description.right })
    {
        CHECK(stream->width == kWidth);
        CHECK(stream->height == kHeight);
        CHECK(stream->pixel_format == camera::PixelFormat::GRAY8);
        CHECK(stream->shutter == camera::Shutter::UNKNOWN);
        CHECK(stream->capture_moment == camera::CaptureMoment::UNKNOWN);
        CHECK_FALSE(stream->intrinsics.has_value());
        CHECK_FALSE(stream->pose.has_value());
    }
    CHECK(description.left.frame_rate == 0.0);
    CHECK(description.right.frame_rate == 60.0);
    CHECK(expect<StereoFrame>(*input).sequence() == first);
    idle(*input);
}

TEST_CASE("A stream's lens and pose are described as the camera states them", "[unit][pose_provider]")
{
    TemporaryDirectory directory;
    const std::string path = directory.socket_path();
    // The setup, not the input, refuses a lens with no form in the engine.
    const camera::Intrinsics lens =
        GENERATE(camera::Intrinsics{ 4.0, 5.0, 3.5, 1.5, camera::DistortionModel::NONE, {} },
                 camera::Intrinsics{ 4.0, 5.0, 3.5, 1.5, camera::DistortionModel::OPENCV, { 0.01, 0.02, 0.03, 0.04 } },
                 camera::Intrinsics{ 4.0, 5.0, 3.5, 1.5, camera::DistortionModel::FISHEYE, { 0.1, 0.2, 0.3, 0.4 } },
                 camera::Intrinsics{ 4.0, 5.0, 3.5, 1.5, camera::DistortionModel::UNKNOWN, {} });
    camera::GroupDescription group = stereo_group("head");
    group.streams[1].intrinsics = lens;
    group.streams[1].pose = camera::Pose{ { 0.0, 0.0, 0.0 }, { 0.0, 0.0, 0.0, 1.0 } };
    group.streams[0].pose = camera::Pose{ { 0.06, 0.001, -0.002 }, { 0.0, 0.6, 0.0, 0.8 } };
    Plugin plugin(path, group);
    const std::unique_ptr<ICameraInput> input = make_camera_reader_input(named_source(path));
    plugin.publish();

    const SourceDescription description = expect<SourceDescription>(*input);
    REQUIRE(description.left.intrinsics.has_value());
    const camera::Intrinsics& described = *description.left.intrinsics;
    CHECK(described.fx == 4.0);
    CHECK(described.fy == 5.0);
    CHECK(described.cx == 3.5);
    CHECK(described.cy == 1.5);
    CHECK(described.distortion_model == lens.distortion_model);
    CHECK(described.distortion == lens.distortion);
    CHECK_FALSE(description.right.intrinsics.has_value());
    REQUIRE(description.left.pose.has_value());
    CHECK(description.left.pose->orientation == std::array<double, 4>{ 0.0, 0.0, 0.0, 1.0 });
    REQUIRE(description.right.pose.has_value());
    CHECK(description.right.pose->position == std::array<double, 3>{ 0.06, 0.001, -0.002 });
    CHECK(description.right.pose->orientation == std::array<double, 4>{ 0.0, 0.6, 0.0, 0.8 });
    expect<StereoFrame>(*input);
    idle(*input);
}

TEST_CASE("A stream's shutter and capture moment are described as the camera states them", "[unit][pose_provider]")
{
    TemporaryDirectory directory;
    const std::string path = directory.socket_path();
    const auto [shutter, moment] = GENERATE(table<camera::Shutter, camera::CaptureMoment>(
        { { camera::Shutter::GLOBAL, camera::CaptureMoment::EXPOSURE_START },
          { camera::Shutter::ROLLING, camera::CaptureMoment::EXPOSURE_MIDDLE },
          { camera::Shutter::UNKNOWN, camera::CaptureMoment::EXPOSURE_END },
          { camera::Shutter::GLOBAL, camera::CaptureMoment::READOUT_END },
          { camera::Shutter::ROLLING, camera::CaptureMoment::UNKNOWN } }));
    camera::GroupDescription group = stereo_group("head");
    group.streams[1].shutter = shutter;
    group.streams[1].capture_moment = moment;
    Plugin plugin(path, group);
    const std::unique_ptr<ICameraInput> input = make_camera_reader_input(named_source(path));
    plugin.publish();

    const SourceDescription description = expect<SourceDescription>(*input);
    CHECK(description.left.shutter == shutter);
    CHECK(description.left.capture_moment == moment);
    CHECK(description.right.shutter == camera::Shutter::UNKNOWN);
    CHECK(description.right.capture_moment == camera::CaptureMoment::UNKNOWN);
    expect<StereoFrame>(*input);
    idle(*input);
}

TEST_CASE("A group that a named camera plugin does not list yet is waited for, as a camera it opens later",
          "[unit][pose_provider]")
{
    const EndpointDirectory endpoints;
    const std::string path = camera::default_endpoint_path("cams");
    std::optional<camera::MessageListener> listener(std::in_place, path);
    listener->listen();
    const std::unique_ptr<ICameraInput> input =
        make_camera_reader_input("head:left=head/cam1,right=head/cam0,instance=cams");
    // The first answer lists another group only, as a camera plugin does before it opens this group's camera.
    list_unchecked(listener, stereo_group("tail"));
    Plugin plugin(path);
    plugin.publish();

    CHECK(expect<SourceDescription>(*input).left.id == "head/cam1");
    expect<StereoFrame>(*input);
    idle(*input);
}

TEST_CASE("A group that a named camera plugin publishes but the input cannot read fails the input with the reason",
          "[unit][pose_provider]")
{
    TemporaryDirectory directory;
    const std::string path = directory.socket_path();
    std::optional<Plugin> plugin;
    std::unique_ptr<ICameraInput> input;
    std::string reason;

    SECTION("the plugin refuses the subscription")
    {
        camera::GroupDescription small = stereo_group("head");
        for (camera::StreamDescription& stream : small.streams)
        {
            stream.slot_count = 2;
        }
        plugin.emplace(path, small);
        input = make_camera_reader_input(named_source(path));
        reason =
            "camera group 'head': subscription does not fit the pool of camera group 'head': it needs 3 slots (1 "
            "ring history, 1 for reader windows, 1 for the backend) and the pool has 2";
    }
    SECTION("a stream is missing")
    {
        plugin.emplace(path);
        input = make_camera_reader_input("head:endpoint=" + path);
        reason = "camera group 'head' has no stream 'head/left'; its streams are 'head/cam0', 'head/cam1'";
    }
    SECTION("a stream's format has no exact form")
    {
        plugin.emplace(path, stereo_group("head", camera::PixelFormat::NV12));
        input = make_camera_reader_input(named_source(path));
        reason = "camera group 'head' has stream 'head/cam1' in NV12, which has no exact form here";
    }

    CHECK(failure(*input) == reason);
    idle(*input);
}

TEST_CASE("A frame has its left image's capture number and its times, and a frame set without a capture time is lost",
          "[unit][pose_provider]")
{
    // With the bytes of a row's pixels.
    const auto [format, frame_format, row_bytes] = GENERATE(table<camera::PixelFormat, PixelFormat, uint32_t>(
        { { camera::PixelFormat::GRAY8, PixelFormat::Gray8, kWidth },
          { camera::PixelFormat::RGBA8, PixelFormat::RGBA8, 4 * kWidth },
          { camera::PixelFormat::BGRA8, PixelFormat::BGRA8, 4 * kWidth } }));
    TemporaryDirectory directory;
    Plugin plugin(directory.socket_path(), stereo_group("head", format));
    const std::unique_ptr<ICameraInput> input = make_camera_reader_input(named_source(directory.socket_path()));

    // Device times in stream order; the left eye is the second stream.
    const uint64_t first = plugin.publish(0, { 7, camera::TIME_UNKNOWN });
    expect<SourceDescription>(*input);
    {
        const StereoFrame frame = expect<StereoFrame>(*input);
        CHECK(frame.sequence() == first);
        for (const StreamImage* image : { &frame.left(), &frame.right() })
        {
            CHECK(image->layout.width == kWidth);
            CHECK(image->layout.height == kHeight);
            CHECK(image->layout.format == frame_format);
            CHECK(image->layout.stride_bytes == kStride);
            CHECK(image->size_bytes == kStride * (kHeight - 1) + row_bytes);
            CHECK(image->data[-1] == std::byte{ 0xee });
            CHECK(image->local_common_clock_ns == 0);
        }
        CHECK(frame.left().data[0] == std::byte{ 0x60 });
        CHECK(frame.right().data[0] == std::byte{ 0x10 });
        CHECK_FALSE(frame.left().raw_device_clock_ns.has_value());
        CHECK(frame.right().raw_device_clock_ns == 7);
    }
    idle(*input);

    // Skipped, and counted as lost before the next frame.
    plugin.publish(camera::TIME_UNKNOWN, { 3, 4 });
    idle_after_wake(*input);
    plugin.publish(9, { 5, 6 });
    const FrameLoss loss = expect<FrameLoss>(*input);
    CHECK(loss.first_sequence == first + 1);
    CHECK(loss.count == 1);
    const StereoFrame frame = expect<StereoFrame>(*input);
    CHECK(frame.sequence() == first + 2);
    CHECK(frame.left().local_common_clock_ns == 9);
    CHECK(frame.right().local_common_clock_ns == 9);
    CHECK(frame.left().raw_device_clock_ns == 6);
    CHECK(frame.right().raw_device_clock_ns == 5);
}

TEST_CASE("A frame set with an image that its camera SDK flags as suspect is lost, whichever eye's image it is",
          "[unit][pose_provider]")
{
    // In stream order: the right eye's image, then the left eye's.
    const std::size_t flagged = GENERATE(std::size_t{ 0 }, std::size_t{ 1 });
    CAPTURE(flagged);
    std::array<uint32_t, 2> flags{};
    flags[flagged] = camera::IMAGE_FLAG_SDK_WARNING;
    TemporaryDirectory directory;
    Plugin plugin(directory.socket_path());
    const std::unique_ptr<ICameraInput> input = make_camera_reader_input(named_source(directory.socket_path()));

    const uint64_t first = plugin.publish(1);
    expect<SourceDescription>(*input);
    CHECK(expect<StereoFrame>(*input).sequence() == first);
    idle(*input);

    // Skipped, and counted as lost before the next frame.
    plugin.publish(2, { 0, 0 }, flags);
    idle_after_wake(*input);
    const uint64_t last = plugin.publish(3);
    const FrameLoss loss = expect<FrameLoss>(*input);
    CHECK(loss.first_sequence == first + 1);
    CHECK(loss.count == 1);
    CHECK(expect<StereoFrame>(*input).sequence() == last);
}

TEST_CASE("While a frame is held no more arrive, and a gap in capture numbers is a FrameLoss before the next frame",
          "[unit][pose_provider]")
{
    TemporaryDirectory directory;
    Plugin plugin(directory.socket_path());
    // A running camera: the input starts with the newest frame set, and nothing before it is a loss.
    plugin.publish();
    const uint64_t first = plugin.publish();
    const std::unique_ptr<ICameraInput> input = make_camera_reader_input(named_source(directory.socket_path()));
    expect<SourceDescription>(*input);

    std::optional<StereoFrame> held(expect<StereoFrame>(*input));
    CHECK(held->sequence() == first);
    // Both before the release, so the plugin keeps only the newest for this input; two captures between them are
    // dropped before publication. One gap counts all three.
    plugin.publish();
    plugin.capture += 2;
    const uint64_t last = plugin.publish();
    idle(*input);

    held.reset();
    CHECK(readable(input->wait_fd()));
    const FrameLoss loss = expect<FrameLoss>(*input);
    CHECK(loss.first_sequence == first + 1);
    CHECK(loss.count == 3);
    CHECK(expect<StereoFrame>(*input).sequence() == last);

    // A capture dropped before publication alone, while the frame sets' sequences stay consecutive.
    ++plugin.capture;
    const uint64_t next = plugin.publish();
    const FrameLoss dropped = expect<FrameLoss>(*input);
    CHECK(dropped.first_sequence == last + 1);
    CHECK(dropped.count == 1);
    CHECK(expect<StereoFrame>(*input).sequence() == next);

    // A repeated or a smaller number is no loss; 0 is a number like any other.
    for (const uint64_t capture : { next, uint64_t{ 0 } })
    {
        plugin.capture = capture;
        plugin.publish();
        CHECK(expect<StereoFrame>(*input).sequence() == capture);
    }
    plugin.capture = 2;
    plugin.publish();
    CHECK(expect<FrameLoss>(*input).first_sequence == 1);
    CHECK(expect<StereoFrame>(*input).sequence() == 2);
}

TEST_CASE("Images on a GPU are copied to host memory, and their frame set goes back before the frame is released",
          "[gpu][pose_provider]")
{
    if (!camera::cuda_unavailable().empty())
    {
        SKIP(camera::cuda_unavailable());
    }
    const auto [format, frame_format, row_bytes] = GENERATE(table<camera::PixelFormat, PixelFormat, uint32_t>(
        { { camera::PixelFormat::GRAY8, PixelFormat::Gray8, kWidth },
          { camera::PixelFormat::BGRA8, PixelFormat::BGRA8, 4 * kWidth } }));
    camera::GroupDescription group = stereo_group("head", format);
    for (camera::StreamDescription& stream : group.streams)
    {
        stream.memory = camera::MemoryKind::CUDA;
        stream.cuda_device = camera::cuda_device_uuid(0);
    }
    TemporaryDirectory directory;
    Plugin plugin(directory.socket_path(), group);
    std::unique_ptr<ICameraInput> input = make_camera_reader_input(named_source(directory.socket_path()));

    // Device times in stream order; the left eye is the second stream.
    const uint64_t first = plugin.publish(5, { 7, 8 });
    CHECK(expect<SourceDescription>(*input).left.memory == camera::MemoryKind::CUDA);
    std::optional<StereoFrame> held(expect<StereoFrame>(*input));
    CHECK(held->sequence() == first);
    for (const StreamImage* image : { &held->left(), &held->right() })
    {
        CHECK(image->layout == ImageLayout{ kWidth, kHeight, frame_format, kStride });
        CHECK(image->size_bytes == kStride * (kHeight - 1) + row_bytes);
        CHECK(image->local_common_clock_ns == 5);
    }
    // From the plane's first byte to its last row's pixels.
    CHECK(held->left().data[0] == std::byte{ 0x60 });
    CHECK(held->left().data[held->left().size_bytes - 1] == std::byte{ 0x60 });
    CHECK(held->right().data[0] == std::byte{ 0x10 });
    CHECK(held->left().raw_device_clock_ns == 8);
    CHECK(held->right().raw_device_clock_ns == 7);

    // With the frame set back, the camera plugin sends the next one, with other pixels, while the frame is held; the
    // input takes it only after the frame's release, and the held frame's copies stay as they were.
    plugin.pixels = { std::byte{ 0x11 }, std::byte{ 0x61 } };
    const uint64_t next = plugin.publish(6);
    CHECK(plugin.events_become(2));
    idle(*input);
    CHECK(held->left().data[0] == std::byte{ 0x60 });
    CHECK(held->right().data[0] == std::byte{ 0x10 });
    held.reset();
    CHECK(expect<StereoFrame>(*input).sequence() == next);

    // A frame outlives its input, copies and all.
    plugin.publish(7);
    held.emplace(expect<StereoFrame>(*input));
    input.reset();
    CHECK(held->left().data[0] == std::byte{ 0x61 });
    CHECK(held->right().data[0] == std::byte{ 0x11 });
}

TEST_CASE("A camera restart fails the input before any frame after it", "[unit][pose_provider]")
{
    TemporaryDirectory directory;
    Plugin plugin(directory.socket_path());
    const std::unique_ptr<ICameraInput> input = make_camera_reader_input(named_source(directory.socket_path()));

    // A restart before the first frame is the camera the input starts with.
    plugin.publisher.restart_group(plugin.group);
    plugin.publish();
    expect<SourceDescription>(*input);
    expect<StereoFrame>(*input);

    plugin.publisher.restart_group(plugin.group);
    plugin.publish();
    CHECK(failure(*input) == "camera group 'head' restarted: generation 1, then 2");
    idle(*input);
    CHECK(plugin.readers_become(0));
}

TEST_CASE("A camera plugin that goes away fails the input, also while a frame is held", "[unit][pose_provider]")
{
    TemporaryDirectory directory;
    std::optional<Plugin> plugin(std::in_place, directory.socket_path());
    const std::unique_ptr<ICameraInput> input = make_camera_reader_input(named_source(directory.socket_path()));
    const std::string closed = "camera group 'head': the camera plugin closed the connection";

    SECTION("before the first frame set")
    {
        // Subscribed, with no description yet.
        idle_after_wake(*input);
        plugin.reset();
        CHECK(failure(*input) == closed);
    }
    SECTION("with a frame held")
    {
        plugin->publish();
        expect<SourceDescription>(*input);
        std::optional<StereoFrame> held(expect<StereoFrame>(*input));
        plugin.reset();
        // The hang-up does not wake a consumer that holds the window, and the frame's memory stays.
        idle(*input);
        CHECK(held->left().data[0] == std::byte{ 0x60 });
        held.reset();
        CHECK(failure(*input) == closed);
    }
    idle(*input);
}

TEST_CASE("detach() ends the input with a requested InputEnded, and a frame outlives its input", "[unit][pose_provider]")
{
    TemporaryDirectory directory;
    const std::string path = directory.socket_path();
    std::unique_ptr<ICameraInput> input;

    SECTION("before the camera plugin is there")
    {
        input = make_camera_reader_input(named_source(path));
        input->detach();
        CHECK(readable(input->wait_fd()));
        CHECK(expect<InputEnded>(*input).requested);
        idle(*input);
    }
    SECTION("after the subscription is handed over, before it is taken")
    {
        Plugin plugin(path);
        input = make_camera_reader_input(named_source(path));
        // Only the hand-over makes the descriptor readable before the first poll().
        pollfd entry{ input->wait_fd(), POLLIN, 0 };
        REQUIRE(::poll(&entry, 1, static_cast<int>(std::chrono::milliseconds(kWait).count())) == 1);
        input->detach();
        CHECK(expect<InputEnded>(*input).requested);
        idle(*input);
        CHECK(plugin.readers_become(0));
    }
    SECTION("after the subscription is taken, before the first frame set")
    {
        Plugin plugin(path);
        input = make_camera_reader_input(named_source(path));
        idle_after_wake(*input);
        input->detach();
        CHECK(expect<InputEnded>(*input).requested);
        idle(*input);
        CHECK(plugin.readers_become(0));
    }
    SECTION("with a frame behind its loss report")
    {
        Plugin plugin(path);
        input = make_camera_reader_input(named_source(path));
        plugin.publish();
        expect<SourceDescription>(*input);
        std::optional<StereoFrame> held(expect<StereoFrame>(*input));
        plugin.publish();
        const uint64_t last = plugin.publish();
        held.reset();
        expect<FrameLoss>(*input);
        input->detach();
        // Held, so that its release cannot be what wakes the descriptor for the end.
        const StereoFrame pending = expect<StereoFrame>(*input);
        CHECK(pending.sequence() == last);
        CHECK(expect<InputEnded>(*input).requested);
        idle(*input);
    }
    SECTION("with a frame held")
    {
        Plugin plugin(path);
        input = make_camera_reader_input(named_source(path));
        plugin.publish();
        expect<SourceDescription>(*input);
        const StereoFrame held = expect<StereoFrame>(*input);
        input->detach();
        input->detach();
        CHECK(expect<InputEnded>(*input).requested);
        idle(*input);
        input.reset();
        CHECK(held.left().data[0] == std::byte{ 0x60 });
        CHECK(held.right().data[0] == std::byte{ 0x10 });
    }
}

TEST_CASE("A source that sends no frame set for its stall limit fails the input, and its descriptor wakes for it",
          "[unit][pose_provider]")
{
    TemporaryDirectory directory;
    Plugin plugin(directory.socket_path());
    const std::unique_ptr<ICameraInput> input = make_camera_reader_input(named_source(directory.socket_path()));
    std::chrono::steady_clock::time_point quiet_from;
    // Ten periods at 60 Hz are under the floor of one second, which therefore applies.
    std::string reason = "camera group 'head' sent no frame set for 1000 ms";

    SECTION("after a frame set")
    {
        plugin.publish();
        expect<SourceDescription>(*input);
        expect<StereoFrame>(*input);
        quiet_from = std::chrono::steady_clock::now();
    }
    SECTION("not before the first frame set")
    {
        // Subscribed: nothing fails the input for longer than the stall limit, until the group's first frame set.
        idle_after_wake(*input);
        pollfd entry{ input->wait_fd(), POLLIN, 0 };
        CHECK(::poll(&entry, 1, 1'200) == 0);
        plugin.publish();
        expect<SourceDescription>(*input);
        expect<StereoFrame>(*input);
        quiet_from = std::chrono::steady_clock::now();
    }
    SECTION("from a first frame set without a capture time")
    {
        quiet_from = std::chrono::steady_clock::now();
        plugin.publish(camera::TIME_UNKNOWN);
        expect<SourceDescription>(*input);
        reason = "camera group 'head' sent no usable frame set for 1000 ms: its frame sets have no capture time";
    }

    CHECK(failure(*input) == reason);
    CHECK(std::chrono::steady_clock::now() - quiet_from >= 1s);
    idle(*input);
}

TEST_CASE("Frame sets that the input skips do not hold off its stall limit, and its failure says why",
          "[unit][pose_provider]")
{
    // Without a capture time, with both images flagged as suspect by the camera SDK, or the two in turn.
    const auto [first_ns, first_flag, second_ns, second_flag, cause] =
        GENERATE(table<int64_t, uint32_t, int64_t, uint32_t, std::string>(
            { { camera::TIME_UNKNOWN, 0, camera::TIME_UNKNOWN, 0, ": its frame sets have no capture time" },
              { 0, static_cast<uint32_t>(camera::IMAGE_FLAG_SDK_WARNING), 0,
                static_cast<uint32_t>(camera::IMAGE_FLAG_SDK_WARNING), ": the camera SDK flags its frame sets as suspect" },
              { camera::TIME_UNKNOWN, 0, 0, static_cast<uint32_t>(camera::IMAGE_FLAG_SDK_WARNING),
                ": its frame sets have no capture time, or the camera SDK flags them as suspect" } }));
    TemporaryDirectory directory;
    Plugin plugin(directory.socket_path());
    const std::unique_ptr<ICameraInput> input = make_camera_reader_input(named_source(directory.socket_path()));
    plugin.publish();
    expect<SourceDescription>(*input);
    expect<StereoFrame>(*input);
    const auto quiet_from = std::chrono::steady_clock::now();

    // One every 100 ms until the input has an event, which would not come if each restarted the stall limit.
    std::optional<CameraEvent> event;
    for (bool first = true; !event && std::chrono::steady_clock::now() - quiet_from < kWait; first = !first)
    {
        const uint32_t flag = first ? first_flag : second_flag;
        plugin.publish(first ? first_ns : second_ns, { 0, 0 }, { flag, flag });
        event = event_within(*input, 100ms);
    }
    REQUIRE(event.has_value());
    REQUIRE(std::holds_alternative<InputFailed>(*event));
    CHECK(std::get<InputFailed>(*event).reason == "camera group 'head' sent no usable frame set for 1000 ms" + cause);
    CHECK(std::chrono::steady_clock::now() - quiet_from >= 1s);
}

TEST_CASE("Looking through this user's camera plugins, the input waits for its group and fails if two publish it",
          "[unit][pose_provider]")
{
    const EndpointDirectory endpoints;
    Plugin tail(camera::default_endpoint_path("tail"), stereo_group("tail"));
    const std::string source = "head:left=head/cam1,right=head/cam0";

    SECTION("a group that no camera plugin publishes is waited for")
    {
        std::optional<camera::MessageListener> listener(std::in_place, camera::default_endpoint_path("away"));
        listener->listen();
        const std::unique_ptr<ICameraInput> input = make_camera_reader_input(source);
        // The first look read the directory before it asked this listener, so it cannot see the plugin started next.
        turn_away(*listener);
        listener.reset();
        Plugin head(camera::default_endpoint_path("head"));
        head.publish();
        CHECK(expect<SourceDescription>(*input).left.id == "head/cam1");
    }
    SECTION("a group two camera plugins publish fails the input")
    {
        Plugin first(camera::default_endpoint_path("first"));
        Plugin second(camera::default_endpoint_path("second"));
        const std::unique_ptr<ICameraInput> input = make_camera_reader_input(source);
        CHECK_THAT(failure(*input), ContainsSubstring("camera group 'head' is published by more than one camera plugin"));
    }
}
