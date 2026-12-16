// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <camera/camera_host.hpp>
#include <camera/camera_reader.hpp>
#include <camera/cuda_pool.hpp>
#include <camera/message_socket.hpp>
#include <camera/options.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace core::camera;
using namespace std::chrono_literals;
using Catch::Matchers::ContainsSubstring;

namespace
{

constexpr std::uint32_t WIDTH = 64;
constexpr std::uint32_t HEIGHT = 48;

class TemporaryDirectory
{
public:
    TemporaryDirectory()
    {
        std::string pattern = (std::filesystem::temp_directory_path() / "camera_host_XXXXXX").string();
        REQUIRE(::mkdtemp(pattern.data()) != nullptr);
        m_path = pattern;
    }

    ~TemporaryDirectory()
    {
        std::error_code ignored;
        std::filesystem::remove_all(m_path, ignored);
    }

    std::string socket_path() const
    {
        return (m_path / "cameras.sock").string();
    }

private:
    std::filesystem::path m_path;
};

// A camera that publishes when the test says so. `control` outlives the source, which the
// host owns.
struct ManualControl
{
    FrameOutput* output = nullptr; // set while the camera runs
    std::size_t streams = 0;
    std::optional<CudaDeviceUuid> cuda_device; // set for a camera whose frames are in CUDA memory
    bool dmabuf = false; // set for a camera that describes its frames in dmabuf memory
    std::optional<ImuDescription> imu; // set for a camera with an inertial sensor
    std::optional<Intrinsics> intrinsics; // of every stream, when set
    std::optional<Pose> pose; // of every stream, when set

    // The camera's inertial sensor makes the samples `begin` up to `end`, each of which says
    // which one it is in its device time.
    void measure(std::uint64_t begin, std::uint64_t end)
    {
        for (std::uint64_t number = begin; number < end; ++number)
        {
            ImuSample sample;
            sample.device_time_ns = static_cast<std::int64_t>(number);
            output->add_imu({ &sample, 1 });
        }
    }
    bool lost = false; // the test pulls the camera out

    // Publishes one frame set whose every pixel is `value`. False when it had to be dropped.
    bool publish(std::uint8_t value)
    {
        std::vector<ImageInfo> images(streams);
        for (std::size_t stream = 0; stream < streams; ++stream)
        {
            const std::optional<WritableImage> image = output->acquire(stream);
            if (!image)
            {
                for (std::size_t taken = 0; taken < stream; ++taken)
                {
                    output->abandon(taken, images[taken].slot);
                }
                return false;
            }
            if (cuda_device)
            {
                const std::vector<std::byte> pixels(WIDTH * HEIGHT, std::byte{ value });
                copy_to_cuda(*cuda_device, image->cuda, pixels); // done when it returns
            }
            else
            {
                std::fill(image->data.begin(), image->data.end(), std::byte{ value });
            }
            images[stream].slot = image->slot;
        }
        output->publish(images, {});
        return true;
    }
};

class ManualSource final : public CameraSource
{
public:
    ManualSource(std::string id, std::size_t streams, ManualControl& control, std::uint32_t slot_count = 0)
        : m_id(std::move(id)), m_slot_count(slot_count), m_control(control)
    {
        m_control.streams = streams;
    }

    GroupDescription describe() const override
    {
        GroupDescription group;
        group.id = m_id;
        for (std::size_t i = 0; i < m_control.streams; ++i)
        {
            StreamDescription stream;
            stream.id = m_id + "/" + std::to_string(i);
            stream.pixel_format = PixelFormat::GRAY8;
            stream.width = WIDTH;
            stream.height = HEIGHT;
            stream.plane_count = 1;
            stream.planes[0].stride_bytes = WIDTH;
            stream.slot_bytes = WIDTH * HEIGHT;
            stream.slot_count = m_slot_count;
            stream.frame_rate = 30.0;
            if (m_control.cuda_device)
            {
                stream.memory = MemoryKind::CUDA;
                stream.cuda_device = *m_control.cuda_device;
            }
            if (m_control.dmabuf)
            {
                stream.memory = MemoryKind::DMABUF;
            }
            stream.intrinsics = m_control.intrinsics;
            stream.pose = m_control.pose;
            group.streams.push_back(stream);
        }
        group.imu = m_control.imu;
        return group;
    }

    void start(FrameOutput& output) override
    {
        m_control.output = &output;
    }

    void stop() override
    {
        m_control.output = nullptr;
    }

    bool lost() const override
    {
        return m_control.lost;
    }

private:
    std::string m_id;
    std::uint32_t m_slot_count;
    ManualControl& m_control;
};

// A camera whose SDK is given its buffers up front, fills the one it chooses and stops capturing
// when it runs out. `control` plays the SDK and outlives the source, which the host owns.
struct SdkControl
{
    static constexpr std::uint32_t BUFFERS = 6;
    static constexpr std::uint32_t RESERVE = 3; // buffers the SDK needs in hand to keep capturing

    FrameOutput* output = nullptr; // set while the camera runs
    std::mutex mutex; // a buffer comes back on whichever thread let go of it
    std::deque<std::uint32_t> with_sdk; // the buffers the SDK has to fill
    std::vector<std::span<std::byte>> buffers; // the memory it was given, by slot

    std::size_t in_hand()
    {
        const std::lock_guard<std::mutex> lock(mutex);
        return with_sdk.size();
    }

    // The SDK fills the next of its buffers with `value` and the camera publishes it.
    void capture(std::uint8_t value)
    {
        std::uint32_t slot = 0;
        {
            const std::lock_guard<std::mutex> lock(mutex);
            slot = with_sdk.front();
            with_sdk.pop_front();
        }
        std::fill(buffers[slot].begin(), buffers[slot].end(), std::byte{ value });
        output->claim(0, slot);
        ImageInfo image;
        image.slot = slot;
        output->publish({ &image, 1 }, {});
    }
};

class SdkSource final : public CameraSource
{
public:
    explicit SdkSource(SdkControl& control) : m_control(control)
    {
    }

    GroupDescription describe() const override
    {
        StreamDescription stream;
        stream.id = "sdk/0";
        stream.pixel_format = PixelFormat::GRAY8;
        stream.width = WIDTH;
        stream.height = HEIGHT;
        stream.plane_count = 1;
        stream.planes[0].stride_bytes = WIDTH;
        stream.slot_bytes = WIDTH * HEIGHT;
        stream.slot_count = SdkControl::BUFFERS;
        stream.frame_rate = 30.0;
        return { .id = "sdk", .streams = { stream } };
    }

    std::uint32_t backend_reserve() const override
    {
        return SdkControl::RESERVE;
    }

    void start(FrameOutput& output) override
    {
        m_control.output = &output;
        {
            // An SDK that starts again has none of the buffers it had before.
            const std::lock_guard<std::mutex> lock(m_control.mutex);
            m_control.with_sdk.clear();
            m_control.buffers.clear();
        }
        for (std::uint32_t slot = 0; slot < output.slot_count(0); ++slot)
        {
            m_control.buffers.push_back(output.slot_memory(0, slot));
        }
        // The SDK is given each slot of the pool as one of its buffers: every one to begin
        // with, and again whenever nobody else has it.
        output.on_slot_free(
            [this](std::size_t, std::uint32_t slot)
            {
                const std::lock_guard<std::mutex> lock(m_control.mutex);
                m_control.with_sdk.push_back(slot);
            });
    }

    void stop() override
    {
        m_control.output = nullptr;
    }

private:
    SdkControl& m_control;
};

bool wait_until(const std::function<bool()>& condition)
{
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (!condition())
    {
        if (std::chrono::steady_clock::now() > deadline)
        {
            return false;
        }
        std::this_thread::sleep_for(1ms);
    }
    return true;
}

bool all_pixels_are(const FrameSet& frames, std::uint8_t value)
{
    const auto pixels = frames.image(0).data;
    return std::all_of(pixels.begin(), pixels.end(), [value](std::byte pixel) { return pixel == std::byte{ value }; });
}

// The same of an image in CUDA memory, which is copied to the host to be looked at.
bool all_cuda_pixels_are(const ImageView& image, std::uint8_t value)
{
    std::vector<std::byte> pixels(image.stream->slot_bytes);
    copy_from_cuda(image.stream->cuda_device, pixels, image.cuda_plane(0)); // the slot's start
    return std::all_of(pixels.begin(), pixels.end(), [value](std::byte pixel) { return pixel == std::byte{ value }; });
}

} // namespace

TEST_CASE("a camera argument names an id and options, and the camera is the plugin's backend's", "[unit][camera]")
{
    const CameraConfig bare = parse_camera_argument("head", "synthetic");
    REQUIRE(bare.id == "head");
    REQUIRE(bare.backend == "synthetic");
    REQUIRE(bare.options.empty());

    const CameraConfig full = parse_camera_argument("wrist:width=640,height=480,format=gray8", "rig");
    REQUIRE(full.id == "wrist");
    REQUIRE(full.backend == "rig");
    REQUIRE(full.options.size() == 3);
    REQUIRE(full.options.at("width") == "640");
    REQUIRE(full.options.at("format") == "gray8");

    // A calibration file is the camera's, and not an option for the backend to read.
    const CameraConfig calibrated = parse_camera_argument("head:width=640,calibration=/etc/cameras/head.yaml", "rig");
    REQUIRE(calibrated.calibration == "/etc/cameras/head.yaml");
    REQUIRE(calibrated.options.size() == 1);
    REQUIRE(full.calibration.empty());

    // What follows the id is options, each KEY=VALUE. Options with no id before them are not a
    // camera of that name.
    for (const char* malformed : { "", ":width=640", "width=640", "width=640,height=480", "head:synthetic", "head:width",
                                   "head:=3", "head:width=1,width=2", "head:calibration=a.yaml,calibration=b.yaml",
                                   "head:calibration=", "head:calibration=,calibration=b.yaml" })
    {
        REQUIRE_THROWS_WITH(parse_camera_argument(malformed, "synthetic"), ContainsSubstring("ID[:KEY=VALUE"));
    }
}

TEST_CASE("options a backend does not read are refused", "[unit][camera]")
{
    const CameraConfig config = parse_camera_argument("head:width=640,serial=1234,widht=7", "rig");
    OptionReader options(config);
    REQUIRE(options.number("width", 1280, 16, 8192) == 640);
    REQUIRE(options.number("height", 720, 16, 8192) == 720); // not set: the fallback
    REQUIRE(options.text("serial", "") == "1234");
    REQUIRE(options.text("mode", "hd720") == "hd720");
    REQUIRE_THROWS_WITH(options.finish(), ContainsSubstring("camera 'head' (rig backend): there is no option 'widht'"));

    REQUIRE_THROWS_WITH(options.number("serial", 0, 0, 100), ContainsSubstring("whole number from 0 to 100"));
    const CameraConfig words = parse_camera_argument("head:width=wide,height=-3,fps=60.5", "rig");
    OptionReader strict(words);
    REQUIRE_THROWS_AS(strict.number("width", 1, 0, 100), std::invalid_argument);
    REQUIRE_THROWS_AS(strict.number("height", 1, 0, 100), std::invalid_argument);
    REQUIRE_THROWS_AS(strict.number("fps", 1, 0, 100), std::invalid_argument);
}

TEST_CASE("a host gives each camera its pools and serves them all on one endpoint", "[unit][camera]")
{
    TemporaryDirectory directory;
    ManualControl head;
    ManualControl wrist;
    CameraHost host(directory.socket_path());
    host.add_camera(std::make_unique<ManualSource>("head", 2, head));
    host.add_camera(std::make_unique<ManualSource>("wrist", 1, wrist, 4), 16); // the camera's own count wins
    REQUIRE(host.camera_count() == 2);

    ManualControl unused;
    REQUIRE_THROWS_AS(host.add_camera(std::make_unique<ManualSource>("head", 1, unused)), std::invalid_argument);
    REQUIRE_THROWS_AS(host.add_camera(std::make_unique<ManualSource>("empty", 0, unused)), std::invalid_argument);

    host.start();
    REQUIRE(head.output != nullptr);

    const std::vector<GroupListing> groups = CameraReader::list({ .endpoint = directory.socket_path() });
    REQUIRE(groups.size() == 2);
    REQUIRE(groups[0].group.id == "head");
    REQUIRE(groups[0].group.streams[0].slot_count == DEFAULT_SLOT_COUNT);
    REQUIRE(groups[1].group.id == "wrist");
    REQUIRE(groups[1].group.streams[0].slot_count == 4);

    CameraReader head_reader = CameraReader::open("head", {}, { .endpoint = directory.socket_path() });
    CameraReader wrist_reader = CameraReader::open("wrist", {}, { .endpoint = directory.socket_path() });
    REQUIRE(host.reader_count() == 2);

    REQUIRE(head.publish(0x21));
    REQUIRE(wrist.publish(0x42));
    const std::optional<FrameSet> pair = head_reader.next(2s);
    REQUIRE(pair.has_value());
    REQUIRE(pair->image_count() == 2);
    REQUIRE(pair->image(0).data.front() == std::byte{ 0x21 });
    REQUIRE(pair->image(1).data.back() == std::byte{ 0x21 });
    const std::optional<FrameSet> single = wrist_reader.next(2s);
    REQUIRE(single.has_value());
    REQUIRE(single->image(0).data.front() == std::byte{ 0x42 });
    REQUIRE(host.publisher().stats(0).published == 1);

    host.stop();
    REQUIRE(head.output == nullptr);
    REQUIRE(host.reader_count() == 0);
}

TEST_CASE("a camera with more descriptors than a reader is sent is refused, and leaves nothing behind", "[unit][camera]")
{
    TemporaryDirectory directory;
    CameraHost host(directory.socket_path());
    // A stream in dmabuf memory has a descriptor for each of its slots.
    ManualControl many;
    many.dmabuf = true;
    REQUIRE(3 * 24 > MAX_DESCRIPTORS_PER_MESSAGE);
    REQUIRE_THROWS_WITH(host.add_camera(std::make_unique<ManualSource>("head", 3, many, 24)),
                        ContainsSubstring("give its streams fewer slots"));
    REQUIRE(host.camera_count() == 0);

    // The id is free: a camera that is described with fewer slots is added under it.
    ManualControl head;
    host.add_camera(std::make_unique<ManualSource>("head", 1, head), 4);
    REQUIRE(host.camera_count() == 1);
}

TEST_CASE("a host whose camera cannot start is left stopped, and can be started again", "[unit][camera]")
{
    // A camera that fails to start the first time, as one does whose device is not ready yet.
    class FailingOnce final : public CameraSource
    {
    public:
        explicit FailingOnce(ManualControl& control) : m_inner("wrist", 1, control)
        {
        }

        GroupDescription describe() const override
        {
            return m_inner.describe();
        }

        void start(FrameOutput& output) override
        {
            if (!m_failed)
            {
                m_failed = true;
                throw std::runtime_error("the camera is not ready");
            }
            m_inner.start(output);
        }

        void stop() override
        {
            m_inner.stop();
        }

    private:
        ManualSource m_inner;
        bool m_failed = false;
    };

    TemporaryDirectory directory;
    ManualControl head;
    ManualControl wrist;
    CameraHost host(directory.socket_path());
    host.add_camera(std::make_unique<ManualSource>("head", 1, head));
    host.add_camera(std::make_unique<FailingOnce>(wrist));

    // The first camera had started when the second failed. It is stopped again, and no reader
    // is served by a host that is only half there.
    REQUIRE_THROWS_WITH(host.start(), ContainsSubstring("the camera is not ready"));
    REQUIRE(head.output == nullptr);
    REQUIRE(wrist.output == nullptr);
    REQUIRE_THROWS_AS(CameraReader::list({ .endpoint = directory.socket_path() }), CameraReaderError);

    // Started again, everything runs.
    host.start();
    REQUIRE(head.output != nullptr);
    REQUIRE(wrist.output != nullptr);
    REQUIRE(CameraReader::list({ .endpoint = directory.socket_path() }).size() == 2);
    CameraReader reader = CameraReader::open("wrist", {}, { .endpoint = directory.socket_path() });
    REQUIRE(wrist.publish(7));
    REQUIRE(reader.next(2s)->image(0).data.front() == std::byte{ 7 });
}

TEST_CASE("a camera drops a frame set when its pool is full, and never overwrites a held one", "[unit][camera]")
{
    TemporaryDirectory directory;
    ManualControl camera;
    CameraHost host(directory.socket_path());
    host.add_camera(std::make_unique<ManualSource>("head", 2, camera), 3);
    host.start();

    // A window of one in a pool of three: the newest, the reader's, and one to write ahead.
    CameraReader reader = CameraReader::open("head", {}, { .endpoint = directory.socket_path() });
    REQUIRE(camera.publish(1));
    const std::optional<FrameSet> held = reader.next(2s);
    REQUIRE(held.has_value());
    for (std::uint8_t value = 2; value < 20; ++value)
    {
        REQUIRE(camera.publish(value)); // the ring lets go of the frame set before, so there is room
    }
    REQUIRE(held->image(0).data.front() == std::byte{ 1 });
    REQUIRE(host.publisher().stats(0).no_free_slot == 0);

    // A backend that takes a slot and neither publishes nor abandons it is what fills a pool.
    const std::optional<WritableImage> forgotten = camera.output->acquire(0);
    REQUIRE(forgotten.has_value());
    REQUIRE_FALSE(camera.publish(99)); // stream 0 has no free slot left; the frame set is dropped
    REQUIRE(host.publisher().stats(0).no_free_slot == 1);
    REQUIRE(held->image(0).data.front() == std::byte{ 1 });

    camera.output->abandon(0, forgotten->slot);
    REQUIRE(camera.publish(100));
}

TEST_CASE("a camera whose SDK owns the buffers is never left short of them", "[unit][camera]")
{
    TemporaryDirectory directory;
    SdkControl sdk;
    CameraHost host(directory.socket_path());
    host.add_camera(std::make_unique<SdkSource>(sdk));
    host.start();
    REQUIRE(sdk.in_hand() == SdkControl::BUFFERS);
    REQUIRE_THROWS_AS(sdk.output->acquire(0), std::logic_error); // this camera names its slots itself

    // Of six buffers the SDK keeps three. That leaves the newest frame set and two for readers.
    REQUIRE_THROWS_WITH(CameraReader::open("sdk", { .window = 3, .order = DeliveryOrder::NEWEST },
                                           { .endpoint = directory.socket_path() }),
                        ContainsSubstring("3 for the backend"));
    CameraReader reader = CameraReader::open(
        "sdk", { .window = 2, .order = DeliveryOrder::NEWEST }, { .endpoint = directory.socket_path() });

    sdk.capture(1);
    std::optional<FrameSet> first = reader.next(2s);
    REQUIRE(first.has_value());
    sdk.capture(2);
    std::optional<FrameSet> second = reader.next(2s);
    REQUIRE(second.has_value());

    // The camera runs on while the reader holds both. The SDK finds its reserve in hand before
    // every capture, and is never handed a buffer a reader still looks at.
    for (std::uint8_t value = 3; value < 40; ++value)
    {
        REQUIRE(sdk.in_hand() >= SdkControl::RESERVE);
        sdk.capture(value);
    }
    REQUIRE(all_pixels_are(*first, 1));
    REQUIRE(all_pixels_are(*second, 2));
    REQUIRE_THROWS_AS(sdk.output->claim(0, first->image(0).info.slot), std::invalid_argument);

    // A buffer goes back to the SDK when its last holder lets go of it.
    const std::size_t before = sdk.in_hand();
    first.reset();
    REQUIRE(wait_until([&] { return sdk.in_hand() == before + 1; }));

    // And when the readers are gone, every buffer but the newest frame set's is the SDK's again.
    host.stop();
    REQUIRE(sdk.in_hand() == SdkControl::BUFFERS - 1);
    REQUIRE(all_pixels_are(*second, 2)); // still mapped, and as it was
}

TEST_CASE("a host that is stopped and started again gives a camera every free slot afresh", "[unit][camera]")
{
    TemporaryDirectory directory;
    SdkControl sdk;
    CameraHost host(directory.socket_path());
    host.add_camera(std::make_unique<SdkSource>(sdk));
    host.start();
    REQUIRE(sdk.in_hand() == SdkControl::BUFFERS);

    // The SDK is filling a buffer when the host stops: claimed, and never published.
    std::uint32_t filling = 0;
    {
        const std::lock_guard<std::mutex> lock(sdk.mutex);
        filling = sdk.with_sdk.front();
        sdk.with_sdk.pop_front();
    }
    sdk.output->claim(0, filling);
    host.stop();

    // Started again, the camera is told of every slot once, the one it was filling among them.
    host.start();
    REQUIRE(sdk.in_hand() == SdkControl::BUFFERS);
    {
        const std::lock_guard<std::mutex> lock(sdk.mutex);
        std::vector<std::uint32_t> told(sdk.with_sdk.begin(), sdk.with_sdk.end());
        std::sort(told.begin(), told.end());
        REQUIRE(std::adjacent_find(told.begin(), told.end()) == told.end());
        REQUIRE(std::find(told.begin(), told.end(), filling) != told.end());
    }

    // And it captures as before.
    CameraReader reader = CameraReader::open(
        "sdk", { .window = 1, .order = DeliveryOrder::NEWEST }, { .endpoint = directory.socket_path() });
    sdk.capture(7);
    const std::optional<FrameSet> frames = reader.next(2s);
    REQUIRE(frames.has_value());
    REQUIRE(all_pixels_are(*frames, 7));
}

TEST_CASE("a camera that restarts says so, and what a reader holds stays as it was", "[unit][camera]")
{
    TemporaryDirectory directory;
    ManualControl camera;
    CameraHost host(directory.socket_path());
    host.add_camera(std::make_unique<ManualSource>("head", 1, camera), 4);
    host.start();
    CameraReader reader = CameraReader::open(
        "head", { .window = 2, .order = DeliveryOrder::NEWEST }, { .endpoint = directory.socket_path() });

    REQUIRE(camera.publish(1));
    const std::optional<FrameSet> held = reader.next(2s);
    REQUIRE(held.has_value());
    REQUIRE(held->generation() == 0);

    camera.output->restart();
    for (std::uint8_t value = 2; value <= 12; ++value)
    {
        REQUIRE(camera.publish(value));
    }
    REQUIRE(all_pixels_are(*held, 1));

    const std::optional<FrameSet> after = reader.next(2s);
    REQUIRE(after.has_value());
    REQUIRE(after->generation() == 1);
    REQUIRE(all_pixels_are(*after, 12));
}

// The numbers of samples, which ManualControl::measure wrote into their device time.
std::vector<std::uint64_t> numbers_of(const std::vector<ImuSample>& samples)
{
    std::vector<std::uint64_t> numbers;
    for (const ImuSample& sample : samples)
    {
        numbers.push_back(static_cast<std::uint64_t>(sample.device_time_ns));
    }
    return numbers;
}

std::vector<std::uint64_t> counted(std::uint64_t begin, std::uint64_t end)
{
    std::vector<std::uint64_t> numbers(end - begin);
    std::iota(numbers.begin(), numbers.end(), begin);
    return numbers;
}

TEST_CASE("a frame set comes with the inertial samples since the one before", "[unit][camera]")
{
    TemporaryDirectory directory;
    const PluginLocation plugin = { .endpoint = directory.socket_path() };
    ManualControl camera;
    camera.imu = ImuDescription{ 400.0, 32, Pose{ { 0.01, 0.02, 0.03 }, { 0.0, 0.0, 0.0, 1.0 } } };
    CameraHost host(directory.socket_path());
    host.add_camera(std::make_unique<ManualSource>("head", 1, camera), 4);
    host.start();

    // The description says that there is a sensor, how fast it is, where, and how much is kept.
    CameraReader reader = CameraReader::open("head", { .window = 1, .order = DeliveryOrder::NEWEST }, plugin);
    REQUIRE(reader.group().imu.has_value());
    REQUIRE(reader.group().imu->rate == 400.0);
    REQUIRE(reader.group().imu->capacity == 32);
    REQUIRE(reader.group().imu->pose->position == std::array<double, 3>{ 0.01, 0.02, 0.03 });

    // A reader's first frame set has none: there is no frame set before it.
    camera.measure(0, 5);
    REQUIRE(camera.publish(1));
    {
        const std::optional<FrameSet> first = reader.next(2s);
        REQUIRE(first.has_value());
        REQUIRE(first->imu_count() == 0);
        REQUIRE(first->imu().empty());
        REQUIRE(first->imu_end() == 5);
    }

    // Then each has what had come when it was published, after the one before. What comes
    // later is read on from there, between frame sets.
    camera.measure(5, 12);
    REQUIRE(camera.publish(2));
    camera.measure(12, 20);
    {
        const std::optional<FrameSet> second = reader.next(2s);
        REQUIRE(second.has_value());
        REQUIRE(second->imu_count() == 7);
        REQUIRE(numbers_of(second->imu()) == counted(5, 12));
        REQUIRE(numbers_of(reader.imu(second->imu_end())) == counted(12, 20));
    }

    // A reader that skips frame sets misses no sample.
    REQUIRE(camera.publish(3));
    camera.measure(20, 26);
    REQUIRE(camera.publish(4));
    {
        const std::optional<FrameSet> fourth = reader.next(2s);
        REQUIRE(fourth.has_value());
        REQUIRE(fourth->skipped() == 1);
        REQUIRE(numbers_of(fourth->imu()) == counted(12, 26));
    }

    // A reader that was away for longer than the ring holds gets the newest of them and
    // can tell how many it lost. The samples are not part of what is given back.
    camera.measure(26, 126);
    REQUIRE(camera.publish(5));
    std::optional<FrameSet> late = reader.next(2s);
    REQUIRE(late.has_value());
    REQUIRE(late->imu_count() == 100);
    REQUIRE(numbers_of(late->imu()) == counted(95, 126));
    late->release();
    REQUIRE(numbers_of(late->imu()) == counted(95, 126));
}

TEST_CASE("the samples of a camera that was lost go on when it is back", "[unit][camera]")
{
    TemporaryDirectory directory;
    const PluginLocation plugin = { .endpoint = directory.socket_path() };
    ManualControl head;
    head.imu = ImuDescription{ 400.0, 32, {} };
    head.intrinsics = Intrinsics{ 60.0, 60.0, 32.0, 24.0, DistortionModel::NONE, {} };
    ManualControl without; // the camera, back without its sensor
    ManualControl again;
    again.imu = head.imu;
    again.intrinsics = Intrinsics{ 61.0, 61.0, 32.0, 24.0, DistortionModel::NONE, {} };
    CameraHost host(directory.socket_path());
    host.add_camera(std::make_unique<ManualSource>("head", 1, head), 4);
    host.start();

    CameraReader reader = CameraReader::open("head", {}, plugin);
    head.measure(0, 3);
    REQUIRE(head.publish(1));
    {
        const std::optional<FrameSet> frames = reader.next(2s);
        REQUIRE(frames.has_value());
        REQUIRE(frames->imu_end() == 3);
    }
    head.measure(3, 5);
    head.lost = true;
    REQUIRE(host.release_lost() == std::vector<std::string>{ "head" });

    // Not without its sensor: its readers have the ring mapped.
    REQUIRE_THROWS_WITH(host.add_camera(std::make_unique<ManualSource>("head", 1, without), 4),
                        ContainsSubstring("another inertial sensor"));

    // Back, it writes on in the ring its readers have, and they miss no sample: the ones from
    // before it was lost come with its next frame set.
    host.add_camera(std::make_unique<ManualSource>("head", 1, again), 4);
    again.measure(5, 9);
    REQUIRE(again.publish(2));
    const std::optional<FrameSet> frames = reader.next(2s);
    REQUIRE(frames.has_value());
    REQUIRE(numbers_of(frames->imu()) == counted(3, 9));

    // The description is the one the camera was first added with, for a new reader too.
    REQUIRE(CameraReader::open("head", {}, plugin).group().streams[0].intrinsics->fx == 60.0);
}

TEST_CASE("a camera says what it knows of its lenses, and one without an inertial sensor has no samples", "[unit][camera]")
{
    TemporaryDirectory directory;
    const PluginLocation plugin = { .endpoint = directory.socket_path() };
    ManualControl camera;
    camera.intrinsics = Intrinsics{ 60.5, 61.5, 32.0, 24.0, DistortionModel::OPENCV, { 0.1, -0.2, 0.001, 0.002, 0.3 } };
    camera.pose = Pose{ { 0.06, 0.0, 0.0 }, { 0.0, 0.0, 0.0, 1.0 } };
    ManualControl plain;
    CameraHost host(directory.socket_path());
    host.add_camera(std::make_unique<ManualSource>("head", 1, camera), 4);
    host.add_camera(std::make_unique<ManualSource>("wrist", 1, plain), 4);

    // A description that cannot be right is refused where the camera is added.
    ManualControl broken;
    broken.intrinsics = Intrinsics{ 0.0, 61.5, 32.0, 24.0, DistortionModel::NONE, {} };
    REQUIRE_THROWS_WITH(
        host.add_camera(std::make_unique<ManualSource>("chest", 1, broken), 4), ContainsSubstring("focal lengths"));
    host.start();

    CameraReader reader = CameraReader::open("head", {}, plugin);
    const StreamDescription& stream = reader.group().streams[0];
    REQUIRE(stream.intrinsics->fx == 60.5);
    REQUIRE(stream.intrinsics->cy == 24.0);
    REQUIRE(stream.intrinsics->distortion_model == DistortionModel::OPENCV);
    REQUIRE(stream.intrinsics->distortion == std::vector<double>{ 0.1, -0.2, 0.001, 0.002, 0.3 });
    REQUIRE(stream.pose->position == std::array<double, 3>{ 0.06, 0.0, 0.0 });

    // A camera that says nothing: a reader is told nothing, not zeros, and has no samples.
    CameraReader other = CameraReader::open("wrist", {}, plugin);
    REQUIRE_FALSE(other.group().streams[0].intrinsics.has_value());
    REQUIRE_FALSE(other.group().streams[0].pose.has_value());
    REQUIRE_FALSE(other.group().imu.has_value());
    REQUIRE_THROWS_AS(plain.measure(0, 1), std::logic_error);
    REQUIRE(plain.publish(1));
    const std::optional<FrameSet> frames = other.next(2s);
    REQUIRE(frames.has_value());
    REQUIRE(frames->imu().empty());
    REQUIRE(frames->imu_count() == 0);
    REQUIRE(other.imu(0).empty());
}

TEST_CASE("a camera is added while its host serves, and one that was lost is taken back", "[unit][camera]")
{
    TemporaryDirectory directory;
    const PluginLocation plugin = { .endpoint = directory.socket_path() };
    ManualControl head;
    ManualControl late;
    ManualControl other;
    ManualControl again;
    CameraHost host(directory.socket_path());
    host.add_camera(std::make_unique<ManualSource>("head", 1, head), 4);
    host.start();

    // A camera that comes while the host serves starts at once, and readers find it.
    host.add_camera(std::make_unique<ManualSource>("late", 1, late), 4);
    REQUIRE(late.output != nullptr);
    REQUIRE(CameraReader::list(plugin).size() == 2);
    CameraReader late_reader = CameraReader::open("late", {}, plugin);
    REQUIRE(late.publish(7));
    REQUIRE(all_pixels_are(*late_reader.next(2s), 7));

    CameraReader reader = CameraReader::open("head", {}, plugin);
    REQUIRE(head.publish(1));
    std::uint32_t generation = 0;
    {
        const std::optional<FrameSet> frames = reader.next(2s);
        REQUIRE(frames.has_value());
        generation = frames->generation();
    }

    // The camera takes a slot, and is lost before it has published into it.
    REQUIRE(head.output->acquire(0).has_value());
    REQUIRE(host.release_lost().empty());
    head.lost = true;
    REQUIRE(host.release_lost() == std::vector<std::string>{ "head" });
    REQUIRE(head.output == nullptr);
    REQUIRE(host.release_lost().empty());
    REQUIRE(host.camera_count() == 2);
    REQUIRE_FALSE(reader.next(50ms).has_value()); // its reader is still connected, and waits

    // A reader that comes while the camera is away waits too: it is not shown what the camera
    // saw before it left.
    CameraReader newcomer = CameraReader::open("head", {}, plugin);
    REQUIRE_FALSE(newcomer.next(50ms).has_value());

    // It is not taken back with other streams: its readers have the memory of the camera it was.
    REQUIRE_THROWS_WITH(
        host.add_camera(std::make_unique<ManualSource>("head", 2, other), 4), ContainsSubstring("other streams"));
    REQUIRE(other.output == nullptr);

    // Back as itself it goes on in its group. Every slot is free again, the one it had taken
    // too, and its reader gets the next generation.
    host.add_camera(std::make_unique<ManualSource>("head", 1, again), 4);
    REQUIRE(again.output != nullptr);
    std::vector<std::uint32_t> taken;
    while (const std::optional<WritableImage> image = again.output->acquire(0))
    {
        taken.push_back(image->slot);
    }
    REQUIRE(taken.size() == 4);
    for (const std::uint32_t slot : taken)
    {
        again.output->abandon(0, slot);
    }
    REQUIRE(again.publish(2));
    const std::optional<FrameSet> frames = reader.next(2s);
    REQUIRE(frames.has_value());
    REQUIRE(frames->generation() == generation + 1);
    REQUIRE(all_pixels_are(*frames, 2));
    const std::optional<FrameSet> first = newcomer.next(2s);
    REQUIRE(first.has_value());
    REQUIRE(first->generation() == generation + 1);
    REQUIRE(all_pixels_are(*first, 2));
}

TEST_CASE("a camera in CUDA memory is read where it is, on the device", "[gpu][camera]")
{
    if (!cuda_unavailable().empty())
    {
        SKIP(cuda_unavailable());
    }
    const CudaDeviceUuid device = cuda_device_uuid(0);
    TemporaryDirectory directory;
    ManualControl head;
    head.cuda_device = device;
    ManualControl wrist; // in host memory, next to it
    auto host = std::make_unique<CameraHost>(directory.socket_path());
    host->add_camera(std::make_unique<ManualSource>("head", 2, head), 4);
    host->add_camera(std::make_unique<ManualSource>("wrist", 1, wrist), 4);
    host->start();

    // The description says where the frames are.
    const std::vector<GroupListing> groups = CameraReader::list({ .endpoint = directory.socket_path() });
    REQUIRE(groups.size() == 2);
    const StreamDescription& listed = groups[0].group.streams[1];
    REQUIRE(listed.memory == MemoryKind::CUDA);
    REQUIRE(listed.cuda_device == device);
    REQUIRE(groups[1].group.streams[0].memory == MemoryKind::HOST);
    REQUIRE(groups[1].group.streams[0].cuda_device == CudaDeviceUuid{});

    // The camera is given a slot's place on the device, and asks for the kind of memory it has.
    REQUIRE(head.output->slot_cuda_memory(1, 3) != 0);
    REQUIRE_THROWS_AS(head.output->slot_memory(1, 3), std::logic_error);
    REQUIRE_THROWS_AS(wrist.output->slot_cuda_memory(0, 0), std::logic_error);

    CameraReader reader = CameraReader::open(
        "head", { .window = 2, .order = DeliveryOrder::NEWEST }, { .endpoint = directory.socket_path() });
    REQUIRE(head.publish(0x21));
    const std::optional<FrameSet> held = reader.next(2s);
    REQUIRE(held.has_value());
    REQUIRE(held->image_count() == 2);
    const ImageView image = held->image(1);
    REQUIRE(image.stream->memory == MemoryKind::CUDA);
    REQUIRE(image.stream->on_gpu());
    REQUIRE(image.data.empty());
    REQUIRE(image.cuda_plane(0) != 0);
    REQUIRE(image.cuda_plane(0) != held->image(0).cuda_plane(0));
    REQUIRE(image.cuda_device_index == 0);
    REQUIRE_THROWS_AS(image.cuda_plane(1), std::out_of_range);
    REQUIRE_THROWS_AS(image.plane(0), std::logic_error);
    REQUIRE(all_cuda_pixels_are(image, 0x21));
    REQUIRE(all_cuda_pixels_are(held->image(0), 0x21));

    // A held frame set is not written again, however many the camera publishes after it.
    for (std::uint8_t value = 1; value <= 12; ++value)
    {
        head.publish(value);
    }
    REQUIRE(all_cuda_pixels_are(image, 0x21));
    const std::optional<FrameSet> newest = reader.next(2s);
    REQUIRE(newest.has_value());
    REQUIRE(all_cuda_pixels_are(newest->image(0), 12));

    // And the memory is the reader's for as long as it holds the frame set: the plugin may go.
    host.reset();
    REQUIRE(all_cuda_pixels_are(image, 0x21));
    REQUIRE(all_cuda_pixels_are(newest->image(1), 12));
}

TEST_CASE("a camera in CUDA memory that the plugin has no device for is refused", "[unit][camera]")
{
    TemporaryDirectory directory;
    ManualControl camera; // before the host, which owns its source
    CameraHost host(directory.socket_path());

    // No device named.
    ManualControl nowhere;
    nowhere.cuda_device = CudaDeviceUuid{};
    REQUIRE_THROWS_WITH(host.add_camera(std::make_unique<ManualSource>("head", 1, nowhere)),
                        ContainsSubstring("does not say on which device"));

    // A device this machine does not have, or a machine without CUDA: either way it is said why.
    ManualControl elsewhere;
    elsewhere.cuda_device = CudaDeviceUuid{ 0xde, 0xad, 0xbe, 0xef };
    REQUIRE_THROWS_AS(host.add_camera(std::make_unique<ManualSource>("head", 1, elsewhere)), std::runtime_error);
    REQUIRE(host.camera_count() == 0);

    // The host goes on with the cameras it can serve.
    host.add_camera(std::make_unique<ManualSource>("head", 1, camera));
    host.start();
    REQUIRE(camera.publish(1));
}
