// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <camera/camera_host.hpp>
#include <camera/camera_reader.hpp>
#include <camera/cuda_pool.hpp>
#include <camera/options.hpp>
#include <camera_plugin_test_support/test_executable.hpp>
#include <camera_synthetic/synthetic_backend.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <plugin_manager/plugin_manager.hpp>
#include <sys/wait.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace core::camera;
using namespace plugins::camera_synthetic;
using namespace std::chrono_literals;
using Catch::Matchers::ContainsSubstring;

namespace
{

class TemporaryDirectory
{
public:
    TemporaryDirectory()
    {
        std::string pattern = (std::filesystem::temp_directory_path() / "camera_synth_XXXXXX").string();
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

    const std::filesystem::path& path() const
    {
        return m_path;
    }

private:
    std::filesystem::path m_path;
};

// Sets an environment variable for one test, and for the processes it starts, and puts back
// what was there.
class ScopedEnvironment
{
public:
    ScopedEnvironment(const char* name, const std::string& value) : m_name(name)
    {
        if (const char* previous = std::getenv(name))
        {
            m_previous = previous;
        }
        ::setenv(name, value.c_str(), 1);
    }

    ~ScopedEnvironment()
    {
        if (m_previous)
        {
            ::setenv(m_name, m_previous->c_str(), 1);
        }
        else
        {
            ::unsetenv(m_name);
        }
    }

private:
    const char* m_name;
    std::optional<std::string> m_previous;
};

// A user's runtime and configuration directories for one test and the plugins it starts. A
// plugin that is not told where to listen or which cameras to serve looks there, and so does a
// reader that looks for the plugin; without them a test would meet the developer's own plugins
// and cameras.yaml.
class UserDirectories
{
public:
    UserDirectories()
        : m_runtime("XDG_RUNTIME_DIR", (m_directory.path() / "run").string()),
          m_config_home("XDG_CONFIG_HOME", (m_directory.path() / "config").string())
    {
        std::filesystem::create_directories(m_directory.path() / "run");
        std::filesystem::create_directories(m_directory.path() / "config" / "isaaccapture");
    }

    // The socket path of an endpoint in the user's endpoint directory.
    std::string endpoint(const std::string& socket_name) const
    {
        return (m_directory.path() / "run" / "isaaccapture" / socket_name).string();
    }

    std::string file(const std::string& name) const
    {
        return (m_directory.path() / name).string();
    }

    // Writes a file and returns its path.
    std::string write(const std::string& name, const std::string& text) const
    {
        std::ofstream(file(name)) << text;
        return file(name);
    }

    // Writes the user's own configuration file, the one a plugin reads when it is not given one.
    void write_config(const std::string& text) const
    {
        write("config/isaaccapture/cameras.yaml", text);
    }

private:
    TemporaryDirectory m_directory;
    ScopedEnvironment m_runtime;
    ScopedEnvironment m_config_home;
};

// One synthetic camera, opened from what follows `--camera=` on the plugin's command line.
std::unique_ptr<CameraSource> open_synthetic(const std::string& argument)
{
    const Backend backend = synthetic_backend();
    const CameraConfig config = parse_camera_argument(argument, backend.name);
    return std::move(backend.open({ &config, 1 }).front().source);
}

// An output of one slot that is not free for the captures a test names, which is what a camera
// sees while readers hold every slot. It keeps the numbers of the captures that were published.
class BusyOutput final : public FrameOutput
{
public:
    BusyOutput(std::size_t slot_bytes, std::vector<std::uint64_t> busy) : m_memory(slot_bytes), m_busy(std::move(busy))
    {
    }

    std::optional<WritableImage> acquire(std::size_t) override
    {
        const std::uint64_t capture = m_captures++;
        if (std::find(m_busy.begin(), m_busy.end(), capture) != m_busy.end())
        {
            return std::nullopt;
        }
        return WritableImage{ 0, m_memory };
    }

    std::uint32_t slot_count(std::size_t) const override
    {
        return 1;
    }

    std::span<std::byte> slot_memory(std::size_t, std::uint32_t) override
    {
        return m_memory;
    }

    CudaAddress slot_cuda_memory(std::size_t, std::uint32_t) override
    {
        return 0; // host memory
    }

    int slot_dmabuf(std::size_t, std::uint32_t) override
    {
        return -1; // host memory
    }

    void claim(std::size_t, std::uint32_t) override
    {
    }

    void on_slot_free(SlotFreeCallback) override
    {
    }

    void abandon(std::size_t, std::uint32_t) override
    {
    }

    void add_imu(std::span<const ImuSample>) override
    {
    }

    std::uint64_t publish(std::span<const ImageInfo> images, const FrameTimeline&) override
    {
        const std::lock_guard lock(m_mutex);
        m_published.push_back(images[0].device_frame_id);
        return m_published.size();
    }

    void restart() override
    {
    }

    std::vector<std::uint64_t> published() const
    {
        const std::lock_guard lock(m_mutex);
        return m_published;
    }

    // How many captures the camera asked a slot for.
    std::uint64_t captures() const
    {
        return m_captures;
    }

private:
    std::vector<std::byte> m_memory;
    std::vector<std::uint64_t> m_busy;
    std::atomic<std::uint64_t> m_captures{ 0 };
    mutable std::mutex m_mutex;
    std::vector<std::uint64_t> m_published;
};

// Every byte of a synthetic image is known from its frame number and its stream. An image in
// CUDA memory is copied to the host to be looked at.
void require_synthetic(const ImageView& image, std::size_t stream)
{
    std::span<const std::byte> pixels = image.data;
    std::vector<std::byte> copied;
    if (image.stream->memory == MemoryKind::CUDA)
    {
        copied.resize(image.stream->slot_bytes);
        copy_from_cuda(image.stream->cuda_device, copied, image.cuda_plane(0)); // the slot's start
        pixels = copied;
    }
    const std::uint64_t frame = synthetic_frame_number(pixels);
    REQUIRE(image.info.device_frame_id == frame);
    // The sensor's own clock counts the frame periods since its first capture.
    const std::int64_t period_ns = 1'000'000'000 / static_cast<std::int64_t>(image.stream->frame_rate);
    REQUIRE(image.info.device_time_ns == static_cast<std::int64_t>(frame) * period_ns);
    const std::byte fill = synthetic_fill(frame, stream);
    const auto rest = pixels.subspan(sizeof(frame));
    REQUIRE(std::all_of(rest.begin(), rest.end(), [fill](std::byte value) { return value == fill; }));
}

// The plugin as a process of its own.
class PluginProcess
{
public:
    explicit PluginProcess(const std::vector<std::string>& arguments)
    {
        std::vector<std::string> owned = { camera_plugin_test_support::test_executable(CAMERA_SYNTHETIC_EXECUTABLE) };
        owned.insert(owned.end(), arguments.begin(), arguments.end());
        std::vector<char*> argv;
        for (std::string& argument : owned)
        {
            argv.push_back(argument.data());
        }
        argv.push_back(nullptr);
        m_pid = ::fork();
        REQUIRE(m_pid >= 0);
        if (m_pid == 0)
        {
            ::execv(argv[0], argv.data());
            ::_exit(127);
        }
    }

    ~PluginProcess()
    {
        if (m_pid > 0)
        {
            ::kill(m_pid, SIGKILL);
            ::waitpid(m_pid, nullptr, 0);
        }
    }

    // Waits for the process to end and returns its exit code: -1 if a signal ended it, -2 if it
    // was still running after `timeout`.
    int wait(std::chrono::seconds timeout = 30s)
    {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        int status = 0;
        while (::waitpid(m_pid, &status, WNOHANG) == 0)
        {
            if (std::chrono::steady_clock::now() > deadline)
            {
                return -2;
            }
            std::this_thread::sleep_for(10ms);
        }
        m_pid = -1;
        return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    }

    int stop(int signal)
    {
        REQUIRE(::kill(m_pid, signal) == 0);
        return wait();
    }

private:
    pid_t m_pid = -1;
};

// A plugin that was just started needs a moment before it listens.
std::optional<CameraReader> open_when_ready(const PluginLocation& plugin,
                                            const std::string& group,
                                            const ReaderOptions& options = {})
{
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (std::chrono::steady_clock::now() < deadline)
    {
        try
        {
            return CameraReader::open(group, options, plugin);
        }
        catch (const CameraReaderError&)
        {
            std::this_thread::sleep_for(10ms);
        }
    }
    return std::nullopt;
}

// Reads whatever is still on its way; ends by throwing when the plugin's side has closed.
void read_until_closed(CameraReader& reader)
{
    for (int i = 0; i < 1000; ++i)
    {
        (void)reader.next(2s);
    }
}

} // namespace

TEST_CASE("the synthetic backend refuses options it does not know", "[unit][camera_synthetic]")
{
    // The name is what a camera's configuration says in `backend:`, and the plugin's instance name.
    REQUIRE(synthetic_backend().name == "synthetic");

    REQUIRE_THROWS_WITH(open_synthetic("head:widht=640"), ContainsSubstring("no option 'widht'"));
    REQUIRE_THROWS_WITH(open_synthetic("head:width=wide"), ContainsSubstring("whole number from 16 to 8192"));
    REQUIRE_THROWS_WITH(open_synthetic("head:fps=0"), ContainsSubstring("camera 'head' (synthetic backend)"));
    REQUIRE_THROWS_WITH(open_synthetic("head:streams=9"), ContainsSubstring("option 'streams'"));
    REQUIRE_THROWS_WITH(open_synthetic("head:format=jpeg"), ContainsSubstring("bgra8, rgba8, gray8, nv12 or yuyv"));
    REQUIRE_THROWS_WITH(open_synthetic("head:memory=disk"), ContainsSubstring("host or gpu"));
    REQUIRE_THROWS_WITH(open_synthetic("head:gpu=0"), ContainsSubstring("names the device of memory=gpu"));
    REQUIRE(open_synthetic("head:memory=host")->describe().streams[0].memory == MemoryKind::HOST);
    if (!cuda_unavailable().empty())
    {
        // A machine without CUDA says so, and which camera asked for it.
        REQUIRE_THROWS_WITH(open_synthetic("head:memory=gpu"), ContainsSubstring("camera 'head' (synthetic backend)") &&
                                                                   ContainsSubstring("CUDA memory cannot be used"));
    }

    const GroupDescription pair = open_synthetic("head")->describe();
    REQUIRE(pair.id == "head");
    REQUIRE(pair.streams.size() == 2);
    REQUIRE(pair.streams[0].id == "head/left");
    REQUIRE(pair.streams[1].id == "head/right");
    REQUIRE(pair.streams[0].slot_bytes == 1280u * 720u * 4u);

    const GroupDescription nv12 = open_synthetic("rig:streams=3,format=nv12,width=64,height=48")->describe();
    REQUIRE(nv12.streams[2].id == "rig/2");
    REQUIRE(nv12.streams[2].pixel_format == PixelFormat::NV12);
    REQUIRE(nv12.streams[2].plane_count == 2);
    REQUIRE(nv12.streams[2].planes[1].offset_bytes == 64u * 48u);
    REQUIRE(nv12.streams[2].slot_bytes == 64u * 48u * 3u / 2u);

    const GroupDescription yuyv = open_synthetic("usb:streams=1,format=yuyv,width=64,height=48")->describe();
    REQUIRE(yuyv.streams[0].pixel_format == PixelFormat::YUYV);
    REQUIRE(yuyv.streams[0].plane_count == 1);
    REQUIRE(yuyv.streams[0].planes[0].stride_bytes == 64u * 2u);
    REQUIRE(yuyv.streams[0].slot_bytes == 64u * 48u * 2u);
}

TEST_CASE("synthetic cameras reach readers whole and in step", "[unit][camera_synthetic]")
{
    TemporaryDirectory directory;
    CameraHost host(directory.socket_path());
    host.add_camera(open_synthetic("head:width=160,height=120,fps=200"));
    host.add_camera(open_synthetic("wrist:width=64,height=48,fps=200,streams=1,format=gray8"), 6);
    REQUIRE_THROWS_AS(host.add_camera(open_synthetic("head")), std::invalid_argument); // id taken
    REQUIRE(host.camera_count() == 2);
    host.start();

    const auto groups = CameraReader::list({ .endpoint = directory.socket_path() });
    REQUIRE(groups.size() == 2);
    REQUIRE(groups[0].group.streams[0].slot_count == DEFAULT_SLOT_COUNT);
    REQUIRE(groups[1].group.streams[0].slot_count == 6);

    // A pair arrives as one frame set: the same frame number in both eyes, each with its own fill.
    CameraReader head = CameraReader::open("head", {}, { .endpoint = directory.socket_path() });
    CameraReader wrist = CameraReader::open("wrist", { .window = 2 }, { .endpoint = directory.socket_path() });
    std::uint64_t previous = 0;
    for (int i = 0; i < 20; ++i)
    {
        const std::optional<FrameSet> frames = head.next(2s);
        REQUIRE(frames.has_value());
        REQUIRE(frames->image_count() == 2);
        require_synthetic(frames->image(0), 0);
        require_synthetic(frames->image(1), 1);
        REQUIRE(frames->image(0).info.device_frame_id == frames->image(1).info.device_frame_id);
        REQUIRE(frames->sequence() > previous);
        REQUIRE(frames->timeline().capture_ns <= frames->timeline().sdk_ready_ns);
        REQUIRE(frames->timeline().sdk_ready_ns <= frames->timeline().published_ns);
        previous = frames->sequence();
    }

    // Whatever a reader was not given is accounted for: no frame set goes missing unreported,
    // however far the reader fell behind while the loop above ran.
    std::optional<FrameSet> first = wrist.next(2s);
    REQUIRE(first.has_value());
    std::uint64_t last = first->sequence();
    first.reset();
    for (int i = 0; i < 20; ++i)
    {
        const std::optional<FrameSet> frames = wrist.next(2s);
        REQUIRE(frames.has_value());
        REQUIRE(frames->sequence() == last + 1 + frames->skipped());
        require_synthetic(frames->image(0), 0);
        last = frames->sequence();
    }
    REQUIRE(host.reader_count() == 2);

    host.stop();
    // What was already on its way is still delivered; then the reader is told.
    REQUIRE_THROWS_AS(read_until_closed(head), CameraDisconnected);
}

TEST_CASE("a capture the synthetic camera drops keeps its number", "[unit][camera_synthetic]")
{
    // No slot is free for the third and the fourth capture. The output is made first, so that
    // it outlives the camera's thread however the test ends.
    BusyOutput output(16 * 16, { 2, 3 });
    const std::unique_ptr<CameraSource> camera =
        open_synthetic("head:width=16,height=16,fps=1000,streams=1,format=gray8");
    REQUIRE(camera->describe().streams[0].slot_bytes == 16 * 16);
    camera->start(output);
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (output.published().size() < 4 && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(1ms);
    }
    camera->stop();

    // The two that were dropped are the gap between the second and the third a reader gets.
    std::vector<std::uint64_t> published = output.published();
    REQUIRE(published.size() >= 4);
    published.resize(4);
    REQUIRE(published == std::vector<std::uint64_t>{ 0, 1, 4, 5 });
}

TEST_CASE("a synthetic camera that cannot write to the device stops, and its process goes on", "[gpu][camera_synthetic]")
{
    if (!cuda_unavailable().empty())
    {
        SKIP(cuda_unavailable());
    }
    // The output's slot is not on the device, so the camera's copy into it fails.
    BusyOutput output(16 * 16, {});
    const std::unique_ptr<CameraSource> camera =
        open_synthetic("head:memory=gpu,width=16,height=16,fps=1000,streams=1,format=gray8");
    camera->start(output);
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (output.captures() == 0 && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(1ms);
    }
    camera->stop();

    REQUIRE(output.captures() >= 1);
    REQUIRE(output.published().empty());
}

TEST_CASE("a synthetic camera in CUDA memory reaches a reader in another process on the device",
          "[gpu][integration][camera_synthetic]")
{
    if (!cuda_unavailable().empty())
    {
        SKIP(cuda_unavailable());
    }
    const GroupDescription described = open_synthetic("head:memory=gpu,width=64,height=48")->describe();
    REQUIRE(described.streams[1].memory == MemoryKind::CUDA);
    REQUIRE(described.streams[1].cuda_device == cuda_device_uuid(0));
    REQUIRE_THROWS_WITH(open_synthetic("head:memory=gpu,gpu=255"), ContainsSubstring("there is no CUDA device 255"));

    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    PluginProcess plugin({ "--endpoint=" + endpoint, "--camera=head:memory=gpu,width=320,height=240,fps=120",
                           "--camera=wrist:width=64,height=48,streams=1,format=gray8,fps=120" });
    std::optional<CameraReader> reader = open_when_ready({ .endpoint = endpoint }, "head", { .window = 2 });
    REQUIRE(reader.has_value());
    REQUIRE(reader->group().streams[0].memory == MemoryKind::CUDA);

    std::uint64_t previous = 0;
    for (int i = 0; i < 30; ++i)
    {
        const std::optional<FrameSet> frames = reader->next(2s);
        REQUIRE(frames.has_value());
        REQUIRE(frames->image(0).data.empty());
        require_synthetic(frames->image(0), 0);
        require_synthetic(frames->image(1), 1);
        REQUIRE(frames->sequence() > previous);
        previous = frames->sequence();
    }
    // A camera in host memory is served next to it.
    std::optional<CameraReader> wrist = open_when_ready({ .endpoint = endpoint }, "wrist");
    REQUIRE(wrist.has_value());
    const std::optional<FrameSet> gray = wrist->next(2s);
    REQUIRE(gray.has_value());
    require_synthetic(gray->image(0), 0);

    // What a reader holds is its own to read, also when the plugin is killed under it.
    const std::optional<FrameSet> held = reader->next(2s);
    REQUIRE(held.has_value());
    const std::uint64_t frame = held->image(0).info.device_frame_id;
    REQUIRE(plugin.stop(SIGKILL) == -1);
    require_synthetic(held->image(0), 0);
    require_synthetic(held->image(1), 1);
    REQUIRE(held->image(0).info.device_frame_id == frame);
    REQUIRE_THROWS_AS(read_until_closed(*reader), CameraDisconnected);
    require_synthetic(held->image(1), 1);
}

TEST_CASE("a synthetic camera says where its sensors are and what its lenses do", "[unit][camera_synthetic]")
{
    const GroupDescription group = open_synthetic("head:width=640,height=480")->describe();
    REQUIRE_FALSE(group.imu.has_value());
    for (std::size_t i = 0; i < group.streams.size(); ++i)
    {
        const StreamDescription& stream = group.streams[i];
        // An ideal lens over the middle of the image, and the sensors side by side.
        REQUIRE(stream.intrinsics->distortion_model == DistortionModel::NONE);
        REQUIRE(stream.intrinsics->distortion.empty());
        REQUIRE(stream.intrinsics->fx == 640.0);
        REQUIRE(stream.intrinsics->fy == 640.0);
        REQUIRE(stream.intrinsics->cx == 319.5);
        REQUIRE(stream.intrinsics->cy == 239.5);
        REQUIRE(stream.pose->position == std::array<double, 3>{ 0.06 * static_cast<double>(i), 0.0, 0.0 });
        REQUIRE(stream.pose->orientation == std::array<double, 4>{ 0.0, 0.0, 0.0, 1.0 });
        // An image is drawn whole, for the instant of its capture time.
        REQUIRE(stream.shutter == Shutter::GLOBAL);
        REQUIRE(stream.capture_moment == CaptureMoment::EXPOSURE_END);
    }
    const GroupDescription with_imu = open_synthetic("head:imu=400")->describe();
    REQUIRE(with_imu.imu->rate == 400.0);
    REQUIRE(with_imu.imu->pose.has_value());
    REQUIRE_THROWS_WITH(open_synthetic("head:imu=5000"), ContainsSubstring("imu"));
}

TEST_CASE("a reader in another process gets every sample of the synthetic camera's inertial sensor",
          "[integration][camera_synthetic]")
{
    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    PluginProcess plugin({ "--endpoint=" + endpoint, "--camera=head:width=64,height=48,fps=200,imu=1000" });
    std::optional<CameraReader> reader = open_when_ready({ .endpoint = endpoint }, "head", { .window = 2 });
    REQUIRE(reader.has_value());
    REQUIRE(reader->group().imu->rate == 1000.0);
    REQUIRE(reader->group().imu->capacity == 2000); // two seconds of samples

    // The samples of the frame sets follow one another without a gap, each the one the
    // synthetic sensor makes at that place, a millisecond after the one before.
    std::vector<ImuSample> every;
    for (int i = 0; i < 60; ++i)
    {
        const std::optional<FrameSet> frames = reader->next(2s);
        REQUIRE(frames.has_value());
        const std::vector<ImuSample> samples = frames->imu();
        REQUIRE(samples.size() == frames->imu_count());
        every.insert(every.end(), samples.begin(), samples.end());
    }
    REQUIRE(every.size() > 100);
    const auto first = static_cast<std::uint64_t>(every.front().device_time_ns / 1'000'000);
    for (std::size_t i = 0; i < every.size(); ++i)
    {
        const ImuSample expected = synthetic_imu_sample(first + i, 1000);
        if (every[i].device_time_ns != expected.device_time_ns || every[i].acceleration != expected.acceleration ||
            every[i].angular_velocity != expected.angular_velocity ||
            (i > 0 && every[i].time_ns - every[i - 1].time_ns != 1'000'000))
        {
            FAIL("sample " << i << " is not the one after sample " << i - 1);
        }
    }

    // Between frame sets a reader reads on from the end of its last one.
    const std::optional<FrameSet> last = reader->next(2s);
    REQUIRE(last.has_value());
    // The plugin is another process and writes them when it gets to run: waited for, not
    // assumed.
    std::vector<ImuSample> since;
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (since.empty() && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(5ms);
        since = reader->imu(last->imu_end());
    }
    REQUIRE_FALSE(since.empty());
    REQUIRE(since.front().device_time_ns == static_cast<std::int64_t>(last->imu_end()) * 1'000'000);
}

TEST_CASE("a reader in another process gets frames from the plugin", "[integration][camera_synthetic]")
{
    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();
    PluginProcess plugin(
        { "--endpoint=" + endpoint, "--camera=head:width=320,height=240,fps=120", "--plugin-root-id=ignored" });

    std::optional<CameraReader> reader = open_when_ready({ .endpoint = endpoint }, "head");
    REQUIRE(reader.has_value());
    std::uint64_t previous = 0;
    for (int i = 0; i < 30; ++i)
    {
        const std::optional<FrameSet> frames = reader->next(2s);
        REQUIRE(frames.has_value());
        require_synthetic(frames->image(0), 0);
        require_synthetic(frames->image(1), 1);
        REQUIRE(frames->sequence() > previous);
        previous = frames->sequence();
    }

    // A second plugin cannot take the endpoint of a running one.
    PluginProcess second({ "--endpoint=" + endpoint, "--camera=head" });
    REQUIRE(second.wait() == 1);
    REQUIRE(reader->next(2s).has_value());

    // SIGTERM is a clean stop; the reader is told.
    REQUIRE(plugin.stop(SIGTERM) == 0);
    REQUIRE_THROWS_AS(read_until_closed(*reader), CameraDisconnected);

    // A plugin that was killed leaves a socket file behind; the next one replaces it.
    {
        PluginProcess killed({ "--endpoint=" + endpoint, "--camera=head:width=64,height=48" });
        REQUIRE(open_when_ready({ .endpoint = endpoint }, "head").has_value());
        REQUIRE(killed.stop(SIGKILL) == -1);
    }
    REQUIRE(std::filesystem::exists(endpoint));
    PluginProcess next({ "--endpoint=" + endpoint, "--camera=head:width=64,height=48" });
    std::optional<CameraReader> again = open_when_ready({ .endpoint = endpoint }, "head");
    REQUIRE(again.has_value());
    REQUIRE(again->next(2s).has_value());
}

TEST_CASE("a reader finds the plugin that serves its camera, and a second instance beside it",
          "[integration][camera_synthetic]")
{
    // Neither side is told where the other is: the plugin has no --endpoint and the reader no
    // location. Both look in this user's directories, which are this test's own.
    const UserDirectories user;
    user.write_config(
        "cameras:\n"
        "  head:\n"
        "    backend: synthetic\n"
        "    width: 160\n"
        "    height: 120\n"
        "    fps: 120\n"
        "  depth:\n" // another plugin's camera, in the file all of them share
        "    backend: other\n");

    PluginProcess plugin({});
    std::optional<CameraReader> reader = open_when_ready({}, "head");
    REQUIRE(reader.has_value());
    const std::optional<FrameSet> frames = reader->next(2s);
    REQUIRE(frames.has_value());
    REQUIRE(frames->image(0).stream->width == 160);
    require_synthetic(frames->image(0), 0);
    // The plugin's instance name is its backend's, and it serves that backend's cameras only.
    REQUIRE(std::filesystem::is_socket(user.endpoint("camera-synthetic.sock")));
    REQUIRE(CameraReader::list().size() == 1);

    // A second synthetic plugin runs beside it under another instance name, with cameras of its
    // own. A reader finds each camera by its group, whichever plugin has it.
    PluginProcess second({ "--instance=bench", "--camera=wrist:width=64,height=48,streams=1" });
    std::optional<CameraReader> wrist = open_when_ready({}, "wrist");
    REQUIRE(wrist.has_value());
    REQUIRE(wrist->next(2s).has_value());
    REQUIRE(CameraReader::open("head").next(2s).has_value());
    const std::vector<GroupListing> groups = CameraReader::list();
    REQUIRE(groups.size() == 2);
    REQUIRE(groups[0].group.id == "wrist"); // in the order of the socket paths
    REQUIRE(groups[0].endpoint == user.endpoint("camera-bench.sock"));
    REQUIRE(groups[1].group.id == "head");
    REQUIRE(groups[1].endpoint == user.endpoint("camera-synthetic.sock"));

    // A reader that names an instance reads from that plugin and no other.
    REQUIRE(CameraReader::open("wrist", {}, { .instance = "bench" }).next(2s).has_value());
    REQUIRE_THROWS_WITH(
        CameraReader::open("wrist", {}, { .instance = "synthetic" }), ContainsSubstring("no group 'wrist'"));
    REQUIRE_THROWS_WITH(
        CameraReader::open("head", {}, { .instance = "nobody" }), ContainsSubstring("camera-nobody.sock"));
}

TEST_CASE("the plugin takes its cameras from a file that is named, or says why it cannot",
          "[integration][camera_synthetic]")
{
    const UserDirectories user;

    // Another file than the user's can be named.
    const std::string other =
        user.write("other.yaml", "cameras:\n  chest:\n    backend: synthetic\n    width: 64\n    height: 48\n");
    PluginProcess plugin({ "--config=" + other });
    REQUIRE(open_when_ready({}, "chest").has_value());

    // A file whose cameras are all another backend's has nothing for this plugin: the camera
    // is misspelt, or it is another plugin's and this one was started by mistake.
    const std::string theirs = user.write("theirs.yaml", "cameras:\n  head:\n    backend: other\n");
    REQUIRE(PluginProcess({ "--instance=second", "--config=" + theirs }).wait() == 1);
    REQUIRE(PluginProcess({ "--instance=third", "--config=" + user.file("missing.yaml") }).wait() == 1);

    // Without a file the plugin looks for cameras, and the synthetic backend has none to find.
    REQUIRE(PluginProcess({ "--instance=fourth" }).wait() == 1);
    // --auto sets the user's file aside, so it is the same with a camera in that file.
    user.write_config("cameras:\n  head:\n    backend: synthetic\n");
    REQUIRE(PluginProcess({ "--instance=fifth", "--auto" }).wait() == 1);
}

TEST_CASE("the plugin manager can start the camera_synthetic plugin", "[integration][camera_synthetic]")
{
    TemporaryDirectory directory;
    const std::string endpoint = directory.socket_path();

    // A plugin directory is a manifest next to its executable; the build tree has one.
    core::PluginManager manager({ std::filesystem::path(CAMERA_SYNTHETIC_DIRECTORY).parent_path().string() });
    const std::vector<std::string> names = manager.get_plugin_names();
    REQUIRE(std::find(names.begin(), names.end(), "camera_synthetic") != names.end());
    {
        const std::unique_ptr<core::Plugin> plugin = manager.start(
            "camera_synthetic", "camera_test", { "--endpoint=" + endpoint, "--camera=head:width=64,height=48" });
        std::optional<CameraReader> reader = open_when_ready({ .endpoint = endpoint }, "head");
        REQUIRE(reader.has_value());
        REQUIRE(reader->next(2s).has_value());
        REQUIRE_NOTHROW(plugin->check_health());
    }
    // The handle going away stops the plugin, which removes its socket file on the way out.
    REQUIRE_FALSE(std::filesystem::exists(endpoint));
}

TEST_CASE("the plugin refuses arguments it cannot use", "[integration][camera_synthetic]")
{
    // The --help plugin is given no endpoint. Should it start after all, it does so in this
    // test's directories and not in the developer's.
    const UserDirectories user;
    const std::string endpoint = "--endpoint=" + user.file("cameras.sock");
    REQUIRE(PluginProcess({ "--help" }).wait() == 0);
    REQUIRE(PluginProcess({ endpoint, "--instance=other" }).wait() == 2);
    REQUIRE(PluginProcess({ endpoint, "--auto", "--camera=head" }).wait() == 2);
    REQUIRE(PluginProcess({ endpoint, "--camera=head", "--frobnicate" }).wait() == 2);
    // What follows a camera's id is options, each KEY=VALUE.
    REQUIRE(PluginProcess({ endpoint, "--camera=head:synthetic" }).wait() == 2);
    REQUIRE(PluginProcess({ endpoint, "--camera=" }).wait() == 2);
    // Arguments that parse but cannot be honoured end the plugin with an error in its log.
    REQUIRE(PluginProcess({ endpoint, "--camera=head:colour=red" }).wait() == 1);
    REQUIRE(PluginProcess({ endpoint, "--camera=head", "--slots=1" }).wait() == 1);
}
