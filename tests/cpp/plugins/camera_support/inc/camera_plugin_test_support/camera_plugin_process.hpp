// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <camera/camera_reader.hpp>
#include <camera/cuda_pool.hpp>
#include <catch2/catch_test_macros.hpp>
#include <sys/wait.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <vector>

// What the tests of the camera plugins for real cameras share: the plugin as a process, a
// reader of it, and what holds for the frame sets of every camera.
namespace camera_plugin_test_support
{

// A short directory for a socket file, removed with the test.
class TemporaryDirectory
{
public:
    TemporaryDirectory()
    {
        std::string pattern = (std::filesystem::temp_directory_path() / "camera_plugin_XXXXXX").string();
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

// A camera plugin as a process of its own.
class PluginProcess
{
public:
    PluginProcess(const std::string& executable, const std::vector<std::string>& arguments)
    {
        std::vector<std::string> owned = { executable };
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

    PluginProcess(const PluginProcess&) = delete;
    PluginProcess& operator=(const PluginProcess&) = delete;

    // Waits for the process to end and returns its exit code: -1 if a signal ended it, -2 if it
    // was still running after `timeout`.
    int wait(std::chrono::seconds timeout = std::chrono::seconds(60))
    {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        int status = 0;
        while (::waitpid(m_pid, &status, WNOHANG) == 0)
        {
            if (std::chrono::steady_clock::now() > deadline)
            {
                return -2;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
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

// A plugin that was just started opens its cameras before it listens, which takes an SDK a
// few seconds.
inline std::optional<core::camera::CameraReader> open_when_ready(const std::string& endpoint,
                                                                 const std::string& group,
                                                                 const core::camera::ReaderOptions& options = {})
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (std::chrono::steady_clock::now() < deadline)
    {
        try
        {
            return core::camera::CameraReader::open(group, options, { .endpoint = endpoint });
        }
        catch (const core::camera::CameraReaderError&)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }
    return std::nullopt;
}

// What a plugin publishes, once it answers; nothing when it does not answer in time. A plugin
// that waits for its cameras answers with an empty list.
inline std::optional<std::vector<core::camera::GroupListing>> listed_when_serving(const std::string& endpoint)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (std::chrono::steady_clock::now() < deadline)
    {
        try
        {
            return core::camera::CameraReader::list({ .endpoint = endpoint });
        }
        catch (const core::camera::CameraReaderError&)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }
    return std::nullopt;
}

// The bytes of an image's slot, copied to this process's own memory.
inline std::vector<std::byte> pixels_of(const core::camera::ImageView& image)
{
    std::vector<std::byte> pixels(image.stream->slot_bytes);
    if (image.stream->on_gpu())
    {
        // A CUDA pool's slot is one range, which starts at its first plane.
        core::camera::copy_from_cuda(image.stream->cuda_device, pixels, image.cuda_plane(0));
    }
    else
    {
        std::copy(image.data.begin(), image.data.end(), pixels.begin());
    }
    return pixels;
}

inline bool is_a_picture(const std::vector<std::byte>& pixels)
{
    return std::any_of(pixels.begin(), pixels.end(), [&](std::byte value) { return value != pixels.front(); });
}

/**
 * @brief Reads frame sets of a real camera and checks what holds for every one of them: the
 * sequence goes up, the times are known and in order, the images of one frame set carry the
 * same frame number of the SDK, what arrives is a picture, the streams are not copies of one
 * another, and a frame set that is held stays as it is while the camera writes its pool
 * round. The reader has a window of two.
 */
inline void require_frames_of_a_camera(core::camera::CameraReader& reader)
{
    using namespace std::chrono_literals;
    const std::size_t streams = reader.group().streams.size();
    std::uint64_t sequence = 0;
    std::optional<std::uint64_t> device_frame; // an SDK may count from 0
    for (int i = 0; i < 30; ++i)
    {
        const std::optional<core::camera::FrameSet> frames = reader.next(5s);
        REQUIRE(frames.has_value());
        REQUIRE(frames->image_count() == streams);
        REQUIRE(frames->sequence() > sequence);
        sequence = frames->sequence();
        const core::camera::FrameTimeline& timeline = frames->timeline();
        REQUIRE(timeline.capture_ns != core::camera::TIME_UNKNOWN);
        REQUIRE(timeline.capture_ns <= timeline.sdk_ready_ns);
        REQUIRE(timeline.sdk_ready_ns <= timeline.published_ns);
        const core::camera::ImageInfo& first = frames->image(0).info;
        REQUIRE((!device_frame || first.device_frame_id > *device_frame));
        device_frame = first.device_frame_id;
        REQUIRE(first.device_time_ns > 0);
        for (std::size_t stream = 1; stream < streams; ++stream)
        {
            REQUIRE(frames->image(stream).info.device_frame_id == first.device_frame_id);
        }
    }

    const std::optional<core::camera::FrameSet> held = reader.next(5s);
    REQUIRE(held.has_value());
    const std::vector<std::byte> first = pixels_of(held->image(0));
    REQUIRE(is_a_picture(first));
    for (std::size_t stream = 1; stream < streams; ++stream)
    {
        REQUIRE(first != pixels_of(held->image(stream)));
    }
    for (int i = 0; i < 24; ++i)
    {
        REQUIRE(reader.next(5s).has_value());
    }
    REQUIRE(pixels_of(held->image(0)) == first);
}

// What holds for the samples of a camera's inertial sensor: they come with the frame sets, in
// the order of their times, on the clock of the frames, and what they measure is a camera at
// rest or in a hand, in SI units.
inline void require_inertial_samples(core::camera::CameraReader& reader)
{
    using namespace std::chrono_literals;
    REQUIRE(reader.group().imu.has_value());
    REQUIRE(reader.group().imu->rate > 0.0);
    std::vector<core::camera::ImuSample> samples;
    std::int64_t published_ns = 0;
    for (int i = 0; i < 30; ++i)
    {
        const std::optional<core::camera::FrameSet> frames = reader.next(5s);
        REQUIRE(frames.has_value());
        const std::vector<core::camera::ImuSample> with_it = frames->imu();
        REQUIRE(with_it.size() == frames->imu_count());
        samples.insert(samples.end(), with_it.begin(), with_it.end());
        published_ns = frames->timeline().published_ns;
    }
    REQUIRE(samples.size() > 30);
    for (std::size_t i = 0; i < samples.size(); ++i)
    {
        const core::camera::ImuSample& sample = samples[i];
        if (i > 0 && (sample.time_ns <= samples[i - 1].time_ns || sample.device_time_ns <= samples[i - 1].device_time_ns))
        {
            FAIL("sample " << i << " is not later than the one before");
        }
        const double acceleration = std::hypot(sample.acceleration[0], sample.acceleration[1], sample.acceleration[2]);
        const double turning =
            std::hypot(sample.angular_velocity[0], sample.angular_velocity[1], sample.angular_velocity[2]);
        // Gravity, give or take a hand that moves the camera; and radians, not degrees.
        if (acceleration < 5.0 || acceleration > 15.0 || turning > 10.0)
        {
            FAIL("sample " << i << " measures " << acceleration << " m/s^2 and " << turning << " rad/s");
        }
    }
    // The samples of a frame set had come when it was published, and not long before.
    REQUIRE(samples.back().time_ns <= published_ns);
    REQUIRE(published_ns - samples.back().time_ns < 1'000'000'000);
}

} // namespace camera_plugin_test_support
