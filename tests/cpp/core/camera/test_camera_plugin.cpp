// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <camera/camera_plugin.hpp>
#include <camera/camera_reader.hpp>
#include <camera/camera_source.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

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
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace core::camera;
using namespace std::chrono_literals;
using Catch::Matchers::ContainsSubstring;

namespace
{

// Sets an environment variable for one test and puts back what was there.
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

// A user's runtime and configuration directories for one test. A plugin that is not told where
// to listen or which cameras to serve looks there, and so does a reader that looks for the
// plugin; without them a test would meet the developer's own plugins and cameras.yaml.
class UserDirectories
{
public:
    UserDirectories()
    {
        std::string pattern = (std::filesystem::temp_directory_path() / "camera_run_XXXXXX").string();
        REQUIRE(::mkdtemp(pattern.data()) != nullptr);
        m_path = pattern;
        std::filesystem::create_directories(m_path / "run");
        std::filesystem::create_directories(m_path / "config" / "isaaccapture");
        m_runtime.emplace("XDG_RUNTIME_DIR", (m_path / "run").string());
        m_config_home.emplace("XDG_CONFIG_HOME", (m_path / "config").string());
    }

    ~UserDirectories()
    {
        m_config_home.reset();
        m_runtime.reset();
        std::error_code ignored;
        std::filesystem::remove_all(m_path, ignored);
    }

    UserDirectories(const UserDirectories&) = delete;
    UserDirectories& operator=(const UserDirectories&) = delete;

    // The socket path of an endpoint in the user's endpoint directory.
    std::string endpoint(const std::string& socket_name) const
    {
        return (m_path / "run" / "isaaccapture" / socket_name).string();
    }

    // The path of a file of this test. "config/isaaccapture/cameras.yaml" is the user's own.
    std::string file(const std::string& name) const
    {
        return (m_path / name).string();
    }

    // Writes a file and returns its path.
    std::string write(const std::string& name, const std::string& text) const
    {
        std::ofstream(file(name)) << text;
        return file(name);
    }

private:
    std::filesystem::path m_path;
    std::optional<ScopedEnvironment> m_runtime;
    std::optional<ScopedEnvironment> m_config_home;
};

// A camera that describes itself and publishes nothing. These cases are about which cameras a
// plugin serves and where; test_camera_host.cpp has the frames.
class IdleSource final : public CameraSource
{
public:
    explicit IdleSource(std::string id) : m_id(std::move(id))
    {
    }

    GroupDescription describe() const override
    {
        StreamDescription stream;
        stream.id = m_id + "/0";
        stream.pixel_format = PixelFormat::GRAY8;
        stream.width = 64;
        stream.height = 48;
        stream.plane_count = 1;
        stream.planes[0].stride_bytes = 64;
        stream.slot_bytes = 64 * 48;
        stream.frame_rate = 30.0;
        return { .id = m_id, .streams = { stream } };
    }

    void start(FrameOutput&) override
    {
    }

    void stop() override
    {
    }

private:
    std::string m_id;
};

// What a stand-in backend was given, one entry per call of its open(). The plugin calls it on
// its thread and the test looks from its own.
class Opened
{
public:
    void add(std::span<const CameraConfig> cameras)
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        m_calls.emplace_back(cameras.begin(), cameras.end());
    }

    std::vector<std::vector<CameraConfig>> calls()
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        return m_calls;
    }

private:
    std::mutex m_mutex;
    std::vector<std::vector<CameraConfig>> m_calls;
};

// Stands for a vendor's capture code: opens an idle camera for each one it is given. A camera
// with the option `unplugged` is not there to be opened.
Backend standin_backend(const std::string& name, Opened& opened)
{
    Backend backend;
    backend.name = name;
    backend.description = "a stand-in for a vendor's capture code";
    backend.open = [&opened](std::span<const CameraConfig> cameras)
    {
        opened.add(cameras);
        std::vector<OpenedCamera> sources;
        for (const CameraConfig& camera : cameras)
        {
            sources.push_back(camera.options.contains("unplugged") ?
                                  OpenedCamera{ nullptr, "it is not plugged in" } :
                                  OpenedCamera{ std::make_unique<IdleSource>(camera.id), {} });
        }
        return sources;
    };
    return backend;
}

// The cameras a test plugs in and pulls out while a plugin runs, each with the width of its
// images. The plugin looks from its thread and a camera from its own.
class Rig
{
public:
    void plug(const std::string& id, std::uint32_t width = 64)
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        m_plugged[id] = width;
    }

    void unplug(const std::string& id)
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        m_plugged.erase(id);
    }

    std::optional<std::uint32_t> width_of(const std::string& id)
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        const auto found = m_plugged.find(id);
        return found == m_plugged.end() ? std::nullopt : std::optional<std::uint32_t>(found->second);
    }

    std::vector<std::string> plugged()
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        std::vector<std::string> ids;
        for (const auto& [id, width] : m_plugged)
        {
            ids.push_back(id);
        }
        return ids;
    }

private:
    std::mutex m_mutex;
    std::map<std::string, std::uint32_t> m_plugged;
};

// A camera of a rig: publishes a frame set every few milliseconds while it is plugged in, and
// says that it is lost when it is pulled out.
class RigSource final : public CameraSource
{
public:
    RigSource(std::string id, std::uint32_t width, Rig& rig) : m_id(std::move(id)), m_width(width), m_rig(rig)
    {
    }

    ~RigSource() override
    {
        stop();
    }

    GroupDescription describe() const override
    {
        StreamDescription stream;
        stream.id = m_id + "/0";
        stream.pixel_format = PixelFormat::GRAY8;
        stream.width = m_width;
        stream.height = 48;
        stream.plane_count = 1;
        stream.planes[0].stride_bytes = m_width;
        stream.slot_bytes = static_cast<std::uint64_t>(m_width) * 48;
        stream.frame_rate = 500.0;
        return { .id = m_id, .streams = { stream } };
    }

    void start(FrameOutput& output) override
    {
        m_stopping = false;
        m_thread = std::thread([this, &output] { run(output); });
    }

    void stop() override
    {
        m_stopping = true;
        if (m_thread.joinable())
        {
            m_thread.join();
        }
    }

    bool lost() const override
    {
        return m_lost;
    }

private:
    void run(FrameOutput& output)
    {
        for (std::uint64_t frame = 0; !m_stopping; ++frame)
        {
            if (!m_rig.width_of(m_id))
            {
                m_lost = true;
                return;
            }
            if (const std::optional<WritableImage> image = output.acquire(0))
            {
                ImageInfo info;
                info.slot = image->slot;
                info.device_frame_id = frame;
                output.publish({ &info, 1 }, {});
            }
            std::this_thread::sleep_for(2ms);
        }
    }

    std::string m_id;
    std::uint32_t m_width;
    Rig& m_rig;
    std::thread m_thread;
    std::atomic<bool> m_stopping{ false };
    std::atomic<bool> m_lost{ false };
};

// A backend whose cameras are those of a rig: one that is not plugged in is not there to be
// opened, and the backend finds the ones that are.
Backend rig_backend(Rig& rig)
{
    Backend backend;
    backend.name = "rig";
    backend.description = "cameras a test plugs in and pulls out";
    backend.open = [&rig](std::span<const CameraConfig> cameras)
    {
        std::vector<OpenedCamera> opened;
        for (const CameraConfig& camera : cameras)
        {
            const std::optional<std::uint32_t> width = rig.width_of(camera.id);
            opened.push_back(width ? OpenedCamera{ std::make_unique<RigSource>(camera.id, *width, rig), {} } :
                                     OpenedCamera{ nullptr, "it is not plugged in" });
        }
        return opened;
    };
    backend.discover = [&rig]
    {
        std::vector<CameraConfig> found;
        for (const std::string& id : rig.plugged())
        {
            found.push_back({ .id = id, .backend = "rig" });
        }
        return found;
    };
    return backend;
}

// Waits, for longer than the plugin takes to look again, until something holds.
bool eventually(const std::function<bool()>& holds)
{
    const auto deadline = std::chrono::steady_clock::now() + 15s;
    while (!holds())
    {
        if (std::chrono::steady_clock::now() > deadline)
        {
            return false;
        }
        std::this_thread::sleep_for(20ms);
    }
    return true;
}

// The ids a reader that looks for cameras finds; nothing while no plugin answers.
std::vector<std::string> published()
{
    std::vector<std::string> ids;
    try
    {
        for (const GroupListing& group : CameraReader::list())
        {
            ids.push_back(group.group.id);
        }
    }
    catch (const CameraReaderError&)
    {
    }
    return ids;
}

// The generation of the next frame set a reader gets, which it gives back at once; nothing
// when none comes in `timeout`.
std::optional<std::uint32_t> next_generation(CameraReader& reader, std::chrono::milliseconds timeout)
{
    const std::optional<FrameSet> frames = reader.next(timeout);
    return frames ? std::optional<std::uint32_t>(frames->generation()) : std::nullopt;
}

// run_camera_plugin() as the main() of a plugin, on a thread of this process.
class PluginRun
{
public:
    PluginRun(Backend backend, const std::vector<std::string>& arguments, const std::string& program = "camera_rig")
        : m_backend(std::move(backend))
    {
        m_arguments.push_back(program);
        m_arguments.insert(m_arguments.end(), arguments.begin(), arguments.end());

        // A plugin is stopped with a signal, and here the signal is aimed at the plugin's
        // thread. That thread is born with it blocked, so the plugin's own wait is the only
        // place that can take it, however early it is sent.
        sigset_t stop_signals;
        sigemptyset(&stop_signals);
        sigaddset(&stop_signals, SIGINT);
        sigaddset(&stop_signals, SIGTERM);
        sigset_t previous;
        pthread_sigmask(SIG_BLOCK, &stop_signals, &previous);
        m_thread = std::thread(
            [this]
            {
                std::vector<char*> argv;
                for (std::string& argument : m_arguments)
                {
                    argv.push_back(argument.data());
                }
                argv.push_back(nullptr);
                m_exit_code = run_camera_plugin(static_cast<int>(m_arguments.size()), argv.data(), m_backend);
                m_ended = true;
            });
        pthread_sigmask(SIG_SETMASK, &previous, nullptr);
    }

    ~PluginRun()
    {
        if (m_thread.joinable())
        {
            stop();
        }
    }

    PluginRun(const PluginRun&) = delete;
    PluginRun& operator=(const PluginRun&) = delete;

    // Waits for the plugin to return by itself and gives its exit code: -2 if it still runs
    // after `timeout`.
    int wait(std::chrono::seconds timeout = 30s)
    {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (!m_ended)
        {
            if (std::chrono::steady_clock::now() > deadline)
            {
                return -2;
            }
            std::this_thread::sleep_for(5ms);
        }
        m_thread.join();
        return m_exit_code;
    }

    // Stops the plugin as the plugin manager stops a process, and gives its exit code.
    int stop()
    {
        if (!m_ended)
        {
            pthread_kill(m_thread.native_handle(), SIGINT);
        }
        m_thread.join();
        return m_exit_code;
    }

private:
    Backend m_backend;
    std::vector<std::string> m_arguments;
    std::thread m_thread;
    std::atomic<bool> m_ended{ false };
    int m_exit_code = -1; // written by the thread before m_ended, read after it
};

// What a reader that looks for cameras finds, once a plugin serves. A plugin that was just
// started needs a moment; one that never serves gives an empty list.
std::vector<GroupListing> list_when_served(const PluginLocation& plugin = {})
{
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (std::chrono::steady_clock::now() < deadline)
    {
        try
        {
            std::vector<GroupListing> groups = CameraReader::list(plugin);
            if (!groups.empty())
            {
                return groups;
            }
        }
        catch (const CameraReaderError&)
        {
            // The plugin that was named does not listen yet.
        }
        std::this_thread::sleep_for(10ms);
    }
    return {};
}

struct Ended
{
    int exit_code = -1;
    std::string terminal; // what the plugin wrote for the operator: its usage, a refused argument
};

// Runs a plugin that is expected to return by itself, and keeps what it wrote to the terminal.
Ended run_to_end(const Backend& backend,
                 const std::vector<std::string>& arguments,
                 const std::string& program = "camera_rig")
{
    std::ostringstream terminal;
    std::streambuf* const output = std::cout.rdbuf(terminal.rdbuf());
    std::streambuf* const errors = std::cerr.rdbuf(terminal.rdbuf());
    Ended ended;
    {
        PluginRun plugin(backend, arguments, program);
        ended.exit_code = plugin.wait();
    }
    std::cout.rdbuf(output);
    std::cerr.rdbuf(errors);
    ended.terminal = terminal.str();
    return ended;
}

} // namespace

TEST_CASE("a plugin's instance name is its backend's, unless it is given another", "[unit][camera]")
{
    const UserDirectories user;
    Opened opened;
    {
        // Neither the plugin nor the reader is told where the other is.
        PluginRun plugin(standin_backend("rig", opened), { "--camera=head", "--plugin-root-id=ignored" });
        const std::vector<GroupListing> groups = list_when_served();
        REQUIRE(groups.size() == 1);
        REQUIRE(groups[0].group.id == "head");
        REQUIRE(groups[0].endpoint == user.endpoint("camera-rig.sock"));
        REQUIRE(CameraReader::list({ .instance = "rig" }).size() == 1);
        REQUIRE(plugin.stop() == 0);
    }
    REQUIRE_FALSE(std::filesystem::exists(user.endpoint("camera-rig.sock")));
    {
        // A second plugin of the same backend takes another name.
        PluginRun plugin(standin_backend("rig", opened), { "--camera=head", "--instance=bench" });
        const std::vector<GroupListing> groups = list_when_served();
        REQUIRE(groups.size() == 1);
        REQUIRE(groups[0].endpoint == user.endpoint("camera-bench.sock"));
        REQUIRE(plugin.stop() == 0);
    }
    {
        // A socket file that is named outright is the endpoint, wherever it is.
        const std::string elsewhere = user.file("elsewhere.sock");
        PluginRun plugin(standin_backend("rig", opened), { "--camera=head", "--endpoint=" + elsewhere });
        const std::vector<GroupListing> groups = list_when_served({ .endpoint = elsewhere });
        REQUIRE(groups.size() == 1);
        REQUIRE(groups[0].endpoint == elsewhere);
        REQUIRE(CameraReader::list().empty());
        REQUIRE(plugin.stop() == 0);
    }

    // A camera of the command line is the plugin's own: it carries the backend's name.
    const std::vector<std::vector<CameraConfig>> calls = opened.calls();
    REQUIRE(calls.size() == 3);
    REQUIRE(calls[0].size() == 1);
    REQUIRE(calls[0][0].id == "head");
    REQUIRE(calls[0][0].backend == "rig");
}

TEST_CASE("a plugin opens its backend once, with the cameras a shared file names for it", "[unit][camera]")
{
    // "rig" stands for an SDK that serves all its cameras from one object, which it opens once.
    // The file is also the one of the plugin for "single", whose camera is not this plugin's.
    const UserDirectories user;
    const std::string file = user.write("rig.yaml",
                                        "cameras:\n"
                                        "  left:\n"
                                        "    backend: rig\n"
                                        "    serial: 17\n"
                                        "  top:\n"
                                        "    backend: single\n"
                                        "  right:\n"
                                        "    backend: rig\n"
                                        "slots: 5\n");
    Opened opened;
    PluginRun plugin(standin_backend("rig", opened), { "--config=" + file });
    const std::vector<GroupListing> groups = list_when_served();
    REQUIRE(groups.size() == 2);
    REQUIRE(groups[0].group.id == "left");
    REQUIRE(groups[1].group.id == "right");
    REQUIRE(groups[0].group.streams[0].slot_count == 5);

    const std::vector<std::vector<CameraConfig>> calls = opened.calls();
    REQUIRE(calls.size() == 1);
    REQUIRE(calls[0].size() == 2);
    REQUIRE(calls[0][0].id == "left");
    REQUIRE(calls[0][0].options.at("serial") == "17");
    REQUIRE(calls[0][1].id == "right");
    REQUIRE(plugin.stop() == 0);
}

TEST_CASE("a plugin that is not told which cameras to serve reads the user's file, or looks for cameras", "[unit][camera]")
{
    const UserDirectories user;
    Opened opened;
    Backend backend = standin_backend("rig", opened);
    backend.discover = [] {
        return std::vector<CameraConfig>{ { "rig-17", "rig", { { "serial", "17" } } }, { "rig-18", "rig", {} } };
    };

    {
        // No file: the cameras the backend finds plugged in, as it described them.
        PluginRun plugin(backend, {});
        const std::vector<GroupListing> groups = list_when_served();
        REQUIRE(groups.size() == 2);
        REQUIRE(groups[0].group.id == "rig-17");
        REQUIRE(groups[1].group.id == "rig-18");
        REQUIRE(opened.calls().back().at(0).options.at("serial") == "17");
        REQUIRE(plugin.stop() == 0);
    }

    user.write("config/isaaccapture/cameras.yaml",
               "cameras:\n"
               "  head:\n"
               "    backend: rig\n"
               "  depth:\n"
               "    backend: other\n");
    {
        // The user's file says which cameras, and this plugin's are the ones of its backend.
        PluginRun plugin(backend, {});
        const std::vector<GroupListing> groups = list_when_served();
        REQUIRE(groups.size() == 1);
        REQUIRE(groups[0].group.id == "head");
        REQUIRE(plugin.stop() == 0);
    }
    {
        // --auto sets the file aside.
        PluginRun plugin(backend, { "--auto" });
        REQUIRE(list_when_served().size() == 2);
        REQUIRE(plugin.stop() == 0);
    }

    // A backend with nothing to look for has no camera to serve then.
    REQUIRE(run_to_end(standin_backend("rig", opened), { "--auto" }).exit_code == 1);
}

TEST_CASE("a plugin serves the cameras that are there, without the ones that are not", "[unit][camera]")
{
    const UserDirectories user;
    Opened opened;
    const Backend backend = standin_backend("rig", opened);
    {
        PluginRun plugin(backend, { "--camera=head", "--camera=wrist:unplugged=yes", "--camera=chest" });
        const std::vector<GroupListing> groups = list_when_served();
        REQUIRE(groups.size() == 2);
        REQUIRE(groups[0].group.id == "head");
        REQUIRE(groups[1].group.id == "chest");
        // The backend was asked for all three, in one call.
        REQUIRE(opened.calls().back().size() == 3);
        REQUIRE_THROWS_WITH(CameraReader::open("wrist"), ContainsSubstring("wrist"));
        REQUIRE(plugin.stop() == 0);
    }
}

TEST_CASE("a plugin waits for a camera that is not there, and serves it when it comes", "[unit][camera]")
{
    const UserDirectories user;
    Rig rig;
    PluginRun plugin(rig_backend(rig), { "--camera=head", "--camera=wrist", "--instance=bench" });

    // None of its cameras is there: the plugin runs all the same, and answers that it
    // publishes nothing.
    REQUIRE(eventually(
        []
        {
            try
            {
                return CameraReader::list({ .instance = "bench" }).empty();
            }
            catch (const CameraReaderError&)
            {
                return false; // it does not listen yet
            }
        }));
    REQUIRE_THROWS_AS(CameraReader::open("wrist"), CameraReaderError);

    // One comes: it is served, and read, while the other is still waited for.
    rig.plug("wrist");
    REQUIRE(eventually([] { return published() == std::vector<std::string>{ "wrist" }; }));
    CameraReader wrist = CameraReader::open("wrist");
    REQUIRE(next_generation(wrist, 2s).has_value());
    REQUIRE_THROWS_AS(CameraReader::open("head"), CameraReaderError);

    rig.plug("head");
    REQUIRE(eventually([] { return published().size() == 2; }));
    CameraReader head = CameraReader::open("head");
    REQUIRE(next_generation(head, 2s).has_value());
    REQUIRE(plugin.stop() == 0);
}

TEST_CASE("a camera that goes away and comes back goes on for its readers", "[unit][camera]")
{
    const UserDirectories user;
    Rig rig;
    rig.plug("head");
    rig.plug("wrist");
    PluginRun plugin(rig_backend(rig), { "--camera=head", "--camera=wrist" });
    REQUIRE(eventually([] { return published().size() == 2; }));
    CameraReader head = CameraReader::open("head");
    CameraReader wrist = CameraReader::open("wrist");
    const std::optional<std::uint32_t> before = next_generation(head, 2s);
    REQUIRE(before.has_value());

    // Pulled out: nothing comes from it any more, which its reader sees as a timeout and not
    // as an error, and the plugin's other camera goes on.
    rig.unplug("head");
    REQUIRE(eventually([&head] { return !next_generation(head, 300ms).has_value(); }));
    REQUIRE(next_generation(wrist, 2s).has_value());

    // Back: the same reader gets frame sets again, of the next generation.
    rig.plug("head");
    REQUIRE(eventually([&head] { return next_generation(head, 300ms).has_value(); }));
    REQUIRE(next_generation(head, 2s) == *before + 1);
    REQUIRE(next_generation(wrist, 2s).has_value());
    REQUIRE(plugin.stop() == 0);
}

TEST_CASE("a plugin publishes the calibration a camera's file gives, whichever the backend", "[unit][camera]")
{
    // The stand-in's cameras say nothing of their lenses, as a camera whose SDK has no
    // calibration. Each publishes one stream, `<id>/0`, of 64 by 48 pixels.
    const UserDirectories user;
    const std::string lens =
        "streams:\n"
        "  '0':\n"
        "    width: 64\n"
        "    height: 48\n"
        "    intrinsics:\n"
        "      fx: 50.5\n"
        "      fy: 50.25\n"
        "      cx: 31.5\n"
        "      cy: 23.5\n"
        "      distortion_model: opencv\n"
        "      distortion: [0.1, -0.2, 0.0, 0.0]\n"
        "    pose:\n"
        "      position: [0.1, 0.0, -0.02]\n"
        "      orientation: [0.0, 0.0, 0.0, 1.0]\n";
    user.write("config/isaaccapture/head.yaml", lens);
    user.write("config/isaaccapture/cameras.yaml",
               "cameras:\n"
               "  head:\n"
               "    backend: rig\n"
               "    calibration: head.yaml\n"
               "  wrist:\n"
               "    backend: rig\n");
    Rig rig;
    rig.plug("head");
    rig.plug("wrist");
    {
        PluginRun plugin(rig_backend(rig), {});
        REQUIRE(eventually([] { return published().size() == 2; }));
        CameraReader head = CameraReader::open("head");
        const StreamDescription& stream = head.group().streams[0];
        REQUIRE(stream.intrinsics.has_value());
        REQUIRE(stream.intrinsics->fx == 50.5);
        REQUIRE(stream.intrinsics->cy == 23.5);
        REQUIRE(stream.intrinsics->distortion_model == DistortionModel::OPENCV);
        REQUIRE(stream.intrinsics->distortion == std::vector<double>{ 0.1, -0.2, 0.0, 0.0 });
        REQUIRE(stream.pose.has_value());
        REQUIRE(stream.pose->position == std::array<double, 3>{ 0.1, 0.0, -0.02 });
        // A camera without a file stays as its backend described it.
        REQUIRE_FALSE(CameraReader::open("wrist").group().streams[0].intrinsics.has_value());

        // The camera that comes back has the lens it left with.
        const std::optional<std::uint32_t> before = next_generation(head, 2s);
        REQUIRE(before.has_value());
        rig.unplug("head");
        REQUIRE(eventually([&head] { return !next_generation(head, 300ms).has_value(); }));
        rig.plug("head");
        REQUIRE(eventually([&head] { return next_generation(head, 300ms).has_value(); }));
        REQUIRE(CameraReader::open("head").group().streams[0].intrinsics->fx == 50.5);
        REQUIRE(plugin.stop() == 0);
    }

    // On the command line the file is named as an option is. The backend is not shown it.
    Opened opened;
    const Backend backend = standin_backend("rig", opened);
    {
        PluginRun plugin(backend, { "--camera=head:calibration=" + user.file("config/isaaccapture/head.yaml") });
        const std::vector<GroupListing> groups = list_when_served();
        REQUIRE(groups.size() == 1);
        REQUIRE(groups[0].group.streams[0].intrinsics->fx == 50.5);
        REQUIRE(opened.calls().back()[0].options.empty());
        REQUIRE(plugin.stop() == 0);
    }

    // A file that cannot be used is a mistake in the configuration: the plugin does not run,
    // and finds out before it opens a camera.
    const std::size_t opens = opened.calls().size();
    REQUIRE(run_to_end(backend, { "--camera=head:calibration=" + user.file("missing.yaml") }).exit_code == 1);
    const std::string misspelt = user.write("misspelt.yaml", "streams:\n  '0':\n    pose:\n      positoin: [0, 0, 0]\n");
    REQUIRE(run_to_end(backend, { "--camera=head:calibration=" + misspelt }).exit_code == 1);
    REQUIRE(opened.calls().size() == opens);

    // So is a file that is not for the camera's streams, or whose numbers are not a lens or a pose.
    const std::string other_stream =
        user.write("other_stream.yaml",
                   "streams:\n  left:\n    pose:\n      position: [0, 0, 0]\n      orientation: [0, 0, 0, 1]\n");
    REQUIRE(run_to_end(backend, { "--camera=head:calibration=" + other_stream }).exit_code == 1);
    const std::string no_rotation = user.write(
        "no_rotation.yaml", "streams:\n  '0':\n    pose:\n      position: [0, 0, 0]\n      orientation: [0, 0, 0, 0]\n");
    REQUIRE(run_to_end(backend, { "--camera=head:calibration=" + no_rotation }).exit_code == 1);
}

TEST_CASE("a plugin that serves what it finds also finds what is plugged in later", "[unit][camera]")
{
    const UserDirectories user;
    Rig rig;
    // Nothing is plugged in and no file names a camera: the plugin runs and keeps looking.
    PluginRun plugin(rig_backend(rig), {});
    rig.plug("rig-17");
    REQUIRE(eventually([] { return published() == std::vector<std::string>{ "rig-17" }; }));
    rig.plug("rig-18");
    REQUIRE(eventually([] { return published().size() == 2; }));
    REQUIRE(plugin.stop() == 0);
}

TEST_CASE("a stop signal that another thread of the process is handed stops the plugin", "[unit][camera]")
{
    const UserDirectories user;
    Opened opened;
    const Backend backend = standin_backend("rig", opened);
    struct sigaction before = {};
    sigaction(SIGTERM, nullptr, &before);
    {
        PluginRun plugin(backend, { "--camera=head" });
        REQUIRE(list_when_served().size() == 1);
        // A plugin that came and went beside it, as happens where one process runs several,
        // has not taken the signals with it.
        REQUIRE(run_to_end(backend, { "--camera=wrist" }).exit_code == 1);
        // A signal for the process goes to a thread that does not block it. In a camera plugin
        // that can be a thread its SDK started before the plugin did; here it is this one.
        REQUIRE(::kill(::getpid(), SIGTERM) == 0);
        REQUIRE(plugin.wait() == 0);
    }
    {
        // Of two side by side, the one that started first has the signals sent on to it. Once
        // it has stopped, and then the other, a signal does what it did before.
        PluginRun first(backend, { "--camera=head" });
        REQUIRE(list_when_served().size() == 1);
        PluginRun second(backend, { "--camera=wrist", "--instance=bench" });
        REQUIRE(list_when_served({ .instance = "bench" }).size() == 1);
        REQUIRE(first.stop() == 0);
        REQUIRE(second.stop() == 0);
    }
    struct sigaction after = {};
    sigaction(SIGTERM, nullptr, &after);
    REQUIRE(after.sa_handler == before.sa_handler);
}

TEST_CASE("a plugin that cannot run ends with an error and serves nothing", "[unit][camera]")
{
    const UserDirectories user;
    Opened opened;
    const Backend backend = standin_backend("rig", opened);

    // A file whose cameras are all other plugins', and a file that is not there.
    const std::string others = user.write("others.yaml", "cameras:\n  head:\n    backend: rgi\n");
    REQUIRE(run_to_end(backend, { "--config=" + others }).exit_code == 1);
    REQUIRE(run_to_end(backend, { "--config=" + user.file("missing.yaml") }).exit_code == 1);
    REQUIRE(opened.calls().empty());

    // A backend that does not return a camera for each one it was given.
    Backend losing = backend;
    losing.open = [](std::span<const CameraConfig>) { return std::vector<OpenedCamera>(); };
    REQUIRE(run_to_end(losing, { "--camera=head" }).exit_code == 1);

    // A backend that refuses a camera's options, and a pool too small for any reader.
    Backend refusing = backend;
    refusing.open = [](std::span<const CameraConfig> cameras) -> std::vector<OpenedCamera>
    { throw std::invalid_argument("camera '" + cameras.front().id + "' (rig backend): there is no option 'colour'"); };
    REQUIRE(run_to_end(refusing, { "--camera=head:colour=red" }).exit_code == 1);
    REQUIRE(run_to_end(backend, { "--camera=head", "--slots=1" }).exit_code == 1);

    // An endpoint another plugin has taken: the second plugin finds out before it opens a camera.
    PluginRun first(backend, { "--camera=head" });
    REQUIRE(list_when_served().size() == 1);
    const std::size_t opens = opened.calls().size();
    REQUIRE(run_to_end(backend, { "--camera=wrist" }).exit_code == 1);
    REQUIRE(opened.calls().size() == opens);
    const std::vector<GroupListing> groups = CameraReader::list();
    REQUIRE(groups.size() == 1);
    REQUIRE(groups[0].group.id == "head");
    REQUIRE(first.stop() == 0);
}

TEST_CASE("a plugin answers arguments it cannot use with its usage, under its own name", "[unit][camera]")
{
    const UserDirectories user;
    Opened opened;
    const Backend backend = standin_backend("rig", opened);
    const auto refused = [&](const std::vector<std::string>& arguments)
    {
        const Ended ended = run_to_end(backend, arguments, "/opt/plugins/camera_rig");
        REQUIRE(ended.exit_code == 2);
        REQUIRE_THAT(ended.terminal, ContainsSubstring("Usage: camera_rig ["));
        return ended.terminal;
    };

    REQUIRE_THAT(
        refused({ "--camera=head", "--frobnicate" }), ContainsSubstring("camera_rig: unknown argument '--frobnicate'"));
    // What follows a camera's id is options, each KEY=VALUE.
    REQUIRE_THAT(refused({ "--camera=head:rig" }), ContainsSubstring("'rig' is not KEY=VALUE"));
    REQUIRE_THAT(refused({ "--camera=head", "--endpoint=" + user.endpoint("x.sock"), "--instance=other" }),
                 ContainsSubstring("both say where to listen"));
    REQUIRE_THAT(refused({ "--auto", "--camera=head" }), ContainsSubstring("give one kind"));
    REQUIRE_THAT(refused({ "--camera=head", "--slots=many" }), ContainsSubstring("--slots takes a whole number"));
    // A flag that names something and is given without a value is a mistake, not a flag left out.
    for (const std::string flag : { "--endpoint", "--instance", "--config" })
    {
        REQUIRE_THAT(refused({ "--camera=head", flag + "=" }), ContainsSubstring(flag + " is given without a value"));
    }
    REQUIRE(opened.calls().empty());

    const Ended help = run_to_end(backend, { "--help" }, "/opt/plugins/camera_rig");
    REQUIRE(help.exit_code == 0);
    REQUIRE_THAT(help.terminal, ContainsSubstring("Usage: camera_rig [") && ContainsSubstring("the 'rig' backend") &&
                                    ContainsSubstring("a stand-in for a vendor's capture code"));
}
