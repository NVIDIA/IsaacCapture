// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The Pose Provider plugin: runs the linked engine adapter through one PoseProvider run.

#include <log_bridge/logger.hpp>
#include <pose_camera_reader/camera_reader_input.hpp>
#include <pose_engine_api/pose_engine.hpp>
#include <pose_provider/pose_provider.hpp>
#include <sys/eventfd.h>

#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unistd.h>

using namespace pose_provider;

namespace
{

constexpr const char* kLoggerName = "isaaccapture.plugins.pose_provider.main";

std::atomic<bool> g_finish_requested{ false };
std::atomic<int> g_wake_fd{ -1 };
static_assert(std::atomic<bool>::is_always_lock_free && std::atomic<int>::is_always_lock_free);

// A repeated signal must never escalate: plugins share the launcher's process group, so Ctrl+C reaches the plugin
// and PluginManager's stop then sends another SIGINT. The handler may run on an engine thread, where it cannot
// interrupt main's poll(), so it also signals the wake descriptor.
void on_signal(int)
{
    const int saved_errno = errno;
    g_finish_requested.store(true);
    const uint64_t one = 1;
    [[maybe_unused]] const ssize_t written = ::write(g_wake_fd.load(), &one, sizeof(one));
    errno = saved_errno;
}

enum class ParseResult
{
    Ok,
    Help,
    Error,
};

std::string seconds_text(std::chrono::milliseconds duration)
{
    if (duration.count() % 1000 == 0)
    {
        return std::to_string(duration.count() / 1000);
    }
    std::string text = std::to_string(duration.count() / 1000) + ".";
    const std::string fraction = std::to_string(duration.count() % 1000);
    return text + std::string(3 - fraction.size(), '0') + fraction;
}

std::string usage()
{
    const ProviderConfig defaults{};
    return "Usage: pose_provider_plugin --camera-source=<source> --output-collection=<id> [--episode-dir=<dir>] "
           "[--downscale=<factor>] [--engine-settings=<text>] [--startup-timeout=<seconds>] "
           "[--drain-timeout=<seconds>] [--plugin-root-id=<id>] [-h|--help]\n"
           "  --camera-source=<source>     Camera group to read and its left and right streams, as "
           "GROUP[:OPTION,...]; required. left=STREAM and right=STREAM name the eyes, by default GROUP/left and "
           "GROUP/right; instance=NAME or endpoint=PATH names the camera plugin, and without either, every camera "
           "plugin of this user is asked\n"
           "  --output-collection=<id>     se3_tracker collection that receives the poses, new for each run; required, "
           "1 to " +
           std::to_string(kMaxOutputCollectionBytes) +
           " bytes\n"
           "  --episode-dir=<dir>          Existing directory, as an absolute path, in which the run creates its "
           "run log " +
           std::string(kRunLogFileName) +
           ", which must not exist yet; without it, no file is written\n"
           "  --downscale=<factor>         Average each factor x factor pixel block of both streams into one and "
           "scale their lenses to match: 1 to " +
           std::to_string(kMaxDownscale) +
           " (default 1, no downscaling)\n"
           "  --engine-settings=<text>     Passed to the engine adapter unchanged (default empty)\n"
           "  --startup-timeout=<seconds>  Time allowed from launch for the camera input to become ready and the run "
           "to start (default " +
           seconds_text(defaults.startup_timeout) +
           ")\n"
           "  --drain-timeout=<seconds>    Time allowed from a finish request until the camera input has ended and "
           "the engine has drained (default " +
           seconds_text(defaults.drain_timeout) +
           ")\n"
           "  --plugin-root-id=<id>        Set by the plugin launcher; the plugin's device status is published under it\n"
           "  -h, --help                   Print this help\n"
           "Timeouts are between 0.001 and " +
           seconds_text(kMaxProviderTimeout) +
           " seconds; the startup timeout does not interrupt engine initialization, but a camera source description "
           "or initialization that completes after it fails the run. SIGINT or SIGTERM finishes the run.\n"
           "Exit status: 0 finished, 1 failed, 2 usage error.\n";
}

// Finite, 0 < seconds <= kMaxProviderTimeout, and at least 1 ms once rounded to milliseconds.
bool parse_seconds(std::string_view text, std::chrono::milliseconds& out)
{
    double seconds = 0.0;
    const char* end = text.data() + text.size();
    const auto [ptr, error] = std::from_chars(text.data(), end, seconds);
    if (error != std::errc{} || ptr != end || !std::isfinite(seconds) || seconds <= 0.0 ||
        seconds * 1000.0 > static_cast<double>(kMaxProviderTimeout.count()))
    {
        return false;
    }
    const std::chrono::milliseconds rounded{ std::llround(seconds * 1000.0) };
    if (rounded < std::chrono::milliseconds(1))
    {
        return false;
    }
    out = rounded;
    return true;
}

// A whole number in [1, kMaxDownscale], with nothing before or after it.
bool parse_downscale(std::string_view text, uint32_t& out)
{
    uint32_t factor = 0;
    const char* end = text.data() + text.size();
    const auto [ptr, error] = std::from_chars(text.data(), end, factor);
    if (error != std::errc{} || ptr != end || factor < 1 || factor > kMaxDownscale)
    {
        return false;
    }
    out = factor;
    return true;
}

ParseResult parse_options(int argc, char** argv, ProviderConfig& out, std::string& error)
{
    for (int i = 1; i < argc; ++i)
    {
        const std::string_view arg = argv[i];
        if (arg == "-h" || arg == "--help")
        {
            return ParseResult::Help;
        }
    }

    constexpr std::string_view kStartup = "--startup-timeout=";
    constexpr std::string_view kDrain = "--drain-timeout=";
    constexpr std::string_view kRootId = "--plugin-root-id=";
    constexpr std::string_view kOutput = "--output-collection=";
    constexpr std::string_view kEpisode = "--episode-dir=";
    constexpr std::string_view kCamera = "--camera-source=";
    constexpr std::string_view kDownscale = "--downscale=";
    constexpr std::string_view kSettings = "--engine-settings=";
    for (int i = 1; i < argc; ++i)
    {
        const std::string_view arg = argv[i];
        if (arg.starts_with(kStartup))
        {
            if (!parse_seconds(arg.substr(kStartup.size()), out.startup_timeout))
            {
                error = "invalid --startup-timeout '" + std::string(arg.substr(kStartup.size())) + "'";
                return ParseResult::Error;
            }
        }
        else if (arg.starts_with(kDrain))
        {
            if (!parse_seconds(arg.substr(kDrain.size()), out.drain_timeout))
            {
                error = "invalid --drain-timeout '" + std::string(arg.substr(kDrain.size())) + "'";
                return ParseResult::Error;
            }
        }
        else if (arg.starts_with(kRootId))
        {
            out.plugin_root_id = std::string(arg.substr(kRootId.size()));
        }
        else if (arg.starts_with(kOutput))
        {
            out.output_collection = std::string(arg.substr(kOutput.size()));
        }
        else if (arg.starts_with(kEpisode))
        {
            // The plugin launcher starts the plugin in its own directory, so a relative path would resolve there.
            const std::filesystem::path directory(arg.substr(kEpisode.size()));
            if (!directory.is_absolute())
            {
                error = "--episode-dir must be an absolute path, not '" + directory.string() + "'";
                return ParseResult::Error;
            }
            out.episode_dir = directory;
        }
        else if (arg.starts_with(kCamera))
        {
            out.camera_source = std::string(arg.substr(kCamera.size()));
            try
            {
                parse_camera_source(out.camera_source);
            }
            catch (const std::invalid_argument& e)
            {
                error = std::string("invalid --camera-source: ") + e.what();
                return ParseResult::Error;
            }
        }
        else if (arg.starts_with(kDownscale))
        {
            if (!parse_downscale(arg.substr(kDownscale.size()), out.downscale))
            {
                error = "invalid --downscale '" + std::string(arg.substr(kDownscale.size())) + "'";
                return ParseResult::Error;
            }
        }
        else if (arg.starts_with(kSettings))
        {
            out.engine_settings = std::string(arg.substr(kSettings.size()));
        }
        else
        {
            for (const std::string_view option :
                 { kStartup, kDrain, kRootId, kOutput, kEpisode, kCamera, kDownscale, kSettings })
            {
                if (arg == option.substr(0, option.size() - 1))
                {
                    error = std::string(arg) + " takes its value in the form " + std::string(option) + "<value>";
                    return ParseResult::Error;
                }
            }
            error = "unknown argument '" + std::string(arg) + "'";
            return ParseResult::Error;
        }
    }
    if (out.camera_source.empty())
    {
        error = "--camera-source=<source> is required";
        return ParseResult::Error;
    }
    if (out.output_collection.empty())
    {
        error = "--output-collection=<id> is required";
        return ParseResult::Error;
    }
    if (out.output_collection.size() > kMaxOutputCollectionBytes)
    {
        error = "--output-collection has " + std::to_string(out.output_collection.size()) + " bytes, more than " +
                std::to_string(kMaxOutputCollectionBytes);
        return ParseResult::Error;
    }
    return ParseResult::Ok;
}

} // namespace

int main(int argc, char** argv)
try
{
    ProviderConfig config;
    std::string error;
    switch (parse_options(argc, argv, config, error))
    {
    case ParseResult::Help:
        std::cout << usage();
        return 0;
    case ParseResult::Error:
        // The rejection and the usage are one message, so they share one stream.
        std::cerr << "pose_provider_plugin: " << error << "\n\n" << usage();
        return 2;
    case ParseResult::Ok:
        break;
    }

    // Never closed: a signal may arrive until the process exits.
    const int wake_fd = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    if (wake_fd < 0)
    {
        throw std::system_error(errno, std::generic_category(), "eventfd");
    }
    g_wake_fd.store(wake_fd);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    auto engine = make_pose_engine();
    const EngineIdentity identity = engine->identity();
    isaaccapture::Logger::get(kLoggerName)
        ->info(
            "Pose Provider plugin: adapter {} {}, engine library {} {}; startup timeout {} ms, drain timeout {} "
            "ms; camera source '{}'; output collection '{}'; plugin root id '{}'; episode directory '{}'; downscale {}; "
            "engine settings '{}'",
            identity.adapter, identity.adapter_version, identity.engine_library, identity.engine_library_version,
            config.startup_timeout.count(), config.drain_timeout.count(), config.camera_source,
            config.output_collection, config.plugin_root_id,
            config.episode_dir ? config.episode_dir->string() : std::string(), config.downscale, config.engine_settings);

    PoseProvider provider(config, std::move(engine), nullptr, nullptr, make_camera_reader_input);
    // Stands in for the application's start request until the plugin has a control channel.
    provider.request_start();
    bool finish_passed = false;
    while (!provider.finished())
    {
        if (!finish_passed && g_finish_requested.load())
        {
            provider.request_finish();
            finish_passed = true;
        }
        provider.update();
        if (!provider.finished())
        {
            // The wake descriptor stays readable once signaled, so it is watched only until the finish is passed on.
            pollfd fds[] = { { finish_passed ? -1 : wake_fd, POLLIN, 0 },
                             { provider.wait_fd(), POLLIN, 0 },
                             { provider.engine_wait_fd(), POLLIN, 0 } };
            if (::poll(fds, std::size(fds), static_cast<int>(provider.wait_timeout().count())) < 0 && errno != EINTR)
            {
                throw std::system_error(errno, std::generic_category(), "poll");
            }
        }
    }
    return provider.status().failed ? 1 : 0;
}
catch (const std::exception& e)
{
    isaaccapture::Logger::get(kLoggerName)->error("{}", e.what());
    return 1;
}
catch (...)
{
    isaaccapture::Logger::get(kLoggerName)->error("unknown exception");
    return 1;
}
