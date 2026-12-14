// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/camera/camera_plugin.hpp"

#include "inc/camera/calibration.hpp"
#include "inc/camera/camera_host.hpp"
#include "inc/camera/config.hpp"
#include "inc/camera/endpoint_path.hpp"
#include "inc/camera/options.hpp"

#include <log_bridge/logger.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <ctime>
#include <exception>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace core::camera
{

namespace
{

// How often the plugin logs what each camera did.
constexpr std::chrono::seconds ACTIVITY_LOG_INTERVAL(10);

// How often the plugin looks for the cameras it is to serve and that are not running.
constexpr time_t LOOK_SECONDS = 2;

// The thread that waits for the stop signals in run_camera_plugin(), and whether a plugin of
// this process has them sent on to it.
std::atomic<pthread_t> waiting_thread{};
std::atomic<bool> forwarding{ false };

void forward_stop_signal(int signal)
{
    pthread_kill(waiting_thread.load(), signal);
}

// A camera SDK may run threads it started before run_camera_plugin() blocked the stop signals,
// made when its library was loaded. The kernel hands a stop signal to one of them when the
// plugin's thread is busy, and its default there ends the process at once. While this object
// exists such a signal is sent on to the plugin's thread, which keeps it for its loop.
//
// A process has one plugin. Where tests run several, the signals are sent on to the one that
// asked first, for as long as it runs, and one that starts beside it leaves them as they are.
class StopSignalForwarding
{
public:
    StopSignalForwarding() : m_forwards(!forwarding.exchange(true))
    {
        if (!m_forwards)
        {
            return;
        }
        waiting_thread = pthread_self();
        struct sigaction forward = {};
        forward.sa_handler = forward_stop_signal;
        sigemptyset(&forward.sa_mask);
        sigaction(SIGINT, &forward, &m_interrupt);
        sigaction(SIGTERM, &forward, &m_terminate);
    }

    ~StopSignalForwarding()
    {
        if (!m_forwards)
        {
            return;
        }
        sigaction(SIGINT, &m_interrupt, nullptr);
        sigaction(SIGTERM, &m_terminate, nullptr);
        forwarding = false;
    }

    StopSignalForwarding(const StopSignalForwarding&) = delete;
    StopSignalForwarding& operator=(const StopSignalForwarding&) = delete;

private:
    bool m_forwards; // whether this is the plugin the signals are sent on to
    struct sigaction m_interrupt = {}; // what the signals did before
    struct sigaction m_terminate = {};
};

// The running executable's own name, for the usage and the messages.
std::string program_name(int argc, char** argv, const Backend& backend)
{
    std::string name;
    if (argc > 0 && argv[0] != nullptr)
    {
        name = std::filesystem::path(argv[0]).filename().string();
    }
    return name.empty() ? "camera_" + backend.name : name;
}

std::string usage(const std::string& program, const Backend& backend)
{
    const std::string indent(std::string_view("Usage: ").size() + program.size() + 1, ' ');
    return "Usage: " + program + " [--config=FILE | --camera=ID[:KEY=VALUE,...] ... | --auto]\n" + indent +
           "[--endpoint=PATH | --instance=NAME] [--slots=N]\n"
           "\n"
           "The camera plugin of the '" +
           backend.name + "' backend: " + backend.description +
           ".\n"
           "It owns that backend's cameras and serves their frames to readers in other processes.\n"
           "Without arguments it serves the cameras its configuration file names for the backend;\n"
           "when there is no such file, every camera the backend finds plugged in.\n"
           "  --config=FILE     the cameras to serve (default: $XDG_CONFIG_HOME/isaaccapture/cameras.yaml,\n"
           "                    or ~/.config/isaaccapture/cameras.yaml); the cameras a file names for\n"
           "                    other backends are left to their plugins\n"
           "  --camera=...      one camera: the id readers ask for, then the backend's options for it;\n"
           "                    calibration=FILE names its calibration file; give it once per camera\n"
           "  --auto            serve every camera the backend finds plugged in, whatever a file says\n"
           "  --instance=NAME   the plugin's instance name (default: " +
           backend.name +
           "); it listens on\n"
           "                    camera-NAME.sock in this user's endpoint directory\n"
           "  --endpoint=PATH   the socket file readers connect to, instead of one in that directory\n"
           "  --slots=N         frames kept per stream (default 8); a reader with a larger window needs more\n";
}

// The value of `--name=value` in `arg`, or nothing when `arg` is another flag.
std::optional<std::string_view> flag_value(std::string_view arg, std::string_view name)
{
    if (arg.starts_with(name) && arg.size() > name.size() && arg[name.size()] == '=')
    {
        return arg.substr(name.size() + 1);
    }
    return std::nullopt;
}

// The value of a flag that names something. Given without one, the flag is a mistake, not a
// flag that was left out.
std::string named_by(std::string_view flag, std::string_view value)
{
    if (value.empty())
    {
        throw std::invalid_argument(std::string(flag) + " is given without a value");
    }
    return std::string(value);
}

struct Arguments
{
    std::string endpoint;
    std::string instance;
    std::string config_file;
    std::vector<CameraConfig> cameras;
    std::optional<std::uint32_t> slots;
    bool automatic = false;
    bool help = false;
};

Arguments parse(int argc, char** argv, const Backend& backend)
{
    Arguments arguments;
    for (int i = 1; i < argc; ++i)
    {
        const std::string_view arg = argv[i];
        if (arg == "--help" || arg == "-h")
        {
            arguments.help = true;
        }
        else if (arg == "--auto")
        {
            arguments.automatic = true;
        }
        else if (const auto endpoint = flag_value(arg, "--endpoint"))
        {
            arguments.endpoint = named_by("--endpoint", *endpoint);
        }
        else if (const auto instance = flag_value(arg, "--instance"))
        {
            arguments.instance = named_by("--instance", *instance);
        }
        else if (const auto config = flag_value(arg, "--config"))
        {
            arguments.config_file = named_by("--config", *config);
        }
        else if (const auto camera = flag_value(arg, "--camera"))
        {
            arguments.cameras.push_back(parse_camera_argument(*camera, backend.name));
        }
        else if (const auto slots = flag_value(arg, "--slots"))
        {
            std::uint32_t count = 0;
            const auto [end, error] = std::from_chars(slots->data(), slots->data() + slots->size(), count);
            if (error != std::errc() || end != slots->data() + slots->size())
            {
                throw std::invalid_argument("--slots takes a whole number, not '" + std::string(*slots) + "'");
            }
            arguments.slots = count;
        }
        else if (flag_value(arg, "--plugin-root-id"))
        {
            // The plugin manager gives it to every plugin, as the root under which a plugin
            // reports the status of its devices. A camera plugin reports none.
        }
        else
        {
            throw std::invalid_argument("unknown argument '" + std::string(arg) + "'");
        }
    }
    if (!arguments.endpoint.empty() && !arguments.instance.empty())
    {
        throw std::invalid_argument("--endpoint and --instance both say where to listen; give one");
    }
    const int sources =
        (arguments.config_file.empty() ? 0 : 1) + (arguments.cameras.empty() ? 0 : 1) + (arguments.automatic ? 1 : 0);
    if (sources > 1)
    {
        throw std::invalid_argument("--config, --camera and --auto each say which cameras to serve; give one kind");
    }
    return arguments;
}

// The cameras to serve: from the command line, a file, or what is plugged in. `finds` says
// that they are the ones the backend finds, which the plugin then keeps looking for.
PluginConfig cameras_to_serve(const Arguments& arguments, const Backend& backend, spdlog::logger& logger, bool& finds)
{
    PluginConfig config;
    std::string source = "the command line";
    const std::string default_file = default_config_path();
    // A file says which cameras when one is named, or when the user's own is there and --auto
    // does not set it aside.
    const bool from_file =
        arguments.cameras.empty() &&
        (!arguments.config_file.empty() || (!arguments.automatic && std::filesystem::exists(default_file)));
    if (!arguments.cameras.empty())
    {
        config.cameras = arguments.cameras;
    }
    else if (from_file)
    {
        source = arguments.config_file.empty() ? default_file : arguments.config_file;
        config = load_config_file(source, backend.name);
    }
    else
    {
        source = "the cameras found plugged in";
        if (backend.discover)
        {
            config.cameras = backend.discover();
            finds = true;
        }
    }
    if (arguments.slots)
    {
        config.slot_count = *arguments.slots;
    }
    if (config.cameras.empty() && finds)
    {
        logger.warn("no camera of the '{}' backend is plugged in; the plugin keeps looking for one", backend.name);
        return config;
    }
    if (config.cameras.empty())
    {
        // The advice is for where this run looked: a file it read is the one to fill in, --auto
        // reads none, and a camera plugged in is found only when no file is read.
        throw std::invalid_argument("there is no camera to serve in " + source + ". " +
                                    (arguments.automatic ? "Leave --auto out and name" : "Name") +
                                    " cameras with `backend: " + backend.name + "` in '" +
                                    (from_file ? source : default_file) + "' or with --camera" +
                                    (backend.discover && !from_file ? ", or plug one in" : ""));
    }
    logger.info("serving {} camera(s) from {}", config.cameras.size(), source);
    return config;
}

// The cameras a plugin is to serve and that are not running: the ones that were never there
// and the ones that were lost. A look asks the backend for all of them in one call and hands
// the ones it opens to the host. Why a camera stays away is logged when that changes, not at
// every look.
class MissingCameras
{
public:
    // `calibrations` are the ones of the cameras that have a calibration file, by camera id.
    MissingCameras(const Backend& backend,
                   CameraHost& host,
                   std::uint32_t slot_count,
                   const std::map<std::string, Calibration>& calibrations,
                   spdlog::logger& logger)
        : m_backend(backend), m_host(host), m_slot_count(slot_count), m_calibrations(calibrations), m_logger(logger)
    {
    }

    void add(const CameraConfig& camera)
    {
        m_cameras.push_back(camera);
    }

    // `first` is the look before the plugin serves: what the backend or the host refuses then
    // stops the plugin, since it is the configuration that is wrong. Later it is logged, and
    // the plugin goes on with the cameras it has.
    void look(bool first)
    {
        if (m_cameras.empty())
        {
            return;
        }
        std::vector<OpenedCamera> opened;
        try
        {
            // One call for all of them, so that what the SDK has open can be shared among them.
            opened = m_backend.open(m_cameras);
            if (opened.size() != m_cameras.size())
            {
                throw std::logic_error("the '" + m_backend.name + "' backend was given " +
                                       std::to_string(m_cameras.size()) + " camera(s) and opened " +
                                       std::to_string(opened.size()));
            }
        }
        catch (const std::exception& error)
        {
            if (first)
            {
                throw;
            }
            for (const CameraConfig& camera : m_cameras)
            {
                stays_away(camera.id, error.what());
            }
            return;
        }
        std::vector<CameraConfig> missing;
        for (std::size_t i = 0; i < opened.size(); ++i)
        {
            const CameraConfig& camera = m_cameras[i];
            if (!opened[i].source)
            {
                stays_away(camera.id, opened[i].absent.empty() ? "it is not there to be opened" : opened[i].absent);
                missing.push_back(camera);
                continue;
            }
            try
            {
                const auto calibration = m_calibrations.find(camera.id);
                m_host.add_camera(std::move(opened[i].source), m_slot_count,
                                  calibration == m_calibrations.end() ? Calibration() : calibration->second);
                m_reasons.erase(camera.id);
            }
            catch (const std::exception& error)
            {
                if (first)
                {
                    throw;
                }
                stays_away(camera.id, error.what());
                missing.push_back(camera);
            }
        }
        m_cameras = std::move(missing);
    }

private:
    void stays_away(const std::string& id, const std::string& reason)
    {
        std::string& logged = m_reasons[id];
        if (logged != reason)
        {
            logged = reason;
            m_logger.warn("camera '{}' is not served: {}. The plugin keeps looking for it", id, reason);
        }
    }

    const Backend& m_backend;
    CameraHost& m_host;
    std::uint32_t m_slot_count;
    const std::map<std::string, Calibration>& m_calibrations;
    spdlog::logger& m_logger;
    std::vector<CameraConfig> m_cameras;
    std::map<std::string, std::string> m_reasons; // what kept a camera away at the last look
};

} // namespace

int run_camera_plugin(int argc, char** argv, const Backend& backend)
{
    const std::string program = program_name(argc, argv, backend);
    Arguments arguments;
    try
    {
        arguments = parse(argc, argv, backend);
    }
    catch (const std::exception& error)
    {
        // The refusal and the usage that follows are one message to the operator, on one channel.
        std::cerr << program << ": " << error.what() << "\n\n" << usage(program, backend);
        return 2;
    }
    if (arguments.help)
    {
        std::cout << usage(program, backend);
        return 0;
    }

    const auto logger = isaaccapture::Logger::get("isaaccapture.camera.run_camera_plugin");
    try
    {
        // Every thread started below inherits this mask, so the signals wait for the loop here.
        sigset_t stop_signals;
        sigemptyset(&stop_signals);
        sigaddset(&stop_signals, SIGINT);
        sigaddset(&stop_signals, SIGTERM);
        pthread_sigmask(SIG_BLOCK, &stop_signals, nullptr);
        const StopSignalForwarding forwarding;

        bool finds = false;
        const PluginConfig config = cameras_to_serve(arguments, backend, *logger, finds);
        std::string endpoint = arguments.endpoint;
        if (endpoint.empty())
        {
            // A plugin's instance name is its backend's unless it was given another.
            endpoint = default_endpoint_path(arguments.instance.empty() ? backend.name : arguments.instance);
            prepare_endpoint_directory(endpoint);
        }

        CameraHost host(endpoint);
        // A camera that is not there does not stop the plugin, also when none is: the plugin
        // serves what it has and keeps looking for the rest.
        std::vector<CameraConfig> cameras = config.cameras;
        // A calibration file is read once, here: one that cannot be used is a mistake in the
        // configuration, and a camera that comes back has the lens its readers were given.
        std::map<std::string, Calibration> calibrations;
        for (const CameraConfig& camera : cameras)
        {
            if (!camera.calibration.empty())
            {
                calibrations[camera.id] = load_calibration_file(camera.calibration);
            }
        }
        MissingCameras missing(backend, host, config.slot_count, calibrations, *logger);
        for (const CameraConfig& camera : cameras)
        {
            missing.add(camera);
        }
        missing.look(true);
        host.start();
        logger->info("{} serves {} of {} camera(s) on '{}'", program, host.camera_count(), cameras.size(), endpoint);

        // Sleeps until a signal says stop, waking to look for the cameras that are not running
        // and, now and then, to log what the cameras did.
        const timespec look_interval = { LOOK_SECONDS, 0 };
        auto activity_logged = std::chrono::steady_clock::now();
        std::string not_found; // why the last look for cameras that are plugged in failed, if it did
        int received = 0;
        while ((received = sigtimedwait(&stop_signals, nullptr, &look_interval)) <= 0)
        {
            if (errno != EAGAIN)
            {
                continue;
            }
            for (const std::string& id : host.release_lost())
            {
                logger->warn("camera '{}' is gone; the plugin keeps looking for it", id);
                for (const CameraConfig& camera : cameras)
                {
                    if (camera.id == id)
                    {
                        missing.add(camera);
                    }
                }
            }
            if (finds)
            {
                // A plugin that serves what it finds also finds what is plugged in later. A
                // look that fails is one look lost, not the plugin.
                std::vector<CameraConfig> found_now;
                try
                {
                    found_now = backend.discover();
                    not_found.clear();
                }
                catch (const std::exception& error)
                {
                    if (not_found != error.what())
                    {
                        not_found = error.what();
                        logger->warn("looking for cameras failed: {}. The plugin keeps looking", not_found);
                    }
                }
                for (const CameraConfig& found : found_now)
                {
                    const bool known =
                        std::any_of(cameras.begin(), cameras.end(),
                                    [&found](const CameraConfig& camera) { return camera.id == found.id; });
                    if (!known)
                    {
                        cameras.push_back(found);
                        missing.add(found);
                    }
                }
            }
            missing.look(false);
            if (std::chrono::steady_clock::now() - activity_logged >= ACTIVITY_LOG_INTERVAL)
            {
                activity_logged = std::chrono::steady_clock::now();
                host.log_activity();
            }
        }
        logger->info("{} stops on signal {}", program, received);
        host.stop();
        return 0;
    }
    catch (const std::exception& error)
    {
        logger->error("{} cannot run: {}", program, error.what());
        return 1;
    }
}

} // namespace core::camera
