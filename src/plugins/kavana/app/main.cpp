// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "kavana_plugin.hpp"
#include "openxr_output.hpp"

#include <log_bridge/logger.hpp>
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <csignal>
#include <iostream>
#include <memory>
#include <string_view>
#include <thread>

using namespace plugins::kavana;

namespace
{

constexpr std::string_view kUsage =
    "Usage: kavana_plugin [--band-check] [--plugin-root-id=ID]\n"
    "  --band-check        run the bands and models without OpenXR; log one line per hand per second\n"
    "  --plugin-root-id=ID publish /hand/left and /hand/right device status under ID (the plugin manager sets it)\n"
    "Settings (environment):\n"
    "  KAVANA_BAND_LEFT, KAVANA_BAND_RIGHT    band name or Bluetooth address per hand (at least one)\n"
    "  KAVANA_MODEL_LEFT, KAVANA_MODEL_RIGHT  trained .onnx, its .json sidecar next to it (unset: the toy model)\n"
    "  KAVANA_BLUETOOTH_ADAPTER               e.g. hci1 (unset: BlueZ's default)\n"
    "  KAVANA_WRIST_SOURCE                    auto, hand_tracking or controller (unset: auto)\n"
    "  KAVANA_AIM_TO_WRIST_LEFT, _RIGHT       controller aim -> wrist, px,py,pz,qx,qy,qz,qw (unset: identity)\n"
    "SIGINT or SIGTERM stops the plugin.";

volatile std::sig_atomic_t g_stop = 0;

//! OpenXR ticks: the wrist follows the headset at this rate; the fingers change every model hop (0.1 s).
constexpr auto kTick = std::chrono::microseconds(11'111); // 90 Hz
//! Device status is offered every this many ticks (published only when it changes, plus a heartbeat).
constexpr std::size_t kStatusEveryTicks = 9;
//! In OpenXR mode, each hand's state and EMG rate are logged this often, so a log shows the link.
constexpr auto kSummaryPeriod = std::chrono::seconds(10);

//! User plus system CPU time of this process, seconds.
double process_cpu_seconds()
{
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    const auto seconds = [](const timeval& t) { return static_cast<double>(t.tv_sec) + 1e-6 * t.tv_usec; };
    return seconds(usage.ru_utime) + seconds(usage.ru_stime);
}

} // namespace

int main(int argc, char** argv)
try
{
    auto logger = isaaccapture::Logger::get("isaaccapture.plugins.kavana.main");
    bool band_check = false;
    OpenXrOutputConfig output_config;
    for (int i = 1; i < argc; ++i)
    {
        const std::string_view arg = argv[i];
        if (arg == "--help" || arg == "-h")
        {
            std::cout << kUsage << std::endl; // Usage text is terminal UX, not a diagnostic.
            return 0;
        }
        if (arg == "--band-check")
            band_check = true;
        else if (arg.starts_with("--plugin-root-id="))
            output_config.plugin_root_id = std::string(arg.substr(std::string_view("--plugin-root-id=").size()));
        else
            logger->warn("ignoring unknown argument '{}'", arg);
    }
    const KavanaPluginConfig config = config_from_environment();
    if (!band_check)
        output_config.wrist = wrist_config_from_environment();

    std::signal(SIGINT, [](int) { g_stop = 1; });
    std::signal(SIGTERM, [](int) { g_stop = 1; });
    KavanaPlugin plugin(config);
    std::unique_ptr<OpenXrOutput> output;
    if (band_check)
        logger->info("band check: one line per hand per second; SIGINT stops");
    else
        output = std::make_unique<OpenXrOutput>(output_config, plugin);

    const auto summary_period = band_check ? std::chrono::steady_clock::duration(std::chrono::seconds(1)) :
                                             std::chrono::steady_clock::duration(kSummaryPeriod);
    const auto start = std::chrono::steady_clock::now();
    auto last = start;
    double last_cpu = process_cpu_seconds();
    auto next_summary = start + summary_period;
    for (std::size_t tick = 0; !g_stop; ++tick)
    {
        const std::int64_t now_ns = monotonic_now_ns();
        if (output)
        {
            output->update(now_ns);
            if (tick % kStatusEveryTicks == 0)
                output->publish_status(now_ns);
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= next_summary)
        {
            const double seconds = std::chrono::duration<double>(now - last).count();
            const double cpu = process_cpu_seconds();
            plugin.log_summary(now_ns, seconds, 100.0 * (cpu - last_cpu) / seconds, band_check);
            last = now;
            last_cpu = cpu;
            next_summary += summary_period;
        }
        if (output)
            std::this_thread::sleep_until(start + kTick * static_cast<std::int64_t>(tick + 1));
        else
            std::this_thread::sleep_until(std::min(next_summary, now + std::chrono::milliseconds(50)));
    }
    output.reset(); // the hands leave OpenXR before the bands close
    logger->info("stopping: closing the bands");
    return 0;
}
catch (const std::exception& e)
{
    isaaccapture::Logger::get("isaaccapture.plugins.kavana.main")->error("{}: {}", argv[0], e.what());
    return 1;
}
