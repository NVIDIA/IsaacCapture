// SPDX-FileCopyrightText: Copyright (c) 2026 Agibot Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <log_bridge/logger.hpp>
#include <omniglove_plugin/omniglove_plugin.hpp>

#include <atomic>
#include <chrono>
#include <csignal>
#include <exception>
#include <string>
#include <string_view>
#include <thread>

namespace
{

static_assert(ATOMIC_BOOL_LOCK_FREE == 2, "lock-free atomic bool is required for signal safety");

std::atomic<bool> stop_requested{ false };

void signal_handler(int signal)
{
    if (signal == SIGINT || signal == SIGTERM)
    {
        stop_requested.store(true, std::memory_order_relaxed);
    }
}

} // namespace

int main(int argc, char** argv)
try
{
    std::string plugin_root_id = "omniglove";
    std::string left_tactile_config;
    std::string right_tactile_config;
    bool checked = false;
    constexpr std::string_view root_option = "--plugin-root-id=";
    constexpr std::string_view left_option = "--left-tactile-config=";
    constexpr std::string_view right_option = "--right-tactile-config=";
    constexpr std::string_view check_left_option = "--check-tactile-left=";
    constexpr std::string_view check_right_option = "--check-tactile-right=";
    for (int index = 1; index < argc; ++index)
    {
        const std::string argument = argv[index];
        if (argument.starts_with(root_option))
        {
            plugin_root_id = argument.substr(root_option.size());
        }
        else if (argument.starts_with(left_option))
        {
            left_tactile_config = argument.substr(left_option.size());
        }
        else if (argument.starts_with(right_option))
        {
            right_tactile_config = argument.substr(right_option.size());
        }
        else if (argument.starts_with(check_left_option) || argument.starts_with(check_right_option))
        {
            const bool is_left = argument.starts_with(check_left_option);
            const auto option = is_left ? check_left_option : check_right_option;
            plugins::omniglove::TactileConfig::load(argument.substr(option.size()), is_left);
            checked = true;
        }
    }
    if (checked)
    {
        return 0;
    }
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    plugins::omniglove::OmniglovePlugin plugin(plugin_root_id, left_tactile_config, right_tactile_config);
    while (!stop_requested.load(std::memory_order_relaxed))
    {
        plugin.update();
        constexpr auto kFramePeriod = plugins::omniglove::OmniglovePlugin::kSourceInterval;
        std::this_thread::sleep_for(kFramePeriod);
    }
    return 0;
}
catch (const std::exception& error)
{
    isaaccapture::Logger::get("isaaccapture.plugins.omniglove.main")->error("{}: {}", argv[0], error.what());
    return 1;
}
catch (...)
{
    isaaccapture::Logger::get("isaaccapture.plugins.omniglove.main")->error("{}: unknown error", argv[0]);
    return 1;
}
