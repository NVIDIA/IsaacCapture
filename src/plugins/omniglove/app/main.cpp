// SPDX-FileCopyrightText: Copyright (c) 2026 Agibot Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <log_bridge/logger.hpp>
#include <omniglove_plugin/omniglove_plugin.hpp>

#include <atomic>
#include <chrono>
#include <csignal>
#include <exception>
#include <iostream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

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
    std::vector<std::pair<std::string_view, bool>> configs_to_check;
    constexpr std::string_view root_option = "--plugin-root-id";
    constexpr std::string_view left_option = "--left-tactile-config";
    constexpr std::string_view right_option = "--right-tactile-config";
    constexpr std::string_view check_left_option = "--check-tactile-left";
    constexpr std::string_view check_right_option = "--check-tactile-right";
    for (int index = 1; index < argc; ++index)
    {
        const std::string_view argument = argv[index];
        const auto equals = argument.find('=');
        const auto option = argument.substr(0, equals);
        const auto value = equals == std::string_view::npos ? std::string_view{} : argument.substr(equals + 1);
        const bool check_config = option == check_left_option || option == check_right_option;
        if (option != root_option && option != left_option && option != right_option && !check_config)
        {
            std::cerr << "Usage error: unknown argument '" << argument << "'\n";
            return 2;
        }
        if (value.empty())
        {
            std::cerr << "Usage error: expected " << option << (option == root_option ? "=<id>\n" : "=<path>\n");
            return 2;
        }
        if (option == root_option)
        {
            plugin_root_id = value;
        }
        else if (check_config)
        {
            configs_to_check.emplace_back(value, option == check_left_option);
        }
        else
        {
            (option == left_option ? left_tactile_config : right_tactile_config) = value;
        }
    }
    if (!configs_to_check.empty())
    {
        for (const auto& [path, is_left] : configs_to_check)
        {
            plugins::omniglove::TactileConfig::load(std::string(path), is_left);
        }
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
