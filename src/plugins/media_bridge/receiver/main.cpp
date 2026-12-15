// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "receiver.hpp"

#include <log_bridge/logger.hpp>

#include <csignal>
#include <iostream>
#include <string>

namespace
{
volatile std::sig_atomic_t stopped = 0;

void stop(int)
{
    stopped = 1;
}
}

int main(int argc, char** argv)
{
    if (argc == 2 && std::string(argv[1]) == "--version")
    {
        std::cout << "media_bridge_receiver 0.1.0\n";
        return 0;
    }
    if (argc != 2 || !std::string(argv[1]).starts_with("--config="))
    {
        std::cout << "Usage: media_bridge_receiver --config=PATH\n";
        return argc == 2 && std::string(argv[1]) == "--help" ? 0 : 2;
    }
    try
    {
        const auto settings = plugins::media_bridge::load_settings(std::string(argv[1]).substr(9), true);
        std::signal(SIGINT, stop);
        std::signal(SIGTERM, stop);
        plugins::media_bridge::run_receiver(settings, stopped);
        return 0;
    }
    catch (const std::exception& error)
    {
        isaaccapture::Logger::get("isaaccapture.media_bridge.receiver")->error("{}", error.what());
        return 1;
    }
}
