// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <media_bridge/settings.hpp>

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unistd.h>

int main()
{
    const auto path = std::filesystem::temp_directory_path() / ("bridge-settings-" + std::to_string(getpid()) + ".yaml");

    struct Cleanup
    {
        std::filesystem::path path;

        ~Cleanup()
        {
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
        }
    } cleanup{ path };

    const auto check = [&](const std::string& yaml, bool receiver, bool valid)
    {
        {
            std::ofstream out(path);
            out << yaml;
        }
        try
        {
            plugins::media_bridge::load_settings(path.string(), receiver);
        }
        catch (const std::exception&)
        {
            if (valid)
            {
                throw;
            }
            return;
        }
        if (!valid)
        {
            throw std::runtime_error("Invalid settings accepted");
        }
    };
    check("url: tcp://127.0.0.1:17600/a\ncameras: [{group: head}]\n", false, true);
    check("url: tcp://127.0.0.1:17600/a\ncameras: [{group: head}]\n", true, false);
    check("url: tcp://127.0.0.1:17600/a\ncameras: [{group: head, tracks: [left, right]}]\n", true, true);
    check("url: tcp://127.0.0.1:17600/a\ncameras: [{group: head}, {group: head}]\n", false, false);
    check("url: tcp://127.0.0.1:17600/a\ncameras: [{group: head, tracks: [left, left]}]\n", true, false);
    check("url: tcp://127.0.0.1:17600/a\ncodec: typo\ncameras: [{group: head}]\n", false, false);
    check("url: tcp://127.0.0.1:17600/a\nbitrate: 0\ncameras: [{group: head}]\n", false, false);
}
