// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <media_bridge/sender/settings.hpp>

#include <filesystem>
#include <fstream>
#include <unistd.h>

TEST_CASE("Sender accepts launcher arguments", "[settings]")
{
    const auto arguments =
        GENERATE(std::vector<const char*>{ "bridge", "--config=camera.yaml" },
                 std::vector<const char*>{ "bridge", "--plugin-root-id=test", "--config=camera.yaml" },
                 std::vector<const char*>{ "bridge", "--config=camera.yaml", "--plugin-root-id=test" });
    REQUIRE(plugins::media_bridge::config_path(arguments.size(), arguments.data()) == "camera.yaml");
}

TEST_CASE("Sender rejects invalid arguments", "[settings]")
{
    const auto arguments = GENERATE(std::vector<const char*>{ "bridge", "--plugin-root-id=test" },
                                    std::vector<const char*>{ "bridge", "--config=" },
                                    std::vector<const char*>{ "bridge", "--config=camera.yaml", "--config=other.yaml" },
                                    std::vector<const char*>{ "bridge", "--config=camera.yaml", "--unknown" });
    REQUIRE_THROWS_AS(plugins::media_bridge::config_path(arguments.size(), arguments.data()), std::invalid_argument);
}

TEST_CASE("Sender validates camera and encoder settings", "[settings]")
{
    std::string pattern = (std::filesystem::temp_directory_path() / "bridge-settings-XXXXXX").string();
    const auto fd = mkstemp(pattern.data());
    REQUIRE(fd >= 0);
    close(fd);
    struct Cleanup
    {
        std::filesystem::path path;
        ~Cleanup()
        {
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
        }
    } cleanup{ pattern };
    const auto valid = GENERATE(true, false);
    const auto yaml = valid ? GENERATE("cameras: [{group: head}]", "cameras: [{group: head, tracks: [left, right]}]") :
                              GENERATE("cameras: [{group: head}, {group: head}]",
                                       "codec: typo\ncameras: [{group: head}]", "bitrate: 0\ncameras: [{group: head}]");
    std::ofstream(pattern) << "url: tcp://127.0.0.1:17600/a\n" << yaml << '\n';
    CAPTURE(yaml);
    if (valid)
    {
        REQUIRE_NOTHROW(plugins::media_bridge::load_settings(pattern));
    }
    else
    {
        REQUIRE_THROWS(plugins::media_bridge::load_settings(pattern));
    }
}
