// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// pose_provider_plugin's command-line options, read by running the built plugin.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <sys/wait.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

using Catch::Matchers::ContainsSubstring;

namespace
{

struct PluginRun
{
    int exit_code = -1;
    std::string output; // Its standard output and error together.
};

// Runs the plugin to its end. Each argument is single-quoted for the shell, so none may hold a single quote.
PluginRun run_plugin(const std::vector<std::string>& arguments)
{
    std::string command = std::string("'") + POSE_PROVIDER_PLUGIN + "'";
    for (const std::string& argument : arguments)
    {
        command += " '" + argument + "'";
    }
    command += " 2>&1";
    std::FILE* pipe = ::popen(command.c_str(), "r");
    REQUIRE(pipe != nullptr);
    PluginRun run;
    std::array<char, 4096> buffer{};
    std::size_t read = 0;
    while ((read = std::fread(buffer.data(), 1, buffer.size(), pipe)) > 0)
    {
        run.output.append(buffer.data(), read);
    }
    const int status = ::pclose(pipe);
    run.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return run;
}

} // namespace

TEST_CASE("pose_provider_plugin takes --downscale from 1 to 4 and any --engine-settings", "[unit][pose_provider]")
{
    const auto [downscale, settings] =
        GENERATE(table<std::string, std::string>({ { "1", "" },
                                                   { "2", "image_capacity=8;pose_capacity=32" },
                                                   { "3", "" },
                                                   { "4", "image_capacity=8;pose_capacity=32" } }));
    // The camera source is checked after every option is read.
    const PluginRun run = run_plugin({ "--downscale=" + downscale, "--engine-settings=" + settings });
    CHECK(run.exit_code == 2);
    CHECK_THAT(run.output, ContainsSubstring("pose_provider_plugin: --camera-source=<source> is required\n"));
}

TEST_CASE("pose_provider_plugin refuses any other --downscale, and either option without its value",
          "[unit][pose_provider]")
{
    // The usage printed after the error names both options, so the whole error line is matched.
    for (const std::string value : { "0", "5", "-1", "+2", "2.0", "auto", "", " 2", "4294967298" })
    {
        INFO(value);
        const PluginRun run = run_plugin({ "--downscale=" + value });
        CHECK(run.exit_code == 2);
        CHECK_THAT(run.output, ContainsSubstring("pose_provider_plugin: invalid --downscale '" + value + "'\n"));
    }
    for (const std::string option : { "--downscale", "--engine-settings" })
    {
        INFO(option);
        const PluginRun run = run_plugin({ option });
        CHECK(run.exit_code == 2);
        CHECK_THAT(run.output, ContainsSubstring("pose_provider_plugin: " + option + " takes its value in the form " +
                                                 option + "=<value>\n"));
    }
}
