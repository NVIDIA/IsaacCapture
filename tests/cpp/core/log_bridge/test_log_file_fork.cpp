// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The C++ log file written by a process and the children it forks without exec, through the out-of-process emitter
// (local_sinks() reads the environment once per process).

#include "emitter_process.hpp"
#include "remove_on_exit.hpp"

#include <catch2/catch_test_macros.hpp>
#include <sys/wait.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <regex>
#include <set>
#include <string>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <vector>

TEST_CASE("Processes forked without exec write whole, unrepeated records to the shared log file", "[unit]")
{
    constexpr int kChildren = 4;
    constexpr int kCount = 250;
    constexpr int kPadBytes = 6000; // longer than a stdio buffer, which line buffering would split

    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / ("log_bridge_file_fork_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    const log_bridge_test::RemoveOnExit remove_dir{ dir };

    // ISAACCAPTURE_LOG_LEVEL: the console stays quiet; the file takes every level.
    const pid_t emitter =
        log_bridge_test::spawn_emitter({ "ISAACCAPTURE_LOG_DIR=" + dir.string(), "ISAACCAPTURE_LOG_LEVEL=critical" },
                                       { "fork-spin", "isaaccapture.tests.fork_spin", std::to_string(kChildren),
                                         std::to_string(kCount), std::to_string(kPadBytes) });
    REQUIRE(emitter > 0);
    int status = -1;
    bool exited = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!exited && std::chrono::steady_clock::now() < deadline)
    {
        exited = ::waitpid(emitter, &status, WNOHANG) == emitter;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    if (!exited)
    {
        log_bridge_test::kill_and_reap(emitter, status);
    }

    const std::regex record(R"(^\[[0-9-]+ [0-9:.]+\] \[INFO \] \[isaaccapture\.tests\.fork_spin\] )"
                            R"(\[pid:[0-9]+\] fork-spin (parent ready|[0-9]+ [0-9]+)( x{)" +
                            std::to_string(kPadBytes) + "})?$");
    size_t files = 0;
    size_t lines = 0;
    size_t malformed = 0;
    size_t ready = 0;
    std::set<std::string> seen;
    size_t repeated = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir))
    {
        ++files;
        std::ifstream in(entry.path());
        for (std::string line; std::getline(in, line);)
        {
            ++lines;
            std::smatch match;
            if (!std::regex_match(line, match, record))
            {
                ++malformed;
                continue;
            }
            ready += match[1] == "parent ready" ? 1 : 0;
            repeated += seen.insert(match[1]).second ? 0 : 1;
        }
    }
    const size_t expected = 1 + static_cast<size_t>(kChildren + 1) * kCount;
    INFO("files=" << files << " lines=" << lines << "/" << expected << " malformed=" << malformed
                  << " 'parent ready'=" << ready << " repeated=" << repeated);
    CHECK(exited);
    CHECK((WIFEXITED(status) && WEXITSTATUS(status) == 0));
    CHECK(files == 1);
    CHECK(malformed == 0);
    CHECK(ready == 1);
    CHECK(repeated == 0);
    CHECK(lines == expected);
}
