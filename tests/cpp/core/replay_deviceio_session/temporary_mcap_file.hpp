// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <filesystem>
#include <string>
#include <system_error>

#ifdef _WIN32
#    include <process.h>
#else
#    include <unistd.h>
#endif

namespace replay_tests
{

inline std::string get_temp_mcap_path()
{
#ifdef _WIN32
    const auto pid = ::_getpid();
#else
    const auto pid = ::getpid();
#endif
    static std::atomic<unsigned> counter{ 0 };
    const auto filename = "test_replay_" + std::to_string(pid) + "_" + std::to_string(counter++) + ".mcap";
    return (std::filesystem::temp_directory_path() / filename).string();
}

class TempFileCleanup
{
public:
    explicit TempFileCleanup(const std::string& path) : path_(path)
    {
    }

    ~TempFileCleanup() noexcept
    {
        std::error_code error;
        std::filesystem::remove(path_, error);
    }

    TempFileCleanup(const TempFileCleanup&) = delete;
    TempFileCleanup& operator=(const TempFileCleanup&) = delete;

private:
    std::string path_;
};

} // namespace replay_tests
