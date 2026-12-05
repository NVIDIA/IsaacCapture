// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <string>
#include <system_error>

namespace camera_plugin_test_support
{

// An executable a test starts as a process: the one beside the test binary when there is one,
// which is how the tests run on a machine they were copied to, and otherwise the build's.
inline std::string test_executable(const std::string& built)
{
    std::error_code ignored;
    const std::filesystem::path beside =
        std::filesystem::read_symlink("/proc/self/exe", ignored).parent_path() / std::filesystem::path(built).filename();
    return std::filesystem::is_regular_file(beside, ignored) ? beside.string() : built;
}

} // namespace camera_plugin_test_support
