// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "protocol.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <termios.h>

namespace plugins::umi
{
struct DiscoveryPaths
{
    std::filesystem::path dev_dir = "/dev";
    std::filesystem::path sys_dev_char_dir = "/sys/dev/char";
};

struct Device
{
    std::string path;
    std::string serial;
    std::filesystem::path sys_dev_char_dir;
};

// Scans skip unrelated devices. An explicit port must match or discovery throws with the reason.
std::optional<Device> discover(const std::optional<std::string>& port,
                               const std::optional<std::string>& serial,
                               const DiscoveryPaths& paths = {});

class Reader
{
public:
    explicit Reader(const Device& device);
    ~Reader();
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;

    // Empty on timeout. A lost connection raises std::system_error; a foreign board ID is fatal.
    std::vector<Frame> read_frames();
    size_t rejected() const
    {
        return decoder_.rejected;
    }

private:
    void check(int rc, const char* action) const;

    std::string path_;
    std::string serial_;
    int fd_;
    termios saved_{};
    Decoder decoder_;
};
} // namespace plugins::umi
