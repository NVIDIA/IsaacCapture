// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "protocol.hpp"

#include <filesystem>
#include <termios.h>

namespace plugins::umi
{
struct Device
{
    std::string path;
    std::string serial;
    std::filesystem::path sys_dev_char_dir = "/sys/dev/char";
};

std::optional<Device> discover(const std::string& port, const std::string& serial);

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
    std::string serial_;
    int fd_;
    termios saved_{};
    Decoder decoder_;
};
} // namespace plugins::umi
