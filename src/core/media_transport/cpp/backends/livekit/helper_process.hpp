// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <mutex>
#include <string>

namespace core::media_transport
{
struct Connection;

class RtpHelper
{
public:
    RtpHelper(const Connection& connection, const std::string& executable);
    ~RtpHelper();
    RtpHelper(const RtpHelper&) = delete;
    RtpHelper& operator=(const RtpHelper&) = delete;
    bool alive();
    const std::string& socket_path() const
    {
        return socket_path_;
    }

private:
    void stop() noexcept;
    std::mutex mutex_;
    int pid_ = -1;
    int control_ = -1;
    std::string directory_;
    std::string socket_path_;
};

// Shared across transport instances: cameras using one identity must not evict one another.
std::shared_ptr<RtpHelper> acquire_rtp_helper(const Connection&, const std::string& executable = {});
}
