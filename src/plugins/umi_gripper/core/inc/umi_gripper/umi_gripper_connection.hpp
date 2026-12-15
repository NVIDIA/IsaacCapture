// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "calibration.hpp"
#include "serial.hpp"

#include <schema/plugin_device_status_generated.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace plugins::umi
{
struct GripperSample
{
    std::optional<double> opening_m;
    int64_t local_ns;
    int64_t device_ns;
};

struct ConnectionStats
{
    size_t samples;
    size_t rejected;
    size_t duplicates;
    size_t gaps;
    size_t resets;
};

class UmiGripperConnection
{
public:
    using Discover = std::function<decltype(discover)>;

    UmiGripperConnection(Calibration calibration,
                         std::string port,
                         std::function<int64_t()> now_ns,
                         Discover find_device = discover);

    // One serial read can contain several samples. The view is valid until the next poll.
    std::span<const GripperSample> poll();
    std::chrono::nanoseconds retry_delay() const;
    ConnectionStats stats() const;
    const core::PluginDeviceStatusT& status() const
    {
        return status_;
    }

private:
    void open_device();
    void close_device();
    void process_frame(const Frame& frame);
    void set_status(core::PluginDeviceState state, core::PluginDeviceReason reason, std::string error = {});

    Calibration calibration_;
    std::string port_;
    std::function<int64_t()> now_ns_;
    Discover find_device_;
    std::optional<Reader> reader_;
    Clock clock_;
    core::PluginDeviceStatusT status_;
    int64_t next_open_ns_ = 0;
    int64_t sample_deadline_ns_ = 0;
    bool has_sample_ = false;
    size_t sample_count_ = 0;
    size_t rejected_ = 0;
    std::vector<GripperSample> samples_;
};
} // namespace plugins::umi
