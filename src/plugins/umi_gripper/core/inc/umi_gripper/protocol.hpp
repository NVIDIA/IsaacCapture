// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace plugins::umi
{
struct Frame
{
    static constexpr uint8_t kHealthy = 0;
    static constexpr uint8_t kDegraded = 1;

    uint8_t version;
    std::optional<std::string> board;
    int64_t raw_ns;
    double angle_deg;
    std::optional<uint8_t> health;

    bool encoder_healthy() const
    {
        return health == kHealthy;
    }

    bool can_stream_angle() const
    {
        // Degraded readings are usable for streaming, but not for calibration.
        return encoder_healthy() || health == kDegraded;
    }
};

class Decoder
{
public:
    std::vector<Frame> feed(std::span<const uint8_t> bytes);
    size_t rejected = 0;

private:
    std::vector<uint8_t> pending_;
};

// Device time since boot. A counter wrap continues the epoch; a reset starts another.
class Clock
{
public:
    std::optional<int64_t> observe(const Frame& frame);
    size_t resets = 0;
    size_t gaps = 0;
    size_t duplicates = 0;

private:
    std::optional<int64_t> previous_;
    int64_t epoch_ = 0;
};
} // namespace plugins::umi
