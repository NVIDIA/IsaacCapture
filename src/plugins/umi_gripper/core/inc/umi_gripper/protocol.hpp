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
    uint8_t version;
    std::string board;
    int64_t raw_ns;
    double angle_deg;
    std::optional<uint8_t> health;

    bool encoder_healthy() const
    {
        return health == 0;
    }

    bool can_stream_angle() const
    {
        // Code 1 permits a degraded reading, but not a calibration sample.
        return encoder_healthy() || health == 1;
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

// The CLI must validate the gear radius before calibration endpoints exist.
void validate_gear_radius_mm(double radius_mm);

struct Calibration
{
    std::string serial;
    double zero_deg;
    int direction;
    double radius_mm;

    static Calibration load(const std::string& path);
    static Calibration measure(const std::string& serial, double closed, double open, double radius_mm);
    void save(const std::string& path) const;
    std::optional<double> opening_m(double angle_deg) const;
};
} // namespace plugins::umi
