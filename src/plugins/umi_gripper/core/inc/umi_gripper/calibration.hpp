// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <string>

namespace plugins::umi
{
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
