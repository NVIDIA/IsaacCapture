// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/umi_gripper/protocol.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numbers>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

namespace plugins::umi
{
namespace
{
Calibration checked(Calibration c)
{
    if (c.serial.size() != 16 || c.serial.find_first_not_of("0123456789ABCDEF") != std::string::npos ||
        !std::isfinite(c.zero_deg) || std::abs(c.zero_deg) > 360 || !std::isfinite(c.radius_mm) || c.radius_mm <= 0 ||
        c.radius_mm > 1000 || (c.direction != 1 && c.direction != -1))
        throw std::invalid_argument("Invalid gripper serial, zero angle, direction or gear radius");
    return c;
}
} // namespace

Calibration Calibration::load(const std::string& path)
{
    const auto config = YAML::LoadFile(path);
    const auto sign = config["directions"].as<std::string>();
    return checked({ config["gripper_serial"].as<std::string>(), config["distance_zero_angle"].as<double>(),
                     sign == "+" ? 1 :
                     sign == "-" ? -1 :
                                   0,
                     config["gear_radius"].as<double>() });
}

Calibration Calibration::measure(const std::string& serial, double closed, double open, double radius_mm)
{
    const double travel = std::remainder(open - closed, 360.0);
    if (!std::isfinite(travel) || std::abs(travel) < 1 || std::abs(travel) >= 180)
        throw std::invalid_argument("Indistinguishable or ambiguous endpoints; repeat calibration");
    return checked({ serial, closed, travel > 0 ? 1 : -1, radius_mm });
}

void Calibration::save(const std::string& path) const
{
    YAML::Node config;
    config["gripper_serial"] = serial;
    config["distance_zero_angle"] = zero_deg;
    config["directions"] = direction > 0 ? "+" : "-";
    config["gear_radius"] = radius_mm;
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(path);
    out << config << '\n';
    out.close();
}

std::optional<double> Calibration::opening_m(double angle_deg) const
{
    const double delta = direction * std::remainder(angle_deg - zero_deg, 360.0);
    // Allow small closed-stop scatter, but never turn a reversed calibration into a plausible gap.
    if (!std::isfinite(delta) || delta < -0.5 || delta >= 180)
        return std::nullopt;
    return 2 * radius_mm * std::max(0.0, delta) * std::numbers::pi / 180000.0;
}
} // namespace plugins::umi
