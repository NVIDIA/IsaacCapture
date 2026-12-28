// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/umi_gripper/calibration.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <numbers>
#include <stdexcept>
#include <system_error>
#include <unistd.h>

#include <yaml-cpp/yaml.h>

namespace plugins::umi
{
namespace
{
constexpr double kMinEndpointTravelDeg = 1.0;
constexpr double kClosedStopToleranceDeg = 0.5;
constexpr double kHalfTurnDeg = 180.0;

YAML::Node required_scalar(const YAML::Node& config, const std::string& field)
{
    const auto value = config[field];
    if (!value || !value.IsScalar())
        throw std::invalid_argument("Calibration field '" + field + "' must be a scalar");
    return value;
}

double read_number(const YAML::Node& config, const std::string& field)
{
    const auto value = required_scalar(config, field);
    try
    {
        return value.as<double>();
    }
    catch (const YAML::BadConversion&)
    {
        throw std::invalid_argument("Invalid calibration '" + field + "' value '" + value.Scalar() +
                                    "'; expected a number");
    }
}
} // namespace

void validate_gear_radius_mm(double radius_mm)
{
    if (!std::isfinite(radius_mm) || radius_mm <= 0 || radius_mm > 1000)
        throw std::invalid_argument("Gear radius must be finite and in the range (0, 1000] mm; got gear_radius=" +
                                    YAML::Node(radius_mm).Scalar());
}

Calibration::Calibration(const std::string& serial, double zero_deg, Direction direction, double radius_mm)
    : serial_(serial), zero_deg_(zero_deg), direction_(direction), radius_mm_(radius_mm)
{
    validate_gear_radius_mm(radius_mm_);
    if (serial_.size() != 16 || serial_.find_first_not_of("0123456789ABCDEF") != std::string::npos)
        throw std::invalid_argument("Invalid gripper_serial '" + serial_ + "'; expected 16 uppercase hex digits");
    if (!std::isfinite(zero_deg_) || std::abs(zero_deg_) > 360)
        throw std::invalid_argument("Invalid distance_zero_angle '" + YAML::Node(zero_deg_).Scalar() +
                                    "'; expected a finite angle in [-360, 360] degrees");
}

Calibration Calibration::load(const std::string& path)
{
    const auto config = YAML::LoadFile(path);
    const auto directions = config["directions"];
    if (!directions || !directions.IsScalar())
        throw std::invalid_argument("Calibration field 'directions' must be '+' or '-'");
    const auto& sign = directions.Scalar();
    if (sign != "+" && sign != "-")
        throw std::invalid_argument("Invalid calibration 'directions' value '" + sign + "'; expected '+' or '-'");
    const auto direction = sign == "+" ? Direction::Increasing : Direction::Decreasing;
    return { required_scalar(config, "gripper_serial").Scalar(), read_number(config, "distance_zero_angle"), direction,
             read_number(config, "gear_radius") };
}

Calibration Calibration::measure(const std::string& serial, double closed, double open, double radius_mm)
{
    const double travel = std::remainder(open - closed, 360.0);
    if (!std::isfinite(travel) || std::abs(travel) < kMinEndpointTravelDeg || std::abs(travel) >= kHalfTurnDeg)
        throw std::invalid_argument("Indistinguishable or ambiguous endpoints; repeat calibration");
    return { serial, closed, travel > 0 ? Direction::Increasing : Direction::Decreasing, radius_mm };
}

void Calibration::save(const std::string& path) const
{
    YAML::Node config;
    config["gripper_serial"] = serial_;
    config["distance_zero_angle"] = zero_deg_;
    config["directions"] = direction_ == Direction::Increasing ? "+" : "-";
    config["gear_radius"] = radius_mm_;
    const auto yaml = YAML::Dump(config) + '\n';
    auto temporary = path + ".XXXXXX";
    const int fd = ::mkstemp(temporary.data());
    if (fd < 0)
        throw std::system_error(errno, std::generic_category(), "Cannot create calibration beside " + path);

    int error = 0;
    size_t written = 0;
    while (written < yaml.size())
    {
        const auto count = ::write(fd, yaml.data() + written, yaml.size() - written);
        if (count < 0 && errno == EINTR)
            continue;
        if (count <= 0)
        {
            error = count < 0 ? errno : EIO;
            break;
        }
        written += static_cast<size_t>(count);
    }
    if (::close(fd) != 0 && !error)
        error = errno;
    // Another calibration may have finished while the operator was measuring the endpoints.
    if (!error && ::link(temporary.c_str(), path.c_str()) != 0)
        error = errno;
    ::unlink(temporary.c_str());
    if (error)
        throw std::system_error(error, std::generic_category(), "Cannot save calibration to " + path);
}

std::optional<double> Calibration::opening_m(double angle_deg) const
{
    const double travel = std::remainder(angle_deg - zero_deg_, 360.0);
    const double delta = direction_ == Direction::Increasing ? travel : -travel;
    // Allow small closed-stop scatter, but never turn a reversed calibration into a plausible gap.
    if (!std::isfinite(delta) || delta < -kClosedStopToleranceDeg || delta >= kHalfTurnDeg)
        return std::nullopt;
    return 2 * radius_mm_ * std::max(0.0, delta) * std::numbers::pi / 180000.0;
}
} // namespace plugins::umi
