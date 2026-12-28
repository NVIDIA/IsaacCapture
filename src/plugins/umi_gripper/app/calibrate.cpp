// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "calibrate.hpp"

#include <umi_gripper/calibration.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace plugins::umi
{
namespace
{
constexpr auto kEndpointTimeout = std::chrono::seconds(3);
constexpr auto kSettleTime = std::chrono::milliseconds(200);
constexpr size_t kMinEndpointSamples = 60;
constexpr double kMaxEndpointSpreadDeg = 0.5;

double measure_endpoint_angle(const Device& device, const char* pose)
{
    std::cout << "Hold the jaws fully " << pose << " and press Enter. Keep still until prompted." << std::endl;
    std::string line;
    if (!std::getline(std::cin, line))
        throw std::runtime_error("Calibration cancelled");

    Reader reader(device);
    Clock clock;
    using namespace std::chrono;
    const auto start = steady_clock::now();
    std::vector<double> angles;
    while (steady_clock::now() - start < kEndpointTimeout)
    {
        for (const auto& frame : reader.read_frames())
        {
            if (!frame.encoder_healthy() || !clock.observe(frame) || steady_clock::now() - start < kSettleTime)
                continue;
            const auto angle = frame.angle_deg;
            // Center the samples about the first observation before taking the median at 0/360.
            angles.push_back(angles.empty() ? angle : angles.front() + std::remainder(angle - angles.front(), 360.0));
        }
        if (angles.size() >= kMinEndpointSamples)
        {
            std::sort(angles.begin(), angles.end());
            if (angles.back() - angles.front() > kMaxEndpointSpreadDeg)
                throw std::runtime_error("Jaws moved during calibration; repeat while holding still");
            return std::remainder(angles[angles.size() / 2], 360.0);
        }
    }
    throw std::runtime_error("Timed out waiting for healthy UMI samples");
}
} // namespace

void calibrate(const Device& device, const std::string& path, double radius_mm)
{
    if (std::filesystem::exists(path))
        throw std::invalid_argument("Calibration output already exists; choose a new --config path");
    const auto closed = measure_endpoint_angle(device, "closed");
    const auto open = measure_endpoint_angle(device, "open");
    const auto calibration = Calibration::measure(device.serial, closed, open, radius_mm);
    calibration.save(path);
    std::cout << device.serial << ": closed " << closed << " deg, open " << open << " deg, estimated gap "
              << *calibration.opening_m(open) * 1000 << " mm. Saved " << path << std::endl;
}
} // namespace plugins::umi
