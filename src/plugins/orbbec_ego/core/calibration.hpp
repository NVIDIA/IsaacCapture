// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "inc/ego_camera/calibration.hpp"

#include <libobsensor/ObSensor.hpp>

#include <memory>
#include <stdexcept>
#include <string>

namespace plugins::ego
{
class CalibrationYamlError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

void populate_stereo_calibration_from_yaml(const std::string& yaml, core::OrbbecEgoCalibrationT& calibration);
std::string raw_data(const std::shared_ptr<ob::Device>& device, OBPropertyID id);
} // namespace plugins::ego
