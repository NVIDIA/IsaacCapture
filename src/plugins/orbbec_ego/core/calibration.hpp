// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <libobsensor/ObSensor.hpp>
#include <schema/orbbec_ego_calibration_generated.h>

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

std::shared_ptr<core::OrbbecEgoCameraIntrinsicsT> sdk_intrinsics(const OBCalibrationParam& param, OBSensorType sensor);
std::shared_ptr<core::OrbbecEgoExtrinsicsT> sdk_extrinsics(const OBExtrinsic& extrinsic);

void populate_stereo_calibration_from_yaml(const std::string& yaml, core::OrbbecEgoCalibrationT& calibration);

// Parse the EGO SDK's cam0.T_cam_imu contract, filling only missing IMU extrinsics.
// Throws std::runtime_error on invalid input before applying any fields.
void populate_imu_calibration_from_yaml(const std::string& yaml, core::OrbbecEgoCalibrationT& calibration);

void verify_reconnected_calibration(const core::OrbbecEgoCalibrationT& initial,
                                    const core::OrbbecEgoCalibrationT& current);

std::string raw_data(const std::shared_ptr<ob::Device>& device, OBPropertyID id);
} // namespace plugins::ego
