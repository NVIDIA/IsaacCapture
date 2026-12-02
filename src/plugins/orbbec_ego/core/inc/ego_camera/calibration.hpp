// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <schema/orbbec_ego_calibration_generated.h>

#include <string>

namespace plugins::ego
{
// Parse the EGO SDK's cam0.T_cam_imu contract, filling only missing IMU extrinsics.
// Throws std::runtime_error on invalid input before applying any fields.
void populate_imu_calibration_from_yaml(const std::string& yaml, core::OrbbecEgoCalibrationT& calibration);
} // namespace plugins::ego
