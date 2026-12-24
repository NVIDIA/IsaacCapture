// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <umi_gripper/serial_device.hpp>

namespace plugins::umi
{
void calibrate(const Device& device, const std::string& path, double radius_mm);
}
