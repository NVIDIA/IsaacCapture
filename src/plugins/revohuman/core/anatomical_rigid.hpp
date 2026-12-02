// SPDX-FileCopyrightText: Copyright (c) 2026 BrainCo. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "hand_math.hpp"
#include "inc/revohuman_plugin/types.hpp"

#include <array>
#include <revohuman_fk.h>

namespace plugins::revohuman
{

struct RigidJointCalibration
{
    std::size_t link, joint;
    hand_math::V offset;
    hand_math::M axes;
};

struct RigidHandCalibration
{
    const char* sdk_model_hash;
    std::array<hand_math::V, 2> palm_wrist;
    std::array<hand_math::M, 2> palm_wrist_axes;
    std::array<RigidJointCalibration, 19> joints;
    hand_math::V thumb_root;
    double thumb_length;
    hand_math::V thumb_dorsal;
    double plane_x;
};

const RigidHandCalibration& rigid_hand_calibration(Hand hand);
HandJointPoses rigid_hand_points(Hand hand, const RhHandPoints& points);

} // namespace plugins::revohuman
