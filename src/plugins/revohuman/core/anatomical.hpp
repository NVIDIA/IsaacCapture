// SPDX-FileCopyrightText: Copyright (c) 2026 BrainCo. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "hand_math.hpp"
#include "inc/revohuman_plugin/types.hpp"

#include <array>
#include <revohuman_fk.h>

namespace plugins::revohuman
{

struct AnatomicalFinger
{
    hand_math::V root, direction, lengths;
    std::array<hand_math::M, 3> flat_rotations;
};

struct AnatomicalThumb
{
    hand_math::V root, lengths;
    std::array<hand_math::V, 3> directions, dorsal;
    std::array<hand_math::M, 3> flat_rotations;
    hand_math::M offset;
    hand_math::V mcp_axis;
    double flat_mcp_angle, alpha;
};

struct AnatomicalCalibration
{
    std::array<double, kGloveJointCount> flat_angles;
    std::array<AnatomicalFinger, 4> fingers;
    AnatomicalThumb thumb;
    hand_math::V wrist;
    double plane_x;
};

// The built-in profile was fitted to PTV1 recordings, independently for each hand.
const AnatomicalCalibration& anatomical_calibration(Hand hand);
HandJointPoses anatomical_hand_points(Hand hand, const RhHandPoints& points);

} // namespace plugins::revohuman
