// SPDX-FileCopyrightText: Copyright (c) 2026 BrainCo. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "hand_math.hpp"
#include "inc/revohuman_plugin/types.hpp"

#include <array>
#include <cstdint>
#include <revohuman_fk.h>
#include <string_view>

namespace plugins::revohuman
{

// Nominal display radii and metacarpal lengths, chosen and not fitted: the radii are display only, the lengths place
// only the METACARPAL and PALM joints (tools/anatomical_fit/README.md).
inline constexpr std::array<float, kHandJointCount> kAnatomicalRadii{
    .02f,   .02f,   .013f,  .0115f, .0105f, .0085f, .012f,  .011f,  .0095f, .0085f, .0075f, .012f,  .011f,
    .0095f, .0085f, .0075f, .012f,  .011f,  .0095f, .0085f, .0075f, .012f,  .011f,  .0095f, .0085f, .0075f
};
inline constexpr std::array<double, 4> kAnatomicalMetacarpalLengths{ .065, .062, .057, .052 };

struct AnatomicalFinger
{
    hand_math::V root, direction, lengths; // fitted
    std::array<hand_math::M, 3> flat_rotations; // SDK MCP, PIP, DIP link rotations at q*
};

// Kinematic thumb: a fixed CMC, then three rigid bones. The metacarpal points from the CMC at the MCP point the
// exo PIP link carries (the CMC is the functional centre of rotation of that point); the proximal phalanx is
// rigid in the PIP link frame, the distal in the DIP link frame. Points in the frame of the named link at q*.
struct AnatomicalThumb
{
    hand_math::V cmc, mcp_in_pip, ip_in_dip, tip_in_dip; // fitted
    double metacarpal_length; // fitted
    // SDK link origins rebuilt from the rotations: CMP origin (palm_link), then each child origin in its parent
    // frame along CMP, CMR, MCP, PIP, DIP.
    hand_math::V cmp_origin;
    std::array<hand_math::V, 4> chain_offsets;
    std::array<hand_math::M, 3> flat_rotations; // SDK CMR, PIP, DIP link rotations at q*
    std::array<hand_math::V, 3> dorsal; // metacarpal, proximal, distal at q*, from the SDK keypoints and DIP link
};

// Taxels on @p link bind to the joint at the base of the bone the link rides, @p offset short of that joint: the
// bound taxel is the joint at q* plus the taxel's offset from its link origin, minus @p offset (palm_link at q*).
struct AnatomicalTaxelBind
{
    std::uint32_t link;
    hand_math::V offset; // fitted
};

// One hand: the fitted constants of anatomical_calibration.inc completed with the geometry of the calibrated SDK
// hand model at q*. tools/anatomical_fit/README.md documents every fitted constant.
struct AnatomicalCalibration
{
    std::array<double, kGloveJointCount> flat_angles; // q*, fitted; also the tactile bind pose
    std::array<AnatomicalFinger, 4> fingers;
    AnatomicalThumb thumb;
    hand_math::V wrist; // SDK wrist keypoint
    double plane_x; // fit parameter
    std::array<AnatomicalTaxelBind, 14> taxel_bind;
};

// Anatomical hand skeleton for PTV1 and P1: fixed roots, constant bone lengths, every bone turned by the exo link
// riding it, with mirror-symmetric left/right geometry.
bool anatomical_supports_model_hash(std::string_view sha);
// Throws std::runtime_error when the C SDK does not give the calibrated hand model or its geometry at q*.
const AnatomicalCalibration& anatomical_calibration(Hand hand);
HandJointPoses anatomical_hand_points(Hand hand, const RhHandPoints& points);

} // namespace plugins::revohuman
