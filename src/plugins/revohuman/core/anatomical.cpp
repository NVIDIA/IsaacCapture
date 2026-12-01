// SPDX-FileCopyrightText: Copyright (c) 2026 BrainCo. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "anatomical.hpp"

#include "hand_points.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace plugins::revohuman
{
namespace
{
using namespace hand_math;

constexpr M kWristAxes{ 0, -1, 0, -1, 0, 0, 0, 0, -1 };
constexpr V kDorsal{ -1, 0, 0 };
constexpr std::array<double, 4> kMetacarpalLengths{ .065, .062, .057, .052 };
constexpr std::array<std::array<SdkPoint, 3>, 4> kLinks{ {
    { kIndexMcp, kIndexPip, kIndexDip },
    { kMiddleMcp, kMiddlePip, kMiddleDip },
    { kRingMcp, kRingPip, kRingDip },
    { kLittleMcp, kLittlePip, kLittleDip },
} };

#include "anatomical_calibration.inc"

M rotation(const RhLinkPose& pose)
{
    M out;
    std::copy_n(pose.r, out.size(), out.begin());
    return out;
}

M about(V axis, double angle)
{
    axis = unit(axis);
    M out{};
    const double c = std::cos(angle), s = std::sin(angle);
    for (int j = 0; j < 3; ++j)
    {
        V basis{};
        basis[j] = 1;
        const V column = add(add(scale(basis, c), scale(cross(axis, basis), s)), scale(axis, dot(axis, basis) * (1 - c)));
        for (int i = 0; i < 3; ++i)
            out[3 * i + j] = column[i];
    }
    return out;
}

double joint_angle(const M& rotation, V axis)
{
    axis = unit(axis);
    const V antisymmetric{ rotation[7] - rotation[5], rotation[2] - rotation[6], rotation[3] - rotation[1] };
    return std::atan2(dot(axis, antisymmetric), rotation[0] + rotation[4] + rotation[8] - 1);
}

} // namespace

const AnatomicalCalibration& anatomical_calibration(Hand hand)
{
    return hand == Hand::Left ? kAnatomicalLeft : kAnatomicalRight;
}

HandJointPoses anatomical_hand_points(Hand hand, const RhHandPoints& sdk)
{
    if (sdk.struct_size != sizeof(RhHandPoints) || sdk.points_version != RH_HAND_POINTS_VERSION ||
        sdk.hand != (hand == Hand::Left ? RH_HAND_LEFT : RH_HAND_RIGHT) || sdk.model != RH_HAND_MODEL_DV1)
        throw std::runtime_error("anatomical-v4 requires the PTV1 SDK hand point set");
    const auto& model = anatomical_calibration(hand);
    HandJointPoses out;
    out.joints.fill(core::Pose(core::Point(0, 0, 0), core::Quaternion(0, 0, 0, 1)));
    out.radii = { .02f,   .02f,   .013f,  .0115f, .0105f, .0085f, .012f,  .011f,  .0095f, .0085f, .0075f, .012f,  .011f,
                  .0095f, .0085f, .0075f, .012f,  .011f,  .0095f, .0085f, .0075f, .012f,  .011f,  .0095f, .0085f, .0075f };
    const M to_palm = transpose(rotation(sdk.points[kPalmLink]));
    if (!(sdk.position_valid_mask & sdk.orientation_valid_mask & (1u << kPalmLink)) || !finite(to_palm))
        return out;
    std::array<M, kGloveJointCount> r;
    for (std::size_t i = 0; i < r.size(); ++i)
    {
        r[i] = mul(to_palm, rotation(sdk.points[i]));
        if (!(sdk.orientation_valid_mask & (1u << i)))
            r[i].fill(std::numeric_limits<double>::quiet_NaN());
    }
    const M to_wrist = transpose(kWristAxes);
    const auto put = [&](std::size_t joint, V at, const M& axes)
    {
        const V p = mv(to_wrist, sub(at, model.wrist));
        const auto q = quaternion(mul(to_wrist, axes));
        if (finite(p))
        {
            out.joints[joint].mutable_position() = core::Point(p[0], p[1], p[2]);
            out.position_valid_mask |= 1u << joint;
        }
        if (finite(q))
        {
            out.joints[joint].mutable_orientation() = core::Quaternion(q[0], q[1], q[2], q[3]);
            out.orientation_valid_mask |= 1u << joint;
        }
    };
    put(core::HandJoint_WRIST, model.wrist, kWristAxes);
    const V wrist_plane{ model.plane_x, model.wrist[1], model.wrist[2] };
    for (std::size_t finger = 0; finger < model.fingers.size(); ++finger)
    {
        const auto& fit = model.fingers[finger];
        const std::size_t proximal = core::HandJoint_INDEX_PROXIMAL + 5 * finger;
        const V base = sub(fit.root, scale(unit(sub(fit.root, wrist_plane)), kMetacarpalLengths[finger]));
        put(proximal - 1, base, frame(sub(base, fit.root), kDorsal));
        if (finger == 1)
            put(core::HandJoint_PALM, scale(add(base, fit.root), .5), kWristAxes);
        V at = fit.root;
        for (std::size_t bone = 0; bone < 3; ++bone)
        {
            const M relative = mul(r[kLinks[finger][bone]], transpose(fit.flat_rotations[bone]));
            const V direction = mv(relative, fit.direction);
            const M axes = frame(scale(direction, -1), mv(relative, kDorsal));
            put(proximal + bone, at, axes);
            at = add(at, scale(direction, fit.lengths[bone]));
            if (bone == 2)
                put(proximal + 3, at, axes);
        }
    }
    const auto& thumb = model.thumb;
    const M cmr_to_mcp = mul(transpose(r[kThumbCmr]), r[kThumbMcp]);
    const double angle = joint_angle(cmr_to_mcp, thumb.mcp_axis);
    const std::array<M, 3> drivers{ mul(r[kThumbCmr], about(thumb.mcp_axis, thumb.alpha * (angle - thumb.flat_mcp_angle))),
                                    r[kThumbPip], r[kThumbDip] };
    V at = thumb.root;
    for (std::size_t bone = 0; bone < 3; ++bone)
    {
        const M relative = mul(drivers[bone], transpose(thumb.flat_rotations[bone]));
        const V direction = mv(relative, mv(thumb.offset, thumb.directions[bone]));
        const M axes = frame(scale(direction, -1), mv(relative, mv(thumb.offset, thumb.dorsal[bone])));
        put(core::HandJoint_THUMB_METACARPAL + bone, at, axes);
        at = add(at, scale(direction, thumb.lengths[bone]));
        if (bone == 2)
            put(core::HandJoint_THUMB_TIP, at, axes);
    }
    return out;
}

} // namespace plugins::revohuman
