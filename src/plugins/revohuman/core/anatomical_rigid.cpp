// SPDX-FileCopyrightText: Copyright (c) 2026 BrainCo. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "anatomical_rigid.hpp"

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

constexpr V kDorsal{ -1, 0, 0 };

#include "anatomical_rigid_calibration.inc"

V position(const RhLinkPose& pose)
{
    return { pose.p[0], pose.p[1], pose.p[2] };
}

M rotation(const RhLinkPose& pose)
{
    M out;
    std::copy_n(pose.r, out.size(), out.begin());
    return out;
}
} // namespace

const RigidHandCalibration& rigid_hand_calibration(Hand hand)
{
    return hand == Hand::Left ? kRigidV5Left : kRigidV5Right;
}

HandJointPoses rigid_hand_points(Hand hand, const RhHandPoints& sdk)
{
    if (sdk.struct_size != sizeof(RhHandPoints) || sdk.points_version != RH_HAND_POINTS_VERSION ||
        sdk.hand != (hand == Hand::Left ? RH_HAND_LEFT : RH_HAND_RIGHT) || sdk.model != RH_HAND_MODEL_DV1)
        throw std::runtime_error("anatomical-rigid-v5 requires the PTV1 SDK hand point set");
    HandJointPoses out;
    out.joints.fill(core::Pose(core::Point(0, 0, 0), core::Quaternion(0, 0, 0, 1)));
    out.radii = kAnatomicalRadii;
    const V palm = position(sdk.points[kPalmLink]);
    const M to_palm = transpose(rotation(sdk.points[kPalmLink]));
    if (!(sdk.position_valid_mask & sdk.orientation_valid_mask & (1u << kPalmLink)) || !finite(palm) || !finite(to_palm))
        return out;
    std::array<V, kGloveJointCount> p;
    std::array<M, kGloveJointCount> r;
    for (std::size_t i = 0; i < p.size(); ++i)
    {
        p[i] = mv(to_palm, sub(position(sdk.points[i]), palm));
        r[i] = mul(to_palm, rotation(sdk.points[i]));
        if (!(sdk.position_valid_mask & (1u << i)))
            p[i].fill(std::numeric_limits<double>::quiet_NaN());
        if (!(sdk.orientation_valid_mask & (1u << i)))
            r[i].fill(std::numeric_limits<double>::quiet_NaN());
    }
    const auto& model = rigid_hand_calibration(hand);
    std::array<V, kHandJointCount> points{};
    std::array<M, kHandJointCount> frames{};
    std::copy(model.palm_wrist.begin(), model.palm_wrist.end(), points.begin());
    std::copy(model.palm_wrist_axes.begin(), model.palm_wrist_axes.end(), frames.begin());
    for (const auto& joint : model.joints)
    {
        points[joint.joint] = add(p[joint.link], mv(r[joint.link], joint.offset));
        frames[joint.joint] = mul(r[joint.link], joint.axes);
    }
    const V wrist_plane{ model.plane_x, points[1][1], points[1][2] };
    for (std::size_t finger = 0; finger < kAnatomicalMetacarpalLengths.size(); ++finger)
    {
        const std::size_t proximal = core::HandJoint_INDEX_PROXIMAL + 5 * finger;
        const V direction = unit(sub(points[proximal], wrist_plane));
        points[proximal - 1] = sub(points[proximal], scale(direction, kAnatomicalMetacarpalLengths[finger]));
        frames[proximal - 1] = frame(sub(points[proximal - 1], points[proximal]), kDorsal);
    }
    // v5 shares the proximal-to-fixed-anchor length discrepancy across the two root segments.
    // Do not pin this root or normalize the resulting bone lengths: that would change the reviewed mapping.
    const V delta = sub(points[core::HandJoint_THUMB_PROXIMAL], model.thumb_root);
    const double distance = std::sqrt(dot(delta, delta));
    points[core::HandJoint_THUMB_METACARPAL] =
        add(model.thumb_root, scale(unit(delta), .5 * (distance - model.thumb_length)));
    frames[core::HandJoint_THUMB_METACARPAL] =
        frame(sub(points[core::HandJoint_THUMB_METACARPAL], points[core::HandJoint_THUMB_PROXIMAL]),
              mv(r[kThumbCmr], model.thumb_dorsal));
    const M to_wrist = transpose(model.palm_wrist_axes[1]);
    for (std::size_t joint = 0; joint < kHandJointCount; ++joint)
    {
        const V at = mv(to_wrist, sub(points[joint], model.palm_wrist[1]));
        const auto q = quaternion(mul(to_wrist, frames[joint]));
        if (finite(at))
        {
            out.joints[joint].mutable_position() = core::Point(at[0], at[1], at[2]);
            out.position_valid_mask |= 1u << joint;
        }
        if (finite(q))
        {
            out.joints[joint].mutable_orientation() = core::Quaternion(q[0], q[1], q[2], q[3]);
            out.orientation_valid_mask |= 1u << joint;
        }
    }
    return out;
}

} // namespace plugins::revohuman
