// SPDX-FileCopyrightText: Copyright (c) 2026 BrainCo. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/revohuman_plugin/hand_model.hpp"

#include "anatomical.hpp"
#include "anatomical_rigid.hpp"
#include "hand_math.hpp"
#include "hand_points.hpp"
#include "inc/revohuman_plugin/sdk.hpp"

#include <log_bridge/logger.hpp>
#include <schema/serialized.hpp>
#include <schema/tactile_metadata_generated.h>
#include <schema/tactile_metadata_validation.hpp>
#include <schema/tracker_metadata.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <revohuman_fk.h>
#include <stdexcept>
#include <utility>

namespace plugins
{
namespace revohuman
{
namespace
{

// A new point set or taxel layout version may reorder points or change their rules: refit the mapping first.
static_assert(RH_HAND_POINT_COUNT == 27 && RH_HAND_POINTS_VERSION == 1);
static_assert(RH_TAXEL_LAYOUT_VERSION == 2);

using namespace hand_math;

// Link axes point their -X to the back of the hand on every SDK model.
constexpr V kDorsal{ -1, 0, 0 };
// WRIST axes, a relabeling of palm_link: OpenXR X = -palm Y, Y = -palm X, Z = -palm Z. Do not aim WRIST at a
// finger: every pose and taxel is expressed in this one fixed basis.
constexpr M kWristAxes{ 0, -1, 0, -1, 0, 0, 0, 0, -1 };
const core::Pose kIdentityPose(core::Point(0, 0, 0), core::Quaternion(0, 0, 0, 1));

// Per finger (index, middle, ring, little, thumb): its SDK points and the OpenXR joint at its proximal pad (the
// next three joints follow it). The pad reference uses the axes of pad_axes. The knuckle orients the proximal
// joint and carries the non-thumb pad; the thumb root is constrained along the pad-to-next-joint direction.
struct Finger
{
    SdkPoint dip, pip, knuckle, pad, pad_axes, tip;
    core::HandJoint proximal;
};
constexpr std::array<Finger, 5> kFingers = { {
    { kIndexDip, kIndexPip, kIndexMcp, kIndexMpr, kIndexMpr, kIndexTip, core::HandJoint_INDEX_PROXIMAL },
    { kMiddleDip, kMiddlePip, kMiddleMcp, kMiddleMpr, kMiddleMpr, kMiddleTip, core::HandJoint_MIDDLE_PROXIMAL },
    { kRingDip, kRingPip, kRingMcp, kRingMpr, kRingMpr, kRingTip, core::HandJoint_RING_PROXIMAL },
    { kLittleDip, kLittlePip, kLittleMcp, kLittleMpr, kLittleMpr, kLittleTip, core::HandJoint_LITTLE_PROXIMAL },
    { kThumbDip, kThumbPip, kThumbCmr, kThumbCmp, kThumbCmr, kThumbTip, core::HandJoint_THUMB_METACARPAL },
} };
constexpr std::size_t kThumb = kFingers.size() - 1;
// The placeholders are the non-thumb metacarpals, the OpenXR joint before each proximal: the joints
// kMappedHandMask leaves out.
static_assert(
    []
    {
        std::uint32_t placeholders = 0;
        for (std::size_t i = 0; i < kThumb; ++i)
            placeholders |= 1u << (kFingers[i].proximal - 1);
        return placeholders == (((1u << kHandJointCount) - 1u) & ~kMappedHandMask);
    }());
// Placeholder positions in the PALM basis.
constexpr std::array<V, kThumb> kPlaceholderAt = {
    { { .018, .003, -.055 }, { .005, .002, -.055 }, { -.008, .003, -.055 }, { -.022, .005, -.05 } }
};

#include "hand_fit.inc"

bool fitted_model(const std::string& sha)
{
    return std::find(kFittedModelHashes.begin(), kFittedModelHashes.end(), sha) != kFittedModelHashes.end();
}

V mirrored(V v, bool right)
{
    if (right)
        v[1] = -v[1];
    return v;
}
V position_of(const RhLinkPose& pose)
{
    return { pose.p[0], pose.p[1], pose.p[2] };
}
M rotation_of(const RhLinkPose& pose)
{
    M r{};
    std::copy_n(pose.r, 9, r.begin());
    return r;
}

// The OpenXR points placed by the fitted offsets (hand_fit.inc) in the frames of the SDK link poses, in the WRIST
// frame and oriented from those poses. Invalid SDK quantities are NaN, stay NaN through the arithmetic and keep the
// identity pose; the placeholders are never valid and keep their fitted poses only when @p retain_unmapped is set.
HandJointPoses map_points(Hand hand, const RhHandPoints& sdk, bool retain_unmapped)
{
    const bool right = hand == Hand::Right;
    // The SDK points in palm_link; a TIP is rigid on its finger's DIP link.
    const V palm = position_of(sdk.points[kPalmLink]);
    const M to_palm = transpose(rotation_of(sdk.points[kPalmLink]));
    std::array<V, RH_HAND_POINT_COUNT> p{};
    std::array<M, kGloveJointCount> r{};
    for (std::size_t i = 0; i < p.size(); ++i)
        p[i] = mv(to_palm, sub(position_of(sdk.points[i]), palm));
    for (std::size_t i = 0; i < r.size(); ++i)
        r[i] = mul(to_palm, rotation_of(sdk.points[i]));
    // The PALM axes in palm_link; the right hand mirrors palm Y and OpenXR X.
    M palm_basis = kPalmBasis;
    if (right)
        for (int i : { 0, 4, 5, 6 })
            palm_basis[i] = -palm_basis[i];

    std::array<V, kHandJointCount> points{};
    std::array<M, kHandJointCount> frames{};
    // Offset from the tracker origin, not palm_link.
    points[core::HandJoint_PALM] = add(mv(to_palm, scale(palm, -1)), kPalmPad);
    points[core::HandJoint_WRIST] = kWristPad;
    frames[core::HandJoint_PALM] = palm_basis;
    frames[core::HandJoint_WRIST] = kWristAxes;
    for (std::size_t i = 0; i < kFingers.size(); ++i)
    {
        const Finger& f = kFingers[i];
        const FingerFit& fit = kFingerFits[i];
        const M& driver = r[f.pad_axes];
        const auto shifted = [&](const V& at, const V& offset) { return add(at, mv(driver, mirrored(offset, right))); };
        const V pad = shifted(p[f.pad], fit.proximal_pad);
        points[f.proximal + 1] = shifted(p[f.pip], fit.side);
        points[f.proximal + 2] = shifted(p[f.dip], fit.side);
        points[f.proximal + 3] = shifted(p[f.tip], fit.side);
        const V& next = points[f.proximal + 1];
        points[f.proximal] = i == kThumb ?
                                 sub(next, scale(unit(sub(next, pad)), kThumbMetacarpalLength)) :
                                 add(p[f.knuckle], mv(mul(r[f.knuckle], transpose(driver)), sub(pad, p[f.knuckle])));
        const V tip_dir = unit(sub(p[f.tip], p[f.dip]));
        if (i != kThumb)
        {
            V at = kPlaceholderAt[i];
            if (right)
                at[0] = -at[0];
            points[f.proximal - 1] = add(mv(palm_basis, at), mirrored(fit.placeholder_pad, right));
            frames[f.proximal - 1] = palm_basis;
        }
        frames[f.proximal + 2] = frames[f.proximal + 3] = frame(scale(tip_dir, -1), mv(r[f.dip], kDorsal));
    }
    for (const Finger& f : kFingers)
    {
        frames[f.proximal] = frame(sub(points[f.proximal], points[f.proximal + 1]), mv(r[f.knuckle], kDorsal));
        frames[f.proximal + 1] = frame(sub(points[f.proximal + 1], points[f.proximal + 2]), mv(r[f.pip], kDorsal));
    }
    HandJointPoses out;
    out.joints.fill(kIdentityPose);
    const M inv = transpose(frames[core::HandJoint_WRIST]);
    for (std::size_t i = 0; i < kHandJointCount; ++i)
    {
        const V at = mv(inv, sub(points[i], points[core::HandJoint_WRIST]));
        const auto q = quaternion(mul(inv, frames[i]));
        const std::uint32_t mapped = kMappedHandMask & (1u << i);
        if (finite(at) && (mapped || retain_unmapped))
        {
            out.joints[i].mutable_position() = core::Point(at[0], at[1], at[2]);
            out.position_valid_mask |= mapped;
        }
        if (finite(q) && (mapped || retain_unmapped))
        {
            out.joints[i].mutable_orientation() = core::Quaternion(q[0], q[1], q[2], q[3]);
            out.orientation_valid_mask |= mapped;
        }
    }
    return out;
}

// The OpenXR joint that moves with SDK point @p link; none for the MPR links, the thumb MCP/CMR/CMP, the TIPs and
// palm_link.
std::optional<core::HandJoint> joint_of_link(std::uint32_t link)
{
    for (std::size_t i = 0; i < kFingers.size(); ++i)
    {
        const Finger& f = kFingers[i];
        if (link == f.dip)
            return static_cast<core::HandJoint>(f.proximal + 2);
        if (link == f.pip)
            return static_cast<core::HandJoint>(f.proximal + 1);
        if (link == f.knuckle && i != kThumb)
            return f.proximal;
    }
    return std::nullopt;
}

} // namespace

HandJointPoses map_hand_points(Hand hand, const RhHandPoints& points, bool retain_unmapped)
{
    if (points.struct_size != sizeof(RhHandPoints) || points.points_version != RH_HAND_POINTS_VERSION ||
        points.hand != to_rh(hand))
        throw std::runtime_error("incompatible SDK hand point set");
    return map_points(hand, points, retain_unmapped);
}

HandModel::HandModel(const std::string& product_code, HandMapping mapping) : mapping_(mapping)
{
    if (rh_variant_hand_model(product_code.c_str(), &sdk_model_) != RH_OK)
        throw std::runtime_error("the C SDK has no hand model for product '" + product_code + "': " + sdk_error());
    RhHandModelInfo info = RH_STRUCT_INIT(RhHandModelInfo);
    if (rh_hand_model_info(sdk_model_, &info) != RH_OK)
        throw std::runtime_error("the C SDK cannot describe the hand model of product '" + product_code +
                                 "': " + sdk_error());
    if (info.points_version != RH_HAND_POINTS_VERSION)
        throw std::runtime_error("the C SDK gives hand point set version " + std::to_string(info.points_version) +
                                 " for product '" + product_code + "'; the plugin maps version " +
                                 std::to_string(RH_HAND_POINTS_VERSION));
    const std::string name = sdk_text(info.name);
    const std::string sha = sdk_text(info.urdf_sha256);
    if (!fitted_model(sha))
        throw std::runtime_error("the plugin is not fitted to hand model '" + name + "' (URDF SHA-256 " + sha +
                                 "); use the C SDK release the plugin pins");
    const std::string prefix = mapping == HandMapping::AnatomicalV4      ? "anatomical-v4" :
                               mapping == HandMapping::AnatomicalRigidV5 ? "anatomical-rigid-v5" :
                                                                           "sdk-points";
    if (mapping != HandMapping::Mechanical && sdk_model_ != RH_HAND_MODEL_DV1)
        throw std::runtime_error(prefix + " is calibrated for PTV1, not " + product_code);
    if (mapping == HandMapping::AnatomicalRigidV5 && sha != rigid_hand_calibration(Hand::Left).sdk_model_hash)
        throw std::runtime_error("anatomical-rigid-v5 is not fitted to SDK model hash " + sha);
    id_ = prefix + ":" + name + ":" + sha;
}

HandJointPoses HandModel::joint_poses(Hand hand,
                                      const std::array<double, kGloveJointCount>& joints_rad,
                                      std::uint32_t joints_valid_mask) const
{
    RhHandPoints sdk = RH_STRUCT_INIT(RhHandPoints);
    if (rh_hand_points(sdk_model_, to_rh(hand), joints_rad.data(), joints_valid_mask, &sdk) != RH_OK)
        throw std::runtime_error("the C SDK cannot compute the hand points: " + sdk_error());
    if (mapping_ == HandMapping::AnatomicalRigidV5)
        return rigid_hand_points(hand, sdk);
    return mapping_ == HandMapping::AnatomicalV4 ? anatomical_hand_points(hand, sdk) : map_points(hand, sdk, false);
}

std::vector<std::uint8_t> HandModel::tactile_metadata(Hand hand, std::uint32_t taxel_count) const
{
    // HandSkeletonRef must reference the injected hand. Do not substitute mechanical joints or vary static
    // metadata to encode dynamic corrections; the plugin must stay within the existing tactile contract.
    if (mapping_ == HandMapping::AnatomicalV4)
        throw std::runtime_error(
            "anatomical-v4 tactile requires a dynamic geometry contract; mechanical LBS is incompatible");
    const RhHand rh = to_rh(hand);
    const std::array<double, kGloveJointCount> zero{};
    RhHandPoints sdk = RH_STRUCT_INIT(RhHandPoints);
    if (rh_hand_points(sdk_model_, rh, zero.data(), (1u << kGloveJointCount) - 1u, &sdk) != RH_OK)
        throw std::runtime_error("the C SDK cannot compute the hand points: " + sdk_error());
    auto layout = std::make_unique<RhTaxelLayout>(); // About 19 KB: off the stack.
    layout->struct_size = sizeof(RhTaxelLayout);
    if (rh_hand_model_taxel_layout(sdk_model_, rh, taxel_count, layout.get()) != RH_OK)
        throw std::runtime_error("the C SDK has no taxel layout for " + std::to_string(taxel_count) +
                                 " taxels: " + sdk_error());
    isaaccapture::Logger::get("isaaccapture.plugins.revohuman.HandModel")
        ->debug("{}: taxel layout {}", hand_name(hand), sdk_text(layout->source));

    // The binding and the live joints must use the same mapping and wrist reference.
    const bool rigid = mapping_ == HandMapping::AnatomicalRigidV5;
    const V wrist_pad = rigid ? rigid_hand_calibration(hand).palm_wrist[1] : kWristPad;
    const M wrist_axes = rigid ? rigid_hand_calibration(hand).palm_wrist_axes[1] : kWristAxes;
    const RhLinkPose& palm = sdk.points[kPalmLink];
    const V wrist = add(position_of(palm), mv(rotation_of(palm), wrist_pad));
    const M to_wrist = transpose(mul(rotation_of(palm), wrist_axes));

    core::LBST lbs;
    core::HandSkeletonRefT skeleton;
    const HandJointPoses bind = rigid ? rigid_hand_points(hand, sdk) : map_points(hand, sdk, true);
    if (rigid && (bind.position_valid_mask & bind.orientation_valid_mask) != (1u << kHandJointCount) - 1u)
        throw std::runtime_error("anatomical-rigid-v5 has invalid zero-angle binding joints");
    lbs.segment_bind_poses.assign(bind.joints.begin(), bind.joints.end()); // quaternion() normalizes.
    for (std::size_t i = 0; i < kHandJointCount; ++i)
        skeleton.joint_ids.push_back(static_cast<core::HandJoint>(i));
    for (std::uint32_t i = 0; i < layout->count; ++i)
    {
        const RhTaxel& taxel = layout->taxels[i];
        const std::optional<core::HandJoint> joint = joint_of_link(taxel.link);
        if (!joint)
            throw std::runtime_error("the C SDK puts taxel " + std::to_string(i) + " on link " +
                                     std::to_string(taxel.link) + ", which no OpenXR joint follows");
        const RhLinkPose& link = sdk.points[taxel.link];
        const M link_rotation = rotation_of(link);
        V at = mv(link_rotation, { taxel.p[0], taxel.p[1], taxel.p[2] });
        for (int k = 0; k < 3; ++k)
            at[k] += link.p[k] - wrist[k];
        const V normal = unit(mv(to_wrist, mv(link_rotation, { taxel.n[0], taxel.n[1], taxel.n[2] })));
        // Shortest-arc rotation taking +Z to the outward normal; a half turn about X for -Z.
        const std::array<double, 4> q = 1 + normal[2] >= 1e-12 ?
                                            unit(std::array<double, 4>{ -normal[1], normal[0], 0, 1 + normal[2] }) :
                                            std::array<double, 4>{ 1, 0, 0, 0 };
        const V p = mv(to_wrist, at);
        lbs.taxel_bind_poses.emplace_back(core::Point(p[0], p[1], p[2]), core::Quaternion(q[0], q[1], q[2], q[3]));
        const std::array<std::uint32_t, 4> segments{ static_cast<std::uint32_t>(*joint), 0, 0, 0 };
        const std::array<float, 4> weights{ 1, 0, 0, 0 };
        lbs.taxel_segment_indices.emplace_back(flatbuffers::span<const std::uint32_t, 4>(segments));
        lbs.taxel_segment_weights.emplace_back(flatbuffers::span<const float, 4>(weights));
    }
    core::TactileMetadataT metadata;
    metadata.geometry_mapping.Set(std::move(lbs));
    metadata.segment_source.Set(std::move(skeleton));
    const auto packed = core::pack<core::TactileMetadata>(metadata);
    if (packed.buffer().size() > core::TRACKER_METADATA_MAX_SIZE)
        throw std::runtime_error("TactileMetadata exceeds the tracker metadata cap");
    core::verify_tactile_metadata(*packed);
    return { packed.buffer().begin(), packed.buffer().end() };
}

} // namespace revohuman
} // namespace plugins
