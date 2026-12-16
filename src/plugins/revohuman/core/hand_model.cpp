// SPDX-FileCopyrightText: Copyright (c) 2026 BrainCo. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/revohuman_plugin/hand_model.hpp"

#include "anatomical.hpp"
#include "hand_math.hpp"
#include "hand_points.hpp"
#include "inc/revohuman_plugin/sdk.hpp"

#include <log_bridge/logger.hpp>
#include <schema/serialized.hpp>
#include <schema/tactile_metadata_generated.h>
#include <schema/tactile_metadata_validation.hpp>
#include <schema/tracker_metadata.hpp>

#include <algorithm>
#include <array>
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

// A new point set or taxel layout version may reorder points or change their rules: recalibrate the mapping first.
static_assert(RH_HAND_POINT_COUNT == 27 && RH_HAND_POINTS_VERSION == 1);
static_assert(RH_TAXEL_LAYOUT_VERSION == 2);

using namespace hand_math;

// WRIST axes, a relabeling of palm_link: OpenXR X = -palm Y, Y = -palm X, Z = -palm Z. Do not aim WRIST at a
// finger: every pose and taxel is expressed in this one fixed basis.
constexpr M kWristAxes{ 0, -1, 0, -1, 0, 0, 0, 0, -1 };

M rotation_of(const RhLinkPose& pose)
{
    M r{};
    std::copy_n(pose.r, 9, r.begin());
    return r;
}

// The OpenXR joint that moves with SDK point @p link; none for the MPR links, the thumb MCP/CMR/CMP, the TIPs and
// palm_link.
std::optional<core::HandJoint> joint_of_link(std::uint32_t link)
{
    switch (link)
    {
    case kIndexMcp:
        return core::HandJoint_INDEX_PROXIMAL;
    case kIndexPip:
        return core::HandJoint_INDEX_INTERMEDIATE;
    case kIndexDip:
        return core::HandJoint_INDEX_DISTAL;
    case kMiddleMcp:
        return core::HandJoint_MIDDLE_PROXIMAL;
    case kMiddlePip:
        return core::HandJoint_MIDDLE_INTERMEDIATE;
    case kMiddleDip:
        return core::HandJoint_MIDDLE_DISTAL;
    case kRingMcp:
        return core::HandJoint_RING_PROXIMAL;
    case kRingPip:
        return core::HandJoint_RING_INTERMEDIATE;
    case kRingDip:
        return core::HandJoint_RING_DISTAL;
    case kLittleMcp:
        return core::HandJoint_LITTLE_PROXIMAL;
    case kLittlePip:
        return core::HandJoint_LITTLE_INTERMEDIATE;
    case kLittleDip:
        return core::HandJoint_LITTLE_DISTAL;
    case kThumbPip:
        return core::HandJoint_THUMB_PROXIMAL;
    case kThumbDip:
        return core::HandJoint_THUMB_DISTAL;
    default:
        return std::nullopt;
    }
}

} // namespace

HandModel::HandModel(const std::string& product_code)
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
    if ((sdk_model_ != RH_HAND_MODEL_DV1 && sdk_model_ != RH_HAND_MODEL_P) || !anatomical_supports_model_hash(sha))
        throw std::runtime_error("the plugin is not calibrated for hand model '" + name + "' (URDF SHA-256 " + sha +
                                 "); use the C SDK release the plugin pins");
    anatomical_calibration(Hand::Left); // completed from the SDK once; fail here rather than on the first frame
    anatomical_calibration(Hand::Right);
    id_ = "anatomical:" + name + ":" + sha;
}

HandJointPoses HandModel::joint_poses(Hand hand,
                                      const std::array<double, kGloveJointCount>& joints_rad,
                                      std::uint32_t joints_valid_mask) const
{
    RhHandPoints sdk = RH_STRUCT_INIT(RhHandPoints);
    if (rh_hand_points(sdk_model_, to_rh(hand), joints_rad.data(), joints_valid_mask, &sdk) != RH_OK)
        throw std::runtime_error("the C SDK cannot compute the hand points: " + sdk_error());
    return anatomical_hand_points(hand, sdk);
}

std::vector<std::uint8_t> HandModel::tactile_metadata(Hand hand, std::uint32_t taxel_count) const
{
    // HandSkeletonRef must reference the injected hand. Keep static metadata within the existing tactile contract.
    const RhHand rh = to_rh(hand);
    const AnatomicalCalibration& calibration = anatomical_calibration(hand);
    RhHandPoints sdk = RH_STRUCT_INIT(RhHandPoints);
    if (rh_hand_points(sdk_model_, rh, calibration.flat_angles.data(), (1u << kGloveJointCount) - 1u, &sdk) != RH_OK)
        throw std::runtime_error("the C SDK cannot compute the hand points: " + sdk_error());
    auto layout = std::make_unique<RhTaxelLayout>(); // About 19 KB: off the stack.
    layout->struct_size = sizeof(RhTaxelLayout);
    if (rh_hand_model_taxel_layout(sdk_model_, rh, taxel_count, layout.get()) != RH_OK)
        throw std::runtime_error("the C SDK has no taxel layout for " + std::to_string(taxel_count) +
                                 " taxels: " + sdk_error());
    isaaccapture::Logger::get("isaaccapture.plugins.revohuman.HandModel")
        ->debug("{}: taxel layout {}", hand_name(hand), sdk_text(layout->source));

    // The binding and the live joints must use the same mapping and wrist reference.
    const RhLinkPose& palm = sdk.points[kPalmLink];
    const M to_wrist = transpose(mul(rotation_of(palm), kWristAxes));

    core::LBST lbs;
    core::HandSkeletonRefT skeleton;
    const HandJointPoses bind = anatomical_hand_points(hand, sdk);
    if ((bind.position_valid_mask & bind.orientation_valid_mask) != (1u << kHandJointCount) - 1u)
        throw std::runtime_error(id_ + " has invalid binding joints");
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
        const V normal = unit(mv(to_wrist, mv(link_rotation, { taxel.n[0], taxel.n[1], taxel.n[2] })));
        // Shortest-arc rotation taking +Z to the outward normal; a half turn about X for -Z.
        const std::array<double, 4> q = 1 + normal[2] >= 1e-12 ?
                                            unit(std::array<double, 4>{ -normal[1], normal[0], 0, 1 + normal[2] }) :
                                            std::array<double, 4>{ 1, 0, 0, 0 };
        // The joint at q* plus the taxel's offset from its link origin, short of the link's bind offset.
        const auto& binds = calibration.taxel_bind;
        const auto bind_of =
            std::find_if(binds.begin(), binds.end(), [&](const AnatomicalTaxelBind& b) { return b.link == taxel.link; });
        if (bind_of == binds.end())
            throw std::runtime_error("anatomical has no bind offset for link " + std::to_string(taxel.link));
        const core::Point& joint_at = bind.joints[*joint].position();
        const V from_link = mv(to_wrist, mv(link_rotation, { taxel.p[0], taxel.p[1], taxel.p[2] }));
        const V p = sub(
            add(V{ joint_at.x(), joint_at.y(), joint_at.z() }, from_link), mv(transpose(kWristAxes), bind_of->offset));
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
