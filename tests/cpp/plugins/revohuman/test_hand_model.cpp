// SPDX-FileCopyrightText: Copyright (c) 2026 BrainCo. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "hand_points.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <revohuman_plugin/hand_model.hpp>
#include <schema/tactile_metadata_generated.h>

#include <array>
#include <cmath>
#include <revohuman_fk.h>
#include <stdexcept>
#include <string>
#include <utility>

using namespace plugins::revohuman;
using Catch::Approx;

namespace
{

constexpr std::uint32_t kAllJoints = (1u << kGloveJointCount) - 1u;
constexpr std::uint32_t kAllHandJoints = (1u << kHandJointCount) - 1u;

std::array<double, kGloveJointCount> bent()
{
    std::array<double, kGloveJointCount> q{};
    for (std::size_t i = 0; i < q.size(); ++i)
        q[i] = 0.05 * static_cast<double>(i % 7);
    return q;
}

std::array<double, 3> position(const core::Pose& pose)
{
    return { pose.position().x(), pose.position().y(), pose.position().z() };
}

std::array<double, 4> orientation(const core::Pose& pose)
{
    return { pose.orientation().x(), pose.orientation().y(), pose.orientation().z(), pose.orientation().w() };
}

} // namespace

TEST_CASE("hand model: products the SDK knows map onto the calibrated anatomical model", "[unit]")
{
    CHECK_NOTHROW(HandModel("PTV1"));
    CHECK_NOTHROW(HandModel("P1"));
    CHECK(HandModel("PTV1").id().rfind("anatomical:", 0) == 0);
    CHECK(HandModel("P1").id().rfind("anatomical:", 0) == 0);
    CHECK_THROWS_AS(HandModel("auto"), std::runtime_error);
}

TEST_CASE("hand points: the SDK names its points in SdkPoint order", "[unit]")
{
    const std::array<std::pair<SdkPoint, const char*>, RH_HAND_POINT_COUNT> expected = { {
        { kIndexDip, "index_DIP_Link" },   { kIndexPip, "index_PIP_Link" },   { kIndexMcp, "index_MCP_Link" },
        { kIndexMpr, "index_MPR_Link" },   { kMiddleDip, "middle_DIP_Link" }, { kMiddlePip, "middle_PIP_Link" },
        { kMiddleMcp, "middle_MCP_Link" }, { kMiddleMpr, "middle_MPR_Link" }, { kRingDip, "ring_DIP_Link" },
        { kRingPip, "ring_PIP_Link" },     { kRingMcp, "ring_MCP_Link" },     { kRingMpr, "ring_MPR_Link" },
        { kLittleDip, "little_DIP_Link" }, { kLittlePip, "little_PIP_Link" }, { kLittleMcp, "little_MCP_Link" },
        { kLittleMpr, "little_MPR_Link" }, { kThumbDip, "thumb_DIP_Link" },   { kThumbPip, "thumb_PIP_Link" },
        { kThumbMcp, "thumb_MCP_Link" },   { kThumbCmr, "thumb_CMR_Link" },   { kThumbCmp, "thumb_CMP_Link" },
        { kIndexTip, "index_TIP" },        { kMiddleTip, "middle_TIP" },      { kRingTip, "ring_TIP" },
        { kLittleTip, "little_TIP" },      { kThumbTip, "thumb_TIP" },        { kPalmLink, "palm_link" },
    } };
    for (const auto& [point, name] : expected)
    {
        char buf[64];
        REQUIRE(rh_hand_point_name(RH_HAND_LEFT, point, buf, sizeof(buf)) > 0);
        CHECK(std::string(buf) == std::string("left_") + name);
    }
}

TEST_CASE("hand model: WRIST is the origin and all 26 OpenXR joints are valid on PTV1 and P1", "[unit]")
{
    for (const char* product : { "PTV1", "P1" })
    {
        const auto poses = HandModel(product).joint_poses(Hand::Left, bent(), kAllJoints);
        CHECK(poses.position_valid_mask == kAllHandJoints);
        CHECK(poses.orientation_valid_mask == kAllHandJoints);
        for (double v : position(poses.joints[core::HandJoint_WRIST]))
            CHECK(v == Approx(0).margin(1e-12));
        CHECK(std::abs(orientation(poses.joints[core::HandJoint_WRIST])[3]) == Approx(1).margin(1e-12));
        for (const core::Pose& joint : poses.joints)
        {
            const auto p = position(joint);
            const auto q = orientation(joint);
            CHECK(std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) == Approx(1).margin(1e-6));
            CHECK(std::hypot(p[0], p[1], p[2]) < 0.25);
        }
    }
}

TEST_CASE("hand model: P1 and PTV1 share the same anatomical joint output", "[unit]")
{
    const HandModel ptv1("PTV1");
    const HandModel p1("P1");
    for (Hand hand : { Hand::Left, Hand::Right })
    {
        const auto a = ptv1.joint_poses(hand, bent(), kAllJoints);
        const auto b = p1.joint_poses(hand, bent(), kAllJoints);
        CHECK(a.position_valid_mask == b.position_valid_mask);
        CHECK(a.orientation_valid_mask == b.orientation_valid_mask);
        for (std::size_t j = 0; j < kHandJointCount; ++j)
        {
            const auto pa = position(a.joints[j]), pb = position(b.joints[j]);
            for (int k = 0; k < 3; ++k)
                CHECK(pa[k] == Approx(pb[k]).margin(1e-6));
        }
    }
}

TEST_CASE("hand model: an invalid joint invalidates what it moves", "[unit]")
{
    // The index DIP moves the index distal orientation and tip pose.
    const auto poses = HandModel("PTV1").joint_poses(Hand::Left, bent(), kAllJoints & ~(1u << kIndexDip));
    CHECK((poses.orientation_valid_mask & (1u << core::HandJoint_INDEX_DISTAL)) == 0);
    CHECK((poses.position_valid_mask & (1u << core::HandJoint_INDEX_TIP)) == 0);
    CHECK((poses.orientation_valid_mask & (1u << core::HandJoint_INDEX_TIP)) == 0);
    CHECK((poses.orientation_valid_mask & (1u << core::HandJoint_MIDDLE_PROXIMAL)) != 0);
}

TEST_CASE("hand model: TactileMetadata binds every taxel rigidly to one joint", "[unit]")
{
    const auto bytes = HandModel("PTV1").tactile_metadata(Hand::Right, 241);
    const auto* metadata = flatbuffers::GetRoot<core::TactileMetadata>(bytes.data());
    const auto* lbs = metadata->geometry_mapping_as_LBS();
    REQUIRE(lbs != nullptr);
    CHECK(lbs->segment_bind_poses()->size() == kHandJointCount);
    CHECK(lbs->taxel_bind_poses()->size() == 241);
    for (const auto* weights : *lbs->taxel_segment_weights())
        CHECK(weights->values()->Get(0) == 1.0f);

    CHECK_THROWS_AS(HandModel("PTV1").tactile_metadata(Hand::Right, 240), std::runtime_error);
    CHECK_THROWS_AS(HandModel("P1").tactile_metadata(Hand::Right, 241), std::runtime_error);
}
