// SPDX-FileCopyrightText: Copyright (c) 2026 BrainCo. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "hand_points.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <revohuman_plugin/hand_model.hpp>
#include <schema/tactile_metadata_generated.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace plugins::revohuman;
using Catch::Approx;

namespace
{
#include "anatomical_expected.inc"

using P3 = std::array<double, 3>;
using Q4 = std::array<double, 4>;
using M3 = std::array<double, 9>;

constexpr std::uint32_t kAllJoints = (1u << kGloveJointCount) - 1u;
constexpr std::uint32_t kAllHandJoints = (1u << kHandJointCount) - 1u;
constexpr std::array<Hand, 2> kBothHands{ Hand::Left, Hand::Right };

// Every bone of the skeleton: four per finger from the metacarpal base, three for the thumb from the CMC.
const std::vector<std::pair<int, int>> kBones = []
{
    std::vector<std::pair<int, int>> bones;
    for (int proximal : { core::HandJoint_INDEX_PROXIMAL, core::HandJoint_MIDDLE_PROXIMAL,
                          core::HandJoint_RING_PROXIMAL, core::HandJoint_LITTLE_PROXIMAL })
        for (int j = proximal - 1; j < proximal + 3; ++j)
            bones.emplace_back(j, j + 1);
    for (int j = core::HandJoint_THUMB_METACARPAL; j < core::HandJoint_THUMB_TIP; ++j)
        bones.emplace_back(j, j + 1);
    return bones;
}();
// Joints fixed in the hand: WRIST, PALM, the metacarpal bases, the MCPs and the thumb CMC.
constexpr std::array<int, 11> kRoots{ core::HandJoint_WRIST,
                                      core::HandJoint_PALM,
                                      core::HandJoint_INDEX_METACARPAL,
                                      core::HandJoint_MIDDLE_METACARPAL,
                                      core::HandJoint_RING_METACARPAL,
                                      core::HandJoint_LITTLE_METACARPAL,
                                      core::HandJoint_INDEX_PROXIMAL,
                                      core::HandJoint_MIDDLE_PROXIMAL,
                                      core::HandJoint_RING_PROXIMAL,
                                      core::HandJoint_LITTLE_PROXIMAL,
                                      core::HandJoint_THUMB_METACARPAL };

const auto& angles(Hand hand)
{
    return hand == Hand::Left ? kAnatomicalAnglesLeft : kAnatomicalAnglesRight;
}

P3 position(const core::Pose& pose)
{
    return { pose.position().x(), pose.position().y(), pose.position().z() };
}

Q4 orientation(const core::Pose& pose)
{
    return { pose.orientation().x(), pose.orientation().y(), pose.orientation().z(), pose.orientation().w() };
}

double distance(const P3& a, const P3& b)
{
    return std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

M3 matrix(const Q4& q)
{
    const double x = q[0], y = q[1], z = q[2], w = q[3];
    return { 1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w),
             2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
             2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y) };
}

// R(a) R(b)^T v
P3 relative(const Q4& a, const Q4& b, const P3& v)
{
    const M3 ra = matrix(a), rb = matrix(b);
    P3 u{}, out{};
    for (int i = 0; i < 3; ++i)
        u[i] = rb[i] * v[0] + rb[3 + i] * v[1] + rb[6 + i] * v[2];
    for (int i = 0; i < 3; ++i)
        out[i] = ra[3 * i] * u[0] + ra[3 * i + 1] * u[1] + ra[3 * i + 2] * u[2];
    return out;
}

// The reference poses plus more inside and beyond the calibration range: q* + (-0.4 .. 1.4) rad, deterministic.
std::vector<std::array<double, kGloveJointCount>> test_poses(Hand hand)
{
    std::vector<std::array<double, kGloveJointCount>> out(angles(hand).begin(), angles(hand).end());
    for (int n = 0; n < 32; ++n)
    {
        auto q = angles(hand)[0];
        for (std::size_t i = 0; i < q.size(); ++i)
            q[i] += 0.5 + 0.9 * std::sin(1.7 * n + 2.3 * static_cast<double>(i) + 0.4 * n * static_cast<double>(i));
        out.push_back(q);
    }
    return out;
}

} // namespace

TEST_CASE("anatomical: all joints valid, roots fixed, every bone length constant", "[unit]")
{
    const HandModel model("PTV1");
    for (Hand hand : kBothHands)
    {
        const auto first = model.joint_poses(hand, angles(hand)[0], kAllJoints);
        double root_moved = 0, length_changed = 0;
        for (const auto& q : test_poses(hand))
        {
            const auto poses = model.joint_poses(hand, q, kAllJoints);
            REQUIRE(poses.position_valid_mask == kAllHandJoints);
            REQUIRE(poses.orientation_valid_mask == kAllHandJoints);
            for (int j : kRoots)
                root_moved = std::max(root_moved, distance(position(poses.joints[j]), position(first.joints[j])));
            for (const auto& [a, b] : kBones)
            {
                const double now = distance(position(poses.joints[a]), position(poses.joints[b]));
                const double flat = distance(position(first.joints[a]), position(first.joints[b]));
                length_changed = std::max(length_changed, std::abs(now - flat));
            }
        }
        CHECK(root_moved < 1e-6);
        CHECK(length_changed < 1e-6);
    }
}

TEST_CASE("anatomical: at the flat calibration pose the four fingers are straight and coplanar", "[unit]")
{
    const HandModel model("PTV1");
    for (Hand hand : kBothHands)
    {
        const auto poses = model.joint_poses(hand, angles(hand)[0], kAllJoints);
        // OpenXR Y is the palm normal of the WRIST frame (palm_link -X).
        const double plane = position(poses.joints[core::HandJoint_INDEX_PROXIMAL])[1];
        for (int proximal : { core::HandJoint_INDEX_PROXIMAL, core::HandJoint_MIDDLE_PROXIMAL,
                              core::HandJoint_RING_PROXIMAL, core::HandJoint_LITTLE_PROXIMAL })
        {
            double along = 0;
            for (int j = proximal; j < proximal + 3; ++j)
                along += distance(position(poses.joints[j]), position(poses.joints[j + 1]));
            CHECK(distance(position(poses.joints[proximal]), position(poses.joints[proximal + 3])) ==
                  Approx(along).margin(1e-6));
            for (int j = proximal; j <= proximal + 3; ++j)
                CHECK(position(poses.joints[j])[1] == Approx(plane).margin(1e-6));
        }
    }
}

TEST_CASE("anatomical: the compiled mapping matches the numpy reference", "[unit]")
{
    const HandModel model("PTV1");
    for (Hand hand : kBothHands)
    {
        const auto& positions = hand == Hand::Left ? kAnatomicalPositionsLeft : kAnatomicalPositionsRight;
        const auto& orientations = hand == Hand::Left ? kAnatomicalOrientationsLeft : kAnatomicalOrientationsRight;
        double position_error = 0, orientation_error = 0;
        for (std::size_t n = 0; n < kAnatomicalPoses; ++n)
        {
            const auto poses = model.joint_poses(hand, angles(hand)[n], kAllJoints);
            for (std::size_t j = 0; j < kHandJointCount; ++j)
            {
                position_error = std::max(position_error, distance(position(poses.joints[j]), positions[n][j]));
                const Q4 q = orientation(poses.joints[j]);
                double same = 0, flipped = 0;
                for (int k = 0; k < 4; ++k)
                {
                    same = std::max(same, std::abs(q[k] - orientations[n][j][k]));
                    flipped = std::max(flipped, std::abs(q[k] + orientations[n][j][k]));
                }
                orientation_error = std::max(orientation_error, std::min(same, flipped));
            }
        }
        CHECK(position_error < 1e-6);
        CHECK(orientation_error < 1e-5);
    }
}

TEST_CASE("anatomical: TactileMetadata applied with LBS gives the reference taxels", "[unit]")
{
    const HandModel model("PTV1");
    for (Hand hand : kBothHands)
    {
        const auto bytes = model.tactile_metadata(hand, 241);
        const auto* lbs = flatbuffers::GetRoot<core::TactileMetadata>(bytes.data())->geometry_mapping_as_LBS();
        REQUIRE(lbs != nullptr);
        REQUIRE(lbs->segment_bind_poses()->size() == kHandJointCount);
        REQUIRE(lbs->taxel_bind_poses()->size() == 241);
        // Bound at q*: the segments are the joints the plugin injects at q*.
        const auto bind = model.joint_poses(hand, angles(hand)[0], kAllJoints);
        for (std::size_t j = 0; j < kHandJointCount; ++j)
            CHECK(distance(position(*lbs->segment_bind_poses()->Get(j)), position(bind.joints[j])) < 1e-6);
        const auto& expected = hand == Hand::Left ? kAnatomicalTaxelsLeft : kAnatomicalTaxelsRight;
        for (std::size_t n = 0; n < kAnatomicalTaxelPoses.size(); ++n)
        {
            const auto live = model.joint_poses(hand, angles(hand)[kAnatomicalTaxelPoses[n]], kAllJoints);
            double error = 0;
            for (std::uint32_t i = 0; i < 241; ++i)
            {
                REQUIRE(lbs->taxel_segment_weights()->Get(i)->values()->Get(0) == 1.0f);
                const std::uint32_t j = lbs->taxel_segment_indices()->Get(i)->values()->Get(0);
                const core::Pose& b = *lbs->segment_bind_poses()->Get(j);
                const P3 xb = position(*lbs->taxel_bind_poses()->Get(i));
                const P3 pb = position(b), p = position(live.joints[j]);
                const P3 d = relative(
                    orientation(live.joints[j]), orientation(b), { xb[0] - pb[0], xb[1] - pb[1], xb[2] - pb[2] });
                error = std::max(error, distance({ p[0] + d[0], p[1] + d[1], p[2] + d[2] }, expected[n][i]));
            }
            CHECK(error < 2e-5);
        }
    }
}

TEST_CASE("anatomical: an invalid joint invalidates what it moves", "[unit]")
{
    const HandModel model("PTV1");
    const auto& q = angles(Hand::Left)[2];
    const auto index = model.joint_poses(Hand::Left, q, kAllJoints & ~(1u << kIndexDip));
    CHECK((index.orientation_valid_mask & (1u << core::HandJoint_INDEX_DISTAL)) == 0);
    CHECK((index.position_valid_mask & (1u << core::HandJoint_INDEX_DISTAL)) != 0);
    CHECK((index.position_valid_mask & (1u << core::HandJoint_INDEX_TIP)) == 0);
    CHECK((index.position_valid_mask & (1u << core::HandJoint_MIDDLE_TIP)) != 0);
    // The thumb PIP link carries the MCP point the metacarpal aims at: everything past the CMC goes.
    const auto thumb = model.joint_poses(Hand::Left, q, kAllJoints & ~(1u << kThumbPip));
    CHECK((thumb.position_valid_mask & (1u << core::HandJoint_THUMB_METACARPAL)) != 0);
    CHECK((thumb.orientation_valid_mask & (1u << core::HandJoint_THUMB_METACARPAL)) == 0);
    CHECK((thumb.position_valid_mask & (1u << core::HandJoint_THUMB_PROXIMAL)) == 0);
    CHECK((thumb.position_valid_mask & (1u << core::HandJoint_THUMB_TIP)) == 0);
    CHECK((thumb.position_valid_mask & (1u << core::HandJoint_INDEX_TIP)) != 0);
}
