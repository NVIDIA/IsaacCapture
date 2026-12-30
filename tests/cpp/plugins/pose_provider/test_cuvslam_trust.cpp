// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The cuVSLAM adapter's settings on hand-written text, its trust rules and map-correction check on hand-written
// covariances, poses and landmark counts, and its anchoring. Needs no GPU.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <pose_engine_cuvslam_trust/cuvslam_settings.hpp>
#include <pose_engine_cuvslam_trust/cuvslam_trust.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace pose_provider;
using cuvslam_detail::compose;
using cuvslam_detail::relative;

namespace
{

constexpr int kStartupGroups = 15;
constexpr int64_t kMs = 1'000'000;
// A map offset, T_slam * inverse(T_odometry), as map corrections might leave it: turned 90 degrees about Y and moved
// by (5, -1, 2).
constexpr Transform kMap{ { 5.0, -1.0, 2.0 }, { 0.0, std::numbers::sqrt2 / 2, 0.0, std::numbers::sqrt2 / 2 } };

// x, y and z variances in m^2, and one variance in rad^2 for each rotation.
CuvslamCovariance covariance(float x, float y, float z, float rotation)
{
    CuvslamCovariance result{};
    result[0] = x;
    result[7] = y;
    result[14] = z;
    result[21] = rotation;
    result[28] = rotation;
    result[35] = rotation;
    return result;
}

// cuVSLAM's "no estimate yet" value with, at each diagonal position in turn, a negative, NaN or infinite term.
std::vector<CuvslamCovariance> invalid_diagonals()
{
    std::vector<CuvslamCovariance> result;
    for (std::size_t i = 0; i < 6; ++i)
    {
        for (float term : { -1e-6F, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity() })
        {
            result.push_back(covariance(1, 1, 1, 1));
            result.back()[i * 7] = term;
        }
    }
    return result;
}

// The identity with, at each of its seven components in turn, a NaN or an infinity.
std::vector<Transform> non_finite_poses()
{
    std::vector<Transform> result;
    for (std::size_t i = 0; i < 7; ++i)
    {
        for (double term : { std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
                             -std::numeric_limits<double>::infinity() })
        {
            result.emplace_back();
            (i < 3 ? result.back().translation_m[i] : result.back().rotation_xyzw[i - 3]) = term;
        }
    }
    return result;
}

// After kStartupGroups - 1 trusted groups, @p untrusted with @p pose, @p landmarks and SLAM's pose @p slam restarts the
// count, so Tracking starts kStartupGroups later.
void check_restart(const CuvslamCovariance* untrusted,
                   const Transform& pose = {},
                   std::size_t landmarks = 1,
                   const Transform* slam = nullptr)
{
    const CuvslamCovariance prior = covariance(1, 1, 1, 1);
    CuvslamTrust trust;
    for (int i = 1; i < kStartupGroups; ++i)
    {
        REQUIRE(trust.next(&prior) == CuvslamTrustStep::Hold);
    }
    CHECK(trust.next(untrusted, pose, 0, landmarks, slam) == CuvslamTrustStep::Restart);
    for (int i = 1; i < kStartupGroups; ++i)
    {
        CHECK(trust.next(&prior) == CuvslamTrustStep::Hold);
    }
    CHECK(trust.next(&prior) == CuvslamTrustStep::Anchor);
}

// A trust whose first Tracking pose was the identity, at time 0, with SLAM's pose @p slam on each group.
CuvslamTrust anchored(const Transform* slam = nullptr)
{
    const CuvslamCovariance prior = covariance(1, 1, 1, 1);
    CuvslamTrust trust;
    for (int i = 1; i < kStartupGroups; ++i)
    {
        REQUIRE(trust.next(&prior, {}, 0, 1, slam) == CuvslamTrustStep::Hold);
    }
    REQUIRE(trust.next(&prior, {}, 0, 1, slam) == CuvslamTrustStep::Anchor);
    return trust;
}

// The identity moved @p meters along X and turned @p degrees about Z.
Transform moved(double meters, double degrees)
{
    const double half = degrees * std::numbers::pi / 360.0;
    return Transform{ { meters, 0.0, 0.0 }, { 0.0, 0.0, std::sin(half), std::cos(half) } };
}

} // namespace

TEST_CASE("The cuVSLAM adapter's settings are key=value entries separated by semicolons or newlines",
          "[unit][pose_provider]")
{
    CuvslamSettings settings{ .mode = CuvslamMode::Slam, .image_capacity = 7, .pose_capacity = 9 };
    CHECK(parse_cuvslam_settings("", settings).empty());
    CHECK(settings.mode == CuvslamMode::Odometry);
    CHECK(settings.image_capacity == 2);
    CHECK(settings.pose_capacity == 16);

    CHECK(parse_cuvslam_settings(" image_capacity = 8 ;\n\npose_capacity=32\n", settings).empty());
    CHECK(settings.image_capacity == 8);
    CHECK(settings.pose_capacity == 32);

    CHECK(parse_cuvslam_settings("mode=slam", settings).empty());
    CHECK(settings.mode == CuvslamMode::Slam);
    CHECK(parse_cuvslam_settings("mode=odometry", settings).empty());
    CHECK(settings.mode == CuvslamMode::Odometry);
}

TEST_CASE("The cuVSLAM adapter rejects settings it cannot use and keeps the previous ones", "[unit][pose_provider]")
{
    const std::vector<std::pair<std::string, std::string>> rejected{
        { "image_capacity=0", "cuVSLAM settings: 'image_capacity' needs a positive integer" },
        { "pose_capacity=-1", "cuVSLAM settings: 'pose_capacity' needs a positive integer" },
        { "pose_capacity=2x", "cuVSLAM settings: 'pose_capacity' needs a positive integer" },
        { "queue_depth=3", "cuVSLAM settings: unknown key 'queue_depth'" },
        { "image_capacity", "cuVSLAM settings: expected key=value, got 'image_capacity'" },
        { "image_capacity=4;pose_capacity=0", "cuVSLAM settings: 'pose_capacity' needs a positive integer" },
        { "mode=SLAM", "cuVSLAM settings: 'mode' needs odometry or slam" },
        { "mode=", "cuVSLAM settings: 'mode' needs odometry or slam" },
        { "Mode=slam", "cuVSLAM settings: unknown key 'Mode'" },
        { "mode=slam;image_capacity=0", "cuVSLAM settings: 'image_capacity' needs a positive integer" },
    };
    for (const auto& [text, reason] : rejected)
    {
        INFO(text);
        CuvslamSettings settings{ .image_capacity = 7, .pose_capacity = 9 };
        CHECK(parse_cuvslam_settings(text, settings) == reason);
        CHECK(settings.mode == CuvslamMode::Odometry);
        CHECK(settings.image_capacity == 7);
        CHECK(settings.pose_capacity == 9);
    }
}

TEST_CASE("The cuVSLAM adapter reports its mode and capacities, defaults too, with SLAM's fixed values in SLAM mode",
          "[unit][pose_provider]")
{
    const std::string slam_fixed = ";slam_execution=async;max_map_size=40;throttling_time_ms=1000";
    const std::vector<std::pair<std::string, std::string>> reported{
        { "", "mode=odometry;image_capacity=2;pose_capacity=16" },
        { "mode=odometry", "mode=odometry;image_capacity=2;pose_capacity=16" },
        { "mode=slam", "mode=slam;image_capacity=2;pose_capacity=16" + slam_fixed },
        { "image_capacity=8;pose_capacity=32", "mode=odometry;image_capacity=8;pose_capacity=32" },
        { " pose_capacity = 32 ;\nmode=slam;image_capacity=8",
          "mode=slam;image_capacity=8;pose_capacity=32" + slam_fixed },
    };
    for (const auto& [text, report] : reported)
    {
        INFO(text);
        CuvslamSettings settings;
        REQUIRE(parse_cuvslam_settings(text, settings).empty());
        CHECK(format_cuvslam_settings(settings) == report);
    }
}

TEST_CASE("The cuVSLAM adapter starts Tracking at the 15th consecutive trusted group", "[unit][pose_provider]")
{
    CuvslamCovariance correlated = covariance(1, 1, 1, 1);
    correlated[1] = -0.5F;
    correlated[6] = -0.5F;
    const std::vector<CuvslamCovariance> trusted{
        covariance(1, 1, 1, 1), // The "no estimate yet" value.
        covariance(10, 10, 4.99F, 1), // x, y and z just under 25 m^2,
        covariance(10, 10, 5, 1), // and exactly 25 m^2.
        covariance(1, 1, 1, 1000), // Rotation is not bounded.
        correlated, // Off the diagonal, a negative term is a correlation.
    };
    for (const CuvslamCovariance& group : trusted)
    {
        CuvslamTrust trust;
        for (int i = 1; i < kStartupGroups; ++i)
        {
            CHECK(trust.next(&group) == CuvslamTrustStep::Hold);
        }
        CHECK(trust.next(&group) == CuvslamTrustStep::Anchor);
        CHECK(trust.next(&group) == CuvslamTrustStep::Track);
    }
}

TEST_CASE("A group that fails the cuVSLAM adapter's start-up check restarts the count", "[unit][pose_provider]")
{
    check_restart(nullptr);
    const CuvslamCovariance over = covariance(10, 10, 5.01F, 1); // x, y and z just over 25 m^2.
    check_restart(&over);
    const CuvslamCovariance zero{};
    check_restart(&zero);
    for (const CuvslamCovariance& invalid : invalid_diagonals())
    {
        check_restart(&invalid);
    }
    const CuvslamCovariance prior = covariance(1, 1, 1, 1);
    for (const Transform& pose : non_finite_poses())
    {
        check_restart(&prior, pose);
        check_restart(&prior, {}, 1, &pose); // As SLAM's pose.
    }
    check_restart(&prior, {}, 0);
}

TEST_CASE("Once Tracking the cuVSLAM adapter fails the run on a missing or non-finite pose or an invalid or all-zero diagonal",
          "[unit][pose_provider]")
{
    const CuvslamCovariance prior = covariance(1, 1, 1, 1);
    CuvslamTrust trust;
    for (int i = 1; i < kStartupGroups; ++i)
    {
        REQUIRE(trust.next(&prior) == CuvslamTrustStep::Hold);
    }
    REQUIRE(trust.next(&prior) == CuvslamTrustStep::Anchor);

    // The "no estimate yet" value far from cuVSLAM's origin: far over the start-up bound, and still Tracking.
    const CuvslamCovariance far = covariance(5000, 5000, 5000, 1);
    CHECK(trust.next(&far) == CuvslamTrustStep::Track);
    for (std::size_t i = 0; i < 6; ++i)
    {
        CuvslamCovariance one_zero = prior;
        one_zero[i * 7] = 0.0F;
        CHECK(trust.next(&one_zero) == CuvslamTrustStep::Track);
        CuvslamCovariance one_nonzero{};
        one_nonzero[i * 7] = 1.0F;
        CHECK(trust.next(&one_nonzero) == CuvslamTrustStep::Track);
    }
    CHECK(trust.next(nullptr) == CuvslamTrustStep::Fail);
    for (const CuvslamCovariance& invalid : invalid_diagonals())
    {
        CHECK(trust.next(&invalid) == CuvslamTrustStep::Fail);
    }
    const CuvslamCovariance zero{};
    CHECK(trust.next(&zero) == CuvslamTrustStep::FailZeroCovariance);
    // With SLAM's pose too, as in SLAM mode.
    CHECK(trust.next(&invalid_diagonals().front(), {}, 0, 1, &kMap) == CuvslamTrustStep::Fail);
    CHECK(trust.next(&zero, {}, 0, 1, &kMap) == CuvslamTrustStep::FailZeroCovariance);
    for (const Transform& pose : non_finite_poses())
    {
        CHECK(trust.next(&prior, pose) == CuvslamTrustStep::FailNonFinitePose);
        CHECK(trust.next(&prior, {}, 0, 1, &pose) == CuvslamTrustStep::FailNonFinitePose); // As SLAM's pose.
    }
    // A missing pose or an invalid diagonal comes first.
    CHECK(trust.next(nullptr, non_finite_poses().front()) == CuvslamTrustStep::Fail);
    CHECK(trust.next(&invalid_diagonals().front(), non_finite_poses().front()) == CuvslamTrustStep::Fail);
}

TEST_CASE("An all-zero diagonal counts toward the cuVSLAM adapter's start-up only as a fresh odometry's first group",
          "[unit][pose_provider]")
{
    const CuvslamCovariance zero{};
    const CuvslamCovariance prior = covariance(1, 1, 1, 1);
    CHECK(CuvslamTrust{}.next(&zero, {}, 0, 0) == CuvslamTrustStep::Restart); // Unless it has no landmarks.
    CuvslamTrust trust;
    CHECK(trust.next(&zero) == CuvslamTrustStep::Hold);
    for (int i = 2; i < kStartupGroups; ++i)
    {
        CHECK(trust.next(&prior) == CuvslamTrustStep::Hold);
    }
    CHECK(trust.next(&prior) == CuvslamTrustStep::Anchor);

    CuvslamTrust restarted;
    CHECK(restarted.next(&zero) == CuvslamTrustStep::Hold);
    CHECK(restarted.next(&zero) == CuvslamTrustStep::Restart);
    CHECK(restarted.next(&zero) == CuvslamTrustStep::Hold);
    for (int i = 2; i < kStartupGroups; ++i)
    {
        CHECK(restarted.next(&prior) == CuvslamTrustStep::Hold);
    }
    CHECK(restarted.next(&prior) == CuvslamTrustStep::Anchor);
}

TEST_CASE("Once Tracking the cuVSLAM adapter fails the run on a step faster than a camera can move",
          "[unit][pose_provider]")
{
    const CuvslamCovariance prior = covariance(1, 1, 1, 1);

    SECTION("measured motion passes")
    {
        CuvslamTrust trust = anchored();
        CHECK(trust.next(&prior, moved(0.0484, 0), 17 * kMs) == CuvslamTrustStep::Track); // 2.9 m/s at 60 Hz
        CHECK(trust.next(&prior, moved(0.0484 + 0.193, 0), 50 * kMs) == CuvslamTrustStep::Track); // 5.8 m/s glitch
        CHECK(trust.next(&prior, moved(0.2414, 6.76), 67 * kMs) == CuvslamTrustStep::Track); // a 405 deg/s turn
    }
    SECTION("the limits are 7 m/s and 1000 deg/s")
    {
        CHECK(anchored().next(&prior, moved(0.2277, 0), 33 * kMs) == CuvslamTrustStep::Track); // 6.9 m/s
        CHECK(anchored().next(&prior, moved(0.2343, 0), 33 * kMs) == CuvslamTrustStep::FailJump); // 7.1 m/s
        CHECK(anchored().next(&prior, moved(0, 32.67), 33 * kMs) == CuvslamTrustStep::Track); // 990 deg/s
        CHECK(anchored().next(&prior, moved(0, 33.33), 33 * kMs) == CuvslamTrustStep::FailJump); // 1010 deg/s
    }
    SECTION("jumps fail the run")
    {
        CHECK(anchored().next(&prior, moved(0.972, 0), 33 * kMs) == CuvslamTrustStep::FailJump); // 29 m/s
        CHECK(anchored().next(&prior, moved(0, 70.4), 33 * kMs) == CuvslamTrustStep::FailJump);
        const Transform follows = compose(kMap, moved(0.972, 0)); // SLAM's pose, moved with the odometry.
        CHECK(anchored(&kMap).next(&prior, moved(0.972, 0), 33 * kMs, 1, &follows) == CuvslamTrustStep::FailJump);
    }
    SECTION("a step under 5 ms counts as 5 ms")
    {
        CuvslamTrust trust = anchored();
        CHECK(trust.next(&prior, moved(0.01, 0), 1 * kMs) == CuvslamTrustStep::Track); // 2 m/s, not 10
        CHECK(trust.next(&prior, moved(0.01, 0), 1 * kMs) == CuvslamTrustStep::Track); // the same time again
    }
    SECTION("each step is measured from the previous Tracking pose")
    {
        CuvslamTrust trust = anchored();
        REQUIRE(trust.next(&prior, moved(0.2, 0), 33 * kMs) == CuvslamTrustStep::Track);
        // Back at the anchor 1 ms later: slow from the anchor, 40 m/s from the previous pose.
        CHECK(trust.next(&prior, moved(0, 0), 34 * kMs) == CuvslamTrustStep::FailJump);
    }
    SECTION("start-up poses are not checked")
    {
        CuvslamTrust trust;
        for (int i = 1; i < kStartupGroups; ++i)
        {
            REQUIRE(trust.next(&prior, moved(100.0 * i, 90), i * kMs) == CuvslamTrustStep::Hold);
        }
        CHECK(trust.next(&prior, moved(5000, 180), kStartupGroups * kMs) == CuvslamTrustStep::Anchor);
        CHECK(trust.next(&prior, moved(5000.1, 180), (kStartupGroups + 33) * kMs) == CuvslamTrustStep::Track);
    }
}

TEST_CASE("Once Tracking the cuVSLAM adapter fails the run on a step longer than its odometry can bridge",
          "[unit][pose_provider]")
{
    constexpr int64_t kMaxStep = 125 * kMs;
    const CuvslamCovariance prior = covariance(1, 1, 1, 1);

    SECTION("the limit is 125 ms")
    {
        CHECK(anchored().next(&prior, {}, kMaxStep) == CuvslamTrustStep::Track);
    }
    SECTION("a longer step fails with the pose unchanged and a normal covariance")
    {
        CuvslamTrust trust = anchored();
        CHECK(trust.next(&prior, {}, kMaxStep + 1) == CuvslamTrustStep::FailGap);
        CHECK(trust.last_time_ns() == 0);
    }
    SECTION("the gap is named before a missing pose")
    {
        CHECK(anchored().next(nullptr, {}, kMaxStep + 1) == CuvslamTrustStep::FailGap);
    }
    SECTION("each step is measured from the previous group")
    {
        CuvslamTrust trust = anchored();
        CHECK(trust.next(&prior, {}, kMaxStep * 4 / 5) == CuvslamTrustStep::Track);
        CHECK(trust.next(&prior, {}, kMaxStep * 8 / 5) == CuvslamTrustStep::Track);
    }
    SECTION("start-up steps are not checked")
    {
        CuvslamTrust trust;
        for (int i = 1; i < kStartupGroups; ++i)
        {
            REQUIRE(trust.next(&prior) == CuvslamTrustStep::Hold);
        }
        CHECK(trust.next(&prior, {}, 1000 * kMs) == CuvslamTrustStep::Anchor);
        CHECK(trust.next(&prior, {}, 1033 * kMs) == CuvslamTrustStep::Track);
    }
}

TEST_CASE("Once Tracking the cuVSLAM adapter fails the run on a pose with no landmarks", "[unit][pose_provider]")
{
    const CuvslamCovariance prior = covariance(1, 1, 1, 1);

    SECTION("one landmark is enough")
    {
        CHECK(anchored().next(&prior, {}, 33 * kMs, 1) == CuvslamTrustStep::Track);
    }
    SECTION("none fails with the pose unchanged and a normal covariance")
    {
        CHECK(anchored().next(&prior, {}, 33 * kMs, 0) == CuvslamTrustStep::FailNoLandmarks);
    }
    SECTION("a gap, a missing pose, an invalid diagonal, a non-finite pose and an all-zero diagonal come first")
    {
        const CuvslamCovariance zero{};
        CHECK(anchored().next(&prior, {}, CuvslamTrust::kMaxStepNs + 1, 0) == CuvslamTrustStep::FailGap);
        CHECK(anchored().next(nullptr, {}, 33 * kMs, 0) == CuvslamTrustStep::Fail);
        CHECK(anchored().next(&invalid_diagonals().front(), {}, 33 * kMs, 0) == CuvslamTrustStep::Fail);
        CHECK(anchored().next(&prior, non_finite_poses().front(), 33 * kMs, 0) == CuvslamTrustStep::FailNonFinitePose);
        CHECK(anchored().next(&zero, {}, 33 * kMs, 0) == CuvslamTrustStep::FailZeroCovariance);
    }
    SECTION("no landmarks comes before a jump")
    {
        CHECK(anchored().next(&prior, moved(0.972, 0), 33 * kMs, 0) == CuvslamTrustStep::FailNoLandmarks);
    }
}

TEST_CASE("SLAM's pose that follows the odometry's steps has no map correction, however far it moves",
          "[unit][pose_provider]")
{
    CuvslamMapCorrections corrections;
    // Steps of 5 cm, 1 m and 170 degrees.
    for (const Transform& odometry : { moved(0, 0), moved(0.05, 0), moved(1.05, 0), moved(1.05, 170) })
    {
        CHECK_FALSE(corrections.next(odometry, compose(kMap, odometry)).has_value());
    }
    // cuVSLAM's float quaternions are slightly off unit length.
    Transform off_unit = compose(kMap, moved(1.05, 170));
    for (double& component : off_unit.rotation_xyzw)
    {
        component *= 1 - 2e-7;
    }
    CHECK_FALSE(corrections.next(moved(1.05, 170), off_unit).has_value());
    // q and -q are one orientation, and cuVSLAM's poses carry either.
    for (double& component : off_unit.rotation_xyzw)
    {
        component = -component;
    }
    CHECK_FALSE(corrections.next(moved(1.05, 170), off_unit).has_value());
}

TEST_CASE("A SLAM step beyond the odometry's is a map correction of that size, measured from the corrected pose on",
          "[unit][pose_provider]")
{
    CuvslamMapCorrections corrections;
    REQUIRE_FALSE(corrections.next({}, kMap).has_value());
    // Beyond the odometry's step, SLAM's pose moves 3 cm and turns 0.5 degrees.
    const Transform odometry = moved(0.05, 0);
    const Transform corrected = compose(compose(kMap, odometry), moved(0.03, 0.5));
    const std::optional<MapCorrection> correction = corrections.next(odometry, corrected);
    REQUIRE(correction.has_value());
    CHECK_THAT(correction->translation_m, Catch::Matchers::WithinAbs(0.03, 1e-9));
    CHECK_THAT(correction->rotation_deg, Catch::Matchers::WithinAbs(0.5, 1e-9));
    const Transform next = moved(0.1, 10);
    CHECK_FALSE(corrections.next(next, compose(corrected, relative(odometry, next))).has_value());
}

TEST_CASE("A map correction moves SLAM's pose more than 1 mm or 0.01 degrees beyond the odometry's step",
          "[unit][pose_provider]")
{
    const Transform odometry = moved(0.05, 0);
    const std::vector<std::pair<Transform, bool>> steps{
        { moved(0.0009, 0), false },
        { moved(0.0011, 0), true },
        { moved(0, 0.009), false },
        { moved(0, 0.011), true },
    };
    for (const auto& [step, found] : steps)
    {
        CuvslamMapCorrections corrections;
        REQUIRE_FALSE(corrections.next({}, kMap).has_value());
        CHECK(corrections.next(odometry, compose(compose(kMap, odometry), step)).has_value() == found);
    }
}

TEST_CASE("A jump in SLAM's pose alone is a map correction while the cuVSLAM adapter's trust judges the odometry",
          "[unit][pose_provider]")
{
    const CuvslamCovariance prior = covariance(1, 1, 1, 1);
    CuvslamTrust trust = anchored(&kMap);
    CuvslamMapCorrections corrections;
    REQUIRE_FALSE(corrections.next({}, kMap).has_value());
    // The odometry moves 5 cm in 33 ms, and SLAM's pose a further 0.5 m, faster than a camera can.
    const Transform odometry = moved(0.05, 0);
    const Transform slam = compose(compose(kMap, odometry), moved(0.5, 0));
    CHECK(trust.next(&prior, odometry, 33 * kMs, 1, &slam) == CuvslamTrustStep::Track);
    const std::optional<MapCorrection> correction = corrections.next(odometry, slam);
    REQUIRE(correction.has_value());
    CHECK_THAT(correction->translation_m, Catch::Matchers::WithinAbs(0.5, 1e-9));
}

TEST_CASE("The cuVSLAM adapter's poses are relative to Body at the first Tracking pose", "[unit][pose_provider]")
{
    // The anchor is turned 90 degrees about Z; the pose is turned a further 90 degrees about the anchor's X axis and
    // moved 1 m along the world's X and Z axes.
    const double s = std::sqrt(0.5);
    const Transform anchor{ { 1, 2, 3 }, { 0, 0, s, s } };
    const Transform pose{ { 2, 2, 4 }, { 0.5, 0.5, 0.5, 0.5 } };
    const Transform result = cuvslam_detail::relative(anchor, pose);
    const std::array<double, 3> translation{ 0, -1, 1 };
    const std::array<double, 4> rotation{ s, 0, 0, s };
    for (std::size_t i = 0; i < 3; ++i)
    {
        CHECK_THAT(result.translation_m[i], Catch::Matchers::WithinAbs(translation[i], 1e-12));
    }
    for (std::size_t i = 0; i < 4; ++i)
    {
        CHECK_THAT(result.rotation_xyzw[i], Catch::Matchers::WithinAbs(rotation[i], 1e-12));
    }
}

TEST_CASE("The cuVSLAM adapter's SLAM-anchored poses equal its odometry-anchored ones while the map offset holds",
          "[unit][pose_provider]")
{
    const double s = std::sqrt(0.5);
    const Transform anchor{ { 1, 2, 3 }, { 0, 0, s, s } };
    for (const Transform& pose : { Transform{ { 2, 2, 4 }, { 0.5, 0.5, 0.5, 0.5 } }, moved(-3, 120) })
    {
        const Transform expected = relative(anchor, pose);
        const Transform result = relative(compose(kMap, anchor), compose(kMap, pose));
        for (std::size_t i = 0; i < 3; ++i)
        {
            CHECK_THAT(result.translation_m[i], Catch::Matchers::WithinAbs(expected.translation_m[i], 1e-12));
        }
        for (std::size_t i = 0; i < 4; ++i)
        {
            CHECK_THAT(result.rotation_xyzw[i], Catch::Matchers::WithinAbs(expected.rotation_xyzw[i], 1e-12));
        }
    }
}
