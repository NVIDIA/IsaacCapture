// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The cuVSLAM adapter's trust rules for each pose and its SlamWorld anchoring, on plain values so that they can be
// tested without calling cuVSLAM.
#pragma once

#include <pose_engine_api/engine_types.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>

namespace pose_provider
{
namespace cuvslam_detail
{

using Quaternion = std::array<double, 4>; // x, y, z, w

inline Quaternion multiply(const Quaternion& a, const Quaternion& b)
{
    return { a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
             a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0], a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
             a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2] };
}

/** @brief inverse(@p anchor) * @p pose: @p pose in @p anchor's frame, for rigid transforms. */
inline Transform relative(const Transform& anchor, const Transform& pose)
{
    const Quaternion& q = anchor.rotation_xyzw;
    const Quaternion conjugate{ -q[0], -q[1], -q[2], q[3] };
    const Quaternion offset{ pose.translation_m[0] - anchor.translation_m[0],
                             pose.translation_m[1] - anchor.translation_m[1],
                             pose.translation_m[2] - anchor.translation_m[2], 0.0 };
    const Quaternion moved = multiply(multiply(conjugate, offset), q);
    return Transform{ { moved[0], moved[1], moved[2] }, multiply(conjugate, pose.rotation_xyzw) };
}

} // namespace cuvslam_detail

/** @brief A pose covariance as cuVSLAM reports it: row-major 6x6 over x, y, z in m, then rotation about X, Y, Z. */
using CuvslamCovariance = std::array<float, 36>;

/** @brief What the adapter does with one image group's result. */
enum class CuvslamTrustStep
{
    Hold, //!< Report Initializing; the group counts toward start-up.
    Restart, //!< Report Initializing and restart the odometry; the group failed the start-up check.
    Anchor, //!< Report the first Tracking pose; SlamWorld is Body at it.
    Track, //!< Report Tracking.
    Fail, //!< Take the lost path, which fails the run.
    FailZeroCovariance, //!< Fail: the covariance diagonal is all zero, as cuVSLAM reports for an empty map.
    FailNonFinitePose, //!< Fail: a component of the pose is NaN or infinite.
    FailJump, //!< Fail: the pose jumped farther from the previous Tracking pose than a camera can move in that time.
    FailGap, //!< Fail: the group came too long after the previous Tracking group for the odometry to bridge.
    FailNoLandmarks, //!< Fail: cuVSLAM returned a pose but tracked no landmarks in the group.
};

/** @brief Counts consecutive trusted groups at start-up, then checks every later group; one per run. */
class CuvslamTrust
{
public:
    /**
     * @brief The step for one group: @p covariance is its pose's, or null when cuVSLAM returned no pose, @p pose is
     * that pose, @p time_ns is the group's time and @p landmarks is how many landmarks cuVSLAM tracked in it.
     */
    CuvslamTrustStep next(const CuvslamCovariance* covariance,
                          const Transform& pose = {},
                          int64_t time_ns = 0,
                          std::size_t landmarks = 1)
    {
        if (trusted_groups_ == kStartupGroups)
        {
            if (time_ns - last_time_ns_ > kMaxStepNs)
            {
                return CuvslamTrustStep::FailGap;
            }
            if (covariance == nullptr || !valid_diagonal(*covariance))
            {
                return CuvslamTrustStep::Fail;
            }
            if (!finite(pose))
            {
                return CuvslamTrustStep::FailNonFinitePose;
            }
            if (zero_diagonal(*covariance))
            {
                return CuvslamTrustStep::FailZeroCovariance;
            }
            // cuVSLAM 17.0.1 can return a pose, often the previous one unchanged, for a view in which it finds nothing
            // to track. Tracked groups had at least 22 landmarks in hand-held OAK-D replays and at least 5 in ZED
            // replays.
            if (landmarks == 0)
            {
                return CuvslamTrustStep::FailNoLandmarks;
            }
            if (!possible_step(last_pose_, last_time_ns_, pose, time_ns))
            {
                return CuvslamTrustStep::FailJump;
            }
            last_pose_ = pose;
            last_time_ns_ = time_ns;
            return CuvslamTrustStep::Track;
        }
        // An all-zero diagonal counts only as a fresh odometry's first group, at the run's start or after a Restart.
        if (covariance == nullptr || !valid_diagonal(*covariance) || !finite(pose) || landmarks == 0 ||
            (trusted_groups_ > 0 && zero_diagonal(*covariance)) ||
            double((*covariance)[0]) + (*covariance)[7] + (*covariance)[14] > kMaxStartupPositionVarianceM2)
        {
            trusted_groups_ = 0;
            return CuvslamTrustStep::Restart;
        }
        if (++trusted_groups_ < kStartupGroups)
        {
            return CuvslamTrustStep::Hold;
        }
        last_pose_ = pose;
        last_time_ns_ = time_ns;
        return CuvslamTrustStep::Anchor;
    }

    /** @brief The previous Tracking group's time; a Fail leaves it unchanged. */
    int64_t last_time_ns() const
    {
        return last_time_ns_;
    }

    // cuVSLAM 17.0.1 stereo odometry can bridge a longer step wrongly: it keeps Tracking without the turn made in the
    // step for the rest of the run, at times with the pose unchanged, which possible_step() cannot see. In replays the
    // fastest turn was bridged at a 100 ms step and lost at 133 ms; live runs at 30-60 Hz never stepped over 50 ms.
    static constexpr int64_t kMaxStepNs = 125'000'000;

private:
    // Handheld recordings with cuVSLAM 17.0.1: good tracking stayed below 10 m^2, including the "no estimate
    // yet" value of about 1 m^2 and 1 rad^2 per axis, while covered lenses often gave far more. That value grows with
    // the distance from cuVSLAM's origin, so the bound applies at start-up only. Good tracking also reached rotation
    // terms of about 21 rad^2, so rotation is not bounded.
    static constexpr double kMaxStartupPositionVarianceM2 = 25.0;
    // At 30 Hz, starts with covered lenses passed runs of up to 11 groups, with the odometry restarted after each
    // failing group.
    static constexpr std::size_t kStartupGroups = 15;
    // Hand-held and head-mounted runs at 30-60 Hz: the fastest smooth step was 2.9 m/s and the fastest turn 405 deg/s,
    // while every pose jump seen was at least 9.3 m/s. The floor keeps a short time step from inflating a small one.
    static constexpr double kMaxSpeedMps = 7.0;
    static constexpr double kMaxTurnRateDegPerS = 1000.0;
    static constexpr double kMinStepS = 0.005;

    // Whether a camera can move from @p from at @p from_ns to @p to at @p to_ns.
    static bool possible_step(const Transform& from, int64_t from_ns, const Transform& to, int64_t to_ns)
    {
        const double seconds = std::max(double(to_ns - from_ns) * 1e-9, kMinStepS);
        const double distance =
            std::hypot(to.translation_m[0] - from.translation_m[0], to.translation_m[1] - from.translation_m[1],
                       to.translation_m[2] - from.translation_m[2]);
        double dot = 0.0;
        for (std::size_t i = 0; i < 4; ++i)
        {
            dot += from.rotation_xyzw[i] * to.rotation_xyzw[i];
        }
        const double turn_deg = 2.0 * std::acos(std::min(1.0, std::abs(dot))) * 180.0 / std::numbers::pi;
        return distance / seconds <= kMaxSpeedMps && turn_deg / seconds <= kMaxTurnRateDegPerS;
    }

    // Covered lenses gave negative terms, never NaN or infinity, so the sign test is the one that catches them.
    static bool valid_diagonal(const CuvslamCovariance& covariance)
    {
        for (std::size_t i = 0; i < 6; ++i)
        {
            const float variance = covariance[i * 7];
            if (!std::isfinite(variance) || variance < 0.0F)
            {
                return false;
            }
        }
        return true;
    }

    static bool finite(const Transform& pose)
    {
        for (const double value : pose.translation_m)
        {
            if (!std::isfinite(value))
            {
                return false;
            }
        }
        for (const double value : pose.rotation_xyzw)
        {
            if (!std::isfinite(value))
            {
                return false;
            }
        }
        return true;
    }

    static bool zero_diagonal(const CuvslamCovariance& covariance)
    {
        for (std::size_t i = 0; i < 6; ++i)
        {
            if (covariance[i * 7] != 0.0F)
            {
                return false;
            }
        }
        return true;
    }

    std::size_t trusted_groups_ = 0; // Consecutive trusted groups; stays at kStartupGroups once Tracking.
    Transform last_pose_; // The previous Tracking pose, in cuVSLAM's world, and its group's time.
    int64_t last_time_ns_ = 0;
};

} // namespace pose_provider
