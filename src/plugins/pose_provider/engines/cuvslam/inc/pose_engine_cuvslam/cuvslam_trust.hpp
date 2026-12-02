// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The cuVSLAM adapter's trust rules for each pose and its SlamWorld anchoring, on plain values so that they can be
// tested without calling cuVSLAM.
#pragma once

#include <pose_engine_api/engine_types.hpp>

#include <array>
#include <cmath>
#include <cstddef>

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
};

/** @brief Counts consecutive trusted groups at start-up, then checks every later group; one per run. */
class CuvslamTrust
{
public:
    /**
     * @brief The step for one group: @p covariance is its pose's, or null when cuVSLAM returned no pose, and @p pose is
     * that pose.
     */
    CuvslamTrustStep next(const CuvslamCovariance* covariance, const Transform& pose = {})
    {
        if (trusted_groups_ == kStartupGroups)
        {
            if (covariance == nullptr || !valid_diagonal(*covariance))
            {
                return CuvslamTrustStep::Fail;
            }
            if (!finite(pose))
            {
                return CuvslamTrustStep::FailNonFinitePose;
            }
            return zero_diagonal(*covariance) ? CuvslamTrustStep::FailZeroCovariance : CuvslamTrustStep::Track;
        }
        // An all-zero diagonal counts only as a fresh odometry's first group, at the run's start or after a Restart.
        if (covariance == nullptr || !valid_diagonal(*covariance) || !finite(pose) ||
            (trusted_groups_ > 0 && zero_diagonal(*covariance)) ||
            double((*covariance)[0]) + (*covariance)[7] + (*covariance)[14] > kMaxStartupPositionVarianceM2)
        {
            trusted_groups_ = 0;
            return CuvslamTrustStep::Restart;
        }
        return ++trusted_groups_ == kStartupGroups ? CuvslamTrustStep::Anchor : CuvslamTrustStep::Hold;
    }

private:
    // Handheld recordings with cuVSLAM 17.0.1: good tracking stayed below 10 m^2, including the "no estimate
    // yet" value of about 1 m^2 and 1 rad^2 per axis, while covered lenses often gave far more. That value grows with
    // the distance from cuVSLAM's origin, so the bound applies at start-up only. Good tracking also reached rotation
    // terms of about 21 rad^2, so rotation is not bounded.
    static constexpr double kMaxStartupPositionVarianceM2 = 25.0;
    // At 30 Hz, starts with covered lenses passed runs of up to 11 groups, with the odometry restarted after each
    // failing group.
    static constexpr std::size_t kStartupGroups = 15;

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
};

} // namespace pose_provider
