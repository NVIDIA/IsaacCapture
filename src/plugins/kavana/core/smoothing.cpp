// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "inc/kavana_plugin/smoothing.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace plugins
{
namespace kavana
{

void apply_pose_limits(const PosePrior& prior, Angles& angles)
{
    if (!prior.enabled || !prior.limits)
        return;
    for (std::size_t i = 0; i < kAngleCount; ++i)
    {
        const double a = angles[i];
        angles[i] = a < prior.lo[i] ? prior.lo[i] : (a > prior.hi[i] ? prior.hi[i] : a);
    }
}

OneEuro::OneEuro(const SmootherSpec& spec) : spec_(spec), off_(spec.kind == "off")
{
}

double OneEuro::alpha(double cutoff_hz, double dt_s)
{
    const double r = 2.0 * std::numbers::pi * cutoff_hz * dt_s;
    return r / (r + 1.0);
}

void OneEuro::apply(Angles& angles, double t_s)
{
    if (off_)
        return;
    const bool finite = has_state_ && std::all_of(y_.begin(), y_.end(), [](double v) { return std::isfinite(v); });
    if (!finite || t_s - t_ > spec_.max_gap_s)
    {
        t_ = t_s;
        y_ = angles;
        dx_.fill(0.0);
        has_state_ = true;
        return;
    }
    const double dt = t_s - t_;
    if (dt <= 0.0)
    {
        angles = y_;
        return;
    }
    t_ = t_s;
    const double alpha_d = alpha(spec_.d_cutoff, dt);
    for (std::size_t i = 0; i < kAngleCount; ++i)
    {
        const double d = (angles[i] - y_[i]) / dt;
        dx_[i] += alpha_d * (d - dx_[i]);
        const double cutoff = spec_.min_cutoff + spec_.beta * std::abs(dx_[i]);
        y_[i] += alpha(cutoff, dt) * (angles[i] - y_[i]);
    }
    angles = y_;
}

} // namespace kavana
} // namespace plugins
