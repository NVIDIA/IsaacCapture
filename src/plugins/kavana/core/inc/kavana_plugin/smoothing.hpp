// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "sidecar.hpp"

#include <array>

namespace plugins
{
namespace kavana
{

using Angles = std::array<double, kAngleCount>;

//! Clips each angle to [lo, hi] when the sidecar's pose prior has limits on; NaN stays NaN.
void apply_pose_limits(const PosePrior& prior, Angles& angles);

//! One Euro filter (Casiez, Roussel and Vogel, CHI 2012) per angle, timed by the EMG time of each window's last
//! sample in seconds (a difference from the stream start, never an absolute clock):
//!   first value, a gap over max_gap_s, or a non-finite state → y = x, dx = 0;   dt <= 0 → y unchanged;
//!   dx += α(d_cutoff, dt) (Δx/dt - dx);  y += α(min_cutoff + beta |dx|, dt) (x - y);  α(f, dt) = r / (r + 1),
//!   r = 2π f dt.
//! Kind "off" passes values through.
class OneEuro
{
public:
    explicit OneEuro(const SmootherSpec& spec);

    void reset()
    {
        has_state_ = false;
    }
    //! Filters `angles` in place at time `t_s`.
    void apply(Angles& angles, double t_s);

    static double alpha(double cutoff_hz, double dt_s);

private:
    SmootherSpec spec_;
    bool off_;
    bool has_state_ = false;
    double t_ = 0;
    Angles y_{};
    Angles dx_{};
};

} // namespace kavana
} // namespace plugins
