// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "sidecar.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace plugins
{
namespace kavana
{

//! scipy.signal.filtfilt(b, a, x, method="pad", padtype="odd", padlen) for one channel, in double, with scipy's
//! arithmetic: odd extension, lfilter (direct form II transposed) forward from zi * ext[0], then backward from
//! zi * (last forward output), then the extension cut off. Owns its work buffers: one thread at a time.
class FiltFilt
{
public:
    //! `max_samples`: the longest input apply() will see.
    FiltFilt(const FilterSpec& spec, std::size_t max_samples);

    //! Filters `x` into `out` (same length; may alias `x`). Throws std::invalid_argument unless padlen < x.size()
    //! <= max_samples.
    void apply(std::span<const double> x, std::span<double> out);

    int padlen() const
    {
        return padlen_;
    }

private:
    void lfilter(std::size_t n, double x0);

    std::vector<double> b_;
    std::vector<double> a_;
    std::vector<double> zi_;
    int padlen_;
    std::size_t max_samples_;
    std::vector<double> ext_;
    std::vector<double> z_;
};

} // namespace kavana
} // namespace plugins
