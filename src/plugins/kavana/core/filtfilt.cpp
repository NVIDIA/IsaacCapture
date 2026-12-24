// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "inc/kavana_plugin/filtfilt.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace plugins
{
namespace kavana
{

FiltFilt::FiltFilt(const FilterSpec& spec, std::size_t max_samples)
    : b_(spec.b),
      a_(spec.a),
      zi_(spec.zi),
      padlen_(spec.padlen),
      max_samples_(max_samples),
      ext_(max_samples + 2 * static_cast<std::size_t>(std::max(spec.padlen, 0))),
      z_(spec.zi.size())
{
    if (a_.empty() || a_.size() != b_.size() || a_[0] != 1.0 || zi_.size() != a_.size() - 1 || padlen_ < 0)
        throw std::invalid_argument("filtfilt: needs len(a) == len(b), a[0] == 1, len(zi) == len(a) - 1, padlen >= 0");
}

void FiltFilt::apply(std::span<const double> x, std::span<double> out)
{
    const std::size_t n = x.size();
    const auto pad = static_cast<std::size_t>(padlen_);
    if (n <= pad || n > max_samples_ || out.size() != n)
        throw std::invalid_argument("filtfilt: input of " + std::to_string(n) + " samples, needs more than padlen " +
                                    std::to_string(pad) + " and at most " + std::to_string(max_samples_));
    const std::size_t m = n + 2 * pad;
    // Odd extension: 2*x[0] - x[pad..1], x, 2*x[n-1] - x[n-2..n-1-pad].
    const double first = x[0];
    const double last = x[n - 1];
    for (std::size_t i = 0; i < pad; ++i)
    {
        ext_[i] = 2.0 * first - x[pad - i];
        ext_[pad + n + i] = 2.0 * last - x[n - 2 - i];
    }
    std::copy(x.begin(), x.end(), ext_.begin() + static_cast<std::ptrdiff_t>(pad));

    lfilter(m, ext_[0]);
    std::reverse(ext_.begin(), ext_.begin() + static_cast<std::ptrdiff_t>(m));
    lfilter(m, ext_[0]);
    std::reverse(ext_.begin(), ext_.begin() + static_cast<std::ptrdiff_t>(m));
    std::copy_n(ext_.begin() + static_cast<std::ptrdiff_t>(pad), n, out.begin());
}

// In place over ext_[0, n), delay line starting at zi * x0:
// y = z[0] + b[0] x;  z[i] = z[i+1] + b[i+1] x - a[i+1] y;  z[last] = b[order] x - a[order] y.
void FiltFilt::lfilter(std::size_t n, double x0)
{
    const std::size_t order = z_.size();
    if (order == 0)
    {
        for (std::size_t k = 0; k < n; ++k)
            ext_[k] *= b_[0];
        return;
    }
    for (std::size_t i = 0; i < order; ++i)
        z_[i] = zi_[i] * x0;
    const std::size_t last = order - 1;
    for (std::size_t k = 0; k < n; ++k)
    {
        const double xk = ext_[k];
        const double yk = z_[0] + b_[0] * xk;
        for (std::size_t i = 0; i < last; ++i)
            z_[i] = z_[i + 1] + xk * b_[i + 1] - yk * a_[i + 1];
        z_[last] = xk * b_[order] - yk * a_[order];
        ext_[k] = yk;
    }
}

} // namespace kavana
} // namespace plugins
