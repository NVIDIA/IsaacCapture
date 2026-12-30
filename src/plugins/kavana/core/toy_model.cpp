// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "inc/kavana_plugin/angle_model.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace plugins
{
namespace kavana
{

std::uint64_t SplitMix64::next()
{
    std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

double SplitMix64::next_signed_unit()
{
    return 2.0 * std::ldexp(static_cast<double>(next() >> 11), -53) - 1.0;
}

ToyModel::ToyModel(const Sidecar& sidecar)
    : window_(static_cast<std::size_t>(sidecar.window)), lo_(sidecar.pose_prior.lo), hi_(sidecar.pose_prior.hi)
{
    SplitMix64 rng(kSeed);
    for (auto& row : weights_)
        for (double& w : row)
            w = kGainDegPerRms * rng.next_signed_unit();
}

void ToyModel::infer(std::span<const float> x, std::array<float, kAngleCount>& out)
{
    if (x.size() != kModelChannels * window_)
        throw std::invalid_argument("toy model: the input takes 8 × window floats");
    std::array<double, kModelChannels> rms{};
    for (std::size_t c = 0; c < kModelChannels; ++c)
    {
        double sum = 0;
        for (std::size_t t = 0; t < window_; ++t)
        {
            const double v = x[c * window_ + t];
            sum += v * v;
        }
        rms[c] = std::sqrt(sum / static_cast<double>(window_));
    }
    for (std::size_t j = 0; j < kAngleCount; ++j)
    {
        double angle = 0.5 * (lo_[j] + hi_[j]);
        for (std::size_t c = 0; c < kModelChannels; ++c)
            angle += weights_[j][c] * rms[c];
        out[j] = static_cast<float>(std::clamp(angle, lo_[j], hi_[j]));
    }
}

std::string ToyModel::description() const
{
    return "toy (built in)";
}

} // namespace kavana
} // namespace plugins
