// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "inc/kavana_plugin/preprocess.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace plugins
{
namespace kavana
{

double model_units_per_sdk_value(float scale, int bits)
{
    if (!(scale > 0) || bits < 8 || bits > 32)
        throw std::invalid_argument("EMG scale must be positive and bits within 8..32");
    return static_cast<double>(scale) / std::ldexp(1.0, bits - 1);
}

Preprocessor::Preprocessor(const Sidecar& sidecar)
    : window_(static_cast<std::size_t>(sidecar.window)),
      span_(sidecar.samples_needed()),
      order_(sidecar.channel_order),
      mean_(sidecar.norm_mean),
      std_(sidecar.norm_std),
      highpass_(sidecar.highpass, span_),
      notch_(sidecar.notch, span_),
      work_(span_)
{
}

void Preprocessor::process(std::span<const float> samples, float scale, int bits, std::span<float> out)
{
    if (samples.size() % kModelChannels != 0 || samples.size() / kModelChannels < span_)
        throw std::invalid_argument("preprocess: needs at least " + std::to_string(span_) + " samples of " +
                                    std::to_string(kModelChannels) + " channels");
    if (out.size() != output_size())
        throw std::invalid_argument("preprocess: the output takes " + std::to_string(output_size()) + " floats");
    const double units = model_units_per_sdk_value(scale, bits);
    const std::size_t start = samples.size() / kModelChannels - span_;
    for (std::size_t i = 0; i < kModelChannels; ++i)
    {
        const auto band = static_cast<std::size_t>(order_[i]);
        for (std::size_t t = 0; t < span_; ++t)
            work_[t] = static_cast<double>(samples[(start + t) * kModelChannels + band]) * units;
        highpass_.apply(work_, work_);
        notch_.apply(work_, work_);
        const double* kept = work_.data() + (span_ - window_);
        float* dst = out.data() + i * window_;
        for (std::size_t t = 0; t < window_; ++t)
            dst[t] = static_cast<float>((kept[t] - mean_[i]) / std_[i]);
    }
}

} // namespace kavana
} // namespace plugins
