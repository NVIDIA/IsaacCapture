// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "filtfilt.hpp"
#include "sidecar.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <vector>

namespace plugins
{
namespace kavana
{

//! Model units: an SDK value (raw count / scale) times scale / 2^(bits - 1), i.e. count over full scale.
double model_units_per_sdk_value(float scale, int bits);

//! The model input from band EMG, per model channel i (band channel channel_order[i]): the last window + pad
//! samples in model units → filtfilt high-pass → filtfilt notch → the last window samples → (x - norm_mean[i]) /
//! norm_std[i] → float32, channel-major [8 × window]. One thread at a time.
class Preprocessor
{
public:
    explicit Preprocessor(const Sidecar& sidecar);

    std::size_t output_size() const
    {
        return kModelChannels * window_;
    }

    //! `samples`: SDK values in band channel order, sample-major (`samples[s * 8 + band_channel]`), at least
    //! window + pad samples; the last window + pad are used. `out`: output_size() floats.
    void process(std::span<const float> samples, float scale, int bits, std::span<float> out);

private:
    std::size_t window_;
    std::size_t span_;
    std::array<int, kModelChannels> order_;
    std::array<double, kModelChannels> mean_;
    std::array<double, kModelChannels> std_;
    FiltFilt highpass_;
    FiltFilt notch_;
    std::vector<double> work_;
};

} // namespace kavana
} // namespace plugins
