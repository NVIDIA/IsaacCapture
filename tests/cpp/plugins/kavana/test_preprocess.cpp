// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "sidecar_json.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <kavana_plugin/preprocess.hpp>
#include <kavana_plugin/sidecar.hpp>

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

using namespace plugins::kavana;
using Catch::Matchers::WithinAbs;

namespace
{

constexpr double kTau = 2.0 * std::numbers::pi;

//! SDK values (count / 4194304 at 24-bit), sample-major in band order: band channel c is a sine of its own
//! frequency and amplitude plus a small ramp.
std::vector<float> band_samples(std::size_t count)
{
    std::vector<float> out(count * kModelChannels);
    for (std::size_t t = 0; t < count; ++t)
        for (std::size_t c = 0; c < kModelChannels; ++c)
        {
            const double tt = static_cast<double>(t);
            const double cc = static_cast<double>(c);
            out[t * kModelChannels + c] = static_cast<float>(
                0.001 * (cc + 1) * std::sin(kTau * (40 + 15 * cc) * tt / 2000.0 + 0.1 * cc) + 1e-5 * cc * tt);
        }
    return out;
}

} // namespace

TEST_CASE("model units are count over full scale", "[kavana][preprocess]")
{
    CHECK(model_units_per_sdk_value(4194304.0f, 24) == 0.5);
    CHECK_THAT(model_units_per_sdk_value(32767.0f, 16), WithinAbs(32767.0 / 32768.0, 1e-15));
    CHECK_THROWS_AS(model_units_per_sdk_value(0.0f, 24), std::invalid_argument);
}

TEST_CASE("preprocessing matches scipy: channel order, last window + pad, filters, z-score", "[kavana][preprocess]")
{
    // scipy 1.18.1 on band_samples(300) as float32, 24-bit: model channel i = band channel [2,0,3,1,7,5,4,6][i],
    // the last 250 samples × 0.5, filtfilt high-pass then notch, the last 200, (x - mean) / std, float32.
    const Sidecar sidecar = parse_sidecar(kavana_test::synthetic_sidecar_json());
    Preprocessor pre(sidecar);
    REQUIRE(pre.output_size() == 8 * 200);
    std::vector<float> out(pre.output_size());
    pre.process(band_samples(300), 4194304.0f, 24, out);

    const std::size_t channel[] = { 0, 0, 1, 3, 5, 6, 7 };
    const std::size_t t[] = { 0, 199, 99, 0, 150, 199, 57 };
    const double want[] = { -0.070185087621212,  0.03717834874987602,  -0.006990480702370405, -0.10484132915735245,
                            0.17855523526668549, -0.04438237473368645, 0.12342698127031326 };
    for (std::size_t k = 0; k < std::size(want); ++k)
    {
        INFO("model channel " << channel[k] << ", sample " << t[k]);
        CHECK_THAT(out[channel[k] * 200 + t[k]], WithinAbs(want[k], 2e-6));
    }
}

TEST_CASE("preprocessing uses only the last window + pad samples", "[kavana][preprocess]")
{
    const Sidecar sidecar = parse_sidecar(kavana_test::synthetic_sidecar_json());
    Preprocessor pre(sidecar);
    std::vector<float> exact = band_samples(250);
    std::vector<float> longer(100 * kModelChannels, 123.0f); // older samples that must not count
    longer.insert(longer.end(), exact.begin(), exact.end());
    std::vector<float> a(pre.output_size());
    std::vector<float> b(pre.output_size());
    pre.process(exact, 4194304.0f, 24, a);
    pre.process(longer, 4194304.0f, 24, b);
    CHECK(a == b);

    std::vector<float> too_short = band_samples(249);
    CHECK_THROWS_AS(pre.process(too_short, 4194304.0f, 24, a), std::invalid_argument);
    std::vector<float> wrong_out(10);
    CHECK_THROWS_AS(pre.process(exact, 4194304.0f, 24, wrong_out), std::invalid_argument);
}

TEST_CASE("preprocessing gives the same input at 16 and 24 bits for the same counts over full scale",
          "[kavana][preprocess]")
{
    const Sidecar sidecar = parse_sidecar(kavana_test::synthetic_sidecar_json());
    Preprocessor pre(sidecar);
    // The same signal in model units m: at 24-bit the SDK gives 2m (count / 2^22), at 16-bit m × 32768 / 32767.
    std::vector<float> m = band_samples(250);
    std::vector<float> v24(m.size());
    std::vector<float> v16(m.size());
    for (std::size_t i = 0; i < m.size(); ++i)
    {
        v24[i] = 2.0f * m[i];
        v16[i] = static_cast<float>(static_cast<double>(m[i]) * 32768.0 / 32767.0);
    }
    std::vector<float> a(pre.output_size());
    std::vector<float> b(pre.output_size());
    pre.process(v24, 4194304.0f, 24, a);
    pre.process(v16, 32767.0f, 16, b);
    for (std::size_t i = 0; i < a.size(); ++i)
        REQUIRE_THAT(b[i], WithinAbs(a[i], 1e-5));
}

TEST_CASE("preprocessing maps model channel i to band channel channel_order[i]", "[kavana][preprocess]")
{
    const Sidecar sidecar = parse_sidecar(kavana_test::synthetic_sidecar_json());
    Preprocessor pre(sidecar);
    std::vector<float> samples(250 * kModelChannels, 0.0f);
    for (std::size_t t = 0; t < 250; ++t)
        samples[t * kModelChannels + 2] = static_cast<float>(0.01 * std::sin(kTau * 100 * static_cast<double>(t) / 2000));
    std::vector<float> out(pre.output_size());
    pre.process(samples, 4194304.0f, 24, out);
    for (std::size_t i = 0; i < kModelChannels; ++i)
    {
        double peak = 0;
        for (std::size_t t = 0; t < 200; ++t)
            peak = std::max(peak, std::abs(out[i * 200 + t] + sidecar.norm_mean[i] / sidecar.norm_std[i]));
        INFO("model channel " << i);
        if (i == 0) // channel_order[0] == 2
            CHECK(peak > 0.1);
        else
            CHECK(peak < 1e-6);
    }
}
