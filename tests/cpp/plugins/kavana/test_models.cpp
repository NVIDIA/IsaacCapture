// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <kavana_plugin/angle_model.hpp>
#include <kavana_plugin/emg_ring.hpp>
#include <kavana_plugin/pipeline.hpp>
#include <kavana_plugin/sidecar.hpp>
#include <kavana_plugin/smoothing.hpp>

#include <cmath>
#include <limits>
#include <numbers>
#include <vector>

using namespace plugins::kavana;
using Catch::Matchers::WithinAbs;

namespace
{

constexpr double kTau = 2.0 * std::numbers::pi;

//! Model input [8 × 2000]: channel i is a sine of amplitude (i + 1) / 2, so its RMS is (i + 1) / (2 √2).
std::vector<float> sine_input()
{
    std::vector<float> x(kModelChannels * 2000);
    for (std::size_t i = 0; i < kModelChannels; ++i)
        for (std::size_t t = 0; t < 2000; ++t)
            x[i * 2000 + t] =
                static_cast<float>(static_cast<double>(i + 1) * 0.5 *
                                   std::sin(kTau * static_cast<double>(7 + 3 * i) * static_cast<double>(t) / 2000.0));
    return x;
}

} // namespace

TEST_CASE("splitmix64 gives the published sequence", "[kavana][toy]")
{
    SplitMix64 rng(0);
    CHECK(rng.next() == 0xE220A8397B1DCDAFull);
    CHECK(rng.next() == 0x6E789E6AA1B965F4ull);
    CHECK(rng.next() == 0x06C45D188009454Full);
}

TEST_CASE("the toy model's weights are fixed", "[kavana][toy]")
{
    // Python's independent splitmix64 → 2 u - 1 (u from the top 53 bits) × 2 degrees, angle-major.
    const ToyModel toy(toy_sidecar());
    CHECK(toy.weight(0, 0) == -1.0193124755815934);
    CHECK(toy.weight(0, 1) == -0.60454382300064413);
    CHECK(toy.weight(0, 2) == -0.0025877699892675743);
    CHECK(toy.weight(0, 3) == -1.2455853094161444);
    CHECK(toy.weight(19, 7) == -1.8887316705596806);
}

TEST_CASE("the toy model is deterministic and matches an independent implementation", "[kavana][toy]")
{
    const Sidecar sidecar = toy_sidecar();
    ToyModel a(sidecar);
    ToyModel b(sidecar);
    const std::vector<float> x = sine_input();
    std::array<float, kAngleCount> out_a{};
    std::array<float, kAngleCount> out_b{};
    a.infer(x, out_a);
    b.infer(x, out_b);
    CHECK(out_a == out_b);
    a.infer(x, out_b);
    CHECK(out_a == out_b);

    const float want[kAngleCount] = { 2.86141324f,  15.9979296f, 23.7531128f, 24.8440685f, 30.7503052f,
                                      -3.44970655f, 36.817028f,  37.0463371f, 23.3684711f, -6.82764626f,
                                      48.6313133f,  42.6902847f, 36.7440491f, 6.9775176f,  47.9483566f,
                                      43.6704559f,  26.3110485f, 9.28433323f, 46.7968941f, 36.8877068f };
    for (std::size_t j = 0; j < kAngleCount; ++j)
    {
        INFO(angle_names()[j]);
        CHECK_THAT(out_a[j], WithinAbs(want[j], 1e-4));
    }
}

TEST_CASE("the toy model sits mid-range at rest and stays within the limits", "[kavana][toy]")
{
    const Sidecar sidecar = toy_sidecar();
    ToyModel toy(sidecar);
    std::array<float, kAngleCount> out{};
    toy.infer(std::vector<float>(kModelChannels * 2000, 0.0f), out);
    for (std::size_t j = 0; j < kAngleCount; ++j)
        CHECK(out[j] == static_cast<float>(0.5 * (sidecar.pose_prior.lo[j] + sidecar.pose_prior.hi[j])));

    // An RMS of 1e5 on every channel: the smallest row sum of the weights (index.dip_flex, 0.02) still clips.
    toy.infer(std::vector<float>(kModelChannels * 2000, 1e5f), out);
    for (std::size_t j = 0; j < kAngleCount; ++j)
    {
        CHECK(out[j] >= sidecar.pose_prior.lo[j]);
        CHECK(out[j] <= sidecar.pose_prior.hi[j]);
        CHECK((out[j] == sidecar.pose_prior.lo[j] || out[j] == sidecar.pose_prior.hi[j]));
    }
    CHECK_THROWS(toy.infer(std::vector<float>(10), out));
}

TEST_CASE("pose limits clip when on, pass NaN, and do nothing when off", "[kavana][limits]")
{
    PosePrior prior = toy_sidecar().pose_prior;
    Angles angles{};
    angles.fill(0.0);
    angles[0] = -100.0; // below thumb.cmc_flex's -20
    angles[6] = 150.0; // above index.pip_flex's 100
    angles[7] = std::numeric_limits<double>::quiet_NaN(); // stays NaN
    angles[8] = 12.5; // inside
    Angles clipped = angles;
    apply_pose_limits(prior, clipped);
    CHECK(clipped[0] == -20.0);
    CHECK(clipped[6] == 100.0);
    CHECK(std::isnan(clipped[7]));
    CHECK(clipped[8] == 12.5);

    prior.limits = false;
    Angles untouched = angles;
    apply_pose_limits(prior, untouched);
    CHECK(untouched[0] == -100.0);
    prior.limits = true;
    prior.enabled = false;
    apply_pose_limits(prior, untouched);
    CHECK(untouched[6] == 150.0);
}

TEST_CASE("the pipeline runs the toy on a ring snapshot", "[kavana][pipeline]")
{
    AnglePipeline pipeline(load_model("", 1));
    const Sidecar& sidecar = pipeline.sidecar();
    EmgRing ring(8000);
    ring.reset(4194304.0f, 24);
    std::vector<float> frame(kModelChannels * 25);
    std::int64_t t_ns = 1'000'000'000;
    for (std::size_t f = 0; f < 100; ++f) // 2500 samples in frames of 25
    {
        for (std::size_t c = 0; c < kModelChannels; ++c)
            for (std::size_t i = 0; i < 25; ++i)
                frame[c * 25 + i] = static_cast<float>(
                    0.02 * std::sin(kTau * 80.0 * static_cast<double>(f * 25 + i) / 2000.0 + static_cast<double>(c)));
        t_ns += 12'500'000;
        ring.push(frame, 25, t_ns);
    }
    EmgRing::Snapshot snapshot;
    REQUIRE(ring.snapshot(sidecar.samples_needed(), snapshot));
    AnglePipeline::Result result;
    pipeline.run(snapshot, result);
    for (std::size_t j = 0; j < kAngleCount; ++j)
    {
        CHECK(std::isfinite(result.angles[j]));
        CHECK(result.angles[j] >= sidecar.pose_prior.lo[j]);
        CHECK(result.angles[j] <= sidecar.pose_prior.hi[j]);
        CHECK(result.angles[j] == static_cast<double>(result.raw[j])); // the first window passes the smoother
    }
    CHECK(result.model_ms >= 0.0);
}
