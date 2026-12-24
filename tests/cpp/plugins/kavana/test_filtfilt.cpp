// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

// Reference outputs: scipy 1.18.1 signal.filtfilt(b, a, x, method="pad", padtype="odd", padlen) on the closed-form
// inputs written out in each test, with the filters of toy_sidecar() (butter(4, 20, "highpass", fs=2000) and
// iirnotch(50, 30, fs=2000)) and butter(2, 100, fs=2000).

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <kavana_plugin/filtfilt.hpp>
#include <kavana_plugin/sidecar.hpp>

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

using namespace plugins::kavana;
using Catch::Matchers::WithinAbs;

namespace
{

constexpr double kFs = 2000.0;
constexpr double kTau = 2.0 * std::numbers::pi;

template <typename F>
std::vector<double> signal(std::size_t n, F f)
{
    std::vector<double> x(n);
    for (std::size_t t = 0; t < n; ++t)
        x[t] = f(static_cast<double>(t));
    return x;
}

void require_close(const std::vector<double>& got, const std::vector<double>& want, double tolerance)
{
    REQUIRE(got.size() == want.size());
    for (std::size_t i = 0; i < want.size(); ++i)
    {
        INFO("sample " << i);
        CHECK_THAT(got[i], WithinAbs(want[i], tolerance));
    }
}

} // namespace

TEST_CASE("filtfilt matches scipy: 4th-order high-pass, ramp plus sines", "[kavana][filtfilt]")
{
    const std::vector<double> x = signal(
        48, [](double t)
        { return -0.02 + 0.001 * t + 0.3 * std::sin(kTau * 200 * t / kFs) + 0.1 * std::cos(kTau * 37 * t / kFs); });
    const std::vector<double> want = {
        0.024684329441868977,  0.20454748975852516,  0.31563510986275678,   0.31634434247603443,
        0.20671794155001422,   0.028443712124432197, -0.15104643922667479,  -0.26430451813380024,
        -0.26959466147566297,  -0.16679470008114003, 0.0026022783994062992, 0.17138638815417534,
        0.27235612502026613,   0.26404344802798574,  0.14661194458001939,   -0.038145217181693752,
        -0.22270752062260235,  -0.33955616501175639, -0.34690308908895151,  -0.24459308138533514,
        -0.074105626509464645, 0.097343538032153676, 0.20252785421096253,   0.19993554212559378,
        0.089668539747985485,  -0.086558523232539,   -0.26131930315158813,  -0.3672033362612479,
        -0.36254339573247318,  -0.24731576193540045, -0.063140080133562704, 0.12262119291171303,
        0.24259042459023894,   0.25510267159963157,  0.16010691875741065,   -0.00083264664633549883,
        -0.16043534177735208,  -0.25142937176908253, -0.23227706670814585,  -0.10307315097582656,
        0.09445725380192041,   0.29286086554564261,  0.42468536656365985,   0.44820854344826733,
        0.36334056880018406,   0.21162607239811454,  0.060345974018341186,  -0.023207624932876675,
    };
    FiltFilt f(toy_sidecar().highpass, x.size());
    std::vector<double> y(x.size());
    f.apply(x, y);
    require_close(y, want, 1e-11);
}

TEST_CASE("filtfilt matches scipy: 50 Hz notch, in place", "[kavana][filtfilt]")
{
    std::vector<double> x = signal(
        40, [](double t)
        { return 0.5 * std::sin(kTau * 50 * t / kFs) + 0.2 * std::sin(kTau * 300 * t / kFs + 0.3) + 0.0005 * t; });
    const std::vector<double> want = {
        0.054405741046657088, 0.25425078666559159,  0.2963969424309873,   0.20050789592217189,   0.097421350489463876,
        0.12002006608729857,  0.29251318640350582,  0.50943620255877553,  0.62170813064961272,   0.55881964777584459,
        0.38643426165082811,  0.25192731786367051,  0.26277001498514213,  0.39802497597463993,   0.52591653760102786,
        0.51298261386770438,  0.33480744978917709,  0.097026573441455932, -0.050734747667171891, -0.037063179340205726,
        0.073619138615590815, 0.13548493266383588,  0.04287960263017454,  -0.18121911236546936,  -0.40282166907580608,
        -0.48613307640511189, -0.40434304933519638, -0.26068985767898134, -0.20245772867073375,  -0.29883272213722195,
        -0.48333392633494088, -0.6082943796813064,  -0.56648406289370667, -0.37960824499584406,  -0.1807181746308596,
        -0.10502773122868049, -0.17913749597547265, -0.29997599759650162, -0.32079815033847037,  -0.17331606900029611,
    };
    FiltFilt f(toy_sidecar().notch, 64);
    f.apply(x, x);
    require_close(x, want, 1e-11);
}

TEST_CASE("filtfilt matches scipy with one sample more than padlen", "[kavana][filtfilt]")
{
    const FilterSpec lowpass{ { 0.020083365564211232, 0.040166731128422464, 0.020083365564211232 },
                              { 1.0, -1.5610180758007182, 0.64135153805756306 },
                              { 0.97991663443578902, -0.6212681724933522 },
                              9 };
    const std::vector<double> x =
        signal(10, [](double t) { return 1.0 + 0.1 * t - 0.4 * std::sin(kTau * 400 * t / kFs); });
    const std::vector<double> want = {
        0.97292130400130716, 1.0874034152975245, 1.2084447464750416, 1.3375380015150327, 1.4750369417470799,
        1.6218887787903986,  1.7798784357484843, 1.9495083194998524, 2.1277724735400785, 2.3080974172672768,
    };
    FiltFilt f(lowpass, x.size());
    std::vector<double> y(x.size());
    f.apply(x, y);
    require_close(y, want, 1e-12);

    std::vector<double> short_x(9, 1.0);
    std::vector<double> short_y(9);
    CHECK_THROWS_AS(f.apply(short_x, short_y), std::invalid_argument);
}

TEST_CASE("filtfilt matches scipy over the preprocessing span: high-pass then notch", "[kavana][filtfilt]")
{
    const Sidecar toy = toy_sidecar();
    const std::size_t n = toy.samples_needed();
    REQUIRE(n == 2500);
    std::vector<double> x = signal(n,
                                   [](double t)
                                   {
                                       return 0.05 + 1e-6 * t + 0.01 * std::sin(kTau * 5 * t / kFs) +
                                              0.002 * std::sin(kTau * 50 * t / kFs + 0.2) +
                                              0.003 * std::sin(kTau * 150 * t / kFs);
                                   });
    FiltFilt highpass(toy.highpass, n);
    FiltFilt notch(toy.notch, n);
    highpass.apply(x, x);
    notch.apply(x, x);
    const std::size_t index[] = { 0, 1, 15, 499, 500, 1250, 2498, 2499 };
    const double want[] = {
        0.00058547737640007684,  0.0020847464532978664,  0.0027627955685486159,  0.0013428284822076236,
        -6.0435964533204269e-05, -0.0029571886059775667, 0.00055690010859041415, -0.00050289989411529115,
    };
    for (std::size_t k = 0; k < std::size(index); ++k)
    {
        INFO("sample " << index[k]);
        CHECK_THAT(x[index[k]], WithinAbs(want[k], 1e-12));
    }
}
