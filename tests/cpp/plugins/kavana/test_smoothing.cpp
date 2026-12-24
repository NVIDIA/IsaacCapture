// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <kavana_plugin/sidecar.hpp>
#include <kavana_plugin/smoothing.hpp>

#include <cmath>
#include <limits>
#include <numbers>

using namespace plugins::kavana;
using Catch::Matchers::WithinAbs;

namespace
{

const SmootherSpec kSpec{ "one_euro", 1.0, 0.01, 1.0, 0.5 };

Angles filled(double value)
{
    Angles a{};
    a.fill(value);
    return a;
}

} // namespace

TEST_CASE("One Euro alpha is r / (r + 1) with r = 2 pi f dt", "[kavana][one_euro]")
{
    const double r = 2.0 * std::numbers::pi * 1.0 * 0.1;
    CHECK_THAT(OneEuro::alpha(1.0, 0.1), WithinAbs(r / (r + 1.0), 1e-15));
}

TEST_CASE("One Euro: the first value passes, then each step follows the formula", "[kavana][one_euro]")
{
    OneEuro f(kSpec);
    Angles a = filled(10.0);
    f.apply(a, 0.0);
    CHECK(a[0] == 10.0);

    // Step to 20 after 0.1 s: dx = 100 °/s, dx_hat = alpha(1, 0.1) × 100, cutoff = 1.0 + 0.01 |dx_hat|.
    a = filled(20.0);
    f.apply(a, 0.1);
    const double dx_hat = OneEuro::alpha(1.0, 0.1) * 100.0;
    const double y1 = 10.0 + OneEuro::alpha(1.0 + 0.01 * dx_hat, 0.1) * 10.0;
    CHECK_THAT(a[0], WithinAbs(y1, 1e-12));
    CHECK_THAT(a[19], WithinAbs(y1, 1e-12));

    // Same time again (no new EMG): the output holds.
    a = filled(50.0);
    f.apply(a, 0.1);
    CHECK_THAT(a[3], WithinAbs(y1, 1e-12));

    // A steady input converges.
    for (int k = 2; k < 400; ++k)
    {
        a = filled(20.0);
        f.apply(a, 0.1 * k);
    }
    CHECK_THAT(a[0], WithinAbs(20.0, 1e-3));
}

TEST_CASE("One Euro restarts after a gap over max_gap_s, on reset, and from a non-finite state", "[kavana][one_euro]")
{
    OneEuro f(kSpec);
    Angles a = filled(0.0);
    f.apply(a, 0.0);
    a = filled(30.0);
    f.apply(a, 0.4); // within max_gap_s: smoothed
    CHECK(a[0] < 30.0);
    a = filled(30.0);
    f.apply(a, 1.0); // 0.6 s gap: restart, the value passes
    CHECK(a[0] == 30.0);

    f.reset();
    a = filled(-5.0);
    f.apply(a, 1.1);
    CHECK(a[0] == -5.0);

    a = filled(std::numeric_limits<double>::quiet_NaN());
    f.apply(a, 1.2);
    CHECK(std::isnan(a[0]));
    a = filled(7.0);
    f.apply(a, 1.3); // the state held NaN: restart
    CHECK(a[0] == 7.0);
}

TEST_CASE("One Euro off passes values through", "[kavana][one_euro]")
{
    OneEuro f(SmootherSpec{ "off", 0, 0, 0, 0 });
    Angles a = filled(1.0);
    f.apply(a, 0.0);
    a = filled(9.0);
    f.apply(a, 0.1);
    CHECK(a[0] == 9.0);
}
