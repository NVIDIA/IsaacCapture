// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <camera/counter_clock.hpp>
#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <optional>

using namespace core::camera;

namespace
{

std::int64_t host_ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

} // namespace

TEST_CASE("a time on the board's counter is placed on the host's clock", "[unit][camera][counter_clock]")
{
    CounterClock clock;
    if (counter_hz() == 0)
    {
        // A machine without the counter: nothing is read, and no time is made up.
        REQUIRE(counter_ns() == 0);
        REQUIRE(counter_ticks_to_ns(12345) == 0);
        REQUIRE_FALSE(clock.time_of(12345).has_value());
        return;
    }
    // A second of ticks is a second, whatever the counter's rate, and large counts keep their
    // nanoseconds.
    REQUIRE(counter_ticks_to_ns(counter_hz()) == 1'000'000'000);
    REQUIRE(counter_ticks_to_ns(counter_hz() * 1'000'000) == 1'000'000'000'000'000);
    REQUIRE(counter_ticks_to_ns(0) == 0);

    // The counter read now is now on the host's clock, to within the time the test takes.
    const std::int64_t before = host_ns();
    const std::uint64_t counter = counter_ns();
    const std::optional<std::int64_t> placed = clock.time_of(counter);
    const std::int64_t after = host_ns();
    REQUIRE(counter != 0);
    REQUIRE(placed.has_value());
    REQUIRE(*placed >= before - 1'000'000);
    REQUIRE(*placed <= after + 1'000'000);

    // Two times keep their distance, and an earlier one is placed earlier: the clock moves
    // against the counter by far less than a microsecond between two calls.
    const std::optional<std::int64_t> earlier = clock.time_of(counter - 5'000'000);
    REQUIRE(earlier.has_value());
    REQUIRE(std::llabs((*placed - *earlier) - 5'000'000) < 100'000);
}
