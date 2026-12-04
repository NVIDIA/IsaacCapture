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

// Two clocks a test moves: the host's, and a counter that is `behind` it. Reading the counter
// takes `reading_ns` of the host's clock, half of it before the counter is read.
struct Clocks
{
    std::int64_t host = 5'000'000'000;
    std::int64_t behind = 3'000'000'000;
    std::int64_t reading_ns = 200;

    CounterClock clock()
    {
        return CounterClock([this] { return host; },
                            [this]
                            {
                                host += reading_ns / 2;
                                const std::uint64_t counter = static_cast<std::uint64_t>(host - behind);
                                host += reading_ns - reading_ns / 2;
                                return counter;
                            });
    }
};

constexpr std::int64_t INTERRUPTED_NS = CounterClock::NARROW_READING_NS + 10'000;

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

TEST_CASE("a reading of the two clocks that was interrupted is not used", "[unit][camera][counter_clock]")
{
    Clocks clocks;
    CounterClock clock = clocks.clock();
    const std::int64_t placed = clocks.behind;
    REQUIRE(clock.time_of(1'000) == std::optional<std::int64_t>(1'000 + placed));

    // A frame later the clocks are further apart and every reading takes too long: the
    // reading before stands.
    clocks.host += 33'000'000;
    clocks.behind += 20'000;
    clocks.reading_ns = INTERRUPTED_NS;
    REQUIRE(clock.time_of(2'000) == std::optional<std::int64_t>(2'000 + placed));

    // The next reading that is not interrupted places the clocks as they are now.
    clocks.reading_ns = 200;
    REQUIRE(clock.time_of(3'000) == std::optional<std::int64_t>(3'000 + clocks.behind));
}

TEST_CASE("a reading of the two clocks stands for a second, and no longer", "[unit][camera][counter_clock]")
{
    Clocks clocks;
    CounterClock clock = clocks.clock();
    const std::int64_t placed = clocks.behind;
    REQUIRE(clock.time_of(1'000).has_value());

    // Readings are interrupted from here on. Short of a second the last good one stands.
    clocks.reading_ns = INTERRUPTED_NS;
    clocks.host += CounterClock::READING_STANDS_NS - 1'000'000;
    REQUIRE(clock.time_of(2'000) == std::optional<std::int64_t>(2'000 + placed));

    // Past it no time is given: the clocks may have moved apart since.
    clocks.host += 1'000'000;
    REQUIRE_FALSE(clock.time_of(3'000).has_value());

    // A minute on they are 10 ms further apart, and the old reading would be 10 ms out.
    clocks.host += 60'000'000'000;
    clocks.behind += 10'000'000;
    REQUIRE_FALSE(clock.time_of(4'000).has_value());

    // The first reading that is not interrupted places them again.
    clocks.reading_ns = 200;
    REQUIRE(clock.time_of(5'000) == std::optional<std::int64_t>(5'000 + clocks.behind));
    REQUIRE(clock.time_of(6'000) == std::optional<std::int64_t>(6'000 + clocks.behind));
}
