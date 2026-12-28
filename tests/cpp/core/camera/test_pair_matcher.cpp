// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <camera/pair_matcher.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <memory>
#include <string>

using core::camera::PairMatcher;

namespace
{

// Sensors at 30 frames a second: images less than half a frame apart are of one moment.
constexpr std::uint64_t FRAME_NS = 33'333'333;
constexpr std::uint64_t TOLERANCE_NS = FRAME_NS / 2;

} // namespace

TEST_CASE("two images of one moment are a pair, whichever sensor's comes first", "[unit][camera]")
{
    PairMatcher<std::string> matcher(TOLERANCE_NS);
    auto first = matcher.add(0, "left 1", 1'000'000);
    REQUIRE_FALSE(first.pair.has_value());
    REQUIRE_FALSE(first.dropped[0].has_value());
    auto second = matcher.add(1, "right 1", 1'040'000);
    REQUIRE(second.pair.has_value());
    REQUIRE((*second.pair)[0] == "left 1");
    REQUIRE((*second.pair)[1] == "right 1");
    REQUIRE(second.apart_ns == 40'000);
    REQUIRE_FALSE(second.dropped[0].has_value());
    REQUIRE_FALSE(second.dropped[1].has_value());

    // The next moment, the other sensor first: the pair is still by sensor, and the offset
    // is still sensor 1's start after sensor 0's.
    REQUIRE_FALSE(matcher.add(1, "right 2", 1'000'000 + FRAME_NS).pair.has_value());
    auto third = matcher.add(0, "left 2", 1'000'000 + FRAME_NS + 25'000);
    REQUIRE(third.pair.has_value());
    REQUIRE((*third.pair)[0] == "left 2");
    REQUIRE((*third.pair)[1] == "right 2");
    REQUIRE(third.apart_ns == -25'000);
}

TEST_CASE("images exactly the tolerance apart are a pair, and one nanosecond more are not", "[unit][camera]")
{
    PairMatcher<int> near(TOLERANCE_NS);
    REQUIRE_FALSE(near.add(0, 1, 0).pair.has_value());
    REQUIRE(near.add(1, 2, TOLERANCE_NS).pair.has_value());

    PairMatcher<int> far(TOLERANCE_NS);
    REQUIRE_FALSE(far.add(0, 1, 0).pair.has_value());
    auto apart = far.add(1, 2, TOLERANCE_NS + 1);
    REQUIRE_FALSE(apart.pair.has_value());
    REQUIRE(apart.dropped[0] == 1); // the older has missed its partner
    REQUIRE_FALSE(apart.dropped[1].has_value());
}

TEST_CASE("a sensor's newer image takes the place of the one that waited", "[unit][camera]")
{
    // The other sensor skipped a capture: its partner is given back, and the next pair is found.
    PairMatcher<std::string> matcher(TOLERANCE_NS);
    REQUIRE_FALSE(matcher.add(0, "left 1", 0).pair.has_value());
    auto replaced = matcher.add(0, "left 2", FRAME_NS);
    REQUIRE_FALSE(replaced.pair.has_value());
    REQUIRE(replaced.dropped[0] == "left 1");
    auto paired = matcher.add(1, "right 2", FRAME_NS + 10'000);
    REQUIRE(paired.pair.has_value());
    REQUIRE((*paired.pair)[0] == "left 2");
    REQUIRE((*paired.pair)[1] == "right 2");
}

TEST_CASE("of two images that are not of one moment the older is dropped and the newer waits", "[unit][camera]")
{
    PairMatcher<std::string> matcher(TOLERANCE_NS);
    REQUIRE_FALSE(matcher.add(0, "left 1", 0).pair.has_value());
    // The right sensor's first image was lost; its second comes a frame later.
    auto mismatch = matcher.add(1, "right 2", FRAME_NS);
    REQUIRE_FALSE(mismatch.pair.has_value());
    REQUIRE(mismatch.dropped[0] == "left 1");
    REQUIRE_FALSE(mismatch.dropped[1].has_value());
    // The newer one waited, and pairs with its own partner.
    auto paired = matcher.add(0, "left 2", FRAME_NS + 3'000);
    REQUIRE(paired.pair.has_value());
    REQUIRE((*paired.pair)[1] == "right 2");
    REQUIRE(paired.apart_ns == -3'000);

    // The same with the sensors the other way round: the older is the one that was added last.
    PairMatcher<std::string> other(TOLERANCE_NS);
    REQUIRE_FALSE(other.add(1, "right 2", FRAME_NS).pair.has_value());
    auto late = other.add(0, "left 1", 0);
    REQUIRE_FALSE(late.pair.has_value());
    REQUIRE(late.dropped[0] == "left 1");
    REQUIRE(other.add(0, "left 2", FRAME_NS).pair.has_value());
}

TEST_CASE("a sensor whose images come a whole frame late finds no partner", "[unit][camera]")
{
    // One image of each sensor waits, so a sensor that is handed over after the other's next
    // image never pairs. A camera reports that by its own means: no frame set goes out.
    PairMatcher<int> matcher(TOLERANCE_NS);
    int pairs = 0;
    int dropped = 0;
    const auto count = [&](const PairMatcher<int>::Result& result)
    {
        pairs += result.pair.has_value() ? 1 : 0;
        dropped += (result.dropped[0].has_value() ? 1 : 0) + (result.dropped[1].has_value() ? 1 : 0);
    };
    count(matcher.add(0, 1, 0));
    for (int moment = 1; moment < 20; ++moment)
    {
        count(matcher.add(0, moment + 1, moment * FRAME_NS)); // the left image of this moment
        count(matcher.add(1, moment, (moment - 1) * FRAME_NS)); // the right image of the one before
    }
    REQUIRE(pairs == 0);
    REQUIRE(dropped == 38); // every image but the one that waits
}

TEST_CASE("a matcher that is cleared gives back what waited, and takes images that own something", "[unit][camera]")
{
    PairMatcher<std::unique_ptr<int>> matcher(TOLERANCE_NS);
    REQUIRE_FALSE(matcher.add(1, std::make_unique<int>(7), 0).pair.has_value());
    auto waited = matcher.clear();
    REQUIRE_FALSE(waited[0].has_value());
    REQUIRE(waited[1].has_value());
    REQUIRE(**waited[1] == 7);
    // Nothing waits any more: the next image has no partner yet.
    REQUIRE_FALSE(matcher.add(0, std::make_unique<int>(8), 0).pair.has_value());
    REQUIRE_FALSE(matcher.clear()[1].has_value());
}
