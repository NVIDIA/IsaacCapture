// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_test_macros.hpp>
#include <kavana_plugin/emg_ring.hpp>
#include <kavana_plugin/hold.hpp>

#include <atomic>
#include <cmath>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace plugins::kavana;

namespace
{

constexpr std::int64_t kMs = 1'000'000;

//! A channel-major frame whose value at band channel c, stream sample s is c * 10000 + s.
std::vector<float> frame(std::size_t first_sample, std::size_t samples)
{
    std::vector<float> out(kModelChannels * samples);
    for (std::size_t c = 0; c < kModelChannels; ++c)
        for (std::size_t i = 0; i < samples; ++i)
            out[c * samples + i] = static_cast<float>(c * 10000 + first_sample + i);
    return out;
}

} // namespace

TEST_CASE("the ring keeps the last samples, sample-major in band order, across the wrap", "[kavana][ring]")
{
    EmgRing ring(100);
    ring.reset(4194304.0f, 24);
    EmgRing::Snapshot s;
    CHECK_FALSE(ring.snapshot(10, s));
    CHECK(s.samples.empty());
    CHECK(s.written == 0);

    std::size_t pushed = 0;
    for (int f = 0; f < 9; ++f) // 9 × 13 = 117 samples: wraps the 100-sample ring
    {
        ring.push(frame(pushed, 13), 13, 1000 * kMs + static_cast<std::int64_t>(pushed + 12) * 500'000);
        pushed += 13;
    }
    REQUIRE(ring.snapshot(100, s));
    CHECK(s.written == 117);
    CHECK(s.scale == 4194304.0f);
    CHECK(s.bits == 24);
    CHECK(s.first_ns == 1000 * kMs + 12 * 500'000);
    CHECK(s.newest_ns == 1000 * kMs + 116 * 500'000);
    REQUIRE(s.samples.size() == 100 * kModelChannels);
    for (std::size_t k = 0; k < 100; ++k)
        for (std::size_t c = 0; c < kModelChannels; ++c)
            REQUIRE(s.samples[k * kModelChannels + c] == static_cast<float>(c * 10000 + 17 + k));

    CHECK_THROWS_AS(ring.snapshot(101, s), std::invalid_argument);
    CHECK_THROWS_AS(ring.push(std::vector<float>(7), 1, 0), std::invalid_argument);
}

TEST_CASE("a reset starts a new stream with no samples", "[kavana][ring]")
{
    EmgRing ring(50);
    ring.reset(4194304.0f, 24);
    ring.push(frame(0, 30), 30, 5);
    EmgRing::Snapshot s;
    REQUIRE(ring.snapshot(30, s));
    const std::uint64_t first_stream = s.stream;
    ring.reset(32767.0f, 16);
    CHECK(ring.written() == 0);
    CHECK_FALSE(ring.snapshot(1, s));
    CHECK(s.stream == first_stream + 1);
    CHECK(s.bits == 16);
}

TEST_CASE("lost samples are filled with a straight line, across the wrap", "[kavana][ring]")
{
    EmgRing ring(50);
    ring.reset(4194304.0f, 24);
    ring.push(frame(0, 45), 45, 1);
    ring.push(frame(54, 20), 20, 2, 9); // samples 45..53 lost: the ramp continues through them
    EmgRing::Snapshot s;
    REQUIRE(ring.snapshot(50, s));
    CHECK(s.written == 74);
    CHECK(s.stream == ring.stream());
    for (std::size_t k = 0; k < 50; ++k)
        for (std::size_t c = 0; c < kModelChannels; ++c)
            CHECK(std::abs(s.samples[k * kModelChannels + c] - static_cast<float>(c * 10000 + 24 + k)) < 0.05f);

    ring.reset(4194304.0f, 24);
    ring.push(frame(10, 5), 5, 3, 7); // nothing before the gap to fill from
    CHECK(ring.written() == 5);
}

TEST_CASE("one writer and one reader: every snapshot is a run of consecutive samples", "[kavana][ring]")
{
    EmgRing ring(4000);
    ring.reset(4194304.0f, 24);
    std::atomic<bool> done{ false };
    std::jthread writer( // joins when a REQUIRE below ends the test
        [&]
        {
            for (std::size_t s = 0; s < 40000; s += 20)
                ring.push(frame(s, 20), 20, static_cast<std::int64_t>(s));
            done = true;
        });
    EmgRing::Snapshot s;
    std::size_t checked = 0;
    while (!done || checked == 0)
    {
        if (!ring.snapshot(2500, s))
            continue;
        const float first = s.samples[0];
        bool consecutive = static_cast<std::uint64_t>(first) + 2500 == s.written;
        for (std::size_t k = 0; k < 2500; ++k)
            consecutive = consecutive && s.samples[k * kModelChannels + 3] == 30000.0f + (first + static_cast<float>(k));
        REQUIRE(consecutive);
        ++checked;
    }
    writer.join();
    CHECK(checked > 0);
}

TEST_CASE("hold: start-up is invalid for at most the start-up hold, then released", "[kavana][hold]")
{
    const std::int64_t start = 100 * kMs;
    CHECK(decide_hold(start, std::nullopt, start) == HandHold::Invalid);
    CHECK(decide_hold(start + 4999 * kMs, std::nullopt, start) == HandHold::Invalid);
    CHECK(decide_hold(start + 5000 * kMs, std::nullopt, start) == HandHold::Released);
    CHECK(decide_hold(start + 60000 * kMs, std::nullopt, start) == HandHold::Released);
}

TEST_CASE("hold: live, then the last shape for up to 1 s without new EMG, then invalid", "[kavana][hold]")
{
    const std::int64_t start = 0;
    const std::int64_t angles = 7000 * kMs; // first angles late: never released after them
    CHECK(decide_hold(angles + 100 * kMs, angles, start) == HandHold::Live);
    CHECK(decide_hold(angles + 250 * kMs, angles, start) == HandHold::Live);
    CHECK(decide_hold(angles + 251 * kMs, angles, start) == HandHold::HoldLast);
    CHECK(decide_hold(angles + 1000 * kMs, angles, start) == HandHold::HoldLast);
    CHECK(decide_hold(angles + 1001 * kMs, angles, start) == HandHold::Invalid);
    CHECK(decide_hold(angles + 3600000 * kMs, angles, start) == HandHold::Invalid);

    const HoldTimes custom{ 50 * kMs, 200 * kMs, 1000 * kMs };
    CHECK(decide_hold(angles + 60 * kMs, angles, start, custom) == HandHold::HoldLast);
    CHECK(decide_hold(angles + 201 * kMs, angles, start, custom) == HandHold::Invalid);
    CHECK(decide_hold(2000 * kMs, std::nullopt, start, custom) == HandHold::Released);
    CHECK(std::string(hand_hold_name(HandHold::HoldLast)) == "hold");
}

TEST_CASE("a new finger shape is shown with the next new wrist pose, or after the longest wait", "[kavana][hold]")
{
    const std::int64_t since = 1000 * kMs;
    CHECK(shape_due(since, since, true));
    CHECK_FALSE(shape_due(since, since, false));
    CHECK_FALSE(shape_due(since + 49 * kMs, since, false));
    CHECK(shape_due(since + 49 * kMs, since, true));
    CHECK(shape_due(since + 50 * kMs, since, false));
}
