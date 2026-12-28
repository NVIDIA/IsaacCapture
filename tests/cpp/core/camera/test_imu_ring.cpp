// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <camera/imu_ring.hpp>
#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <cstdint>
#include <fcntl.h>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace core::camera;

namespace
{

// A sample that says which one it is in every field, so that one made of two halves shows.
ImuSample sample_of(std::uint64_t number)
{
    const auto value = static_cast<float>(number % 4096);
    return { static_cast<std::int64_t>(number),
             static_cast<std::int64_t>(number),
             { value, value, value },
             { value, value, value } };
}

bool is_whole(const ImuSample& sample, std::uint64_t number)
{
    const ImuSample expected = sample_of(number);
    return sample.time_ns == expected.time_ns && sample.device_time_ns == expected.device_time_ns &&
           sample.acceleration == expected.acceleration && sample.angular_velocity == expected.angular_velocity;
}

void write_numbers(ImuRing& ring, std::uint64_t begin, std::uint64_t end)
{
    for (std::uint64_t number = begin; number < end; ++number)
    {
        const ImuSample sample = sample_of(number);
        ring.write({ &sample, 1 });
    }
}

// What a reader in another process maps: the same memory through a descriptor of its own.
ImuRingView view_of(const ImuRing& ring)
{
    return ImuRingView(UniqueFd(::fcntl(ring.descriptor(), F_DUPFD_CLOEXEC, 0)), ring.capacity());
}

} // namespace

TEST_CASE("a ring of inertial samples gives a reader the range it asks for", "[unit][camera][imu_ring]")
{
    ImuRing ring(16, "test_imu");
    const ImuRingView view = view_of(ring);
    REQUIRE(view.written() == 0);
    REQUIRE(view.read(0, 10).empty());

    write_numbers(ring, 0, 10);
    REQUIRE(ring.written() == 10);
    REQUIRE(view.written() == 10);
    const std::vector<ImuSample> middle = view.read(3, 7);
    REQUIRE(middle.size() == 4);
    for (std::uint64_t i = 0; i < middle.size(); ++i)
    {
        REQUIRE(is_whole(middle[i], 3 + i));
    }
    // A range that reaches past what was written ends there, and one that is empty is empty.
    REQUIRE(view.read(8, 100).size() == 2);
    REQUIRE(view.read(10, 20).empty());
    REQUIRE(view.read(7, 3).empty());
}

TEST_CASE("a ring of inertial samples keeps the newest, and a reader that is late gets those", "[unit][camera][imu_ring]")
{
    ImuRing ring(16, "test_imu");
    const ImuRingView view = view_of(ring);
    write_numbers(ring, 0, 100);

    // One place is the owner's next, so the newest fifteen can be had; a sample keeps its number.
    const std::vector<ImuSample> late = view.read(0, 100);
    REQUIRE(late.size() == 15);
    for (std::uint64_t i = 0; i < late.size(); ++i)
    {
        REQUIRE(is_whole(late[i], 85 + i));
    }
    REQUIRE(view.read(0, 80).empty());
    REQUIRE(view.read(90, 95).size() == 5);
}

TEST_CASE("a ring of inertial samples has a capacity a ring can have", "[unit][camera][imu_ring]")
{
    REQUIRE_THROWS_AS(ImuRing(1, "test_imu"), std::invalid_argument);
    REQUIRE_THROWS_AS(ImuRing(MAX_IMU_SAMPLES + 1, "test_imu"), std::invalid_argument);
    ImuRing ring(2, "test_imu");
    // A view of more than the ring's memory holds is refused: it would read past it.
    REQUIRE_THROWS_AS(ImuRingView(UniqueFd(::fcntl(ring.descriptor(), F_DUPFD_CLOEXEC, 0)), 4096), std::invalid_argument);
}

TEST_CASE("a reader never gets half a sample while the owner writes", "[unit][camera][imu_ring]")
{
    ImuRing ring(64, "test_imu");
    const ImuRingView view = view_of(ring);
    constexpr std::uint64_t TOTAL = 400'000;
    std::jthread writer([&ring] { write_numbers(ring, 0, TOTAL); });

    std::uint64_t next = 0;
    std::uint64_t taken = 0;
    while (next < TOTAL)
    {
        const std::uint64_t written = view.written();
        const std::vector<ImuSample> samples = view.read(next, written);
        // What comes back is the end of the range: the oldest may be gone, the newest are not.
        const std::uint64_t first = written - samples.size();
        for (std::uint64_t i = 0; i < samples.size(); ++i)
        {
            if (!is_whole(samples[i], first + i))
            {
                FAIL("sample " << first + i << " is not the one that was written");
            }
        }
        taken += samples.size();
        next = written;
    }
    REQUIRE(taken > 0);
}
