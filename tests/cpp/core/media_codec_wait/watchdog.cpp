// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_test_macros.hpp>
#include <media_codec/cpp/device_watchdog.hpp>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <future>
#include <thread>

using core::media_codec::DeviceWatchdog;
using namespace std::chrono_literals;

TEST_CASE("Timeout releases a blocked dequeue and stops retries", "[media_codec][unit]")
{
    std::promise<void> released;
    auto release = released.get_future();
    DeviceWatchdog timer([&] { released.set_value(); });
    timer.arm(75ms);
    unsigned calls = 0;
    const auto result = timer.retry(
        [&]
        {
            ++calls;
            release.wait();
            errno = EAGAIN;
            return -1;
        });
    const auto error = errno;
    REQUIRE(timer.disarm());
    CHECK(result == -1);
    CHECK(error == ETIMEDOUT);
    CHECK(calls == 1);

    timer.arm();
    CHECK_FALSE(timer.expired());
    CHECK_FALSE(timer.disarm());
}

TEST_CASE("Completion waits for an abort that has already started", "[media_codec][unit]")
{
    std::promise<void> aborting, release;
    auto finish = release.get_future();
    DeviceWatchdog timer(
        [&]
        {
            aborting.set_value();
            finish.wait();
        });
    timer.arm(1ms);
    aborting.get_future().wait();
    auto completion = std::async(std::launch::async, [&] { return timer.disarm(); });
    const auto state = completion.wait_for(20ms);
    release.set_value();
    CHECK(state == std::future_status::timeout);
    CHECK(completion.get());
}

TEST_CASE("Completion and destruction cancel pending deadlines", "[media_codec][unit]")
{
    std::atomic_bool aborted = false;
    {
        DeviceWatchdog timer([&] { aborted = true; });
        timer.arm(20ms);
        CHECK_FALSE(timer.disarm());
        timer.arm(1h);
        std::this_thread::sleep_for(40ms);
        CHECK_FALSE(timer.expired());
    }
    CHECK_FALSE(aborted);
}

TEST_CASE("Only transient dequeue errors are retried", "[media_codec][unit]")
{
    DeviceWatchdog timer([] {});
    timer.arm();
    unsigned attempts = 0;
    const int result = timer.retry(
        [&]
        {
            ++attempts;
            errno = attempts == 1 ? EINTR : EAGAIN;
            return attempts == 5 ? 0 : -1;
        });
    CHECK(result == 0);
    CHECK(attempts == 5);
    CHECK(timer.retry(
              []
              {
                  errno = EIO;
                  return -1;
              }) == -1);
    CHECK_FALSE(timer.disarm());
}
