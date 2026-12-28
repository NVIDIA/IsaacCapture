// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace core::media_codec
{

// One caller owns the device. The abort callback must release its blocking
// calls without waiting for that caller or re-entering this watchdog.
class DeviceWatchdog
{
public:
    using Clock = std::chrono::steady_clock;

    explicit DeviceWatchdog(std::function<void()> abort)
        : abort_(std::move(abort)), worker_(&DeviceWatchdog::watch, this)
    {
    }

    ~DeviceWatchdog()
    {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        changed_.notify_one();
        worker_.join();
    }

    void arm(Clock::duration timeout = std::chrono::seconds(2))
    {
        std::lock_guard lock(mutex_);
        expired_ = false;
        deadline_ = Clock::now() + timeout;
        changed_.notify_one();
    }

    // Synchronize with any in-flight abort before reusing or releasing the device.
    bool disarm()
    {
        std::lock_guard lock(mutex_);
        deadline_ = Clock::time_point::max();
        changed_.notify_one();
        return expired_;
    }

    bool expired() const
    {
        return expired_;
    }

    // A blocking driver can still return EAGAIN. Back off only on repeated
    // transient failures, never on the normal blocking dequeue path.
    template <typename Operation>
    int retry(Operation operation)
    {
        unsigned retries = 0;
        while (!expired_)
        {
            const int result = operation();
            if (expired_)
            {
                break;
            }
            if (result >= 0 || (errno != EAGAIN && errno != EINTR))
            {
                return result;
            }
            if (++retries > 2)
            {
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
        }
        errno = ETIMEDOUT;
        return -1;
    }

private:
    void watch()
    {
        std::unique_lock lock(mutex_);
        while (!stopping_)
        {
            changed_.wait(lock, [&] { return stopping_ || deadline_ != Clock::time_point::max(); });
            const auto deadline = deadline_;
            if (!changed_.wait_until(lock, deadline, [&] { return stopping_ || deadline_ != deadline; }))
            {
                expired_ = true;
                deadline_ = Clock::time_point::max();
                abort_();
            }
        }
    }

    std::function<void()> abort_;
    std::mutex mutex_;
    std::condition_variable changed_;
    Clock::time_point deadline_ = Clock::time_point::max();
    bool stopping_ = false;
    std::atomic_bool expired_ = false;
    std::thread worker_;
};

}
