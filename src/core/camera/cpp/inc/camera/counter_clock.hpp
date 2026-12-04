// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstdint>
#include <optional>

namespace core::camera
{

/**
 * @brief How many ticks a second the board's counter makes; 0 where it cannot be read. The
 * counter is the processor's own (Arm's generic timer), and a Jetson's camera SDKs stamp an
 * image's start of frame with it: some in its ticks, some in nanoseconds.
 */
inline std::uint64_t counter_hz()
{
#if defined(__aarch64__)
    std::uint64_t hz = 0;
    asm volatile("mrs %0, cntfrq_el0" : "=r"(hz));
    return hz;
#else
    return 0;
#endif
}

// A number of the counter's ticks in nanoseconds; 0 where the counter cannot be read.
inline std::uint64_t counter_ticks_to_ns(std::uint64_t ticks)
{
    const std::uint64_t hz = counter_hz();
    return hz == 0 ? 0 : (ticks / hz) * 1'000'000'000ull + (ticks % hz) * 1'000'000'000ull / hz;
}

// The board's counter now, in nanoseconds; 0 where it cannot be read.
inline std::uint64_t counter_ns()
{
#if defined(__aarch64__)
    std::uint64_t ticks = 0;
    asm volatile("isb; mrs %0, cntvct_el0" : "=r"(ticks));
    return counter_ticks_to_ns(ticks);
#else
    return 0;
#endif
}

/**
 * @brief Places a time on the board's counter on the host's monotonic clock, which a frame
 * set's timeline is on. The two clocks are read together, and only a reading that was not
 * interrupted counts: the narrowest of a few. Where none is narrow enough the last one that
 * was stands, since the two clocks drift apart by half a millisecond a second at the very
 * most. Not safe for two threads at once.
 */
class CounterClock
{
public:
    /**
     * @param counter_ns A time on the board's counter, in nanoseconds.
     * @return That time on the host's monotonic clock; nothing while the two clocks have
     * never been placed against each other, as where the counter cannot be read.
     */
    std::optional<std::int64_t> time_of(std::uint64_t counter_ns)
    {
        std::int64_t narrowest = NARROW_READING_NS;
        for (int attempt = 0; attempt < 4; ++attempt)
        {
            const std::int64_t before = now_ns();
            const std::uint64_t counter = core::camera::counter_ns();
            const std::int64_t after = now_ns();
            if (counter != 0 && after - before < narrowest)
            {
                narrowest = after - before;
                m_offset = before + (after - before) / 2 - static_cast<std::int64_t>(counter);
            }
        }
        return m_offset ? std::optional(static_cast<std::int64_t>(counter_ns) + *m_offset) : std::nullopt;
    }

private:
    // A reading of the two clocks that took longer than this was interrupted between them,
    // and its middle is not where the counter was read.
    static constexpr std::int64_t NARROW_READING_NS = 50'000;

    static std::int64_t now_ns()
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    std::optional<std::int64_t> m_offset; // the host's clock less the counter, at the last narrow reading
};

} // namespace core::camera
