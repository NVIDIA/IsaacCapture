// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>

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
 * was stands, for a second: the two clocks drift apart by half a millisecond a second at the
 * very most, and a time that may be further out than that is not given. Not safe for two
 * threads at once.
 */
class CounterClock
{
public:
    // A reading of the two clocks that took longer than this was interrupted between them,
    // and its middle is not where the counter was read.
    static constexpr std::int64_t NARROW_READING_NS = 50'000;

    // How long a reading stands for the ones after it that were interrupted.
    static constexpr std::int64_t READING_STANDS_NS = 1'000'000'000;

    CounterClock() = default;

    // For a test, which gives the two clocks: the host's and the counter's, in nanoseconds.
    CounterClock(std::function<std::int64_t()> host_now, std::function<std::uint64_t()> counter_now)
        : m_host_now(std::move(host_now)), m_counter_now(std::move(counter_now))
    {
    }

    /**
     * @param counter_ns A time on the board's counter, in nanoseconds.
     * @return That time on the host's monotonic clock; nothing while the two clocks have
     * not been placed against each other in the last second, as where the counter cannot
     * be read.
     */
    std::optional<std::int64_t> time_of(std::uint64_t counter_ns)
    {
        std::int64_t narrowest = NARROW_READING_NS;
        std::int64_t now = 0;
        for (int attempt = 0; attempt < 4; ++attempt)
        {
            const std::int64_t before = m_host_now();
            const std::uint64_t counter = m_counter_now();
            now = m_host_now();
            if (counter != 0 && now - before < narrowest)
            {
                narrowest = now - before;
                m_offset = before + (now - before) / 2 - static_cast<std::int64_t>(counter);
                m_offset_at = now;
            }
        }
        if (!m_offset || now - m_offset_at > READING_STANDS_NS)
        {
            return std::nullopt;
        }
        return static_cast<std::int64_t>(counter_ns) + *m_offset;
    }

private:
    static std::int64_t monotonic_ns()
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    std::function<std::int64_t()> m_host_now = monotonic_ns;
    std::function<std::uint64_t()> m_counter_now = core::camera::counter_ns;
    std::optional<std::int64_t> m_offset; // the host's clock less the counter, at the last narrow reading
    std::int64_t m_offset_at = 0; // when that reading was, on the host's clock
};

} // namespace core::camera
