// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <camera/pair_matcher.hpp>
#include <camera/types.hpp>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>

namespace plugins::camera_orbbec_ego::detail
{
inline std::int64_t device_ns(const auto& frame)
{
    const auto us = frame.getTimeStampUs();
    if (us == 0 || us > std::numeric_limits<std::int64_t>::max() / 1000)
        return core::camera::TIME_UNKNOWN;
    return static_cast<std::int64_t>(us * 1000);
}

// The SDK numbers each eye independently. The two sensors share a device clock.
template <typename Frame>
class StereoPairs
{
public:
    using Pair = std::array<std::shared_ptr<Frame>, 2>;
    using Clock = std::chrono::steady_clock;

    explicit StereoPairs(double frame_rate) : m_matcher(static_cast<std::uint64_t>(0.5e9 / frame_rate))
    {
    }

    std::optional<Pair> match(Pair incoming, Clock::time_point now)
    {
        const std::array times{ incoming[0] ? device_ns(*incoming[0]) : core::camera::TIME_UNKNOWN,
                                incoming[1] ? device_ns(*incoming[1]) : core::camera::TIME_UNKNOWN };
        // A batch can finish a waiting pair and start the next one. Offer the older image first.
        const std::size_t first = times[1] < times[0] ? 1 : 0;
        std::optional<Pair> pair;
        for (const auto eye : { first, 1 - first })
        {
            if (!incoming[eye])
                continue;
            if (times[eye] <= m_last_ns[eye])
            {
                if (m_last_report)
                    ++m_unpaired;
                continue;
            }
            m_last_ns[eye] = times[eye];
            auto result = m_matcher.add(eye, std::move(incoming[eye]), times[eye]);
            if (m_last_report)
                m_unpaired += result.dropped[0].has_value() + result.dropped[1].has_value();

            if (result.pair)
            {
                if (!m_last_report)
                    m_last_report = now;
                pair = std::move(result.pair);
            }
        }
        return pair;
    }

    std::uint64_t take_due(Clock::time_point now)
    {
        if (!m_last_report || !m_unpaired || now - *m_last_report < std::chrono::seconds(10))
            return 0;
        m_last_report = now;
        return take_unpaired();
    }

    std::uint64_t take_unpaired()
    {
        return std::exchange(m_unpaired, 0);
    }

private:
    core::camera::PairMatcher<std::shared_ptr<Frame>> m_matcher;
    std::array<std::int64_t, 2> m_last_ns{};
    std::optional<Clock::time_point> m_last_report;
    std::uint64_t m_unpaired = 0;
};
} // namespace plugins::camera_orbbec_ego::detail
