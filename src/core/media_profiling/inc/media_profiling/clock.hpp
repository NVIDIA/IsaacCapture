// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>
namespace isaaccapture::media_profiling
{
// Remote-minus-local offset bounded by bracketing probes, a 200 ppm drift allowance,
// five-second freshness and five-millisecond uncertainty limits. No modality assumptions.
struct ClockSample
{
    std::uint64_t begin = 0, end = 0, remote = 0;
};
struct Offset
{
    double value = 0, uncertainty = 0;
};
inline std::optional<Offset> qualify(const std::vector<ClockSample>& samples, std::uint64_t host)
{
    constexpr double max_age_ns = 5e9, drift_fraction = 200e-6, max_uncertainty_ns = 5e6;
    const ClockSample* before = nullptr;
    const ClockSample* after = nullptr;
    for (const auto& s : samples)
    {
        if (!s.begin || s.end < s.begin || !s.remote)
            continue; // Discard malformed probes without poisoning otherwise valid brackets.
        if (s.end <= host && (!before || s.end > before->end))
            before = &s;
        if (s.begin >= host && (!after || s.begin < after->begin))
            after = &s;
    }
    if (!before || !after)
        return {};
    double low = -std::numeric_limits<double>::infinity(), high = std::numeric_limits<double>::infinity();
    for (const auto* s : { before, after })
    {
        const double age = std::max(std::abs(double(host) - s->begin), std::abs(double(host) - s->end));
        if (age > max_age_ns)
            return {};
        const double drift = age * drift_fraction;
        low = std::max(low, double(s->remote) - s->end - drift);
        high = std::min(high, double(s->remote) - s->begin + drift);
    }
    if (low > high || (high - low) / 2 > max_uncertainty_ns)
        return {};
    return Offset{ (low + high) / 2, (high - low) / 2 };
}
}
