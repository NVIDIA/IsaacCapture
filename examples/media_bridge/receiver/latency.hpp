// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <media_transport/transport.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <deque>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace latency
{
inline std::uint64_t now()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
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
    const ClockSample* before = nullptr;
    const ClockSample* after = nullptr;
    for (const auto& s : samples)
    {
        if (!s.begin || s.end < s.begin || !s.remote)
            return {};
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
        if (age > 5e9)
            return {};
        const double drift = age * 200e-6;
        low = std::max(low, double(s->remote) - s->end - drift);
        high = std::min(high, double(s->remote) - s->begin + drift);
    }
    if (low > high || (high - low) / 2 > 5e6)
        return {};
    return Offset{ (low + high) / 2, (high - low) / 2 };
}
struct Observation
{
    isaaccapture::media_transport::FrameTiming sender;
    std::array<std::uint64_t, 6> host{}; // available, decode begin/end, take, pair ready, submit begin.
};
// Timing-only bounded buffers; pixels are never retained for clock qualification.
class Report
{
public:
    explicit Report(std::string path) : path(std::move(path))
    {
    }
    void add(const std::string& track,
             const isaaccapture::media_transport::DecodedFrame& frame,
             std::uint64_t take,
             std::uint64_t pair,
             std::uint64_t submit)
    {
        if (path.empty())
            return;
        if (!frame.timing)
        {
            ++unqualified;
            return;
        }
        auto& q = pending[track];
        if (q.size() == 256)
        {
            q.pop_front();
            ++unqualified;
        }
        q.push_back(
            { *frame.timing,
              { frame.transport_available_ns, frame.decode_begin_ns, frame.decode_ready_ns, take, pair, submit } });
    }
    void update()
    {
        if (path.empty())
            return;
        const auto current = now();
        if (current < next_poll)
            return;
        next_poll = current + 200000000ULL;
        std::ifstream in(path);
        std::string magic;
        std::uint64_t boot = 0;
        std::vector<ClockSample> samples;
        ClockSample s;
        if (in >> magic >> boot && magic == "MB_CLOCK_1")
            while (samples.size() < 16 && in >> s.begin >> s.end >> s.remote)
                samples.push_back(s);
        for (auto& [track, q] : pending)
            while (!q.empty())
            {
                auto& o = q.front();
                const auto offset = qualify(samples, o.host.back());
                if (!offset && current >= o.host.back() && current - o.host.back() < 2'000'000'000ULL)
                    break;
                bool valid = offset && boot == o.sender.boot_id;
                for (std::size_t i = 0; i < o.host.size(); ++i)
                    valid = valid && o.host[i] && (!i || o.host[i] >= o.host[i - 1]);
                for (std::size_t i = 0; i < o.sender.sender_ns.size(); ++i)
                    valid = valid && o.sender.sender_ns[i] && (!i || o.sender.sender_ns[i] >= o.sender.sender_ns[i - 1]);
                if (valid)
                {
                    std::array<double, 12> t{};
                    for (std::size_t i = 0; i < 6; ++i)
                    {
                        t[i] = double(o.sender.sender_ns[i]) - offset->value;
                        t[i + 6] = double(o.host[i]);
                    }
                    // Reject negative estimates; never clamp a clock-qualified network span to zero.
                    if (t[6] < t[5] || offset->uncertainty + (t.back() - t.front()) * 200e-6 > 5e6)
                        valid = false;
                    if (valid)
                    {
                        auto& v = values[track];
                        if (v.size() < 2048)
                        {
                            std::array<double, 12> row{};
                            for (std::size_t i = 0; i < 11; ++i)
                                row[i] = (t[i + 1] - t[i]) / 1e6;
                            row[11] = (t.back() - t.front()) / 1e6;
                            v.push_back(row);
                        }
                        else
                            ++unqualified;
                        uncertainty =
                            std::max(uncertainty, (offset->uncertainty + (t.back() - t.front()) * 200e-6) / 1e6);
                    }
                }
                if (!valid)
                    ++unqualified;
                q.pop_front();
            }
    }
    std::string print(std::ostream& out)
    {
        static const std::array<const char*, 12> labels = {
            "SDK ready -> reader ready",         "reader ready -> encoder begin",
            "encoder begin -> encoded ready",    "encoded ready -> publish begin",
            "publish begin -> transport submit", "transport submit -> encoded available",
            "encoded available -> decode begin", "decode begin -> decoded ready",
            "decoded ready -> viewer take",      "viewer take -> pair ready",
            "pair ready -> viewer submit",       "TOTAL SDK ready -> viewer submit"
        };
        std::ostringstream title;
        title << std::fixed << std::setprecision(1) << "Partial P2P: ";
        if (values.empty())
        {
            out << "Partial P2P: UNQUALIFIED (waiting for frame timing and fresh clock brackets)\n";
            return "Partial P2P: UNQUALIFIED";
        }
        for (auto& [track, rows] : values)
        {
            out << "\n" << track << " (SDK available -> viewer submission; excludes optical endpoints)\n";
            for (std::size_t col = 0; col < 12; ++col)
            {
                std::vector<double> v;
                for (const auto& row : rows)
                    v.push_back(row[col]);
                std::sort(v.begin(), v.end());
                const double mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
                out << std::left << std::setw(41) << labels[col] << std::right << std::fixed << std::setprecision(2)
                    << " mean=" << std::setw(7) << mean << " ms p95=" << std::setw(7)
                    << v[std::min(v.size() - 1, static_cast<std::size_t>(std::ceil(.95 * v.size()) - 1))]
                    << " ms n=" << v.size();
                if (col == 5 || col == 11)
                    out << " clock +/-" << uncertainty << " ms";
                out << '\n';
                if (col == 11)
                    title << track << ' ' << mean << " ms | ";
            }
            out << '\n';
        }
        out << "Clock uncertainty budget +/-5 ms; unqualified=" << unqualified << "\n";
        values.clear();
        uncertainty = 0;
        return title.str();
    }

private:
    std::string path;
    std::map<std::string, std::deque<Observation>> pending;
    std::map<std::string, std::vector<std::array<double, 12>>> values;
    double uncertainty = 0;
    std::uint64_t unqualified = 0, next_poll = 0;
};
}
