// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <media_profiling/clock.hpp>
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
using isaaccapture::media_profiling::ClockSample;
using isaaccapture::media_profiling::Offset;
using isaaccapture::media_profiling::qualify;
struct Observation
{
    isaaccapture::media_transport::FrameTiming sender;
    std::array<std::uint64_t, 8> host{}; // available, decode begin/end, take, pair, processing begin/end, submit.
    bool processed = false;
};
// Timing-only bounded buffers; pixels are never retained for clock qualification.
class Report
{
public:
    explicit Report(std::string path, bool enabled = true) : path(std::move(path)), enabled(enabled)
    {
    }
    void add(const std::string& track,
             const isaaccapture::media_transport::DecodedFrame& frame,
             std::uint64_t take,
             std::uint64_t pair,
             std::uint64_t submit,
             std::uint64_t processing_begin = 0,
             std::uint64_t processing_end = 0)
    {
        if (!enabled)
            return;
        if (!frame.timing)
        {
            ++unqualified;
            ++missing_timing;
            return;
        }
        // Without clock brackets, retain no pending cross-host measurements.
        if (path.empty())
            return;
        auto& q = pending[track];
        if (q.size() == 256)
        {
            q.pop_front();
            ++unqualified;
        }
        q.push_back({ *frame.timing,
                      { frame.transport_available_ns, frame.decode_begin_ns, frame.decode_ready_ns, take, pair,
                        processing_begin ? processing_begin : pair, processing_end ? processing_end : pair, submit },
                      processing_begin != 0 });
    }
    void update()
    {
        // Without clock brackets, retain no pending cross-host measurements.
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
                    std::array<double, 14> t{};
                    for (std::size_t i = 0; i < 6; ++i)
                    {
                        t[i] = double(o.sender.sender_ns[i]) - offset->value;
                    }
                    for (std::size_t i = 0; i < o.host.size(); ++i)
                        t[i + 6] = double(o.host[i]);
                    // Reject negative estimates; never clamp a clock-qualified network span to zero.
                    if (t[6] < t[5] || offset->uncertainty + (t.back() - t.front()) * 200e-6 > 5e6)
                        valid = false;
                    if (valid)
                    {
                        auto& v = values[track];
                        processed[track] = processed[track] || o.processed;
                        if (v.size() < 2048)
                        {
                            std::array<double, 14> row{};
                            for (std::size_t i = 0; i < 13; ++i)
                                row[i] = (t[i + 1] - t[i]) / 1e6;
                            row[13] = (t.back() - t.front()) / 1e6;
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
    std::string print(std::ostream& out, bool verbose = true, const std::string& unavailable = {})
    {
        if (!enabled)
            return {};
        static const std::array<const char*, 14> labels = {
            "SDK ready -> reader ready",         "reader ready -> encoder begin",
            "encoder begin -> encoded ready",    "encoded ready -> publish begin",
            "publish begin -> transport submit", "transport submit -> encoded available",
            "encoded available -> decode begin", "decode begin -> decoded ready",
            "decoded ready -> viewer take",      "viewer take -> pair ready",
            "pair ready -> GPU processing",      "GPU processing",
            "GPU processing -> viewer submit",   "TOTAL SDK ready -> viewer submit"
        };
        std::ostringstream title;
        title << std::fixed << std::setprecision(1) << "Partial P2P: ";
        if (values.empty())
        {
            out << "Partial P2P: UNQUALIFIED — "
                << (!unavailable.empty() ?
                        unavailable :
                    path.empty() ?
                        "supply --clock-file and keep clock_probe.py running" :
                    missing_timing ?
                        "frames lack sender timing; enable sender --profiling on and use a timing-capable transport" :
                        "waiting for complete frame timing and fresh, matching clock brackets")
                << "\n";
            missing_timing = 0;
            return "Partial P2P: UNQUALIFIED";
        }
        for (auto& [track, rows] : values)
        {
            if (verbose)
                out << "\n" << track << " (SDK available -> viewer submission; excludes optical endpoints)\n";
            for (std::size_t col = verbose ? 0 : 13; col < 14; ++col)
            {
                if (!processed[track] && (col == 10 || col == 11))
                    continue;
                std::vector<double> v;
                for (const auto& row : rows)
                    v.push_back(row[col]);
                if (verbose)
                    std::sort(v.begin(), v.end());
                const double mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
                if (verbose)
                    out << std::left << std::setw(41)
                        << ((!processed[track] && col == 12) ? "pair ready -> viewer submit" : labels[col])
                        << std::right << std::fixed << std::setprecision(2) << " mean=" << std::setw(7) << mean
                        << " ms p95=" << std::setw(7)
                        << v[std::min(v.size() - 1, static_cast<std::size_t>(std::ceil(.95 * v.size()) - 1))]
                        << " ms n=" << v.size();
                if (verbose && (col == 5 || col == 13))
                    out << " clock +/-" << uncertainty << " ms";
                if (verbose)
                    out << '\n';
                if (col == 13)
                    title << track << ' ' << mean << " ms | ";
            }
            if (verbose)
                out << '\n';
        }
        if (!verbose)
            out << title.str() << "clock +/-" << uncertainty << " ms (SDK ready -> viewer submit)\n";
        if (verbose)
            out << "Clock uncertainty budget +/-5 ms; unqualified=" << unqualified
                << "; missing timing=" << missing_timing << "\n";
        values.clear();
        processed.clear();
        uncertainty = 0;
        missing_timing = 0;
        return title.str();
    }

private:
    std::string path;
    bool enabled;
    std::map<std::string, std::deque<Observation>> pending;
    std::map<std::string, std::vector<std::array<double, 14>>> values;
    std::map<std::string, bool> processed;
    double uncertainty = 0;
    std::uint64_t unqualified = 0, missing_timing = 0, next_poll = 0;
};
}
