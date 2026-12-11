// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <log_bridge/logger.hpp>
#include <media_profiling/clock.hpp>
#include <media_transport/provider.hpp>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <csignal>
#include <deque>
#include <fstream>
#include <iostream>
#include <thread>
namespace mt = isaaccapture::media_transport;
namespace mp = isaaccapture::media_profiling;
namespace
{
using namespace std::chrono_literals;
std::atomic<bool> stop{ false };
static_assert(std::atomic<bool>::is_always_lock_free);
void interrupt(int)
{
    stop.store(true, std::memory_order_relaxed);
}
std::uint64_t now()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
std::uint64_t boot_id()
{
    std::ifstream in("/proc/sys/kernel/random/boot_id");
    std::string s;
    in >> s;
    if (s.empty())
        throw std::runtime_error("Cannot read boot identity");
    std::uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s)
        h = (h ^ c) * 1099511628211ULL;
    return h;
}
int number(const std::string& s)
{
    int n = 0;
    auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (e != std::errc{} || p != s.data() + s.size() || n < 1 || n > 50400)
        throw std::invalid_argument("seconds must be 1..50400");
    return n;
}
struct Observation
{
    std::uint64_t clock, capture, take;
};
struct Channel
{
    mt::StreamConfig config;
    std::uint32_t samples;
    std::uint64_t period, sequence = 0, next = 0, received = 0, bytes = 0, last_arrival = 0, max_gap = 0, late = 0,
                          qualified = 0, unqualified = 0;
    double residence_sum = 0, latency_sum = 0, uncertainty = 0;
    std::deque<Observation> pending;
    std::shared_ptr<mt::StreamPublisher> publisher;
    std::shared_ptr<mt::StreamSubscriber> subscriber;
};
std::vector<std::uint8_t> payload(const Channel& c, std::uint64_t seq)
{
    std::vector<std::uint8_t> b(std::size_t(c.samples) * c.config.format.channels * 2);
    for (std::size_t i = 0; i < b.size() / 2; ++i)
    {
        auto v = std::uint16_t((seq * c.samples + i) * 97);
        b[2 * i] = v & 255;
        b[2 * i + 1] = v >> 8;
    }
    return b;
}
void clocks(std::vector<Channel>& channels, const std::string& path)
{
    std::ifstream in(path);
    std::string magic;
    std::uint64_t boot = 0;
    std::vector<mp::ClockSample> samples;
    mp::ClockSample s;
    if (in >> magic >> boot && magic == "MB_CLOCK_1")
        while (samples.size() < 16 && in >> s.begin >> s.end >> s.remote)
            samples.push_back(s);
    const auto current = now();
    for (auto& c : channels)
        while (!c.pending.empty())
        {
            auto o = c.pending.front();
            auto offset = mp::qualify(samples, o.take);
            if (!offset && !path.empty() && current - o.take < 2000000000ULL)
                break;
            double span = offset ? double(o.take) - double(o.capture) + offset->value : -1;
            double bound = offset ? offset->uncertainty + std::max(0.0, span) * 200e-6 : 0;
            if (offset && boot == o.clock && span >= 0 && bound <= 5e6)
            {
                ++c.qualified;
                c.latency_sum += span / 1e6;
                c.uncertainty = std::max(c.uncertainty, bound / 1e6);
            }
            else
                ++c.unqualified;
            c.pending.pop_front();
        }
}
}
int main(int argc, char** argv)
{
    try
    {
        std::string role, url, peer = "source", modality = "both", library, token_file, clock_file;
        int seconds = 60;
        for (int i = 1; i < argc; ++i)
        {
            std::string key = argv[i];
            if (key == "--help")
            {
                std::cout
                    << "media_bridge_streams --role send|receive --url tcp[-listen]://IP:PORT/IDENTITY\n"
                       "  [--peer source] [--modality audio|tactile|both] [--seconds 60]\n"
                       "  [--clock-file FILE] [--transport-plugin LIBRARY --token-file FILE]\n"
                       "Synthetic PCM and tactile blocks; verifies every received byte. No audio playback or actuator output.\n";
                return 0;
            }
            if (i + 1 == argc)
                throw std::invalid_argument("Missing option value");
            std::string value = argv[++i];
            if (key == "--role")
                role = value;
            else if (key == "--url")
                url = value;
            else if (key == "--peer")
                peer = value;
            else if (key == "--modality")
                modality = value;
            else if (key == "--seconds")
                seconds = number(value);
            else if (key == "--clock-file")
                clock_file = value;
            else if (key == "--transport-plugin")
                library = value;
            else if (key == "--token-file")
                token_file = value;
            else
                throw std::invalid_argument("Unknown argument");
        }
        if ((role != "send" && role != "receive") || url.empty() ||
            (modality != "audio" && modality != "tactile" && modality != "both"))
            throw std::invalid_argument("Select role, URL and valid modality; see --help");
        std::string token;
        if (!token_file.empty())
        {
            std::ifstream in(token_file);
            in >> token;
            if (token.empty() || token.size() > 16384)
                throw std::invalid_argument("Invalid token file");
        }
        std::signal(SIGINT, interrupt);
        std::signal(SIGTERM, interrupt);
        auto log = isaaccapture::Logger::get("isaaccapture.media_bridge.streams");
        mt::Provider provider(library);
        mt::Connection connection{ url, token };
        std::vector<Channel> channels;
        if (modality != "tactile")
            channels.push_back({ { "audio", { "audio", "pcm_s16le", 48000, 2 } }, 960, 20000000 });
        if (modality != "audio")
            channels.push_back({ { "tactile", { "tactile", "uint16le", 1000, 8 } }, 1, 1000000 });
        for (auto& c : channels)
        {
            c.config.capacity = 2048;
            if (role == "send")
                c.publisher = provider.stream_publisher(connection, c.config);
            else
                c.subscriber = provider.stream_subscriber(connection, peer, c.config);
        }
        const std::uint64_t boot = boot_id(), start = now(), end = start + std::uint64_t(seconds) * 1000000000ULL;
        std::uint64_t report = start + 5000000000ULL, clock_poll = start;
        for (auto& c : channels)
            c.next = start;
        bool all_ended = false;
        while (!stop.load(std::memory_order_relaxed) && now() < end)
        {
            const auto current = now();
            all_ended = true;
            for (auto& c : channels)
            {
                if (c.publisher)
                {
                    all_ended = false;
                    if (current >= c.next)
                    {
                        mt::StreamBlock b;
                        b.sequence = c.sequence++;
                        b.clock_id = boot;
                        b.duration_ns = c.period;
                        b.sample_count = c.samples;
                        b.data = payload(c, b.sequence);
                        b.capture_ns = now();
                        c.publisher->publish(std::move(b));
                        c.next += c.period;
                        if (current > c.next + c.period)
                        {
                            ++c.late;
                            c.next = current + c.period;
                        }
                    }
                }
                else
                {
                    const bool ended = c.subscriber->finished();
                    bool drained = false;
                    // Bound one channel's polling work so a busy tactile stream cannot starve audio.
                    for (unsigned n = 0; n < 4096; ++n)
                    {
                        auto b = c.subscriber->take();
                        if (!b)
                        {
                            drained = true;
                            break;
                        }
                        if (b->sample_count != c.samples || b->duration_ns != c.period ||
                            b->data != payload(c, b->sequence))
                            throw std::runtime_error("Synthetic stream payload/metadata mismatch");
                        const auto taken = now();
                        ++c.received;
                        c.bytes += b->data.size();
                        c.residence_sum += double(taken - b->receive_ns) / 1e6;
                        if (c.last_arrival)
                            c.max_gap = std::max(c.max_gap, b->receive_ns - c.last_arrival);
                        c.last_arrival = b->receive_ns;
                        if (c.pending.size() == 8192)
                        {
                            c.pending.pop_front();
                            ++c.unqualified;
                        }
                        c.pending.push_back({ b->clock_id, b->capture_ns, taken });
                    }
                    if (!ended || !drained)
                        all_ended = false;
                }
            }
            if (current >= clock_poll)
            {
                clocks(channels, clock_file);
                clock_poll = current + 200000000ULL;
            }
            if (current >= report)
            {
                for (auto& c : channels)
                {
                    auto stats = c.publisher ? c.publisher->stats() : c.subscriber->stats();
                    log->info(
                        "stream={} accepted={} transferred={} dropped={} gaps={} queue_bytes={} verified={} local_residence_mean_ms={:.3f} qualified={} source_to_take_mean_ms={} uncertainty_ms={:.3f} unqualified={} pending={} source_late={}",
                        c.config.name, stats.accepted, stats.transferred, stats.dropped, stats.sequence_gaps,
                        stats.queued_bytes, c.received, c.received ? c.residence_sum / c.received : 0, c.qualified,
                        c.qualified ? std::to_string(c.latency_sum / c.qualified) : "unavailable", c.uncertainty,
                        c.unqualified, c.pending.size(), c.late);
                }
                report = current + 5000000000ULL;
            }
            if (all_ended)
                break;
            std::this_thread::sleep_for(100us);
        }
        if (role == "send")
        {
            for (auto& c : channels)
                c.publisher->close();
            auto deadline = now() + 7000000000ULL;
            for (auto& c : channels)
                while (!c.publisher->finished())
                {
                    if (now() > deadline)
                        throw std::runtime_error("Stream close deadline exceeded");
                    std::this_thread::sleep_for(1ms);
                }
        }
        else
        {
            if (!all_ended && !stop.load())
                throw std::runtime_error("Receive duration ended before publisher EOS");
            auto deadline = now() + 2100000000ULL;
            while (!clock_file.empty() && now() < deadline)
            {
                clocks(channels, clock_file);
                std::this_thread::sleep_for(50ms);
            }
        }
        clocks(channels, clock_file);
        for (auto& c : channels)
        {
            c.unqualified += c.pending.size();
            c.pending.clear();
            auto stats = c.publisher ? c.publisher->stats() : c.subscriber->stats();
            log->info(
                "Finished stream={} transferred={} verified={} dropped={} gaps={} source_late={} qualified={} source_to_take_mean_ms={} uncertainty_ms={:.3f} unqualified={} max_arrival_gap_ms={:.3f}",
                c.config.name, stats.transferred, c.received, stats.dropped, stats.sequence_gaps, c.late, c.qualified,
                c.qualified ? std::to_string(c.latency_sum / c.qualified) : "unavailable", c.uncertainty, c.unqualified,
                double(c.max_gap) / 1e6);
            if ((c.subscriber && !c.received) || !stats.transferred)
                throw std::runtime_error("No continuous stream blocks transferred");
        }
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "Media bridge streams: " << e.what() << '\n';
        return 1;
    }
}
