// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <log_bridge/logger.hpp>
#include <media_transport/provider.hpp>

#include <atomic>
#include <charconv>
#include <chrono>
#include <csignal>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
namespace mt = isaaccapture::media_transport;
namespace
{
static_assert(std::atomic<bool>::is_always_lock_free, "Signal stop flag must be lock-free");
std::atomic<bool> stopped{ false };
void stop(int)
{
    stopped.store(true, std::memory_order_relaxed);
}
int number(const std::string& text, int maximum)
{
    int value = 0;
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value < 1 || value > maximum)
        throw std::invalid_argument("Numeric argument is outside its allowed range");
    return value;
}
std::string read_file(const std::string& path, std::size_t limit)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("Cannot open input file");
    std::string data(limit + 1, '\0');
    file.read(data.data(), static_cast<std::streamsize>(data.size()));
    data.resize(static_cast<std::size_t>(file.gcount()));
    if (file.bad() || data.empty() || data.size() > limit)
        throw std::runtime_error("Input file is empty, unreadable, or too large");
    return data;
}
void usage()
{
    std::cout
        << "media_bridge_messages --url tcp[-listen]://IP:PORT/LOCAL_ID\n"
           "  --peer ID --topic TOPIC [--payload-file FILE]\n  [--transport-plugin /absolute/plugin.so --token-file FILE]\n"
           "  [--delivery reliable|lossy] [--seconds 30] [--interval-ms 1000] [--verify-payload]\n"
           "Uses 1..1024 opaque bytes. Exit 1 if no peer messages arrive. Never prints payloads/tokens.\n";
}
}
int main(int argc, char** argv)
{
    std::string library, url, token_file, payload_file;
    mt::MessageConfig config;
    auto delivery = mt::Delivery::Reliable;
    int seconds = 30, interval_ms = 1000;
    bool verify_payload = false;
    try
    {
        for (int i = 1; i < argc; ++i)
        {
            std::string key = argv[i];
            if (key == "--help")
            {
                usage();
                return 0;
            }
            if (key == "--verify-payload")
            {
                verify_payload = true;
                continue;
            }
            if (i + 1 == argc)
                throw std::invalid_argument("Missing option value");
            std::string value = argv[++i];
            if (key == "--transport-plugin")
                library = value;
            else if (key == "--url")
                url = value;
            else if (key == "--token-file")
                token_file = value;
            else if (key == "--peer")
                config.peer = value;
            else if (key == "--topic")
                config.topic = value;
            else if (key == "--payload-file")
                payload_file = value;
            else if (key == "--seconds")
                seconds = number(value, 3600);
            else if (key == "--interval-ms")
                interval_ms = number(value, 60000);
            else if (key == "--delivery" && value == "reliable")
                delivery = mt::Delivery::Reliable;
            else if (key == "--delivery" && value == "lossy")
                delivery = mt::Delivery::Lossy;
            else
                throw std::invalid_argument("Unknown option or invalid delivery mode");
        }
        if (url.empty() || (!library.empty() && token_file.empty()))
            throw std::invalid_argument("Supply URL; external plugins also require a token file");
        mt::MessageInbox validate(config);
    }
    catch (const std::exception& e)
    {
        std::cout << "Media Bridge: " << e.what() << '\n';
        usage();
        return 2;
    }
    auto log = isaaccapture::Logger::get("isaaccapture.media_bridge.messages");
    try
    {
        std::vector<std::uint8_t> payload{ 'M', 'B', 0, 255 };
        if (!payload_file.empty())
        {
            const auto bytes = read_file(payload_file, mt::max_message_bytes);
            payload.assign(bytes.begin(), bytes.end());
        }
        mt::validate_payload(payload, delivery);
        auto token = token_file.empty() ? std::string{} : read_file(token_file, 16384);
        while (!token.empty() && (token.back() == '\n' || token.back() == '\r'))
            token.pop_back();
        mt::Provider plugin(library);
        auto session = plugin.messages({ url, token }, config);
        std::signal(SIGINT, stop);
        std::signal(SIGTERM, stop);
        using Clock = std::chrono::steady_clock;
        auto now = Clock::now(), next = now, report = now + std::chrono::seconds(5);
        const auto end = now + std::chrono::seconds(seconds);
        std::uint64_t sent = 0, received = 0;
        log->info("Message session ready; payload_bytes={} delivery={}", payload.size(),
                  delivery == mt::Delivery::Reliable ? "reliable" : "lossy");
        while (!stopped && (now = Clock::now()) < end)
        {
            if (session->finished())
                throw std::runtime_error("Message session disconnected");
            // The TCP listener replies after the connecting peer's first message.
            if (now >= next && (!url.starts_with("tcp-listen://") || received != 0))
            {
                session->send(payload, delivery);
                ++sent;
                next = Clock::now() + std::chrono::milliseconds(interval_ms);
            }
            // Limit work per tick even if a peer continuously fills the inbox.
            for (std::size_t i = 0; i < config.capacity; ++i)
            {
                auto message = session->take();
                if (!message)
                    break;
                if (verify_payload && message->payload != payload)
                    throw std::runtime_error("Peer payload differs from the expected binary payload");
                ++received;
                log->info("Received message: bytes={} delivery={}", message->payload.size(),
                          message->delivery == mt::Delivery::Reliable ? "reliable" : "lossy");
            }
            if (now >= report)
            {
                const auto stats = session->stats();
                log->info("Messages sent={} received={} queued={} dropped={} filtered={}", sent, received, stats.queued,
                          stats.dropped, stats.filtered);
                report = now + std::chrono::seconds(5);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        const auto stats = session->stats();
        log->info("Finished: sent={} received={} dropped={} filtered={}", sent, received, stats.dropped, stats.filtered);
        return received ? 0 : 1;
    }
    catch (const std::exception& e)
    {
        log->error("Message test failed: {}", e.what());
        return 1;
    }
}
