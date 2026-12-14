// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <media_transport/provider.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// egocap wire protocol: Q,u32 sequence,i64 t1 -> R,sequence,t1,i64 t2,i64 t3,
// little-endian CLOCK_MONOTONIC nanoseconds on isaaccapture.clock-sync.
class ClockResponder
{
public:
    ClockResponder(isaaccapture::media_transport::Provider& plugin,
                   const isaaccapture::media_transport::Connection& connection,
                   const std::vector<std::string>& peers)
    {
        const auto& capabilities = plugin.capabilities();
        const auto delivery =
            capabilities && !capabilities->supports(isaaccapture::media_transport::Capability::LossyMessages) ?
                isaaccapture::media_transport::Delivery::Reliable :
                isaaccapture::media_transport::Delivery::Lossy;
        for (const auto& peer : peers)
            sessions.push_back(plugin.messages(connection, { peer, "isaaccapture.clock-sync", 16 }));
        worker = std::jthread(
            [this, delivery, &plugin, connection, peers](std::stop_token stop)
            {
                try
                {
                    while (!stop.stop_requested())
                    {
                        for (std::size_t i = 0; i < sessions.size(); ++i)
                        {
                            auto& session = sessions[i];
                            try
                            {
                                if (!session)
                                    session = plugin.messages(connection, { peers[i], "isaaccapture.clock-sync", 16 });
                                if (session->finished())
                                    throw std::runtime_error("Sender room ended during recorder clock service");
                                // Bound work per peer so a busy recorder cannot starve other peers or shutdown.
                                for (unsigned n = 0; n < 16 && !stop.stop_requested(); ++n)
                                {
                                    auto message = session->take();
                                    const auto t2 = now();
                                    if (!message)
                                        break;
                                    if (message->payload.size() != 13 || message->payload[0] != 'Q')
                                        continue;
                                    std::vector<std::uint8_t> reply(29);
                                    std::copy(message->payload.begin(), message->payload.end(), reply.begin());
                                    reply[0] = 'R';
                                    put(reply, 13, t2);
                                    put(reply, 21, now());
                                    session->send(reply, delivery);
                                }
                            }
                            catch (const std::exception&)
                            {
                                if (!connection.url.starts_with("tcp-listen://"))
                                    throw;
                                // Clock peers reconnect independently; losing one must not stop video.
                                session.reset();
                            }
                        }
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                }
                catch (...)
                {
                    std::lock_guard lock(mutex);
                    failure = std::current_exception();
                }
            });
    }
    void check()
    {
        std::lock_guard lock(mutex);
        if (failure)
            std::rethrow_exception(failure);
    }

private:
    static std::uint64_t now()
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }
    static void put(std::vector<std::uint8_t>& bytes, unsigned at, std::uint64_t value)
    {
        for (unsigned i = 0; i < 8; ++i)
            bytes[at + i] = static_cast<std::uint8_t>(value >> (8 * i));
    }
    // Stamp after dequeue: queue delay remains in the measured RTT, never hidden as server work.
    std::vector<std::shared_ptr<isaaccapture::media_transport::MessageSession>> sessions;
    std::mutex mutex;
    std::exception_ptr failure;
    std::jthread worker; // Joins before sessions and failure state are destroyed.
};
