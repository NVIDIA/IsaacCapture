// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <vector>
namespace isaaccapture::media_transport
{
/// Selects provider channel behavior, not durability, application acknowledgement or exactly-once delivery.
enum class Delivery
{
    Reliable,
    Lossy
};
inline constexpr std::size_t max_message_bytes = 1024;
/// Exact peer (1..256 bytes) and topic (1..128 bytes), no NUL; capacity 1..1024 messages.
struct MessageConfig
{
    std::string peer, topic;
    std::size_t capacity = 64;
};
/// Owned binary bytes outlive the session. Applications define schemas, units, clocks and safety policy.
struct Message
{
    std::vector<std::uint8_t> payload;
    std::string sender, topic;
    Delivery delivery = Delivery::Reliable;
};
/// Local inbox admissions, matching invalid/overflow drops, peer/topic filtering and current depth.
/// These counters cannot establish network loss or recipient acknowledgement.
struct MessageStats
{
    std::uint64_t accepted = 0, dropped = 0, filtered = 0;
    std::size_t queued = 0;
};
/// Throws for payloads outside 1..1024 bytes or an unknown delivery mode; binary NUL is valid.
void validate_payload(const std::vector<std::uint8_t>&, Delivery);
// Thread-safe bounded FIFO for provider callbacks. Filter exact peer/topic before copying.
// Reject newest on overflow, including reliable messages; preserve the queued FIFO.
class MessageInbox
{
public:
    explicit MessageInbox(MessageConfig config);
    void push(const std::string& sender, const std::string& topic, const std::vector<std::uint8_t>& payload, Delivery);
    std::optional<Message> take();
    MessageStats stats();

private:
    MessageConfig config;
    std::mutex mutex;
    std::deque<Message> queue;
    MessageStats counts;
};
/// Use from one application thread; the provider handles concurrent SDK callbacks internally.
/// Sessions retain their plugin. Destruction stops callbacks and does not throw.
/// Opaque messages need no video subscription. Large/continuous media requires a separate contract.
class MessageSession
{
public:
    virtual ~MessageSession() = default;
    // Synchronous SDK submission; may block/throw. Do not call from real-time capture/control callbacks.
    // The provider must not retain caller storage after return. No acknowledgement or replay guarantee.
    virtual void send(const std::vector<std::uint8_t>& payload, Delivery) = 0;
    // Nonblocking owned FIFO read; empty means no queued message. Failures throw.
    virtual std::optional<Message> take() = 0;
    virtual MessageStats stats() = 0;
    // Terminal state; drain take() before ending. Application reconnection is not implicit.
    virtual bool finished() = 0;
};
}
