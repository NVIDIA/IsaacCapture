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
// 1024 bytes (1 KiB) is a convenient power-of-two control-message budget, not a transport MTU.
// It is below LiveKit's 1300-byte lossy recommendation (assuming a 1400-byte MTU); actual MTU
// and wire overhead vary. Smaller messages reduce fragmentation risk and whole-message loss.
// LiveKit documents up to 15 KiB of reliable payload within a 16 KiB packet including headers;
// this is not a universal SCTP limit or permission to enlarge lossy messages to that size.
// Larger caps allow larger payloads but increase worst-case queued memory (capacity * cap)
// and copying; assess delivery mode, loss and latency, not just whether the network is local.
// Update both peers/providers when changing this shared cap; provider wire limits still apply.
// LiveKit limits: https://docs.livekit.io/transport/data/packets/#size-limits
inline constexpr std::size_t max_message_bytes = 1024;
inline constexpr std::size_t max_peer_bytes = 256;
inline constexpr std::size_t max_topic_bytes = 128;
inline constexpr std::size_t max_message_capacity = 1024;
inline constexpr std::size_t default_message_capacity = 64;
/// Exact nonempty peer/topic, no NUL; byte and queue bounds are the constants above.
struct MessageConfig
{
    std::string peer, topic;
    std::size_t capacity = default_message_capacity;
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
/// Throws std::invalid_argument for empty/oversize payloads or unknown delivery; binary NUL is valid.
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
    // Must enforce validate_payload before submission; invalid input throws std::invalid_argument.
    // The provider must not retain caller storage after return. No acknowledgement or replay guarantee.
    virtual void send(const std::vector<std::uint8_t>& payload, Delivery) = 0;
    // Nonblocking owned FIFO read; empty means no queued message. Failures throw.
    virtual std::optional<Message> take() = 0;
    virtual MessageStats stats() = 0;
    // Terminal state; drain take() before ending. Application reconnection is not implicit.
    virtual bool finished() = 0;
};
}
