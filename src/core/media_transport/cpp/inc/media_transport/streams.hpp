// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>
namespace isaaccapture::media_transport
{
struct Connection;
class Transport;
/// Independent sample blocks, not codec-dependent video frames. No playback/device policy.
struct StreamFormat
{
    std::string media_type, encoding;
    std::uint32_t sample_rate = 0, channels = 0;
    bool operator==(const StreamFormat&) const = default;
};
enum class StreamOverflow
{
    RejectNewest,
    DropOldest
};
struct StreamConfig
{
    std::string name;
    StreamFormat format;
    std::size_t capacity = 64, max_queue_bytes = 8 * 1024 * 1024;
    StreamOverflow overflow = StreamOverflow::RejectNewest;
};
inline constexpr std::size_t max_stream_block_bytes = 1024 * 1024;
/// Owned host bytes. Sequence strictly increases per session; gaps are allowed.
/// capture_ns/publish_ns use sender CLOCK_MONOTONIC; receive_ns uses receiver's.
/// clock_id identifies the sender boot. Remote times need clock qualification.
struct StreamBlock
{
    std::vector<std::uint8_t> data;
    std::uint64_t sequence = 0, capture_ns = 0, duration_ns = 0, clock_id = 0;
    std::uint64_t publish_ns = 0, receive_ns = 0;
    std::uint32_t sample_count = 0;
};
/// Local admissions/drops and completed transfers; never an application acknowledgment.
/// Receiver sequence_gaps count skipped source IDs, not necessarily network loss.
struct StreamStats
{
    std::uint64_t accepted = 0, dropped = 0, transferred = 0, sequence_gaps = 0;
    std::size_t queued = 0, queued_bytes = 0;
};
void validate_stream_config(const StreamConfig&);
void validate_stream_block(const StreamBlock&);
/// Single application thread; implementations synchronize workers. Destruction aborts.
class StreamPublisher
{
public:
    virtual ~StreamPublisher() = default;
    /// Nonblocking local admission. False means no subscriber or rejected overflow.
    virtual bool publish(StreamBlock) = 0;
    /// Begin bounded asynchronous drain/end-of-stream. No further publish allowed.
    virtual void close() = 0;
    virtual bool finished() = 0;
    virtual StreamStats stats() = 0;
};
class StreamSubscriber
{
public:
    virtual ~StreamSubscriber() = default;
    /// FIFO, nonblocking. Drain before checking finished; terminal errors throw.
    virtual std::optional<StreamBlock> take() = 0;
    virtual bool finished() = 0;
    virtual StreamStats stats() = 0;
};
/// Optional side interface keeps the existing Transport vtable and v4 plugins intact.
class ContinuousTransport
{
public:
    virtual ~ContinuousTransport() = default;
    virtual std::unique_ptr<StreamPublisher> stream_publisher(const Connection&, const StreamConfig&) = 0;
    virtual std::unique_ptr<StreamSubscriber> stream_subscriber(const Connection&,
                                                                const std::string& peer,
                                                                const StreamConfig&) = 0;
};
/// Optional export isaac_media_transport_streams_v1; get returns a borrowed side
/// interface owned by the existing Transport. Same-toolchain ABI rules apply.
struct StreamPluginApi
{
    std::uint32_t version = 1, size = sizeof(StreamPluginApi);
    ContinuousTransport* (*get)(Transport*) = nullptr;
};
using StreamPluginEntry = const StreamPluginApi* (*)();
}
