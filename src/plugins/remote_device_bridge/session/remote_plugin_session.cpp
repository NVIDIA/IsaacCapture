// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/remote_plugin_session/remote_plugin_session.hpp"

#include "inc/remote_plugin_session/clock_offset_estimator.hpp"
#include "inc/remote_plugin_session/protocol_frame.hpp"
#include "inc/remote_plugin_session/protocol_payloads.hpp"
#include "inc/remote_plugin_session/remote_address.hpp"

#include <log_bridge/logger.hpp>
#include <oxr_utils/os_time.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>

namespace remote_plugin_session
{

namespace protocol = remote_plugin_protocol;

namespace
{

std::shared_ptr<spdlog::logger> logger()
{
    return isaaccapture::Logger::get("isaaccapture.plugins.remote_device_bridge.RemotePluginSession");
}

// The bridge answers HELLO only after its OpenXR session is up, which waits for a headset; on CloudXR that
// routinely takes longer than a few seconds.
constexpr std::chrono::milliseconds kHandshakeTimeout{ 30000 };
constexpr std::chrono::milliseconds kHeartbeatPeriod{ 500 };
constexpr std::chrono::milliseconds kPeerTimeout{ 3000 };
constexpr std::chrono::milliseconds kReceivePoll{ 100 };
constexpr std::chrono::seconds kStatsPeriod{ 5 };
// Destruction lets the sender flush its CLOSE frames this long before the transport is cut under it.
constexpr std::chrono::milliseconds kShutdownDrain{ 500 };
// Latest-wins per channel: on a stalled link each channel keeps at most this many (or this much) of its own
// newest samples; a fast channel can never evict a slow one.
constexpr size_t kMaxQueuedSamplesPerChannel = 4;
constexpr size_t kMaxQueuedBytesPerChannel = 8u * 1024u * 1024u;
// Control frames (OPEN_*, CLOSE) are never dropped, so on a stalled link they wait for the whole session. A plugin
// opens a few channels; one that queues more bytes of them than this (room for the largest frame) ends its session
// instead of growing without bound. Channel ids are never reused, so their count is bounded anyway.
constexpr size_t kMaxQueuedControlBytes = protocol::kHeaderSize + protocol::kMaxPayloadSize;
// A wrist pose not refreshed for this long (a bridge held up in a push) is reported
// with tracked=false.
constexpr std::chrono::milliseconds kWristMaxAge{ 250 };
// The session opens its pull channel first, with this id, as it is created; push channels take the ids after it.
constexpr uint16_t kPullChannelId = 1;

using FrameBytes = std::vector<uint8_t>; // one encoded wire message, header included

bool is_sample(protocol::FrameType type)
{
    return type == protocol::FrameType::HandSample || type == protocol::FrameType::SchemaSample;
}

size_t hand_index(XrHandEXT hand)
{
    return hand == XR_HAND_LEFT_EXT ? 0 : 1;
}

struct ChannelQueue
{
    std::deque<FrameBytes> frames;
    size_t bytes = 0;
    uint64_t dropped = 0;
    bool warned_oversize = false; //!< a sample over kMaxQueuedBytesPerChannel was logged once
};

} // namespace

class detail::RemotePluginSessionImpl
{
public:
    RemotePluginSessionImpl(std::unique_ptr<ITransport> transport,
                            std::string app_name,
                            core::PluginSessionRequirements requirements,
                            const std::function<bool()>& stop_requested)
        : m_requirements(requirements), m_transport(std::move(transport))
    {
        if (!m_transport)
        {
            throw std::invalid_argument("RemotePluginSession: transport is null");
        }

        protocol::Hello hello;
        hello.app_name = std::move(app_name);
        hello.requirements = requirements;
        FrameBytes hello_frame = protocol::encode_frame(
            protocol::FrameType::Hello, protocol::kSessionChannelId, protocol::encode_hello(hello));
        if (!send_now(hello_frame, protocol::FrameType::Hello))
        {
            throw std::runtime_error("RemotePluginSession: failed to send HELLO");
        }

        // Waited for in kReceivePoll slices, so a stop request (the plugin's Ctrl+C) ends the wait.
        FrameBytes bytes;
        ReceiveResult result = ReceiveResult::Timeout;
        const auto deadline = std::chrono::steady_clock::now() + kHandshakeTimeout;
        for (auto now = std::chrono::steady_clock::now(); now < deadline; now = std::chrono::steady_clock::now())
        {
            if (stop_requested && stop_requested())
            {
                throw std::runtime_error("RemotePluginSession: stopped while waiting for HELLO_ACK");
            }
            result = m_transport->receive(
                bytes, std::min(kReceivePoll, std::chrono::ceil<std::chrono::milliseconds>(deadline - now)));
            if (result != ReceiveResult::Timeout)
            {
                break;
            }
        }
        if (result != ReceiveResult::Ok)
        {
            throw std::runtime_error(result == ReceiveResult::Timeout ?
                                         "RemotePluginSession: timed out waiting for HELLO_ACK" :
                                         "RemotePluginSession: connection lost while waiting for HELLO_ACK");
        }
        protocol::Frame frame;
        try
        {
            frame = protocol::split_frame(std::move(bytes));
        }
        catch (const protocol::DecodeError& e)
        {
            // A bridge on another protocol version lands here, with both versions in the reason.
            throw std::runtime_error(std::string("RemotePluginSession: undecodable HELLO_ACK: ") + e.what());
        }
        if (frame.header.type != protocol::FrameType::HelloAck)
        {
            throw std::runtime_error("RemotePluginSession: expected HELLO_ACK, received frame type " +
                                     std::to_string(static_cast<int>(frame.header.type)));
        }
        const protocol::HelloAck ack = protocol::decode_hello_ack(frame.payload);
        if (!ack.accepted)
        {
            throw std::runtime_error("RemotePluginSession: bridge rejected the session: " + ack.reason);
        }
        m_clock.add_sample(frame.header.t_send_monotonic_ns, core::os_monotonic_now_ns());

        m_connected.store(true);
        try
        {
            m_sender = std::thread(
                [this]
                {
                    sender_loop();
                    {
                        std::lock_guard<std::mutex> lock(m_queue_mutex);
                        m_sender_done = true;
                    }
                    m_queue_cv.notify_all();
                });
            m_receiver = std::thread(&RemotePluginSessionImpl::receiver_loop, this);
        }
        catch (...)
        {
            shutdown();
            throw;
        }
    }

    ~RemotePluginSessionImpl()
    {
        shutdown();
    }

    const core::PluginSessionRequirements& requirements() const
    {
        return m_requirements;
    }

    bool connected() const
    {
        return m_connected.load();
    }

    int64_t clock_offset_ns() const
    {
        std::lock_guard<std::mutex> lock(m_clock_mutex);
        return m_clock.offset_ns();
    }

    RemotePluginSession::Stats stats() const
    {
        RemotePluginSession::Stats stats;
        stats.sent_hand = m_sent_hand.load();
        stats.sent_schema = m_sent_schema.load();
        stats.wrist_rx = m_wrist_rx.load();
        stats.heartbeats = m_heartbeats.load();
        stats.tx_bytes = m_tx_bytes.load();
        std::lock_guard<std::mutex> lock(m_queue_mutex);
        stats.dropped_queue = m_dropped_samples;
        for (const auto& [channel_id, queue] : m_sample_queues)
        {
            stats.dropped_by_channel[channel_id] = queue.dropped;
        }
        stats.refused_channels = m_refused_channels;
        return stats;
    }

    //! Allocates a channel id (kPullChannelId for OPEN_PULL) and queues its OPEN_* frame; ids are never reused within
    //! a session.
    uint16_t open_channel(protocol::FrameType type, std::vector<uint8_t> payload)
    {
        require_connected();
        uint16_t channel_id = 0;
        {
            std::lock_guard<std::mutex> lock(m_state_mutex);
            if (type == protocol::FrameType::OpenPull)
            {
                channel_id = kPullChannelId;
            }
            else if (m_next_channel_id == 0)
            {
                throw std::runtime_error("RemotePluginSession: channel ids exhausted");
            }
            else
            {
                channel_id = m_next_channel_id++;
            }
            m_open_channels.insert(channel_id);
        }
        if (type == protocol::FrameType::OpenHand || type == protocol::FrameType::OpenSchema)
        {
            std::lock_guard<std::mutex> lock(m_queue_mutex);
            m_sample_queues.emplace(channel_id, ChannelQueue{});
        }
        if (!enqueue_control(type, channel_id, payload))
        {
            require_connected(); // the session has just ended on the control queue's limit
        }
        return channel_id;
    }

    void close_channel(uint16_t channel_id)
    {
        {
            std::lock_guard<std::mutex> lock(m_state_mutex);
            if (m_open_channels.erase(channel_id) == 0)
            {
                return;
            }
        }
        {
            // Pending samples must not follow CLOSE onto the wire (the bridge would see an unknown channel).
            std::lock_guard<std::mutex> lock(m_queue_mutex);
            if (const auto it = m_sample_queues.find(channel_id); it != m_sample_queues.end())
            {
                m_queued_samples -= it->second.frames.size();
                m_sample_queues.erase(it);
            }
        }
        if (m_connected.load())
        {
            enqueue_control(protocol::FrameType::Close, channel_id, {});
        }
    }

    //! Per-channel latest-wins queue; control frames are never dropped. A sample larger than the channel's whole
    //! byte budget is never queued (nor does it evict the queued ones): it is counted as dropped, and logged once per
    //! channel.
    void push_sample(uint16_t channel_id, FrameBytes frame)
    {
        const size_t frame_bytes = frame.size();
        const bool oversize = frame_bytes > kMaxQueuedBytesPerChannel;
        bool first_oversize = false;
        {
            std::lock_guard<std::mutex> lock(m_queue_mutex);
            const auto it = m_sample_queues.find(channel_id);
            if (it == m_sample_queues.end()) // closed or refused
            {
                return;
            }
            ChannelQueue& queue = it->second;
            if (oversize)
            {
                ++queue.dropped;
                ++m_dropped_samples;
                first_oversize = !std::exchange(queue.warned_oversize, true);
            }
            else
            {
                while (!queue.frames.empty() && (queue.frames.size() >= kMaxQueuedSamplesPerChannel ||
                                                 queue.bytes + frame_bytes > kMaxQueuedBytesPerChannel))
                {
                    queue.bytes -= queue.frames.front().size();
                    queue.frames.pop_front();
                    ++queue.dropped;
                    ++m_dropped_samples;
                    --m_queued_samples;
                }
                queue.bytes += frame_bytes;
                queue.frames.push_back(std::move(frame));
                ++m_queued_samples;
            }
        }
        if (oversize)
        {
            if (first_oversize)
            {
                logger()->warn(
                    "channel {}: dropped a {}-byte sample, larger than the channel's {}-byte send queue; later "
                    "ones are only counted in 'dropped queue'",
                    channel_id, frame_bytes, kMaxQueuedBytesPerChannel);
            }
            return;
        }
        m_queue_cv.notify_one();
    }

    //! The latest bridge sample of `hand`. Reported with tracked=false (pose and `valid` kept) once the session is
    //! lost, the bridge refused the pull channel, or no newer sample came within kWristMaxAge.
    core::WristTrackingSample latest_wrist(XrHandEXT hand) const
    {
        core::WristTrackingSample sample;
        int64_t received_ns = 0;
        {
            std::lock_guard<std::mutex> lock(m_wrist_mutex);
            sample = m_wrist[hand_index(hand)];
            received_ns = m_wrist_received_ns[hand_index(hand)];
        }
        if (!m_connected.load() || pull_refused() ||
            core::os_monotonic_now_ns() - received_ns > std::chrono::nanoseconds(kWristMaxAge).count())
        {
            sample.tracked = false;
        }
        return sample;
    }

    //! True once the bridge refused the pull channel (ERROR on its id); the refusal table is the one record of it.
    bool pull_refused() const
    {
        std::lock_guard<std::mutex> lock(m_queue_mutex);
        return m_refused_channels.count(kPullChannelId) != 0;
    }

    //! Pushes and channel creation after the session is lost throw, as a push on a lost OpenXR session does.
    void require_connected() const
    {
        if (m_connected.load())
        {
            return;
        }
        std::string reason;
        {
            std::lock_guard<std::mutex> lock(m_state_mutex);
            reason = m_disconnect_reason;
        }
        throw std::runtime_error("RemotePluginSession: the session with the bridge is lost: " + reason);
    }

    void shutdown()
    {
        // Runs once: from the destructor, or from a constructor that throws (and so never destructs). Every
        // channel has already sent its CLOSE, as IPluginSession has the owner destroy channels first.
        {
            std::unique_lock<std::mutex> lock(m_queue_mutex);
            m_stop = true;
            m_queue_cv.notify_all();
            if (m_sender.joinable())
            {
                // A sender stalled inside send() cannot finish on its own; the transport shutdown below cuts it off.
                m_queue_cv.wait_for(lock, kShutdownDrain, [this] { return m_sender_done; });
            }
        }
        // m_stop is set, so this logs nothing; a session lost earlier already shut its transport down.
        on_disconnect("the session was closed");
        if (m_sender.joinable())
        {
            m_sender.join();
        }
        if (m_receiver.joinable())
        {
            m_receiver.join();
        }
    }

private:
    //! False, with the session ended, when the frame would pass the control queue's limits.
    bool enqueue_control(protocol::FrameType type, uint16_t channel_id, const std::vector<uint8_t>& payload)
    {
        FrameBytes frame = protocol::encode_frame(type, channel_id, payload);
        {
            std::lock_guard<std::mutex> lock(m_queue_mutex);
            if (m_control_bytes + m_control_bytes_sending + frame.size() <= kMaxQueuedControlBytes)
            {
                m_control_bytes += frame.size();
                m_control_queue.push_back(std::move(frame));
                m_queue_cv.notify_one();
                return true;
            }
        }
        on_disconnect("more than " + std::to_string(kMaxQueuedControlBytes) +
                      " bytes of control frames waiting to be sent");
        return false;
    }

    //! At most one PONG waits to be sent: a newer PING replaces the answer to an older one. Each PONG is a complete
    //! exchange on its own (t3 is stamped as it leaves), so the bridge's estimate only loses exchanges that would have
    //! left during a stall, and a peer that PINGs faster than the link drains cannot grow the queue.
    void queue_pong(const protocol::Pong& pong)
    {
        FrameBytes frame =
            protocol::encode_frame(protocol::FrameType::Pong, protocol::kSessionChannelId, protocol::encode_pong(pong));
        {
            std::lock_guard<std::mutex> lock(m_queue_mutex);
            m_pending_pong = std::move(frame);
        }
        m_queue_cv.notify_one();
    }

    //! Stamps seq/t_send and sends one frame; t_send is taken here, as the frame is written, so a PONG that waited
    //! in the queue still reports when it left. Constructor thread during the handshake, sender thread after.
    bool send_now(FrameBytes& frame, protocol::FrameType type)
    {
        protocol::stamp_header(frame, m_next_seq++, core::os_monotonic_now_ns());
        if (!m_transport->send(frame.data(), frame.size()))
        {
            return false;
        }
        m_tx_bytes.fetch_add(frame.size());
        if (type == protocol::FrameType::HandSample)
        {
            m_sent_hand.fetch_add(1);
        }
        else if (type == protocol::FrameType::SchemaSample)
        {
            m_sent_schema.fetch_add(1);
        }
        return true;
    }

    //! Waits until `deadline` for work. Control frames first and in order, then the pending PONG, then one sample per
    //! channel (round-robin) so a 180 Hz channel cannot starve a 60 Hz one. Empty when the deadline passed.
    std::vector<FrameBytes> next_batch(std::chrono::steady_clock::time_point deadline)
    {
        std::vector<FrameBytes> batch;
        std::unique_lock<std::mutex> lock(m_queue_mutex);
        m_queue_cv.wait_until(lock, deadline,
                              [this] {
                                  return m_stop || !m_connected.load() || !m_control_queue.empty() || m_pending_pong ||
                                         m_queued_samples > 0;
                              });
        for (FrameBytes& frame : m_control_queue)
        {
            batch.push_back(std::move(frame));
        }
        m_control_queue.clear();
        // Until the sender is done with this batch its frames are still held: they keep counting against the limit.
        m_control_bytes_sending = std::exchange(m_control_bytes, 0);
        if (m_stop)
        {
            return batch;
        }
        if (m_pending_pong)
        {
            batch.push_back(std::move(*m_pending_pong));
            m_pending_pong.reset();
        }
        for (auto& [channel_id, queue] : m_sample_queues)
        {
            if (queue.frames.empty())
            {
                continue;
            }
            queue.bytes -= queue.frames.front().size();
            batch.push_back(std::move(queue.frames.front()));
            queue.frames.pop_front();
            --m_queued_samples;
        }
        return batch;
    }

    //! False once the bridge refused `channel_id` or the plugin closed it (both drop its queue).
    bool has_sample_queue(uint16_t channel_id) const
    {
        std::lock_guard<std::mutex> lock(m_queue_mutex);
        return m_sample_queues.count(channel_id) != 0;
    }

    void log_stats(RemotePluginSession::Stats& last)
    {
        const RemotePluginSession::Stats now = stats();
        logger()->info(
            "{}s: sent hand={} schema={} wrist_rx={} hb={} | dropped queue={} | tx_bytes={} | offset_ns={} | "
            "connected={:d}",
            kStatsPeriod.count(), now.sent_hand - last.sent_hand, now.sent_schema - last.sent_schema,
            now.wrist_rx - last.wrist_rx, now.heartbeats - last.heartbeats, now.dropped_queue - last.dropped_queue,
            now.tx_bytes - last.tx_bytes, clock_offset_ns(), m_connected.load());
        last = now;
    }

    void on_disconnect(const std::string& reason)
    {
        {
            // Before the flag drops, so a push that sees the session lost also sees why.
            std::lock_guard<std::mutex> lock(m_state_mutex);
            if (!m_connected.load())
            {
                return;
            }
            m_disconnect_reason = reason;
            m_connected.store(false);
        }
        if (!m_stop)
        {
            logger()->warn("disconnected: {}", reason);
        }
        m_transport->shutdown();
        m_queue_cv.notify_all();
    }

    //! The bridge refused one channel: its pushes become no-ops, the session and other channels continue. An ERROR
    //! for a channel that is not open (closed meanwhile, or never opened) changes nothing, so the refusal table only
    //! ever holds channels this plugin opened; a repeated ERROR for a refused channel changes nothing either.
    void refuse_channel(uint16_t channel_id, const std::string& reason)
    {
        {
            std::lock_guard<std::mutex> lock(m_state_mutex);
            if (m_open_channels.count(channel_id) == 0)
            {
                logger()->debug("bridge refused channel {}, which is not open; ignored", channel_id);
                return;
            }
        }
        {
            std::lock_guard<std::mutex> lock(m_queue_mutex);
            if (!m_refused_channels.emplace(channel_id, reason).second)
            {
                return; // refused before: the first reason stays, and is logged once
            }
            if (const auto it = m_sample_queues.find(channel_id); it != m_sample_queues.end())
            {
                m_queued_samples -= it->second.frames.size();
                m_sample_queues.erase(it);
            }
        }
        logger()->warn("bridge refused channel {}: {}", channel_id, reason);
    }

    //! Sends are done outside the queue lock: a stalled send must not block the plugin's push().
    void sender_loop()
    {
        auto last_send = std::chrono::steady_clock::now();
        auto next_stats = last_send + kStatsPeriod;
        RemotePluginSession::Stats logged_stats;
        while (true)
        {
            std::vector<FrameBytes> batch = next_batch(std::min(last_send + kHeartbeatPeriod, next_stats));
            if (!m_connected.load())
            {
                return;
            }
            if (batch.empty() && m_stop)
            {
                return;
            }
            const auto now = std::chrono::steady_clock::now();
            if (batch.empty() && now - last_send >= kHeartbeatPeriod)
            {
                batch.push_back(protocol::encode_frame(protocol::FrameType::Heartbeat, protocol::kSessionChannelId, {}));
                m_heartbeats.fetch_add(1);
            }
            for (FrameBytes& frame : batch)
            {
                // A sample whose channel was refused or closed after next_batch took it is skipped. Checked just
                // before the write: the refusal may have arrived while earlier frames of this batch were being sent.
                const protocol::FrameHeader header = protocol::decode_header(frame);
                if (is_sample(header.type) && !has_sample_queue(header.channel_id))
                {
                    continue;
                }
                if (!send_now(frame, header.type))
                {
                    on_disconnect("send failed");
                    return;
                }
                last_send = std::chrono::steady_clock::now();
            }
            {
                std::lock_guard<std::mutex> lock(m_queue_mutex);
                m_control_bytes_sending = 0;
            }
            if (now >= next_stats)
            {
                log_stats(logged_stats);
                next_stats += kStatsPeriod;
            }
        }
    }

    void receiver_loop()
    {
        auto last_receive = std::chrono::steady_clock::now();
        while (m_connected.load() && !m_stop)
        {
            FrameBytes bytes;
            switch (m_transport->receive(bytes, kReceivePoll))
            {
            case ReceiveResult::Ok:
                last_receive = std::chrono::steady_clock::now();
                handle_frame(std::move(bytes), core::os_monotonic_now_ns());
                break;
            case ReceiveResult::Timeout:
                if (std::chrono::steady_clock::now() - last_receive > kPeerTimeout)
                {
                    on_disconnect("no frames from the bridge within the peer timeout");
                    return;
                }
                break;
            case ReceiveResult::Closed:
                on_disconnect("connection closed by the bridge");
                return;
            case ReceiveResult::Malformed:
                on_disconnect("malformed frame from the bridge");
                return;
            }
        }
    }

    void handle_frame(FrameBytes bytes, int64_t t_recv_ns)
    {
        try
        {
            const protocol::Frame frame = protocol::split_frame(std::move(bytes));
            {
                std::lock_guard<std::mutex> lock(m_clock_mutex);
                m_clock.add_sample(frame.header.t_send_monotonic_ns, t_recv_ns);
            }
            switch (frame.header.type)
            {
            case protocol::FrameType::WristSample:
            {
                // The bridge sends them on the pull channel only. One that arrives after the bridge refused the pull
                // channel was sent before it did, and is dropped; any other channel is a protocol error. (The pull
                // channel closes only as the session is destroyed, when nothing can query the wrist source any more.)
                if (frame.header.channel_id != kPullChannelId)
                {
                    on_disconnect("WRIST_SAMPLE on channel " + std::to_string(frame.header.channel_id) +
                                  ", which is not the pull channel");
                    break;
                }
                if (pull_refused())
                {
                    break;
                }
                // sample_time_local_common_clock_ns is dropped: core::WristTrackingSample has no timestamp field and
                // queries return the latest sample; its age is taken from when it arrived.
                const protocol::WristSample sample = protocol::decode_wrist_sample(frame.payload);
                m_wrist_rx.fetch_add(1);
                std::lock_guard<std::mutex> lock(m_wrist_mutex);
                m_wrist[hand_index(sample.hand)] = sample.sample;
                m_wrist_received_ns[hand_index(sample.hand)] = t_recv_ns;
                break;
            }
            case protocol::FrameType::Ping:
            {
                // The PING's send time is its header t_send; the PONG's own send time is stamped by send_now() when
                // the sender thread writes it.
                queue_pong(protocol::Pong{ frame.header.t_send_monotonic_ns, t_recv_ns });
                break;
            }
            case protocol::FrameType::Error:
            {
                const std::string message = protocol::decode_error(frame.payload);
                if (frame.header.channel_id != protocol::kSessionChannelId)
                {
                    refuse_channel(frame.header.channel_id, message);
                    break;
                }
                on_disconnect("bridge error: " + message);
                break;
            }
            case protocol::FrameType::Heartbeat:
                break;
            default:
                // HELLO_ACK after the handshake included: the peers disagree on the protocol.
                on_disconnect("unexpected frame type " + std::to_string(static_cast<int>(frame.header.type)) +
                              " from the bridge");
                break;
            }
        }
        catch (const protocol::DecodeError& e)
        {
            on_disconnect(std::string("undecodable frame from the bridge: ") + e.what());
        }
    }

    core::PluginSessionRequirements m_requirements;
    std::unique_ptr<ITransport> m_transport;

    std::atomic<bool> m_connected{ false }; //!< set false only by on_disconnect(), with m_disconnect_reason
    std::atomic<bool> m_stop{ false };

    mutable std::mutex m_state_mutex;
    uint16_t m_next_channel_id = kPullChannelId + 1;
    std::set<uint16_t> m_open_channels;
    std::string m_disconnect_reason;

    mutable std::mutex m_queue_mutex;
    std::condition_variable m_queue_cv;
    std::deque<FrameBytes> m_control_queue;
    size_t m_control_bytes = 0; //!< bytes in m_control_queue
    size_t m_control_bytes_sending = 0; //!< bytes of control frames in the batch the sender is sending
    std::optional<FrameBytes> m_pending_pong; //!< the answer to the newest PING not yet sent
    std::map<uint16_t, ChannelQueue> m_sample_queues;
    std::map<uint16_t, std::string> m_refused_channels;
    bool m_sender_done = false;
    size_t m_queued_samples = 0;
    uint64_t m_dropped_samples = 0;
    uint32_t m_next_seq = 0; // handshake on the constructor thread, then the sender thread only

    std::atomic<uint64_t> m_sent_hand{ 0 };
    std::atomic<uint64_t> m_sent_schema{ 0 };
    std::atomic<uint64_t> m_wrist_rx{ 0 };
    std::atomic<uint64_t> m_heartbeats{ 0 };
    std::atomic<uint64_t> m_tx_bytes{ 0 };

    mutable std::mutex m_wrist_mutex;
    core::WristTrackingSample m_wrist[2];
    int64_t m_wrist_received_ns[2] = {}; //!< local monotonic receive time of each m_wrist sample

    mutable std::mutex m_clock_mutex;
    ClockOffsetEstimator m_clock;

    std::thread m_sender;
    std::thread m_receiver;
};

namespace
{

class RemoteHandTrackingPushChannel final : public core::IHandTrackingPushChannel
{
public:
    RemoteHandTrackingPushChannel(detail::RemotePluginSessionImpl& impl, uint16_t channel_id)
        : m_impl(impl), m_channel_id(channel_id)
    {
    }

    ~RemoteHandTrackingPushChannel() override
    {
        m_impl.close_channel(m_channel_id);
    }

    void push(const XrHandJointLocationEXT* joint_locations, int64_t sample_time_local_common_clock_ns) override
    {
        if (joint_locations == nullptr)
        {
            throw std::invalid_argument("Hand tracking push requires joint locations");
        }
        m_impl.require_connected();
        m_impl.push_sample(m_channel_id, protocol::encode_hand_sample_frame(
                                             m_channel_id, protocol::HandJoints(joint_locations, XR_HAND_JOINT_COUNT_EXT),
                                             sample_time_local_common_clock_ns));
    }

private:
    detail::RemotePluginSessionImpl& m_impl;
    uint16_t m_channel_id;
};

class RemoteSchemaPushChannel final : public core::ISchemaPushChannel
{
public:
    RemoteSchemaPushChannel(detail::RemotePluginSessionImpl& impl, uint16_t channel_id, size_t max_flatbuffer_size)
        : m_impl(impl), m_channel_id(channel_id), m_max_flatbuffer_size(max_flatbuffer_size)
    {
    }

    ~RemoteSchemaPushChannel() override
    {
        m_impl.close_channel(m_channel_id);
    }

    void push_buffer(const uint8_t* buffer,
                     size_t size,
                     int64_t sample_time_local_common_clock_ns,
                     int64_t sample_time_raw_device_clock_ns) override
    {
        // The same caller errors, in the same order and words, as OpenXRSchemaPushChannel::push_buffer, so the caller
        // gets them here instead of the sample being sent.
        if (size > m_max_flatbuffer_size)
        {
            throw std::runtime_error("Serialized data size (" + std::to_string(size) +
                                     " bytes) exceeds max_flatbuffer_size (" + std::to_string(m_max_flatbuffer_size) +
                                     " bytes)");
        }
        if (buffer == nullptr && size != 0)
        {
            throw std::invalid_argument("push_buffer: buffer is null for a non-empty sample");
        }
        if (sample_time_raw_device_clock_ns < 0)
        {
            throw std::runtime_error("push_buffer: sample_time_raw_device_clock_ns is negative (" +
                                     std::to_string(sample_time_raw_device_clock_ns) + ")");
        }
        m_impl.require_connected();
        m_impl.push_sample(m_channel_id, protocol::encode_schema_sample_frame(
                                             m_channel_id, std::span<const uint8_t>(buffer, size),
                                             sample_time_local_common_clock_ns, sample_time_raw_device_clock_ns));
    }

private:
    detail::RemotePluginSessionImpl& m_impl;
    uint16_t m_channel_id;
    size_t m_max_flatbuffer_size;
};

class RemoteWristTrackingSource final : public core::IWristTrackingSource
{
public:
    explicit RemoteWristTrackingSource(detail::RemotePluginSessionImpl& impl) : m_impl(impl)
    {
    }

    // Returns the latest bridge sample; the requested time is not interpolated.
    core::WristTrackingSample query(XrHandEXT hand, int64_t /*sample_time_local_common_clock_ns*/) override
    {
        return m_impl.latest_wrist(hand);
    }

private:
    detail::RemotePluginSessionImpl& m_impl;
};

class RemotePluginPullChannel final : public core::IPluginPullChannel
{
public:
    explicit RemotePluginPullChannel(detail::RemotePluginSessionImpl& impl)
        : m_impl(impl), m_channel_id(m_impl.open_channel(protocol::FrameType::OpenPull, {}))
    {
        // The bridge streams WRIST_SAMPLEs on this channel when HELLO declared a wrist source.
        if (m_impl.requirements().wrist_tracking_pull)
        {
            m_wrist_source.emplace(m_impl);
        }
    }

    ~RemotePluginPullChannel() override
    {
        m_impl.close_channel(m_channel_id);
    }

    // The receiver thread keeps the wrist cache current; nothing to poll here.
    void update() override
    {
    }

    const core::ITrackerImpl& get_tracker_impl(const core::ITracker&) const override
    {
        throw std::runtime_error("RemotePluginSession pull channel exposes no trackers");
    }

    core::IWristTrackingSource& wrist_tracking_source() override
    {
        if (!m_wrist_source)
        {
            throw std::logic_error(
                "RemotePluginSession: wrist tracking pull was not declared in PluginSessionRequirements");
        }
        return *m_wrist_source;
    }

private:
    detail::RemotePluginSessionImpl& m_impl;
    uint16_t m_channel_id;
    std::optional<RemoteWristTrackingSource> m_wrist_source;
};

} // namespace

RemotePluginSession::RemotePluginSession(std::unique_ptr<ITransport> transport,
                                         std::string app_name,
                                         core::PluginSessionRequirements requirements,
                                         std::function<bool()> stop_requested)
    : m_impl(std::make_unique<detail::RemotePluginSessionImpl>(
          std::move(transport), std::move(app_name), requirements, stop_requested)),
      m_pull_channel(std::make_unique<RemotePluginPullChannel>(*m_impl))
{
}

// The pull channel closes first, then ~RemotePluginSessionImpl shuts the connection down.
RemotePluginSession::~RemotePluginSession() = default;

core::IPluginPullChannel& RemotePluginSession::pull_channel()
{
    return *m_pull_channel;
}

std::unique_ptr<core::ISchemaPushChannel> RemotePluginSession::create_schema_push_channel(
    const core::SchemaPusherConfig& config)
{
    if (!m_impl->requirements().schema_push)
    {
        throw std::logic_error("RemotePluginSession: schema push was not declared in PluginSessionRequirements");
    }
    const uint16_t channel_id =
        m_impl->open_channel(protocol::FrameType::OpenSchema, protocol::encode_open_schema(config));
    return std::make_unique<RemoteSchemaPushChannel>(*m_impl, channel_id, config.max_flatbuffer_size);
}

std::unique_ptr<core::IHandTrackingPushChannel> RemotePluginSession::create_hand_tracking_push_channel(XrHandEXT hand)
{
    if (!m_impl->requirements().hand_tracking_push)
    {
        throw std::logic_error("RemotePluginSession: hand-tracking push was not declared in PluginSessionRequirements");
    }
    const uint16_t channel_id = m_impl->open_channel(protocol::FrameType::OpenHand, protocol::encode_open_hand(hand));
    return std::make_unique<RemoteHandTrackingPushChannel>(*m_impl, channel_id);
}

bool RemotePluginSession::connected() const
{
    return m_impl->connected();
}

int64_t RemotePluginSession::clock_offset_ns() const
{
    return m_impl->clock_offset_ns();
}

RemotePluginSession::Stats RemotePluginSession::stats() const
{
    return m_impl->stats();
}

core::PluginSessionFactory make_remote_plugin_session_factory(std::string app_name,
                                                              RemoteAddress remote,
                                                              std::function<bool()> stop_requested)
{
    return [app_name = std::move(app_name), remote = std::move(remote), stop_requested = std::move(stop_requested)](
               const core::PluginSessionRequirements& requirements,
               std::vector<std::shared_ptr<core::ITracker>> trackers) -> std::unique_ptr<core::IPluginSession>
    {
        if (!trackers.empty())
        {
            throw std::logic_error("RemotePluginSession exposes no trackers; " + app_name + " passed some");
        }
        return std::make_unique<RemotePluginSession>(connect_transport(remote), app_name, requirements, stop_requested);
    };
}

} // namespace remote_plugin_session
