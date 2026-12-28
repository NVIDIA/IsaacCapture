// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "client_session.hpp"

#include "hand_owners.hpp"
#include "inc/remote_device_bridge/latency_stats.hpp"

#include <log_bridge/logger.hpp>
#include <oxr_utils/os_time.hpp>
#include <remote_plugin_session/bridge_limits.hpp>
#include <remote_plugin_session/clock_offset_estimator.hpp>
#include <remote_plugin_session/protocol_frame.hpp>
#include <remote_plugin_session/protocol_payloads.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace remote_device_bridge
{

namespace
{

using detail::kWristRateHz;
using remote_plugin_session::ClockOffsetEstimator;
using remote_plugin_session::ITransport;
using remote_plugin_session::PingScheduler;
using remote_plugin_session::ReceiveResult;
namespace protocol = remote_plugin_protocol;

std::shared_ptr<spdlog::logger> logger()
{
    return isaaccapture::Logger::get("isaaccapture.plugins.remote_device_bridge.BridgeServer");
}

//! The OpenXR app name of a client whose HELLO carries none.
constexpr const char* kDefaultAppName = "remote_device_bridge";
constexpr std::chrono::milliseconds kHandshakeTimeout{ 3000 };
constexpr std::chrono::milliseconds kReceivePoll{ 100 };
//! After a failed send, how long the reader gets to see the hang-up and apply the client's last frames before the
//! session ends anyway (a stalled link).
constexpr std::chrono::milliseconds kSendFailureGrace{ 500 };
//! Received frames that may wait for the run thread at once (it is busy in an OpenXR push). Samples are coalesced to
//! one per channel, so an honest client queues one sample per open channel plus a few control frames per second of
//! push (a heartbeat after 500 ms idle, a PONG per PING, OPEN/CLOSE once per channel): tens, not thousands. A client
//! that gets past this is flooding, and its session ends instead of growing the child's memory.
constexpr size_t kMaxQueuedFrames = 4096;
//! The payload bytes those frames may hold at once: an honest client queues one sample per open channel, each within
//! --max-schema-bytes (kDefaultMaxSchemaBytes by default) or a hand sample's size.
constexpr size_t kMaxQueuedBytes = 64u * 1024u * 1024u;
static_assert(kMaxQueuedBytes >= protocol::kMaxPayloadSize);

bool is_sample(protocol::FrameType type)
{
    return type == protocol::FrameType::HandSample || type == protocol::FrameType::SchemaSample;
}

struct Received
{
    protocol::Frame frame;
    int64_t t_recv_ns;
    //! Older samples of this channel this one replaced in the queue, and the replaced frame whose one-way clock
    //! sample (receive - send) was smallest, so coalescing hides nothing from the offset estimate.
    uint64_t coalesced = 0;
    int64_t coalesced_t_send_ns = 0;
    int64_t coalesced_t_recv_ns = 0;
};

//! Received frames waiting for the run thread, with the payload bytes they hold; every change goes through here so the
//! two cannot drift apart.
class ReceiveQueue
{
public:
    using Frames = std::deque<Received>;

    const Frames& frames() const
    {
        return m_frames;
    }
    size_t size() const
    {
        return m_frames.size();
    }
    bool empty() const
    {
        return m_frames.empty();
    }
    void push_back(Received received)
    {
        m_bytes += received.frame.payload.size();
        m_frames.push_back(std::move(received));
    }
    void erase(Frames::const_iterator it)
    {
        m_bytes -= it->frame.payload.size();
        m_frames.erase(it);
    }
    void clear()
    {
        m_bytes = 0;
        m_frames.clear();
    }
    //! Everything queued, leaving the queue empty. Until release(), the taken frames still count in held_frames() and
    //! held_bytes(): they stay in memory while they are applied.
    Frames take()
    {
        m_taken_frames = m_frames.size();
        m_taken_bytes = std::exchange(m_bytes, 0);
        return std::exchange(m_frames, {});
    }
    //! The frames last taken are applied and freed.
    void release()
    {
        m_taken_frames = 0;
        m_taken_bytes = 0;
    }
    //! Frames queued plus those taken and not yet released.
    size_t held_frames() const
    {
        return m_frames.size() + m_taken_frames;
    }
    //! Payload bytes queued plus those taken and not yet released.
    size_t held_bytes() const
    {
        return m_bytes + m_taken_bytes;
    }

private:
    Frames m_frames;
    size_t m_bytes = 0;
    size_t m_taken_frames = 0;
    size_t m_taken_bytes = 0;
};

//! HandOwners::owner index of a hand.
size_t hand_index(XrHandEXT hand)
{
    return hand == XR_HAND_LEFT_EXT ? 0 : 1;
}

const char* hand_side(size_t hand_index)
{
    return hand_index == 0 ? "left" : "right";
}

//! Refuses one channel (an OPEN_*, or a schema sample its push would reject): answered with ERROR on that channel id,
//! the session and its other channels continue.
class ChannelRefused : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

//! The handshake did not produce a session; the reason is already logged and sent to the client.
struct HandshakeRefused
{
};

//! The client left during the handshake: it hung up before its HELLO, or the HELLO_ACK sent to it was not delivered.
struct ClientLeft
{
};

//! An owner outside this bridge (a local plugin) makes xrCreatePushDeviceNV fail with XR_ERROR_RUNTIME_FAILURE (-2,
//! seen 2026-09-29; XR_NVX1_device_interface has no dedicated code). plugin_utils throws it as a std::system_error
//! in the "XrResult" category. Any other result stays a session error.
bool push_device_owned_elsewhere(const std::exception& e)
{
    const auto* error = dynamic_cast<const std::system_error*>(&e);
    return error != nullptr && std::strcmp(error->code().category().name(), "XrResult") == 0 &&
           error->code().value() == XR_ERROR_RUNTIME_FAILURE &&
           std::string(error->what()).rfind("xrCreatePushDeviceNV(", 0) == 0;
}

//! One accepted connection: owns the mirrored plugin session and its channels.
class ClientSession
{
public:
    //! Reads HELLO, creates the session and answers HELLO_ACK; throws HandshakeRefused when the client is refused,
    //! ClientLeft when it left first.
    ClientSession(std::unique_ptr<ITransport> transport,
                  uint32_t client_id,
                  const BridgeOptions& options,
                  const SessionFactory& session_factory,
                  detail::HandOwners& hand_owners,
                  const SampleCsv* csv)
        : m_transport(std::move(transport)),
          m_client_id(client_id),
          m_tag("[bridge c" + std::to_string(client_id) + "]"),
          m_options(options),
          m_hand_owners(hand_owners),
          m_csv(csv)
    {
        // The reader starts last, so a throw here leaves only members whose destructors close the transport.
        handshake(session_factory);
    }

    ~ClientSession()
    {
        m_done = true;
        m_transport->shutdown();
        m_reader.join();

        // Push channels close before the session, which owns the pull channel and wrist source (m_session is
        // declared before the channel maps, so it is destroyed last).
        while (!m_hand_channels.empty())
        {
            close_channel(m_hand_channels.begin()->first);
        }
        while (!m_schema_channels.empty())
        {
            close_channel(m_schema_channels.begin()->first);
        }
    }

    //! False when the session ended on an error (fail(), which is what sets m_done while the session runs).
    bool run(const std::atomic<bool>& stop)
    {
        constexpr auto period = std::chrono::nanoseconds(1'000'000'000 / kWristRateHz);
        auto next_tick = std::chrono::steady_clock::now() + period;
        auto next_stats = std::chrono::steady_clock::now() + m_options.stats_period;
        std::optional<std::chrono::steady_clock::time_point> send_failed_deadline;

        while (!stop.load() && !m_done.load())
        {
            {
                std::unique_lock<std::mutex> lock(m_queue_mutex);
                m_queue_cv.wait_until(lock, next_tick, [this] { return !m_queue.empty() || m_reader_closed.load(); });
            }
            if (!apply_queued())
            {
                return !m_done.load();
            }

            if (m_reader_closed.load())
            {
                // The reader never pushes after raising the flag, so one more pass picks up the client's last
                // frames (typically CLOSE for the pull channel) that landed between the swap above and the check.
                if (!apply_queued())
                {
                    return !m_done.load();
                }
                if (m_reader_error.empty())
                {
                    logger()->info("{} client disconnected", m_tag);
                }
                else
                {
                    // A last status line, over the time since the previous one, shows what the client sent.
                    log_stats(std::chrono::steady_clock::now() - (next_stats - m_options.stats_period));
                    fail(m_reader_error);
                }
                return !m_done.load();
            }

            const int64_t now_ns = core::os_monotonic_now_ns();
            if (now_ns - m_last_recv_ns.load() > std::chrono::nanoseconds(remote_plugin_session::kPeerTimeout).count())
            {
                logger()->warn("{} no frames from the client within the peer timeout; closing", m_tag);
                return !m_done.load();
            }

            const auto now = std::chrono::steady_clock::now();
            if (m_send_failed)
            {
                if (!send_failed_deadline)
                {
                    send_failed_deadline = now + kSendFailureGrace;
                }
                else if (now >= *send_failed_deadline)
                {
                    logger()->warn("{} sending to the client failed; closing", m_tag);
                    return !m_done.load();
                }
            }
            if (now >= next_tick)
            {
                tick(now_ns);
                next_tick += period;
                if (next_tick < now)
                {
                    next_tick = now + period;
                }
            }
            poll_pings(now_ns);
            if (now_ns - m_last_send_ns.load() > std::chrono::nanoseconds(remote_plugin_session::kHeartbeatPeriod).count())
            {
                send(protocol::FrameType::Heartbeat, protocol::kSessionChannelId, {});
            }
            if (now >= next_stats)
            {
                log_stats(m_options.stats_period);
                next_stats += m_options.stats_period;
            }
        }
        return !m_done.load();
    }

private:
    struct PullChannel
    {
        core::IPluginPullChannel* channel; //!< owned by m_session
        uint16_t id;
    };

    struct HandChannel
    {
        std::unique_ptr<core::IHandTrackingPushChannel> channel;
        size_t hand = 0; //!< HandOwners index
        uint64_t pushes = 0;
    };

    struct SchemaChannel
    {
        std::unique_ptr<core::ISchemaPushChannel> channel;
        std::string collection_id;
        size_t max_flatbuffer_size = 0;
        uint64_t pushes = 0;
        std::string csv_channel; //!< "schema:<collection_id>", the --stats-csv channel field
    };

    struct Counters
    {
        uint64_t rx_hand = 0;
        uint64_t rx_schema = 0;
        uint64_t applied = 0;
        uint64_t coalesced = 0;
        uint64_t stale = 0;
        uint64_t tx_wrist = 0;
    };

    //! The client gets the logged reason as a HELLO_ACK refusal before the connection closes. Logged at error level
    //! when the bridge itself failed (its session factory), at warning level when the client sent something wrong.
    [[noreturn]] void refuse_handshake(const std::string& reason, bool bridge_error = false)
    {
        logger()->log(
            bridge_error ? spdlog::level::err : spdlog::level::warn, "{} {}; dropping connection", m_tag, reason);
        send(protocol::FrameType::HelloAck, protocol::kSessionChannelId,
             protocol::encode_hello_ack(protocol::HelloAck{ false, reason }));
        throw HandshakeRefused{};
    }

    void handshake(const SessionFactory& session_factory)
    {
        std::vector<uint8_t> bytes;
        const ReceiveResult received = m_transport->receive(bytes, kHandshakeTimeout);
        if (received == ReceiveResult::Malformed)
        {
            refuse_handshake("bad HELLO (malformed frame: bad magic or payload over the size limit)");
        }
        if (received == ReceiveResult::Closed)
        {
            logger()->info("{} client left before its HELLO", m_tag);
            throw ClientLeft{};
        }
        if (received != ReceiveResult::Ok)
        {
            refuse_handshake("bad HELLO (no frame)");
        }
        protocol::Frame frame;
        protocol::Hello hello;
        try
        {
            frame = protocol::split_frame(std::move(bytes));
            if (frame.header.type != protocol::FrameType::Hello)
            {
                refuse_handshake("bad HELLO (expected HELLO, got frame type " +
                                 std::to_string(static_cast<int>(frame.header.type)) + ")");
            }
            hello = protocol::decode_hello(frame.payload);
        }
        catch (const protocol::DecodeError& e)
        {
            refuse_handshake(std::string("bad HELLO (") + e.what() + ")");
        }
        note_received(frame.header, core::os_monotonic_now_ns());

        const std::string app_name = !hello.app_name.empty() ? hello.app_name : std::string(kDefaultAppName);
        logger()->info(
            "{} HELLO from '{}' (schema_push={:d} hand_tracking_push={:d} wrist_tracking_pull={:d}); app name '{}'",
            m_tag, hello.app_name, hello.requirements.schema_push, hello.requirements.hand_tracking_push,
            hello.requirements.wrist_tracking_pull.has_value(), app_name);

        logger()->info("{} creating plugin session", m_tag);
        try
        {
            m_session = session_factory(app_name)(hello.requirements, {});
        }
        catch (const std::exception& e)
        {
            refuse_handshake(std::string("plugin session creation failed: ") + e.what(), true);
        }
        logger()->info("{} plugin session ready", m_tag);
        m_wrist_declared = hello.requirements.wrist_tracking_pull.has_value();

        send(protocol::FrameType::HelloAck, protocol::kSessionChannelId,
             protocol::encode_hello_ack(protocol::HelloAck{ true, "" }));
        if (m_send_failed)
        {
            logger()->info("{} HELLO_ACK not delivered; the client left", m_tag);
            throw ClientLeft{};
        }
        // The client sends nothing while it waits for HELLO_ACK, so the peer timeout starts now, not at HELLO: the
        // session factory above may take longer than kPeerTimeout (an OpenXR session waiting for a headset).
        m_last_recv_ns.store(core::os_monotonic_now_ns());
        if (m_options.clock_source == ClockSource::TwoWay)
        {
            m_pings.emplace(core::os_monotonic_now_ns());
        }
        // Last: nothing may throw once the reader runs.
        m_reader = std::thread(&ClientSession::reader_loop, this);
    }

    void reader_loop()
    {
        while (!m_done.load())
        {
            std::vector<uint8_t> bytes;
            const ReceiveResult result = m_transport->receive(bytes, kReceivePoll);
            // Taken before the idle HEARTBEAT, whose send can block: the frame's receive time (and a PONG's t4) must
            // not include it.
            const int64_t t_recv_ns = core::os_monotonic_now_ns();
            heartbeat_if_idle();
            if (result == ReceiveResult::Timeout)
            {
                continue;
            }
            if (result == ReceiveResult::Malformed)
            {
                m_reader_error = "malformed message from the transport";
                break;
            }
            if (result != ReceiveResult::Ok)
            {
                break;
            }
            Received received{ {}, t_recv_ns };
            // Liveness follows what arrives, not what has been applied: a push that holds the run thread must not
            // make the frames queued behind it count as missing.
            m_last_recv_ns.store(received.t_recv_ns);
            try
            {
                received.frame = protocol::split_frame(std::move(bytes));
            }
            catch (const protocol::DecodeError& e)
            {
                m_reader_error = std::string("bad frame: ") + e.what();
                break;
            }
            {
                std::lock_guard<std::mutex> lock(m_queue_mutex);
                if (is_sample(received.frame.header.type))
                {
                    coalesce_into(received);
                }
                if (const std::optional<std::string> over = queue_limit_error(received))
                {
                    m_reader_error = *over;
                    m_queue.clear(); // the session ends; nothing queued is applied
                    break;
                }
                m_queue.push_back(std::move(received));
                m_queue_max = std::max(m_queue_max, m_queue.size());
            }
            m_queue_cv.notify_one();
        }
        m_reader_closed.store(true);
        m_queue_cv.notify_all();
    }

    //! Under m_queue_mutex: why queueing `received` would pass a limit, if it would. The batch the run thread has taken
    //! and is still applying counts: its frames are held in memory until it is done.
    std::optional<std::string> queue_limit_error(const Received& received) const
    {
        if (m_queue.held_frames() >= kMaxQueuedFrames)
        {
            return "too many frames queued: more than " + std::to_string(kMaxQueuedFrames) +
                   " waiting while the bridge is busy";
        }
        if (m_queue.held_bytes() + received.frame.payload.size() > kMaxQueuedBytes)
        {
            return "too many bytes queued: more than " + std::to_string(kMaxQueuedBytes) +
                   " bytes of frames waiting while the bridge is busy";
        }
        return std::nullopt;
    }

    //! Under m_queue_mutex: the queued sample of `received`'s channel, if any, gives way to it. Latest wins per channel
    //! as frames arrive, so a slow OpenXR push cannot grow the queue; `received` goes to the back, behind every
    //! control frame that came before it. Control frames are never dropped or reordered here; only a queue past its
    //! limits ends the session, and then nothing queued is applied.
    void coalesce_into(Received& received)
    {
        const uint16_t channel_id = received.frame.header.channel_id;
        const auto older = std::find_if(
            m_queue.frames().begin(), m_queue.frames().end(),
            [channel_id](const Received& queued)
            { return is_sample(queued.frame.header.type) && queued.frame.header.channel_id == channel_id; });
        if (older == m_queue.frames().end())
        {
            return;
        }
        received.coalesced = older->coalesced + 1;
        received.coalesced_t_send_ns = older->frame.header.t_send_monotonic_ns;
        received.coalesced_t_recv_ns = older->t_recv_ns;
        if (older->coalesced > 0 && remote_plugin_session::ClockOffsetEstimator::better_one_way_sample(
                                        older->coalesced_t_send_ns, older->coalesced_t_recv_ns,
                                        older->frame.header.t_send_monotonic_ns, older->t_recv_ns))
        {
            received.coalesced_t_send_ns = older->coalesced_t_send_ns;
            received.coalesced_t_recv_ns = older->coalesced_t_recv_ns;
        }
        m_queue.erase(older);
    }

    //! Swaps out the queue and applies it in order; the reader has already coalesced samples to the newest per
    //! channel. False once the session has failed.
    bool apply_queued()
    {
        ReceiveQueue::Frames batch;
        {
            std::lock_guard<std::mutex> lock(m_queue_mutex);
            batch = m_queue.take();
        }
        // The batch counts against the queue's limits until it is applied, on every way out of this function.
        struct Release
        {
            ClientSession& session;
            ~Release()
            {
                std::lock_guard<std::mutex> lock(session.m_queue_mutex);
                session.m_queue.release();
            }
        } release{ *this };
        for (const Received& received : batch)
        {
            const protocol::FrameHeader& header = received.frame.header;
            if (is_sample(header.type))
            {
                (header.type == protocol::FrameType::HandSample ? m_counts.rx_hand : m_counts.rx_schema) +=
                    1 + received.coalesced;
                if (received.coalesced > 0)
                {
                    m_counts.coalesced += received.coalesced;
                    m_clock.add_sample(received.coalesced_t_send_ns, received.coalesced_t_recv_ns);
                }
            }
            apply(received);
            if (m_done.load())
            {
                return false;
            }
        }
        return true;
    }

    void note_received(const protocol::FrameHeader& header, int64_t t_recv_ns)
    {
        m_clock.add_sample(header.t_send_monotonic_ns, t_recv_ns);
    }

    //! Set while OPEN_PULL is open and HELLO declared a wrist source; owned by m_session.
    core::IWristTrackingSource* wrist_source() const
    {
        return m_pull && m_wrist_declared ? &m_pull->channel->wrist_tracking_source() : nullptr;
    }

    void apply(const Received& received)
    {
        const protocol::FrameHeader& header = received.frame.header;
        const std::vector<uint8_t>& payload = received.frame.payload;
        note_received(header, received.t_recv_ns);

        try
        {
            switch (header.type)
            {
            case protocol::FrameType::OpenHand:
            {
                const XrHandEXT open_hand = protocol::decode_open_hand(payload);
                require_free_channel(header.channel_id);
                const size_t hand = hand_index(open_hand);
                const char* const side = hand_side(hand);
                // The runtime allows one push device per hand; refuse a second owner before it gets there.
                if (const std::optional<uint32_t> owner = m_hand_owners.claim(hand, m_client_id))
                {
                    throw ChannelRefused(std::string("hand ") + side + " is already owned by bridge client c" +
                                         std::to_string(*owner) + "; channel refused");
                }
                try
                {
                    auto channel = m_session->create_hand_tracking_push_channel(open_hand);
                    m_hand_channels.emplace(header.channel_id, HandChannel{ std::move(channel), hand });
                }
                catch (const std::exception& e)
                {
                    m_hand_owners.release(hand, m_client_id);
                    if (!push_device_owned_elsewhere(e))
                    {
                        throw;
                    }
                    logger()->warn("{} {}", m_tag, e.what());
                    throw ChannelRefused(std::string("hand ") + side +
                                         " is already owned by another OpenXR session (runtime refused the push "
                                         "device); channel refused");
                }
                logger()->info("{} channel {}: hand {} opened", m_tag, header.channel_id, side);
                break;
            }
            case protocol::FrameType::OpenSchema:
            {
                const core::SchemaPusherConfig config = protocol::decode_open_schema(payload);
                require_free_channel(header.channel_id);
                // The runtime tensor is max_flatbuffer_size bytes whatever the sample holds.
                if (const std::optional<std::string> error = remote_plugin_session::schema_cap_error(
                        config.collection_id, config.max_flatbuffer_size, m_options.max_schema_bytes))
                {
                    throw ChannelRefused(*error);
                }
                auto channel = m_session->create_schema_push_channel(config);
                m_schema_channels.emplace(header.channel_id, SchemaChannel{ std::move(channel), config.collection_id,
                                                                            config.max_flatbuffer_size, 0,
                                                                            "schema:" + config.collection_id });
                logger()->info("{} channel {}: schema '{}' opened", m_tag, header.channel_id, config.collection_id);
                break;
            }
            case protocol::FrameType::OpenPull:
            {
                if (m_pull)
                {
                    throw std::runtime_error("only one pull channel per session");
                }
                require_free_channel(header.channel_id);
                // The session built the pull channel, and the wrist source HELLO declared, when it was created.
                m_pull = PullChannel{ &m_session->pull_channel(), header.channel_id };
                logger()->info("{} channel {}: pull channel opened{}", m_tag, header.channel_id,
                               wrist_source() != nullptr ? " with wrist source" : "");
                break;
            }
            case protocol::FrameType::Close:
                close_channel(header.channel_id);
                break;
            case protocol::FrameType::HandSample:
            {
                const auto it = m_hand_channels.find(header.channel_id);
                if (it == m_hand_channels.end())
                {
                    if (m_refused_channels.count(header.channel_id) != 0)
                    {
                        break; // sent before the client saw the refusal
                    }
                    throw std::runtime_error("HAND_SAMPLE on unknown channel " + std::to_string(header.channel_id));
                }
                const protocol::HandSample sample = protocol::decode_hand_sample(payload);
                const int64_t t_ns = m_clock.remote_to_local(sample.sample_time_local_common_clock_ns);
                const int64_t now_ns = core::os_monotonic_now_ns();
                if (stale(t_ns, now_ns))
                {
                    break;
                }
                it->second.channel->push(sample.joints.data(), t_ns);
                ++it->second.pushes;
                ++m_counts.applied;
                write_csv_row(received, it->second.hand == 0 ? "hand_left" : "hand_right",
                              sample.sample_time_local_common_clock_ns, t_ns, now_ns, index_curl_m(sample.joints.data()));
                break;
            }
            case protocol::FrameType::SchemaSample:
            {
                const auto it = m_schema_channels.find(header.channel_id);
                if (it == m_schema_channels.end())
                {
                    if (m_refused_channels.count(header.channel_id) != 0)
                    {
                        break;
                    }
                    throw std::runtime_error("SCHEMA_SAMPLE on unknown channel " + std::to_string(header.channel_id));
                }
                const protocol::SchemaSample sample = protocol::decode_schema_sample(payload);
                // A sample the channel's push would reject, in its words, ends that channel, not the session; any
                // other push failure still ends the session. Checked before staleness, so the refusal does not depend
                // on the sample's age.
                std::optional<std::string> rejected;
                if (sample.bytes.size() > it->second.max_flatbuffer_size)
                {
                    rejected = "Serialized data size (" + std::to_string(sample.bytes.size()) +
                               " bytes) exceeds max_flatbuffer_size (" +
                               std::to_string(it->second.max_flatbuffer_size) + " bytes)";
                }
                else if (sample.sample_time_raw_device_clock_ns < 0)
                {
                    rejected = "push_buffer: sample_time_raw_device_clock_ns is negative (" +
                               std::to_string(sample.sample_time_raw_device_clock_ns) + ")";
                }
                if (rejected)
                {
                    m_schema_channels.erase(it);
                    throw ChannelRefused(*rejected + "; channel refused");
                }
                const int64_t t_ns = m_clock.remote_to_local(sample.sample_time_local_common_clock_ns);
                const int64_t now_ns = core::os_monotonic_now_ns();
                if (stale(t_ns, now_ns))
                {
                    break;
                }
                it->second.channel->push_buffer(
                    sample.bytes.data(), sample.bytes.size(), t_ns, sample.sample_time_raw_device_clock_ns);
                ++it->second.pushes;
                ++m_counts.applied;
                write_csv_row(received, it->second.csv_channel, sample.sample_time_local_common_clock_ns, t_ns, now_ns,
                              std::nullopt);
                break;
            }
            case protocol::FrameType::Pong:
            {
                const protocol::Pong pong = protocol::decode_pong(payload);
                if (!m_pings || !m_pings->active())
                {
                    break;
                }
                m_pings->on_pong();
                // t1 = our PING's header t_send (echoed), t2 = client receive, t3 = the PONG's header t_send (stamped
                // when the client wrote it), t4 = our receive.
                m_clock.add_two_way_sample(
                    pong.ping_sent_ns, pong.ping_received_ns, header.t_send_monotonic_ns, received.t_recv_ns);
                if (!std::exchange(m_logged_pong, true))
                {
                    logger()->info(
                        "{} clock: first PONG, rtt_ms={:g}; using two-way offset", m_tag, m_clock.rtt_last_ns() / 1e6);
                }
                break;
            }
            case protocol::FrameType::Heartbeat:
                break;
            case protocol::FrameType::Hello:
                throw std::runtime_error("HELLO after the handshake");
            default:
                throw std::runtime_error("unexpected frame type " + std::to_string(static_cast<int>(header.type)));
            }
        }
        catch (const ChannelRefused& e)
        {
            refuse_channel(header.channel_id, e.what());
        }
        catch (const std::exception& e)
        {
            fail(e.what());
        }
    }

    //! One --stats-csv row for a sample just pushed; `checked_ns` is when its staleness was checked. Warns once.
    void write_csv_row(const Received& received,
                       std::string_view channel,
                       int64_t capture_sender_ns,
                       int64_t capture_mapped_ns,
                       int64_t checked_ns,
                       std::optional<float> curl_m)
    {
        if (m_csv &&
            !m_csv->write({ core::os_monotonic_now_ns(), received.t_recv_ns, capture_sender_ns, capture_mapped_ns,
                            remote_plugin_session::saturating_sub(checked_ns, capture_mapped_ns), channel,
                            received.frame.header.seq, curl_m }) &&
            !m_csv_failed)
        {
            m_csv_failed = true;
            logger()->warn("{} stats CSV row not written ({}); later rows may be missing", m_tag, std::strerror(errno));
        }
    }

    //! True (and counted) when the mapped sample time is older than max_sample_age. Records the age either way.
    bool stale(int64_t mapped_t_ns, int64_t now_ns)
    {
        m_ages_ns.push_back(remote_plugin_session::saturating_sub(now_ns, mapped_t_ns));
        if (!m_options.max_sample_age ||
            !remote_plugin_session::should_drop_stale(
                mapped_t_ns, now_ns, std::chrono::nanoseconds(*m_options.max_sample_age).count()))
        {
            return false;
        }
        ++m_counts.stale;
        return true;
    }

    void require_free_channel(uint16_t channel_id) const
    {
        if (channel_id == protocol::kSessionChannelId || m_hand_channels.count(channel_id) != 0 ||
            m_schema_channels.count(channel_id) != 0 || m_refused_channels.count(channel_id) != 0 ||
            (m_pull && channel_id == m_pull->id))
        {
            throw std::runtime_error("channel id " + std::to_string(channel_id) + " is already in use");
        }
    }

    //! Logs each push channel's push count as it closes.
    void close_channel(uint16_t channel_id)
    {
        if (const auto hand = m_hand_channels.find(channel_id); hand != m_hand_channels.end())
        {
            const uint64_t pushes = hand->second.pushes;
            const size_t hand_index = hand->second.hand;
            m_hand_channels.erase(hand);
            m_hand_owners.release(hand_index, m_client_id);
            logger()->info("{} hand channel {} closed after {} pushes", m_tag, channel_id, pushes);
            return;
        }
        if (const auto schema = m_schema_channels.find(channel_id); schema != m_schema_channels.end())
        {
            const uint64_t pushes = schema->second.pushes;
            const std::string collection_id = schema->second.collection_id;
            m_schema_channels.erase(schema);
            logger()->info("{} schema channel {} ({}) closed after {} pushes", m_tag, channel_id, collection_id, pushes);
            return;
        }
        if (m_pull && channel_id == m_pull->id)
        {
            m_pull.reset();
            logger()->info("{} channel {} (pull) closed", m_tag, channel_id);
            return;
        }
        if (m_refused_channels.erase(channel_id) != 0)
        {
            return;
        }
        logger()->warn("{} CLOSE for unknown channel {}", m_tag, channel_id);
    }

    void poll_pings(int64_t now_ns)
    {
        if (!m_pings)
        {
            return;
        }
        switch (m_pings->poll(now_ns))
        {
        case PingScheduler::Action::Ping:
            // No payload: t1 is the header t_send that send() stamps as it writes the frame.
            send(protocol::FrameType::Ping, protocol::kSessionChannelId, {});
            break;
        case PingScheduler::Action::GiveUp:
            logger()->warn("{} clock: no PONG, falling back to one-way", m_tag);
            break;
        case PingScheduler::Action::None:
            break;
        }
    }

    void tick(int64_t now_ns)
    {
        if (!m_pull)
        {
            return;
        }
        try
        {
            m_pull->channel->update();
            if (core::IWristTrackingSource* const wrist = wrist_source())
            {
                for (const XrHandEXT hand : { XR_HAND_LEFT_EXT, XR_HAND_RIGHT_EXT })
                {
                    protocol::WristSample sample;
                    sample.sample_time_local_common_clock_ns = now_ns;
                    sample.hand = hand;
                    sample.sample = wrist->query(hand, now_ns);
                    send(protocol::FrameType::WristSample, m_pull->id, protocol::encode_wrist_sample(sample));
                    if (m_send_failed)
                    {
                        return;
                    }
                    ++m_counts.tx_wrist;
                }
            }
        }
        catch (const std::exception& e)
        {
            fail(e.what());
        }
    }

    //! After a failed send the rest are dropped; run() ends the session once the reader has seen the hang-up (so the
    //! client's last frames still apply) or kSendFailureGrace has passed.
    void send(protocol::FrameType type, uint16_t channel_id, const std::vector<uint8_t>& payload)
    {
        const std::lock_guard<std::mutex> lock(m_send_mutex);
        send_locked(type, channel_id, payload);
    }

    //! Reader thread: a HEARTBEAT when nothing went out for kHeartbeatPeriod, which is when the run thread is held up
    //! (an OpenXR push that blocks), so the client's peer timeout does not drop a link that is fine. Skipped while
    //! the run thread is sending.
    void heartbeat_if_idle()
    {
        if (core::os_monotonic_now_ns() - m_last_send_ns.load() <=
            std::chrono::nanoseconds(remote_plugin_session::kHeartbeatPeriod).count())
        {
            return;
        }
        const std::unique_lock<std::mutex> lock(m_send_mutex, std::try_to_lock);
        if (lock.owns_lock())
        {
            send_locked(protocol::FrameType::Heartbeat, protocol::kSessionChannelId, {});
        }
    }

    //! Under m_send_mutex.
    void send_locked(protocol::FrameType type, uint16_t channel_id, const std::vector<uint8_t>& payload)
    {
        if (m_send_failed.load())
        {
            return;
        }
        std::vector<uint8_t> frame = protocol::encode_frame(type, channel_id, payload);
        const int64_t now_ns = core::os_monotonic_now_ns();
        m_last_send_ns.store(now_ns);
        protocol::stamp_header(frame, m_next_seq++, now_ns);
        if (!m_transport->send(frame.data(), frame.size()))
        {
            m_send_failed.store(true);
        }
    }

    void refuse_channel(uint16_t channel_id, const std::string& message)
    {
        logger()->warn("{} channel {} refused: {}", m_tag, channel_id, message);
        m_refused_channels.insert(channel_id);
        send(protocol::FrameType::Error, channel_id, protocol::encode_error(message));
    }

    void fail(const std::string& message)
    {
        logger()->error("{} error: {}; closing connection", m_tag, message);
        send(protocol::FrameType::Error, protocol::kSessionChannelId, protocol::encode_error(message));
        m_done.store(true);
    }

    //! Deltas since the previous line; all counters live on the run thread.
    void log_stats(std::chrono::duration<double> covered)
    {
        size_t queue_max = 0;
        {
            std::lock_guard<std::mutex> lock(m_queue_mutex);
            queue_max = std::exchange(m_queue_max, m_queue.size());
        }
        logger()->info("{} {:g}s: rx hand={} schema={} | applied={} coalesced={} stale={} queue_max={} | tx wrist={}{}",
                       m_tag, covered.count(), m_counts.rx_hand - m_logged.rx_hand,
                       m_counts.rx_schema - m_logged.rx_schema, m_counts.applied - m_logged.applied,
                       m_counts.coalesced - m_logged.coalesced, m_counts.stale - m_logged.stale, queue_max,
                       m_counts.tx_wrist - m_logged.tx_wrist, format_clock_stats(std::move(m_ages_ns), m_clock));
        m_logged = m_counts;
        m_ages_ns.clear();
    }

    std::unique_ptr<ITransport> m_transport;
    const uint32_t m_client_id;
    const std::string m_tag;
    const BridgeOptions& m_options;
    detail::HandOwners& m_hand_owners;

    std::unique_ptr<core::IPluginSession> m_session;
    std::map<uint16_t, HandChannel> m_hand_channels;
    std::map<uint16_t, SchemaChannel> m_schema_channels;
    std::optional<PullChannel> m_pull; //!< set while OPEN_PULL is open
    bool m_wrist_declared = false;
    std::set<uint16_t> m_refused_channels; //!< until the client's CLOSE

    ClockOffsetEstimator m_clock;
    std::optional<PingScheduler> m_pings; //!< set for --clock-source=two-way
    bool m_logged_pong = false;
    std::vector<int64_t> m_ages_ns; //!< since the last status line
    bool m_csv_failed = false; //!< warned once
    const SampleCsv* m_csv = nullptr; //!< the parent's --stats-csv file, inherited across fork(); null without it
    std::mutex m_send_mutex; //!< one sender at a time: the run thread, or the reader's idle heartbeat
    uint32_t m_next_seq = 0; //!< under m_send_mutex
    std::atomic<int64_t> m_last_send_ns{ 0 };
    std::atomic<int64_t> m_last_recv_ns{ 0 }; //!< set by the reader as frames arrive (and once at HELLO_ACK)
    Counters m_counts;
    Counters m_logged; //!< m_counts at the previous status line

    std::thread m_reader;
    std::string m_reader_error; //!< why the reader stopped, if not a clean close; written before m_reader_closed
    std::mutex m_queue_mutex;
    std::condition_variable m_queue_cv;
    ReceiveQueue m_queue;
    size_t m_queue_max = 0; //!< longest m_queue since the last status line
    std::atomic<bool> m_reader_closed{ false };
    std::atomic<bool> m_done{ false };
    std::atomic<bool> m_send_failed{ false };
};

} // namespace

namespace detail
{

bool serve_client(std::unique_ptr<ITransport> transport,
                  uint32_t client_id,
                  const BridgeOptions& options,
                  const SessionFactory& session_factory,
                  detail::HandOwners& hand_owners,
                  const SampleCsv* csv,
                  const std::atomic<bool>& stop)
{
    bool ok = true;
    try
    {
        ClientSession session(std::move(transport), client_id, options, session_factory, hand_owners, csv);
        // A session that ended on an error (a push or pull that threw, a bad frame, a protocol error) is a failure;
        // a client that left, or channels refused while the session went on, are not.
        ok = session.run(stop);
    }
    catch (const HandshakeRefused&)
    {
        ok = false;
    }
    catch (const ClientLeft&)
    {
    }
    catch (const std::exception& e)
    {
        logger()->error("[bridge c{}] fatal: {}", client_id, e.what());
        ok = false;
    }
    catch (...)
    {
        // Nothing may unwind out of a child into the parent's code (BridgeServer::run would stop its siblings).
        logger()->error("[bridge c{}] fatal: unknown exception", client_id);
        ok = false;
    }
    logger()->info("[bridge c{}] session closed", client_id);
    return ok;
}

} // namespace detail

} // namespace remote_device_bridge
