// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <oxr_utils/os_time.hpp>
#include <remote_plugin_session/clock_offset_estimator.hpp>
#include <remote_plugin_session/protocol_frame.hpp>
#include <remote_plugin_session/protocol_payloads.hpp>
#include <remote_plugin_session/remote_plugin_session.hpp>
#include <remote_plugin_session/tcp_transport.hpp>
#include <tcp/tcp_socket.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

using namespace remote_plugin_session;
using core::Endpoint;
using core::TcpSocket;
namespace protocol = remote_plugin_protocol;

namespace
{

constexpr std::chrono::milliseconds kWait{ 2000 };
const core::WristTrackingSourceConfig kWristConfig{
    .mode = core::WristTrackingSourceMode::Auto,
    .left_aim_to_wrist = { { 0.0f, 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 0.0f } },
    .right_aim_to_wrist = { { 0.0f, 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 0.0f } }
};

bool send_frame(ITransport& transport,
                protocol::FrameType type,
                uint16_t channel_id,
                uint32_t seq,
                const std::vector<uint8_t>& payload)
{
    std::vector<uint8_t> frame = protocol::encode_frame(type, channel_id, payload);
    protocol::stamp_header(frame, seq, core::os_monotonic_now_ns());
    return transport.send(frame.data(), frame.size());
}

//! Removes and returns the oldest frame of `type`.
std::optional<protocol::Frame> take_frame(std::deque<protocol::Frame>& frames, protocol::FrameType type)
{
    const auto it = std::find_if(
        frames.begin(), frames.end(), [type](const protocol::Frame& frame) { return frame.header.type == type; });
    if (it == frames.end())
    {
        return std::nullopt;
    }
    protocol::Frame frame = std::move(*it);
    frames.erase(it);
    return frame;
}

//! Minimal in-process bridge: answers HELLO, records every frame, can inject frames and drop the socket.
class FakeBridge
{
public:
    //! Answers HELLO with a refusal carrying `rejection` when set, else accepts.
    explicit FakeBridge(std::optional<std::string> rejection = std::nullopt)
        : m_listener(TcpSocket::listen(Endpoint{ "127.0.0.1", 0 }, 1)), m_rejection(std::move(rejection))
    {
        m_thread = std::thread(&FakeBridge::serve, this);
    }

    ~FakeBridge()
    {
        m_stop = true;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            if (m_client)
            {
                m_client->shutdown();
            }
        }
        m_thread.join();
    }

    uint16_t port() const
    {
        return m_listener.local_port();
    }

    std::optional<protocol::Frame> wait_for(protocol::FrameType type, std::chrono::milliseconds timeout = kWait)
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (true)
        {
            if (auto frame = take_frame(m_frames, type))
            {
                return frame;
            }
            if (m_cv.wait_until(lock, deadline) == std::cv_status::timeout)
            {
                return std::nullopt;
            }
        }
    }

    bool send(protocol::FrameType type, uint16_t channel_id, const std::vector<uint8_t>& payload)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_client && send_frame(*m_client, type, channel_id, m_seq++, payload);
    }

    void drop_connection()
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_client)
        {
            m_client->shutdown();
        }
    }

    bool client_closed(std::chrono::milliseconds timeout = kWait)
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [this] { return m_closed; });
    }

private:
    void serve()
    {
        std::unique_ptr<ITransport> client;
        while (!m_stop && !client)
        {
            client = TcpTransport::accept(m_listener, std::chrono::milliseconds(50));
        }
        if (!client)
        {
            return;
        }

        std::vector<uint8_t> bytes;
        if (client->receive(bytes, kWait) != ReceiveResult::Ok)
        {
            return;
        }
        protocol::Frame hello = protocol::split_frame(std::move(bytes));
        if (hello.header.type != protocol::FrameType::Hello)
        {
            return;
        }
        ITransport* transport = client.get();
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_client = std::move(client);
            m_frames.push_back(std::move(hello));
            send_frame(*m_client, protocol::FrameType::HelloAck, protocol::kSessionChannelId, m_seq++,
                       protocol::encode_hello_ack(protocol::HelloAck{ !m_rejection, m_rejection.value_or("") }));
        }
        m_cv.notify_all();

        while (!m_stop)
        {
            const ReceiveResult result = transport->receive(bytes, std::chrono::milliseconds(50));
            if (result == ReceiveResult::Timeout)
            {
                continue;
            }
            std::lock_guard<std::mutex> lock(m_mutex);
            if (result == ReceiveResult::Ok)
            {
                m_frames.push_back(protocol::split_frame(std::move(bytes)));
            }
            else
            {
                m_closed = true;
                m_cv.notify_all();
                return;
            }
            m_cv.notify_all();
        }
    }

    TcpSocket m_listener;
    std::optional<std::string> m_rejection;
    std::atomic<bool> m_stop{ false };
    std::thread m_thread;

    std::mutex m_mutex;
    std::condition_variable m_cv;
    std::unique_ptr<ITransport> m_client;
    std::deque<protocol::Frame> m_frames;
    uint32_t m_seq = 0;
    bool m_closed = false;
};

//! In-memory ITransport standing in for a stalled TCP link: while held, send() blocks like a write into a full
//! socket; released frames are recorded. receive() serves the accepting HELLO_ACK, then delivered frames, and a
//! HEARTBEAT whenever none arrived within its timeout, like a live bridge (so the session's peer timeout never ends a
//! slow test), until go_silent().
class BlockingTransport final : public ITransport
{
public:
    //! `ack_version` is the protocol version in the HELLO_ACK header, to stand in for a bridge of another version.
    explicit BlockingTransport(uint8_t ack_version = protocol::kProtocolVersion)
    {
        m_inbox.push_back(protocol::encode_frame(protocol::FrameType::HelloAck, protocol::kSessionChannelId,
                                                 protocol::encode_hello_ack(protocol::HelloAck{ true, "" })));
        m_inbox.back()[protocol::kVersionOffset] = ack_version;
        protocol::stamp_header(m_inbox.back(), 0, core::os_monotonic_now_ns());
    }

    bool send(const uint8_t* frame, size_t size) override
    {
        protocol::Frame sent = protocol::split_frame(std::vector<uint8_t>(frame, frame + size));
        const protocol::FrameType type = sent.header.type;
        std::unique_lock<std::mutex> lock(m_mutex);
        const auto held = [this, type] { return m_held || m_held_type == type; };
        m_blocked = held();
        m_cv.wait(lock, [&] { return !held() || m_closed; });
        m_blocked = false;
        if (m_closed || m_fail_sends)
        {
            return false;
        }
        m_sent.push_back(std::move(sent));
        m_cv.notify_all();
        return true;
    }

    ReceiveResult receive(std::vector<uint8_t>& frame, std::chrono::milliseconds timeout) override
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        ++m_receive_calls;
        m_cv.notify_all();
        if (!m_cv.wait_for(lock, timeout, [this] { return !m_inbox.empty() || m_closed || m_malformed; }))
        {
            if (m_silent)
            {
                return ReceiveResult::Timeout;
            }
            frame = protocol::encode_frame(protocol::FrameType::Heartbeat, protocol::kSessionChannelId, {});
            protocol::stamp_header(frame, 0, core::os_monotonic_now_ns());
            return ReceiveResult::Ok;
        }
        if (m_closed)
        {
            return ReceiveResult::Closed;
        }
        if (std::exchange(m_malformed, false))
        {
            return ReceiveResult::Malformed;
        }
        frame = std::move(m_inbox.front());
        m_inbox.pop_front();
        m_taken_by_call = m_receive_calls;
        return ReceiveResult::Ok;
    }

    void shutdown() override
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_closed = true;
        m_cv.notify_all();
    }

    void hold(bool held)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_held = held;
        m_cv.notify_all();
    }

    //! While set, a send() of a frame of this type blocks as hold(true) does; other frames go through.
    void hold_type(std::optional<protocol::FrameType> type)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_held_type = type;
        m_cv.notify_all();
    }

    //! True once the session has taken every delivered frame and come back for the next one, which it does only
    //! after it has handled the last frame it took.
    bool wait_handled(std::chrono::milliseconds timeout = kWait)
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        return m_cv.wait_for(lock, timeout, [this] { return m_inbox.empty() && m_receive_calls > m_taken_by_call; });
    }

    //! Hands `frame` to the session as if the bridge had sent it.
    void deliver(std::vector<uint8_t> frame)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_inbox.push_back(std::move(frame));
        m_cv.notify_all();
    }

    //! The next receive() reports a message the transport could not frame (TcpTransport: bad length prefix).
    void deliver_malformed()
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_malformed = true;
        m_cv.notify_all();
    }

    //! From now on every send() fails, as on a broken link; receive() goes on as before.
    void fail_sends()
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_fail_sends = true;
    }

    //! From now on a receive() that gets nothing times out instead of handing out a HEARTBEAT: a bridge gone silent.
    void go_silent()
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_silent = true;
    }

    //! True while a send() is waiting for hold(false), or for hold_type() to release its frame type.
    bool blocked() const
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_blocked;
    }

    std::optional<protocol::Frame> wait_for(protocol::FrameType type, std::chrono::milliseconds timeout = kWait)
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (true)
        {
            if (auto frame = take_frame(m_sent, type))
            {
                return frame;
            }
            if (m_cv.wait_until(lock, deadline) == std::cv_status::timeout)
            {
                return std::nullopt;
            }
        }
    }

private:
    mutable std::mutex m_mutex;
    std::condition_variable m_cv;
    bool m_held = false;
    std::optional<protocol::FrameType> m_held_type;
    bool m_blocked = false;
    uint64_t m_receive_calls = 0;
    uint64_t m_taken_by_call = 0;
    bool m_closed = false;
    bool m_fail_sends = false;
    bool m_malformed = false;
    bool m_silent = false;
    std::deque<protocol::Frame> m_sent;
    std::deque<std::vector<uint8_t>> m_inbox;
};

std::array<XrHandJointLocationEXT, XR_HAND_JOINT_COUNT_EXT> make_joints(float seed)
{
    std::array<XrHandJointLocationEXT, XR_HAND_JOINT_COUNT_EXT> joints{};
    for (size_t i = 0; i < joints.size(); ++i)
    {
        const float f = seed + 0.001f * static_cast<float>(i);
        joints[i].locationFlags = XR_SPACE_LOCATION_POSITION_VALID_BIT | static_cast<uint64_t>(i) << 32;
        joints[i].pose = { { f, -f, 2.0f * f, 1.0f - f }, { 3.0f * f, 4.0f * f, -5.0f * f } };
        joints[i].radius = 0.01f + f;
    }
    return joints;
}

//! A valid, tracked wrist sample of `hand` with its position's y set to `y`.
protocol::WristSample tracked_wrist(XrHandEXT hand, float y)
{
    protocol::WristSample wrist;
    wrist.sample_time_local_common_clock_ns = 1000;
    wrist.hand = hand;
    wrist.sample.valid = true;
    wrist.sample.tracked = true;
    wrist.sample.pose.position = { 0.1f, y, -0.4f };
    return wrist;
}

class DummyTracker final : public core::ITracker
{
public:
    std::string_view get_name() const override
    {
        return "dummy";
    }
};

//! Hands a frame of `type` on `channel_id` to the session as if the bridge had sent it.
void deliver_frame(BlockingTransport& link, protocol::FrameType type, uint16_t channel_id, const std::vector<uint8_t>& payload)
{
    std::vector<uint8_t> frame = protocol::encode_frame(type, channel_id, payload);
    protocol::stamp_header(frame, 1, core::os_monotonic_now_ns());
    link.deliver(std::move(frame));
}

bool wait_until(const std::function<bool()>& predicate, std::chrono::milliseconds timeout = kWait)
{
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!predicate())
    {
        if (std::chrono::steady_clock::now() > deadline)
        {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return true;
}

std::unique_ptr<ITransport> connect_to(uint16_t port)
{
    return std::make_unique<TcpTransport>(TcpSocket::connect(Endpoint{ "127.0.0.1", port }, kConnectTimeout));
}

} // namespace

TEST_CASE("RemotePluginSession performs the HELLO handshake", "[remote_device_bridge][unit]")
{
    FakeBridge bridge;
    RemotePluginSession session(
        connect_to(bridge.port()), "test_app", { .schema_push = true, .hand_tracking_push = true });
    REQUIRE(session.connected());

    const auto hello = bridge.wait_for(protocol::FrameType::Hello);
    REQUIRE(hello.has_value());
    REQUIRE(hello->header.channel_id == protocol::kSessionChannelId);
    REQUIRE(hello->header.seq == 0);
    REQUIRE(protocol::decode_hello(hello->payload).app_name == "test_app");
    const protocol::Hello decoded = protocol::decode_hello(hello->payload);
    REQUIRE(decoded.app_name == "test_app");
    REQUIRE(decoded.requirements.schema_push);
    REQUIRE(decoded.requirements.hand_tracking_push);
    REQUIRE_FALSE(decoded.requirements.wrist_tracking_pull);
}

TEST_CASE("RemotePluginSession fails fast when the bridge refuses or is absent", "[remote_device_bridge][unit]")
{
    SECTION("HELLO_ACK with accepted=0 throws with the reason")
    {
        FakeBridge bridge(std::string("no OpenXR runtime"));
        try
        {
            RemotePluginSession session(connect_to(bridge.port()), "test_app", {});
            FAIL("expected std::runtime_error");
        }
        catch (const std::runtime_error& e)
        {
            REQUIRE(std::string(e.what()).find("no OpenXR runtime") != std::string::npos);
        }
    }
    SECTION("a bridge on protocol version 0 is named in the error")
    {
        REQUIRE_THROWS_WITH(RemotePluginSession(std::make_unique<BlockingTransport>(0), "test_app", {}),
                            Catch::Matchers::ContainsSubstring("undecodable HELLO_ACK: protocol: peer speaks protocol "
                                                               "version 0, this build speaks version 1"));
    }
    SECTION("nothing listening throws")
    {
        TcpSocket probe = TcpSocket::listen(Endpoint{ "127.0.0.1", 0 }, 1);
        const uint16_t free_port = probe.local_port();
        probe.close();
        REQUIRE_THROWS_AS(RemotePluginSession(connect_to(free_port), "test_app", {}), std::runtime_error);
    }
    SECTION("a null transport is rejected")
    {
        REQUIRE_THROWS_AS(RemotePluginSession(std::unique_ptr<ITransport>(), "test_app", {}), std::invalid_argument);
    }
}

TEST_CASE("RemotePluginSession stops waiting for HELLO_ACK once a stop is requested", "[remote_device_bridge][unit]")
{
    // A bridge that accepts the connection and never answers. It reads until the plugin hangs up, and hangs up itself
    // after 5 s so the test ends even if the stop request is ignored.
    TcpSocket listener = TcpSocket::listen(Endpoint{ "127.0.0.1", 0 }, 1);
    // std::jthread joins on every exit: a throw or failed REQUIRE before the join() below cannot end the binary in
    // std::terminate.
    std::jthread silent_bridge(
        [&listener]
        {
            TcpSocket client = listener.accept(kWait);
            const auto hang_up = std::chrono::steady_clock::now() + std::chrono::seconds{ 5 };
            uint8_t byte = 0;
            while (client.valid() && std::chrono::steady_clock::now() < hang_up &&
                   client.recv_all(&byte, 1, std::chrono::milliseconds{ 100 }) != core::RecvResult::Closed)
            {
            }
        });

    std::atomic<bool> stop{ false };
    std::jthread ctrl_c(
        [&stop]
        {
            std::this_thread::sleep_for(std::chrono::milliseconds{ 300 });
            stop = true;
        });
    const core::PluginSessionFactory factory = make_remote_plugin_session_factory(
        "test_app", RemoteAddress{ Endpoint{ "127.0.0.1", listener.local_port() } }, [&stop] { return stop.load(); });
    const auto start = std::chrono::steady_clock::now();
    std::string error;
    try
    {
        factory({}, {});
    }
    catch (const std::runtime_error& e)
    {
        error = e.what();
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    ctrl_c.join();
    silent_bridge.join();

    INFO("elapsed " << std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() << " ms: " << error);
    CHECK(error == "RemotePluginSession: stopped while waiting for HELLO_ACK");
    CHECK(elapsed < std::chrono::milliseconds{ 1000 });
}

TEST_CASE("RemotePluginSession enforces declared requirements", "[remote_device_bridge][unit]")
{
    FakeBridge bridge;
    RemotePluginSession session(
        connect_to(bridge.port()), "test_app", { .schema_push = false, .hand_tracking_push = true });

    REQUIRE_THROWS_AS(session.create_schema_push_channel(core::SchemaPusherConfig{}), std::logic_error);
    core::IPluginPullChannel& pull = session.pull_channel();
    REQUIRE_THROWS_AS(pull.wrist_tracking_source(), std::logic_error);
    const DummyTracker tracker;
    REQUIRE_THROWS_AS(pull.get_tracker_impl(tracker), std::runtime_error);
    REQUIRE(bridge.wait_for(protocol::FrameType::OpenPull).has_value());
}

TEST_CASE("RemotePluginSession rejects hand-tracking push when it was not declared", "[remote_device_bridge][unit]")
{
    FakeBridge bridge;
    RemotePluginSession session(
        connect_to(bridge.port()), "test_app", { .schema_push = true, .hand_tracking_push = false });

    REQUIRE_THROWS_AS(session.create_hand_tracking_push_channel(XR_HAND_LEFT_EXT), std::logic_error);
    REQUIRE_FALSE(bridge.wait_for(protocol::FrameType::OpenHand, std::chrono::milliseconds(200)).has_value());
}

TEST_CASE("RemotePluginSession forwards OPEN_HAND, HAND_SAMPLE and CLOSE bit-exact", "[remote_device_bridge][unit]")
{
    FakeBridge bridge;
    RemotePluginSession session(connect_to(bridge.port()), "test_app", { .hand_tracking_push = true });

    uint16_t channel_id = 0;
    {
        const auto channel = session.create_hand_tracking_push_channel(XR_HAND_RIGHT_EXT);
        const auto open = bridge.wait_for(protocol::FrameType::OpenHand);
        REQUIRE(open.has_value());
        REQUIRE(open->header.channel_id != protocol::kSessionChannelId);
        REQUIRE(protocol::decode_open_hand(open->payload) == XR_HAND_RIGHT_EXT);
        channel_id = open->header.channel_id;

        const auto joints = make_joints(0.25f);
        channel->push(joints.data(), 123456789LL);

        const auto sample = bridge.wait_for(protocol::FrameType::HandSample);
        REQUIRE(sample.has_value());
        REQUIRE(sample->header.channel_id == channel_id);
        const protocol::HandSample decoded = protocol::decode_hand_sample(sample->payload);
        REQUIRE(decoded.sample_time_local_common_clock_ns == 123456789LL);
        for (size_t i = 0; i < joints.size(); ++i)
        {
            REQUIRE(std::memcmp(&decoded.joints[i], &joints[i], sizeof(XrHandJointLocationEXT)) == 0);
        }
    }

    const auto close = bridge.wait_for(protocol::FrameType::Close);
    REQUIRE(close.has_value());
    REQUIRE(close->header.channel_id == channel_id);
    REQUIRE(close->payload.empty());
}

TEST_CASE("RemotePluginSession forwards schema channels", "[remote_device_bridge][unit]")
{
    FakeBridge bridge;
    RemotePluginSession session(connect_to(bridge.port()), "test_app", { .schema_push = true });

    const core::SchemaPusherConfig config{ .collection_id = "collection",
                                           .max_flatbuffer_size = 64,
                                           .tensor_identifier = "tensor",
                                           .localized_name = "Localized",
                                           .app_name = "test_app" };
    auto channel = session.create_schema_push_channel(config);

    const auto open = bridge.wait_for(protocol::FrameType::OpenSchema);
    REQUIRE(open.has_value());
    REQUIRE(protocol::decode_open_schema(open->payload).localized_name == "Localized");

    const std::vector<uint8_t> bytes = { 1, 2, 3, 4, 5 };
    channel->push_buffer(bytes.data(), bytes.size(), 77, 88);
    const auto sample = bridge.wait_for(protocol::FrameType::SchemaSample);
    REQUIRE(sample.has_value());
    REQUIRE(sample->header.channel_id == open->header.channel_id);
    const protocol::SchemaSample decoded = protocol::decode_schema_sample(sample->payload);
    REQUIRE(decoded.bytes == bytes);
    REQUIRE(decoded.sample_time_local_common_clock_ns == 77);
    REQUIRE(decoded.sample_time_raw_device_clock_ns == 88);
}

TEST_CASE("RemotePluginSession rejects a schema sample the local session would reject, before it is sent",
          "[remote_device_bridge][unit]")
{
    FakeBridge bridge;
    RemotePluginSession session(connect_to(bridge.port()), "test_app", { .schema_push = true });
    auto channel = session.create_schema_push_channel(
        core::SchemaPusherConfig{ .collection_id = "collection", .max_flatbuffer_size = 64 });
    REQUIRE(bridge.wait_for(protocol::FrameType::OpenSchema).has_value());

    // Same exceptions and words as OpenXRSchemaPushChannel::push_buffer.
    const std::vector<uint8_t> too_big(65, 0x11);
    REQUIRE_THROWS_WITH(channel->push_buffer(too_big.data(), too_big.size(), 1, 1),
                        "Serialized data size (65 bytes) exceeds max_flatbuffer_size (64 bytes)");
    const std::vector<uint8_t> bytes = { 1, 2, 3 };
    REQUIRE_THROWS_WITH(channel->push_buffer(bytes.data(), bytes.size(), 1, -1),
                        "push_buffer: sample_time_raw_device_clock_ns is negative (-1)");

    // Neither reached the bridge; the next good sample does, and the session is still up.
    channel->push_buffer(bytes.data(), bytes.size(), 2, 2);
    const auto sample = bridge.wait_for(protocol::FrameType::SchemaSample);
    REQUIRE(sample.has_value());
    REQUIRE(protocol::decode_schema_sample(sample->payload).bytes == bytes);
    REQUIRE_FALSE(bridge.wait_for(protocol::FrameType::SchemaSample, std::chrono::milliseconds(200)).has_value());
    REQUIRE(session.connected());
}

TEST_CASE("RemotePluginSession exposes bridge wrist samples through the pull channel", "[remote_device_bridge][unit]")
{
    FakeBridge bridge;
    core::WristTrackingSourceConfig config;
    config.mode = core::WristTrackingSourceMode::HandTracking;
    config.left_aim_to_wrist = { { 0.0f, 0.0f, 0.0f, 1.0f }, { 0.5f, 0.0f, 0.0f } };
    config.right_aim_to_wrist = { { 0.0f, 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 0.0f } };
    RemotePluginSession session(connect_to(bridge.port()), "test_app", { .wrist_tracking_pull = config });

    const auto hello = bridge.wait_for(protocol::FrameType::Hello);
    REQUIRE(hello.has_value());
    const auto declared = protocol::decode_hello(hello->payload).requirements.wrist_tracking_pull;
    REQUIRE(declared.has_value());
    REQUIRE(declared->mode == core::WristTrackingSourceMode::HandTracking);
    REQUIRE(declared->left_aim_to_wrist.position.x == 0.5f);
    const auto open_pull = bridge.wait_for(protocol::FrameType::OpenPull);
    REQUIRE(open_pull.has_value());

    core::IPluginPullChannel& pull = session.pull_channel();
    core::IWristTrackingSource& source = pull.wrist_tracking_source();
    pull.update();
    core::WristTrackingSample before = source.query(XR_HAND_LEFT_EXT, 0);
    REQUIRE_FALSE(before.valid);
    REQUIRE_FALSE(before.tracked);

    REQUIRE(bridge.send(protocol::FrameType::WristSample, open_pull->header.channel_id,
                        protocol::encode_wrist_sample(tracked_wrist(XR_HAND_LEFT_EXT, 1.2f))));

    REQUIRE(wait_until([&] { return source.query(XR_HAND_LEFT_EXT, 0).valid; }));
    const core::WristTrackingSample left = source.query(XR_HAND_LEFT_EXT, 0);
    REQUIRE(left.tracked);
    REQUIRE(left.pose.position.y == 1.2f);
    REQUIRE_FALSE(source.query(XR_HAND_RIGHT_EXT, 0).valid);
}

TEST_CASE("RemotePluginSession reports the cached wrist pose as untracked once the link is gone",
          "[remote_device_bridge][unit]")
{
    auto transport = std::make_unique<BlockingTransport>();
    BlockingTransport& link = *transport;
    RemotePluginSession session(std::move(transport), "test_app", { .wrist_tracking_pull = kWristConfig });
    const auto open_pull = link.wait_for(protocol::FrameType::OpenPull);
    REQUIRE(open_pull.has_value());
    core::IWristTrackingSource& source = session.pull_channel().wrist_tracking_source();

    for (const XrHandEXT hand : { XR_HAND_LEFT_EXT, XR_HAND_RIGHT_EXT })
    {
        std::vector<uint8_t> frame = protocol::encode_frame(
            protocol::FrameType::WristSample, open_pull->header.channel_id,
            protocol::encode_wrist_sample(tracked_wrist(hand, hand == XR_HAND_LEFT_EXT ? 1.2f : 1.3f)));
        protocol::stamp_header(frame, 1, core::os_monotonic_now_ns());
        link.deliver(std::move(frame));
    }
    REQUIRE(wait_until([&] { return session.stats().wrist_rx == 2; }));
    REQUIRE(source.query(XR_HAND_LEFT_EXT, 0).tracked);
    REQUIRE(source.query(XR_HAND_RIGHT_EXT, 0).tracked);

    // Every way the receive or send side can end the session.
    const auto deliver = [&link](protocol::FrameType type, const std::vector<uint8_t>& payload)
    { deliver_frame(link, type, protocol::kSessionChannelId, payload); };
    std::chrono::milliseconds disconnect_wait = kWait;
    SECTION("the bridge closes the connection")
    {
        link.shutdown();
    }
    SECTION("the bridge sends ERROR on channel 0")
    {
        deliver(protocol::FrameType::Error, protocol::encode_error("fatal"));
    }
    SECTION("the transport reports a malformed message")
    {
        link.deliver_malformed();
    }
    SECTION("the bridge sends a frame that does not decode")
    {
        link.deliver(std::vector<uint8_t>(protocol::kHeaderSize, 0xEE));
    }
    SECTION("the bridge sends an unexpected frame type")
    {
        deliver(protocol::FrameType::HelloAck, protocol::encode_hello_ack(protocol::HelloAck{ true, "" }));
    }
    SECTION("a send fails")
    {
        link.fail_sends(); // the session's next frame, its periodic HEARTBEAT, fails
    }
    SECTION("the bridge goes silent past the peer timeout")
    {
        link.go_silent();
        disconnect_wait = std::chrono::milliseconds(6000);
    }
    REQUIRE(wait_until([&] { return !session.connected(); }, disconnect_wait));

    for (const XrHandEXT hand : { XR_HAND_LEFT_EXT, XR_HAND_RIGHT_EXT })
    {
        const core::WristTrackingSample after = source.query(hand, 0);
        CHECK_FALSE(after.tracked);
        // The last pose stays usable (valid) but is no longer tracked.
        CHECK(after.valid);
        CHECK(after.pose.position.y == (hand == XR_HAND_LEFT_EXT ? 1.2f : 1.3f));
    }
}

TEST_CASE("RemotePluginSession answers every PING with a PONG", "[remote_device_bridge][unit]")
{
    FakeBridge bridge;
    RemotePluginSession session(connect_to(bridge.port()), "test_app", { .hand_tracking_push = true });
    REQUIRE(bridge.wait_for(protocol::FrameType::Hello).has_value());

    for (int i = 0; i < 3; ++i)
    {
        const int64_t before = core::os_monotonic_now_ns();
        REQUIRE(bridge.send(protocol::FrameType::Ping, protocol::kSessionChannelId, {}));
        const auto frame = bridge.wait_for(protocol::FrameType::Pong);
        const int64_t after = core::os_monotonic_now_ns();
        REQUIRE(frame.has_value());
        REQUIRE(frame->header.channel_id == protocol::kSessionChannelId);
        const protocol::Pong pong = protocol::decode_pong(frame->payload);
        // Same host, same clock: before <= ping_sent (the PING header t_send) <= ping_received <= the PONG header
        // t_send <= after.
        REQUIRE(before <= pong.ping_sent_ns);
        REQUIRE(pong.ping_sent_ns <= pong.ping_received_ns);
        REQUIRE(pong.ping_received_ns <= frame->header.t_send_monotonic_ns);
        REQUIRE(frame->header.t_send_monotonic_ns <= after);
    }
}

TEST_CASE("A PONG that waited in the send queue reports when it was sent, not when it was queued",
          "[remote_device_bridge][unit]")
{
    auto transport = std::make_unique<BlockingTransport>();
    BlockingTransport& link = *transport;
    RemotePluginSession session(std::move(transport), "test_app", { .hand_tracking_push = true });
    auto channel = session.create_hand_tracking_push_channel(XR_HAND_LEFT_EXT);
    const auto joints = make_joints(0.1f);

    // Stall the link: the sender thread blocks inside send() on this sample.
    link.hold(true);
    channel->push(joints.data(), 1);
    REQUIRE(wait_until([&] { return link.blocked(); }));

    std::vector<uint8_t> ping = protocol::encode_frame(protocol::FrameType::Ping, protocol::kSessionChannelId, {});
    const int64_t ping_sent_ns = core::os_monotonic_now_ns();
    protocol::stamp_header(ping, 1, ping_sent_ns);
    link.deliver(std::move(ping));
    REQUIRE(link.wait_handled()); // the PONG is queued behind the stalled send

    const int64_t released_ns = core::os_monotonic_now_ns();
    link.hold(false);
    const auto frame = link.wait_for(protocol::FrameType::Pong);
    REQUIRE(frame.has_value());
    const protocol::Pong pong = protocol::decode_pong(frame->payload);
    REQUIRE(pong.ping_sent_ns == ping_sent_ns);
    REQUIRE(pong.ping_received_ns >= ping_sent_ns);
    REQUIRE(pong.ping_received_ns < released_ns);
    // The send time is when the PONG left after the stall, so t3 - t2 covers the time it waited in the queue.
    REQUIRE(frame->header.t_send_monotonic_ns >= released_ns);
}

TEST_CASE("RemotePluginSession keeps the session when the bridge refuses one channel", "[remote_device_bridge][unit]")
{
    FakeBridge bridge;
    RemotePluginSession session(
        connect_to(bridge.port()), "test_app", { .schema_push = true, .hand_tracking_push = true });
    core::SchemaPusherConfig config;
    config.collection_id = "tactile";
    config.max_flatbuffer_size = 40960;
    auto refused = session.create_schema_push_channel(config);
    auto hand = session.create_hand_tracking_push_channel(XR_HAND_LEFT_EXT);
    const auto open_schema = bridge.wait_for(protocol::FrameType::OpenSchema);
    const auto open_hand = bridge.wait_for(protocol::FrameType::OpenHand);
    REQUIRE(open_schema.has_value());
    REQUIRE(open_hand.has_value());

    SECTION("ERROR on a channel id refuses only that channel")
    {
        const std::string reason =
            "schema 'tactile' sample size 40960 bytes exceeds bridge cap 32768 bytes (runtime "
            "limit); channel refused";
        REQUIRE(bridge.send(protocol::FrameType::Error, open_schema->header.channel_id, protocol::encode_error(reason)));
        REQUIRE(wait_until([&] { return session.stats().refused_channels.count(open_schema->header.channel_id) == 1; }));
        REQUIRE(session.stats().refused_channels.at(open_schema->header.channel_id) == reason);
        REQUIRE(session.connected());

        const std::vector<uint8_t> bytes(16, 0x5A);
        refused->push_buffer(bytes.data(), bytes.size(), 1, 1);
        const auto joints = make_joints(0.3f);
        hand->push(joints.data(), 42);
        const auto sample = bridge.wait_for(protocol::FrameType::HandSample);
        REQUIRE(sample.has_value());
        REQUIRE(sample->header.channel_id == open_hand->header.channel_id);
        REQUIRE_FALSE(bridge.wait_for(protocol::FrameType::SchemaSample, std::chrono::milliseconds(200)).has_value());
        REQUIRE(session.connected());

        refused.reset(); // CLOSE still goes out so the bridge forgets the refused id
        const auto close = bridge.wait_for(protocol::FrameType::Close);
        REQUIRE(close.has_value());
        REQUIRE(close->header.channel_id == open_schema->header.channel_id);
    }
    SECTION("ERROR on channel 0 ends the session")
    {
        REQUIRE(bridge.send(protocol::FrameType::Error, protocol::kSessionChannelId, protocol::encode_error("fatal")));
        REQUIRE(wait_until([&] { return !session.connected(); }));
        REQUIRE(session.stats().refused_channels.empty());
    }
}

TEST_CASE("A push on a lost RemotePluginSession throws like a failed OpenXR push; the rest stays safe",
          "[remote_device_bridge][unit]")
{
    FakeBridge bridge;
    {
        RemotePluginSession session(
            connect_to(bridge.port()), "test_app",
            { .schema_push = true, .hand_tracking_push = true, .wrist_tracking_pull = kWristConfig });
        auto channel = session.create_hand_tracking_push_channel(XR_HAND_LEFT_EXT);
        core::SchemaPusherConfig config;
        config.collection_id = "tactile";
        config.max_flatbuffer_size = 64;
        auto schema = session.create_schema_push_channel(config);
        REQUIRE(bridge.wait_for(protocol::FrameType::OpenHand).has_value());

        bridge.drop_connection();
        REQUIRE(wait_until([&] { return !session.connected(); }));

        // Pushes throw std::runtime_error, as a push on a lost OpenXR session does, with the reason the link was lost.
        const auto joints = make_joints(0.5f);
        std::string what;
        try
        {
            channel->push(joints.data(), 1);
        }
        catch (const std::runtime_error& e)
        {
            what = e.what();
        }
        REQUIRE_THAT(what, Catch::Matchers::ContainsSubstring("connection closed by the bridge"));
        const std::vector<uint8_t> bytes(16, 0x5A);
        REQUIRE_THROWS_AS(schema->push_buffer(bytes.data(), bytes.size(), 1, 1), std::runtime_error);
        // Caller errors keep their own exception, checked first as in the OpenXR channels.
        REQUIRE_THROWS_AS(channel->push(nullptr, 1), std::invalid_argument);

        // Pulling and wrist queries do not throw; the wrist is untracked.
        REQUIRE_NOTHROW(session.pull_channel().update());
        REQUIRE_FALSE(session.pull_channel().wrist_tracking_source().query(XR_HAND_LEFT_EXT, 0).tracked);
        REQUIRE_THROWS_AS(session.create_hand_tracking_push_channel(XR_HAND_RIGHT_EXT), std::runtime_error);
        REQUIRE_NOTHROW(channel.reset());
        REQUIRE_NOTHROW(schema.reset());
    }
}

TEST_CASE("RemotePluginSession never reconnects after the link drops", "[remote_device_bridge][unit]")
{
    TcpSocket listener = TcpSocket::listen(Endpoint{ "127.0.0.1", 0 }, 4);
    std::unique_ptr<ITransport> bridge_side;
    // std::jthread: joined also when the constructor below throws (a refused or silent bridge).
    std::jthread accept_once(
        [&]
        {
            bridge_side = TcpTransport::accept(listener, kWait);
            std::vector<uint8_t> hello;
            if (bridge_side && bridge_side->receive(hello, kWait) == ReceiveResult::Ok)
            {
                send_frame(*bridge_side, protocol::FrameType::HelloAck, protocol::kSessionChannelId, 0,
                           protocol::encode_hello_ack(protocol::HelloAck{ true, "" }));
            }
        });
    RemotePluginSession session(connect_to(listener.local_port()), "test_app", { .hand_tracking_push = true });
    accept_once.join();
    REQUIRE(bridge_side);
    auto channel = session.create_hand_tracking_push_channel(XR_HAND_LEFT_EXT);

    bridge_side->shutdown();
    REQUIRE(wait_until([&] { return !session.connected(); }));
    const auto joints = make_joints(0.4f);
    for (int i = 0; i < 20; ++i)
    {
        REQUIRE_THROWS_AS(channel->push(joints.data(), i), std::runtime_error);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    // A new HELLO needs a new session (a restarted plugin); nothing connects back on its own.
    REQUIRE(TcpTransport::accept(listener, std::chrono::milliseconds(500)) == nullptr);
}

TEST_CASE("RemotePluginSession closes its channels and the socket on destruction", "[remote_device_bridge][unit]")
{
    FakeBridge bridge;
    {
        RemotePluginSession session(connect_to(bridge.port()), "test_app", { .hand_tracking_push = true });
        auto channel = session.create_hand_tracking_push_channel(XR_HAND_LEFT_EXT);
        REQUIRE(bridge.wait_for(protocol::FrameType::OpenHand).has_value());
    }
    REQUIRE(bridge.wait_for(protocol::FrameType::Close).has_value());
    REQUIRE(bridge.client_closed());
}

TEST_CASE("RemotePluginSession keeps the newest samples per channel while the link is stalled",
          "[remote_device_bridge][unit]")
{
    auto transport = std::make_unique<BlockingTransport>();
    BlockingTransport& link = *transport;
    RemotePluginSession session(std::move(transport), "test_app", { .schema_push = true, .hand_tracking_push = true });
    core::SchemaPusherConfig filler_config;
    filler_config.collection_id = "filler";
    filler_config.max_flatbuffer_size = 64;
    auto filler = session.create_schema_push_channel(filler_config);
    auto fast = session.create_hand_tracking_push_channel(XR_HAND_LEFT_EXT); // "A": 180 Hz
    auto slow = session.create_hand_tracking_push_channel(XR_HAND_RIGHT_EXT); // "B": 60 Hz
    REQUIRE(link.wait_for(protocol::FrameType::OpenSchema).has_value());
    const auto open_fast = link.wait_for(protocol::FrameType::OpenHand);
    const auto open_slow = link.wait_for(protocol::FrameType::OpenHand);
    REQUIRE(open_fast.has_value());
    REQUIRE(open_slow.has_value());
    const uint16_t fast_id = open_fast->header.channel_id;
    const uint16_t slow_id = open_slow->header.channel_id;

    // Stall the link: the sender thread blocks inside send() on the filler sample, so every hand sample pushed
    // from here on can only wait in its channel's queue.
    link.hold(true);
    const std::vector<uint8_t> filler_bytes = { 0xAB };
    filler->push_buffer(filler_bytes.data(), filler_bytes.size(), 0, 0);
    REQUIRE(wait_until([&] { return link.blocked(); }));

    const auto joints = make_joints(0.1f);
    constexpr int kFastPushes = 180;
    constexpr int kSlowPushes = kFastPushes / 3;
    for (int i = 0; i < kFastPushes; ++i)
    {
        fast->push(joints.data(), 1000 + i);
        if (i % 3 == 0)
        {
            slow->push(joints.data(), 2000 + i / 3);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const RemotePluginSession::Stats stalled = session.stats();
    REQUIRE(stalled.dropped_by_channel.at(fast_id) > 0);
    REQUIRE(stalled.dropped_by_channel.at(slow_id) > 0);
    REQUIRE(stalled.dropped_by_channel.at(fast_id) > stalled.dropped_by_channel.at(slow_id));
    REQUIRE(stalled.dropped_queue >= stalled.dropped_by_channel.at(fast_id) + stalled.dropped_by_channel.at(slow_id));
    REQUIRE(session.connected());

    link.hold(false);
    std::vector<int64_t> fast_times;
    std::vector<int64_t> slow_times;
    const auto deadline = std::chrono::steady_clock::now() + kWait;
    while (std::chrono::steady_clock::now() < deadline &&
           (fast_times.empty() || fast_times.back() != 1000 + kFastPushes - 1 || slow_times.empty() ||
            slow_times.back() != 2000 + kSlowPushes - 1))
    {
        const auto frame = link.wait_for(protocol::FrameType::HandSample, std::chrono::milliseconds(200));
        if (!frame.has_value())
        {
            continue;
        }
        (frame->header.channel_id == fast_id ? fast_times : slow_times)
            .push_back(protocol::decode_hand_sample(frame->payload).sample_time_local_common_clock_ns);
    }

    // Each channel delivered its newest sample, in order, from a queue that never held more than 4.
    REQUIRE_FALSE(fast_times.empty());
    REQUIRE_FALSE(slow_times.empty());
    REQUIRE(fast_times.back() == 1000 + kFastPushes - 1);
    REQUIRE(slow_times.back() == 2000 + kSlowPushes - 1);
    REQUIRE(fast_times.size() <= 4);
    REQUIRE(slow_times.size() <= 4);
    REQUIRE(std::is_sorted(fast_times.begin(), fast_times.end()));
    REQUIRE(std::is_sorted(slow_times.begin(), slow_times.end()));
    // The session counts a frame once send() has returned, a moment after the transport recorded it.
    const uint64_t delivered = fast_times.size() + slow_times.size();
    REQUIRE(wait_until([&] { return session.stats().sent_hand == delivered; }));
}

TEST_CASE("RemotePluginSession drops a channel's pending samples when the channel closes", "[remote_device_bridge][unit]")
{
    auto transport = std::make_unique<BlockingTransport>();
    BlockingTransport& link = *transport;
    RemotePluginSession session(std::move(transport), "test_app", { .schema_push = true, .hand_tracking_push = true });
    core::SchemaPusherConfig filler_config;
    filler_config.collection_id = "filler";
    filler_config.max_flatbuffer_size = 64;
    auto filler = session.create_schema_push_channel(filler_config);
    REQUIRE(link.wait_for(protocol::FrameType::OpenSchema).has_value());

    // Stall the sender on a filler sample. A paused TCP peer is not enough: with enlarged socket buffers the kernel
    // absorbs the filler and the hand samples leave before the CLOSE.
    link.hold(true);
    const std::vector<uint8_t> filler_bytes = { 0xCD };
    filler->push_buffer(filler_bytes.data(), filler_bytes.size(), 0, 0);
    REQUIRE(wait_until([&] { return link.blocked(); }));
    {
        auto channel = session.create_hand_tracking_push_channel(XR_HAND_LEFT_EXT);
        const auto joints = make_joints(0.2f);
        for (int i = 0; i < 3; ++i)
        {
            channel->push(joints.data(), i);
        }
    }
    link.hold(false);

    // OPEN_HAND and CLOSE go out in order; the samples queued behind the stalled filler never follow the CLOSE.
    const auto open = link.wait_for(protocol::FrameType::OpenHand);
    REQUIRE(open.has_value());
    const auto close = link.wait_for(protocol::FrameType::Close);
    REQUIRE(close.has_value());
    REQUIRE(close->header.channel_id == open->header.channel_id);
    REQUIRE_FALSE(link.wait_for(protocol::FrameType::HandSample, std::chrono::milliseconds(200)).has_value());
}

TEST_CASE("RemotePluginSession drops a sample larger than its channel's send queue instead of queueing it",
          "[remote_device_bridge][unit]")
{
    auto transport = std::make_unique<BlockingTransport>();
    BlockingTransport& link = *transport;
    RemotePluginSession session(std::move(transport), "test_app", { .schema_push = true });
    core::SchemaPusherConfig filler_config;
    filler_config.collection_id = "filler";
    filler_config.max_flatbuffer_size = 64;
    auto filler = session.create_schema_push_channel(filler_config);
    core::SchemaPusherConfig big_config;
    big_config.collection_id = "big";
    big_config.max_flatbuffer_size = 9u * 1024u * 1024u; // over the 8 MiB queue, under the 16 MiB payload limit
    auto big = session.create_schema_push_channel(big_config);
    REQUIRE(link.wait_for(protocol::FrameType::OpenSchema).has_value());
    const auto open_big = link.wait_for(protocol::FrameType::OpenSchema);
    REQUIRE(open_big.has_value());
    const uint16_t big_id = open_big->header.channel_id;

    link.hold(true);
    const std::vector<uint8_t> filler_bytes = { 0xAB };
    filler->push_buffer(filler_bytes.data(), filler_bytes.size(), 0, 0);
    REQUIRE(wait_until([&] { return link.blocked(); }));

    const std::vector<uint8_t> small(16, 0x11);
    big->push_buffer(small.data(), small.size(), 1, 1);
    const std::vector<uint8_t> huge(big_config.max_flatbuffer_size, 0x22);
    big->push_buffer(huge.data(), huge.size(), 2, 2);
    // The oversized sample is the one dropped; the small one it would have evicted stays queued.
    REQUIRE(session.stats().dropped_by_channel.at(big_id) == 1);
    REQUIRE(session.stats().dropped_queue == 1);

    link.hold(false);
    std::vector<size_t> sent_sizes;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (std::chrono::steady_clock::now() < deadline)
    {
        if (const auto frame = link.wait_for(protocol::FrameType::SchemaSample, std::chrono::milliseconds(50));
            frame && frame->header.channel_id == big_id)
        {
            sent_sizes.push_back(protocol::decode_schema_sample(frame->payload).bytes.size());
        }
    }
    REQUIRE(sent_sizes == std::vector<size_t>{ small.size() });
    REQUIRE(session.connected());
}

TEST_CASE("RemotePluginSession does not send a sample its sender took before the bridge refused the channel",
          "[remote_device_bridge][unit]")
{
    auto transport = std::make_unique<BlockingTransport>();
    BlockingTransport& link = *transport;
    RemotePluginSession session(std::move(transport), "test_app", { .schema_push = true, .hand_tracking_push = true });
    core::SchemaPusherConfig filler_config;
    filler_config.collection_id = "filler";
    filler_config.max_flatbuffer_size = 64;
    auto filler = session.create_schema_push_channel(filler_config);
    const auto open_filler = link.wait_for(protocol::FrameType::OpenSchema);
    REQUIRE(open_filler.has_value());

    // The sender stalls on a filler sample while OPEN_HAND and the hand's first sample queue up behind it, so it
    // takes both in one batch once the filler goes out.
    link.hold(true);
    const std::vector<uint8_t> filler_bytes = { 0xAB };
    filler->push_buffer(filler_bytes.data(), filler_bytes.size(), 0, 0);
    REQUIRE(wait_until([&] { return link.blocked(); }));
    auto hand = session.create_hand_tracking_push_channel(XR_HAND_LEFT_EXT);
    const uint16_t hand_id = open_filler->header.channel_id + 1; // ids are handed out in order
    const auto joints = make_joints(0.6f);
    hand->push(joints.data(), 7);

    // Release the filler, then hold the sender on OPEN_HAND, with the hand sample already taken.
    link.hold_type(protocol::FrameType::OpenHand);
    link.hold(false);
    REQUIRE(link.wait_for(protocol::FrameType::SchemaSample).has_value());
    REQUIRE(wait_until([&] { return link.blocked(); }));

    // The bridge refuses the hand; the session records it while the sender is still inside the OPEN_HAND send.
    std::vector<uint8_t> error =
        protocol::encode_frame(protocol::FrameType::Error, hand_id, protocol::encode_error("hand left is owned"));
    protocol::stamp_header(error, 1, core::os_monotonic_now_ns());
    link.deliver(std::move(error));
    REQUIRE(wait_until([&] { return session.stats().refused_channels.count(hand_id) == 1; }));

    link.hold_type(std::nullopt);
    const auto open = link.wait_for(protocol::FrameType::OpenHand);
    REQUIRE(open.has_value());
    REQUIRE(open->header.channel_id == hand_id);
    REQUIRE_FALSE(link.wait_for(protocol::FrameType::HandSample, std::chrono::milliseconds(300)).has_value());
    REQUIRE(session.stats().sent_hand == 0);
    REQUIRE(session.connected());
}

TEST_CASE("RemotePluginSession answers only the newest PING while its link is stalled, then every PING again",
          "[remote_device_bridge][unit]")
{
    auto transport = std::make_unique<BlockingTransport>();
    BlockingTransport& link = *transport;
    RemotePluginSession session(std::move(transport), "test_app", { .schema_push = true });
    core::SchemaPusherConfig filler_config;
    filler_config.collection_id = "filler";
    filler_config.max_flatbuffer_size = 64;
    auto filler = session.create_schema_push_channel(filler_config);
    REQUIRE(link.wait_for(protocol::FrameType::OpenSchema).has_value());

    link.hold(true);
    const std::vector<uint8_t> filler_bytes = { 0xAB };
    filler->push_buffer(filler_bytes.data(), filler_bytes.size(), 0, 0);
    REQUIRE(wait_until([&] { return link.blocked(); }));

    // A peer that PINGs far faster than the link drains.
    constexpr int kPings = 1000;
    int64_t newest_ping_ns = 0;
    for (int i = 0; i < kPings; ++i)
    {
        std::vector<uint8_t> ping = protocol::encode_frame(protocol::FrameType::Ping, protocol::kSessionChannelId, {});
        newest_ping_ns = core::os_monotonic_now_ns();
        protocol::stamp_header(ping, static_cast<uint32_t>(i), newest_ping_ns);
        link.deliver(std::move(ping));
    }
    REQUIRE(link.wait_handled());

    ClockOffsetEstimator bridge_clock; // what the bridge makes of the PONGs it gets
    const auto add_pong = [&](const protocol::Frame& frame)
    {
        const protocol::Pong pong = protocol::decode_pong(frame.payload);
        bridge_clock.add_two_way_sample(
            pong.ping_sent_ns, pong.ping_received_ns, frame.header.t_send_monotonic_ns, core::os_monotonic_now_ns());
        return pong;
    };

    link.hold(false);
    REQUIRE(link.wait_for(protocol::FrameType::SchemaSample).has_value());
    const auto stalled = link.wait_for(protocol::FrameType::Pong);
    REQUIRE(stalled.has_value());
    REQUIRE(add_pong(*stalled).ping_sent_ns == newest_ping_ns);
    REQUIRE_FALSE(link.wait_for(protocol::FrameType::Pong, std::chrono::milliseconds(300)).has_value());

    // Unstalled, every PING gets its PONG again, and the exchanges reach the bridge's estimator.
    for (int i = 0; i < 10; ++i)
    {
        std::vector<uint8_t> ping = protocol::encode_frame(protocol::FrameType::Ping, protocol::kSessionChannelId, {});
        const int64_t sent_ns = core::os_monotonic_now_ns();
        protocol::stamp_header(ping, static_cast<uint32_t>(kPings + i), sent_ns);
        link.deliver(std::move(ping));
        const auto frame = link.wait_for(protocol::FrameType::Pong);
        REQUIRE(frame.has_value());
        REQUIRE(add_pong(*frame).ping_sent_ns == sent_ns);
    }
    REQUIRE(bridge_clock.offset_source() == ClockOffsetEstimator::Source::TwoWay);
}

TEST_CASE("RemotePluginSession ignores an ERROR for a channel it never opened", "[remote_device_bridge][unit]")
{
    auto transport = std::make_unique<BlockingTransport>();
    BlockingTransport& link = *transport;
    RemotePluginSession session(std::move(transport), "test_app", { .hand_tracking_push = true });
    auto hand = session.create_hand_tracking_push_channel(XR_HAND_LEFT_EXT);
    const auto open = link.wait_for(protocol::FrameType::OpenHand);
    REQUIRE(open.has_value());

    // Refusals for ids the plugin never opened would each keep a peer-chosen reason in the refusal table.
    const std::string reason(1024, 'r');
    for (uint16_t id = 1000; id < 2000; ++id)
    {
        std::vector<uint8_t> error =
            protocol::encode_frame(protocol::FrameType::Error, id, protocol::encode_error(reason));
        protocol::stamp_header(error, id, core::os_monotonic_now_ns());
        link.deliver(std::move(error));
    }
    REQUIRE(link.wait_handled());
    REQUIRE(session.stats().refused_channels.empty());
    REQUIRE(session.connected());

    // A refusal of an open channel still lands.
    std::vector<uint8_t> error = protocol::encode_frame(
        protocol::FrameType::Error, open->header.channel_id, protocol::encode_error("hand left is owned"));
    protocol::stamp_header(error, 1, core::os_monotonic_now_ns());
    link.deliver(std::move(error));
    REQUIRE(link.wait_handled());
    REQUIRE(session.stats().refused_channels.size() == 1);
    REQUIRE(session.stats().refused_channels.at(open->header.channel_id) == "hand left is owned");

    // A second ERROR for the same channel keeps the first reason.
    std::vector<uint8_t> again =
        protocol::encode_frame(protocol::FrameType::Error, open->header.channel_id, protocol::encode_error("other"));
    protocol::stamp_header(again, 2, core::os_monotonic_now_ns());
    link.deliver(std::move(again));
    REQUIRE(link.wait_handled());
    REQUIRE(session.stats().refused_channels.at(open->header.channel_id) == "hand left is owned");

    // An ERROR that arrives after the plugin closed the channel (the bridge refused it meanwhile) changes nothing.
    auto closed = session.create_hand_tracking_push_channel(XR_HAND_RIGHT_EXT);
    const auto open_closed = link.wait_for(protocol::FrameType::OpenHand);
    REQUIRE(open_closed.has_value());
    closed.reset();
    REQUIRE(link.wait_for(protocol::FrameType::Close).has_value());
    std::vector<uint8_t> late = protocol::encode_frame(
        protocol::FrameType::Error, open_closed->header.channel_id, protocol::encode_error("hand right is owned"));
    protocol::stamp_header(late, 3, core::os_monotonic_now_ns());
    link.deliver(std::move(late));
    REQUIRE(link.wait_handled());
    REQUIRE(session.stats().refused_channels.count(open_closed->header.channel_id) == 0);
    REQUIRE(session.connected());
}

TEST_CASE("RemotePluginSession takes wrist samples only from its open pull channel", "[remote_device_bridge][unit]")
{
    auto transport = std::make_unique<BlockingTransport>();
    BlockingTransport& link = *transport;
    RemotePluginSession session(std::move(transport), "test_app", { .wrist_tracking_pull = kWristConfig });
    const auto open_pull = link.wait_for(protocol::FrameType::OpenPull);
    REQUIRE(open_pull.has_value());
    const uint16_t pull_id = open_pull->header.channel_id;
    core::IWristTrackingSource& source = session.pull_channel().wrist_tracking_source();

    SECTION("a WRIST_SAMPLE on a channel that is not the pull channel is a protocol error, never a pose")
    {
        deliver_frame(link, protocol::FrameType::WristSample, static_cast<uint16_t>(pull_id + 7),
                      protocol::encode_wrist_sample(tracked_wrist(XR_HAND_LEFT_EXT, 1.2f)));
        CHECK(wait_until([&] { return !session.connected(); }));
        const core::WristTrackingSample left = source.query(XR_HAND_LEFT_EXT, 0);
        CHECK_FALSE(left.valid);
        CHECK_FALSE(left.tracked);
    }
    SECTION("once the bridge refuses the pull channel, its pose is no longer tracked and later samples are ignored")
    {
        deliver_frame(link, protocol::FrameType::WristSample, pull_id,
                      protocol::encode_wrist_sample(tracked_wrist(XR_HAND_LEFT_EXT, 1.2f)));
        REQUIRE(wait_until([&] { return source.query(XR_HAND_LEFT_EXT, 0).tracked; }));

        deliver_frame(link, protocol::FrameType::Error, pull_id, protocol::encode_error("no wrist source"));
        deliver_frame(link, protocol::FrameType::WristSample, pull_id,
                      protocol::encode_wrist_sample(tracked_wrist(XR_HAND_LEFT_EXT, 1.5f)));
        REQUIRE(link.wait_handled());
        REQUIRE(session.stats().refused_channels.count(pull_id) == 1);
        const core::WristTrackingSample left = source.query(XR_HAND_LEFT_EXT, 0);
        CHECK_FALSE(left.tracked);
        CHECK(left.pose.position.y == 1.2f); // the sample after the refusal was not taken
        CHECK(session.connected());
    }
}

TEST_CASE("RemotePluginSession reports a wrist pose untracked once the bridge stops refreshing it",
          "[remote_device_bridge][unit]")
{
    // The link stays up (the transport hands out HEARTBEATs), but no WRIST_SAMPLE follows the first one, as when the
    // bridge's run thread is held in a long push.
    auto transport = std::make_unique<BlockingTransport>();
    BlockingTransport& link = *transport;
    RemotePluginSession session(std::move(transport), "test_app", { .wrist_tracking_pull = kWristConfig });
    const auto open_pull = link.wait_for(protocol::FrameType::OpenPull);
    REQUIRE(open_pull.has_value());
    core::IWristTrackingSource& source = session.pull_channel().wrist_tracking_source();

    deliver_frame(link, protocol::FrameType::WristSample, open_pull->header.channel_id,
                  protocol::encode_wrist_sample(tracked_wrist(XR_HAND_LEFT_EXT, 1.2f)));
    REQUIRE(wait_until([&] { return source.query(XR_HAND_LEFT_EXT, 0).tracked; }));
    const auto received = std::chrono::steady_clock::now();

    REQUIRE(wait_until([&] { return !source.query(XR_HAND_LEFT_EXT, 0).tracked; }, std::chrono::milliseconds(1500)));
    const auto untracked_after = std::chrono::steady_clock::now() - received;
    INFO("untracked after " << std::chrono::duration_cast<std::chrono::milliseconds>(untracked_after).count() << " ms");
    CHECK(untracked_after >= std::chrono::milliseconds(200));
    CHECK(source.query(XR_HAND_LEFT_EXT, 0).valid); // the pose stays usable
    REQUIRE(session.connected());

    // A fresh sample is tracked again.
    deliver_frame(link, protocol::FrameType::WristSample, open_pull->header.channel_id,
                  protocol::encode_wrist_sample(tracked_wrist(XR_HAND_LEFT_EXT, 1.3f)));
    REQUIRE(wait_until([&] { return source.query(XR_HAND_LEFT_EXT, 0).tracked; }));
}

TEST_CASE("RemotePluginSession ends the session rather than queue control frames without bound on a stalled link",
          "[remote_device_bridge][unit]")
{
    auto transport = std::make_unique<BlockingTransport>();
    BlockingTransport& link = *transport;
    RemotePluginSession session(std::move(transport), "test_app", { .schema_push = true });
    link.hold(true); // nothing leaves; the bridge side stays alive (HEARTBEATs)
    // The sender takes everything queued when it wakes; once it is blocked sending this OPEN, it takes nothing more.
    core::SchemaPusherConfig first;
    first.collection_id = "first";
    first.max_flatbuffer_size = 64;
    auto held = session.create_schema_push_channel(first);
    REQUIRE(wait_until([&] { return link.blocked(); }));

    // Each pass queues an OPEN_SCHEMA carrying a 64 KiB collection id and its CLOSE: 10000 passes would be 625 MiB.
    core::SchemaPusherConfig config;
    config.collection_id = std::string(64 * 1024, 'c');
    config.max_flatbuffer_size = 64;
    int opened = 0;
    std::string error;
    for (; opened < 10000; ++opened)
    {
        try
        {
            session.create_schema_push_channel(config).reset();
        }
        catch (const std::runtime_error& e)
        {
            error = e.what();
            break;
        }
    }
    INFO("channels opened and closed before the session ended: " << opened << ", error: " << error);
    CHECK_FALSE(session.connected());
    // The byte limit (16 MiB plus one header) ends it: a pass queues 65608 bytes, so the 256th OPEN does not fit.
    CHECK(opened == 255);
    link.hold(false);
}

TEST_CASE("RemotePluginSession counts control frames taken for sending against the control queue's limit",
          "[remote_device_bridge][unit]")
{
    auto transport = std::make_unique<BlockingTransport>();
    BlockingTransport& link = *transport;
    RemotePluginSession session(std::move(transport), "test_app", { .schema_push = true });
    REQUIRE(link.wait_for(protocol::FrameType::OpenPull).has_value());

    // The sender is held on a PONG while 200 passes (about 13 MiB of OPEN_SCHEMA + CLOSE) queue up.
    link.hold(true);
    deliver_frame(link, protocol::FrameType::Ping, protocol::kSessionChannelId, {});
    REQUIRE(wait_until([&] { return link.blocked(); }));
    core::SchemaPusherConfig config;
    config.collection_id = std::string(64 * 1024, 'c');
    config.max_flatbuffer_size = 64;
    for (int i = 0; i < 200; ++i)
    {
        session.create_schema_push_channel(config).reset();
    }
    // Released, the sender takes all of them in one batch and is held again on the first OPEN_SCHEMA.
    link.hold_type(protocol::FrameType::OpenSchema);
    link.hold(false);
    REQUIRE(link.wait_for(protocol::FrameType::Pong).has_value());
    REQUIRE(wait_until([&] { return link.blocked(); }));

    // The batch being sent still holds its frames: only the rest of the limit is left.
    int more = 0;
    for (; more < 1000; ++more)
    {
        try
        {
            session.create_schema_push_channel(config).reset();
        }
        catch (const std::runtime_error&)
        {
            break;
        }
    }
    INFO("passes queued while the batch was held: " << more);
    CHECK_FALSE(session.connected());
    CHECK(more <= 60); // (16777240 - 200 * 65608) / 65608 is about 55
    link.hold_type(std::nullopt);
}
