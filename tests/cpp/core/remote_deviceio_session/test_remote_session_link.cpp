// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Both ends of a remote session over loopback: a RemoteSessionHost recording a live DeviceIOSession, and a
// RemoteSessionClient feeding a RemoteSession. The server's KeyboardTracker never touches the OpenXR session
// handles, so placeholder handles stand in for a runtime; plugin-fed trackers read a fake tensor runtime, and the
// trackers that read the headset a fake headset runtime.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <deviceio_base/tracker_vendor.hpp>
#include <deviceio_session/deviceio_session.hpp>
#include <deviceio_session/remote_session.hpp>
#include <deviceio_session/remote_session_client.hpp>
#include <deviceio_session/remote_session_host.hpp>
#include <deviceio_trackers/controller_tracker.hpp>
#include <deviceio_trackers/full_body_tracker.hpp>
#include <deviceio_trackers/generic_3axis_pedal_tracker.hpp>
#include <deviceio_trackers/hand_tracker.hpp>
#include <deviceio_trackers/head_tracker.hpp>
#include <deviceio_trackers/keyboard_tracker.hpp>
#include <mcap/sample_stream.hpp>
#include <oxr_utils/os_time.hpp>
#include <oxr_utils/oxr_session_handles.hpp>
#include <remote_link/message_header.hpp>
#include <remote_link/messages.hpp>
#include <remote_link/reject.hpp>
#include <remote_link/tcp_transport.hpp>
#include <remote_link/websocket_transport.hpp>
#include <robot_state_publisher/robot_state_publisher.hpp>
#include <robot_state_store/robot_state_store.hpp>
#include <schema/controller_generated.h>
#include <schema/full_body_generated.h>
#include <schema/keyboard_generated.h>
#include <schema/pedals_generated.h>
#include <schema/serialized.hpp>
#include <sys/socket.h>
#include <test_support/remote_link_sockets.hpp>

#if defined(XR_USE_TIMESPEC)
#    include <test_support/fake_tensor_runtime.hpp>
#endif

#include <XR_NVX1_action_context.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <poll.h>
#include <pthread.h>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace
{

using namespace std::chrono_literals;
using Catch::Matchers::Message;
using Catch::Matchers::StartsWith;

constexpr std::chrono::milliseconds kWait{ 5000 };
constexpr uint16_t KEY_W = 17;
constexpr uint16_t KEY_A = 30;
constexpr uint16_t KEY_K = 37;

const std::string kHello = R"({"protocol": 1})";
const std::string kHelloAck = R"({"session_id": "test", "server_version": "0"})";
const std::string kWaiting = R"({"stage": "waiting_for_headset"})";
const std::string kReady = R"({"stage": "ready"})";

// Non-null values the keyboard impl never dereferences.
core::OpenXRSessionHandles placeholder_handles()
{
    core::OpenXRSessionHandles handles;
    handles.instance = reinterpret_cast<XrInstance>(1);
    handles.session = reinterpret_cast<XrSession>(1);
    handles.space = reinterpret_cast<XrSpace>(1);
    return handles;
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
        std::this_thread::sleep_for(2ms);
    }
    return true;
}

bool fails(const core::RemoteSessionClient& client)
{
    try
    {
        client.throw_if_failed();
        return false;
    }
    catch (const std::runtime_error&)
    {
        return true;
    }
}

std::vector<uint8_t> bytes(const std::string& text)
{
    return std::vector<uint8_t>(text.begin(), text.end());
}

void send_raw(core::ITransport& transport, core::LinkMessageType type, const std::string& payload)
{
    std::vector<uint8_t> message = core::encode_link_message(static_cast<uint8_t>(type), bytes(payload));
    core::stamp_header(message.data(), 0, core::os_monotonic_now_ns());
    transport.send(message.data(), message.size());
}

std::string tcp_endpoint(const test_support::Listener& listener, bool websocket = false)
{
    return std::string(websocket ? "ws://" : "tcp://") + "127.0.0.1:" + std::to_string(listener.port());
}

//! The keys `keyboard` holds in `session`, or nullopt when it reports no data.
std::optional<std::vector<uint16_t>> held_keys(const core::KeyboardTracker& keyboard, const core::ITrackerSession& session)
{
    const auto& data = keyboard.get_data(session);
    if (!data)
    {
        return std::nullopt;
    }
    std::vector<uint16_t> held;
    if (const auto* keys = data->held_keys())
    {
        held.assign(keys->begin(), keys->end());
    }
    return held;
}

//! The robot end: keyboards "0", "1", ... read through a RemoteSession that a RemoteSessionClient feeds.
struct Robot
{
    explicit Robot(int keyboard_count = 1, int64_t max_tick_age_ns = 250'000'000)
    {
        std::vector<std::pair<const core::ITracker*, std::string>> names;
        for (int i = 0; i < keyboard_count; ++i)
        {
            keyboards.push_back(std::make_unique<core::KeyboardTracker>());
            names.emplace_back(keyboards.back().get(), std::to_string(i));
        }
        session = core::RemoteSession::run({ stream, names, max_tick_age_ns });
    }

    std::vector<std::string> topics() const
    {
        return stream->subscribed_topics();
    }

    void connect(const std::string& endpoint, core::LinkOptions options = {})
    {
        client = core::RemoteSessionClient::connect(endpoint, kHello, stream, kWait, std::move(options));
    }

    //! Updates until keyboard `index` holds exactly `keys`.
    bool wait_for_keys(size_t index, const std::vector<uint16_t>& keys)
    {
        return wait_until(
            [&]
            {
                session->update();
                return held_keys(*keyboards[index], *session) == keys;
            });
    }

    std::vector<std::unique_ptr<core::KeyboardTracker>> keyboards;
    std::shared_ptr<core::TrackerSampleStreamReader> stream = std::make_shared<core::TrackerSampleStreamReader>();
    std::unique_ptr<core::RemoteSession> session;
    std::unique_ptr<core::RemoteSessionClient> client;
};

//! The server end: accepts one connection on its own thread and runs `script` with its RemoteSessionHost.
class Server
{
public:
    using Script = std::function<void(core::RemoteSessionHost& host, const std::atomic<bool>& stop)>;

    //! `adopt_delay` simulates a server still handing over from its previous session.
    Server(bool websocket, Script script, std::chrono::milliseconds adopt_delay = 0ms) : m_websocket(websocket)
    {
        m_thread = std::jthread([this, script = std::move(script), adopt_delay] { run(script, adopt_delay); });
    }

    ~Server()
    {
        stop();
    }

    std::string endpoint() const
    {
        return tcp_endpoint(m_listener, m_websocket);
    }

    //! Sets the script's stop flag and waits until the host is closed.
    void stop()
    {
        m_stop = true;
        if (m_thread.joinable())
        {
            m_thread.join();
        }
    }

    //! What the script threw, if anything.
    std::string error() const
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_error;
    }

private:
    void run(const Script& script, std::chrono::milliseconds adopt_delay)
    {
        try
        {
            const std::optional<test_support::Accepted> accepted = m_listener.accept(kWait);
            if (!accepted)
            {
                throw std::runtime_error("no connection");
            }
            // A delay started at thread launch can elapse before the client starts timing connect().
            std::this_thread::sleep_for(adopt_delay);
            const auto host = core::RemoteSessionHost::adopt(std::move(accepted->socket), m_websocket);
            script(*host, m_stop);
            host->close();
        }
        catch (const std::exception& e)
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_error = e.what();
        }
    }

    bool m_websocket;
    test_support::Listener m_listener{ core::Endpoint{ "127.0.0.1", 0 } };
    std::atomic<bool> m_stop{ false };
    mutable std::mutex m_mutex;
    std::string m_error;
    std::jthread m_thread;
};

//! A server session with one keyboard ("0") holding W.
struct KeyboardServer
{
    std::shared_ptr<core::KeyboardTracker> keyboard = std::make_shared<core::KeyboardTracker>();
    std::shared_ptr<core::KeyboardProvider> provider;

    //! HELLO, HELLO_ACK, the session, then STATUS.
    void start(core::RemoteSessionHost& host, const std::vector<std::string>& topics)
    {
        if (host.wait_hello(kWait) != kHello)
        {
            throw std::runtime_error("no HELLO");
        }
        host.send_hello_ack(kHelloAck);
        host.start_session({ keyboard }, { { keyboard.get(), "0" } }, placeholder_handles(), {}, topics);
        provider = keyboard->create_provider();
        provider->key_down(KEY_W);
        host.send_status(kWaiting);
    }

    //! A tick, so a SAMPLES link message, every 5 ms while `running()` holds and the link lives.
    static void run(core::RemoteSessionHost& host, const std::function<bool()>& running)
    {
        while (running() && host.alive())
        {
            host.tick();
            std::this_thread::sleep_for(5ms);
        }
    }
};

//! The usual script: READY at once, then ticks until the test stops the server.
Server::Script serve_until_stopped(const Robot& robot)
{
    return [&robot](core::RemoteSessionHost& host, const std::atomic<bool>& stop)
    {
        KeyboardServer server;
        server.start(host, robot.topics());
        host.send_ready(kReady);
        KeyboardServer::run(host, [&] { return !stop; });
        host.close();
    };
}

/*!
 * Wraps a transport; while held, send() blocks and wait_writable() reports false, as on a congested network, so
 * latest-wins link messages wait in the Link. Records the tick_seq of every SAMPLES it sends.
 */
class HoldableTransport final : public core::ITransport
{
public:
    explicit HoldableTransport(std::unique_ptr<core::ITransport> inner) : m_inner(std::move(inner))
    {
    }

    bool send(const uint8_t* message, size_t size) override
    {
        {
            std::unique_lock<std::mutex> lock(m_mutex);
            m_cv.wait(lock, [this] { return !m_held || m_shut; });
            if (m_shut)
            {
                return false;
            }
            const core::LinkMessageHeader header = core::decode_header(message);
            if (header.type == static_cast<uint8_t>(core::LinkMessageType::Samples))
            {
                m_samples.push_back(core::decode_samples_prefix(
                                        std::span<const uint8_t>(message + core::kHeaderSize, header.payload_size))
                                        .tick_seq);
            }
        }
        return m_inner->send(message, size);
    }

    core::ReceiveResult receive(std::vector<uint8_t>& message, std::chrono::milliseconds timeout) override
    {
        return m_inner->receive(message, timeout);
    }

    void shutdown() override
    {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_shut = true;
        }
        m_cv.notify_all();
        m_inner->shutdown();
    }

    void shutdown_write() override
    {
        m_inner->shutdown_write();
    }

    bool wait_writable(std::chrono::milliseconds timeout) override
    {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            if (m_held)
            {
                return false;
            }
        }
        return m_inner->wait_writable(timeout);
    }

    void hold(bool held)
    {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_held = held;
        }
        m_cv.notify_all();
    }

    std::vector<uint64_t> samples_sent() const
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_samples;
    }

private:
    std::unique_ptr<core::ITransport> m_inner;
    mutable std::mutex m_mutex;
    std::condition_variable m_cv;
    bool m_held = false;
    bool m_shut = false;
    std::vector<uint64_t> m_samples;
};

} // namespace

TEST_CASE("RemoteSessionClient: a RemoteSession reads the server's keyboard over TCP and WebSocket",
          "[remote][session][network]")
{
    const bool websocket = GENERATE(false, true);
    Robot robot;
    Server server(websocket, serve_until_stopped(robot));

    robot.connect(server.endpoint());
    CHECK(robot.client->hello_ack() == kHelloAck);
    REQUIRE(robot.client->wait_ready(kWait) == core::RemoteReadyState::Ready);
    CHECK(robot.client->latest_status() == kReady);

    REQUIRE(robot.wait_for_keys(0, { KEY_W }));
    CHECK(robot.session->is_fresh());
    REQUIRE(robot.session->tick_age_ns().has_value());
    CHECK(std::llabs(*robot.session->tick_age_ns()) < 250'000'000);
    CHECK(robot.stream->dropped_messages() == 0);
    REQUIRE(wait_until([&] { return robot.client->clock().two_way; }));
    CHECK(robot.client->alive());
    CHECK_NOTHROW(robot.client->throw_if_failed());

    server.stop();
    CHECK(server.error().empty());
}

TEST_CASE("RemoteSessionClient: a reused reader accepts the first tick of a new connection", "[remote][session][network]")
{
    const bool websocket = GENERATE(false, true);
    Robot robot(1, 5'000'000'000);
    const auto topics = robot.topics();
    std::atomic<bool> send_tick{ true };
    const auto serve_one_tick = [&](uint16_t key)
    {
        return [&, key](core::RemoteSessionHost& host, const std::atomic<bool>& stop)
        {
            KeyboardServer keyboard;
            keyboard.start(host, robot.topics());
            keyboard.provider->key_up(KEY_W);
            keyboard.provider->key_down(key);
            if (wait_until([&] { return send_tick || stop; }) && !stop)
            {
                host.tick();
                wait_until([&] { return stop || !host.alive(); });
            }
        };
    };

    {
        Server first(websocket, serve_one_tick(KEY_W));
        robot.connect(first.endpoint());
        REQUIRE(robot.wait_for_keys(0, { KEY_W }));
        robot.client.reset();
    }
    send_tick = false;
    Server second(websocket, serve_one_tick(KEY_A));
    robot.connect(second.endpoint());
    CHECK(robot.topics() == topics);
    CHECK_FALSE(robot.stream->newest_tick_time_ns());
    CHECK(robot.stream->published_tick_time_ns());

    // Both servers send tick 1. No empty update separates the two reads of the same topic.
    send_tick = true;
    REQUIRE(wait_until([&] { return robot.stream->newest_tick_time_ns().has_value(); }));
    robot.session->update();
    CHECK(held_keys(*robot.keyboards[0], *robot.session) == std::vector<uint16_t>{ KEY_A });
}

TEST_CASE("RemoteSessionClient: wait_ready reports Pending until READY arrives", "[remote][session][network]")
{
    Robot robot;
    std::atomic<bool> send_ready{ false };
    Server server(false,
                  [&](core::RemoteSessionHost& host, const std::atomic<bool>& stop)
                  {
                      KeyboardServer keyboard;
                      keyboard.start(host, robot.topics());
                      KeyboardServer::run(host, [&] { return !stop && !send_ready; });
                      host.send_ready(kReady);
                      KeyboardServer::run(host, [&] { return !stop; });
                      host.close();
                  });

    robot.connect(server.endpoint());
    const auto start = std::chrono::steady_clock::now();
    CHECK(robot.client->wait_ready(100ms) == core::RemoteReadyState::Pending);
    CHECK(std::chrono::steady_clock::now() - start >= 100ms);
    REQUIRE(wait_until([&] { return robot.client->latest_status() == kWaiting; }));
    // SAMPLES flow before READY.
    REQUIRE(robot.wait_for_keys(0, { KEY_W }));

    send_ready = true;
    CHECK(robot.client->wait_ready(kWait) == core::RemoteReadyState::Ready);
    CHECK(robot.client->latest_status() == kReady);
    server.stop();
    CHECK(server.error().empty());
}

TEST_CASE("RemoteSessionClient: the server's ERROR text is the failure", "[remote][session][network]")
{
    const bool websocket = GENERATE(false, true);
    Robot robot;

    SECTION("instead of HELLO_ACK")
    {
        Server server(websocket,
                      [](core::RemoteSessionHost& host, const std::atomic<bool>&)
                      {
                          if (host.wait_hello(kWait))
                          {
                              host.send_error("unknown plugin 'nope'");
                          }
                      });
        CHECK_THROWS_MATCHES(robot.connect(server.endpoint()), std::runtime_error, Message("unknown plugin 'nope'"));
    }
    SECTION("while running, and after the link closed")
    {
        std::atomic<bool> fail{ false };
        Server server(websocket,
                      [&](core::RemoteSessionHost& host, const std::atomic<bool>& stop)
                      {
                          KeyboardServer keyboard;
                          keyboard.start(host, robot.topics());
                          host.send_ready(kReady);
                          KeyboardServer::run(host, [&] { return !stop && !fail; });
                          host.send_error("headset lost");
                          host.close();
                      });
        robot.connect(server.endpoint());
        REQUIRE(robot.client->wait_ready(kWait) == core::RemoteReadyState::Ready);
        fail = true;
        REQUIRE(wait_until([&] { return fails(*robot.client); }));
        CHECK_THROWS_MATCHES(robot.client->throw_if_failed(), std::runtime_error, Message("headset lost"));

        // The server closed after the ERROR; the link is down now, and the ERROR is still the reason.
        REQUIRE(wait_until([&] { return !robot.client->alive(); }));
        CHECK_THROWS_MATCHES(robot.client->throw_if_failed(), std::runtime_error, Message("headset lost"));
        CHECK_THROWS_MATCHES(robot.client->wait_ready(0ms), std::runtime_error, Message("headset lost"));
        server.stop();
        CHECK(server.error().empty());
    }
}

TEST_CASE("RemoteSessionClient: the session is lost when the server closes", "[remote][session][network]")
{
    Robot robot;
    Server server(false, serve_until_stopped(robot));
    robot.connect(server.endpoint());
    REQUIRE(robot.client->wait_ready(kWait) == core::RemoteReadyState::Ready);
    REQUIRE(robot.wait_for_keys(0, { KEY_W }));

    server.stop();
    REQUIRE(wait_until([&] { return !robot.client->alive(); }));
    CHECK_THROWS_MATCHES(robot.client->throw_if_failed(), std::runtime_error,
                         Message("Remote session lost: receive failed: connection closed"));
    CHECK_THROWS_AS(robot.client->wait_ready(0ms), std::runtime_error);
    // Without new SAMPLES the stream goes stale, and the keyboard reports no data.
    REQUIRE(wait_until(
        [&]
        {
            robot.session->update();
            return !robot.session->is_fresh();
        }));
    CHECK_FALSE(held_keys(*robot.keyboards[0], *robot.session));
    CHECK(server.error().empty());
}

TEST_CASE("RemoteSessionClient: a future tick expires from local receipt", "[remote][session][network]")
{
    test_support::Listener listener(core::Endpoint{ "127.0.0.1", 0 });
    Robot robot;
    const auto client = core::RemoteSessionClient::start(tcp_endpoint(listener), kHello, robot.stream, kWait);
    auto accepted = listener.accept(kWait);
    REQUIRE(accepted);
    auto transport = core::adopt_transport(std::move(accepted->socket), false);
    send_raw(*transport, core::LinkMessageType::HelloAck, kHelloAck);
    REQUIRE(client->wait_hello_ack(kWait));

    // Advance only the payload timestamp. The header still supplies a normal clock sample.
    const int64_t sent = core::os_monotonic_now_ns();
    const auto payload = core::encode_samples_payload({ 1, sent + 10'000'000'000 }, {});
    auto frame = core::encode_link_message(static_cast<uint8_t>(core::LinkMessageType::Samples), payload);
    core::stamp_header(frame.data(), 1, sent);
    REQUIRE(transport->send(frame.data(), frame.size()));
    REQUIRE(wait_until([&] { return robot.stream->newest_tick_time_ns().has_value(); }));

    const int64_t now = core::os_monotonic_now_ns();
    constexpr int64_t limit = 250'000'000;
    REQUIRE(*robot.stream->newest_tick_time_ns() > now);
    CHECK_FALSE(robot.stream->snapshot(now + limit + 1, limit));
    CHECK_FALSE(robot.stream->published_tick_time_ns());
    CHECK(client->alive());
}

TEST_CASE("RemoteSessionClient: a sample tick outside the local clock range ends the link", "[remote][session][network]")
{
    test_support::Listener listener(core::Endpoint{ "127.0.0.1", 0 });
    Robot robot;
    const auto client = core::RemoteSessionClient::start(tcp_endpoint(listener), kHello, robot.stream, kWait);
    auto accepted = listener.accept(kWait);
    REQUIRE(accepted);
    auto transport = core::adopt_transport(std::move(accepted->socket), false);
    send_raw(*transport, core::LinkMessageType::HelloAck, kHelloAck);
    REQUIRE(client->wait_hello_ack(kWait));

    // The peer's clock started at zero, so even a small positive offset overflows the tick.
    const auto payload = core::encode_samples_payload({ 1, std::numeric_limits<int64_t>::max() }, {});
    const auto bytes = core::encode_link_message(static_cast<uint8_t>(core::LinkMessageType::Samples), payload);
    REQUIRE(transport->send(bytes.data(), bytes.size()));
    REQUIRE(wait_until([&] { return !client->alive(); }));
    CHECK_THROWS_WITH(client->throw_if_failed(),
                      StartsWith("Remote session lost: receive failed: remote session: tick time out of range"));
    CHECK_FALSE(robot.stream->newest_tick_time_ns());
}

TEST_CASE("RemoteSessionClient: a silent server is lost after the peer timeout", "[remote][session][network]")
{
    test_support::Listener listener(core::Endpoint{ "127.0.0.1", 0 });
    std::atomic<bool> done{ false };
    // Answers the HELLO, then reads and never sends.
    std::jthread server(
        [&]
        {
            const std::optional<test_support::Accepted> accepted = listener.accept(kWait);
            if (!accepted)
            {
                return;
            }
            const auto transport = core::adopt_transport(std::move(accepted->socket), false);
            std::vector<uint8_t> message;
            while (!done)
            {
                const core::ReceiveResult result = transport->receive(message, 100ms);
                if (result == core::ReceiveResult::Timeout)
                {
                    continue;
                }
                if (result != core::ReceiveResult::Ok)
                {
                    return;
                }
                if (core::decode_header(message.data()).type == static_cast<uint8_t>(core::LinkMessageType::Hello))
                {
                    send_raw(*transport, core::LinkMessageType::HelloAck, kHelloAck);
                }
            }
        });

    Robot robot;
    core::LinkOptions options;
    options.heartbeat_period = 100ms;
    options.peer_timeout = 300ms;
    robot.connect(tcp_endpoint(listener), options);
    const auto start = std::chrono::steady_clock::now();
    REQUIRE(wait_until([&] { return !robot.client->alive(); }));
    CHECK(std::chrono::steady_clock::now() - start >= 200ms);
    CHECK_THROWS_WITH(robot.client->throw_if_failed(), StartsWith("Remote session lost: no messages for "));
    done = true;
}

TEST_CASE("RemoteSessionClient: connect gives up without HELLO_ACK", "[remote][session][network]")
{
    test_support::Listener listener(core::Endpoint{ "127.0.0.1", 0 });
    std::atomic<bool> done{ false };
    std::jthread server(
        [&]
        {
            const std::optional<test_support::Accepted> accepted = listener.accept(kWait);
            if (!accepted)
            {
                return;
            }
            const auto transport = core::adopt_transport(std::move(accepted->socket), false);
            std::vector<uint8_t> message;
            while (!done && transport->receive(message, 100ms) != core::ReceiveResult::Closed)
            {
            }
        });

    Robot robot;
    CHECK_THROWS_MATCHES(core::RemoteSessionClient::connect(tcp_endpoint(listener), kHello, robot.stream, 200ms),
                         core::RemoteConnectTimeoutError,
                         Message("No HELLO_ACK from the Teleop Session Server before the connect timeout"));
    done = true;
}

TEST_CASE("RemoteSessionClient: connect reports a missing server and bad arguments", "[remote][session][network]")
{
    uint16_t port = 0;
    {
        test_support::Listener listener(core::Endpoint{ "127.0.0.1", 0 });
        port = listener.port();
    }
    Robot robot;
    CHECK_THROWS_WITH(robot.connect("127.0.0.1:" + std::to_string(port)),
                      StartsWith("cannot connect to 127.0.0.1:" + std::to_string(port)));
    CHECK_THROWS_AS(robot.connect("wss://127.0.0.1:1"), std::invalid_argument);
    CHECK_THROWS_AS(core::RemoteSessionClient::connect("127.0.0.1:1", kHello, nullptr, kWait), std::invalid_argument);
}

TEST_CASE("RemoteSessionClient: connect fails with the text of a refusal", "[remote][session][network]")
{
    const bool websocket = GENERATE(false, true);
    const std::string refusal = "busy: another robot app is connected to this Teleop Session Server";
    test_support::Listener listener(core::Endpoint{ "127.0.0.1", 0 });
    std::jthread rejecter(
        [&]
        {
            if (const std::optional<test_support::Accepted> accepted = listener.accept(kWait))
            {
                core::reject_remote_connection(std::move(accepted->socket), websocket, refusal);
            }
        });
    Robot robot;
    CHECK_THROWS_MATCHES(robot.connect(tcp_endpoint(listener, websocket)), std::runtime_error, Message(refusal));
}

TEST_CASE("RemoteSessionHost: wait_hello times out, then fails once the robot is gone", "[remote][session][network]")
{
    test_support::Listener listener(core::Endpoint{ "127.0.0.1", 0 });
    std::unique_ptr<core::ITransport> robot;
    std::jthread connector([&] { robot = core::connect_transport(core::parse_remote(tcp_endpoint(listener)), kWait); });
    const std::optional<test_support::Accepted> accepted = listener.accept(kWait);
    REQUIRE(accepted.has_value());
    connector.join();
    REQUIRE(robot);

    const auto host = core::RemoteSessionHost::adopt(std::move(accepted->socket), false);
    CHECK_FALSE(host->wait_hello(50ms).has_value());
    CHECK(host->alive());
    CHECK(host->close_reason().empty());
    CHECK_THROWS_AS(host->tick(), std::logic_error);

    robot->shutdown();
    CHECK_THROWS_MATCHES(
        host->wait_hello(kWait), std::runtime_error, Message("Remote session lost: receive failed: connection closed"));
    CHECK_FALSE(host->alive());
}

TEST_CASE("RemoteSessionHost: SAMPLES the link cannot send yet merge into one", "[remote][session][network]")
{
    int fds[2];
    REQUIRE(socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, fds) == 0);
    auto holdable =
        std::make_unique<HoldableTransport>(std::make_unique<core::TcpTransport>(test_support::RawSocket(fds[1])));
    HoldableTransport& link = *holdable;
    const auto host = core::RemoteSessionHost::adopt(std::move(holdable));

    // A generous tick age limit: the merged SAMPLES waits in the link while it is held.
    Robot robot(2, 5'000'000'000);
    std::jthread handshake(
        [&]
        {
            try
            {
                if (host->wait_hello(kWait))
                {
                    host->send_hello_ack(kHelloAck);
                }
            }
            catch (const std::exception&)
            {
            }
        });
    robot.client = core::RemoteSessionClient::connect(
        std::make_unique<core::TcpTransport>(test_support::RawSocket(fds[0])), kHello, robot.stream, kWait);
    handshake.join();

    auto keyboard0 = std::make_shared<core::KeyboardTracker>();
    auto keyboard1 = std::make_shared<core::KeyboardTracker>();
    host->start_session({ keyboard0, keyboard1 }, { { keyboard0.get(), "0" }, { keyboard1.get(), "1" } },
                        placeholder_handles(), {}, robot.topics());
    const auto provider0 = keyboard0->create_provider();
    const auto provider1 = keyboard1->create_provider();
    provider0->key_down(KEY_W);
    uint64_t ticks = 0;
    REQUIRE(wait_until(
        [&]
        {
            host->tick();
            ++ticks;
            robot.session->update();
            return held_keys(*robot.keyboards[0], *robot.session) == std::vector<uint16_t>{ KEY_W };
        }));
    // Nothing left to send once the last tick's SAMPLES went out.
    REQUIRE(wait_until(
        [&]
        {
            const auto sent = link.samples_sent();
            return !sent.empty() && sent.back() == ticks;
        }));

    link.hold(true);
    const std::vector<uint64_t> before = link.samples_sent();
    provider1->key_down(KEY_K);
    host->tick();
    provider0->key_up(KEY_W);
    host->tick();
    provider0->key_down(KEY_A);
    host->tick();
    std::this_thread::sleep_for(50ms);
    CHECK(link.samples_sent() == before);

    link.hold(false);
    REQUIRE(robot.wait_for_keys(0, { KEY_A }));
    REQUIRE(robot.wait_for_keys(1, { KEY_K }));
    std::vector<uint64_t> expected = before;
    expected.push_back(ticks + 3);
    CHECK(link.samples_sent() == expected);
    CHECK(robot.stream->dropped_messages() == 0);
    host->close();
}

TEST_CASE("RemoteSessionClient: connect waits past the peer timeout for a server that takes the connection up late",
          "[remote][session][network]")
{
    const bool websocket = GENERATE(false, true);
    Robot robot;
    Server server(websocket, serve_until_stopped(robot), 800ms);
    core::LinkOptions options;
    options.heartbeat_period = 50ms;
    options.peer_timeout = 200ms;
    const auto start = std::chrono::steady_clock::now();
    robot.connect(server.endpoint(), options);
    CHECK(std::chrono::steady_clock::now() - start >= 800ms);
    CHECK(robot.client->hello_ack() == kHelloAck);
    REQUIRE(robot.client->wait_ready(kWait) == core::RemoteReadyState::Ready);
    REQUIRE(robot.wait_for_keys(0, { KEY_W }));
    // The server's heartbeats keep the link up from its first message on.
    std::this_thread::sleep_for(400ms);
    CHECK(robot.client->alive());
    server.stop();
    CHECK(server.error().empty());
}

TEST_CASE("RemoteSessionClient: start returns before HELLO_ACK, which wait_hello_ack waits for",
          "[remote][session][network]")
{
    const bool websocket = GENERATE(false, true);
    Robot robot;
    Server server(websocket, serve_until_stopped(robot), 300ms);
    const auto start = std::chrono::steady_clock::now();
    robot.client = core::RemoteSessionClient::start(server.endpoint(), kHello, robot.stream, kWait);
    CHECK(std::chrono::steady_clock::now() - start < 300ms);
    CHECK_FALSE(robot.client->wait_hello_ack(20ms));
    CHECK(robot.client->hello_ack().empty());
    REQUIRE(robot.client->wait_hello_ack(kWait));
    CHECK(robot.client->hello_ack() == kHelloAck);
    CHECK(robot.client->wait_hello_ack(0ms));
    REQUIRE(robot.client->wait_ready(kWait) == core::RemoteReadyState::Ready);
    REQUIRE(robot.wait_for_keys(0, { KEY_W }));
    server.stop();
    CHECK(server.error().empty());
}

TEST_CASE("RemoteSessionClient: wait_ready alone completes what start began", "[remote][session][network]")
{
    const bool websocket = GENERATE(false, true);
    Robot robot;
    Server server(websocket, serve_until_stopped(robot));
    robot.client = core::RemoteSessionClient::start(server.endpoint(), kHello, robot.stream, kWait);
    if (websocket)
    {
        // Until a wait completes the upgrade, no HELLO goes out and nothing arrives.
        CHECK_THROWS_WITH(robot.client->throw_if_failed(), StartsWith("The WebSocket upgrade is not complete yet"));
    }
    REQUIRE(robot.client->wait_ready(kWait) == core::RemoteReadyState::Ready);
    CHECK(robot.client->hello_ack() == kHelloAck);
    CHECK_NOTHROW(robot.client->throw_if_failed());
    REQUIRE(robot.wait_for_keys(0, { KEY_W }));
    server.stop();
    CHECK(server.error().empty());
}

TEST_CASE("RemoteSessionClient: start reports a connection nothing accepts; wait_hello_ack a refused upgrade",
          "[remote][session][network]")
{
    Robot robot;
    SECTION("nothing accepts")
    {
        uint16_t port = 0;
        {
            test_support::Listener listener(core::Endpoint{ "127.0.0.1", 0 });
            port = listener.port();
        }
        CHECK_THROWS_WITH(
            core::RemoteSessionClient::start("127.0.0.1:" + std::to_string(port), kHello, robot.stream, kWait),
            StartsWith("cannot connect to 127.0.0.1:" + std::to_string(port)));
    }
    SECTION("the WebSocket upgrade is refused")
    {
        test_support::Listener listener(core::Endpoint{ "127.0.0.1", 0 });
        std::jthread refuser(
            [&]
            {
                if (const std::optional<test_support::Accepted> accepted = listener.accept(kWait))
                {
                    test_support::RawSocket socket(std::move(accepted->socket));
                    const std::string answer = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n";
                    socket.send_all(reinterpret_cast<const uint8_t*>(answer.data()), answer.size());
                    uint8_t byte = 0;
                    while (socket.recv_all(&byte, 1, kWait) == core::RecvResult::Ok)
                    {
                    }
                }
            });
        const std::string endpoint = tcp_endpoint(listener, true) + "/teleop";
        const auto client = core::RemoteSessionClient::start(endpoint, kHello, robot.stream, kWait);
        CHECK_THROWS_MATCHES(client->wait_hello_ack(kWait), std::runtime_error,
                             Message("WebSocket upgrade to 127.0.0.1:" + std::to_string(listener.port()) +
                                     "/teleop refused: HTTP/1.1 404 Not Found"));
        client->close();
    }
}

namespace
{

// Only the wait_hello_ack worker arms a signal. The upgrade holds upgrade_mutex_ at poll(), and the TCP
// path holds the state mutex until the condition wait releases it.
enum class ClientWait
{
    Upgrade,
    HelloAck,
};
thread_local std::optional<std::promise<ClientWait>> g_wait_started;

void signal_wait(ClientWait wait)
{
    if (g_wait_started)
    {
        g_wait_started->set_value(wait);
        g_wait_started.reset();
    }
}

std::future<bool> start_ack_wait(core::RemoteSessionClient& client, std::chrono::milliseconds timeout, ClientWait expected)
{
    std::promise<ClientWait> signal;
    auto started = signal.get_future();
    auto ack = std::async(std::launch::async,
                          [&client, timeout, signal = std::move(signal)]() mutable
                          {
                              g_wait_started.emplace(std::move(signal));
                              return client.wait_hello_ack(timeout);
                          });
    if (started.wait_for(kWait) != std::future_status::ready || started.get() != expected)
    {
        client.close();
        FAIL("wait_hello_ack did not reach the expected wait");
    }
    REQUIRE(ack.wait_for(0ms) == std::future_status::timeout);
    return ack;
}

} // namespace

extern "C" int __real_poll(pollfd*, nfds_t, int);
extern "C" int __wrap_poll(pollfd* fds, nfds_t count, int timeout)
{
    if (count == 1 && (fds[0].events & POLLIN))
    {
        signal_wait(ClientWait::Upgrade);
    }
    return __real_poll(fds, count, timeout);
}

extern "C" int __real_pthread_cond_clockwait(pthread_cond_t*, pthread_mutex_t*, clockid_t, const timespec*);
extern "C" int __wrap_pthread_cond_clockwait(pthread_cond_t* cv, pthread_mutex_t* mutex, clockid_t clock, const timespec* end)
{
    signal_wait(ClientWait::HelloAck);
    return __real_pthread_cond_clockwait(cv, mutex, clock, end);
}

extern "C" int __real_pthread_cond_timedwait(pthread_cond_t*, pthread_mutex_t*, const timespec*);
extern "C" int __wrap_pthread_cond_timedwait(pthread_cond_t* cv, pthread_mutex_t* mutex, const timespec* end)
{
    signal_wait(ClientWait::HelloAck);
    return __real_pthread_cond_timedwait(cv, mutex, end);
}

TEST_CASE("RemoteSessionClient: concurrent waits keep their own WebSocket upgrade deadlines", "[remote][session][network]")
{
    // Leave the upgrade unanswered. The last case acquires the lock partway through its own wait.
    const auto timeout = GENERATE(0ms, 100ms, 800ms);
    test_support::Listener listener(core::Endpoint{ "127.0.0.1", 0 });
    Robot robot;
    const auto client = core::RemoteSessionClient::start(tcp_endpoint(listener, true), kHello, robot.stream, kWait);
    auto ack = start_ack_wait(*client, 500ms, ClientWait::Upgrade);

    const auto start = std::chrono::steady_clock::now();
    CHECK(client->wait_ready(timeout) == core::RemoteReadyState::Pending);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    CHECK(elapsed >= timeout);
    CHECK(elapsed < timeout + 250ms);
    CHECK_FALSE(ack.get());
}

TEST_CASE("RemoteSessionClient: a readiness poll leaves another thread's WebSocket upgrade in progress",
          "[remote][session][network]")
{
    test_support::Listener listener(core::Endpoint{ "127.0.0.1", 0 });
    Robot robot;
    const auto client = core::RemoteSessionClient::start(tcp_endpoint(listener, true), kHello, robot.stream, kWait);
    auto ack = start_ack_wait(*client, kWait, ClientWait::Upgrade);
    CHECK(client->wait_ready(0ms) == core::RemoteReadyState::Pending);
    REQUIRE(ack.wait_for(0ms) == std::future_status::timeout);

    // Answer only after the poll has returned. The original waiter must still be able to send HELLO.
    auto accepted = listener.accept(kWait);
    REQUIRE(accepted);
    const auto host = core::RemoteSessionHost::adopt(std::move(accepted->socket), true);
    REQUIRE(host->wait_hello(kWait) == kHello);
    host->send_hello_ack(kHelloAck);
    host->send_ready(kReady);
    REQUIRE(ack.get());
    CHECK(client->wait_ready(kWait) == core::RemoteReadyState::Ready);
}

TEST_CASE("RemoteSessionClient: close ends a wait for HELLO_ACK on another thread", "[remote][session][network]")
{
    const bool websocket = GENERATE(false, true);
    // Never accepted: the connection stays in the listen backlog, so no upgrade or HELLO_ACK comes.
    test_support::Listener listener(core::Endpoint{ "127.0.0.1", 0 });
    Robot robot;
    const auto client = core::RemoteSessionClient::start(tcp_endpoint(listener, websocket), kHello, robot.stream, kWait);
    auto ack = start_ack_wait(*client, -1ms, websocket ? ClientWait::Upgrade : ClientWait::HelloAck);
    const auto start = std::chrono::steady_clock::now();
    client->close();
    CHECK_THROWS_WITH(ack.get(), "Remote session ended before HELLO_ACK: closed");
    CHECK(std::chrono::steady_clock::now() - start < 1s);
}

namespace
{

//! Runs `wait`, which must throw: whether it threw a PeerClosedError, and its text.
std::pair<bool, std::string> failure_of(const std::function<void()>& wait)
{
    try
    {
        wait();
    }
    catch (const core::PeerClosedError& e)
    {
        return { true, e.what() };
    }
    catch (const std::runtime_error& e)
    {
        return { false, e.what() };
    }
    FAIL("no exception");
    return {};
}

//! Accepts one robot, reads its HELLO (over ws://, after the upgrade), sends the first 4 bytes of a message and
//! ends the connection: with a reset, or with end of stream once the robot closed its end.
void send_part_of_a_message(test_support::Listener& listener, bool websocket, bool reset)
{
    const std::optional<test_support::Accepted> accepted = listener.accept(kWait);
    if (!accepted)
    {
        return;
    }
    test_support::RawSocket server_end(std::move(accepted->socket));
    test_support::RawSocket raw = server_end.duplicate();
    std::unique_ptr<core::ITransport> transport = core::adopt_transport(std::move(server_end), websocket);
    std::vector<uint8_t> hello;
    if (transport->receive(hello, kWait) != core::ReceiveResult::Ok)
    {
        return;
    }
    // A WebSocket frame head announcing 24 unmasked bytes, then 2 of them; or 4 bytes of a link message header.
    std::vector<uint8_t> part{ 0x82, 24, 0, 0 };
    if (!websocket)
    {
        const std::vector<uint8_t> heartbeat =
            core::encode_link_message(static_cast<uint8_t>(core::LinkMessageType::Heartbeat), {});
        part.assign(heartbeat.begin(), heartbeat.begin() + 4);
    }
    raw.send_all(part.data(), part.size());
    if (reset)
    {
        const linger abort{ 1, 0 };
        ::setsockopt(raw.fd(), SOL_SOCKET, SO_LINGER, &abort, sizeof(abort));
        transport.reset();
        return;
    }
    raw.shutdown_write();
    uint8_t byte = 0;
    while (raw.recv_all(&byte, 1, kWait) == core::RecvResult::Ok)
    {
    }
}

} // namespace

TEST_CASE("RemoteSessionClient: a server that closes before sending anything is a PeerClosedError",
          "[remote][session][network]")
{
    const bool websocket = GENERATE(false, true);
    Robot robot;
    test_support::Listener listener(core::Endpoint{ "127.0.0.1", 0 });
    const std::string expected = websocket ? "WebSocket upgrade to 127.0.0.1:" + std::to_string(listener.port()) +
                                                 "/: connection closed before the answer" :
                                             "Remote session ended before HELLO_ACK: receive failed: connection closed";
    std::unique_ptr<core::RemoteSessionClient> client;
    SECTION("closed once accepted")
    {
        std::jthread closer(
            [&]
            {
                if (const std::optional<test_support::Accepted> accepted = listener.accept(kWait))
                {
                    // After the robot's first byte, so its HELLO or upgrade request went out before the close.
                    test_support::RawSocket socket(std::move(accepted->socket));
                    uint8_t byte = 0;
                    socket.recv_all(&byte, 1, kWait);
                }
            });
        client = core::RemoteSessionClient::start(tcp_endpoint(listener, websocket), kHello, robot.stream, kWait);
    }
    SECTION("reset in the listen backlog")
    {
        client = core::RemoteSessionClient::start(tcp_endpoint(listener, websocket), kHello, robot.stream, kWait);
        std::this_thread::sleep_for(100ms);
        listener.close();
    }
    const auto [peer_closed, text] = failure_of([&] { client->wait_hello_ack(kWait); });
    CHECK(peer_closed);
    CHECK(text == expected);
}

TEST_CASE("RemoteSessionClient: a server that sent anything before closing is no PeerClosedError",
          "[remote][session][network]")
{
    const bool websocket = GENERATE(false, true);
    Robot robot;
    std::pair<bool, std::string> failure;
    std::string expected;
    SECTION("a refusal")
    {
        expected = "busy: another robot app is connected to this Teleop Session Server";
        test_support::Listener listener(core::Endpoint{ "127.0.0.1", 0 });
        std::jthread rejecter(
            [&]
            {
                if (const std::optional<test_support::Accepted> accepted = listener.accept(kWait))
                {
                    core::reject_remote_connection(std::move(accepted->socket), websocket, expected);
                }
            });
        const auto client =
            core::RemoteSessionClient::start(tcp_endpoint(listener, websocket), kHello, robot.stream, kWait);
        failure = failure_of([&] { client->wait_hello_ack(kWait); });
    }
    SECTION("part of a message, then end of stream")
    {
        expected = "Remote session ended before HELLO_ACK: receive failed: incomplete message";
        test_support::Listener listener(core::Endpoint{ "127.0.0.1", 0 });
        std::jthread server([&] { send_part_of_a_message(listener, websocket, false); });
        const auto client =
            core::RemoteSessionClient::start(tcp_endpoint(listener, websocket), kHello, robot.stream, kWait);
        failure = failure_of([&] { client->wait_hello_ack(kWait); });
    }
    SECTION("part of a message, then a reset")
    {
        expected = "Remote session ended before HELLO_ACK: receive failed: incomplete message";
        test_support::Listener listener(core::Endpoint{ "127.0.0.1", 0 });
        std::jthread server([&] { send_part_of_a_message(listener, websocket, true); });
        const auto client =
            core::RemoteSessionClient::start(tcp_endpoint(listener, websocket), kHello, robot.stream, kWait);
        failure = failure_of([&] { client->wait_hello_ack(kWait); });
    }
    SECTION("a STATUS before HELLO_ACK")
    {
        expected = "Remote session ended before HELLO_ACK: receive failed: connection closed";
        Server server(websocket,
                      [](core::RemoteSessionHost& host, const std::atomic<bool>&)
                      {
                          host.wait_hello(kWait);
                          host.send_status(kWaiting);
                      });
        const auto client = core::RemoteSessionClient::start(server.endpoint(), kHello, robot.stream, kWait);
        failure = failure_of([&] { client->wait_hello_ack(kWait); });
        server.stop();
    }
    SECTION("the link lost after HELLO_ACK")
    {
        expected = "Remote session lost: receive failed: connection closed";
        Server server(websocket,
                      [](core::RemoteSessionHost& host, const std::atomic<bool>& stop)
                      {
                          host.wait_hello(kWait);
                          host.send_hello_ack(kHelloAck);
                          wait_until([&] { return stop.load(); });
                      });
        robot.connect(server.endpoint());
        server.stop();
        failure = failure_of([&] { robot.client->wait_ready(kWait); });
    }
    CHECK_FALSE(failure.first);
    CHECK(failure.second == expected);
}

TEST_CASE("RemoteSessionClient: tcp:// on a WebSocket port is malformed data, no PeerClosedError",
          "[remote][session][network]")
{
    Robot robot;
    test_support::Listener listener(core::Endpoint{ "127.0.0.1", 0 });
    std::jthread server(
        [&]
        {
            if (const std::optional<test_support::Accepted> accepted = listener.accept(kWait))
            {
                // Answers the robot's binary HELLO with 400 Bad Request.
                core::adopt_transport(std::move(accepted->socket), true)->wait_ready(kWait);
            }
        });
    const auto client = core::RemoteSessionClient::start(tcp_endpoint(listener), kHello, robot.stream, kWait);
    const auto [peer_closed, text] = failure_of([&] { client->wait_hello_ack(kWait); });
    CHECK_FALSE(peer_closed);
    CHECK(text == "Remote session ended before HELLO_ACK: receive failed: malformed data");
}

namespace
{

//! A RemoteSessionHost and the client of `stream` on the two ends of a socket pair, after HELLO and HELLO_ACK. The
//! host's transport records the SAMPLES it sends. The test thread runs both ends.
struct HostOnSocketPair
{
    explicit HostOnSocketPair(const std::shared_ptr<core::TrackerSampleStreamReader>& stream)
    {
        int fds[2];
        REQUIRE(socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, fds) == 0);
        auto holdable =
            std::make_unique<HoldableTransport>(std::make_unique<core::TcpTransport>(core::TcpSocket(fds[1])));
        link = holdable.get();
        host = core::RemoteSessionHost::adopt(std::move(holdable));
        std::jthread handshake(
            [this]
            {
                try
                {
                    if (host->wait_hello(kWait))
                    {
                        host->send_hello_ack(kHelloAck);
                    }
                }
                catch (const std::exception&)
                {
                }
            });
        client = core::RemoteSessionClient::connect(
            std::make_unique<core::TcpTransport>(core::TcpSocket(fds[0])), kHello, stream, kWait);
    }

    //! Waits until the newest SAMPLES sent is the one of tick `tick_seq`.
    bool sent_up_to(uint64_t tick_seq) const
    {
        return wait_until(
            [&]
            {
                const auto sent = link->samples_sent();
                return !sent.empty() && sent.back() == tick_seq;
            });
    }

    HoldableTransport* link = nullptr;
    std::unique_ptr<core::RemoteSessionHost> host;
    std::unique_ptr<core::RemoteSessionClient> client;
};

} // namespace

TEST_CASE("RemoteSessionHost: stop_session ends the trackers, keeps the link, and start_session streams again",
          "[remote][session][network]")
{
    Robot robot(1, 5'000'000'000);
    HostOnSocketPair pair(robot.stream);
    core::RemoteSessionHost& host = *pair.host;
    auto keyboard = std::make_shared<core::KeyboardTracker>();
    const auto provider = keyboard->create_provider();
    provider->key_down(KEY_W);
    const auto start = [&] {
        host.start_session({ keyboard }, { { keyboard.get(), "0" } }, placeholder_handles(), {}, robot.topics());
    };
    uint64_t ticks = 0;
    // Ticks until the robot reads `keys` from fresh samples.
    const auto robot_reads = [&](const std::vector<uint16_t>& keys)
    {
        return wait_until(
            [&]
            {
                host.tick();
                ++ticks;
                robot.session->update();
                return robot.session->is_fresh() && held_keys(*robot.keyboards[0], *robot.session) == keys;
            });
    };

    start();
    REQUIRE(robot_reads({ KEY_W }));
    provider->key_up(KEY_W);
    REQUIRE(robot_reads({}));
    provider->key_down(KEY_W);
    REQUIRE(robot_reads({ KEY_W }));
    REQUIRE(pair.sent_up_to(ticks));
    const std::vector<uint64_t> sent = pair.link->samples_sent();

    host.stop_session();
    CHECK_THROWS_AS(host.tick(), std::logic_error);
    // A stopped keyboard reports no data while the final tick is still fresh.
    ++ticks;
    REQUIRE(pair.sent_up_to(ticks));
    REQUIRE(wait_until(
        [&]
        {
            robot.session->update();
            return robot.session->is_fresh() && !held_keys(*robot.keyboards[0], *robot.session);
        }));
    CHECK(pair.link->samples_sent().size() == sent.size() + 1);
    CHECK(host.alive());
    CHECK(pair.client->alive());
    CHECK_NOTHROW(pair.client->throw_if_failed());

    provider->key_up(KEY_W);
    provider->key_down(KEY_A);
    start();
    // The tick numbering goes on where it stopped.
    host.tick();
    ++ticks;
    REQUIRE(pair.sent_up_to(ticks));
    CHECK(pair.link->samples_sent().size() == sent.size() + 2);
    REQUIRE(robot_reads({ KEY_A }));
    CHECK(robot.stream->dropped_messages() == 0);
    CHECK(pair.client->alive());
}

TEST_CASE("RemoteSessionHost: stop_session does nothing without a session, twice, and after a failed start",
          "[remote][session][network]")
{
    Robot robot;
    HostOnSocketPair pair(robot.stream);
    core::RemoteSessionHost& host = *pair.host;
    auto keyboard = std::make_shared<core::KeyboardTracker>();
    const auto provider = keyboard->create_provider();
    provider->key_down(KEY_W);
    const auto start = [&] {
        host.start_session({ keyboard }, { { keyboard.get(), "0" } }, placeholder_handles(), {}, robot.topics());
    };
    uint64_t ticks = 0;
    const auto robot_reads_w = [&]
    {
        return wait_until(
            [&]
            {
                host.tick();
                ++ticks;
                robot.session->update();
                return robot.session->is_fresh() &&
                       held_keys(*robot.keyboards[0], *robot.session) == std::vector<uint16_t>{ KEY_W };
            });
    };

    std::vector<uint64_t> sent;
    SECTION("without a session")
    {
        host.stop_session();
        host.stop_session();
    }
    SECTION("twice")
    {
        start();
        REQUIRE(robot_reads_w());
        REQUIRE(pair.sent_up_to(ticks));
        sent = pair.link->samples_sent();
        host.stop_session();
        sent.push_back(++ticks);
        REQUIRE(pair.sent_up_to(ticks));
        host.stop_session();
    }
    SECTION("after a failed start")
    {
        // The null tracker is refused after the session opened its recording.
        const std::vector<std::shared_ptr<core::ITracker>> trackers{ keyboard, nullptr };
        CHECK_THROWS_AS(
            host.start_session(trackers, { { keyboard.get(), "0" } }, placeholder_handles(), {}, robot.topics()),
            std::invalid_argument);
        CHECK_THROWS_AS(host.tick(), std::logic_error);
        host.stop_session();
        host.stop_session();
    }
    CHECK(pair.link->samples_sent() == sent);
    CHECK(host.alive());
    CHECK(pair.client->alive());

    start();
    REQUIRE(robot_reads_w());
    // Only the stop of a running session took a tick number.
    CHECK(pair.sent_up_to(ticks));
    CHECK(robot.stream->dropped_messages() == 0);
}

TEST_CASE("RemoteSessionHost: pending keyboard samples end before a new channel map", "[remote][session][network]")
{
    Robot robot(2, 5'000'000'000);
    HostOnSocketPair pair(robot.stream);
    auto keyboard = std::make_shared<core::KeyboardTracker>();
    const auto provider = keyboard->create_provider();
    provider->key_down(KEY_W);
    pair.host->start_session({ keyboard }, { { keyboard.get(), "0" } }, placeholder_handles(), {}, robot.topics());
    pair.host->tick();
    REQUIRE(robot.wait_for_keys(0, { KEY_W }));

    pair.link->hold(true);
    SECTION("a held key when the session stops")
    {
        pair.host->tick();
    }
    SECTION("the provider already went away but its last update is still queued")
    {
        provider->close();
        pair.host->tick(); // releases
        pair.host->tick(); // no provider
    }
    pair.host->stop_session();

    // Both writers allocate the first channel ID, but the new one names a different keyboard.
    auto next = std::make_shared<core::KeyboardTracker>();
    const auto next_provider = next->create_provider();
    next_provider->key_down(KEY_K);
    pair.host->start_session({ next }, { { next.get(), "1" } }, placeholder_handles(), {}, robot.topics());
    pair.host->tick();
    pair.link->hold(false);

    REQUIRE(robot.wait_for_keys(1, { KEY_K }));
    CHECK(robot.session->is_fresh());
    CHECK_FALSE(held_keys(*robot.keyboards[0], *robot.session));
    CHECK(pair.link->samples_sent() == std::vector<uint64_t>{ 1, 3, 4 });
    CHECK(robot.stream->dropped_messages() == 0);
}

TEST_CASE("RemoteSessionHost: robot state continues across a tracker restart", "[remote][session][robot_state]")
{
    Robot robot;
    HostOnSocketPair pair(robot.stream);
    auto store = std::make_shared<core::RobotStateStore>();
    pair.host->attach_robot_state(store);
    core::RobotSeriesDeclaration arm;
    arm.name = "arm";
    arm.shape = "test";
    arm.message_encoding = "json";
    pair.client->set_robot_state({ arm });
    pair.client->start_robot_state();
    const auto publish = [&](uint8_t value)
    {
        const std::vector<uint8_t> reading{ value };
        REQUIRE(pair.client->publish_robot_record("arm", reading, core::os_monotonic_now_ns()));
        REQUIRE(wait_until(
            [&]
            {
                const auto received = store->latest("arm", core::os_monotonic_now_ns()).data;
                return received && *received == reading;
            }));
    };

    auto keyboard = std::make_shared<core::KeyboardTracker>();
    const auto provider = keyboard->create_provider();
    const auto start = [&]
    {
        pair.host->start_session({ keyboard }, { { keyboard.get(), "0" } }, placeholder_handles(), {}, robot.topics());
        pair.host->tick();
    };
    provider->key_down(KEY_W);
    start();
    REQUIRE(robot.wait_for_keys(0, { KEY_W }));
    publish('1');
    pair.host->stop_session();
    publish('2');
    provider->key_up(KEY_W);
    start();
    REQUIRE(robot.wait_for_keys(0, {}));
    publish('3');
    CHECK(store->session_count() == 1);
    CHECK(store->dropped_records() == 0);
}

#if defined(XR_USE_TIMESPEC)

namespace
{

using test_support::FakeTensorRuntime;

//! A plugin-fed tracker type: the server reads its collection through the fake tensor runtime, the robot the
//! same tracker type through a RemoteSession.
struct PluginTrackerCase
{
    std::string collection;
    //! The name the publisher gives its tensor: the one the server tracker expects.
    std::string tensor_identifier;
    uint32_t sample_size;
    std::vector<uint8_t> payload;
    std::shared_ptr<core::ITracker> server_tracker;
    core::VendorConfig vendors;
    std::unique_ptr<core::ITracker> robot_tracker;
    std::function<bool(const core::ITracker&, const core::ITrackerSession&)> has_data;
};

PluginTrackerCase pedal_case()
{
    PluginTrackerCase c;
    c.collection = "pedals";
    c.tensor_identifier = "generic_3axis_pedal";
    auto tracker = std::make_shared<core::Generic3AxisPedalTracker>(c.collection);
    c.sample_size = static_cast<uint32_t>(tracker->max_flatbuffer_size());
    core::Generic3AxisPedalOutputT native;
    native.left_pedal = 0.5f;
    const auto packed = core::pack<core::Generic3AxisPedalOutput>(native);
    c.payload.assign(packed.buffer().begin(), packed.buffer().end());
    c.server_tracker = tracker;
    c.robot_tracker = std::make_unique<core::Generic3AxisPedalTracker>(c.collection);
    c.has_data = [](const core::ITracker& t, const core::ITrackerSession& s)
    { return static_cast<bool>(static_cast<const core::Generic3AxisPedalTracker&>(t).get_data(s)); };
    return c;
}

PluginTrackerCase noitom_case()
{
    PluginTrackerCase c;
    c.collection = "noitom_mocap";
    c.tensor_identifier = "full_body";
    c.sample_size = 4096;
    core::FullBodyPoseT native;
    native.joints = std::make_unique<core::BodyJoints>();
    native.all_joint_poses_tracked = true;
    const auto packed = core::pack<core::FullBodyPose>(native);
    c.payload.assign(packed.buffer().begin(), packed.buffer().end());
    c.server_tracker = std::make_shared<core::FullBodyTracker>();
    c.vendors.tracker_vendors.push_back({ c.server_tracker.get(), core::TrackerVendor{ "body.noitom", {} } });
    c.robot_tracker = std::make_unique<core::FullBodyTracker>();
    c.has_data = [](const core::ITracker& t, const core::ITrackerSession& s)
    { return static_cast<bool>(static_cast<const core::FullBodyTracker&>(t).get_body_pose(s)); };
    return c;
}

//! What the plugin does next. The server thread applies each step before its next tick, so only that thread
//! touches the fake runtime.
enum PluginStep
{
    kPublish = 1,
    kGoQuiet,
    kVanish,
    kReturn,
};

} // namespace

TEST_CASE("RemoteSessionHost: a plugin tracker reads no data once its device goes away, as in a local session",
          "[remote][session][network]")
{
    PluginTrackerCase c = GENERATE(0, 1) == 0 ? pedal_case() : noitom_case();
    CAPTURE(c.collection);

    auto stream = std::make_shared<core::TrackerSampleStreamReader>();
    auto session = core::RemoteSession::run({ stream, { { c.robot_tracker.get(), "0" } } });
    const std::vector<std::string> topics = stream->subscribed_topics();
    std::atomic<int> requested{ 0 };
    std::atomic<int> ticks{ 0 };

    Server server(false,
                  [&](core::RemoteSessionHost& host, const std::atomic<bool>& stop)
                  {
                      FakeTensorRuntime runtime;
                      // The session's trackers call into the runtime until the host is closed.
                      struct CloseHostFirst
                      {
                          core::RemoteSessionHost& host;
                          ~CloseHostFirst()
                          {
                              host.close();
                          }
                      } close_host_first{ host };

                      if (host.wait_hello(kWait) != kHello)
                      {
                          throw std::runtime_error("no HELLO");
                      }
                      host.send_hello_ack(kHelloAck);
                      host.start_session({ c.server_tracker }, { { c.server_tracker.get(), "0" } }, runtime.handles(),
                                         c.vendors, topics);
                      host.send_ready(kReady);
                      for (int applied = 0; !stop && host.alive();)
                      {
                          for (; applied < requested; ++applied)
                          {
                              const int step = applied + 1;
                              if (step == kPublish || step == kReturn)
                              {
                                  runtime.create(c.collection, c.sample_size, c.tensor_identifier);
                                  runtime.push(c.collection, c.payload, core::os_monotonic_now_ns());
                              }
                              else if (step == kVanish)
                              {
                                  runtime.destroy(c.collection);
                              }
                          }
                          host.tick();
                          ++ticks;
                          std::this_thread::sleep_for(5ms);
                      }
                  });

    const auto client = core::RemoteSessionClient::connect(server.endpoint(), kHello, stream, kWait);
    REQUIRE(client->wait_ready(kWait) == core::RemoteReadyState::Ready);
    // Fresh as well, so that no data cannot come from a stale stream instead.
    const auto reads = [&](bool data)
    {
        return wait_until(
            [&]
            {
                session->update();
                return session->is_fresh() && c.has_data(*c.robot_tracker, *session) == data;
            });
    };

    CHECK(reads(false));
    requested = kPublish;
    REQUIRE(reads(true));

    // A plugin that publishes nothing new keeps its last sample.
    requested = kGoQuiet;
    const int quiet_from = ticks;
    REQUIRE(wait_until([&] { return ticks >= quiet_from + 10; }));
    CHECK(reads(true));

    requested = kVanish;
    CHECK(reads(false));

    requested = kReturn;
    CHECK(reads(true));

    server.stop();
    CHECK(server.error().empty());
}

TEST_CASE("RemoteSessionHost: stop_session reports a plugin tracker without data before it ends the session",
          "[remote][session][network]")
{
    PluginTrackerCase c = GENERATE(0, 1) == 0 ? pedal_case() : noitom_case();
    CAPTURE(c.collection);

    // Declared first: the host's trackers call into the runtime until their session ends.
    FakeTensorRuntime runtime;
    auto stream = std::make_shared<core::TrackerSampleStreamReader>();
    // A generous tick age limit: the robot reads the last SAMPLES of the stopped session however late it looks.
    auto session = core::RemoteSession::run({ stream, { { c.robot_tracker.get(), "0" } }, 5'000'000'000 });
    const std::vector<std::string> topics = stream->subscribed_topics();
    HostOnSocketPair pair(stream);
    core::RemoteSessionHost& host = *pair.host;
    const std::vector<std::pair<const core::ITracker*, std::string>> names{ { c.server_tracker.get(), "0" } };
    const auto start = [&] { host.start_session({ c.server_tracker }, names, runtime.handles(), c.vendors, topics); };
    uint64_t ticks = 0;
    // Updates the robot's session: whether it reads fresh samples in which the tracker has, or has no, data.
    const auto robot_reads = [&](bool data)
    {
        session->update();
        return session->is_fresh() && c.has_data(*c.robot_tracker, *session) == data;
    };
    // The same, with a tick before every update.
    const auto ticks_until_robot_reads = [&](bool data)
    {
        return wait_until(
            [&]
            {
                host.tick();
                ++ticks;
                return robot_reads(data);
            });
    };

    start();
    CHECK(ticks_until_robot_reads(false));
    runtime.create(c.collection, c.sample_size, c.tensor_identifier);
    runtime.push(c.collection, c.payload, core::os_monotonic_now_ns());
    REQUIRE(ticks_until_robot_reads(true));
    REQUIRE(pair.sent_up_to(ticks));
    const size_t sent = pair.link->samples_sent().size();

    // One last SAMPLES, numbered as the next tick, carries the record without data. Nothing ticks, so only that
    // SAMPLES can change what the robot reads.
    host.stop_session();
    ++ticks;
    REQUIRE(pair.sent_up_to(ticks));
    CHECK(pair.link->samples_sent().size() == sent + 1);
    REQUIRE(wait_until([&] { return robot_reads(false); }));
    CHECK_THROWS_AS(host.tick(), std::logic_error);

    // The plugin went away meanwhile, so the new session records nothing for the tracker.
    runtime.destroy(c.collection);
    const std::optional<int64_t> last_tick_time_ns = stream->newest_tick_time_ns();
    start();
    host.tick();
    ++ticks;
    REQUIRE(pair.sent_up_to(ticks));
    REQUIRE(wait_until([&] { return stream->newest_tick_time_ns() != last_tick_time_ns; }));
    CHECK(robot_reads(false));

    runtime.create(c.collection, c.sample_size, c.tensor_identifier);
    runtime.push(c.collection, c.payload, core::os_monotonic_now_ns());
    CHECK(ticks_until_robot_reads(true));
    CHECK(stream->dropped_messages() == 0);
    CHECK(pair.client->alive());
}

namespace
{

/*!
 * The OpenXR functions the head, hand, controller and PICO full-body trackers load, answered from memory, so their
 * live impls run without an OpenXR runtime. The headset, both hands, both controllers and the body are tracked, and
 * every trigger is held. XrTime is nanoseconds on the monotonic clock. One instance at a time.
 */
class FakeHeadsetRuntime
{
public:
    FakeHeadsetRuntime()
    {
        if (s_current != nullptr)
        {
            throw std::logic_error("FakeHeadsetRuntime: one instance at a time");
        }
        s_current = this;
    }

    ~FakeHeadsetRuntime()
    {
        s_current = nullptr;
    }

    FakeHeadsetRuntime(const FakeHeadsetRuntime&) = delete;
    FakeHeadsetRuntime& operator=(const FakeHeadsetRuntime&) = delete;

    core::OpenXRSessionHandles handles() const
    {
        core::OpenXRSessionHandles handles;
        handles.instance = reinterpret_cast<XrInstance>(1);
        handles.session = reinterpret_cast<XrSession>(1);
        handles.space = reinterpret_cast<XrSpace>(1);
        handles.xrGetInstanceProcAddr = &get_instance_proc_addr;
        handles.session_running = m_session_running;
        return handles;
    }

    //! False is the OpenXR session of a headset that sleeps: stopped, as OpenXRSession reports it to the trackers.
    void set_session_running(bool running)
    {
        m_session_running->store(running);
    }

    //! Whether the right hand and the right controller are tracked.
    void set_right_side_tracked(bool tracked)
    {
        m_right_side_tracked = tracked;
    }

private:
    static constexpr XrPath kLeftPath = 1;
    static constexpr XrPath kRightPath = 2;
    static constexpr XrPath kOtherPath = 3;
    static constexpr XrSpaceLocationFlags kTracked =
        XR_SPACE_LOCATION_POSITION_VALID_BIT | XR_SPACE_LOCATION_ORIENTATION_VALID_BIT |
        XR_SPACE_LOCATION_POSITION_TRACKED_BIT | XR_SPACE_LOCATION_ORIENTATION_TRACKED_BIT;

    template <typename Parent, typename Info, typename Handle>
    static XrResult XRAPI_CALL create(Parent, const Info*, Handle* handle)
    {
        *handle = reinterpret_cast<Handle>(1);
        return XR_SUCCESS;
    }

    template <typename Handle>
    static XrResult XRAPI_CALL destroy(Handle)
    {
        return XR_SUCCESS;
    }

    template <typename Handle>
    static void XRAPI_CALL destroy_context(Handle)
    {
    }

    template <typename Target, typename Info>
    static XrResult XRAPI_CALL accept(Target, const Info*)
    {
        return XR_SUCCESS;
    }

    static XrResult XRAPI_CALL get_system(XrInstance, const XrSystemGetInfo*, XrSystemId* system_id)
    {
        *system_id = 1;
        return XR_SUCCESS;
    }

    static XrResult XRAPI_CALL get_system_properties(XrInstance, XrSystemId, XrSystemProperties* properties)
    {
        for (auto* next = static_cast<XrBaseOutStructure*>(properties->next); next != nullptr; next = next->next)
        {
            if (next->type == XR_TYPE_SYSTEM_HAND_TRACKING_PROPERTIES_EXT)
            {
                reinterpret_cast<XrSystemHandTrackingPropertiesEXT*>(next)->supportsHandTracking = XR_TRUE;
            }
            else if (next->type == XR_TYPE_SYSTEM_BODY_TRACKING_PROPERTIES_BD)
            {
                reinterpret_cast<XrSystemBodyTrackingPropertiesBD*>(next)->supportsBodyTracking = XR_TRUE;
            }
        }
        return XR_SUCCESS;
    }

    static XrResult XRAPI_CALL locate_space(XrSpace, XrSpace, XrTime, XrSpaceLocation* location)
    {
        location->locationFlags = kTracked;
        location->pose = {};
        location->pose.orientation.w = 1;
        return XR_SUCCESS;
    }

    static XrResult XRAPI_CALL string_to_path(XrInstance, const char* text, XrPath* path)
    {
        const std::string_view name(text);
        *path = name == "/user/hand/left" ? kLeftPath : name == "/user/hand/right" ? kRightPath : kOtherPath;
        return XR_SUCCESS;
    }

    static XrResult XRAPI_CALL sync_actions(XrSession, const XrActionsSyncInfo2NV*, XrActionsSyncState2NV*)
    {
        return XR_SUCCESS;
    }

    static XrResult XRAPI_CALL pose_state(XrSession, const XrActionStateGetInfo* info, XrActionStatePose* state)
    {
        const bool left = info->subactionPath == kLeftPath;
        state->isActive = (left || s_current->m_right_side_tracked) ? XR_TRUE : XR_FALSE;
        return XR_SUCCESS;
    }

    //! A button or a thumbstick at rest.
    template <typename State>
    static XrResult XRAPI_CALL input_state(XrSession, const XrActionStateGetInfo*, State* state)
    {
        state->isActive = XR_TRUE;
        state->currentState = {};
        return XR_SUCCESS;
    }

    //! A trigger or a squeeze, held.
    static XrResult XRAPI_CALL float_state(XrSession, const XrActionStateGetInfo*, XrActionStateFloat* state)
    {
        state->isActive = XR_TRUE;
        state->currentState = 1.0f;
        return XR_SUCCESS;
    }

    //! The handle names the hand.
    static XrResult XRAPI_CALL create_hand_tracker(XrSession,
                                                   const XrHandTrackerCreateInfoEXT* info,
                                                   XrHandTrackerEXT* tracker)
    {
        *tracker = reinterpret_cast<XrHandTrackerEXT>(static_cast<uintptr_t>(info->hand));
        return XR_SUCCESS;
    }

    static XrResult XRAPI_CALL locate_hand_joints(XrHandTrackerEXT tracker,
                                                  const XrHandJointsLocateInfoEXT*,
                                                  XrHandJointLocationsEXT* locations)
    {
        const bool left = tracker == reinterpret_cast<XrHandTrackerEXT>(static_cast<uintptr_t>(XR_HAND_LEFT_EXT));
        locations->isActive = (left || s_current->m_right_side_tracked) ? XR_TRUE : XR_FALSE;
        for (uint32_t i = 0; locations->isActive && i < locations->jointCount; ++i)
        {
            locations->jointLocations[i] = {};
            locations->jointLocations[i].pose.orientation.w = 1;
            locations->jointLocations[i].locationFlags = kTracked;
        }
        return XR_SUCCESS;
    }

    static XrResult XRAPI_CALL locate_body_joints(XrBodyTrackerBD,
                                                  const XrBodyJointsLocateInfoBD*,
                                                  XrBodyJointLocationsBD* locations)
    {
        locations->allJointPosesTracked = XR_TRUE;
        for (uint32_t i = 0; i < locations->jointLocationCount; ++i)
        {
            locations->jointLocations[i] = {};
            locations->jointLocations[i].pose.orientation.w = 1;
            locations->jointLocations[i].locationFlags = kTracked;
        }
        return XR_SUCCESS;
    }

    static XrResult XRAPI_CALL timespec_to_time(XrInstance, const struct timespec* ts, XrTime* time)
    {
        *time = static_cast<XrTime>(ts->tv_sec) * 1000000000 + ts->tv_nsec;
        return XR_SUCCESS;
    }

    static XrResult XRAPI_CALL time_to_timespec(XrInstance, XrTime time, struct timespec* ts)
    {
        ts->tv_sec = static_cast<time_t>(time / 1000000000);
        ts->tv_nsec = static_cast<long>(time % 1000000000);
        return XR_SUCCESS;
    }

    template <typename Function>
    static PFN_xrVoidFunction untyped(Function* function)
    {
        return reinterpret_cast<PFN_xrVoidFunction>(function);
    }

    //! The XDev functions are absent, so the hand tracker uses the runtime's own hand trackers.
    static XrResult XRAPI_CALL get_instance_proc_addr(XrInstance, const char* name, PFN_xrVoidFunction* function)
    {
        static const std::map<std::string_view, PFN_xrVoidFunction> functions = {
            { "xrGetSystem", untyped(&get_system) },
            { "xrGetSystemProperties", untyped(&get_system_properties) },
            { "xrCreateReferenceSpace", untyped(&create<XrSession, XrReferenceSpaceCreateInfo, XrSpace>) },
            { "xrDestroySpace", untyped(&destroy<XrSpace>) },
            { "xrLocateSpace", untyped(&locate_space) },
            { "xrStringToPath", untyped(&string_to_path) },
            { "xrCreateActionSet", untyped(&create<XrInstance, XrActionSetCreateInfo, XrActionSet>) },
            { "xrDestroyActionSet", untyped(&destroy<XrActionSet>) },
            { "xrCreateAction", untyped(&create<XrActionSet, XrActionCreateInfo, XrAction>) },
            { "xrCreateActionSpace", untyped(&create<XrSession, XrActionSpaceCreateInfo, XrSpace>) },
            { "xrSuggestInteractionProfileBindings", untyped(&accept<XrInstance, XrInteractionProfileSuggestedBinding>) },
            { "xrAttachSessionActionSets", untyped(&accept<XrSession, XrSessionActionSetsAttachInfo>) },
            { "xrCreateInstanceActionContextNV",
              untyped(&create<XrInstance, XrInstanceActionContextCreateInfoNV, XrInstanceActionContextNV>) },
            { "xrDestroyInstanceActionContextNV", untyped(&destroy_context<XrInstanceActionContextNV>) },
            { "xrCreateSessionActionContextNV",
              untyped(&create<XrSession, XrSessionActionContextCreateInfoNV, XrSessionActionContextNV>) },
            { "xrDestroySessionActionContextNV", untyped(&destroy_context<XrSessionActionContextNV>) },
            { "xrSyncActions2NV", untyped(&sync_actions) },
            { "xrGetActionStatePose", untyped(&pose_state) },
            { "xrGetActionStateBoolean", untyped(&input_state<XrActionStateBoolean>) },
            { "xrGetActionStateFloat", untyped(&float_state) },
            { "xrGetActionStateVector2f", untyped(&input_state<XrActionStateVector2f>) },
            { "xrCreateHandTrackerEXT", untyped(&create_hand_tracker) },
            { "xrDestroyHandTrackerEXT", untyped(&destroy<XrHandTrackerEXT>) },
            { "xrLocateHandJointsEXT", untyped(&locate_hand_joints) },
            { "xrCreateBodyTrackerBD", untyped(&create<XrSession, XrBodyTrackerCreateInfoBD, XrBodyTrackerBD>) },
            { "xrDestroyBodyTrackerBD", untyped(&destroy<XrBodyTrackerBD>) },
            { "xrLocateBodyJointsBD", untyped(&locate_body_joints) },
            { "xrConvertTimespecTimeToTimeKHR", untyped(&timespec_to_time) },
            { "xrConvertTimeToTimespecTimeKHR", untyped(&time_to_timespec) },
        };
        const auto it = functions.find(name);
        *function = it != functions.end() ? it->second : nullptr;
        return it != functions.end() ? XR_SUCCESS : XR_ERROR_FUNCTION_UNSUPPORTED;
    }

    inline static FakeHeadsetRuntime* s_current = nullptr;

    std::shared_ptr<std::atomic_bool> m_session_running = std::make_shared<std::atomic_bool>(true);
    bool m_right_side_tracked = true;
};

//! Whether each output of a tracker has data: one output, or the left and the right side.
using Outputs = std::vector<bool>;

//! A tracker type that reads the headset through the OpenXR session: the server runs its live impl on the fake
//! headset runtime, the robot the same tracker type through a RemoteSession.
struct HeadsetTrackerCase
{
    std::string kind;
    std::shared_ptr<core::ITracker> server_tracker;
    std::unique_ptr<core::ITracker> robot_tracker;
    std::function<Outputs(const core::ITracker&, const core::ITrackerSession&)> outputs;
};

template <typename TrackerT, auto... Get>
HeadsetTrackerCase headset_case(std::string kind)
{
    HeadsetTrackerCase c;
    c.kind = std::move(kind);
    c.server_tracker = std::make_shared<TrackerT>();
    c.robot_tracker = std::make_unique<TrackerT>();
    c.outputs = [](const core::ITracker& t, const core::ITrackerSession& s)
    { return Outputs{ static_cast<bool>((static_cast<const TrackerT&>(t).*Get)(s))... }; };
    return c;
}

HeadsetTrackerCase headset_case(int index)
{
    using Hands = core::HandTracker;
    using Controllers = core::ControllerTracker;
    switch (index)
    {
    case 0:
        return headset_case<core::HeadTracker, &core::HeadTracker::get_head>("head");
    case 1:
        return headset_case<Hands, &Hands::get_left_hand, &Hands::get_right_hand>("hands");
    case 2:
        return headset_case<Controllers, &Controllers::get_left_controller, &Controllers::get_right_controller>(
            "controllers");
    default:
        // Without a vendor the full-body tracker reads the PICO headset.
        return headset_case<core::FullBodyTracker, &core::FullBodyTracker::get_body_pose>("PICO full body");
    }
}

//! A RemoteSessionHost that runs one headset tracker on the fake headset runtime, and the robot's RemoteSession of
//! the same tracker type, over a socket pair. The test thread runs both ends.
struct HeadsetLoopback
{
    // A generous tick age limit: the robot reads every SAMPLES however late it looks.
    static constexpr int64_t kMaxTickAgeNs = 5'000'000'000;

    explicit HeadsetLoopback(HeadsetTrackerCase tracker_case)
        : c(std::move(tracker_case)),
          session(core::RemoteSession::run({ stream, { { c.robot_tracker.get(), "0" } }, kMaxTickAgeNs })),
          pair(stream)
    {
    }

    void start()
    {
        pair.host->start_session({ c.server_tracker }, { { c.server_tracker.get(), "0" } }, runtime.handles(), {},
                                 stream->subscribed_topics());
    }

    //! What the robot reads at its next update; empty when the samples are stale.
    Outputs robot_reads()
    {
        session->update();
        return session->is_fresh() ? c.outputs(*c.robot_tracker, *session) : Outputs{};
    }

    //! Waits until the robot has taken a SAMPLES newer than the one of `last_tick_time_ns`.
    bool robot_took_samples_after(const std::optional<int64_t>& last_tick_time_ns) const
    {
        return wait_until([&] { return stream->newest_tick_time_ns() != last_tick_time_ns; });
    }

    //! One tick, then what the robot reads from its SAMPLES; empty when they did not reach the robot.
    Outputs robot_reads_after_one_tick()
    {
        const std::optional<int64_t> last_tick_time_ns = stream->newest_tick_time_ns();
        pair.host->tick();
        return robot_took_samples_after(last_tick_time_ns) ? robot_reads() : Outputs{};
    }

    // Declared first: the host's trackers call into the runtime until their session ends.
    FakeHeadsetRuntime runtime;
    HeadsetTrackerCase c;
    std::shared_ptr<core::TrackerSampleStreamReader> stream = std::make_shared<core::TrackerSampleStreamReader>();
    std::unique_ptr<core::RemoteSession> session;
    HostOnSocketPair pair;
};

PFN_xrGetInstanceProcAddr g_headset_functions = nullptr;
PFN_xrGetInstanceProcAddr g_tensor_functions = nullptr;

//! The functions of the fake headset runtime, then those of the fake tensor runtime, for a session that reads both.
XrResult XRAPI_CALL headset_and_tensor_functions(XrInstance instance, const char* name, PFN_xrVoidFunction* function)
{
    if (XR_SUCCEEDED(g_headset_functions(instance, name, function)) && *function != nullptr)
    {
        return XR_SUCCESS;
    }
    return g_tensor_functions(instance, name, function);
}

} // namespace

TEST_CASE("RemoteSessionHost: keeps a watched tracker alive until session stop or close", "[remote][session][network]")
{
    HeadsetLoopback loop(headset_case(0));
    loop.start();
    const std::weak_ptr<core::ITracker> tracker = loop.c.server_tracker;
    loop.c.server_tracker.reset();
    REQUIRE_FALSE(tracker.expired());
    CHECK(loop.robot_reads_after_one_tick() == Outputs{ true });
    loop.runtime.set_session_running(false);
    CHECK(loop.robot_reads_after_one_tick() == Outputs{ false });
    SECTION("stop streaming")
    {
        loop.pair.host->stop_session();
        CHECK(loop.pair.host->alive());
    }
    SECTION("close the link")
    {
        loop.pair.host->close();
    }
    CHECK(tracker.expired());
}

TEST_CASE("RemoteSessionHost: a headset tracker reads no data while the headset sleeps, as in a local session",
          "[remote][session][network]")
{
    HeadsetLoopback loop(headset_case(GENERATE(0, 1, 2, 3)));
    CAPTURE(loop.c.kind);
    const size_t outputs = loop.c.outputs(*loop.c.robot_tracker, *loop.session).size();
    const Outputs none(outputs, false);
    const Outputs all(outputs, true);
    // Without the right hand or controller, a tracker of two sides has data on the left one only.
    Outputs left_only = all;
    left_only.back() = outputs == 1;

    loop.start();
    REQUIRE(loop.robot_reads_after_one_tick() == all);
    if (const auto* controllers = dynamic_cast<const core::ControllerTracker*>(loop.c.robot_tracker.get()))
    {
        CHECK(controllers->get_right_controller(*loop.session)->inputs()->trigger_value() == 1.0f);
    }

    // The headset sleeps with the trigger held: the first tick after that tells the robot.
    loop.runtime.set_session_running(false);
    CHECK(loop.robot_reads_after_one_tick() == none);
    CHECK(loop.robot_reads_after_one_tick() == none);

    loop.runtime.set_session_running(true);
    CHECK(loop.robot_reads_after_one_tick() == all);

    // Each side by itself: the right one is away before the headset sleeps and after it wakes.
    loop.runtime.set_right_side_tracked(false);
    CHECK(loop.robot_reads_after_one_tick() == left_only);
    loop.runtime.set_session_running(false);
    CHECK(loop.robot_reads_after_one_tick() == none);
    loop.runtime.set_session_running(true);
    CHECK(loop.robot_reads_after_one_tick() == left_only);
    loop.runtime.set_right_side_tracked(true);
    CHECK(loop.robot_reads_after_one_tick() == all);

    CHECK(loop.stream->dropped_messages() == 0);
    CHECK(loop.pair.client->alive());
}

TEST_CASE("RemoteSessionHost: stop_session reports a headset tracker without data before it ends the session",
          "[remote][session][network]")
{
    HeadsetLoopback loop(headset_case(GENERATE(0, 1, 2, 3)));
    CAPTURE(loop.c.kind);
    const size_t outputs = loop.c.outputs(*loop.c.robot_tracker, *loop.session).size();
    const Outputs none(outputs, false);
    const Outputs all(outputs, true);

    loop.start();
    REQUIRE(loop.robot_reads_after_one_tick() == all);
    const size_t sent = loop.pair.link->samples_sent().size();

    // One last SAMPLES carries the records without data.
    const std::optional<int64_t> last_tick_time_ns = loop.stream->newest_tick_time_ns();
    loop.pair.host->stop_session();
    CHECK(loop.robot_took_samples_after(last_tick_time_ns));
    CHECK(loop.pair.link->samples_sent().size() == sent + 1);
    CHECK(loop.robot_reads() == none);

    // The headset went to sleep meanwhile, so the next session records nothing for the tracker.
    loop.runtime.set_session_running(false);
    loop.start();
    CHECK(loop.robot_reads_after_one_tick() == none);

    loop.runtime.set_session_running(true);
    CHECK(loop.robot_reads_after_one_tick() == all);
    CHECK(loop.stream->dropped_messages() == 0);
    CHECK(loop.pair.client->alive());
}

TEST_CASE("RemoteSessionHost: every headset tracker of one session reads no data while the headset sleeps",
          "[remote][session][network]")
{
    // The robot reads every tracker, or asked for the hands' topics only.
    const bool hands_only = GENERATE(false, true);
    CAPTURE(hands_only);

    // Declared first: the host's trackers call into the runtime until their session ends.
    FakeHeadsetRuntime runtime;
    const auto head = std::make_shared<core::HeadTracker>();
    const auto hands = std::make_shared<core::HandTracker>();
    const auto controllers = std::make_shared<core::ControllerTracker>();
    const auto body = std::make_shared<core::FullBodyTracker>();
    core::HeadTracker robot_head;
    core::HandTracker robot_hands;
    core::ControllerTracker robot_controllers;
    core::FullBodyTracker robot_body;

    std::vector<std::pair<const core::ITracker*, std::string>> robot_names{ { &robot_hands, "hands" } };
    if (!hands_only)
    {
        robot_names.push_back({ &robot_head, "head" });
        robot_names.push_back({ &robot_controllers, "controllers" });
        robot_names.push_back({ &robot_body, "body" });
    }
    const auto stream = std::make_shared<core::TrackerSampleStreamReader>();
    const auto session = core::RemoteSession::run({ stream, robot_names, HeadsetLoopback::kMaxTickAgeNs });
    HostOnSocketPair pair(stream);
    CHECK(stream->subscribed_topics().size() == (hands_only ? 2u : 6u));

    const auto start = [&]
    {
        pair.host->start_session({ head, hands, controllers, body },
                                 { { head.get(), "head" },
                                   { hands.get(), "hands" },
                                   { controllers.get(), "controllers" },
                                   { body.get(), "body" } },
                                 runtime.handles(), {}, stream->subscribed_topics());
    };
    // Left hand, right hand, then head, left controller, right controller, body.
    const auto robot_reads = [&]() -> Outputs
    {
        session->update();
        if (!session->is_fresh())
        {
            return {};
        }
        Outputs outputs{ static_cast<bool>(robot_hands.get_left_hand(*session)),
                         static_cast<bool>(robot_hands.get_right_hand(*session)) };
        if (!hands_only)
        {
            outputs.push_back(static_cast<bool>(robot_head.get_head(*session)));
            outputs.push_back(static_cast<bool>(robot_controllers.get_left_controller(*session)));
            outputs.push_back(static_cast<bool>(robot_controllers.get_right_controller(*session)));
            outputs.push_back(static_cast<bool>(robot_body.get_body_pose(*session)));
        }
        return outputs;
    };
    const auto robot_reads_after_one_tick = [&]() -> Outputs
    {
        const std::optional<int64_t> last = stream->newest_tick_time_ns();
        pair.host->tick();
        return wait_until([&] { return stream->newest_tick_time_ns() != last; }) ? robot_reads() : Outputs{};
    };
    const Outputs none(hands_only ? 2 : 6, false);
    const Outputs all(hands_only ? 2 : 6, true);
    const Outputs without_right = hands_only ? Outputs{ true, false } : Outputs{ true, false, true, true, false, true };

    start();
    REQUIRE(robot_reads_after_one_tick() == all);
    runtime.set_session_running(false);
    CHECK(robot_reads_after_one_tick() == none);
    CHECK(robot_reads_after_one_tick() == none);
    runtime.set_session_running(true);
    CHECK(robot_reads_after_one_tick() == all);

    // The right side is away before the headset sleeps and after it wakes; every other output keeps its data.
    runtime.set_right_side_tracked(false);
    CHECK(robot_reads_after_one_tick() == without_right);
    runtime.set_session_running(false);
    CHECK(robot_reads_after_one_tick() == none);
    runtime.set_session_running(true);
    CHECK(robot_reads_after_one_tick() == without_right);
    runtime.set_right_side_tracked(true);
    CHECK(robot_reads_after_one_tick() == all);

    // One last SAMPLES carries the records without data.
    const size_t sent = pair.link->samples_sent().size();
    const std::optional<int64_t> last_tick_time_ns = stream->newest_tick_time_ns();
    pair.host->stop_session();
    CHECK(wait_until([&] { return stream->newest_tick_time_ns() != last_tick_time_ns; }));
    CHECK(pair.link->samples_sent().size() == sent + 1);
    CHECK(robot_reads() == none);

    // The headset went to sleep meanwhile, so the next session records nothing for the trackers.
    runtime.set_session_running(false);
    start();
    CHECK(robot_reads_after_one_tick() == none);
    runtime.set_session_running(true);
    CHECK(robot_reads_after_one_tick() == all);
    // A record on a topic the robot did not ask for would be counted here.
    CHECK(stream->dropped_messages() == 0);
    CHECK(pair.client->alive());
}

TEST_CASE("RemoteSessionHost: a headset tracker and a plugin tracker of one session lose their data each by itself",
          "[remote][session][network]")
{
    // Declared first: the host's trackers call into the runtimes until their session ends.
    FakeHeadsetRuntime headset;
    FakeTensorRuntime tensors;
    g_headset_functions = headset.handles().xrGetInstanceProcAddr;
    g_tensor_functions = tensors.handles().xrGetInstanceProcAddr;
    core::OpenXRSessionHandles handles = headset.handles();
    handles.xrGetInstanceProcAddr = &headset_and_tensor_functions;

    PluginTrackerCase pedal = pedal_case();
    const auto head = std::make_shared<core::HeadTracker>();
    core::HeadTracker robot_head;
    const auto stream = std::make_shared<core::TrackerSampleStreamReader>();
    std::vector<std::pair<const core::ITracker*, std::string>> robot_names{ { &robot_head, "head" } };
    robot_names.push_back({ pedal.robot_tracker.get(), "pedal" });
    const auto session = core::RemoteSession::run({ stream, robot_names, HeadsetLoopback::kMaxTickAgeNs });
    HostOnSocketPair pair(stream);
    pair.host->start_session({ head, pedal.server_tracker },
                             { { head.get(), "head" }, { pedal.server_tracker.get(), "pedal" } }, handles,
                             pedal.vendors, stream->subscribed_topics());

    // Head, then pedal.
    const auto robot_reads = [&]() -> Outputs
    {
        session->update();
        return session->is_fresh() ? Outputs{ static_cast<bool>(robot_head.get_head(*session)),
                                              pedal.has_data(*pedal.robot_tracker, *session) } :
                                     Outputs{};
    };
    const auto robot_reads_after_one_tick = [&]() -> Outputs
    {
        const std::optional<int64_t> last = stream->newest_tick_time_ns();
        pair.host->tick();
        return wait_until([&] { return stream->newest_tick_time_ns() != last; }) ? robot_reads() : Outputs{};
    };
    const auto ticks_until_robot_reads = [&](const Outputs& expected)
    { return wait_until([&] { return robot_reads_after_one_tick() == expected; }); };
    const auto publish = [&]
    {
        tensors.create(pedal.collection, pedal.sample_size, pedal.tensor_identifier);
        tensors.push(pedal.collection, pedal.payload, core::os_monotonic_now_ns());
    };

    CHECK(robot_reads_after_one_tick() == Outputs{ true, false });
    publish();
    REQUIRE(ticks_until_robot_reads({ true, true }));

    // The headset sleeps: the head goes within one tick, the pedal keeps its sample.
    headset.set_session_running(false);
    CHECK(robot_reads_after_one_tick() == Outputs{ false, true });
    CHECK(robot_reads_after_one_tick() == Outputs{ false, true });

    // The plugin's data goes away while the headset sleeps.
    tensors.destroy(pedal.collection);
    CHECK(ticks_until_robot_reads({ false, false }));

    headset.set_session_running(true);
    CHECK(robot_reads_after_one_tick() == Outputs{ true, false });
    publish();
    CHECK(ticks_until_robot_reads({ true, true }));

    // The plugin's data goes away while the headset is awake: the head keeps its data.
    tensors.destroy(pedal.collection);
    CHECK(ticks_until_robot_reads({ true, false }));
    publish();
    CHECK(ticks_until_robot_reads({ true, true }));

    // One last SAMPLES carries both records without data.
    const size_t sent = pair.link->samples_sent().size();
    const std::optional<int64_t> last_tick_time_ns = stream->newest_tick_time_ns();
    pair.host->stop_session();
    CHECK(wait_until([&] { return stream->newest_tick_time_ns() != last_tick_time_ns; }));
    CHECK(pair.link->samples_sent().size() == sent + 1);
    CHECK(robot_reads() == Outputs{ false, false });
    CHECK(stream->dropped_messages() == 0);
    CHECK(pair.client->alive());
}

#endif
