// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <media_transport/transport.hpp>
#include <tcp/tcp_socket.hpp>

#include <future>
#include <thread>

namespace
{
namespace mt = core::media_transport;
using namespace std::chrono_literals;

struct Session
{
    std::unique_ptr<mt::Transport> transport = mt::make_transport("tcp");
    std::unique_ptr<mt::Publisher> publisher;
    std::unique_ptr<mt::Subscriber> subscriber;

    explicit Session(mt::VideoCodec codec = mt::VideoCodec::H264)
    {
        std::string address;
        for (unsigned attempt = 0; attempt < 20; ++attempt)
        {
            auto reservation = core::TcpSocket::listen({ "127.0.0.1", 0 }, 1);
            address = "127.0.0.1:" + std::to_string(reservation.local_port());
            reservation.close();
            try
            {
                publisher = transport->publisher(
                    { "tcp-listen://" + address + "/camera", "" }, { "left", 320, 240, 30, 4000000, codec });
                break;
            }
            catch (const std::runtime_error&)
            {
                if (attempt == 19)
                    throw;
            }
        }
        REQUIRE_FALSE(publisher->feedback().ready);
        subscriber = transport->subscriber({ "tcp://" + address + "/viewer", "" }, "camera", "left");
        // The ack can arrive before the server finishes attaching the lane.
        const auto deadline = std::chrono::steady_clock::now() + 1s;
        while (!publisher->feedback().ready && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(1ms);
        REQUIRE(publisher->feedback().ready);
    }
};

TEST_CASE("TCP video handshake preserves codec configuration", "[media_transport]")
{
    const auto codec = GENERATE(mt::VideoCodec::H264, mt::VideoCodec::HEVC, mt::VideoCodec::AV1);
    Session session(codec);
    REQUIRE(session.subscriber->config().codec == codec);
    REQUIRE(session.subscriber->config().width == 320);
    mt::EncodedFrame frame;
    REQUIRE_FALSE(session.subscriber->next(frame, 1ms));
}

TEST_CASE("TCP drops predictive frames until a keyframe", "[media_transport]")
{
    Session session;
    REQUIRE_FALSE(session.publisher->publish({ { 1, 2, 3 }, 123, 1, false }));
    REQUIRE(session.publisher->publish({ { 1, 2, 3 }, 123, 2, true }));
    mt::EncodedFrame frame;
    REQUIRE(session.subscriber->next(frame, 1s));
    REQUIRE(frame.sequence == 2);
    REQUIRE(frame.capture_ns == 123);
    REQUIRE(frame.data == std::vector<std::uint8_t>{ 1, 2, 3 });
}

TEST_CASE("TCP reuses sender and receiver storage without aliasing", "[media_transport]")
{
    Session session;
    mt::EncodedFrame reusable, received;
    received.data.reserve(65536);
    const auto* allocation = received.data.data();
    bool recycled = false;
    for (unsigned i = 0; i < 32; ++i)
    {
        reusable.data.assign(65536, static_cast<std::uint8_t>(i));
        reusable.sequence = i + 3;
        reusable.generation = 123456;
        reusable.keyframe = true;
        REQUIRE(session.publisher->publish(std::move(reusable)));
        recycled = recycled || reusable.data.capacity() >= 65536;
        // Returned storage must not alias data still being sent.
        reusable.data.assign(65536, 255);
        REQUIRE(session.subscriber->next(received, 1s));
        REQUIRE(received.data.data() == allocation);
        REQUIRE(received.generation == 123456);
        REQUIRE(received.sequence == i + 3);
        REQUIRE(received.data == std::vector<std::uint8_t>(65536, static_cast<std::uint8_t>(i)));
    }
    REQUIRE(recycled);
}

TEST_CASE("TCP forwards keyframe requests", "[media_transport]")
{
    Session session;
    session.subscriber->request_keyframe();
    bool requested = false;
    for (int i = 0; i < 100 && !requested; ++i)
    {
        requested = session.publisher->feedback().keyframe_requested;
        std::this_thread::sleep_for(5ms);
    }
    REQUIRE(requested);
}

TEST_CASE("TCP disconnect interrupts receive", "[media_transport]")
{
    Session session;
    session.publisher.reset();
    mt::EncodedFrame frame;
    REQUIRE_THROWS(session.subscriber->next(frame, 1s));
}

TEST_CASE("TCP keeps an idle publisher subscribed without surfacing heartbeats", "[media_transport]")
{
    Session session;
    mt::EncodedFrame frame;
    const auto start = std::chrono::steady_clock::now();
    REQUIRE_FALSE(session.subscriber->next(frame, 6s));
    REQUIRE(std::chrono::steady_clock::now() - start >= 6s);
    REQUIRE(session.publisher->publish({ { 1 }, 123, 1, true }));
    REQUIRE(session.subscriber->next(frame, 1s));
    REQUIRE(frame.sequence == 1);
}

TEST_CASE("TCP reports a silent publisher even when the socket stays open", "[media_transport]")
{
    auto transport = mt::make_transport("tcp");
    auto listener = core::TcpSocket::listen({ "127.0.0.1", 0 }, 1);
    const mt::Connection connection{ "tcp://127.0.0.1:" + std::to_string(listener.local_port()) + "/viewer", {} };
    auto connecting = std::async(std::launch::async, [&] { return transport->subscriber(connection, "camera", "left"); });
    auto peer = listener.accept(2s);
    REQUIRE(peer.valid());
    // A relay forwards the v2 H.264 track acknowledgement, then stops forwarding without a FIN.
    constexpr std::uint8_t ack[] = {
        'M', 'B', 'T', 'C', 0,  2,  0, 3, 0,   0, 0, 17, // header
        1,   0,   0,   1,   64, 0,  0, 0, 240, // H.264, 320x240
        0,   0,   0,   30,  0,  61, 9, 0 // 30 fps, 4 Mbps
    };
    REQUIRE(peer.send_all(ack, sizeof(ack)));
    auto subscriber = connecting.get();
    mt::EncodedFrame frame;
    REQUIRE_FALSE(subscriber->next(frame, 100ms));
    const auto start = std::chrono::steady_clock::now();
    REQUIRE_THROWS_AS(subscriber->next(frame, std::chrono::milliseconds::max()), std::runtime_error);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    REQUIRE(elapsed >= 4s);
    REQUIRE(elapsed < 8s);
}
}
