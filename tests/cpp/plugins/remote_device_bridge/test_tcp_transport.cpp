// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <remote_plugin_session/protocol_frame.hpp>
#include <remote_plugin_session/tcp_transport.hpp>
#include <sys/socket.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

using namespace remote_plugin_session;
namespace protocol = remote_plugin_protocol;

namespace
{

constexpr std::chrono::milliseconds kWait{ 2000 };
constexpr std::chrono::milliseconds kShort{ 300 };

std::pair<core::TcpSocket, core::TcpSocket> socket_pair()
{
    int fds[2];
    REQUIRE(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
    return { core::TcpSocket(fds[0]), core::TcpSocket(fds[1]) };
}

//! A wire frame of exactly `message_size` bytes.
std::vector<uint8_t> frame_of_size(size_t message_size)
{
    return protocol::encode_frame(
        protocol::FrameType::SchemaSample, 3, std::vector<uint8_t>(message_size - protocol::kHeaderSize, 0x5A));
}

void raw_send(core::TcpSocket& socket, const std::vector<uint8_t>& bytes)
{
    REQUIRE(socket.send_all(bytes.data(), bytes.size()));
}

} // namespace

TEST_CASE("TcpTransport delimits frames by the header and reports broken peers", "[remote_device_bridge][unit]")
{
    auto [peer, transport_end] = socket_pair();
    TcpTransport transport(std::move(transport_end));
    std::vector<uint8_t> frame;

    SECTION("a header-only frame arrives on its own")
    {
        const std::vector<uint8_t> sent = protocol::encode_frame(protocol::FrameType::Heartbeat, 0, {});
        raw_send(peer, sent);
        REQUIRE(transport.receive(frame, kWait) == ReceiveResult::Ok);
        REQUIRE(frame == sent);
    }
    SECTION("a frame with a payload arrives whole")
    {
        const std::vector<uint8_t> sent = frame_of_size(protocol::kHeaderSize + 100);
        raw_send(peer, sent);
        REQUIRE(transport.receive(frame, kWait) == ReceiveResult::Ok);
        REQUIRE(frame == sent);
    }
    SECTION("nothing within the timeout")
    {
        REQUIRE(transport.receive(frame, kShort) == ReceiveResult::Timeout);
    }
    SECTION("a bad magic is malformed")
    {
        std::vector<uint8_t> sent = protocol::encode_frame(protocol::FrameType::Heartbeat, 0, {});
        sent[0] ^= 0xFF;
        raw_send(peer, sent);
        REQUIRE(transport.receive(frame, kWait) == ReceiveResult::Malformed);
    }
    SECTION("a frame of another protocol version is delivered; the decoder names the version")
    {
        std::vector<uint8_t> sent = frame_of_size(protocol::kHeaderSize + 8);
        sent[protocol::kVersionOffset] = 0;
        raw_send(peer, sent);
        REQUIRE(transport.receive(frame, kWait) == ReceiveResult::Ok);
        REQUIRE(frame == sent);
        REQUIRE_THROWS_WITH(
            protocol::split_frame(frame), Catch::Matchers::ContainsSubstring("peer speaks protocol version 0"));
    }
    SECTION("a header whose payload never arrives counts as closed")
    {
        const std::vector<uint8_t> sent = frame_of_size(protocol::kHeaderSize + 100);
        raw_send(peer, std::vector<uint8_t>(sent.begin(), sent.begin() + protocol::kHeaderSize));
        REQUIRE(transport.receive(frame, kWait) == ReceiveResult::Closed);
    }
    SECTION("peer EOF is closed")
    {
        peer.shutdown();
        REQUIRE(transport.receive(frame, kWait) == ReceiveResult::Closed);
    }
}

TEST_CASE("TcpTransport gives a started frame one stall window in total", "[remote_device_bridge][unit]")
{
    auto [peer, transport_end] = socket_pair();
    TcpTransport transport(std::move(transport_end));

    // All but the last header byte at once, then the rest one byte every 2 s: every gap is shorter than the stall
    // window, the frame as a whole takes 10 s.
    const std::vector<uint8_t> sent = frame_of_size(protocol::kHeaderSize + 4);
    std::mutex mutex;
    std::condition_variable cv;
    bool stop = false;
    std::thread trickler(
        [&, &peer = peer]
        {
            if (!peer.send_all(sent.data(), protocol::kHeaderSize - 1))
            {
                return;
            }
            for (size_t i = protocol::kHeaderSize - 1; i < sent.size(); ++i)
            {
                std::unique_lock<std::mutex> lock(mutex);
                if (cv.wait_for(lock, std::chrono::milliseconds{ 2000 }, [&] { return stop; }) ||
                    !peer.send_all(&sent[i], 1))
                {
                    return;
                }
            }
        });

    std::vector<uint8_t> frame;
    const auto start = std::chrono::steady_clock::now();
    const ReceiveResult result = transport.receive(frame, kWait);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    {
        std::lock_guard<std::mutex> lock(mutex);
        stop = true;
    }
    cv.notify_one();
    trickler.join();

    INFO("elapsed " << std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() << " ms");
    CHECK(result == ReceiveResult::Closed);
    CHECK(elapsed > core::kMidReadStall - std::chrono::milliseconds{ 100 }); // closed by the deadline, not at once
    CHECK(elapsed < core::kMidReadStall + std::chrono::milliseconds{ 500 });
}
