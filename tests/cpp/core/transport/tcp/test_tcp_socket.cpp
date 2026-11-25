// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_test_macros.hpp>
#include <tcp/tcp_socket.hpp>

#include <array>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>

using core::Endpoint;
using core::RecvResult;
using core::TcpSocket;

namespace
{

constexpr std::chrono::milliseconds kWait{ 2000 };
constexpr std::chrono::milliseconds kShort{ 100 };

} // namespace

TEST_CASE("TcpSocket carries bytes over loopback and reports the peer's state", "[transport_tcp][unit]")
{
    TcpSocket listener = TcpSocket::listen(Endpoint{ "127.0.0.1", 0 }, 1);
    REQUIRE(listener.local_port() != 0);
    REQUIRE_FALSE(listener.accept(kShort).valid());

    TcpSocket client = TcpSocket::connect(Endpoint{ "127.0.0.1", listener.local_port() }, kWait);
    std::string peer;
    TcpSocket server = listener.accept(kWait, &peer);
    REQUIRE(server.valid());
    REQUIRE(peer.starts_with("127.0.0.1:"));

    const std::array<uint8_t, 4> sent{ 1, 2, 3, 4 };
    std::array<uint8_t, 4> received{};

    SECTION("bytes arrive in order")
    {
        REQUIRE(client.send_all(sent.data(), sent.size()));
        REQUIRE(server.recv_all(received.data(), received.size(), kWait) == RecvResult::Ok);
        REQUIRE(received == sent);
    }
    SECTION("nothing within the timeout")
    {
        REQUIRE(server.recv_all(received.data(), received.size(), kShort) == RecvResult::Timeout);
    }
    SECTION("EOF part-way through a read is closed")
    {
        REQUIRE(client.send_all(sent.data(), 2));
        client.close();
        REQUIRE(server.recv_all(received.data(), received.size(), kWait) == RecvResult::Closed);
    }
}

TEST_CASE("TcpSocket::connect throws when nothing listens", "[transport_tcp][unit]")
{
    uint16_t port = 0;
    {
        TcpSocket probe = TcpSocket::listen(Endpoint{ "127.0.0.1", 0 }, 1);
        port = probe.local_port();
    }
    REQUIRE_THROWS_AS(TcpSocket::connect(Endpoint{ "127.0.0.1", port }, kWait), std::runtime_error);
}
