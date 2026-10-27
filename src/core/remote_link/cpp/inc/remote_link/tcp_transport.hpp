// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "transport.hpp"

#include <tcp/tcp_socket.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace core
{

class BackpressureTcpSocket;

constexpr uint16_t kDefaultTcpPort = 47600;

//! Parses "host[:port]", "[v6]:port" or "[v6]"; a bare IPv6 literal takes the default port. Port 0 is allowed
//! (bind to an ephemeral port). Throws std::invalid_argument.
Endpoint parse_endpoint(const std::string& text, uint16_t default_port);

//! "host:port", with an IPv6 literal in brackets ("[::1]:47600"), as parse_endpoint() reads it back.
std::string endpoint_text(const Endpoint& endpoint);

//! connect_tcp ran out of time before any address accepted the connection.
class TcpConnectTimeoutError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

//! TcpSocket::connect with the link's error texts: std::runtime_error "cannot resolve '<host>': <reason>" or
//! "cannot connect to <endpoint>: <reasons>", and TcpConnectTimeoutError when the last address tried timed out.
//! `timeout` bounds the connect, not the name lookup (negative: no limit). An empty host is std::invalid_argument.
TcpSocket connect_tcp(const Endpoint& endpoint, std::chrono::milliseconds timeout);

//! TcpSocket::listen with the link's error text: std::runtime_error "cannot listen on <endpoint>: <reasons>".
//! Port 0 picks an ephemeral port. An empty host is std::invalid_argument: TcpSocket would listen on every address.
TcpSocket listen_tcp(const Endpoint& bind);

//! TcpSocket::accept on `listener`, with `peer` written as endpoint_text() writes it: an IPv6 host in brackets
//! ("[::1]:51194").
TcpSocket accept_tcp(TcpSocket& listener, std::chrono::milliseconds timeout, std::string& peer);

//! ITransport over one stream; messages are delimited by the header's payload_size.
class TcpTransport final : public ITransport
{
public:
    //! Takes over `socket`, a connected stream.
    explicit TcpTransport(TcpSocket socket);
    ~TcpTransport() override;

    bool send(const uint8_t* message, size_t size) override;
    //! A message is due whole within kMidReadStall of its first byte, else Truncated.
    //! An HTTP request in place of the first message (a ws:// robot on the TCP port) is answered with HTTP 400,
    //! then the stream is shut down and Malformed returned, so that robot fails at once instead of retrying.
    ReceiveResult receive(std::vector<uint8_t>& message, std::chrono::milliseconds first_byte_timeout) override;
    void shutdown() override;
    void shutdown_write() override;
    bool wait_writable(std::chrono::milliseconds timeout) override;

private:
    std::unique_ptr<BackpressureTcpSocket> m_socket;
    std::mutex m_send_mutex;
    bool m_header_received = false; //!< receive() thread only
};

} // namespace core
