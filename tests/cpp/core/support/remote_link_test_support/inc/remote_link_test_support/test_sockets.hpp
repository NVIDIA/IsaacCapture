// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <remote_link/tcp_transport.hpp>
#include <sys/socket.h>

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <unistd.h>
#include <utility>

namespace remote_link_test
{

//! TcpSocket whose descriptor a test can reach: for socket options, a half-close, and a second socket on the same
//! connection.
class RawSocket : public core::TcpSocket
{
public:
    RawSocket() = default;
    explicit RawSocket(int fd) : core::TcpSocket(fd)
    {
    }
    explicit RawSocket(core::TcpSocket&& socket) : core::TcpSocket(std::move(socket))
    {
    }

    int fd() const
    {
        return native_handle();
    }

    RawSocket duplicate() const
    {
        return RawSocket(::dup(native_handle()));
    }

    void shutdown_write()
    {
        ::shutdown(native_handle(), SHUT_WR);
    }
};

struct Accepted
{
    // mutable: a test moves the socket out of a const optional.
    mutable core::TcpSocket socket;
    std::string peer;
};

//! A listening socket for a test's server end.
class Listener
{
public:
    explicit Listener(const core::Endpoint& bind) : m_socket(core::listen_tcp(bind))
    {
    }

    uint16_t port() const
    {
        return m_socket.local_port();
    }

    //! nullopt when no connection is taken within `timeout`.
    std::optional<Accepted> accept(std::chrono::milliseconds timeout)
    {
        std::string peer;
        core::TcpSocket socket = core::accept_tcp(m_socket, timeout, peer);
        if (!socket.valid())
        {
            return std::nullopt;
        }
        return Accepted{ std::move(socket), std::move(peer) };
    }

    void close()
    {
        m_socket.close();
    }

private:
    core::TcpSocket m_socket;
};

} // namespace remote_link_test
