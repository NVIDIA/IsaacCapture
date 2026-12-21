// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace core
{

struct Endpoint
{
    std::string host;
    uint16_t port = 0;
};

enum class RecvResult
{
    Ok,
    Timeout,
    Closed,
};

//! Once a message has started to arrive, the rest is due within this time; later counts as the peer gone
//! (RecvResult::Closed).
constexpr std::chrono::milliseconds kMidReadStall{ 3000 };

//! accept() ran out of descriptors or memory, which may pass; the listener is fine, the pending connection stays queued
//! and the caller may log and keep accepting.
class TransientAcceptError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

//! Minimal RAII wrapper over a blocking POSIX TCP socket (IPv4/IPv6 via getaddrinfo).
class TcpSocket
{
public:
    TcpSocket() = default;
    explicit TcpSocket(int fd);
    ~TcpSocket();

    TcpSocket(TcpSocket&& other) noexcept;
    TcpSocket& operator=(TcpSocket&& other) noexcept;
    TcpSocket(const TcpSocket&) = delete;
    TcpSocket& operator=(const TcpSocket&) = delete;

    //! Throws std::runtime_error when no address connects within the timeout, which covers all resolved addresses
    //! together; each attempt gets the time left divided by the number of addresses not yet tried.
    static TcpSocket connect(const Endpoint& endpoint, std::chrono::milliseconds timeout);
    //! Throws std::runtime_error when bind/listen fails. Port 0 picks an ephemeral port.
    static TcpSocket listen(const Endpoint& endpoint, int backlog);
    //! Returns an invalid socket when no connection is taken (timeout, interrupted wait, a connection aborted or lost
    //! to a network error); throws TransientAcceptError when out of descriptors or memory and std::runtime_error on a
    //! hard error. `peer`, when given, receives the client's numeric host:port.
    TcpSocket accept(std::chrono::milliseconds timeout, std::string* peer = nullptr);

    bool valid() const;
    uint16_t local_port() const;

    //! False when the peer closed or the whole buffer was not sent within kMidReadStall.
    bool send_all(const uint8_t* data, size_t size);
    //! Gather header and payload without copying; one deadline covers both buffers.
    bool send_all(const uint8_t* header, size_t header_size, const uint8_t* payload, size_t payload_size);
    //! Reads exactly `size` bytes. Timeout applies to the wait for the first byte; the rest must follow within
    //! kMidReadStall of it, else the result is Closed.
    RecvResult recv_all(uint8_t* data, size_t size, std::chrono::milliseconds timeout);
    //! Reads exactly `size` bytes by `deadline`, else Closed: for the rest of a message whose first bytes are in.
    RecvResult recv_until(uint8_t* data, size_t size, std::chrono::steady_clock::time_point deadline);

    //! Unblocks recv/send on other threads; the descriptor stays open until close().
    void shutdown();
    void close();

protected:
    //! The descriptor, for a subclass that adds socket calls; -1 when not valid. This class opens and closes it.
    int native_handle() const
    {
        return m_fd;
    }

private:
    //! Numeric "host:port" of the connected peer; "?" when unavailable.
    std::string peer_name() const;

    int m_fd = -1;
};

} // namespace core
