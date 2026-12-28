// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/tcp/tcp_socket.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/uio.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <netdb.h>
#include <optional>
#include <poll.h>
#include <stdexcept>
#include <unistd.h>
#include <utility>

namespace core
{

namespace
{

// A send may stall as long as a started read may; liveness is decided by the receive side.
constexpr std::chrono::milliseconds kSendTimeout = kMidReadStall;
constexpr int kSocketBufferBytes = 4 * 1024 * 1024;

std::string errno_string(const char* what)
{
    return std::string(what) + ": " + std::strerror(errno);
}

void set_blocking(int fd, bool blocking)
{
    const int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0)
    {
        throw std::runtime_error(errno_string("fcntl(F_GETFL)"));
    }
    const int updated = blocking ? (flags & ~O_NONBLOCK) : (flags | O_NONBLOCK);
    if (fcntl(fd, F_SETFL, updated) < 0)
    {
        throw std::runtime_error(errno_string("fcntl(F_SETFL)"));
    }
}

template <typename T>
void set_option(int fd, int level, int name, const T& value, const char* what)
{
    if (setsockopt(fd, level, name, &value, sizeof(value)) < 0)
    {
        throw std::runtime_error(errno_string(what));
    }
}

void configure_stream(int fd)
{
    set_option(fd, IPPROTO_TCP, TCP_NODELAY, 1, "setsockopt(TCP_NODELAY)");
    // Buffer sizes are a hint the kernel may clamp; a refusal is not an error.
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &kSocketBufferBytes, sizeof(kSocketBufferBytes));
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &kSocketBufferBytes, sizeof(kSocketBufferBytes));
}

//! Polls until `deadline` (none: wait forever). An interrupted poll retries with the time left, so signals cannot
//! extend the wait; once the deadline has passed the result is 0, as for a timeout.
int poll_until(int fd, short events, std::optional<std::chrono::steady_clock::time_point> deadline)
{
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = events;
    while (true)
    {
        int wait_ms = -1;
        if (deadline)
        {
            const auto left = std::chrono::ceil<std::chrono::milliseconds>(*deadline - std::chrono::steady_clock::now());
            wait_ms = static_cast<int>(std::max<std::chrono::milliseconds::rep>(left.count(), 0));
        }
        const int result = ::poll(&pfd, 1, wait_ms);
        if (result < 0 && errno == EINTR)
        {
            if (deadline && std::chrono::steady_clock::now() >= *deadline)
            {
                return 0;
            }
            continue;
        }
        return result;
    }
}

//! A negative timeout waits forever.
int poll_fd(int fd, short events, std::chrono::milliseconds timeout)
{
    if (timeout.count() < 0)
    {
        return poll_until(fd, events, std::nullopt);
    }
    return poll_until(fd, events, std::chrono::steady_clock::now() + timeout);
}

using AddrInfoList = std::unique_ptr<addrinfo, decltype(&freeaddrinfo)>;

AddrInfoList resolve(const Endpoint& endpoint, bool passive)
{
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = passive ? (AI_PASSIVE | AI_NUMERICSERV) : AI_NUMERICSERV;
    addrinfo* head = nullptr;
    const std::string service = std::to_string(endpoint.port);
    const int rc = getaddrinfo(endpoint.host.empty() ? nullptr : endpoint.host.c_str(), service.c_str(), &hints, &head);
    if (rc != 0)
    {
        throw std::runtime_error("getaddrinfo(" + endpoint.host + "): " + gai_strerror(rc));
    }
    return AddrInfoList(head, &freeaddrinfo);
}

//! Non-blocking connect that must finish by `deadline` (none: wait forever). Throws std::runtime_error with the reason.
void try_connect(int fd, const addrinfo& ai, std::optional<std::chrono::steady_clock::time_point> deadline)
{
    set_blocking(fd, false);
    const int rc = ::connect(fd, ai.ai_addr, ai.ai_addrlen);
    if (rc < 0 && errno != EINPROGRESS)
    {
        throw std::runtime_error(errno_string("connect"));
    }
    if (rc < 0)
    {
        const int ready = poll_until(fd, POLLOUT, deadline);
        if (ready <= 0)
        {
            throw std::runtime_error(ready == 0 ? "connect timed out" : errno_string("poll"));
        }
        int so_error = 0;
        socklen_t len = sizeof(so_error);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_error, &len) < 0 || so_error != 0)
        {
            throw std::runtime_error(std::string("connect: ") + std::strerror(so_error != 0 ? so_error : errno));
        }
    }
    set_blocking(fd, true);
    configure_stream(fd);
}

//! Throws std::runtime_error with the reason.
void try_listen(int fd, const addrinfo& ai, int backlog)
{
    set_option(fd, SOL_SOCKET, SO_REUSEADDR, 1, "setsockopt(SO_REUSEADDR)");
    if (::bind(fd, ai.ai_addr, ai.ai_addrlen) < 0)
    {
        throw std::runtime_error(errno_string("bind"));
    }
    if (::listen(fd, backlog) < 0)
    {
        throw std::runtime_error(errno_string("listen"));
    }
    // accept() after poll() must not block when the pending connection was reset in between.
    set_blocking(fd, false);
}

//! Runs `attempt(fd, address, untried)` on a fresh socket for each resolved address, where `untried` counts this
//! address and the ones after it; the first that does not throw wins. `what` names the caller.
template <typename Attempt>
TcpSocket for_each_address(const Endpoint& endpoint, bool passive, const char* what, Attempt attempt)
{
    const AddrInfoList addresses = resolve(endpoint, passive);
    std::string errors;
    size_t untried = 0;
    for (const addrinfo* ai = addresses.get(); ai != nullptr; ai = ai->ai_next)
    {
        ++untried;
    }

    for (const addrinfo* ai = addresses.get(); ai != nullptr; ai = ai->ai_next, --untried)
    {
        try
        {
            const int fd = ::socket(ai->ai_family, ai->ai_socktype | SOCK_CLOEXEC, ai->ai_protocol);
            if (fd < 0)
            {
                throw std::runtime_error(errno_string("socket"));
            }
            TcpSocket socket(fd);
            attempt(fd, *ai, untried);
            return socket;
        }
        catch (const std::runtime_error& e)
        {
            errors += errors.empty() ? e.what() : std::string("; ") + e.what();
        }
    }

    throw std::runtime_error(std::string("TcpSocket::") + what + "(" + endpoint.host + ":" +
                             std::to_string(endpoint.port) + ") failed: " + (errors.empty() ? "no addresses" : errors));
}

} // namespace

TcpSocket::TcpSocket(int fd) : m_fd(fd)
{
}

TcpSocket::~TcpSocket()
{
    close();
}

TcpSocket::TcpSocket(TcpSocket&& other) noexcept : m_fd(std::exchange(other.m_fd, -1))
{
}

TcpSocket& TcpSocket::operator=(TcpSocket&& other) noexcept
{
    if (this != &other)
    {
        close();
        m_fd = std::exchange(other.m_fd, -1);
    }
    return *this;
}

TcpSocket TcpSocket::connect(const Endpoint& endpoint, std::chrono::milliseconds timeout)
{
    // One deadline for every resolved address together, not one timeout each. Each attempt gets an equal share of
    // the time left, so an address that hangs cannot leave the ones after it no time at all.
    const std::optional<std::chrono::steady_clock::time_point> deadline =
        timeout.count() < 0 ? std::nullopt : std::optional(std::chrono::steady_clock::now() + timeout);
    return for_each_address(endpoint, false, "connect",
                            [deadline](int fd, const addrinfo& ai, size_t untried)
                            {
                                std::optional<std::chrono::steady_clock::time_point> attempt_deadline = deadline;
                                if (deadline)
                                {
                                    const auto now = std::chrono::steady_clock::now();
                                    const auto left = std::max(*deadline - now, std::chrono::steady_clock::duration{});
                                    attempt_deadline = now + left / static_cast<int64_t>(untried);
                                }
                                try_connect(fd, ai, attempt_deadline);
                            });
}

TcpSocket TcpSocket::listen(const Endpoint& endpoint, int backlog)
{
    return for_each_address(
        endpoint, true, "listen", [backlog](int fd, const addrinfo& ai, size_t) { try_listen(fd, ai, backlog); });
}

TcpSocket TcpSocket::accept(std::chrono::milliseconds timeout, std::string* peer)
{
    const int ready = poll_fd(m_fd, POLLIN, timeout);
    if (ready == 0)
    {
        return TcpSocket();
    }
    if (ready < 0)
    {
        throw std::runtime_error(errno_string("poll(accept)"));
    }
    const int fd = ::accept4(m_fd, nullptr, nullptr, SOCK_CLOEXEC);
    if (fd < 0)
    {
        if (errno == ECONNABORTED || errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
        {
            return TcpSocket();
        }
        switch (errno)
        {
        // Out of descriptors or memory: the connection stays queued until it can be taken.
        case EMFILE:
        case ENFILE:
        case ENOBUFS:
        case ENOMEM:
            throw TransientAcceptError(errno_string("accept"));
        // The network errors accept(2) says to treat like EAGAIN: that connection is gone, the listener is fine.
        case ENETDOWN:
        case EPROTO:
        case ENOPROTOOPT:
        case EHOSTDOWN:
        case ENONET:
        case EHOSTUNREACH:
        case EOPNOTSUPP:
        case ENETUNREACH:
            return TcpSocket();
        default:
            throw std::runtime_error(errno_string("accept"));
        }
    }
    TcpSocket client(fd);
    configure_stream(fd);
    if (peer != nullptr)
    {
        *peer = client.peer_name();
    }
    return client;
}

bool TcpSocket::valid() const
{
    return m_fd >= 0;
}

uint16_t TcpSocket::local_port() const
{
    sockaddr_storage addr{};
    socklen_t len = sizeof(addr);
    if (getsockname(m_fd, reinterpret_cast<sockaddr*>(&addr), &len) < 0)
    {
        throw std::runtime_error(errno_string("getsockname"));
    }
    if (addr.ss_family == AF_INET)
    {
        return ntohs(reinterpret_cast<const sockaddr_in*>(&addr)->sin_port);
    }
    if (addr.ss_family == AF_INET6)
    {
        return ntohs(reinterpret_cast<const sockaddr_in6*>(&addr)->sin6_port);
    }
    throw std::runtime_error("getsockname: unsupported address family");
}

std::string TcpSocket::peer_name() const
{
    sockaddr_storage addr{};
    socklen_t len = sizeof(addr);
    char host[NI_MAXHOST];
    char service[NI_MAXSERV];
    if (getpeername(m_fd, reinterpret_cast<sockaddr*>(&addr), &len) < 0 ||
        getnameinfo(reinterpret_cast<const sockaddr*>(&addr), len, host, sizeof(host), service, sizeof(service),
                    NI_NUMERICHOST | NI_NUMERICSERV) != 0)
    {
        return "?";
    }
    return std::string(host) + ":" + service;
}

bool TcpSocket::send_all(const uint8_t* data, size_t size)
{
    return send_all(data, size, nullptr, 0);
}

bool TcpSocket::send_all(const uint8_t* header, size_t header_size, const uint8_t* payload, size_t payload_size)
{
    iovec buffers[] = { { const_cast<uint8_t*>(header), header_size }, { const_cast<uint8_t*>(payload), payload_size } };
    unsigned first = 0;
    const auto deadline = std::chrono::steady_clock::now() + kSendTimeout;
    while (first < 2)
    {
        if (!buffers[first].iov_len)
        {
            ++first;
            continue;
        }
        if (std::chrono::steady_clock::now() >= deadline)
        {
            return false;
        }
        msghdr message{};
        message.msg_iov = buffers + first;
        message.msg_iovlen = 2 - first;
        const ssize_t sent = ::sendmsg(m_fd, &message, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (sent < 0)
        {
            if ((errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) && poll_until(m_fd, POLLOUT, deadline) > 0)
            {
                continue;
            }
            return false;
        }
        if (!sent)
        {
            return false;
        }
        size_t remaining = static_cast<size_t>(sent);
        while (first < 2 && remaining >= buffers[first].iov_len)
        {
            remaining -= buffers[first].iov_len;
            ++first;
        }
        if (first < 2)
        {
            buffers[first].iov_base = static_cast<uint8_t*>(buffers[first].iov_base) + remaining;
            buffers[first].iov_len -= remaining;
        }
    }
    return true;
}

RecvResult TcpSocket::recv_all(uint8_t* data, size_t size, std::chrono::milliseconds timeout)
{
    if (size == 0)
    {
        return RecvResult::Ok;
    }
    const int ready = poll_fd(m_fd, POLLIN, timeout);
    if (ready == 0)
    {
        return RecvResult::Timeout;
    }
    if (ready < 0)
    {
        return RecvResult::Closed;
    }
    // Once the first byte is in, the whole message is due within kMidReadStall: a peer that trickles bytes is as
    // stalled as a silent one.
    return recv_until(data, size, std::chrono::steady_clock::now() + kMidReadStall);
}

RecvResult TcpSocket::recv_until(uint8_t* data, size_t size, std::chrono::steady_clock::time_point deadline)
{
    size_t received = 0;
    while (received < size)
    {
        // Checked here too: past the deadline poll_until still reports bytes that are already buffered.
        if (std::chrono::steady_clock::now() >= deadline || poll_until(m_fd, POLLIN, deadline) <= 0)
        {
            return RecvResult::Closed;
        }
        const ssize_t n = ::recv(m_fd, data + received, size - received, 0);
        if (n < 0)
        {
            if (errno == EINTR)
            {
                continue;
            }
            return RecvResult::Closed;
        }
        if (n == 0)
        {
            return RecvResult::Closed;
        }
        received += static_cast<size_t>(n);
    }
    return RecvResult::Ok;
}

void TcpSocket::shutdown()
{
    if (m_fd >= 0)
    {
        ::shutdown(m_fd, SHUT_RDWR);
    }
}

void TcpSocket::close()
{
    if (m_fd >= 0)
    {
        ::close(m_fd);
        m_fd = -1;
    }
}

} // namespace core
