// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/remote_link/tcp_transport.hpp"

#include "backpressure_tcp_socket.hpp"
#include "inc/remote_link/message_header.hpp"

#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/types.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <poll.h>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace core
{

namespace
{

// A link message is due whole within this time of its first byte, as inside TcpSocket.
constexpr std::chrono::milliseconds kMidMessageStall = kMidReadStall;
// What a ws:// robot sends first, and the answer a WebSocket server gives a request it cannot upgrade.
constexpr std::string_view kHttpRequestStart = "GET ";
constexpr std::string_view kBadRequest = "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";

uint16_t parse_port(const std::string& port_text, const std::string& text)
{
    if (port_text.empty() || port_text.size() > 5 ||
        !std::all_of(port_text.begin(), port_text.end(), [](unsigned char c) { return std::isdigit(c) != 0; }))
    {
        throw std::invalid_argument("invalid port in endpoint '" + text + "'");
    }
    const unsigned long port = std::stoul(port_text);
    if (port > 65535)
    {
        throw std::invalid_argument("invalid port in endpoint '" + text + "'");
    }
    return static_cast<uint16_t>(port);
}

std::string host_port_text(const std::string& host, const std::string& port)
{
    return (host.find(':') != std::string::npos ? "[" + host + "]" : host) + ":" + port;
}

} // namespace

std::string endpoint_text(const Endpoint& endpoint)
{
    return host_port_text(endpoint.host, std::to_string(endpoint.port));
}

Endpoint parse_endpoint(const std::string& text, uint16_t default_port)
{
    Endpoint endpoint;
    endpoint.port = default_port;
    if (!text.empty() && text.front() == '[')
    {
        const size_t close = text.find(']');
        if (close == std::string::npos)
        {
            throw std::invalid_argument("missing ']' in endpoint '" + text + "'");
        }
        endpoint.host = text.substr(1, close - 1);
        const std::string rest = text.substr(close + 1);
        if (!rest.empty())
        {
            if (rest.front() != ':')
            {
                throw std::invalid_argument("unexpected text after ']' in endpoint '" + text + "'");
            }
            endpoint.port = parse_port(rest.substr(1), text);
        }
    }
    else if (std::count(text.begin(), text.end(), ':') > 1)
    {
        endpoint.host = text; // bare IPv6 literal
    }
    else
    {
        const size_t colon = text.find(':');
        endpoint.host = text.substr(0, colon);
        if (colon != std::string::npos)
        {
            endpoint.port = parse_port(text.substr(colon + 1), text);
        }
    }
    if (endpoint.host.empty())
    {
        throw std::invalid_argument("missing host in endpoint '" + text + "'");
    }
    return endpoint;
}

namespace
{

//! The text after the caller's name in a TcpSocket error ("TcpSocket::connect(host:port) failed: <reasons>").
std::string failure_reasons(const std::string& what)
{
    constexpr std::string_view marker = " failed: ";
    const size_t at = what.find(marker);
    return at == std::string::npos ? what : what.substr(at + marker.size());
}

bool ends_with(const std::string& text, std::string_view end)
{
    return text.size() >= end.size() && text.compare(text.size() - end.size(), end.size(), end) == 0;
}

void require_host(const Endpoint& endpoint)
{
    if (endpoint.host.empty())
    {
        throw std::invalid_argument("missing host in endpoint '" + endpoint_text(endpoint) + "'");
    }
}

constexpr int kSendBufferBytes = 256 * 1024;
// TcpSocket asks for 4 MiB, which a peer that does not read would fill with latest-wins messages.
constexpr int kReceiveBufferBytes = 256 * 1024;
// POLLOUT only while less than this is unsent, so latest-wins messages wait in the Link instead of the kernel.
constexpr int kNotSentLowWatermark = 64 * 1024;
constexpr int kListenBacklog = 16;

//! Polls once for `events`; a signal does not lengthen the wait. A negative timeout waits without limit. -1 for a
//! socket in error that does not report `events`.
int poll_fd(int fd, short events, std::chrono::milliseconds timeout)
{
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = events;
    const bool bounded = timeout.count() >= 0;
    const auto deadline = std::chrono::steady_clock::now() + (bounded ? timeout : std::chrono::milliseconds{ 0 });
    int timeout_ms = bounded ? static_cast<int>(std::min<int64_t>(timeout.count(), INT_MAX)) : -1;
    while (true)
    {
        const int result = ::poll(&pfd, 1, timeout_ms);
        if (result < 0 && errno == EINTR)
        {
            if (bounded)
            {
                const auto left =
                    std::chrono::ceil<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
                timeout_ms = static_cast<int>(std::clamp<int64_t>(left.count(), 0, INT_MAX));
            }
            continue;
        }
        if (result > 0 && (pfd.revents & (POLLERR | POLLNVAL)) != 0 && (pfd.revents & events) == 0)
        {
            return -1;
        }
        return result;
    }
}

} // namespace

// Errors are ignored: on a non-TCP stream (socketpair) the TCP options do not apply.
BackpressureTcpSocket::BackpressureTcpSocket(TcpSocket&& socket) : TcpSocket(std::move(socket))
{
    const int fd = native_handle();
    const int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    const int send_buffer = kSendBufferBytes;
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &send_buffer, sizeof(send_buffer));
    const int receive_buffer = kReceiveBufferBytes;
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &receive_buffer, sizeof(receive_buffer));
#ifdef TCP_NOTSENT_LOWAT
    const int low_watermark = kNotSentLowWatermark;
    setsockopt(fd, IPPROTO_TCP, TCP_NOTSENT_LOWAT, &low_watermark, sizeof(low_watermark));
#endif
}

bool BackpressureTcpSocket::wait_writable(std::chrono::milliseconds timeout)
{
    return valid() && poll_fd(native_handle(), POLLOUT, timeout) > 0;
}

void BackpressureTcpSocket::shutdown_write()
{
    if (valid())
    {
        ::shutdown(native_handle(), SHUT_WR);
    }
}

TcpSocket connect_tcp(const Endpoint& endpoint, std::chrono::milliseconds timeout)
{
    require_host(endpoint);
    try
    {
        return TcpSocket::connect(endpoint, timeout);
    }
    catch (const std::runtime_error& e)
    {
        const std::string what = e.what();
        constexpr std::string_view lookup = "getaddrinfo(";
        if (what.compare(0, lookup.size(), lookup) == 0)
        {
            const size_t reason = what.find("): ");
            throw std::runtime_error("cannot resolve '" + endpoint.host +
                                     "': " + (reason == std::string::npos ? what : what.substr(reason + 3)));
        }
        // TeleopSession retries while connecting fails with "cannot connect to " (_remote.py).
        const std::string message = "cannot connect to " + endpoint_text(endpoint) + ": " + failure_reasons(what);
        if (ends_with(what, "connect timed out"))
        {
            throw TcpConnectTimeoutError(message);
        }
        throw std::runtime_error(message);
    }
}

TcpSocket listen_tcp(const Endpoint& bind)
{
    require_host(bind);
    try
    {
        return TcpSocket::listen(bind, kListenBacklog);
    }
    catch (const std::runtime_error& e)
    {
        throw std::runtime_error("cannot listen on " + endpoint_text(bind) + ": " + failure_reasons(e.what()));
    }
}

TcpSocket accept_tcp(TcpSocket& listener, std::chrono::milliseconds timeout, std::string& peer)
{
    TcpSocket accepted = listener.accept(timeout, &peer);
    // TcpSocket writes "host:port" with a bare IPv6 host; the port is numeric, so the last colon parts them.
    const size_t colon = peer.rfind(':');
    if (colon != std::string::npos)
    {
        peer = host_port_text(peer.substr(0, colon), peer.substr(colon + 1));
    }
    return accepted;
}

TcpTransport::TcpTransport(TcpSocket socket) : m_socket(std::make_unique<BackpressureTcpSocket>(std::move(socket)))
{
}

TcpTransport::~TcpTransport() = default;

bool TcpTransport::send(const uint8_t* message, size_t size)
{
    std::lock_guard<std::mutex> lock(m_send_mutex);
    return m_socket->send_all(message, size);
}

ReceiveResult TcpTransport::receive(std::vector<uint8_t>& message, std::chrono::milliseconds first_byte_timeout)
{
    message.resize(kHeaderSize);
    // The first byte on its own, so that a header cut off after it is Truncated, not Closed.
    switch (m_socket->recv_all(message.data(), 1, first_byte_timeout))
    {
    case RecvResult::Timeout:
        return ReceiveResult::Timeout;
    case RecvResult::Closed:
        return ReceiveResult::Closed;
    case RecvResult::Ok:
        break;
    }
    // One deadline for the rest of the header and the payload: a peer that trickles bytes is broken, not quiet.
    const auto deadline = std::chrono::steady_clock::now() + kMidMessageStall;
    if (m_socket->recv_until(message.data() + 1, kHeaderSize - 1, deadline) != RecvResult::Ok)
    {
        return ReceiveResult::Truncated;
    }
    uint32_t payload_size = 0;
    try
    {
        payload_size = decode_header(message.data()).payload_size;
    }
    catch (const LinkMessageDecodeError&)
    {
        if (!m_header_received && std::equal(kHttpRequestStart.begin(), kHttpRequestStart.end(), message.begin()))
        {
            std::lock_guard<std::mutex> lock(m_send_mutex);
            m_socket->send_all(reinterpret_cast<const uint8_t*>(kBadRequest.data()), kBadRequest.size());
            m_socket->shutdown();
        }
        return ReceiveResult::Malformed;
    }
    m_header_received = true;
    if (payload_size == 0)
    {
        return ReceiveResult::Ok;
    }
    message.resize(kHeaderSize + payload_size);
    return m_socket->recv_until(message.data() + kHeaderSize, payload_size, deadline) == RecvResult::Ok ?
               ReceiveResult::Ok :
               ReceiveResult::Truncated;
}

void TcpTransport::shutdown()
{
    m_socket->shutdown();
}

void TcpTransport::shutdown_write()
{
    std::lock_guard<std::mutex> lock(m_send_mutex);
    m_socket->shutdown_write();
}

bool TcpTransport::wait_writable(std::chrono::milliseconds timeout)
{
    return m_socket->wait_writable(timeout);
}

} // namespace core
