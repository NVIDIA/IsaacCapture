// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/remote_link/websocket_transport.hpp"

#include "backpressure_tcp_socket.hpp"
#include "inc/remote_link/message_header.hpp"
#include "ws_handshake.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace core
{

namespace
{

using remote_link_detail::base64;
using remote_link_detail::websocket_accept_key;

// A link message, a control frame or an HTTP head is due whole within this time of its first byte, as in TcpTransport.
constexpr std::chrono::milliseconds kStall = kMidReadStall;
constexpr size_t kMaxHttpHead = 8192;
constexpr uint64_t kMaxMessage = kHeaderSize + kMaxPayloadSize;

constexpr uint8_t kContinuation = 0x0;
constexpr uint8_t kBinary = 0x2;
constexpr uint8_t kClose = 0x8;
constexpr uint8_t kPing = 0x9;
constexpr uint8_t kPong = 0xA;

std::string lower(std::string text)
{
    std::transform(
        text.begin(), text.end(), text.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

std::string_view trim(std::string_view text)
{
    const size_t first = text.find_first_not_of(" \t");
    return first == std::string_view::npos ? std::string_view{} :
                                             text.substr(first, text.find_last_not_of(" \t") - first + 1);
}

struct HttpHead
{
    std::string start_line;
    std::multimap<std::string, std::string> headers; //!< lowercase names, trimmed values
};

bool parse_http_head(const std::string& text, HttpHead& head)
{
    size_t begin = text.find("\r\n");
    head.start_line = text.substr(0, begin);
    for (begin += 2; begin < text.size() - 2;)
    {
        const size_t end = text.find("\r\n", begin);
        const std::string line = text.substr(begin, end - begin);
        begin = end + 2;
        const size_t colon = line.find(':');
        if (colon == std::string::npos)
        {
            return false;
        }
        head.headers.emplace(lower(line.substr(0, colon)), trim(std::string_view(line).substr(colon + 1)));
    }
    return true;
}

// Sec-WebSocket-Key, Sec-WebSocket-Accept and the requested version must each occur exactly once.
std::string header_value(const HttpHead& head, const std::string& name)
{
    return head.headers.count(name) == 1 ? head.headers.find(name)->second : "";
}

bool has_token(const HttpHead& head, const std::string& name, std::string_view token)
{
    const auto [first, last] = head.headers.equal_range(name);
    for (auto it = first; it != last; ++it)
    {
        std::istringstream values(lower(it->second));
        for (std::string value; std::getline(values, value, ',');)
        {
            if (trim(value) == token)
            {
                return true;
            }
        }
    }
    return false;
}

bool has_upgrade_headers(const HttpHead& head)
{
    return has_token(head, "upgrade", "websocket") && has_token(head, "connection", "upgrade");
}

bool send_text(TcpSocket& socket, const std::string& text)
{
    return socket.send_all(reinterpret_cast<const uint8_t*>(text.data()), text.size());
}

bool starts_with(const std::string& text, const std::string& prefix)
{
    return text.rfind(prefix, 0) == 0;
}

} // namespace

RemoteAddress parse_remote(const std::string& text)
{
    if (starts_with(text, "wss://"))
    {
        throw std::invalid_argument(
            "wss:// is not supported yet; use ws:// through an encrypted tunnel (VPN, SSH or stunnel) between the "
            "two machines");
    }
    RemoteAddress remote;
    std::string authority = text;
    uint16_t default_port = kDefaultTcpPort;
    if (starts_with(text, "ws://"))
    {
        remote.websocket = true;
        default_port = kDefaultWebSocketPort;
        authority = text.substr(5);
        const size_t slash = authority.find('/');
        if (slash != std::string::npos)
        {
            remote.path = authority.substr(slash);
            authority.resize(slash);
        }
    }
    else if (starts_with(text, "tcp://"))
    {
        authority = text.substr(6);
    }
    else if (text.find("://") != std::string::npos)
    {
        throw std::invalid_argument("unsupported scheme in '" + text + "'; use tcp:// or ws://");
    }
    if (!remote.websocket && authority.find('/') != std::string::npos)
    {
        throw std::invalid_argument("a TCP endpoint takes no path: '" + text + "'");
    }
    remote.endpoint = parse_endpoint(authority, default_port);
    return remote;
}

std::unique_ptr<ITransport> connect_transport(const RemoteAddress& remote, std::chrono::milliseconds timeout)
{
    const bool bounded = timeout.count() >= 0;
    const auto deadline = std::chrono::steady_clock::now() + (bounded ? timeout : std::chrono::milliseconds{ 0 });
    TcpSocket socket = connect_tcp(remote.endpoint, timeout);
    if (!remote.websocket)
    {
        return std::make_unique<TcpTransport>(std::move(socket));
    }
    const auto remaining =
        bounded ? std::max(std::chrono::milliseconds{ 1 }, std::chrono::duration_cast<std::chrono::milliseconds>(
                                                               deadline - std::chrono::steady_clock::now())) :
                  timeout;
    return std::make_unique<WebSocketTransport>(
        std::move(socket), WebSocketTransport::Role::Client, endpoint_text(remote.endpoint), remote.path, remaining);
}

std::unique_ptr<ITransport> adopt_transport(TcpSocket socket, bool websocket)
{
    if (!websocket)
    {
        return std::make_unique<TcpTransport>(std::move(socket));
    }
    return std::make_unique<WebSocketTransport>(std::move(socket), WebSocketTransport::Role::Server);
}

WebSocketTransport::~WebSocketTransport() = default;

WebSocketTransport::WebSocketTransport(TcpSocket socket, Role role, NoUpgradeYet)
    : m_socket(std::make_unique<BackpressureTcpSocket>(std::move(socket))),
      m_role(role),
      m_mask_rng(std::random_device{}())
{
}

WebSocketTransport::WebSocketTransport(
    TcpSocket socket, Role role, const std::string& host, const std::string& path, std::chrono::milliseconds timeout)
    : WebSocketTransport(std::move(socket), role, NoUpgradeYet{})
{
    if (role == Role::Server)
    {
        return;
    }
    send_upgrade_request(host, path);
    if (!wait_upgraded(timeout))
    {
        throw std::runtime_error(m_upgrade_where + ": no valid HTTP response");
    }
}

std::unique_ptr<WebSocketTransport> WebSocketTransport::start_client(TcpSocket socket, const RemoteAddress& remote)
{
    std::unique_ptr<WebSocketTransport> transport(new WebSocketTransport(std::move(socket), Role::Client, NoUpgradeYet{}));
    transport->send_upgrade_request(endpoint_text(remote.endpoint), remote.path);
    return transport;
}

void WebSocketTransport::send_upgrade_request(const std::string& host, const std::string& path)
{
    std::array<uint8_t, 16> nonce{};
    std::generate(nonce.begin(), nonce.end(), [this] { return static_cast<uint8_t>(m_mask_rng()); });
    const std::string key = base64(nonce.data(), nonce.size());
    const std::string request = "GET " + path + " HTTP/1.1\r\nHost: " + host +
                                "\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: " + key +
                                "\r\nSec-WebSocket-Version: 13\r\n\r\n";
    // TeleopSession raises errors starting "WebSocket upgrade to " at once (_remote.py), and connects again after a
    // PeerClosedError.
    m_upgrade_where = "WebSocket upgrade to " + host + path;
    m_upgrade_accept = websocket_accept_key(key);
    if (!send_text(*m_socket, request))
    {
        throw PeerClosedError(m_upgrade_where + ": send failed");
    }
}

// Stop at the blank line so any buffered WebSocket frames remain on the socket.
ReceiveResult WebSocketTransport::read_http_head(std::chrono::milliseconds timeout)
{
    using Clock = std::chrono::steady_clock;
    const std::string_view prefix = m_role == Role::Client ? "HTTP/" : "GET ";
    // Only clients poll across a partial upgrade. A server finishes the request in the first read.
    const auto poll_deadline =
        m_role == Role::Client && timeout.count() >= 0 ? Clock::now() + timeout : Clock::time_point::max();
    while (!m_upgrade_head.ends_with("\r\n\r\n"))
    {
        if (m_upgrade_head.size() >= kMaxHttpHead)
        {
            return ReceiveResult::Malformed;
        }
        auto wait = timeout;
        if (!m_upgrade_head.empty())
        {
            const auto now = Clock::now();
            if (now >= m_upgrade_deadline)
            {
                return ReceiveResult::Closed;
            }
            // A zero timeout still checks buffered bytes. A positive poll must yield even if bytes keep coming.
            if (timeout.count() > 0 && now >= poll_deadline)
            {
                return ReceiveResult::Timeout;
            }
            wait = std::max(std::chrono::milliseconds{ 0 }, std::chrono::ceil<std::chrono::milliseconds>(
                                                                std::min(poll_deadline, m_upgrade_deadline) - now));
        }
        uint8_t byte = 0;
        const RecvResult result = m_socket->recv_all(&byte, 1, wait);
        if (result != RecvResult::Ok)
        {
            const bool poll_expired = m_upgrade_head.empty() || poll_deadline < m_upgrade_deadline;
            return result == RecvResult::Timeout && poll_expired ? ReceiveResult::Timeout : ReceiveResult::Closed;
        }
        if (m_upgrade_head.empty())
        {
            m_upgrade_deadline = Clock::now() + kStall;
        }
        m_upgrade_head.push_back(static_cast<char>(byte));
        if (m_upgrade_head.size() <= prefix.size() && !prefix.starts_with(m_upgrade_head))
        {
            return ReceiveResult::Malformed;
        }
    }
    return ReceiveResult::Ok;
}

bool WebSocketTransport::wait_upgraded(std::chrono::milliseconds timeout)
{
    if (m_role != Role::Client)
    {
        throw std::logic_error("WebSocketTransport::wait_upgraded is for clients");
    }
    if (m_open.load())
    {
        return true;
    }
    HttpHead response;
    const ReceiveResult result = read_http_head(timeout);
    if (result == ReceiveResult::Timeout)
    {
        return false;
    }
    if (result == ReceiveResult::Closed && m_upgrade_head.empty())
    {
        throw PeerClosedError(m_upgrade_where + ": connection closed before the answer");
    }
    if (result != ReceiveResult::Ok || !parse_http_head(m_upgrade_head, response))
    {
        throw std::runtime_error(m_upgrade_where + ": no valid HTTP response");
    }
    if (!starts_with(response.start_line, "HTTP/1.1 101 "))
    {
        throw std::runtime_error(m_upgrade_where + " refused: " + response.start_line);
    }
    if (!has_upgrade_headers(response))
    {
        throw std::runtime_error(m_upgrade_where + ": invalid Upgrade or Connection header");
    }
    if (header_value(response, "sec-websocket-accept") != m_upgrade_accept)
    {
        throw std::runtime_error(m_upgrade_where + ": wrong Sec-WebSocket-Accept");
    }
    m_open = true;
    return true;
}

ReceiveResult WebSocketTransport::accept_upgrade(std::chrono::milliseconds timeout)
{
    HttpHead request;
    const ReceiveResult result = read_http_head(timeout);
    if (result == ReceiveResult::Timeout || result == ReceiveResult::Closed)
    {
        return result;
    }
    if (result != ReceiveResult::Ok || !parse_http_head(m_upgrade_head, request) || !has_upgrade_headers(request) ||
        header_value(request, "sec-websocket-version") != "13" || header_value(request, "sec-websocket-key").empty())
    {
        send_text(*m_socket, "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        m_socket->shutdown();
        return ReceiveResult::Malformed;
    }
    const std::string response =
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " +
        websocket_accept_key(header_value(request, "sec-websocket-key")) + "\r\n\r\n";
    if (!send_text(*m_socket, response))
    {
        return ReceiveResult::Closed;
    }
    m_open = true;
    return ReceiveResult::Ok;
}

ReceiveResult WebSocketTransport::wait_ready(std::chrono::milliseconds timeout)
{
    if (m_open.load())
    {
        return ReceiveResult::Ok;
    }
    if (m_role == Role::Server)
    {
        return accept_upgrade(timeout);
    }
    try
    {
        return wait_upgraded(timeout) ? ReceiveResult::Ok : ReceiveResult::Timeout;
    }
    catch (const PeerClosedError&)
    {
        return ReceiveResult::Closed;
    }
    catch (const std::runtime_error&)
    {
        return ReceiveResult::Malformed;
    }
}

bool WebSocketTransport::send(const uint8_t* message, size_t size)
{
    return m_open.load() && send_frame(kBinary, message, size);
}

bool WebSocketTransport::wait_writable(std::chrono::milliseconds timeout)
{
    return m_open.load() && m_socket->wait_writable(timeout);
}

void WebSocketTransport::shutdown()
{
    m_socket->shutdown();
}

void WebSocketTransport::shutdown_write()
{
    std::lock_guard<std::mutex> lock(m_send_mutex);
    m_write_closed = true;
    m_socket->shutdown_write();
}

bool WebSocketTransport::send_frame(uint8_t opcode, const uint8_t* data, size_t size)
{
    std::lock_guard<std::mutex> lock(m_send_mutex);
    if (m_write_closed)
    {
        // Skip control replies while draining input. A failed write would shut down both directions.
        return opcode == kPong || opcode == kClose;
    }
    std::vector<uint8_t>& out = m_send_buffer;
    out.assign(1, static_cast<uint8_t>(0x80 | opcode)); // FIN: never fragmented on send
    const uint8_t mask_bit = m_role == Role::Client ? 0x80 : 0x00;
    if (size < 126)
    {
        out.push_back(static_cast<uint8_t>(mask_bit | size));
    }
    else
    {
        const int length_bytes = size <= 0xFFFF ? 2 : 8;
        out.push_back(static_cast<uint8_t>(mask_bit | (length_bytes == 2 ? 126 : 127)));
        for (int i = length_bytes - 1; i >= 0; --i)
        {
            out.push_back(static_cast<uint8_t>(static_cast<uint64_t>(size) >> (8 * i)));
        }
    }
    std::array<uint8_t, 4> mask{};
    if (mask_bit != 0)
    {
        const uint32_t key = static_cast<uint32_t>(m_mask_rng());
        mask = { static_cast<uint8_t>(key >> 24), static_cast<uint8_t>(key >> 16), static_cast<uint8_t>(key >> 8),
                 static_cast<uint8_t>(key) };
        out.insert(out.end(), mask.begin(), mask.end());
    }
    const size_t payload_at = out.size();
    out.insert(out.end(), data, data + size);
    if (mask_bit != 0)
    {
        for (size_t i = 0; i < size; ++i)
        {
            out[payload_at + i] ^= mask[i % 4];
        }
    }
    const bool sent = m_socket->send_all(out.data(), out.size());
    if (!sent || opcode == kClose)
    {
        // No sender may follow the CLOSE reply or a partially written frame.
        m_write_closed = true;
        m_socket->shutdown();
    }
    return sent;
}

ReceiveResult WebSocketTransport::receive(std::vector<uint8_t>& message, std::chrono::milliseconds first_byte_timeout)
{
    const auto deadline = std::chrono::steady_clock::now() + first_byte_timeout;
    if (!m_open.load())
    {
        const ReceiveResult upgraded = wait_ready(first_byte_timeout);
        if (upgraded != ReceiveResult::Ok)
        {
            return upgraded;
        }
    }
    message.clear();
    bool in_message = false;
    // One deadline from the first byte of a message to its last, across its WebSocket frames and any control frame
    // between them; a control frame outside a message has its own.
    std::chrono::steady_clock::time_point stall_deadline;
    while (true)
    {
        uint8_t head[2];
        if (in_message)
        {
            if (m_socket->recv_until(head, 1, stall_deadline) != RecvResult::Ok)
            {
                return ReceiveResult::Truncated;
            }
        }
        else
        {
            // The caller's timeout covers the wait for a message to start (WebSocket control frames included).
            const auto remaining =
                std::max(std::chrono::milliseconds{ 0 },
                         std::chrono::ceil<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()));
            // The first byte on its own, so that a WebSocket frame cut off after it is Truncated, not Closed.
            const RecvResult first = m_socket->recv_all(head, 1, remaining);
            if (first != RecvResult::Ok)
            {
                return first == RecvResult::Timeout ? ReceiveResult::Timeout : ReceiveResult::Closed;
            }
            stall_deadline = std::chrono::steady_clock::now() + kStall;
        }
        if (m_socket->recv_until(head + 1, 1, stall_deadline) != RecvResult::Ok)
        {
            return ReceiveResult::Truncated;
        }
        const bool fin = (head[0] & 0x80) != 0;
        const uint8_t opcode = head[0] & 0x0F;
        const bool masked = (head[1] & 0x80) != 0;
        const bool control = (opcode & 0x08) != 0;
        uint64_t length = head[1] & 0x7F;
        // RSV bits need an extension we never negotiate; clients must mask and servers must not.
        if ((head[0] & 0x70) != 0 || masked != (m_role == Role::Server))
        {
            return ReceiveResult::Malformed;
        }
        if (length >= 126)
        {
            std::array<uint8_t, 8> ext{};
            const size_t ext_size = length == 126 ? 2 : 8;
            if (m_socket->recv_until(ext.data(), ext_size, stall_deadline) != RecvResult::Ok)
            {
                return ReceiveResult::Truncated;
            }
            length = 0;
            for (size_t i = 0; i < ext_size; ++i)
            {
                length = (length << 8) | ext[i];
            }
        }
        std::array<uint8_t, 4> mask{};
        if (masked && m_socket->recv_until(mask.data(), mask.size(), stall_deadline) != RecvResult::Ok)
        {
            return ReceiveResult::Truncated;
        }

        std::vector<uint8_t> control_payload;
        uint8_t* dest = nullptr;
        if (control)
        {
            if (!fin || length > 125)
            {
                return ReceiveResult::Malformed;
            }
            control_payload.resize(static_cast<size_t>(length));
            dest = control_payload.data();
        }
        else
        {
            // WebSocket text frames, unknown opcodes and broken fragmentation.
            if (opcode != (in_message ? kContinuation : kBinary))
            {
                return ReceiveResult::Malformed;
            }
            if (length > kMaxMessage - message.size())
            {
                return ReceiveResult::Malformed;
            }
            const size_t offset = message.size();
            message.resize(offset + static_cast<size_t>(length));
            dest = message.data() + offset;
        }
        if (length > 0 && m_socket->recv_until(dest, static_cast<size_t>(length), stall_deadline) != RecvResult::Ok)
        {
            return ReceiveResult::Truncated;
        }
        for (size_t i = 0; masked && i < length; ++i)
        {
            dest[i] ^= mask[i % 4];
        }

        if (opcode == kPing || opcode == kPong)
        {
            if (opcode == kPing && !send_frame(kPong, control_payload.data(), control_payload.size()))
            {
                return in_message ? ReceiveResult::Truncated : ReceiveResult::Closed;
            }
            // Even a zero-time poll can read buffered control frames indefinitely.
            if (!in_message && std::chrono::steady_clock::now() >= deadline)
            {
                return ReceiveResult::Timeout;
            }
            continue;
        }
        if (opcode == kClose)
        {
            // Echo the status code, then report the peer gone.
            send_frame(kClose, control_payload.data(), std::min<size_t>(control_payload.size(), 2));
            return in_message ? ReceiveResult::Truncated : ReceiveResult::Closed;
        }
        if (control)
        {
            return ReceiveResult::Malformed; // reserved control opcodes
        }
        in_message = !fin;
        if (in_message)
        {
            continue;
        }
        if (message.size() < kHeaderSize)
        {
            return ReceiveResult::Malformed;
        }
        try
        {
            return message.size() == kHeaderSize + decode_header(message.data()).payload_size ? ReceiveResult::Ok :
                                                                                                ReceiveResult::Malformed;
        }
        catch (const LinkMessageDecodeError&)
        {
            return ReceiveResult::Malformed;
        }
    }
}

} // namespace core
