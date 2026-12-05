// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/remote_plugin_session/tcp_transport.hpp"

#include "inc/remote_plugin_session/protocol_frame.hpp"

#include <utility>

namespace remote_plugin_session
{

namespace protocol = remote_plugin_protocol;

TcpTransport::TcpTransport(core::TcpSocket socket) : m_socket(std::move(socket))
{
}

bool TcpTransport::send(const uint8_t* frame, size_t size)
{
    return m_socket.send_all(frame, size);
}

ReceiveResult TcpTransport::receive(std::vector<uint8_t>& frame, std::chrono::milliseconds timeout)
{
    frame.resize(protocol::kHeaderSize);
    if (const core::RecvResult first = m_socket.recv_all(frame.data(), 1, timeout); first != core::RecvResult::Ok)
    {
        return first == core::RecvResult::Timeout ? ReceiveResult::Timeout : ReceiveResult::Closed;
    }
    // From its first byte, the whole frame is due within the stall window: a peer that trickles bytes is broken, not
    // quiet.
    const auto deadline = std::chrono::steady_clock::now() + core::kMidReadStall;
    if (m_socket.recv_until(frame.data() + 1, protocol::kHeaderSize - 1, deadline) != core::RecvResult::Ok)
    {
        return ReceiveResult::Closed;
    }

    uint32_t payload_size = 0;
    try
    {
        payload_size = protocol::frame_payload_size(frame);
    }
    catch (const protocol::DecodeError&)
    {
        return ReceiveResult::Malformed;
    }
    frame.resize(protocol::kHeaderSize + payload_size);
    return m_socket.recv_until(frame.data() + protocol::kHeaderSize, payload_size, deadline) == core::RecvResult::Ok ?
               ReceiveResult::Ok :
               ReceiveResult::Closed;
}

void TcpTransport::shutdown()
{
    m_socket.shutdown();
}

std::unique_ptr<ITransport> TcpTransport::accept(core::TcpSocket& listener,
                                                 std::chrono::milliseconds poll,
                                                 std::string* peer)
{
    core::TcpSocket client = listener.accept(poll, peer);
    return client.valid() ? std::make_unique<TcpTransport>(std::move(client)) : nullptr;
}

} // namespace remote_plugin_session
