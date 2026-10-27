// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tcp/tcp_socket.hpp>

#include <chrono>

namespace core
{

//! TcpSocket with what a Link needs on top: the wait for room to send, the half-close, and stream options that
//! keep unsent data out of the kernel, so latest-wins messages wait in the Link.
class BackpressureTcpSocket final : public TcpSocket
{
public:
    //! Takes over `socket`, a connected stream, and applies the stream options.
    explicit BackpressureTcpSocket(TcpSocket&& socket);

    //! True when the socket polls writable (with TCP_NOTSENT_LOWAT: little unsent data queued).
    bool wait_writable(std::chrono::milliseconds timeout);
    //! Sends end of stream after the bytes already written; receiving continues.
    void shutdown_write();
};

} // namespace core
