// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tcp/tcp_socket.hpp>

#include <string>

namespace core
{

/*!
 * @brief Refuses an accepted connection with an ERROR message, then closes it. Blocks for up to about 3 s while the
 *        peer sends promptly; a peer that trickles its bytes can add up to 3 s to each of the three reads below,
 *        the time a started message has to arrive whole.
 *
 * Takes over `socket`. For WebSocket the upgrade is completed first (up to 1 s); a peer whose first bytes do not
 * start an HTTP request, such as a tcp:// robot, is refused at once, as is an HTTP request over TCP (a ws:// robot,
 * see TcpTransport::receive). The peer's first message (the HELLO) is read if it arrives within 1 s; then
 * ERROR(`text`) is sent, the stream is half-closed and input is discarded until the peer closes, for up to 1 s, so
 * the peer reads the ERROR instead of a connection reset.
 */
void reject_remote_connection(TcpSocket socket, bool websocket, const std::string& text);

} // namespace core
