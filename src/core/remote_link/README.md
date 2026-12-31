<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Remote link

Use a `Link` to exchange messages between two peers over TCP or WebSocket on
Linux. Each peer owns a transport and runs a sender and a receiver. The link
does not require an OpenXR runtime.

Build and run the loopback tests from the repository root with a configured
build directory and tests enabled.

```bash
cmake --build build --target remote_link_tests transport_tcp_tests
ctest --test-dir build -L '^(remote_link|transport_tcp)$' --output-on-failure --no-tests=error
```

The tests connect local peers, delay reads to fill a socket and close a link
while a peer is waiting. They cover both transports.

## Message delivery

[Link](cpp/inc/remote_link/link.hpp) accepts a payload and a message type.
It prepends a [24-byte header](cpp/inc/remote_link/message_header.hpp) and
stamps the sender's monotonic time immediately before sending. A payload can
contain up to 16 MiB. The link handles heartbeats, pings and pongs
internally. For other messages it calls the handler on the receive thread
with one complete message. The handler must return promptly.

Both send methods return `true` when the local link queues the message.
Delivery to the peer is asynchronous. A closing or dead link returns
`false` for a new message.

- Use `send_reliable()` for messages that must arrive in order. The link
  closes and the call returns `false` if the pending reliable queue would
  exceed its byte limit. The default is 64 MiB.
- Use `send_latest()` for updates that can replace a pending update of the
  same type. A caller can supply a merge function to retain parts of both.
  A pending update waits for earlier reliable messages and a writable
  transport. An update already being sent cannot be replaced.
- Use `flush_latest()` to move a pending update of one type into the
  reliable queue before sending a new setup. The call returns without
  waiting for delivery. Other types remain replaceable.

[The transport](cpp/inc/remote_link/transport.hpp) handles framing. A receive
timeout before a message starts lets the receiver check the link again. A
message cut short or stalled after it starts ends the link. Both transports
use `BackpressureTcpSocket` to wait for space and close the write side while
the read side remains open.

Once a send starts, the socket has three seconds to write the whole
message. Partial writes do not restart the timer. The receiver has three
seconds from the first byte to read the rest of the message, including
all WebSocket fragments. Either deadline can end the link even while
bytes are moving. Choose a message size that fits the sustained data rate
of the connection.

## Timing and shutdown

The link sends a heartbeat when it has nothing else to send. A peer that
stops sending eventually times out. A heartbeat only confirms the peer is
connected. Check the age of the samples separately. See `LinkOptions` for the intervals and
when the timeout starts. Enable `send_pings` to estimate the round-trip time
and the difference between the clocks. Add the estimated offset to a peer
timestamp to express it on the local clock. Check `ClockEstimate::valid`
before using the estimate and `two_way` before using the round-trip time.

`close()` gives queued reliable messages a bounded time to drain and stops
both threads. A closed link stays closed. Check `close_reason()` and create
a new link to connect again.
