# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The action connection: the app's own TCP connection from the harness to the robot app.

Isaac Capture carries no action, so nothing here calls it. A link message is one message on
a connection: here one line of JSON; the only kind is the ACTION (the README lists its keys).
A transport of your own keeps what the two loops import, `LineLink` with `send()`, `newest()`
and `close()`, and `input_ages()`; the loops dial and accept a TCP socket for `LineLink`.
"""

import json
import select
import socket

# newest() keeps at most this many unread bytes; a longer line is not an ACTION.
MAX_LINE_BYTES = 1 << 20


class LineLink:
    """One line of JSON per link message over a connected TCP socket."""

    def __init__(self, sock: socket.socket) -> None:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(0.2)
        self._sock = sock
        self._buffer = b""

    def send(self, message: dict) -> None:
        """Raises OSError when the peer left or does not take the link message within 0.2 s."""
        self._sock.sendall(json.dumps(message, separators=(",", ":")).encode() + b"\n")

    def newest(self) -> dict | None:
        """The newest whole link message that has arrived, without waiting; None for none.

        Raises OSError when the peer left, and ValueError for a line that is not JSON and
        for too many unread bytes. One call reads at most 32 times, so no peer can hold it.
        """
        for _ in range(32):
            if not select.select([self._sock], [], [], 0.0)[0]:
                break
            chunk = self._sock.recv(65536)
            if not chunk:
                raise ConnectionError("the peer closed the connection")
            self._buffer += chunk
            if len(self._buffer) > MAX_LINE_BYTES:
                raise ValueError("too many unread bytes: the peer sends too much")
        *lines, self._buffer = self._buffer.split(b"\n")
        return json.loads(lines[-1]) if lines else None

    def close(self) -> None:
        self._sock.close()


def input_ages(action: dict, now_mono_ns: int, now_wall_ns: int) -> dict[str, float]:
    """How old the inputs of an ACTION are, in seconds, when the robot app takes it.

    `now_mono_ns` and `now_wall_ns` are the robot machine's monotonic and wall clocks.
    `*_age_s`: since the input was sent, on the sending machine's own clock. `*_wait_s`: how
    long the input lay on the workstation before the ACTION was sent. `down_s`: the ACTION's
    way down; it compares the wall clocks of two machines, so it needs chrony.
    Raises KeyError or TypeError for an ACTION without these times.
    """
    state = action["state"]
    sent_mono_ns = action["sent_ws_mono_ns"]
    ages = {
        "state_age_s": (now_mono_ns - state["sent_robot_mono_ns"]) / 1e9,
        "state_wait_s": (sent_mono_ns - state["received_ws_mono_ns"]) / 1e9,
    }
    for name, frame in action["cameras"].items():
        # The send time is None for a camera sender without a wall clock.
        if frame["sent_camera_wall_ns"] is not None:
            ages[f"{name}_age_s"] = (now_wall_ns - frame["sent_camera_wall_ns"]) / 1e9
        ages[f"{name}_wait_s"] = (sent_mono_ns - frame["received_ws_mono_ns"]) / 1e9
    ages["down_s"] = (now_wall_ns - action["sent_ws_wall_ns"]) / 1e9
    return ages
