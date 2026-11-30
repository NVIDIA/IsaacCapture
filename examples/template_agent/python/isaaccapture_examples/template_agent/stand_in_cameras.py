# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional: stand-in cameras, a program that speaks the camera receiver's local socket.

Its camera frames are made up: real clock reads, no picture, no GPU. See the README.
"""

import argparse
import json
import os
import signal
import socket
import threading
import time
from contextlib import suppress
from pathlib import Path

_SIZES = {"cam0": (320, 180), "cam1": (320, 180), "cam2": (640, 360)}
DEFAULT_STREAMS = tuple(
    {"name": name, "width": width, "height": height}  # as `subscribed` lists a stream
    | {"pixel_format": "nv12", "gpu_id": 0, "epoch": 1, "slots": []}  # no GPU memory
    for name, (width, height) in _SIZES.items()
)


def _send(sock: socket.socket, message: dict) -> None:
    sock.sendall(json.dumps(message).encode() + b"\n")


def _greet(reader: socket.socket, streams, readers: list) -> None:
    """Take in a reader that connected: hello, the reader's subscribe, subscribed."""
    try:
        reader.settimeout(1.0)
        _send(reader, {"type": "hello", "version": 2, "owner": "stand_in_cameras"})
        reader.makefile("rb").readline()  # its subscribe; it asks for every stream
        _send(reader, {"type": "subscribed", "version": 2, "streams": list(streams)})
        readers.append(reader)
    except OSError:  # the reader left
        reader.close()


def serve(socket_path, streams=DEFAULT_STREAMS, rate_hz=15.0, stop=None) -> None:
    """Offer `streams` at `socket_path`: one `frame` link message each, `rate_hz` a second."""
    stop = stop or threading.Event()
    path = Path(socket_path)
    if path.is_socket():
        path.unlink()
    server = socket.create_server(str(path), family=socket.AF_UNIX)
    server.setblocking(False)
    readers, number = [], 0  # number: the camera frame's number in its stream
    try:
        while not stop.wait(1.0 / rate_hz):
            with suppress(OSError):  # nobody connected
                _greet(server.accept()[0], streams, readers)
            number += 1
            for stream in streams:
                meta = {"session_id": os.getpid(), "sender_wall_clock": "realtime"}
                meta["sender_tcp_enqueue_ns"] = time.time_ns()  # T2
                meta["receiver_rx_payload_done_mono_ns"] = time.monotonic_ns()  # T3
                frame = {"type": "frame", "stream": stream["name"], "metadata": meta}
                frame |= {"seq": number, "slot": number % max(1, len(stream["slots"]))}
                for reader in list(readers):
                    try:
                        _send(reader, frame)
                    except OSError:  # the reader left
                        readers.remove(reader)
                        reader.close()
    finally:
        for sock in (server, *readers):
            sock.close()
        path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--socket", required=True, metavar="PATH", help="Listen here.")
    stop = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.set())
    serve(parser.parse_args().socket, stop=stop)


if __name__ == "__main__":
    main()
