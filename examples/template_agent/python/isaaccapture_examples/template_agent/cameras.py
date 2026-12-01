# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional: the harness's reader of the camera streamer's receiver.

It speaks the receiver's local socket (one JSON object per line) and maps the receiver's
shared GPU memory in the harness process. Read against examples/camera_streamer at commit
4deef30fd (its ZED sender branch); the README lists the link messages. Nothing of the
camera streamer is imported, and CuPy only where a stream offers GPU memory.
"""

import base64
import json
import logging
import socket
import time
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("isaaccapture.examples.template_agent.cameras")

PROTOCOL_VERSION = 2  # the `version` of the receiver's hello
ANSWER_S = 0.1  # connecting waits this long, in all, for the hello and the subscribed
RETRY_S = 1.0  # between two attempts to reach the receiver
_NO_PICTURE = "Camera frames carry their times but no picture"
_LATE = "Camera frames are left out: they arrive more than %g s after the receiver read them"


@dataclass(frozen=True)
class CameraFrame:
    """One camera frame (one picture of one camera) and its times in whole nanoseconds."""

    name: str  # the receiver's stream name: cam0, cam1, cam2, cam3.left, ...
    source: str  # the receiver's owner text; "stand_in_cameras" for made-up ones
    sender_session: int  # the camera sender's session
    sequence: int  # the camera frame's number in its stream
    sent_camera_wall_ns: int | None  # T2: handed to the sender's TCP queue, wall clock
    received_ws_mono_ns: int  # T3: read whole by the receiver, its monotonic clock
    width: int
    height: int
    pixel_format: str  # "nv12": `height` rows of brightness, then half that of colour
    # The receiver's GPU memory as a CuPy uint8 array, not a copy; None without a picture.
    # Valid until the next newest(); written over, with no lock, five camera frames later.
    gpu: Any

    def times(self) -> dict:
        """What an ACTION says about this camera frame: who offered it, which one, T2, T3."""
        keys = "source sender_session sequence sent_camera_wall_ns received_ws_mono_ns"
        return {key: getattr(self, key) for key in keys.split()}

    def brightness(self) -> float | None:
        """Mean of the brightness plane, from a copy in host memory; None without one."""
        if self.gpu is None or self.pixel_format != "nv12":
            return None
        import cupy

        return float(cupy.asnumpy(self.gpu[: self.height]).mean())


class Cameras:
    """The newest camera frame of each stream the camera receiver offers.

    A stream is the camera frames of one camera or eye; a slot holds one in GPU memory.
    """

    def __init__(self, socket_path, stale_after_s: float = 1.0) -> None:
        self._path = str(socket_path)
        self._stale_ns = round(stale_after_s * 1e9)
        self._sock: socket.socket | None = None
        self._buffer = b""
        self._owner = ""  # the receiver's name for itself; empty while none is read
        self._streams: dict[str, dict] = {}  # by name: what the receiver lists of it
        self._arrays: dict[tuple[str, int], Any] = {}  # by (name, slot): GPU memory
        self._pointers: dict[str, list[int]] = {}  # by name: the memory to close again
        self._newest: dict[str, CameraFrame] = {}
        self._gpu_failed = False
        self._next_try = 0.0
        self._said: set[str] = set()

    def newest(self) -> dict[str, CameraFrame]:
        """Each stream's newest camera frame that is not stale; never raises or waits."""
        try:
            if self._sock is None:
                if time.monotonic() < self._next_try:
                    return {}
                self._next_try = time.monotonic() + RETRY_S
                self._connect()
            for message in self._arrived():
                self._take(message)
            oldest_ns = time.monotonic_ns() - self._stale_ns
            newest = sorted(self._newest.items())
            return {n: f for n, f in newest if f.received_ws_mono_ns >= oldest_ns}
        except Exception as error:  # no receiver, one that left, another protocol
            if self._owner:
                self._said.clear()
            self.close()
            reason = error if isinstance(error, (OSError, ValueError)) else repr(error)
            self._say(f"Running without camera frames: {reason}")
            return {}

    def close(self) -> None:
        """Close the socket and every piece of GPU memory that was mapped."""
        if self._sock is not None:
            self._sock.close()
        self._sock, self._buffer, self._owner, self._gpu_failed = None, b"", "", False
        for name in list(self._streams):
            self._drop(name)

    def _connect(self) -> None:
        deadline = time.monotonic() + ANSWER_S
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.settimeout(ANSWER_S)
        try:
            self._sock.connect(self._path)
        except OSError as error:
            raise OSError(f"no camera receiver at {self._path} ({error})") from None
        hello = self._answer(deadline)
        if hello.get("type") != "hello" or hello.get("version") != PROTOCOL_VERSION:
            raise ValueError(f"the receiver's hello is not version {PROTOCOL_VERSION}")
        self._sock.sendall(b'{"type":"subscribe","streams":[]}\n')  # every stream
        answer = self._answer(deadline)
        if answer.get("type") != "subscribed":
            raise ValueError(f"the receiver refused: {answer.get('error', answer)}")
        self._sock.setblocking(False)
        self._owner = str(hello.get("owner", "a camera receiver"))
        self._said.clear()
        self._follow(answer.get("streams", []))

    def _answer(self, deadline: float) -> dict:
        """The receiver's next link message while connecting, waited for until `deadline`."""
        try:
            while b"\n" not in self._buffer:
                self._sock.settimeout(max(deadline - time.monotonic(), 0.001))
                self._receive()
        except TimeoutError:
            raise OSError(f"the receiver did not answer within {ANSWER_S} s") from None
        line, _, self._buffer = self._buffer.partition(b"\n")
        return json.loads(line)

    def _arrived(self) -> list[dict]:
        """Every link message that has arrived, without waiting."""
        try:
            while True:
                self._receive()
        except BlockingIOError:
            pass
        *lines, self._buffer = self._buffer.split(b"\n")
        return [json.loads(line) for line in lines]

    def _receive(self) -> None:
        chunk = self._sock.recv(65536)
        if not chunk:
            raise OSError("the camera receiver closed its socket")
        self._buffer += chunk

    def _take(self, message: dict) -> None:
        name = str(message.get("stream"))
        if message.get("type") == "streams":  # the sender came back with other cameras
            self._follow(message.get("streams", []))
        elif message.get("type") == "frame" and name in self._streams:
            stream, metadata = self._streams[name], message["metadata"]
            received_ns = int(metadata["receiver_rx_payload_done_mono_ns"])  # T3
            if time.monotonic_ns() - received_ns > self._stale_ns:  # stale on arrival
                self._say(_LATE % (self._stale_ns / 1e9))
            # T2 is a time of day only when the sender stamped it on its wall clock.
            realtime = metadata.get("sender_wall_clock") == "realtime"
            sent_ns = int(metadata["sender_tcp_enqueue_ns"]) if realtime else None
            self._newest[name] = CameraFrame(
                name=name,
                source=self._owner,
                sender_session=int(metadata["session_id"]),
                sequence=int(message["seq"]),
                sent_camera_wall_ns=sent_ns,
                received_ws_mono_ns=received_ns,
                width=int(stream["width"]),
                height=int(stream["height"]),
                pixel_format=str(stream["pixel_format"]),
                gpu=self._arrays.get((name, int(message["slot"]))),
            )

    def _follow(self, streams: list[dict]) -> None:
        """Keep to the receiver's streams; another epoch means it made a stream again."""
        listed = {str(stream["name"]): stream for stream in streams}
        for name, known in list(self._streams.items()):
            if name not in listed or listed[name].get("epoch") != known.get("epoch"):
                self._drop(name)
        for name, stream in listed.items():
            if name not in self._streams:
                if stream.get("slots") and not self._gpu_failed:
                    self._map(name, stream)
                self._streams[name] = stream
        bare = ", ".join(name for name, s in listed.items() if not s.get("slots"))
        if bare:
            self._say(f"{_NO_PICTURE}: no GPU memory is offered for {bare}")
        sizes = ", ".join(f"{n} {s['width']}x{s['height']}" for n, s in listed.items())
        formats = ", ".join(sorted({str(s["pixel_format"]) for s in listed.values()}))
        offered = f"{sizes} ({formats})" if sizes else "no stream yet"
        self._say(f"Reading camera frames from {self._owner}: {offered}")

    def _map(self, name: str, stream: dict) -> None:
        """Map each slot of one stream; the arrays are the receiver's GPU memory."""
        try:
            import cupy  # needs the receiver's GPU

            runtime = cupy.cuda.runtime
            with cupy.cuda.Device(int(stream.get("gpu_id", 0))):
                for slot in stream["slots"]:
                    handle = base64.b64decode(slot["handle"])
                    lazy = runtime.cudaIpcMemLazyEnablePeerAccess
                    pointer = runtime.ipcOpenMemHandle(handle, lazy)
                    self._pointers.setdefault(name, []).append(pointer)
                    memory = cupy.cuda.UnownedMemory(pointer, int(slot["nbytes"]), self)
                    memptr = cupy.cuda.MemoryPointer(memory, 0)
                    shape, strides = tuple(slot["shape"]), tuple(slot["strides"])
                    array = cupy.ndarray(shape, cupy.uint8, memptr, strides)
                    self._arrays[(name, int(slot["slot"]))] = array
        except Exception as error:  # no CuPy, no GPU, another GPU than the receiver's
            self._gpu_failed = True  # not tried again on this connection
            self._drop(name)
            self._say(f"{_NO_PICTURE}: {error}")

    def _drop(self, name: str) -> None:
        self._streams.pop(name, None)
        self._newest.pop(name, None)
        for key in [key for key in self._arrays if key[0] == name]:
            del self._arrays[key]
        for pointer in self._pointers.pop(name, []):
            try:
                import cupy

                cupy.cuda.runtime.ipcCloseMemHandle(pointer)
            except Exception:
                logger.debug("GPU memory of %s was not closed", name, exc_info=True)

    def _say(self, text: str) -> None:
        """Log a line once: again only after the receiver was reached or lost."""
        if text not in self._said:
            self._said.add(text)
            logger.info("%s", text)
