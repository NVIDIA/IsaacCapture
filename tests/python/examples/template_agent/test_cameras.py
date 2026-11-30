# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The camera part of examples/template_agent: no camera, no GPU, no camera streamer."""

import base64
import contextlib
import itertools
import json
import logging
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from isaaccapture_examples.template_agent import cameras, harness, stand_in_cameras
from isaaccapture_examples.template_agent.cameras import Cameras

HELLO = {"type": "hello", "version": 2, "owner": "played_receiver"}
LATE = "Camera frames are left out: they arrive more than "
NO_FRAMES = "Running without camera frames: "
NO_PICTURE = "Camera frames carry their times but no picture: "
READING = "Reading camera frames from "
# What an ACTION says about a camera frame, by the names of the ACTION's keys.
TIMES = "source sender_session sequence sent_camera_wall_ns received_ws_mono_ns".split()


@pytest.fixture
def socket_path():
    """A socket path in a short folder: a Unix socket path holds about a hundred bytes."""
    with tempfile.TemporaryDirectory(prefix="ta_") as folder:
        yield Path(folder) / "cameras.sock"


@pytest.fixture
def said(caplog):
    """The reader's log lines that begin with a given text, without that text."""
    caplog.set_level(logging.INFO, logger=cameras.logger.name)
    return lambda head: [t[len(head) :] for t in caplog.messages if t.startswith(head)]


def read(reader, done=None, timeout_s=5.0):
    """Call newest() every 20 ms until `done(frames)` holds; by default until connected."""
    done = done or (lambda frames: reader._owner)
    end = time.monotonic() + timeout_s
    while True:
        frames = reader.newest()
        if done(frames) or time.monotonic() > end:
            return frames
        time.sleep(0.02)


@contextlib.contextmanager
def stand_in(path, streams=stand_in_cameras.DEFAULT_STREAMS):
    """Run the stand-in cameras in a thread, at 30 camera frames a second each."""
    stop = threading.Event()
    arguments = (path, streams, 30.0, stop)
    thread = threading.Thread(target=stand_in_cameras.serve, args=arguments)
    thread.start()
    while thread.is_alive() and not path.is_socket():
        time.sleep(0.005)
    try:
        yield
    finally:
        stop.set()
        thread.join(5)
        assert not thread.is_alive()


@contextlib.contextmanager
def receiver(path, answer, hello=HELLO):
    """Play a camera receiver: a reader gets `hello`, and `answer` to its subscribe.

    Yields a function that sends link messages to the newest reader. With `hello=None`
    the receiver accepts and says nothing.
    """
    server = socket.create_server(str(path), family=socket.AF_UNIX)
    readers = []

    def send(*messages):
        text = "".join(json.dumps(message) + "\n" for message in messages)
        readers[-1].sendall(text.encode())

    def greet():
        with contextlib.suppress(OSError):  # the reader left, or the test ended
            while True:
                readers.append(server.accept()[0])
                readers[-1].settimeout(2.0)  # the camera receiver's limit for a send
                if hello is not None:
                    send(hello)
                    heard = json.loads(readers[-1].makefile().readline() or "{}")
                    if heard == {"type": "subscribe", "streams": []}:
                        send(answer)

    thread = threading.Thread(target=greet)
    thread.start()
    try:
        yield send
    finally:
        server.shutdown(socket.SHUT_RDWR)  # wakes the accept
        thread.join(5)
        for sock in (server, *readers):
            sock.close()
        path.unlink()
        assert not thread.is_alive()


def stream(name, width=320, height=180, epoch=1, slots=()):
    """One stream as a `subscribed` or `streams` link message lists it."""
    listed = {"name": name, "width": width, "height": height, "slots": list(slots)}
    listed |= {"pixel_format": "nv12", "gpu_id": 0}
    return listed if epoch is None else {**listed, "epoch": epoch}


def streams(kind, *listed):
    return {"type": kind, "version": 2, "streams": list(listed)}


def frame(name, seq, slot=0, clock="realtime"):
    """A `frame` link message: T2 is 1000 + seq, T3 is this machine's monotonic clock."""
    metadata = {"session_id": 7, "sender_wall_clock": clock}
    metadata |= {"sender_tcp_enqueue_ns": 1000 + seq}
    metadata |= {"receiver_rx_payload_done_mono_ns": time.monotonic_ns()}
    message = {"type": "frame", "stream": name, "slot": slot, "slot_generation": 1}
    return message | {"seq": seq, "timestamp_ns": 0, "metadata": metadata}


@pytest.mark.parametrize("count", [3, 1, 0])
def test_three_one_and_no_cameras(socket_path, said, monkeypatch, count):
    monkeypatch.setitem(sys.modules, "cupy", None)  # an import of cupy would raise
    offered = stand_in_cameras.DEFAULT_STREAMS[:count]
    names = [listed["name"] for listed in offered]
    reader = Cameras(socket_path)
    wall_ns, mono_ns = time.time_ns(), time.monotonic_ns()
    with stand_in(socket_path, offered):
        first = read(reader, lambda frames: len(frames) == count and reader._owner)
        time.sleep(0.2)  # some more camera frames of each camera
        frames = reader.newest()
        assert list(first) == list(frames) == names
        for listed in offered:
            got = frames[listed["name"]]
            assert got.sequence > first[got.name].sequence  # the newest, not the first
            assert (got.name, got.source) == (listed["name"], "stand_in_cameras")
            assert wall_ns <= got.sent_camera_wall_ns <= time.time_ns()  # T2
            assert mono_ns <= got.received_ws_mono_ns <= time.monotonic_ns()  # T3
            assert (got.width, got.height) == (listed["width"], listed["height"])
            assert got.pixel_format == "nv12"
            assert got.gpu is None and got.brightness() is None
            assert got.times() == {key: getattr(got, key) for key in TIMES}
        reader.close()
    sizes = ["cam0 320x180", "cam1 320x180", "cam2 640x360"][:count]
    listed = f"{', '.join(sizes)} (nv12)" if count else "no stream yet"
    assert said(READING) == [f"stand_in_cameras: {listed}"]
    # No line about a failed import: cupy was not imported.
    bare = f"no GPU memory is offered for {', '.join(names)}"
    assert said(NO_PICTURE) == [bare][:count]
    assert said(NO_FRAMES) == []


def test_streams_change_and_quiet_camera(socket_path, said):
    reader = Cameras(socket_path, stale_after_s=0.6)
    cam1 = stream("cam1", epoch=None)
    with receiver(socket_path, streams("subscribed", stream("cam0"), cam1)) as send:
        assert read(reader) == {}  # two streams, no camera frame yet
        send(frame("cam0", 1), frame("cam0", 2), frame("cam1", 5, clock="tai"))
        send(frame("cam9", 1))  # a stream the receiver did not list is passed over
        frames = read(reader, lambda frames: len(frames) == 2)
        assert {n: f.sequence for n, f in frames.items()} == {"cam0": 2, "cam1": 5}
        assert frames["cam0"].sent_camera_wall_ns == 1002
        # The sender's clock of cam1 is not `realtime`: no T2.
        assert frames["cam1"].sent_camera_wall_ns is None
        assert frames["cam1"].times()["sent_camera_wall_ns"] is None
        # cam0 leaves, cam2 is added, cam1 (which has no epoch) stays.
        send(streams("streams", cam1, stream("cam2", 640, 360, epoch=4)))
        send(frame("cam0", 3), frame("cam2", 1))
        frames = read(reader, lambda frames: "cam2" in frames)
        got = {n: (f.sequence, f.width) for n, f in frames.items()}
        assert got == {"cam1": (5, 320), "cam2": (1, 640)}
        # Another epoch: cam2 is opened again, so its camera frame of before is gone.
        send(streams("streams", cam1, stream("cam2", 1280, 720, epoch=5)))
        frames = read(reader, lambda frames: "cam2" not in frames)
        assert {n: f.sequence for n, f in frames.items()} == {"cam1": 5}
        send(frame("cam2", 2))
        frames = read(reader, lambda frames: "cam2" in frames)
        assert (frames["cam2"].sequence, frames["cam2"].width) == (2, 1280)
        # cam1 goes quiet: it is left out after the stale time, cam2 goes on.
        time.sleep(0.65)
        send(frame("cam2", 3))
        frames = read(reader, lambda frames: list(frames) == ["cam2"])
        assert {n: f.sequence for n, f in frames.items()} == {"cam2": 3}
        assert said(LATE) == []  # a quiet camera is not a late camera frame
        # Camera frames that arrive after the stale time are left out, with one line.
        for seq in (6, 7):
            late = frame("cam1", seq)
            late["metadata"]["receiver_rx_payload_done_mono_ns"] -= 10**9
            send(late)
        send(frame("cam2", 4))
        frames = read(reader, lambda f: "cam2" in f and f["cam2"].sequence == 4)
        assert list(frames) == ["cam2"]
    reader.close()
    assert said(LATE) == ["0.6 s after the receiver read them"]
    assert said(READING)[0] == "played_receiver: cam0 320x180, cam1 320x180 (nv12)"
    assert said(READING)[-1] == "played_receiver: cam1 320x180, cam2 1280x720 (nv12)"


def test_harness_reads_the_camera_socket_while_it_waits(socket_path):
    reader, waits = Cameras(socket_path), []
    listener = harness.listen()
    # No Teleop Session Server runs: the harness waits for robot state, 2 passes a second.
    options = {"rate_hz": 2.0, "duration_s": 2.0}
    arguments = (listener, socket_path.with_name("no.sock"), reader)
    loop = threading.Thread(target=harness.run, args=arguments, kwargs=options)
    with receiver(socket_path, streams("subscribed", stream("cam0"))) as send:
        read(reader)
        loop.start()
        try:
            # About 100 `frame` link messages a second, of the camera receiver's size.
            # Its send waits on a reader that leaves more than about 13 of them unread.
            for seq in itertools.count(1):
                if not loop.is_alive():
                    break
                message = frame("cam0", seq)
                message["metadata"]["padding"] = "x" * 1700
                began = time.monotonic()
                send(message)
                waits.append(time.monotonic() - began)
                time.sleep(0.01)
        finally:
            loop.join(10)
            listener.close()
    reader.close()
    assert len(waits) > 100 and max(waits) < 0.1, sorted(waits)[-5:]


def test_no_receiver_and_receiver_returns(socket_path, said, monkeypatch):
    monkeypatch.setattr(cameras, "RETRY_S", 0.1)
    reader = Cameras(socket_path)
    assert read(reader, lambda frames: False, timeout_s=0.5) == {}  # several attempts
    assert len(said(NO_FRAMES)) == 1 and str(socket_path) in said(NO_FRAMES)[0]
    with stand_in(socket_path):
        assert len(read(reader, lambda frames: len(frames) == 3)) == 3
    assert read(reader, lambda frames: not frames) == {}  # the stand-in ended
    assert read(reader, lambda frames: False, timeout_s=0.5) == {}
    with stand_in(socket_path):
        frames = read(reader, lambda frames: len(frames) == 3)
        assert list(frames) == ["cam0", "cam1", "cam2"]
        assert frames["cam0"].sequence < 30  # the stand-in started again at 1
    reader.close()
    assert said(NO_FRAMES).count("the camera receiver closed its socket") == 1
    assert len(said(NO_FRAMES)) == len(set(said(NO_FRAMES))) + 1  # no receiver: twice
    assert len(said(READING)) == 2


@pytest.mark.parametrize(
    ("hello", "reply", "why"),
    [
        (HELLO | {"version": 3}, None, "the receiver's hello is not version 2"),
        (HELLO, {"type": "error", "error": "unknown stream"}, "unknown stream"),
        (None, None, "the receiver did not answer within 0.1 s"),
    ],
)
def test_receiver_that_cannot_be_read(
    socket_path, said, monkeypatch, hello, reply, why
):
    monkeypatch.setattr(cameras, "RETRY_S", 0.05)
    reader = Cameras(socket_path)
    with receiver(socket_path, reply, hello):
        began = time.monotonic()
        assert reader.newest() == {}
        assert time.monotonic() - began < 0.2
        assert read(reader, lambda frames: False, timeout_s=0.6) == {}  # more attempts
    reader.close()
    assert [line for line in said(NO_FRAMES) if why in line]
    assert len(said(NO_FRAMES)) == len(set(said(NO_FRAMES)))  # each line once
    assert said(READING) == []


def made_up_cupy(log, fail=False):
    """A made-up `cupy` with the reader's calls: a pointer is a count, an array is numpy."""
    pointers = itertools.count(1)

    def open_handle(handle, flags):
        if fail:
            raise RuntimeError("no CUDA device")
        log.append(("open", handle, flags))
        return next(pointers)

    def ndarray(shape, dtype, memptr, strides):
        log.append(("array", *memptr, shape, strides))
        return np.full(shape, memptr[0], dtype)  # filled with its pointer

    module = ModuleType("cupy")
    module.uint8, module.asnumpy, module.ndarray = np.uint8, np.asarray, ndarray
    module.cuda = SimpleNamespace(
        Device=lambda gpu_id: contextlib.nullcontext(log.append(("device", gpu_id))),
        UnownedMemory=lambda pointer, nbytes, owner: (pointer, nbytes),
        MemoryPointer=lambda memory, offset: memory,
        runtime=SimpleNamespace(
            cudaIpcMemLazyEnablePeerAccess=1,
            ipcOpenMemHandle=open_handle,
            ipcCloseMemHandle=lambda pointer: log.append(("close", pointer)),
        ),
    )
    return module


def test_gpu_memory_is_mapped_per_slot(socket_path, said, monkeypatch):
    log = []
    monkeypatch.setitem(sys.modules, "cupy", made_up_cupy(log))
    slots = [
        {"slot": index, "handle": base64.b64encode(bytes([index]) * 64).decode()}
        | {"nbytes": 270 * 320, "shape": [270, 320], "strides": [320, 1]}
        for index in range(3)
    ]
    listed = streams("subscribed", stream("cam0", slots=slots), stream("cam1"))
    reader = Cameras(socket_path)
    with receiver(socket_path, listed) as send:
        read(reader)
        send(frame("cam0", 1, slot=0), frame("cam0", 2, slot=2), frame("cam1", 1))
        frames = read(reader, lambda frames: len(frames) == 2)
        # Each slot is opened with what the stream lists of it.
        opens = [("open", bytes([index]) * 64, 1) for index in range(3)]
        arrays = [("array", n, 270 * 320, (270, 320), (320, 1)) for n in (1, 2, 3)]
        assert log == [("device", 0), *itertools.chain(*zip(opens, arrays))]
        # The newest `frame` names slot 2, which was opened third.
        assert frames["cam0"].sequence == 2 and frames["cam0"].gpu.shape == (270, 320)
        frames["cam0"].gpu[180:] = 99  # the colour plane does not count
        assert frames["cam0"].gpu[0, 0] == 3 and frames["cam0"].brightness() == 3.0
        assert frames["cam1"].gpu is None  # a stream without slots carries its times
        assert said(NO_PICTURE) == ["no GPU memory is offered for cam1"]
        # Another epoch: the memory is closed and opened again, with two slots.
        del log[:]
        send(streams("streams", stream("cam0", epoch=2, slots=slots[:2])))
        send(frame("cam0", 3, slot=1))
        frames = read(reader, lambda frames: "cam1" not in frames and len(frames))
        assert log[:3] == [("close", 1), ("close", 2), ("close", 3)]
        assert frames["cam0"].sequence == 3 and frames["cam0"].gpu[0, 0] == 5
        del log[:]
        reader.close()
        assert log == [("close", 4), ("close", 5)]
    # An error while opening leaves the times, and is not tried again on its connection.
    del log[:]
    monkeypatch.setitem(sys.modules, "cupy", made_up_cupy(log, fail=True))
    with receiver(socket_path, listed) as send:
        read(reader)
        send(streams("streams", stream("cam0", epoch=2, slots=slots)))
        send(frame("cam0", 4, slot=1))
        frames = read(reader, len)
        assert frames["cam0"].gpu is None and frames["cam0"].sequence == 4
        assert frames["cam0"].received_ws_mono_ns <= time.monotonic_ns()
        assert log == [("device", 0)]
        lines = ["no CUDA device", "no GPU memory is offered for cam1"]
        assert said(NO_PICTURE)[-2:] == lines
    reader.close()


def test_actions_name_three_camera_frames(one_command, tmp_path):
    ages_file = tmp_path / "ages.jsonl"
    options = ["--cameras", "stand-in", "--duration-s", "5"]
    code, output = one_command(*options, "--ages-file", str(ages_file))
    assert code == 0, output
    assert f"{READING}stand_in_cameras: cam0 320x180" in output, output
    assert "; cam2 frame " in output, output  # the harness's status line
    lines = [json.loads(line) for line in ages_file.read_text().splitlines()]
    applied = [line for line in lines if line["applied"]]
    assert applied, output
    for line in applied:
        for name in ("cam0", "cam1", "cam2"):
            # Age: since T2, on the wall clock. Wait: from T3 to the ACTION's send time.
            assert isinstance(line[f"{name}_age_s"], float), line
            assert 0.0 <= line[f"{name}_wait_s"] <= 1.5, line  # stale after 1 s
