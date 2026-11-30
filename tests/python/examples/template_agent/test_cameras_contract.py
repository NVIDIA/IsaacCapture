# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in: the camera reader against the camera streamer's real publishing class.

Runs only with `--camera-streamer DIR`, a camera streamer checkout whose receiver sends
the `streams` link message. No GPU: host memory stands in for the shared GPU memory.
"""

import ctypes
import sys
import tempfile
import time
from importlib import util
from pathlib import Path

import numpy as np
import pytest
from isaaccapture_examples.template_agent.cameras import Cameras

OWNER = "camera_receiver_avs1"
METADATA = {"session_id": 7, "sender_wall_clock": "realtime"}
T2, T3 = "sender_tcp_enqueue_ns", "receiver_rx_payload_done_mono_ns"


def host_array(shape, dtype, memptr, strides):
    """The reader's made-up `cupy.ndarray`: the publisher's host memory at that address."""
    flat = np.ctypeslib.as_array((ctypes.c_uint8 * memptr[1]).from_address(memptr[0]))
    return np.lib.stride_tricks.as_strided(flat, shape, strides)


@pytest.fixture
def camera_receiver(request, monkeypatch):
    """The camera streamer's `camera_receiver` folder, with a made-up `cupy` in place."""
    checkout = request.config.getoption("--camera-streamer", default=None)
    folder = Path(checkout or "") / "camera_receiver"
    if not checkout or not (folder / "tests" / "fake_gpu.py").is_file():
        pytest.skip("needs --camera-streamer DIR, a checkout with tests/fake_gpu.py")
    monkeypatch.setattr(sys, "dont_write_bytecode", True)  # nothing is written there

    def load(path):
        spec = util.spec_from_file_location(f"camera_streamer_{path.stem}", path)
        module = util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        return module

    # The streamer's stand-in for CuPy, and the reader's calls beside it: a handle is the
    # address of the publisher's host memory.
    cupy = load(folder / "tests" / "fake_gpu.py").fake_cupy()
    cupy.asnumpy, cupy.ndarray, cupy.closed = np.asarray, host_array, []
    cupy.cuda.UnownedMemory = lambda pointer, nbytes, owner: (pointer, nbytes)
    cupy.cuda.MemoryPointer = lambda memory, offset: memory
    runtime = cupy.cuda.runtime
    runtime.cudaIpcMemLazyEnablePeerAccess = 1
    runtime.ipcGetMemHandle = lambda pointer: pointer.to_bytes(64, "little")
    runtime.ipcOpenMemHandle = lambda handle, flags: int.from_bytes(handle, "little")
    runtime.ipcCloseMemHandle = cupy.closed.append
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    publisher = load(folder / "cuda_ipc.py").CudaIpcFramePublisher
    if not hasattr(publisher, "streams_changed"):
        pytest.skip("this camera streamer's receiver has no `streams` link message")
    return folder, publisher, cupy


def test_reader_against_the_real_publishing_class(camera_receiver):
    folder, publisher_class, cupy = camera_receiver
    source = (folder / "camera_receiver.py").read_text()
    assert all(f'"{key}":' in source for key in (*METADATA, T2, T3))
    buffers = {}

    def register(name, width, height):
        buffers[name] = [cupy.empty((height * 3 // 2, width)) for _ in range(6)]
        publisher.register_stream(name, width, height, "nv12", 0, buffers[name])

    def read(names, seq):
        """Publish camera frame `seq` of each stream until the reader hands it out."""
        end = time.monotonic() + 5.0
        while time.monotonic() < end:
            for name in names:
                buffers[name][seq % 6][...] = seq
                times = {T2: time.time_ns(), T3: time.monotonic_ns()}
                publisher.publish(name, seq % 6, 1, seq, 0, METADATA | times)
            frames = reader.newest()
            if [frame.sequence for frame in frames.values()] == [seq] * len(names):
                return frames
            time.sleep(0.02)
        pytest.fail(f"camera frame {seq} of {names} was not read; newest: {frames}")

    with tempfile.TemporaryDirectory(prefix="ta_") as tmp:
        publisher = publisher_class(f"{tmp}/cameras.sock", OWNER, dynamic_streams=True)
        sizes = {"cam0": (320, 180), "cam1": (320, 180), "cam2": (640, 360)}
        for name, size in sizes.items():
            register(name, *size)
        publisher.start()
        reader = Cameras(publisher.socket_path)
        try:
            wall_ns, mono_ns = time.time_ns(), time.monotonic_ns()
            frames = read(list(sizes), 5)
            assert list(frames) == list(sizes)
            for name, (width, height) in sizes.items():
                got = frames[name]
                assert (got.source, got.sender_session) == (OWNER, 7)
                assert (got.width, got.height) == (width, height)
                assert got.pixel_format == "nv12"
                assert wall_ns <= got.sent_camera_wall_ns <= time.time_ns()
                assert mono_ns <= got.received_ws_mono_ns <= time.monotonic_ns()
                # The slot the `frame` names, in the publisher's own memory.
                assert got.gpu.shape == (height * 3 // 2, width)
                assert got.gpu[0, 0] == 5 and got.brightness() == 5.0
            # The sender comes back with other cameras, as the receiver handles it.
            publisher.unregister_stream("cam1")
            publisher.unregister_stream("cam2")
            register("cam2", 1280, 720)
            publisher.streams_changed(order=["cam0", "cam2"])
            frames = read(["cam0", "cam2"], 9)
            cam2 = frames["cam2"]
            assert list(frames) == ["cam0", "cam2"] and cam2.width == 1280
            assert cam2.gpu.shape == (1080, 1280) and cam2.brightness() == 9.0
            assert frames["cam0"].brightness() == 9.0
            assert len(cupy.closed) == 12  # the six slots of cam1 and of the first cam2
            publisher.stop()
            assert reader.newest() == {}  # the receiver closed its socket
        finally:
            publisher.stop()
            reader.close()
