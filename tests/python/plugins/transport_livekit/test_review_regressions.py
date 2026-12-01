# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
from collections import OrderedDict, Counter
from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from livekit.rtc._proto import ffi_pb2

from isaac_transport_livekit import connection, network_setup
from isaac_transport_livekit.data import DataSession
from isaac_transport_livekit.livekit_cuda import CudaStream, EncodedEvent
from isaac_transport_livekit.livekit_transport import LiveKitVideoPublication
from isaac_media_transport.transport import EncoderFeedback


def test_late_connection_is_not_cancelled_and_is_disconnected(monkeypatch):
    async def exercise():
        gate = asyncio.Event()

        async def join(*args, **kwargs):
            await gate.wait()

        room = SimpleNamespace(connect=join, disconnect=AsyncMock())
        monkeypatch.setattr(connection, "CONNECT_TIMEOUT_S", 0.01)
        monkeypatch.setattr(connection, "token_for", lambda *args, **kwargs: "token")
        with pytest.raises(TimeoutError):
            await connection.connect(room, {"url": "wss://example.test"}, "client")
        gate.set()
        await asyncio.gather(*connection._pending_cleanup)
        room.disconnect.assert_awaited_once()

    asyncio.run(exercise())


def test_production_token_requires_tls(monkeypatch):
    monkeypatch.setenv("LIVEKIT_TOKEN", "secret")
    with pytest.raises(ValueError, match="wss"):
        connection.token_for({"url": "ws://example.test"}, "client")


def test_closed_session_rejects_incoming_and_outgoing():
    session = DataSession.__new__(DataSession)
    session.closed = asyncio.Event()
    session.closed.set()
    session.stats = Counter()
    session._send_lock = asyncio.Lock()
    assert not session.ready
    session._received(object())  # No packet fields or native room should be touched.
    assert not asyncio.run(session.send("ra/v1/test", b"data"))


def test_native_callback_queue_is_bounded_before_event_loop_delivery():
    stream = CudaStream.__new__(CudaStream)
    stream.handle = SimpleNamespace(handle=42)
    stream._stream_id = 42
    stream.timing = SimpleNamespace(enabled=False)
    stream._callback_lock = threading.Lock()
    stream._callback_times = OrderedDict()
    stream._pending_encoded = 0
    native = EncodedEvent(stream_handle=42)
    native.encoded.payload = b"payload"
    native.encoded.keyframe = True
    event = ffi_pb2.FfiEvent()
    event.video_stream_event.ParseFromString(native.SerializeToString())
    assert all(stream._filter_event(event) for _ in range(64))
    assert not stream._filter_event(event)
    event.video_stream_event.eos.SetInParent()
    assert stream._filter_event(event)


def test_raw_feedback_and_null_latency_are_supported():
    publication = LiveKitVideoPublication(
        None, None, object(), settings={"latency": None}
    )
    assert publication.feedback() == EncoderFeedback()


def test_nonreplacing_bundle_generation_is_serialized(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def generate(output, *args, **kwargs):
        entered.set()
        assert release.wait(2)
        output.mkdir()
        (output / "sentinel").write_text("first")
        return output

    monkeypatch.setattr(network_setup, "_generate", generate)
    output = tmp_path / "bundle"
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(
            network_setup._generate_bundle, output, "", "", "", replace=False
        )
        assert entered.wait(2)
        second = pool.submit(
            network_setup._generate_bundle, output, "", "", "", replace=False
        )
        release.set()
        assert first.result() == output
        with pytest.raises(FileExistsError):
            second.result()
    assert (output / "sentinel").read_text() == "first"
    assert not list(tmp_path.glob("bundle.backup.*"))


def test_data_join_finishing_after_stop_is_disconnected(monkeypatch):
    from isaac_transport_livekit import data

    async def exercise():
        gate = asyncio.Event()
        room = SimpleNamespace(on=lambda *args: None)
        monkeypatch.setattr(data.rtc, "Room", lambda: room)

        async def join(*args, **kwargs):
            await gate.wait()

        monkeypatch.setattr(data, "connect", join)
        cleanup = AsyncMock()
        monkeypatch.setattr(data, "disconnect", cleanup)
        session = DataSession({}, "a", "b", [], lambda *args: None)
        pending = asyncio.create_task(session.start())
        await asyncio.sleep(0)
        with pytest.raises(RuntimeError, match="new DataSession"):
            await session.start()
        await session.stop()
        gate.set()
        await pending
        assert cleanup.await_count == 2
        assert session._heartbeat is None

    asyncio.run(exercise())


def test_invalid_receiver_does_not_change_decoder_environment(monkeypatch):
    from isaac_transport_livekit.video import VideoReceiver
    from isaac_transport_livekit import livekit_cuda
    import os

    monkeypatch.delenv("LK_DISABLE_NVDEC", raising=False)
    configured = []
    monkeypatch.setattr(livekit_cuda, "configure_native", configured.append)
    selection = dict(identity="viewer", publisher="camera", track=("eye", "eye"))
    with pytest.raises(ValueError, match="distinct"):
        VideoReceiver({"video_decoder": "software"}, **selection)
    with pytest.raises(ValueError, match="distinct"):
        livekit_cuda.CudaVideoReceiver({}, **selection)
    assert "LK_DISABLE_NVDEC" not in os.environ
    assert not configured


def test_cpu_fallback_drains_all_owned_buffers_through_eos(monkeypatch):
    from isaac_transport_livekit import livekit_cuda

    async def exercise():
        released = []
        monkeypatch.setattr(
            livekit_cuda,
            "FfiHandle",
            lambda n: SimpleNamespace(dispose=lambda: released.append(n)),
        )
        stream = CudaStream.__new__(CudaStream)
        stream.name = "eye"
        stream.closed = stream._native_closed = stream._eos = False
        stream.timing = SimpleNamespace(enabled=False)
        stream.events = asyncio.Queue()
        stream.packets = asyncio.Queue()
        stream._callback_lock = threading.Lock()
        stream._callback_times = {}
        stream.handle = SimpleNamespace(dispose=lambda: released.append("stream"))
        unsubscribed = []
        stream.ffi = SimpleNamespace(
            queue=SimpleNamespace(unsubscribe=unsubscribed.append)
        )
        for n in (1, 2, 3):
            event = ffi_pb2.FfiEvent()
            event.video_stream_event.frame_received.buffer.handle.id = n
            stream.events.put_nowait(event)
        eos = ffi_pb2.FfiEvent()
        eos.video_stream_event.eos.SetInParent()
        stream.events.put_nowait(eos)
        await stream._pump()
        assert released == [1, "stream", 2, 3]
        assert unsubscribed == [stream.events]
        assert isinstance(stream.packets.get_nowait(), RuntimeError)

    asyncio.run(exercise())


def test_cancelled_publish_reconciles_native_success(monkeypatch):
    from isaac_transport_livekit import livekit_transport as module

    async def exercise():
        gate = asyncio.Event()
        track = SimpleNamespace(sid="track")

        async def publish(*args):
            await gate.wait()

        participant = SimpleNamespace(
            publish_track=publish, unpublish_track=AsyncMock()
        )
        room = SimpleNamespace(on=lambda *args: None, local_participant=participant)
        source = SimpleNamespace(aclose=AsyncMock())
        monkeypatch.setattr(module.rtc, "Room", lambda: room)

        # Preserve a class here: the lazily imported EncodedSource subclasses it.
        class VideoSource:
            def __new__(cls, *args):
                return source

        monkeypatch.setattr(module.rtc, "VideoSource", VideoSource)
        monkeypatch.setattr(
            module.rtc.LocalVideoTrack, "create_video_track", lambda *args: track
        )
        session = module.LiveKitVideoSession({}, asyncio.Event())
        task = asyncio.create_task(
            session.publish(dict(width=1, height=1, fps=30, name="eye"), encoded=False)
        )
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        gate.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        participant.unpublish_track.assert_awaited_once_with("track")
        source.aclose.assert_awaited_once()
        assert not session.publications

    asyncio.run(exercise())
