# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Mock is declared metadata on a stream and nothing else: descriptors, offers, replay marks, session mode."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from capture_server import protocol as p
from capture_server.client import CaptureClient
from capture_server.launch import build_replay_source_factory
from capture_server.livekit_streams import load_livekit_offer
from capture_server.replay import load_episode
from capture_server.server import ServerConfig
from tests.capture_server.test_livekit_streams import _stream, _stream_json
from tests.capture_server.test_replay import episode_dir  # noqa: F401 -- the fixture under test here
from tests.support.capture_server import poll_until, start_capture_server, stop_capture_server

HEAD, CONTROLLERS, HANDS = p.SourceType.HEAD, p.SourceType.CONTROLLERS, p.SourceType.HANDS
ALL = (HEAD, CONTROLLERS, HANDS)


def _tracking(mock: tuple[p.SourceType, ...] = ()) -> p.TrackingStream:
    return p.tracking_stream_descriptor(ALL, 60.0, mock_sources=mock)


# -- tracking descriptor ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("mock", [(), (HANDS,), (HEAD, CONTROLLERS), ALL])
def test_mock_sources_survive_a_round_trip(mock):
    stream = _tracking(mock)
    wire = json.loads(json.dumps(stream.to_json()))
    assert p.TrackingStream.from_json(wire).mock_sources == mock == stream.mock_sources


def test_a_real_descriptor_carries_no_mock_keys():
    assert "mock_sources" not in _tracking().to_json()
    assert "mock" not in _stream(mock=False).to_json()
    assert _tracking((HEAD,)).to_json()["mock_sources"] == [int(HEAD)]
    assert _stream(mock=True).to_json()["mock"] is True


def test_an_absent_mock_sources_key_means_none_are_mock():
    wire = _tracking().to_json()
    assert "mock_sources" not in wire
    assert p.TrackingStream.from_json(wire).mock_sources == ()


def test_mock_sources_outside_the_streams_sources_are_rejected():
    wire = p.tracking_stream_descriptor((HEAD,), 60.0).to_json()
    wire["mock_sources"] = [int(HANDS)]
    with pytest.raises(p.ProtocolError, match="subset"):
        p.TrackingStream.from_json(wire)


@pytest.mark.parametrize("bad", [int(HEAD), "head", [99], [int(HEAD), int(HEAD)]])
def test_malformed_mock_sources_are_rejected(bad):
    wire = _tracking().to_json()
    wire["mock_sources"] = bad
    with pytest.raises(p.ProtocolError):
        p.TrackingStream.from_json(wire)


# -- camera descriptor -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("mock", [True, False])
def test_a_camera_stream_round_trips_its_mock_flag(mock):
    stream = _stream(mock=mock)
    assert stream.mock is mock
    assert p.LiveKitCameraStream.from_json(json.loads(json.dumps(stream.to_json()))).mock is mock
    assert stream.to_json().get("mock", False) is mock


def test_an_absent_camera_mock_key_means_real():
    assert "mock" not in _stream_json()
    assert _stream().mock is False


@pytest.mark.parametrize("bad", [1, 0, "true", None, [True]])
def test_a_camera_mock_flag_must_be_a_real_boolean(bad):
    with pytest.raises(p.ProtocolError):
        _stream(mock=bad)


# -- the offer file --------------------------------------------------------------------------------------------
_OFFER = """livekit:
  url: ws://h:1
  room: r
  publisher: p
  streams:
    - {name: head, track: sensing-head, width: 640, height: 480, fps: 30, mock: true}
    - {name: left, track: sensing-left, width: 640, height: 480, fps: 30}
    - {name: right, track: sensing-right, width: 640, height: 480, fps: 30, mock: false}
"""


def test_the_offer_file_marks_only_the_cameras_that_say_so(tmp_path: Path):
    path = tmp_path / "streams.yaml"
    path.write_text(_OFFER)
    assert {s.name: s.mock for s in load_livekit_offer(path).streams} == {
        "head": True,
        "left": False,
        "right": False,
    }


def test_the_offer_file_refuses_a_non_boolean_mock(tmp_path: Path):
    path = tmp_path / "streams.yaml"
    path.write_text(_OFFER.replace("mock: true", "mock: yes-please"))
    with pytest.raises(ValueError, match="mock"):
        load_livekit_offer(path)


# -- the session mode is derived from the sources --------------------------------------------------------------
async def _started(url: str, sources=ALL):
    """The SessionInit event of one session, after it has stopped."""
    started, frames = [], []
    client = CaptureClient(url)
    await client.start(
        sources=sources, on_started=started.append, on_capture_frame=frames.append, on_stopped=lambda r: None
    )
    await poll_until(lambda: len(frames) >= 1)
    await client.stop()
    return started[0]


async def test_a_session_with_mock_sources_is_mock_and_names_them(unused_tcp_port):
    running = await start_capture_server(unused_tcp_port)
    try:
        event = await _started(f"ws://127.0.0.1:{unused_tcp_port}")
    finally:
        await stop_capture_server(running)
    assert event.mode is p.CaptureMode.MOCK
    assert event.streams[0].mock_sources == ALL


async def test_a_session_without_mock_sources_is_live(unused_tcp_port, monkeypatch):
    from capture_server.acquisition import Acquisition
    from tests.support.fake_isaac_capture import build_mock_source_factory

    real_factory = build_mock_source_factory()

    def factory(begin):
        tracking = real_factory(begin).tracking
        tracking._mock_sources = frozenset()
        return Acquisition(tracking=tracking)

    running = await start_capture_server(unused_tcp_port, source_factory=factory)
    try:
        event = await _started(f"ws://127.0.0.1:{unused_tcp_port}")
    finally:
        await stop_capture_server(running)
    assert event.mode is p.CaptureMode.LIVE
    assert event.streams[0].mock_sources == ()


async def test_a_mixed_session_names_only_the_generated_source(unused_tcp_port):
    from capture_server.acquisition import Acquisition
    from tests.support.fake_isaac_capture import build_mock_source_factory

    real_factory = build_mock_source_factory()

    def factory(begin):
        tracking = real_factory(begin).tracking
        tracking._mock_sources = frozenset({HANDS})
        return Acquisition(tracking=tracking)

    running = await start_capture_server(unused_tcp_port, source_factory=factory)
    try:
        event = await _started(f"ws://127.0.0.1:{unused_tcp_port}")
    finally:
        await stop_capture_server(running)
    assert event.mode is p.CaptureMode.MOCK
    assert event.streams[0].mock_sources == (HANDS,)


# -- replay marks every requested source -----------------------------------------------------------------------
def test_replay_marks_every_requested_source(episode_dir):  # noqa: F811
    factory = build_replay_source_factory(load_episode(episode_dir))
    for sources in ((HEAD,), (HEAD, HANDS), ALL):
        acquisition = factory(p.BeginRequest(tracking=p.TrackingConfig(sources=sources)))
        assert acquisition.mock_sources == frozenset(sources)


async def test_a_replayed_session_is_mock_with_every_source_named(episode_dir, unused_tcp_port):  # noqa: F811
    running = await start_capture_server(
        unused_tcp_port,
        source_factory=build_replay_source_factory(load_episode(episode_dir)),
        config=ServerConfig(replay=True),
    )
    try:
        event = await _started(f"ws://127.0.0.1:{unused_tcp_port}", sources=(HEAD, HANDS))
    finally:
        await stop_capture_server(running)
    assert event.mode is p.CaptureMode.MOCK
    assert event.streams[0].mock_sources == (HEAD, HANDS)
