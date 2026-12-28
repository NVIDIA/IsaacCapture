# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Per-stage pipeline counters: ingress offered/rejected, LiveKit frame ids and loss, and the coordinator's
pipeline block in the kept episode's capture-session facts."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from capture_server.livekit_receiver import ReceivedFrame
from egocap_web.livekit_recording import LiveKitRecordingFeed
from egocap_web.recording_adapter import RecordingIngress
from egocap_web.recording_session import RecordingSessionCoordinator
from recording_service import FieldSpec, NumericSourceSpec, RecordingService, ServiceConfig

from .test_livekit_recording import FakeIngress, FakeReceiver, _settle, _stream
from .test_livekit_recording_source import make_source

NUMERIC = NumericSourceSpec("s", (FieldSpec("v", "float64"),))


def _item(nbytes: int = 1):
    """A raw item the ingress can size: anything with an ``image`` array."""
    return SimpleNamespace(image=np.zeros(nbytes, dtype=np.uint8))


def _ingress(**kw) -> RecordingIngress:
    return RecordingIngress(submit=lambda sample: None, queue_capacity=kw.pop("queue_capacity", 4), **kw)


# --- RecordingIngress.offered / rejected ------------------------------------------


async def test_accepted_offers_are_counted_and_none_rejected():
    ingress = _ingress()
    assert ingress.offer(_item()) and ingress.offer(_item())
    assert (ingress.offered, ingress.rejected) == (2, 0)


async def test_a_full_queue_counts_the_refused_offer_as_rejected():
    ingress = _ingress(queue_capacity=1)
    assert ingress.offer(_item())
    assert not ingress.offer(_item())
    assert (ingress.offered, ingress.rejected) == (2, 1)
    assert ingress.failure == "ingress queue overflow"


async def test_a_byte_budget_overflow_counts_the_refused_offer_as_rejected():
    ingress = _ingress(queue_bytes=10)
    assert ingress.offer(_item(8))
    assert not ingress.offer(_item(8))
    assert (ingress.offered, ingress.rejected) == (2, 1)
    assert ingress.failure == "ingress queue overflow (byte budget)"


async def test_offers_after_close_are_not_counted():
    ingress = _ingress()
    assert ingress.offer(_item())
    ingress.close()
    assert not ingress.offer(_item())
    assert (ingress.offered, ingress.rejected) == (1, 0)


async def test_offers_after_an_overflow_are_not_counted():
    ingress = _ingress(queue_capacity=1)
    ingress.offer(_item())
    ingress.offer(_item())
    assert not ingress.offer(_item())
    assert (ingress.offered, ingress.rejected) == (2, 1)


# --- per-source counters -------------------------------------------------------------


async def test_offers_are_counted_per_source_with_their_unit_and_rejections_stay_on_their_source():
    ingress = _ingress(queue_capacity=2)
    cam = SimpleNamespace(source="cam_a", image=np.zeros(1, dtype=np.uint8))
    assert ingress.offer(cam) and ingress.offer(cam)
    assert not ingress.offer(cam)
    counters = ingress.counters()
    assert counters["by_source"] == {"cam_a": {"unit": "camera_frames", "offered": 3, "rejected": 1}}
    assert (counters["offered"], counters["rejected"]) == (3, 1)


# --- LiveKit source sequence -------------------------------------------------------


def _frame(frame_id: int | None) -> ReceivedFrame:
    return ReceivedFrame(
        stream_id=16,
        image=np.zeros((4, 6, 3), dtype=np.uint8),
        receive_time_ns=int(11.1e9),
        transport_timestamp_us=7,
        user_timestamp_us=1_000_000,
        frame_id=frame_id,
        user_data=None,
    )


async def _offered_sequences(frame_ids: list[int | None]) -> list[int | None]:
    receiver = FakeReceiver({16: [_frame(i) for i in frame_ids]})
    ingress = FakeIngress()
    feed = LiveKitRecordingFeed(receiver, [_stream(16, "Head left")], ingress, {16: "head_left"})
    feed.start()
    await _settle()
    await feed.stop()
    return [m.source_sequence for m in ingress.offered]


async def test_a_video_sample_carries_the_publishers_frame_id_as_its_source_sequence():
    assert await _offered_sequences([41, 43]) == [41, 43]


async def test_a_frame_without_a_frame_id_has_no_source_sequence():
    assert await _offered_sequences([None]) == [None]


# --- LiveKitRecordingSource.loss ---------------------------------------------------


def test_a_source_with_no_feed_reports_no_loss():
    assert make_source([]).loss() is None


def test_a_source_with_a_feed_reports_the_feeds_loss():
    source = make_source([])
    marker = {"cam": {"received": 5}}
    source._feed = SimpleNamespace(loss=lambda: marker)
    assert source.loss() is marker


# --- coordinator pipeline block ----------------------------------------------------


class _LossSource:
    """A LiveKit source stand-in whose loss is read once per take, in the order given."""

    def __init__(self, losses: list) -> None:
        self.losses = list(losses)

    async def prepare(self) -> None:
        pass

    def start(self, ingress, on_failure, on_frame=None) -> None:
        pass

    def joined(self) -> bool:
        return True

    mock = frozenset()  # the sources this fake declares generated

    def mock_source_names(self) -> frozenset[str]:
        return self.mock

    def stop_feeding(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    def timing_evidence(self):
        return None

    def loss(self):
        return self.losses.pop(0)


async def _pipeline_blocks(tmp_path: Path, monkeypatch, source, takes: int) -> list[dict]:
    """Run ``takes`` kept takes and return each take's capture-session facts as given to the service."""
    facts: list[dict] = []
    original = RecordingService.set_episode_capture_session

    def spy(self, episode_id, value):
        facts.append(value)
        return original(self, episode_id, value)

    monkeypatch.setattr(RecordingService, "set_episode_capture_session", spy)

    def factory() -> ServiceConfig:
        return ServiceConfig(output_root=tmp_path / "out", numeric_sources=(NUMERIC,), video_sources=())

    coordinator = RecordingSessionCoordinator(
        factory, queue_capacity=8, readiness_check=lambda: (True, None), livekit_source=source
    )
    await coordinator.open()
    coordinator.set_task("t")
    for _ in range(takes):
        episode = await coordinator.start_episode()
        await coordinator.stop_episode(episode.episode_id)
    await coordinator.close()
    return facts


async def test_the_pipeline_block_includes_the_receiver_loss_when_the_source_reports_it(tmp_path, monkeypatch):
    loss = {"cam": {"received": 3, "missing_frames": 1}}
    (facts,) = await _pipeline_blocks(tmp_path, monkeypatch, _LossSource([loss]), 1)
    pipeline = facts["pipeline"]
    assert pipeline["livekit_receiver"] == loss
    assert pipeline["ingress"]["offered"] == 0 and pipeline["status"] == "complete"
    assert pipeline["tracking_skips"]["ticks"] == 0


async def test_the_pipeline_block_omits_the_receiver_when_the_source_reports_no_loss(tmp_path, monkeypatch):
    (facts,) = await _pipeline_blocks(tmp_path, monkeypatch, _LossSource([None]), 1)
    assert "livekit_receiver" not in facts["pipeline"]
    assert facts["pipeline"]["ingress"]["offered"] == 0
    # A LiveKit source that reports no loss is a stage whose counters are missing, never a clean one.
    assert facts["pipeline"]["status"] == "partial" and facts["pipeline"]["unavailable"] == ["livekit_receiver"]


async def test_one_takes_pipeline_evidence_is_not_reused_for_the_next(tmp_path, monkeypatch):
    first = {"cam": {"received": 9}}
    one, two = await _pipeline_blocks(tmp_path, monkeypatch, _LossSource([first, None]), 2)
    assert one["pipeline"]["livekit_receiver"] == first
    assert "livekit_receiver" not in two["pipeline"]
