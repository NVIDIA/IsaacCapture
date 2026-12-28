# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Per-take counters (per source, with units) and the evidence an interrupted take keeps.

The ingress tests drive ``RecordingIngress`` directly; the coordinator tests run a real service and read what it
wrote (the capture session of a kept episode, or the retained take's manifest on disk).
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from egocap.recording.episode_layout import MANIFEST_SCHEMA_VERSION, read_manifest
from egocap_web.recording_adapter import (
    MANUS_GLOVE_SPEC,
    PICO_CONTROLLER_SPEC,
    RecordingIngress,
    TrackingSkipLog,
    convert_raw_item,
)
from egocap_web.recording_session import RecordingSessionCoordinator
from recording_service import (
    Disposition,
    NumericSample,
    PixelFormat,
    RecordingPhase,
    RecordingService,
    SubmissionResult,
    SubmissionStatus,
    VideoSample,
)

from .test_hand_joint_validity import WRIST, _frame_with, _valid_mask
from .test_recording_session import ALWAYS_READY, _fake_tracking_frame, make_config_factory

ACCEPTED = SubmissionResult(SubmissionStatus.ACCEPTED, "x", 0)
FULL = SubmissionResult(SubmissionStatus.FULL, "x", 0)


def _camera(name: str, size: int = 4) -> VideoSample:
    """A decoded camera frame of source ``name`` whose queued size is ``size`` bytes."""
    return VideoSample(
        source=name,
        image=np.zeros(size, dtype=np.uint8),
        pixel_format=PixelFormat.RGB8,
        capture_time=0.0,
        receive_time=0.0,
    )


def _row(raw) -> list[NumericSample]:
    """Convert a raw test item to the one row of the source it names."""
    return [NumericSample(raw.source, 0.0, 0.0, {})]


def _ingress(submit=lambda sample: ACCEPTED, **kw) -> RecordingIngress:
    """An ingress over ``submit`` with a short FULL-retry deadline, not yet started."""
    kw.setdefault("queue_capacity", 8)
    return RecordingIngress(submit=submit, full_retry_deadline_seconds=0.05, in_flight_timeout_seconds=0.5, **kw)


# --- ingress counters ------------------------------------------------------------


async def test_a_take_with_tracking_and_two_cameras_counts_each_source_with_its_unit():
    ingress = _ingress()
    for item in (_fake_tracking_frame(), _camera("head_left"), _camera("head_left"), _camera("wrist")):
        assert ingress.offer(item)
    counters = ingress.counters()
    assert counters["by_source"] == {
        "tracking": {"unit": "tracking_frames", "offered": 1, "rejected": 0},
        "head_left": {"unit": "camera_frames", "offered": 2, "rejected": 0},
        "wrist": {"unit": "camera_frames", "offered": 1, "rejected": 0},
    }
    assert counters["offered"] == 4 and counters["rows"] == {} and counters["failed_items"] == 0


async def test_an_item_of_an_unknown_shape_is_counted_under_its_type_and_never_raises():
    ingress = _ingress()
    assert ingress.offer(SimpleNamespace(image=np.zeros(1, dtype=np.uint8)))
    assert ingress.counters()["by_source"] == {
        "SimpleNamespace": {"unit": "camera_frames", "offered": 1, "rejected": 0}
    }


async def test_rejections_after_a_queue_overflow_are_placed_on_the_source_that_was_refused():
    ingress = _ingress(queue_capacity=2)
    assert ingress.offer(_fake_tracking_frame()) and ingress.offer(_camera("head_left"))
    assert not ingress.offer(_camera("head_left"))  # the queue is full: this camera frame is refused
    assert not ingress.offer(_fake_tracking_frame())  # admission is closed by the failure: not counted at all
    counters = ingress.counters()
    assert counters["by_source"] == {
        "tracking": {"unit": "tracking_frames", "offered": 1, "rejected": 0},
        "head_left": {"unit": "camera_frames", "offered": 2, "rejected": 1},
    }
    assert (counters["offered"], counters["rejected"]) == (3, 1)


async def test_a_byte_budget_overflow_is_placed_on_the_source_that_exceeded_it():
    ingress = _ingress(queue_bytes=10)
    assert ingress.offer(_camera("head_left", 8))
    assert not ingress.offer(_camera("wrist", 8))
    by_source = ingress.counters()["by_source"]
    assert by_source["head_left"]["rejected"] == 0 and by_source["wrist"] == {
        "unit": "camera_frames",
        "offered": 1,
        "rejected": 1,
    }


async def test_rows_are_counted_per_recording_source_as_accepted_or_dropped_after_the_full_deadline():
    ingress = _ingress(lambda sample: FULL if sample.source == "slow" else ACCEPTED)
    await ingress.start()
    for source in ("fast", "fast", "slow"):
        assert ingress.offer(SimpleNamespace(source=source, image=np.zeros(1, dtype=np.uint8)))
    ingress._convert = _row  # rows named after the item's own source; set before the consumer runs anything
    assert await ingress.stop()
    assert ingress.counters()["rows"] == {
        "fast": {"accepted": 2, "dropped": 0},
        "slow": {"accepted": 0, "dropped": 1},
    }
    assert "FULL-retry deadline exceeded" in ingress.failure


async def test_a_source_with_rows_both_accepted_and_dropped_reports_both():
    answers = iter([ACCEPTED, FULL, FULL, FULL, FULL, FULL, FULL, FULL, FULL, FULL, FULL, FULL, FULL])

    def submit(sample):
        return next(answers, FULL)

    ingress = _ingress(submit, convert=_row)
    await ingress.start()
    ingress.offer(SimpleNamespace(source="cam", image=np.zeros(1, dtype=np.uint8)))
    ingress.offer(SimpleNamespace(source="cam", image=np.zeros(1, dtype=np.uint8)))
    assert await ingress.stop()
    assert ingress.counters()["rows"] == {"cam": {"accepted": 1, "dropped": 1}}


@pytest.mark.parametrize(
    ("overrides", "rows"),
    [
        ({}, {"pico_controller": 1, "manus_glove": 1}),  # both hands tracked: two rows from one frame
        ({"hand_left.joint_valid": _valid_mask(WRIST)}, {"pico_controller": 1}),  # a hand omitted: one row
        ({"head.is_valid": 0, "hand_left.joint_valid": _valid_mask(WRIST)}, {}),  # nothing usable: no row
    ],
)
async def test_one_tracking_frame_offers_one_item_and_yields_zero_one_or_two_rows(overrides, rows):
    ingress = _ingress(convert=partial(convert_raw_item, skips=TrackingSkipLog()))
    await ingress.start()
    assert ingress.offer(_frame_with(1, **overrides))
    assert await ingress.stop()
    counters = ingress.counters()
    assert counters["by_source"]["tracking"]["offered"] == 1
    assert counters["rows"] == {source: {"accepted": n, "dropped": 0} for source, n in rows.items()}


async def test_failed_items_counts_each_item_whose_conversion_or_submission_raised():
    def convert(raw):
        if raw.source == "bad_convert":
            raise ValueError("cannot decode")
        return _row(raw)

    def submit(sample):
        if sample.source == "bad_submit":
            raise RuntimeError("service refused")
        return ACCEPTED

    ingress = _ingress(submit, convert=convert)
    await ingress.start()
    for source in ("bad_convert", "good", "bad_submit"):
        ingress.offer(SimpleNamespace(source=source, image=np.zeros(1, dtype=np.uint8)))
    assert await ingress.stop()
    counters = ingress.counters()
    assert counters["failed_items"] == 2
    assert counters["rows"] == {"good": {"accepted": 1, "dropped": 0}}
    assert ingress.failure == "cannot decode"


async def test_the_counters_are_json_serialisable():
    ingress = _ingress(lambda sample: FULL, convert=_row)
    await ingress.start()
    ingress.offer(SimpleNamespace(source="s", image=np.zeros(1, dtype=np.uint8)))
    await ingress.stop()
    json.dumps(ingress.counters())


# --- the coordinator's pipeline block ------------------------------------------------


class _Source:
    """A LiveKit stand-in whose evidence calls return, or raise, what a test sets."""

    def __init__(self, loss=None, timing=None, *, loss_error=None, timing_error=None) -> None:
        self._loss, self._timing = loss, timing
        self._loss_error, self._timing_error = loss_error, timing_error

    async def prepare(self) -> None:
        pass

    def start(self, ingress, on_failure, on_frame=None) -> None:
        pass

    async def stop(self) -> None:
        pass

    mock = frozenset()  # the sources this fake declares generated

    def mock_source_names(self) -> frozenset[str]:
        return self.mock

    def stop_feeding(self) -> None:
        pass

    def timing_evidence(self):
        if self._timing_error is not None:
            raise self._timing_error
        return self._timing

    def loss(self):
        if self._loss_error is not None:
            raise self._loss_error
        return self._loss


def _coordinator(tmp_path: Path, **kw) -> RecordingSessionCoordinator:
    """A coordinator over the real service with the tracking sources, ready to record."""
    return RecordingSessionCoordinator(
        make_config_factory(tmp_path, numeric_sources=(PICO_CONTROLLER_SPEC, MANUS_GLOVE_SPEC)),
        queue_capacity=64,
        readiness_check=ALWAYS_READY,
        **kw,
    )


@pytest.fixture
def sessions(monkeypatch):
    """Every capture session the real service is handed, in order, as ``(episode_id, value)``."""
    given: list[tuple[str, dict]] = []
    original = RecordingService.set_episode_capture_session

    def spy(self, episode_id, value):
        given.append((episode_id, value))
        return original(self, episode_id, value)

    monkeypatch.setattr(RecordingService, "set_episode_capture_session", spy)
    return given


async def _take(coordinator: RecordingSessionCoordinator, frames: int, *, stop: bool = True):
    """Start a take, offer ``frames`` tracking frames, and stop it (or leave it recording)."""
    episode = await coordinator.start_episode()
    for i in range(frames):
        coordinator.on_capture_frame(dataclasses.replace(_fake_tracking_frame(), sequence=i))
    return (await coordinator.stop_episode(episode.episode_id)) if stop else episode


async def test_items_offered_before_a_take_starts_are_in_no_count_and_each_take_starts_from_zero(
    tmp_path, sessions
):
    coordinator = _coordinator(tmp_path)
    await coordinator.open()
    coordinator.set_task("t")
    coordinator.on_capture_frame(_fake_tracking_frame())  # no take yet: nothing is listening
    first = await _take(coordinator, 3)
    coordinator.on_capture_frame(_fake_tracking_frame())  # between takes
    second = await _take(coordinator, 2)
    await coordinator.close()

    assert first.disposition is second.disposition is Disposition.KEPT
    one, two = (value["pipeline"]["ingress"] for _, value in sessions)
    assert one["offered"] == 3 and one["by_source"]["tracking"]["offered"] == 3
    assert two["offered"] == 2 and two["by_source"]["tracking"]["offered"] == 2
    assert one["rows"] == {
        "pico_controller": {"accepted": 3, "dropped": 0},
        "manus_glove": {"accepted": 3, "dropped": 0},
    }
    assert two["rows"] == {
        "pico_controller": {"accepted": 2, "dropped": 0},
        "manus_glove": {"accepted": 2, "dropped": 0},
    }


async def test_the_skip_log_of_one_take_does_not_leak_into_the_next(tmp_path, sessions):
    coordinator = _coordinator(tmp_path)
    await coordinator.open()
    coordinator.set_task("t")
    episode = await coordinator.start_episode()
    coordinator.on_capture_frame(_frame_with(5, **{"hand_left.joint_valid": _valid_mask(WRIST)}))
    await coordinator.stop_episode(episode.episode_id)
    await _take(coordinator, 1)
    await coordinator.close()
    first, second = (value["pipeline"]["tracking_skips"] for _, value in sessions)
    assert first["runs"] == [[5, 5, 1, 0, 1]] and first["ticks"] == 1
    assert second["ticks"] == 0 and second["runs"] == []


async def test_a_clean_take_is_complete_and_reports_its_skips_and_counters(tmp_path, sessions):
    coordinator = _coordinator(tmp_path)
    await coordinator.open()
    coordinator.set_task("t")
    await _take(coordinator, 2)
    await coordinator.close()
    ((_, value),) = sessions
    pipeline = value["pipeline"]
    assert pipeline["status"] == "complete" and "unavailable" not in pipeline and "interrupted" not in pipeline
    assert pipeline["ingress"]["failed_items"] == 0 and pipeline["tracking_skips"]["ticks"] == 0


async def test_an_unreadable_receiver_loss_makes_the_block_partial_and_never_blocks_the_save(
    tmp_path, sessions, caplog
):
    coordinator = _coordinator(tmp_path, livekit_source=_Source(loss_error=RuntimeError("receiver gone")))
    await coordinator.open()
    coordinator.set_task("t")
    with caplog.at_level(logging.ERROR):
        result = await _take(coordinator, 1)
    await coordinator.close()
    assert result.disposition is Disposition.KEPT
    pipeline = sessions[0][1]["pipeline"]
    assert pipeline["status"] == "partial" and pipeline["unavailable"] == ["livekit_receiver"]
    assert "livekit_receiver" not in pipeline and "receiver loss failed" in caplog.text


async def test_a_source_that_reports_no_loss_is_listed_as_unavailable_not_as_complete(tmp_path, sessions):
    coordinator = _coordinator(tmp_path, livekit_source=_Source(loss=None))
    await coordinator.open()
    coordinator.set_task("t")
    await _take(coordinator, 1)
    await coordinator.close()
    pipeline = sessions[0][1]["pipeline"]
    assert pipeline["status"] == "partial" and pipeline["unavailable"] == ["livekit_receiver"]


async def test_unreadable_timing_evidence_is_listed_and_the_take_keeps_its_tracking_timing(
    tmp_path, sessions, monkeypatch, caplog
):
    timings: list[dict] = []
    original = RecordingService.set_episode_timing
    monkeypatch.setattr(
        RecordingService, "set_episode_timing", lambda self, eid, t: (timings.append(t), original(self, eid, t))[1]
    )
    source = _Source(loss={"cam": {"received": 1}}, timing_error=RuntimeError("clock sync gone"))
    coordinator = _coordinator(tmp_path, livekit_source=source)
    await coordinator.open()
    coordinator.set_task("t")
    with caplog.at_level(logging.ERROR):
        result = await _take(coordinator, 1)
    await coordinator.close()
    assert result.disposition is Disposition.KEPT
    pipeline = sessions[0][1]["pipeline"]
    assert pipeline["status"] == "partial" and pipeline["unavailable"] == ["livekit_timing"]
    assert pipeline["livekit_receiver"] == {"cam": {"received": 1}}
    assert set(timings[0]) == {"event_time"} and "timing evidence failed" in caplog.text


async def test_both_livekit_blocks_unreadable_lists_both_in_order(tmp_path, sessions):
    source = _Source(loss_error=RuntimeError("a"), timing_error=RuntimeError("b"))
    coordinator = _coordinator(tmp_path, livekit_source=source)
    await coordinator.open()
    coordinator.set_task("t")
    await _take(coordinator, 1)
    await coordinator.close()
    assert sessions[0][1]["pipeline"]["unavailable"] == ["livekit_timing", "livekit_receiver"]


async def test_a_readable_livekit_source_makes_the_block_complete(tmp_path, sessions):
    coordinator = _coordinator(tmp_path, livekit_source=_Source(loss={"cam": {"received": 2}}, timing=None))
    await coordinator.open()
    coordinator.set_task("t")
    await _take(coordinator, 1)
    await coordinator.close()
    pipeline = sessions[0][1]["pipeline"]
    assert pipeline["status"] == "complete" and pipeline["livekit_receiver"] == {"cam": {"received": 2}}


# --- _attach_evidence ----------------------------------------------------------------


class _RecordingService:
    """Remembers what it was given; may raise from either setter."""

    def __init__(self, timing_error=None, session_error=None) -> None:
        self.timing, self.sessions, self.mock_sources = [], [], []
        self._timing_error, self._session_error = timing_error, session_error

    def set_episode_timing(self, episode_id, timing) -> None:
        self.timing.append(timing)
        if self._timing_error is not None:
            raise self._timing_error

    def set_episode_mock_sources(self, episode_id, sources) -> None:
        self.mock_sources.append(frozenset(sources))

    def set_episode_capture_session(self, episode_id, facts) -> None:
        self.sessions.append(facts)
        if self._session_error is not None:
            raise self._session_error


def _bare_coordinator(tmp_path: Path, **kw) -> RecordingSessionCoordinator:
    """A coordinator that is never opened, for calling its evidence step directly."""
    return RecordingSessionCoordinator(
        make_config_factory(tmp_path), queue_capacity=4, readiness_check=ALWAYS_READY, **kw
    )


@pytest.mark.parametrize(
    ("pipeline", "status"),
    [
        ({"status": "complete", "ingress": {}}, "partial"),  # the take ended before its sources did
        ({"status": "partial", "unavailable": ["livekit_receiver"]}, "partial"),
        ({"status": "unavailable"}, "unavailable"),  # an unreadable block stays unavailable, never upgraded
        (None, "unavailable"),  # nothing was gathered at all
    ],
)
def test_an_interrupted_takes_pipeline_is_never_complete_and_names_the_interruption(tmp_path, pipeline, status):
    coordinator = _bare_coordinator(tmp_path)
    coordinator._pipeline_evidence = pipeline
    service = _RecordingService()
    coordinator._attach_evidence(service, "e1", interrupted="capture lost: unplugged")
    (facts,) = service.sessions
    assert facts["pipeline"]["status"] == status
    assert facts["pipeline"]["interrupted"] == "capture lost: unplugged"
    assert coordinator._pipeline_evidence is None  # consumed: it cannot describe the next take


def test_a_saved_takes_pipeline_is_attached_unchanged(tmp_path):
    coordinator = _bare_coordinator(tmp_path)
    coordinator._pipeline_evidence = {"status": "complete"}
    service = _RecordingService()
    coordinator._attach_evidence(service, "e1")
    assert service.sessions == [{"pipeline": {"status": "complete"}}]


def test_timing_evidence_is_consumed_once_and_a_raising_setter_is_logged_not_raised(tmp_path, caplog):
    coordinator = _bare_coordinator(tmp_path)
    coordinator._timing_evidence = {"event_time": {}}
    service = _RecordingService(timing_error=RuntimeError("closed"))
    with caplog.at_level(logging.ERROR):
        coordinator._attach_evidence(service, "e1")
    assert service.timing == [{"event_time": {}}] and coordinator._timing_evidence is None
    assert "timing evidence could not be recorded" in caplog.text


def test_malformed_facts_and_raising_setters_never_raise(tmp_path, caplog):
    coordinator = _bare_coordinator(tmp_path, capture_facts=lambda: {"bad": object()})
    coordinator._timing_evidence = {"event_time": {}}
    coordinator._pipeline_evidence = {"status": "complete"}
    service = _RecordingService(timing_error=ValueError("t"), session_error=OSError("s"))
    with caplog.at_level(logging.ERROR):
        coordinator._attach_evidence(service, "e1", interrupted="x")
    assert len(service.sessions) == 2  # the merged facts, then the pipeline alone


# --- an interrupted take keeps its evidence ------------------------------------------


async def _wait_for_recovery_required(coordinator: RecordingSessionCoordinator) -> None:
    """Wait until the failure settlement has retained the take and freed the operation slot."""
    for _ in range(300):
        snapshot = coordinator.snapshot()
        if snapshot.service.phase is RecordingPhase.RECOVERY_REQUIRED and snapshot.active_operation is None:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the take was not retained")


def _retained_manifest(tmp_path: Path, episode):
    """The manifest on disk of the retained take ``episode``."""
    return read_manifest(
        tmp_path / "out" / episode.session_id / ".recording" / f"episode_{episode.episode_index}.json"
    )


async def test_a_take_lost_with_the_capture_keeps_its_timing_capture_session_and_counts_in_the_manifest(
    tmp_path,
):
    source = _Source(loss={"cam": {"received": 4}}, timing={"clock_mapping": {"mappings": [1]}})
    coordinator = _coordinator(tmp_path, livekit_source=source, capture_facts=lambda: {"session_id": "s1"})
    await coordinator.open()
    coordinator.set_task("t")
    episode = await coordinator.start_episode()
    for i in range(3):
        coordinator.on_capture_frame(dataclasses.replace(_fake_tracking_frame(), sequence=i))
    coordinator.on_capture_lost("mock capture stopped")
    await _wait_for_recovery_required(coordinator)

    manifest = _retained_manifest(tmp_path, episode)
    assert manifest.storage_phase == "WRITING" and manifest.schema_version == MANIFEST_SCHEMA_VERSION
    assert manifest.counts == {
        "pico_controller": {"accepted": 3, "written": 3},
        "manus_glove": {"accepted": 3, "written": 3},
    }
    timing = manifest.evidence["timing"]
    assert timing["clock_mapping"] == {"mappings": [1]} and "event_time" in timing
    session = manifest.evidence["capture_session"]
    assert session["session_id"] == "s1"
    assert session["pipeline"]["status"] == "partial"
    assert "capture lost: mock capture stopped" in session["pipeline"]["interrupted"]
    assert session["pipeline"]["ingress"]["by_source"]["tracking"]["offered"] == 3
    assert session["pipeline"]["livekit_receiver"] == {"cam": {"received": 4}}
    await coordinator.close()


async def test_a_take_interrupted_with_an_unreadable_receiver_is_partial_for_both_reasons(tmp_path):
    coordinator = _coordinator(tmp_path, livekit_source=_Source(loss_error=RuntimeError("gone")))
    await coordinator.open()
    coordinator.set_task("t")
    episode = await coordinator.start_episode()
    coordinator.on_capture_lost("unplugged")
    await _wait_for_recovery_required(coordinator)
    pipeline = _retained_manifest(tmp_path, episode).evidence["capture_session"]["pipeline"]
    assert pipeline["status"] == "partial" and pipeline["unavailable"] == ["livekit_receiver"]
    assert "unplugged" in pipeline["interrupted"]
    await coordinator.close()


async def test_a_stop_after_a_known_rejection_keeps_the_evidence_with_the_pipeline_partial(tmp_path):
    coordinator = _coordinator(tmp_path)
    await coordinator.open()
    coordinator.set_task("t")
    episode = await coordinator.start_episode()
    coordinator.on_capture_frame(_fake_tracking_frame())
    coordinator._readiness_check = lambda: (False, "the camera went away")
    result = await coordinator.stop_episode(episode.episode_id)
    assert result.disposition is Disposition.RECOVERY_REQUIRED
    evidence = _retained_manifest(tmp_path, episode).evidence
    assert evidence["capture_session"]["pipeline"]["status"] == "partial"
    assert "the camera went away" in evidence["capture_session"]["pipeline"]["interrupted"]
    assert "event_time" in evidence["timing"]
    await coordinator.close()


async def test_an_ingress_rejection_after_overflow_is_counted_in_the_retained_take(tmp_path):
    coordinator = RecordingSessionCoordinator(
        make_config_factory(tmp_path, numeric_sources=(PICO_CONTROLLER_SPEC, MANUS_GLOVE_SPEC)),
        queue_capacity=1,
        readiness_check=ALWAYS_READY,
    )
    await coordinator.open()
    coordinator.set_task("t")
    episode = await coordinator.start_episode()
    for i in range(6):  # all offered in one event-loop step, so only one fits the queue
        coordinator.on_capture_frame(dataclasses.replace(_fake_tracking_frame(), sequence=i))
    await _wait_for_recovery_required(coordinator)
    ingress = _retained_manifest(tmp_path, episode).evidence["capture_session"]["pipeline"]["ingress"]
    assert ingress["rejected"] == 1 and ingress["by_source"]["tracking"]["rejected"] == 1
    assert ingress["by_source"]["tracking"]["offered"] == ingress["offered"] <= 3
    await coordinator.close()


# --- diagnostics never change the disposition ------------------------------------------


@pytest.fixture
def broken_setters(monkeypatch):
    """Make both evidence setters of the real service raise."""

    def boom(self, episode_id, value):
        raise RuntimeError("cannot attach")

    monkeypatch.setattr(RecordingService, "set_episode_timing", boom)
    monkeypatch.setattr(RecordingService, "set_episode_capture_session", boom)


async def test_raising_evidence_setters_leave_a_clean_take_kept(tmp_path, broken_setters):
    coordinator = _coordinator(tmp_path)
    await coordinator.open()
    coordinator.set_task("t")
    result = await _take(coordinator, 2)
    await coordinator.close()
    assert result.disposition is Disposition.KEPT


async def test_a_raising_facts_provider_and_malformed_facts_leave_a_clean_take_kept(tmp_path):
    for facts in (lambda: (_ for _ in ()).throw(RuntimeError("no client")), lambda: {"bad": object()}):
        coordinator = _coordinator(tmp_path / str(id(facts)), capture_facts=facts)
        await coordinator.open()
        coordinator.set_task("t")
        result = await _take(coordinator, 1)
        await coordinator.close()
        assert result.disposition is Disposition.KEPT


async def test_raising_evidence_setters_leave_an_interruption_recovery_required(tmp_path, broken_setters):
    coordinator = _coordinator(tmp_path)
    await coordinator.open()
    coordinator.set_task("t")
    episode = await coordinator.start_episode()
    coordinator.on_capture_lost("unplugged")
    await _wait_for_recovery_required(coordinator)
    assert coordinator.snapshot().service.last_result.disposition is Disposition.RECOVERY_REQUIRED
    assert _retained_manifest(tmp_path, episode).evidence is None  # nothing could be attached, and that is all
    await coordinator.close()


async def test_a_raising_facts_provider_leaves_an_interruption_recovery_required(tmp_path):
    def boom():
        raise RuntimeError("no client")

    coordinator = _coordinator(tmp_path, capture_facts=boom)
    await coordinator.open()
    coordinator.set_task("t")
    episode = await coordinator.start_episode()
    coordinator.on_capture_lost("unplugged")
    await _wait_for_recovery_required(coordinator)
    evidence = _retained_manifest(tmp_path, episode).evidence
    assert coordinator.snapshot().service.last_result.disposition is Disposition.RECOVERY_REQUIRED
    assert evidence["capture_session"]["pipeline"]["status"] == "partial"  # the pipeline survives without facts
    await coordinator.close()
