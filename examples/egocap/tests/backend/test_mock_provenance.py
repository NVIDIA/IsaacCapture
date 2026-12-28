# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A take is marked synthetic from the declarations on its streams and the rows recorded from them.

Every take here goes through the real coordinator and recording service (see qc_takes.py). Tracking provenance is
read from the descriptor each frame carries; video provenance from the LiveKit source's declared cameras.
"""

from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path

import pytest
import zarr

from capture_server import protocol as p
from egocap.recording.episode_layout import manifest_path, read_manifest
from egocap_web.calibration_frames import NewestFrames, WatchedLiveKitSource
from egocap_web.recording_adapter import mock_tracking_sources
from recording_service import Disposition, Outcome, QcDecision
from tests.backend import qc_takes
from tests.backend.qc_takes import CAMERA_NAME, make_coordinator, offer, take_frames
from tests.backend.test_recording_session import _tracking_descriptor
from tests.backend.test_recording_session_livekit import FakeSource

HEAD, CONTROLLERS, HANDS = p.SourceType.HEAD, p.SourceType.CONTROLLERS, p.SourceType.HANDS


def _mark(root: Path, result) -> bool | None:
    """The sealed value of the take's record, which its Zarr attribute must agree with when it kept one."""
    index = int(result.episode_id.rsplit("_", 1)[1])
    value = read_manifest(manifest_path(root / result.session_id, index)).synthetic_capture
    kept = result.final_path or result.quarantine_path
    if kept is not None and kept.exists():
        assert zarr.open_group(str(kept), mode="r").attrs.get("synthetic_capture") == value
    return value


class _Declared(FakeSource):
    """A LiveKit source whose cameras are declared generated."""

    mock = frozenset({CAMERA_NAME})


async def _take(coordinator, frames, **start):
    episode = await coordinator.start_episode("alex", **start)
    offer(coordinator, frames)
    return await coordinator.stop_episode(episode.episode_id)


# -- descriptor to source names --------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("declared", "names"),
    [
        ((), set()),
        ((HEAD,), {"pico_controller"}),
        ((CONTROLLERS,), {"pico_controller"}),
        ((HANDS,), {"manus_glove"}),
        ((HEAD, HANDS), {"pico_controller", "manus_glove"}),
    ],
)
def test_declared_tracking_groups_name_the_sources_they_feed(declared, names):
    description = dataclasses.replace(_tracking_descriptor(), mock_sources=declared)
    assert mock_tracking_sources(description) == names


# -- the take ---------------------------------------------------------------------------------------------------
async def test_a_mock_tracking_descriptor_marks_the_take_and_flags_it_bad_for_that_reason(tmp_path):
    coordinator = make_coordinator(tmp_path)
    coordinator.set_task("pour water")
    try:
        result = await _take(coordinator, take_frames(mock_sources=(HEAD,)))
    finally:
        await coordinator.close(final=True)
    assert _mark(tmp_path, result) is True
    assert result.qc_decision is QcDecision.FLAGGED_BAD
    # Nothing else is wrong with it: the one failed check is the one about where it came from.
    failed = [r.name for r in result.capture_quality.check_results if r.outcome is Outcome.FAILED]
    assert failed == ["synthetic_capture"]
    assert any("generated" in issue for issue in result.capture_quality.issues)
    # Kept and flagged: the take is neither lost nor deleted.
    assert result.disposition in (Disposition.KEPT, Disposition.QUARANTINED)
    assert (result.final_path or result.quarantine_path).exists()


async def test_the_same_recording_without_the_declaration_passes_every_check(tmp_path):
    coordinator = make_coordinator(tmp_path)
    coordinator.set_task("pour water")
    try:
        marked = await _take(coordinator, take_frames(mock_sources=(HEAD,)))
        real = await _take(coordinator, take_frames())
    finally:
        await coordinator.close(final=True)
    assert real.qc_decision is QcDecision.PASSED and real.disposition is Disposition.KEPT
    names = [r.name for r in marked.capture_quality.check_results]
    assert names == [r.name for r in real.capture_quality.check_results]
    differing = [
        a.name
        for a, b in zip(marked.capture_quality.check_results, real.capture_quality.check_results, strict=True)
        if (a.outcome, a.issues) != (b.outcome, b.issues)
    ]
    assert differing == ["synthetic_capture"]


async def test_a_declared_source_that_was_never_written_does_not_mark_the_take(tmp_path):
    class Elsewhere(FakeSource):
        mock = frozenset({"a_camera_this_station_does_not_record"})

    coordinator = make_coordinator(tmp_path, livekit_source=Elsewhere([]))
    coordinator.set_task("pour water")
    try:
        result = await _take(coordinator, take_frames())
    finally:
        await coordinator.close(final=True)
    assert _mark(tmp_path, result) is False
    assert result.qc_decision is QcDecision.PASSED


async def test_a_mock_camera_alone_marks_the_take(tmp_path):
    coordinator = make_coordinator(tmp_path, livekit_source=_Declared([]))
    coordinator.set_task("pour water")
    try:
        result = await _take(coordinator, take_frames())
    finally:
        await coordinator.close(final=True)
    assert _mark(tmp_path, result) is True
    assert result.qc_decision is QcDecision.FLAGGED_BAD


async def test_a_real_camera_beside_real_tracking_leaves_the_take_unmarked(tmp_path):
    coordinator = make_coordinator(tmp_path, livekit_source=FakeSource([]))
    coordinator.set_task("pour water")
    try:
        result = await _take(coordinator, take_frames())
    finally:
        await coordinator.close(final=True)
    assert _mark(tmp_path, result) is False


async def test_provenance_is_bound_per_take(tmp_path):
    coordinator = make_coordinator(tmp_path)
    coordinator.set_task("pour water")
    try:
        results = [
            await _take(coordinator, take_frames(mock_sources=(HEAD,))),
            await _take(coordinator, take_frames()),
            await _take(coordinator, take_frames(mock_sources=(HEAD,))),
        ]
    finally:
        await coordinator.close(final=True)
    session = tmp_path / results[0].session_id
    marks = [read_manifest(manifest_path(session, index)).synthetic_capture for index in range(3)]
    assert marks == [True, False, True]


async def test_a_source_changing_between_generated_and_real_retains_the_take_and_the_next_is_clean(tmp_path):
    coordinator = make_coordinator(tmp_path)
    coordinator.set_task("pour water")
    try:
        episode = await coordinator.start_episode("alex")
        mock_frames = take_frames(seconds=1.0, mock_sources=(HEAD,))
        real_frames = [f for f in take_frames(seconds=1.0) if not qc_takes.is_picture(f)]
        offer(coordinator, mock_frames[:30])
        # Later frames carry a different descriptor: the take cannot be labelled once.
        offer(coordinator, real_frames[-3:])
        for _ in range(500):
            if coordinator.pending_takes() and coordinator.snapshot().active_operation is None:
                break
            await asyncio.sleep(0.01)
        (pending,) = coordinator.pending_takes()
        assert pending.episode.episode_id == episode.episode_id
        await coordinator.discard_pending(episode.episode_id)
        clean = await _take(coordinator, take_frames())
    finally:
        await coordinator.close(final=True)
    assert clean.qc_decision is QcDecision.PASSED
    assert _mark(tmp_path, clean) is False


async def test_a_failed_handoff_never_seals_the_take_as_real(tmp_path, monkeypatch):
    coordinator = make_coordinator(tmp_path)
    coordinator.set_task("pour water")
    await coordinator.open()
    service = coordinator._service

    def refuse(*_args):
        raise RuntimeError("handoff failed")

    monkeypatch.setattr(service, "set_episode_mock_sources", refuse)
    episode = await coordinator.start_episode("alex")
    offer(coordinator, take_frames(mock_sources=(HEAD,)))
    try:
        with pytest.raises(Exception):  # noqa: B017, PT011 -- whatever the stop raises for the failed handoff
            await coordinator.stop_episode(episode.episode_id)
    finally:
        await coordinator.close(final=True)
    marks = [read_manifest(path).synthetic_capture for path in tmp_path.rglob(".recording/episode_*.json")]
    assert marks and False not in marks


@pytest.mark.parametrize(("source", "expected"), [(_Declared, True), (FakeSource, False)])
async def test_a_take_through_the_watched_wrapper_starts_and_is_marked_by_its_cameras_declaration(
    tmp_path, source, expected
):
    watched = WatchedLiveKitSource(source([]), NewestFrames())
    coordinator = make_coordinator(tmp_path, livekit_source=watched)
    coordinator.set_task("pour water")
    try:
        result = await _take(coordinator, take_frames())
    finally:
        await coordinator.close(final=True)
    assert _mark(tmp_path, result) is expected
    assert (result.qc_decision is QcDecision.FLAGGED_BAD) is expected
