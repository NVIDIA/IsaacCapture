# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Evidence of a take that did not finish normally: kept in its manifest and carried through recovery.

Runs the real service on a small numeric source, so it needs no recorded episode. A take that fails its
quality-check step is the way to hold a SEALED retained take.
"""

import json
from pathlib import Path

import pytest
import zarr

import recording_service.native_recorder as native
from egocap.recording.episode_layout import MANIFEST_SCHEMA_VERSION, read_manifest
from recording_service import (
    Disposition,
    FieldSpec,
    NumericSample,
    NumericSourceSpec,
    QcConfig,
    RecordingService,
    ServiceConfig,
)

TIMING = {"event_time": {"pose": {"meaning": "host_poll_time", "qualified": False}}}
SESSION = {"session_id": "s1", "pipeline": {"status": "complete", "ingress": {"offered": 3}}}


def _config(root: Path) -> ServiceConfig:
    """A service configuration with one numeric source."""
    return ServiceConfig(
        output_root=root / "out",
        numeric_sources=(NumericSourceSpec("pose", (FieldSpec("v", "float64"),)),),
        video_sources=(),
        qc=QcConfig(required_sources=("pose",)),
    )


async def _written(service: RecordingService, rows: int = 3, *, evidence: bool = True):
    """Start a take, optionally give it evidence, and write ``rows`` rows (all written before returning)."""
    episode = await service.start_episode("t")
    if evidence:
        service.set_episode_timing(episode.episode_id, TIMING)
        service.set_episode_capture_session(episode.episode_id, SESSION)
    for i in range(rows):
        service.submit_sample(episode.episode_id, NumericSample("pose", 1.0 + i, 1.0 + i, {"v": float(i)}))
    return episode


def _manifest_file(session_path: Path, episode) -> Path:
    """The recovery manifest of ``episode`` on disk."""
    return session_path / ".recording" / f"episode_{episode.episode_index}.json"


async def _sealed_retained(tmp_path, monkeypatch, own, *, evidence: bool = True):
    """A take retained after it was sealed (the quality check could not run); returns its service and episode."""
    service = own(RecordingService(_config(tmp_path)))
    session = await service.open_session()
    episode = await _written(service, evidence=evidence)

    def unavailable(*_args):
        raise OSError("checker unavailable")

    monkeypatch.setattr(native, "check_episode", unavailable)
    result = await service.stop_episode(episode.episode_id)
    assert result.disposition is Disposition.RECOVERY_REQUIRED
    monkeypatch.undo()
    return service, episode, tmp_path / "out" / session.session_id


async def test_an_interrupted_take_keeps_its_evidence_and_the_counts_so_far_in_the_manifest(tmp_path, own):
    service = own(RecordingService(_config(tmp_path)))
    session = await service.open_session()
    episode = await _written(service)
    result = await service.interrupt_episode(episode.episode_id, "capture lost")
    assert result.disposition is Disposition.RECOVERY_REQUIRED
    manifest = read_manifest(_manifest_file(tmp_path / "out" / session.session_id, episode))
    assert manifest.schema_version == MANIFEST_SCHEMA_VERSION and manifest.storage_phase == "WRITING"
    assert manifest.counts == {"pose": {"accepted": 3, "written": 3}}
    assert manifest.evidence == {"timing": TIMING, "capture_session": SESSION}


async def test_an_interrupted_take_without_evidence_records_none_rather_than_an_empty_block(tmp_path, own):
    service = own(RecordingService(_config(tmp_path)))
    session = await service.open_session()
    episode = await _written(service, evidence=False)
    await service.interrupt_episode(episode.episode_id, "capture lost")
    manifest = read_manifest(_manifest_file(tmp_path / "out" / session.session_id, episode))
    assert manifest.evidence is None and manifest.counts == {"pose": {"accepted": 3, "written": 3}}


async def test_an_interrupted_take_with_only_timing_keeps_only_timing(tmp_path, own):
    service = own(RecordingService(_config(tmp_path)))
    session = await service.open_session()
    episode = await service.start_episode("t")
    service.set_episode_timing(episode.episode_id, TIMING)
    await service.interrupt_episode(episode.episode_id, "capture lost")
    manifest = read_manifest(_manifest_file(tmp_path / "out" / session.session_id, episode))
    assert manifest.evidence == {"timing": TIMING}


async def test_a_sealed_retained_take_recovered_in_the_same_service_writes_its_capture_session(
    tmp_path, monkeypatch, own
):
    service, episode, _session_path = await _sealed_retained(tmp_path, monkeypatch, own)
    (pending,) = service.pending_episodes()
    assert pending.storage_phase == "SEALED"
    recovered = await service.recover_episode(pending.episode_id)
    assert recovered.disposition is Disposition.KEPT
    attrs = dict(zarr.open_group(str(recovered.final_path), mode="r").attrs)
    # The evidence never left memory, so it is not described as restored.
    assert attrs["capture_session"] == SESSION and attrs["timing"] == TIMING


async def test_a_sealed_retained_take_recovered_by_a_fresh_service_is_flagged_as_restored(
    tmp_path, monkeypatch, own
):
    service, episode, session_path = await _sealed_retained(tmp_path, monkeypatch, own)
    assert read_manifest(_manifest_file(session_path, episode)).evidence == {
        "timing": TIMING,
        "capture_session": SESSION,
    }
    await service.close()

    fresh = own(RecordingService(_config(tmp_path)))
    await fresh.open_session(session_path.name)
    (pending,) = fresh.pending_episodes()
    recovered = await fresh.recover_episode(pending.episode_id)
    assert recovered.disposition is Disposition.KEPT
    attrs = dict(zarr.open_group(str(recovered.final_path), mode="r").attrs)
    assert attrs["capture_session"] == {**SESSION, "restored_from_manifest": True}
    assert attrs["timing"] == TIMING


async def test_a_second_failed_recovery_keeps_the_restored_evidence_in_the_manifest(tmp_path, monkeypatch, own):
    service, episode, session_path = await _sealed_retained(tmp_path, monkeypatch, own)
    await service.close()
    fresh = own(RecordingService(_config(tmp_path)))
    await fresh.open_session(session_path.name)
    (pending,) = fresh.pending_episodes()

    def unavailable(*_args):
        raise OSError("checker unavailable again")

    monkeypatch.setattr(native, "check_episode", unavailable)
    assert (await fresh.recover_episode(pending.episode_id)).disposition is Disposition.RECOVERY_REQUIRED
    evidence = read_manifest(_manifest_file(session_path, episode)).evidence
    assert evidence["timing"] == TIMING
    assert evidence["capture_session"] == {**SESSION, "restored_from_manifest": True}


@pytest.mark.parametrize("version", [4, 3])
async def test_a_sealed_manifest_without_evidence_recovers_with_no_capture_session_and_no_timing(
    tmp_path, monkeypatch, own, version
):
    service, episode, session_path = await _sealed_retained(tmp_path, monkeypatch, own)
    await service.close()
    # Rewrite the record the way a recorder that predates the field left it.
    file = _manifest_file(session_path, episode)
    data = json.loads(file.read_text())
    del data["evidence"]
    data["schema_version"] = version
    file.write_text(json.dumps(data))

    fresh = own(RecordingService(_config(tmp_path)))
    await fresh.open_session(session_path.name)
    (pending,) = fresh.pending_episodes()
    assert pending.recoverable
    recovered = await fresh.recover_episode(pending.episode_id)
    assert recovered.disposition is Disposition.KEPT
    attrs = dict(zarr.open_group(str(recovered.final_path), mode="r").attrs)
    assert "capture_session" not in attrs and "timing" not in attrs
    assert (
        json.loads(file.read_text())["schema_version"] == MANIFEST_SCHEMA_VERSION
    )  # rewritten at the current one


async def test_evidence_with_non_string_keys_is_saved_with_string_keys_and_the_take_still_seals(tmp_path, own):
    service = own(RecordingService(_config(tmp_path)))
    session = await service.open_session()
    episode = await _written(service, evidence=False)
    counts = {"device_counts": {0: 1, "unknown": 2}}
    service.set_episode_timing(episode.episode_id, counts)
    service.set_episode_capture_session(episode.episode_id, counts)
    result = await service.stop_episode(episode.episode_id)
    assert result.disposition is Disposition.KEPT
    manifest = read_manifest(_manifest_file(tmp_path / "out" / session.session_id, episode))
    assert manifest.storage_phase != "WRITING"
    normalized = {"device_counts": {"0": 1, "unknown": 2}}
    assert manifest.evidence == {"timing": normalized, "capture_session": normalized}


@pytest.mark.parametrize("evidence", ["damaged", {"timing": "damaged", "capture_session": "damaged"}])
async def test_a_pending_take_with_damaged_evidence_can_still_be_discarded(tmp_path, own, evidence):
    service = own(RecordingService(_config(tmp_path)))
    session = await service.open_session()
    episode = await _written(service)
    await service.interrupt_episode(episode.episode_id, "capture lost")
    await service.close()
    file = _manifest_file(tmp_path / "out" / session.session_id, episode)
    data = json.loads(file.read_text())
    data["evidence"] = evidence
    file.write_text(json.dumps(data))

    fresh = own(RecordingService(_config(tmp_path)))
    await fresh.open_session(session.session_id)
    (pending,) = fresh.pending_episodes()
    assert (await fresh.discard_pending(pending.episode_id)).disposition is Disposition.DISCARDED
