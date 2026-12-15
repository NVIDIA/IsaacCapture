# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A take's calibration evidence (what its recorder read its calibration from) in the take's manifest.

The pending container does not outlive publication, so the manifest is where the evidence is kept: written
with the take's other evidence, restored when a retained or interrupted take is recovered. The native recorder
states no calibration, so a native take's manifest has none.
"""

import json
from pathlib import Path

import recording_service.native_recorder as native
from egocap.recording.episode_layout import EpisodeManifest, manifest_path, read_manifest, write_manifest
from recording_service import (
    Disposition,
    FieldSpec,
    NumericSample,
    NumericSourceSpec,
    QcConfig,
    RecordingService,
    ServiceConfig,
)
from recording_service.native_recorder import NativeFormat
from recording_service.recording_service import _Take

CALIBRATION = {"calibration_sha256": {"head_camera_extrinsics.json": "ab" * 32}, "camera_lag_taken_off_s": 0.06}
TIMING = {"event_time": {"pose": {"meaning": "host_poll_time", "qualified": False}}}
SESSION = {"session_id": "s1", "pipeline": {"status": "complete"}}


class CalibratedFormat(NativeFormat):
    """The native format whose recorders state a calibration, as the Human-1M recorder does."""

    @staticmethod
    def open_recorder(context):
        recorder = NativeFormat.open_recorder(context)
        recorder.calibration = dict(CALIBRATION)
        return recorder


def _config(root: Path) -> ServiceConfig:
    return ServiceConfig(
        output_root=root / "out",
        numeric_sources=(NumericSourceSpec("pose", (FieldSpec("v", "float64"),)),),
        video_sources=(),
        qc=QcConfig(required_sources=("pose",)),
    )


def _service(root: Path, own, *, calibrated=True) -> RecordingService:
    return own(RecordingService(_config(root), episode_format=CalibratedFormat() if calibrated else None))


async def _written(service: RecordingService):
    episode = await service.start_episode("t")
    service.set_episode_timing(episode.episode_id, TIMING)
    service.set_episode_capture_session(episode.episode_id, SESSION)
    for i in range(3):
        service.submit_sample(episode.episode_id, NumericSample("pose", 1.0 + i, 1.0 + i, {"v": float(i)}))
    return episode


def _stored_evidence(session_path: Path, episode) -> dict | None:
    """The evidence as written in the manifest file, read as raw JSON."""
    return json.loads((session_path / ".recording" / f"episode_{episode.episode_index}.json").read_text())[
        "evidence"
    ]


def _bare_take() -> _Take:
    manifest = EpisodeManifest(
        session_id="s", episode_id="s/episode_0", episode_index=0, config_digest="d", task="t", operator="",
        sources=[], pending_path="episode_0.pending", final_path="episode_0", storage_phase="WRITING",
        counts={},
    )  # fmt: skip
    return _Take(manifest, [], None)


def test_evidence_record_carries_the_calibration_beside_timing_and_the_capture_session():
    take = _bare_take()
    take.timing, take.capture_session, take.calibration = TIMING, SESSION, CALIBRATION
    assert take.evidence_record() == {"timing": TIMING, "capture_session": SESSION, "calibration": CALIBRATION}


def test_evidence_record_is_the_calibration_alone_when_there_is_nothing_else():
    take = _bare_take()
    take.calibration = CALIBRATION
    assert take.evidence_record() == {"calibration": CALIBRATION}


def test_evidence_record_omits_the_calibration_a_take_does_not_have():
    take = _bare_take()
    take.timing = TIMING
    assert take.evidence_record() == {"timing": TIMING}
    assert _bare_take().evidence_record() is None


async def test_a_native_take_has_no_calibration_in_its_manifest_evidence(tmp_path, own):
    service = _service(tmp_path, own, calibrated=False)
    session = await service.open_session()
    episode = await _written(service)
    await service.interrupt_episode(episode.episode_id, "capture lost")
    stored = _stored_evidence(tmp_path / "out" / session.session_id, episode)
    assert stored == {"timing": TIMING, "capture_session": SESSION}


async def test_an_interrupted_take_keeps_its_calibration_in_the_manifest(tmp_path, own):
    service = _service(tmp_path, own)
    session = await service.open_session()
    episode = await _written(service)
    await service.interrupt_episode(episode.episode_id, "capture lost")
    stored = _stored_evidence(tmp_path / "out" / session.session_id, episode)
    assert stored == {"timing": TIMING, "capture_session": SESSION, "calibration": CALIBRATION}


async def _sealed_retained(tmp_path, monkeypatch, own):
    """A take retained after it was sealed (the quality check could not run)."""
    service = _service(tmp_path, own)
    session = await service.open_session()
    episode = await _written(service)

    def unavailable(*_args):
        raise OSError("checker unavailable")

    monkeypatch.setattr(native, "check_episode", unavailable)
    result = await service.stop_episode(episode.episode_id)
    assert result.disposition is Disposition.RECOVERY_REQUIRED
    monkeypatch.undo()
    return service, episode, tmp_path / "out" / session.session_id


async def test_a_sealed_retained_take_keeps_its_calibration_in_the_manifest(tmp_path, monkeypatch, own):
    _service_, episode, session_path = await _sealed_retained(tmp_path, monkeypatch, own)
    assert _stored_evidence(session_path, episode)["calibration"] == CALIBRATION


async def test_a_take_finished_after_its_retention_keeps_the_calibration_in_the_final_manifest(
    tmp_path, monkeypatch, own
):
    service, episode, session_path = await _sealed_retained(tmp_path, monkeypatch, own)
    (pending,) = service.pending_episodes()
    assert (await service.recover_episode(pending.episode_id)).disposition is Disposition.KEPT
    assert _stored_evidence(session_path, episode)["calibration"] == CALIBRATION


async def test_recovery_by_a_fresh_service_restores_the_calibration_into_the_rewritten_manifest(
    tmp_path, monkeypatch, own
):
    service, episode, session_path = await _sealed_retained(tmp_path, monkeypatch, own)
    await service.close()
    fresh = _service(tmp_path, own)
    await fresh.open_session(session_path.name)
    (pending,) = fresh.pending_episodes()

    def unavailable(*_args):
        raise OSError("checker unavailable again")

    monkeypatch.setattr(native, "check_episode", unavailable)
    assert (await fresh.recover_episode(pending.episode_id)).disposition is Disposition.RECOVERY_REQUIRED
    assert _stored_evidence(session_path, episode)["calibration"] == CALIBRATION


def test_read_manifest_keeps_the_calibration_evidence(tmp_path):
    take = _bare_take()
    take.calibration = CALIBRATION
    take.manifest.evidence = take.evidence_record()
    write_manifest(tmp_path, take.manifest)
    assert read_manifest(manifest_path(tmp_path, 0)).evidence == {"calibration": CALIBRATION}
