# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A take started as exempt from the capture checks is finalized unjudged; every other take is judged.

Takes are built in the test (see synthetic.py) and recorded through the real service and the real backend.
"""

import zarr
from synthetic import make_config, submit_all, take_samples

import recording_service.native_recorder as native
from egocap.recording.episode_layout import read_manifest
from recording_service import Disposition, NumericSample, QcDecision, RecordingService

#: A take the checks would reject (a camera at half its rate) and mark bad (a pose that never changes).
DEFECTIVE = take_samples(camera_hole=1.0, frozen=True)


async def _record(service, samples, **start):
    episode = await service.start_episode("t", "op", **start)
    await submit_all(service, episode.episode_id, samples)
    return await service.stop_episode(episode.episode_id)


async def test_an_exempt_take_is_kept_unjudged_and_its_metadata_says_it_was_exempt(tmp_path, own):
    service = own(RecordingService(make_config(tmp_path / "out", quarantine=True)))
    session = await service.open_session()
    result = await _record(service, DEFECTIVE, exempt_from_capture_checks=True)
    assert result.disposition is Disposition.KEPT and result.qc_decision is QcDecision.SKIPPED
    assert result.capture_quality is None and result.final_path == session.session_path / "episode_0"
    attrs = zarr.open_group(str(result.final_path), mode="r").attrs
    assert attrs["capture_qc_exempt"] is True and attrs["domain_checks"] == "SKIPPED"
    assert attrs["capture_qc_decision"] == "SKIPPED" and attrs["capture_qc_results"] == []
    assert attrs["bad_episode"] is False and attrs["quarantined"] is False
    assert attrs["integrity_check_passed"] is True
    manifest = read_manifest(session.session_path / ".recording" / "episode_0.json")
    assert manifest.capture_checks_exempt is True and manifest.capture_quality is None
    assert not (tmp_path / "out" / "_quarantine").exists()


async def test_the_same_take_started_the_ordinary_way_is_judged(tmp_path, own):
    service = own(RecordingService(make_config(tmp_path / "out", quarantine=True)))
    await service.open_session()
    rejected = await _record(service, DEFECTIVE)
    assert rejected.disposition is Disposition.REJECTED and rejected.qc_decision is QcDecision.REJECTED_CAMERA
    explicit = await _record(service, take_samples(frozen=True), exempt_from_capture_checks=False)
    assert explicit.disposition is Disposition.QUARANTINED
    kept = await _record(service, take_samples())
    attrs = zarr.open_group(str(kept.final_path), mode="r").attrs
    assert attrs["capture_qc_exempt"] is False and attrs["capture_qc_decision"] == "PASSED"


async def test_the_exemption_is_for_one_take_only(tmp_path, own):
    service = own(RecordingService(make_config(tmp_path / "out")))
    await service.open_session()
    assert (await _record(service, DEFECTIVE, exempt_from_capture_checks=True)).disposition is Disposition.KEPT
    following = await _record(service, DEFECTIVE)
    assert following.disposition is Disposition.REJECTED


async def test_an_exempt_take_is_still_checked_for_storage_integrity(tmp_path, own):
    service = own(RecordingService(make_config(tmp_path / "out")))
    await service.open_session()
    tracker_only = [sample for sample in take_samples() if isinstance(sample, NumericSample)]
    result = await _record(service, tracker_only, exempt_from_capture_checks=True)
    assert result.disposition is Disposition.REJECTED
    assert "cam: required source has no rows" in result.quality.issues


async def test_an_exempt_take_recovered_after_a_restart_is_still_exempt(tmp_path, own, monkeypatch):
    root = tmp_path / "out"
    service = own(RecordingService(make_config(root)))
    session = await service.open_session()
    real_check = native.check_episode
    monkeypatch.setattr(native, "check_episode", lambda *_: (_ for _ in ()).throw(OSError("busy")))
    left = await _record(service, DEFECTIVE, exempt_from_capture_checks=True)
    assert left.disposition is Disposition.RECOVERY_REQUIRED
    await service.close()
    monkeypatch.setattr(native, "check_episode", real_check)
    restarted = own(RecordingService(make_config(root)))
    await restarted.open_session(session.session_id)
    recovered = await restarted.recover_episode(left.episode_id)
    assert recovered.disposition is Disposition.KEPT and recovered.qc_decision is QcDecision.SKIPPED
    assert zarr.open_group(str(recovered.final_path), mode="r").attrs["capture_qc_exempt"] is True


def test_a_manifest_written_before_the_flag_existed_reads_as_not_exempt(tmp_path):
    import json

    from egocap.recording.episode_layout import EpisodeManifest, write_manifest

    session = tmp_path / "session_1"
    (session / ".recording").mkdir(parents=True)
    write_manifest(
        session,
        EpisodeManifest(
            session_id="session_1",
            episode_id="session_1/episode_0",
            episode_index=0,
            config_digest="d",
            task="t",
            operator="o",
            sources=[],
            pending_path="episode_0.pending",
            final_path="episode_0",
        ),
    )
    path = session / ".recording" / "episode_0.json"
    data = json.loads(path.read_text())
    del data["capture_checks_exempt"]
    path.write_text(json.dumps(data))
    assert read_manifest(path).capture_checks_exempt is False
