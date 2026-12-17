# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What the capture checks do to a take recorded through the real coordinator and the real service.

Frames are built in the test (see qc_takes.py) and the session is configured by the application's own factory,
so these are the checks, thresholds and dispositions a station gets: a stalled camera rejects the take and
removes its media, a frozen stream marks it bad, a healthy take is judged rather than skipped, and the
thresholds are the ones in the documented file and the station's section.
"""

from __future__ import annotations

import pytest
import zarr

from egocap.recording.capture_qc_policy import load_policy, resolve_policy
from egocap.recording.episode_layout import read_manifest
from egocap_web import recording_adapter
from recording_service import Disposition, QcDecision, RecordingPhase
from tests.backend.qc_takes import changed, make_coordinator, offer, record, take_frames, tree


def _no_hand_tracked(tracking, sensors=False):
    """The adapter's glove row when neither wrist is tracked: no row, and the reason for each side."""
    return None, (recording_adapter.SKIP_WRIST_INVALID, recording_adapter.SKIP_WRIST_INVALID)


async def _kept_first(coordinator):
    """Give the session a kept take, so a later removal has other data beside it to leave alone."""
    coordinator.set_task("pour water")
    result = await record(coordinator)
    assert result.disposition is Disposition.KEPT
    return result


async def test_a_healthy_take_with_only_a_capture_server_camera_is_judged_and_kept(tmp_path):
    coordinator = make_coordinator(tmp_path / "out")
    coordinator.set_task("pour water")
    result = await record(coordinator)
    assert result.disposition is Disposition.KEPT and result.qc_decision is QcDecision.PASSED
    attrs = zarr.open_group(str(result.final_path), mode="r").attrs
    assert attrs["domain_checks"] == "EXECUTED" and attrs["capture_qc_decision"] == "PASSED"
    assert attrs["bad_episode"] is False and attrs["quarantined"] is False
    assert attrs["freeze_check_passed"] is True and attrs["capture_qc_warnings"] == []
    ran = {entry["name"]: entry["outcome"] for entry in attrs["capture_qc_results"]}
    assert ran == {
        "camera_min_fps:head_human_camera": "PASSED",
        "sustained_freeze:pico_controller/head_pose": "PASSED",
        "sustained_freeze:pico_controller/left_pose": "PASSED",
        "sustained_freeze:pico_controller/right_pose": "PASSED",
        "tracking_gap_warning:pico_controller": "PASSED",
        "duration_warning": "PASSED",
        "synthetic_capture": "PASSED",
        "flat_motion:pico_controller/head_pose": "PASSED",
        "flat_motion:pico_controller/left_pose": "PASSED",
        "flat_motion:pico_controller/right_pose": "PASSED",
        "dead_stream:pico_controller/head_pose": "PASSED",
        "dead_stream:pico_controller/left_pose": "PASSED",
        "dead_stream:pico_controller/right_pose": "PASSED",
        "zero_pose:pico_controller/head_pose": "PASSED",
        "zero_pose:pico_controller/left_pose": "PASSED",
        "zero_pose:pico_controller/right_pose": "PASSED",
        "frame_drops:head_human_camera": "PASSED",
        "camera_rate_measurable:head_human_camera": "PASSED",
        "camera_fps_deviation:head_human_camera": "PASSED",
        "resolution:head_human_camera": "PASSED",
    }
    await coordinator.close()


async def test_the_take_names_the_documented_file_its_thresholds_came_from(tmp_path):
    policy = load_policy(station={"guardrails": {"freeze_seconds": 1.5}})
    coordinator = make_coordinator(tmp_path / "out", policy)
    coordinator.set_task("pour water")
    result = await record(coordinator)
    stored = zarr.open_group(str(result.final_path), mode="r").attrs["capture_qc_policy"]
    assert stored["algorithm_version"] == 5 and stored["freeze_seconds"] == 1.5
    assert stored["camera_min_fps_ratio"] == 0.86 and stored["camera_expected_fps"] == [
        ["head_human_camera", 30.0]
    ]
    assert stored["source"] == {
        "defaults_file": "data_check_config.yaml",
        "defaults_sha256": policy.source.defaults_sha256,
        "station_overrides": {"guardrails.freeze_seconds": 1.5},
    }
    assert "/" not in stored["source"]["defaults_file"]
    await coordinator.close()


async def test_a_camera_with_a_one_second_hole_in_a_two_second_take_is_rejected_and_its_media_removed(tmp_path):
    root = tmp_path / "out"
    coordinator = make_coordinator(root)
    kept = await _kept_first(coordinator)
    (root / "notes.txt").write_text("operator notes")
    before = tree(root)
    result = await record(coordinator, take_frames(camera_hole=1.0))
    assert result.disposition is Disposition.REJECTED and result.qc_decision is QcDecision.REJECTED_CAMERA
    assert result.final_path is None and result.pending_path is None and result.quarantine_path is None
    session = kept.final_path.parent
    assert not (session / "episode_1.pending").exists() and not (session / "episode_1").exists()
    # Nothing but the rejected take's own manifest and the session's failure log is new, and no other file was
    # removed or rewritten.
    new = {f"{session.name}/.recording/episode_1.json", f"{session.name}/errors.jsonl"}
    assert changed(before, tree(root)) == (set(), new, set())
    manifest = read_manifest(session / ".recording" / "episode_1.json")
    assert (manifest.storage_phase, manifest.finalization) == ("REJECTED", "REMOVE")
    # Slow over its own frames, and short of the frames a take of two seconds holds.
    assert result.capture_quality.issues == (
        "head_human_camera: 15.50 fps average is below 0.86 x 30.0 = 25.80",
        "head_human_camera: 32 frame(s) recorded of the 60.0 a 2.00s take holds at 30.0 fps (needs 49.0)",
    )
    # The session records again straight away.
    assert coordinator.snapshot().service.phase is RecordingPhase.IDLE
    assert (await record(coordinator)).disposition is Disposition.KEPT
    await coordinator.close()


async def test_the_same_slow_camera_passes_when_the_station_lowers_the_ratio(tmp_path):
    station = {"guardrails": {"camera_min_fps_ratio": 0.5}}
    coordinator = make_coordinator(tmp_path / "out", load_policy(station=station))
    coordinator.set_task("pour water")
    result = await record(coordinator, take_frames(camera_hole=1.0))
    # 15.5 fps is above 0.5 x 30: the threshold came from the station's section, not from the code.
    assert result.disposition is Disposition.KEPT and result.qc_decision is QcDecision.PASSED
    attrs = zarr.open_group(str(result.final_path), mode="r").attrs
    assert attrs["capture_qc_policy"]["camera_min_fps_ratio"] == 0.5
    # The stall is still recorded: as dropped frames and as a rate far from the declared one.
    assert any("dropped frames" in warning for warning in attrs["capture_qc_warnings"])
    assert any("below the expected 30.0" in warning for warning in attrs["capture_qc_warnings"])
    await coordinator.close()


async def test_a_take_whose_head_pose_never_changes_is_quarantined_by_default(tmp_path):
    root = tmp_path / "out"
    coordinator = make_coordinator(root)
    coordinator.set_task("pour water")
    result = await record(coordinator, take_frames(frozen_head=True))
    assert result.disposition is Disposition.QUARANTINED and result.qc_decision is QcDecision.FLAGGED_BAD
    assert result.quarantine_path == root / "_quarantine" / result.session_id / "episode_0"
    assert result.final_path is None and not (root / result.session_id / "episode_0").exists()
    attrs = zarr.open_group(str(result.quarantine_path), mode="r").attrs
    assert attrs["capture_qc_decision"] == "FLAGGED_BAD" and attrs["bad_episode"] is True
    assert attrs["quarantined"] is True and attrs["freeze_check_passed"] is False
    assert attrs["freeze_check_issues"] == [
        "pico_controller/head_pose: no motion for 2.00s (limit 1.0s, eps 1e-06)"
    ]
    assert coordinator.snapshot().service.phase is RecordingPhase.IDLE
    await coordinator.close()


async def test_with_the_station_switch_off_the_frozen_take_is_kept_with_its_session_and_flagged(tmp_path):
    root = tmp_path / "out"
    coordinator = make_coordinator(root, resolve_policy({}, {"guardrails": {"quarantine": False}}))
    coordinator.set_task("pour water")
    result = await record(coordinator, take_frames(frozen_head=True))
    assert result.disposition is Disposition.KEPT and result.qc_decision is QcDecision.FLAGGED_BAD
    assert result.final_path == root / result.session_id / "episode_0" and not (root / "_quarantine").exists()
    attrs = zarr.open_group(str(result.final_path), mode="r").attrs
    assert attrs["capture_qc_decision"] == "FLAGGED_BAD" and attrs["bad_episode"] is True
    assert attrs["quarantined"] is False
    await coordinator.close()


async def test_where_gloves_are_expected_a_frozen_glove_stream_marks_the_take_bad_by_name(tmp_path):
    policy = resolve_policy({}, {"guardrails": {"gloves_expected": True, "quarantine": False}})
    coordinator = make_coordinator(tmp_path / "out", policy)
    coordinator.set_task("pour water")
    result = await record(coordinator, take_frames(frozen_hands=True))
    assert result.disposition is Disposition.KEPT and result.qc_decision is QcDecision.FLAGGED_BAD
    assert result.capture_quality.issues == (
        "manus_glove/left_hand_pose: no motion for 2.00s (limit 1.0s, eps 1e-06)",
        "manus_glove/right_hand_pose: no motion for 2.00s (limit 1.0s, eps 1e-06)",
    )
    await coordinator.close()


async def test_where_gloves_are_not_expected_still_hands_do_not_mark_the_take_bad(tmp_path):
    coordinator = make_coordinator(tmp_path / "out")
    coordinator.set_task("pour water")
    result = await record(coordinator, take_frames(frozen_hands=True))
    assert result.disposition is Disposition.KEPT and result.qc_decision is QcDecision.PASSED
    assert not any("manus_glove" in r.name for r in result.capture_quality.check_results)
    await coordinator.close()


async def test_a_take_shorter_than_the_minimum_is_kept_with_a_duration_warning(tmp_path):
    coordinator = make_coordinator(tmp_path / "out")
    coordinator.set_task("pour water")
    result = await record(coordinator, take_frames(seconds=0.5))
    assert result.disposition is Disposition.KEPT and result.qc_decision is QcDecision.PASSED
    assert "the take lasted 0.50s, outside 1.0s to 600.0s" in result.capture_quality.warnings
    await coordinator.close()


async def test_a_station_that_expects_gloves_rejects_a_take_with_no_glove_row(tmp_path, monkeypatch):
    from egocap_web import recording_adapter

    policy = resolve_policy({}, {"guardrails": {"gloves_expected": True}})
    coordinator = make_coordinator(tmp_path / "out", policy)
    coordinator.set_task("pour water")
    with_gloves = await record(coordinator)
    assert with_gloves.disposition is Disposition.KEPT and with_gloves.qc_decision is QcDecision.PASSED
    judged = {r.name for r in with_gloves.capture_quality.check_results}
    assert "sustained_freeze:manus_glove/left_hand_pose" in judged and "tracking_gap_warning:manus_glove" in judged
    # No hand is tracked: the adapter omits every glove row, and a required source without rows fails integrity.
    monkeypatch.setattr(recording_adapter, "build_manus_glove_row", _no_hand_tracked)
    without = await record(coordinator)
    # Integrity is judged first; nothing of capture quality was measured, which is recorded as skipped.
    assert without.disposition is Disposition.REJECTED and without.qc_decision is QcDecision.SKIPPED
    assert without.quality.issues == ("manus_glove: required source has no rows",)
    # An integrity failure keeps the data where it is for inspection.
    assert without.pending_path is not None and without.pending_path.is_dir()
    await coordinator.close()


async def test_a_station_that_expects_gloves_keeps_a_calibration_take_with_no_glove_row(tmp_path, monkeypatch):
    from egocap_web import recording_adapter

    policy = resolve_policy({}, {"guardrails": {"gloves_expected": True}})
    coordinator = make_coordinator(tmp_path / "out", policy)
    coordinator.set_task("calibration")
    monkeypatch.setattr(recording_adapter, "build_manus_glove_row", _no_hand_tracked)
    episode = await coordinator.start_episode("alex", exempt_from_capture_checks=True)
    offer(coordinator, take_frames())
    result = await coordinator.stop_episode(episode.episode_id)
    # The tool that started it judges it: with no hand tracked it is still a whole take.
    assert result.disposition is Disposition.KEPT and result.qc_decision is QcDecision.SKIPPED
    assert result.quality.issues == ()
    # The other required sources are still asked of it: a take with no controller rows is rejected.
    monkeypatch.setattr(recording_adapter, "build_pico_controller_fields", lambda tracking: None)
    episode = await coordinator.start_episode("alex", exempt_from_capture_checks=True)
    offer(coordinator, take_frames())
    without = await coordinator.stop_episode(episode.episode_id)
    assert without.disposition is Disposition.REJECTED
    assert without.quality.issues == ("pico_controller: required source has no rows",)
    await coordinator.close()


async def test_switching_the_checks_off_records_every_take_as_skipped(tmp_path):
    coordinator = make_coordinator(tmp_path / "out", resolve_policy({"guardrails": {"enabled": False}}))
    coordinator.set_task("pour water")
    result = await record(coordinator, take_frames(camera_hole=1.0, frozen_head=True))
    assert result.disposition is Disposition.KEPT and result.qc_decision is QcDecision.SKIPPED
    attrs = zarr.open_group(str(result.final_path), mode="r").attrs
    assert attrs["domain_checks"] == "SKIPPED" and attrs["capture_qc_decision"] == "SKIPPED"
    await coordinator.close()


async def test_a_session_cannot_open_while_the_policy_could_not_be_read(tmp_path):
    coordinator = make_coordinator(tmp_path / "out", None)
    coordinator.set_task("pour water")
    with pytest.raises(Exception, match="quality-check configuration is invalid"):
        await coordinator.start_episode("alex")
    assert not (tmp_path / "out").exists()
    await coordinator.close()
