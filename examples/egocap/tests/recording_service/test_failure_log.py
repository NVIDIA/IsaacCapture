# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A take the checks refuse gets one line in its session's failure log, and the log never decides a take.

Takes are built in the test (see synthetic.py) and recorded through the real service.
"""

import asyncio
import dataclasses
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from synthetic import make_config, record, submit_all, take_samples

import recording_service.native_recorder as native
import recording_service.recording_service as impl
from egocap.recording.episode_error_log import ERROR_LOG_FILENAME
from recording_service import CalibrationAsset, ConfigurationError, Disposition, Outcome, RecordingService


def _lines(session_path: Path) -> list[dict]:
    log = session_path / ERROR_LOG_FILENAME
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []


async def _open(config, own):
    service = own(RecordingService(config))
    return service, await service.open_session()


async def test_a_quarantined_take_writes_one_line_with_the_checks_reasons(tmp_path, own):
    service, session = await _open(make_config(tmp_path / "out", quarantine=True), own)
    result = await record(service, take_samples(frozen=True))
    assert result.disposition is Disposition.QUARANTINED
    (line,) = _lines(session.session_path)
    assert (line["episode_id"], line["kind"], line["verdict"]) == (
        result.episode_index,
        "data_check",
        "quarantined",
    )
    assert line["reasons"] == ["tracker/pose: no motion for 2.00s (limit 1.0s, eps 1e-06)"]
    assert line["reasons"] == list(result.capture_quality.issues) and line["ts"]


async def test_a_take_kept_flagged_bad_writes_one_line(tmp_path, own):
    service, session = await _open(make_config(tmp_path / "out"), own)
    result = await record(service, take_samples(frozen=True))
    assert result.disposition is Disposition.KEPT
    (line,) = _lines(session.session_path)
    assert (line["kind"], line["verdict"]) == ("data_check", "flagged")
    assert line["reasons"] == list(result.capture_quality.issues)


async def test_a_camera_rejection_writes_one_line(tmp_path, own):
    service, session = await _open(make_config(tmp_path / "out"), own)
    result = await record(service, take_samples(camera_hole=1.0))
    assert result.disposition is Disposition.REJECTED
    (line,) = _lines(session.session_path)
    assert (line["kind"], line["verdict"]) == ("data_check", "rejected")
    assert line["reasons"] and line["reasons"] == list(result.capture_quality.issues)


async def test_an_integrity_rejection_writes_one_line_with_the_integrity_issues(tmp_path, own, monkeypatch):
    service, session = await _open(make_config(tmp_path / "out"), own)
    real_check = native.check_episode

    def failed(*args):
        return dataclasses.replace(real_check(*args), outcome=Outcome.FAILED, issues=("cam: rows missing",))

    monkeypatch.setattr(native, "check_episode", failed)
    result = await record(service)
    assert result.disposition is Disposition.REJECTED
    (line,) = _lines(session.session_path)
    assert (line["kind"], line["verdict"], line["reasons"]) == ("data_check", "rejected", ["cam: rows missing"])


async def test_a_kept_take_writes_nothing(tmp_path, own):
    service, session = await _open(make_config(tmp_path / "out", quarantine=True), own)
    result = await record(service)
    assert result.disposition is Disposition.KEPT
    assert not (session.session_path / ERROR_LOG_FILENAME).exists()


async def test_each_refused_take_of_a_session_has_its_own_line(tmp_path, own):
    service, session = await _open(make_config(tmp_path / "out", quarantine=True), own)
    await record(service, take_samples(frozen=True))
    await record(service)
    await record(service, take_samples(frozen=True))
    assert [line["episode_id"] for line in _lines(session.session_path)] == [0, 2]


async def test_an_unwritable_log_does_not_change_the_verdict(tmp_path, own, caplog):
    service, session = await _open(make_config(tmp_path / "out", quarantine=True), own)
    # A directory where the log goes: every append fails.
    (session.session_path / ERROR_LOG_FILENAME).mkdir()
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.episode_error_log"):
        result = await record(service, take_samples(frozen=True))
    assert result.disposition is Disposition.QUARANTINED and result.quarantine_path.is_dir()
    assert service.pending_episodes() == ()
    assert "Failed to append episode error log" in caplog.text


async def test_a_log_call_that_raises_does_not_change_the_verdict(tmp_path, own, monkeypatch, caplog):
    service, session = await _open(make_config(tmp_path / "out"), own)
    monkeypatch.setattr(impl, "log_episode_errors", lambda *_: (_ for _ in ()).throw(RuntimeError("no log")))
    with caplog.at_level(logging.WARNING):
        result = await record(service, take_samples(camera_hole=1.0))
    assert result.disposition is Disposition.REJECTED and service.pending_episodes() == ()
    assert "failure log line" in caplog.text and _lines(session.session_path) == []


async def test_a_take_finished_by_a_recovery_is_not_written_twice(tmp_path, own, monkeypatch):
    service, session = await _open(make_config(tmp_path / "out", quarantine=True), own)
    real_claim = impl.claim_quarantine_group
    monkeypatch.setattr(impl, "claim_quarantine_group", lambda *_: (_ for _ in ()).throw(OSError("io error")))
    result = await record(service, take_samples(frozen=True))
    # Judged already, so its line is there while it waits.
    assert result.disposition is Disposition.RECOVERY_REQUIRED and len(_lines(session.session_path)) == 1
    monkeypatch.setattr(impl, "claim_quarantine_group", real_claim)
    recovered = await service.recover_episode(result.episode_id)
    assert recovered.disposition is Disposition.QUARANTINED and len(_lines(session.session_path)) == 1


async def test_a_line_that_could_not_be_written_is_written_by_the_recovery(tmp_path, own, monkeypatch):
    service, session = await _open(make_config(tmp_path / "out", quarantine=True), own)
    monkeypatch.setattr(impl, "log_episode_errors", lambda *_: (_ for _ in ()).throw(OSError("io error")))
    monkeypatch.setattr(impl, "claim_quarantine_group", lambda *_: (_ for _ in ()).throw(OSError("io error")))
    result = await record(service, take_samples(frozen=True))
    assert result.disposition is Disposition.RECOVERY_REQUIRED and _lines(session.session_path) == []
    monkeypatch.undo()
    recovered = await service.recover_episode(result.episode_id)
    assert recovered.disposition is Disposition.QUARANTINED
    assert [line["verdict"] for line in _lines(session.session_path)] == ["quarantined"]


async def test_a_take_judged_after_a_restart_gets_its_line_then(tmp_path, own, monkeypatch):
    root = tmp_path / "out"
    service, session = await _open(make_config(root, quarantine=True), own)
    # The capture check cannot run, so the take stays SEALED: nothing has judged it and nothing is written.
    monkeypatch.setattr(native, "check_capture_quality", lambda *_: (_ for _ in ()).throw(OSError("unreadable")))
    result = await record(service, take_samples(frozen=True))
    assert result.disposition is Disposition.RECOVERY_REQUIRED and _lines(session.session_path) == []
    await service.close()
    monkeypatch.undo()
    restarted = own(RecordingService(make_config(root, quarantine=True)))
    await restarted.open_session(session.session_id)
    recovered = await restarted.recover_episode(result.episode_id)
    assert recovered.disposition is Disposition.QUARANTINED
    (line,) = _lines(session.session_path)
    assert (line["episode_id"], line["kind"], line["verdict"]) == (
        result.episode_index,
        "data_check",
        "quarantined",
    )
    assert line["reasons"] == list(recovered.capture_quality.issues)


async def test_a_take_interrupted_while_it_is_recorded_writes_one_line_with_the_reason(tmp_path, own):
    service, session = await _open(make_config(tmp_path / "out"), own)
    episode = await service.start_episode("t", "op")
    await submit_all(service, episode.episode_id, take_samples(seconds=0.5))
    result = await service.interrupt_episode(episode.episode_id, "capture lost: a required source stopped")
    assert result.disposition is Disposition.RECOVERY_REQUIRED
    (line,) = _lines(session.session_path)
    assert (line["episode_id"], line["kind"], line["verdict"]) == (
        result.episode_index,
        "live_abort",
        "interrupted",
    )
    assert line["reasons"] == ["capture lost: a required source stopped"]
    # The take's index in its session, and the recorder's own name for it.
    assert line["episode"] == episode.episode_id == f"{session.session_id}/episode_{line['episode_id']}"


async def test_a_reason_that_names_a_file_says_it_from_the_output_root(tmp_path, own):
    root = tmp_path / "out"
    service, session = await _open(make_config(root), own)
    episode = await service.start_episode("t", "op")
    await submit_all(service, episode.episode_id, take_samples(seconds=0.5))
    video = session.session_path / "episode_0.pending" / "cam.mp4"
    await service.interrupt_episode(episode.episode_id, f"write failed: [Errno 5] input/output error: '{video}'")
    (line,) = _lines(session.session_path)
    said = f"write failed: [Errno 5] input/output error: '{session.session_id}/episode_0.pending/cam.mp4'"
    assert line["reasons"] == [said] and str(tmp_path) not in json.dumps(line)


def test_the_output_root_is_taken_off_a_path_and_never_out_of_a_name():
    sep = os.sep
    absolute = f"{sep}data{sep}out"
    inside = f"{absolute}{sep}session_a{sep}cam.mp4"
    assert (
        impl._from_output_root(f"write failed: '{inside}'", absolute) == f"write failed: 'session_a{sep}cam.mp4'"
    )
    assert impl._from_output_root(f"{inside} and {inside}", Path(absolute)) == (
        f"session_a{sep}cam.mp4 and session_a{sep}cam.mp4"
    )
    # A longer path that only holds the root, a sibling whose name starts like it, and the root alone.
    for kept in (f"{sep}mnt{absolute}{sep}cam.mp4", f"{absolute}put{sep}cam.mp4", f"under {absolute}"):
        assert impl._from_output_root(kept, absolute) == kept
    # A relative root is the start of a source's name, or part of a word: nothing is taken off.
    for root, kept in (("out", "out/pose: no motion for 2.00s"), ("data", "metadata/pose: rows missing")):
        assert impl._from_output_root(kept, root) == kept


async def test_a_relative_output_root_leaves_a_source_named_like_it_whole(tmp_path, own, monkeypatch):
    monkeypatch.chdir(tmp_path)
    service, session = await _open(make_config(Path("out")), own)
    episode = await service.start_episode("t", "op")
    await submit_all(service, episode.episode_id, take_samples(seconds=0.5))
    await service.interrupt_episode(episode.episode_id, "out/pose: no samples for 1.2s; metadata/out/pose lost")
    (line,) = _lines(session.session_path)
    assert line["reasons"] == ["out/pose: no samples for 1.2s; metadata/out/pose lost"]


@pytest.mark.parametrize("name", ["errors.jsonl", "ERRORS.JSONL", "Errors.jsonl"])
async def test_a_calibration_asset_named_like_the_failure_log_is_refused(tmp_path, name):
    source = tmp_path / "given.json"
    source.write_text("{}")
    root = tmp_path / "out"
    service = RecordingService(make_config(root, calibration_assets=(CalibrationAsset(name, source),)))
    with pytest.raises(ConfigurationError, match="failure log"):
        await service.open_session()
    # Refused before any effect: no session holds a copy that refusal lines would be appended to.
    assert not root.exists()


async def test_a_pipe_in_the_logs_place_does_not_hold_the_take(tmp_path, own):
    service, session = await _open(make_config(tmp_path / "out", quarantine=True), own)
    os.mkfifo(session.session_path / ERROR_LOG_FILENAME)
    # A log that waited for the pipe's other end would leave the take finalizing for ever.
    result = await asyncio.wait_for(record(service, take_samples(frozen=True)), timeout=30)
    assert result.disposition is Disposition.QUARANTINED and service.pending_episodes() == ()


async def test_an_interruption_with_an_unwritable_log_still_retains_the_take(tmp_path, own):
    service, session = await _open(make_config(tmp_path / "out"), own)
    (session.session_path / ERROR_LOG_FILENAME).mkdir()
    episode = await service.start_episode("t", "op")
    await submit_all(service, episode.episode_id, take_samples(seconds=0.5))
    result = await service.interrupt_episode(episode.episode_id, "capture lost")
    assert result.disposition is Disposition.RECOVERY_REQUIRED
    assert [p.episode_id for p in service.pending_episodes()] == [episode.episode_id]


def test_only_the_takes_the_checks_refused_have_a_refusal():
    def checked(finalization, decision):
        return SimpleNamespace(
            finalization=finalization,
            qc_decision=decision,
            quality={"issues": ["rows missing"]},
            capture_quality={"issues": ["pose frozen"]},
        )

    assert impl._refusal(checked("KEEP", "PASSED")) is None
    assert impl._refusal(checked("KEEP", "SKIPPED")) is None
    assert impl._refusal(checked("KEEP", None)) is None
    assert impl._refusal(checked("KEEP", "FLAGGED_BAD")) == ("flagged", ["pose frozen"])
    assert impl._refusal(checked("QUARANTINE", "FLAGGED_BAD")) == ("quarantined", ["pose frozen"])
    assert impl._refusal(checked("REMOVE", "REJECTED_CAMERA")) == ("rejected", ["pose frozen"])
    assert impl._refusal(checked("RETAIN", "SKIPPED")) == ("rejected", ["rows missing"])
