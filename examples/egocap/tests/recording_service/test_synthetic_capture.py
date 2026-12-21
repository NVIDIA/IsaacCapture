# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A take is marked synthetic because a source its producer declared generated wrote a row.

Takes are built in the test (see synthetic.py) and recorded through the real service; the caller names the
generated sources with ``set_episode_mock_sources`` before the stop.
"""

import json

import pytest
import zarr
from synthetic import make_config, submit_all, take_samples

import recording_service.native_recorder as native
from egocap.recording import capture_qc
from egocap.recording.dataset_check import CheckResult, Outcome, QualityReport
from egocap.recording.episode_layout import manifest_path, read_manifest
from recording_service import Disposition, QcDecision, RecordingService


async def _record(service, mock=None, samples=None):
    """One take; ``mock`` is the handoff (None makes none)."""
    episode = await service.start_episode("t", "op")
    if mock is not None:
        service.set_episode_mock_sources(episode.episode_id, mock)
    await submit_all(service, episode.episode_id, take_samples() if samples is None else samples)
    return await service.stop_episode(episode.episode_id)


def _sealed_value(session, result):
    """The manifest value and the Zarr attribute of a finished take, which must agree."""
    attrs = zarr.open_group(str(result.final_path), mode="r").attrs
    manifest = read_manifest(manifest_path(session.session_path, 0)).synthetic_capture
    assert attrs.get("synthetic_capture") == manifest
    return manifest


async def _service(tmp_path, own):
    service = own(RecordingService(make_config(tmp_path / "out")))
    return service, await service.open_session()


@pytest.mark.parametrize(
    ("mock", "expected"),
    [
        ({"tracker"}, True),  # a generated tracker that wrote rows, beside a real camera
        ({"cam"}, True),  # a generated camera alone: a video-only mock
        ({"tracker", "cam"}, True),
        ({"tracker", "cam", "never_written"}, True),
        (set(), False),  # a producer that generated nothing
        ({"never_written"}, False),  # a marked source that wrote nothing
    ],
)
async def test_a_take_is_synthetic_when_a_marked_source_wrote_a_row(tmp_path, own, mock, expected):
    service, session = await _service(tmp_path, own)
    result = await _record(service, mock)
    assert result.disposition is Disposition.KEPT
    assert _sealed_value(session, result) is expected


async def test_the_same_selection_with_only_the_real_rows_written_is_not_synthetic(tmp_path, own):
    service, session = await _service(tmp_path, own)
    only_camera = [s for s in take_samples() if s.source == "cam"]
    result = await _record(service, {"tracker"}, only_camera)
    assert read_manifest(manifest_path(session.session_path, 0)).synthetic_capture is False
    assert result.final_path is None or _sealed_value(session, result) is False


async def test_a_take_with_no_handoff_does_not_say(tmp_path, own):
    service, session = await _service(tmp_path, own)
    result = await _record(service)
    assert read_manifest(manifest_path(session.session_path, 0)).synthetic_capture is None
    assert "synthetic_capture" not in zarr.open_group(str(result.final_path), mode="r").attrs


async def test_the_sealed_sources_are_sorted_and_only_those_that_wrote_rows(tmp_path, own):
    service, session = await _service(tmp_path, own)
    result = await _record(service, {"tracker", "cam", "never_written"})
    sealed = read_manifest(manifest_path(session.session_path, 0)).synthetic_sources
    assert sealed == ["cam", "tracker"]
    assert list(zarr.open_group(str(result.final_path), mode="r").attrs["synthetic_sources"]) == sealed


async def test_a_real_take_seals_an_empty_source_list(tmp_path, own):
    service, session = await _service(tmp_path, own)
    result = await _record(service, {"never_written"})
    assert read_manifest(manifest_path(session.session_path, 0)).synthetic_sources == []
    assert list(zarr.open_group(str(result.final_path), mode="r").attrs["synthetic_sources"]) == []


async def test_a_take_with_no_handoff_names_no_sources(tmp_path, own):
    service, session = await _service(tmp_path, own)
    result = await _record(service)
    assert read_manifest(manifest_path(session.session_path, 0)).synthetic_sources is None
    assert "synthetic_sources" not in zarr.open_group(str(result.final_path), mode="r").attrs


async def test_a_failed_handoff_never_seals_a_take_as_real(tmp_path, own):
    service, session = await _service(tmp_path, own)
    episode = await service.start_episode("t", "op")
    with pytest.raises(Exception):  # noqa: B017, PT011 -- whatever the service raises for an unknown episode
        service.set_episode_mock_sources("no-such-episode", {"tracker"})
    await submit_all(service, episode.episode_id, take_samples())
    result = await service.stop_episode(episode.episode_id)
    assert read_manifest(manifest_path(session.session_path, 0)).synthetic_capture is None
    assert "synthetic_capture" not in zarr.open_group(str(result.final_path), mode="r").attrs


async def test_a_synthetic_take_recovered_after_a_restart_keeps_the_sealed_value(tmp_path, own, monkeypatch):
    root = tmp_path / "out"
    service = own(RecordingService(make_config(root)))
    session = await service.open_session()
    real_check = native.check_episode
    monkeypatch.setattr(native, "check_episode", lambda *_: (_ for _ in ()).throw(OSError("busy")))
    left = await _record(service, {"tracker"})
    assert left.disposition is Disposition.RECOVERY_REQUIRED
    # Sealed on disk before any check ran: the value is already there.
    assert json.loads(manifest_path(session.session_path, 0).read_text())["synthetic_capture"] is True
    await service.close()
    monkeypatch.setattr(native, "check_episode", real_check)
    # The restarted service is told nothing: what the sealed take said is what it still says.
    restarted = own(RecordingService(make_config(root)))
    await restarted.open_session(session.session_id)
    recovered = await restarted.recover_episode(left.episode_id)
    assert recovered.disposition is Disposition.KEPT
    assert recovered.qc_decision is QcDecision.FLAGGED_BAD
    assert json.loads(manifest_path(session.session_path, 0).read_text())["synthetic_capture"] is True
    assert zarr.open_group(str(recovered.final_path), mode="r").attrs["synthetic_capture"] is True


# -- the capture check ----------------------------------------------------------------------------------------
async def test_an_otherwise_good_synthetic_take_is_kept_and_flagged_bad_for_that_reason(tmp_path, own):
    service, session = await _service(tmp_path, own)
    result = await _record(service, {"tracker"})
    assert result.disposition is Disposition.KEPT
    assert result.qc_decision is QcDecision.FLAGGED_BAD
    failed = [r.name for r in result.capture_quality.check_results if r.outcome is Outcome.FAILED]
    assert failed == ["synthetic_capture"]
    assert any("generated" in issue for issue in result.capture_quality.issues)
    assert result.final_path.exists()


@pytest.mark.parametrize("mock", [None, set(), {"never_written"}])
async def test_a_take_not_marked_synthetic_passes_the_check(tmp_path, own, mock):
    service, _ = await _service(tmp_path, own)
    result = await _record(service, mock)
    assert result.qc_decision is QcDecision.PASSED
    checks = {r.name: r.outcome for r in result.capture_quality.check_results}
    assert checks["synthetic_capture"] is Outcome.PASSED


def _report() -> QualityReport:
    return QualityReport(
        Outcome.PASSED,
        (),
        ("w",),
        (CheckResult("camera_min_fps:cam", Outcome.PASSED, ()), CheckResult("duration", Outcome.PASSED, ())),
    )


def test_the_gate_adds_exactly_one_check_and_changes_nothing_else():
    base = _report()
    marked = capture_qc.with_synthetic_gate(base, True)
    for legacy in (capture_qc.with_synthetic_gate(base, False), capture_qc.with_synthetic_gate(base, None)):
        assert legacy.outcome is Outcome.PASSED and legacy.issues == ()
        assert legacy.check_results[:-1] == base.check_results
        assert legacy.check_results[-1] == CheckResult("synthetic_capture", Outcome.PASSED, ())
    assert marked.check_results[:-1] == base.check_results
    assert marked.warnings == base.warnings
    assert marked.check_results[-1].name == "synthetic_capture" == capture_qc.SYNTHETIC_CAPTURE
    assert marked.check_results[-1].outcome is Outcome.FAILED
    assert marked.outcome is Outcome.FAILED
    assert capture_qc.decide(marked) is QcDecision.FLAGGED_BAD
    assert capture_qc.decide(capture_qc.with_synthetic_gate(base, False)) is QcDecision.PASSED
    assert capture_qc.SYNTHETIC_CAPTURE in capture_qc.BAD_GATES


def test_a_measured_camera_failure_still_outranks_the_synthetic_flag():
    camera_bad = QualityReport(
        Outcome.FAILED, ("x",), (), (CheckResult("camera_min_fps:cam", Outcome.FAILED, ("x",)),)
    )
    assert capture_qc.decide(capture_qc.with_synthetic_gate(camera_bad, True)) is QcDecision.REJECTED_CAMERA


async def test_a_generated_take_is_flagged_even_with_no_capture_policy(tmp_path, own):
    service = own(RecordingService(make_config(tmp_path / "out", capture=None)))
    await service.open_session()
    marked = await _record(service, {"tracker"})
    real = await _record(service, set())
    assert marked.qc_decision is QcDecision.FLAGGED_BAD
    assert [r.name for r in marked.capture_quality.check_results] == ["synthetic_capture"]
    assert real.qc_decision is QcDecision.SKIPPED and real.capture_quality is None


async def test_an_exempt_generated_take_stays_unjudged_without_a_policy(tmp_path, own):
    service = own(RecordingService(make_config(tmp_path / "out", capture=None)))
    await service.open_session()
    episode = await service.start_episode("t", "op", exempt_from_capture_checks=True)
    service.set_episode_mock_sources(episode.episode_id, {"tracker"})
    await submit_all(service, episode.episode_id, take_samples())
    result = await service.stop_episode(episode.episode_id)
    assert result.qc_decision is QcDecision.SKIPPED
