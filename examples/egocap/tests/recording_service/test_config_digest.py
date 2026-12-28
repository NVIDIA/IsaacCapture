# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Which configuration changes block finishing a pending take: synthetic sources, no recorded data needed.

Only the layout-affecting parts must match. A CHECKED take already carries its decision and policy. A SEALED
take is still to be judged, and is judged by the capture policy and algorithm version in force when it is
finished, so a changed threshold, switch or algorithm does not strand it.
"""

import dataclasses
from pathlib import Path

import pytest

import recording_service.recording_service as impl
from egocap.recording.capture_qc import PolicySource
from egocap.recording.episode_layout import EpisodeManifest
from egocap.recording.episode_store import FieldSpec, NumericSourceSpec, VideoSourceSpec
from recording_service import CaptureQcConfig, QcConfig, RecordingService, ServiceConfig

NUMERIC = NumericSourceSpec("tracker", (FieldSpec("pose", "float64", (3,)),))
CAMERA = VideoSourceSpec("cam", 64, 48, 30.0)


def _config(capture="default", numeric=(NUMERIC,)):
    if capture == "default":
        capture = CaptureQcConfig(camera_expected_fps=(("cam", None),), pose_streams=(("tracker", "pose"),))
    qc = QcConfig(required_sources=("tracker",), capture=capture)
    return ServiceConfig(Path("out"), numeric, (CAMERA,), qc=qc)


def _manifest(config, phase, *, legacy=False):
    """A manifest recorded under ``config``; ``legacy`` mimics one written before the layout digest existed."""
    config = RecordingService(config)._config  # the service digests its own resolved snapshot of the configuration
    return EpisodeManifest(
        session_id="s",
        episode_id="s/episode_0",
        episode_index=0,
        config_digest=impl._digest(config),
        task="t",
        operator="o",
        sources=[],
        pending_path="episode_0.pending",
        final_path="episode_0",
        storage_phase=phase,
        layout_digest=None if legacy else impl._layout_digest(config),
    )


def test_the_layout_digest_ignores_the_capture_policy_and_equals_the_legacy_digest_without_one():
    with_capture, without = _config(), _config(capture=None)
    assert impl._layout_digest(with_capture) == impl._digest(without)  # a take recorded before capture QC existed
    assert impl._digest(with_capture) != impl._digest(without)


def test_a_changed_threshold_or_algorithm_version_changes_the_full_digest_but_not_the_layout_digest(monkeypatch):
    base = _config()
    stricter = _config(capture=CaptureQcConfig(camera_expected_fps=(("cam", None),), freeze_seconds=0.5))
    assert impl._digest(base) != impl._digest(stricter)
    assert impl._layout_digest(base) == impl._layout_digest(stricter)
    before = impl._digest(base)
    monkeypatch.setattr(impl, "ALGORITHM_VERSION", impl.ALGORITHM_VERSION + 1)
    assert impl._digest(base) != before and impl._layout_digest(base) == impl._layout_digest(stricter)


def test_what_an_exempt_take_is_let_off_does_not_change_either_digest():
    base = _config()
    let_off = dataclasses.replace(base, qc=dataclasses.replace(base.qc, not_required_when_exempt=("tracker",)))
    assert impl._digest(base) == impl._digest(let_off)
    assert impl._layout_digest(base) == impl._layout_digest(let_off)


def test_which_rows_of_a_required_source_count_as_its_data_does_not_change_either_digest():
    base = _config()
    posed = dataclasses.replace(base, qc=dataclasses.replace(base.qc, posed_rows=(("tracker", ("pose",)),)))
    assert impl._digest(base) == impl._digest(posed)
    assert impl._layout_digest(base) == impl._layout_digest(posed)


def test_where_the_thresholds_were_read_from_does_not_change_either_digest():
    base = _config()
    edited_file = dataclasses.replace(
        base.qc.capture, source=PolicySource("site.yaml", "another digest", (("guardrails.freeze_seconds", 1.0),))
    )
    assert impl._digest(base) == impl._digest(_config(capture=edited_file))
    assert impl._layout_digest(base) == impl._layout_digest(_config(capture=edited_file))


def test_each_added_check_declaration_and_threshold_changes_the_full_digest_only():
    base = _config()
    for change in (
        {"tracking_gap_sources": ("tracker",)},
        {"tracking_gap_marks_bad": True},
        {"duration_limits_s": (1.0, 600.0)},
        {"camera_expected_size": (("cam", None),)},
        {"zero_pose_eps": 1e-3},
        {"fps_deviation_pct": 20.0},
        {"camera_min_fps_enabled": False},
    ):
        changed = _config(capture=dataclasses.replace(base.qc.capture, **change))
        assert impl._digest(base) != impl._digest(changed), change
        assert impl._layout_digest(base) == impl._layout_digest(changed), change


def test_a_changed_source_declaration_changes_the_layout_digest():
    other = NumericSourceSpec("tracker", (FieldSpec("pose", "float64", (4,)),))
    assert impl._layout_digest(_config()) != impl._layout_digest(_config(numeric=(other,)))


@pytest.mark.parametrize(
    ("phase", "later_capture", "may_finish"),
    [
        ("SEALED", None, True),  # still to be judged, by whatever policy is in force: here none
        ("SEALED", "same", True),
        ("SEALED", CaptureQcConfig(camera_expected_fps=(("cam", None),), freeze_seconds=0.5), True),  # stricter
        ("CHECKED", None, True),  # decided: policy removed
        (
            "CHECKED",
            CaptureQcConfig(camera_expected_fps=(("cam", None),), freeze_seconds=0.5),
            True,
        ),  # stricter later
    ],
)
def test_a_complete_take_does_not_need_the_same_capture_policy_to_be_finished(phase, later_capture, may_finish):
    recorded = _config()
    later = _config(capture=recorded.qc.capture if later_capture == "same" else later_capture)
    service = RecordingService(later)
    assert service._same_configuration(_manifest(recorded, phase)) is may_finish
    # Only a take still to be judged is told that other rules will judge it.
    assert service._settings_changed(_manifest(recorded, phase)) is (phase == "SEALED" and later_capture != "same")


def test_a_sealed_take_is_finished_under_another_algorithm_version_or_quarantine_switch(monkeypatch):
    sealed = _manifest(_config(), "SEALED")
    switched = RecordingService(dataclasses.replace(_config(), quarantine=True))
    assert switched._same_configuration(sealed) and switched._settings_changed(sealed)
    monkeypatch.setattr(impl, "ALGORITHM_VERSION", impl.ALGORITHM_VERSION + 1)  # the software was upgraded
    upgraded = RecordingService(_config())
    assert upgraded._same_configuration(sealed) and upgraded._settings_changed(sealed)


@pytest.mark.parametrize("phase", ["SEALED", "CHECKED"])
def test_a_complete_take_is_still_blocked_by_a_changed_layout(phase):
    recorded = _manifest(_config(), phase)
    other = NumericSourceSpec("tracker", (FieldSpec("pose", "float64", (4,)),))
    assert RecordingService(_config(numeric=(other,)))._same_configuration(recorded) is False
    another_camera = dataclasses.replace(_config(), video_sources=(VideoSourceSpec("cam", 128, 96, 30.0),))
    assert RecordingService(another_camera)._same_configuration(recorded) is False
    more_required = dataclasses.replace(_config(), qc=QcConfig(required_sources=("tracker", "cam")))
    assert RecordingService(more_required)._same_configuration(recorded) is False


def test_a_sealed_take_written_before_the_layout_digest_existed_is_finished_when_its_one_digest_can_be_matched():
    # Recorded with no capture policy: its one digest is the layout digest, so any later policy may judge it.
    plain = _manifest(_config(capture=None), "SEALED", legacy=True)
    assert RecordingService(_config())._same_configuration(plain) is True
    assert RecordingService(_config(capture=None))._same_configuration(plain) is True
    # Recorded under a policy: its layout cannot be read off the digest, so only the unchanged whole matches.
    with_policy = _manifest(_config(), "SEALED", legacy=True)
    assert RecordingService(_config())._same_configuration(with_policy) is True
    assert RecordingService(_config(capture=None))._same_configuration(with_policy) is False
    assert RecordingService(_config(numeric=()))._same_configuration(plain) is False


def test_a_checked_take_written_before_the_layout_digest_existed_is_compared_by_its_old_digest():
    legacy = _manifest(_config(capture=None), "CHECKED", legacy=True)  # config_digest is the layout digest
    assert RecordingService(_config())._same_configuration(legacy) is True
    legacy_other = _manifest(_config(capture=None, numeric=()), "CHECKED", legacy=True)
    assert RecordingService(_config())._same_configuration(legacy_other) is False
