# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A take left waiting before a source gained a field is finished by the declarations it was written with.

A configuration names the numeric declarations takes recorded earlier were laid out by. A waiting take whose
record matches one of them is checked against that one, keeps the digests of its own layout, and is kept; new
takes are recorded by the declarations in force. A layout the configuration does not name is still refused.
"""

import dataclasses

import numpy as np
import pytest
from synthetic import CAMERA, CAPTURE, TRACKER, make_config, record, take_samples
from test_recover_after_settings_change import EDITED, STOPPED, _manifest, _reopened, _sealed

import recording_service.recording_service as impl
from egocap.recording import capture_qc
from egocap.recording.episode_layout import read_manifest
from recording_service import (
    Disposition,
    FieldSpec,
    NumericSample,
    NumericSourceSpec,
    QcDecision,
    StateError,
)

#: The tracker after it gained a field.
WIDER = NumericSourceSpec("tracker", (*TRACKER.fields, FieldSpec("grip", "float64")))


def _upgraded(root, *, names_earlier=True, capture=CAPTURE):
    """The configuration of a build whose tracker has the added field."""
    earlier = {"tracker": (TRACKER,)} if names_earlier else {}
    return dataclasses.replace(
        make_config(root, capture=capture), numeric_sources=(WIDER,), earlier_layouts=earlier
    )


def _wider_samples():
    """A take's samples as the upgraded build submits them."""
    return [
        dataclasses.replace(s, fields={**s.fields, "grip": np.float64(0.5)}) if isinstance(s, NumericSample) else s
        for s in take_samples()
    ]


def test_naming_an_earlier_layout_changes_neither_digest(tmp_path):
    named, unnamed = _upgraded(tmp_path), _upgraded(tmp_path, names_earlier=False)
    assert impl._digest(named) == impl._digest(unnamed)
    assert impl._layout_digest(named) == impl._layout_digest(unnamed)
    assert impl._layout_digest(named) != impl._layout_digest(make_config(tmp_path))


async def test_a_take_written_before_the_field_existed_is_finished_by_its_own_layout(tmp_path, own, monkeypatch):
    session, episode_id = await _sealed(tmp_path / "out", own, monkeypatch)
    recorded = _manifest(session)
    upgraded = _upgraded(tmp_path / "out")
    (listed,) = impl.RecordingService(upgraded).pending_under_output_root()
    assert listed.recoverable and not listed.settings_changed
    service, pending = await _reopened(upgraded, session, own)
    assert pending.recoverable and not pending.settings_changed and pending.issues == ()

    result = await service.recover_episode(episode_id)

    assert result.disposition is Disposition.KEPT and result.qc_decision is QcDecision.PASSED
    assert result.issues == (STOPPED,)
    finished = _manifest(session)
    assert (finished.config_digest, finished.layout_digest) == (recorded.config_digest, recorded.layout_digest)
    assert finished.sources == recorded.sources
    assert not (result.final_path / "tracker" / "grip").exists(), "nothing recorded before is rewritten"


async def test_a_take_of_an_earlier_layout_judged_later_names_its_own_layout_under_the_policy_in_force(
    tmp_path, own, monkeypatch
):
    session, episode_id = await _sealed(tmp_path / "out", own, monkeypatch)
    recorded = _manifest(session)
    upgraded = _upgraded(tmp_path / "out", capture=EDITED)
    service, pending = await _reopened(upgraded, session, own)
    assert pending.recoverable and pending.settings_changed

    result = await service.recover_episode(episode_id)

    assert result.disposition is Disposition.KEPT and result.issues == (STOPPED, impl.JUDGED_LATER_NOTE)
    finished = _manifest(session)
    as_recorded = dataclasses.replace(service._config, numeric_sources=(TRACKER,))
    assert finished.layout_digest == recorded.layout_digest == impl._layout_digest(as_recorded)
    assert finished.config_digest == impl._digest(as_recorded) != recorded.config_digest
    assert finished.capture_policy["freeze_seconds"] == EDITED.freeze_seconds


async def test_a_sealed_take_of_an_earlier_layout_is_judged_by_a_newer_algorithm_and_keeps_its_layout(
    tmp_path, own, monkeypatch
):
    session, episode_id = await _sealed(tmp_path / "out", own, monkeypatch)
    recorded = _manifest(session)
    assert recorded.storage_phase == "SEALED"
    newer = capture_qc.ALGORITHM_VERSION + 1
    monkeypatch.setattr(capture_qc, "ALGORITHM_VERSION", newer)
    monkeypatch.setattr(impl, "ALGORITHM_VERSION", newer)
    service, pending = await _reopened(_upgraded(tmp_path / "out"), session, own)
    assert pending.recoverable and pending.settings_changed and pending.issues == ()

    result = await service.recover_episode(episode_id)

    assert result.disposition is Disposition.KEPT and result.issues == (STOPPED, impl.JUDGED_LATER_NOTE)
    finished = _manifest(session)
    as_recorded = dataclasses.replace(service._config, numeric_sources=(TRACKER,))
    assert finished.layout_digest == recorded.layout_digest == impl._layout_digest(as_recorded)
    assert finished.config_digest == impl._digest(as_recorded) != recorded.config_digest
    assert recorded.capture_policy["algorithm_version"] == newer - 1
    assert finished.capture_policy["algorithm_version"] == newer
    assert finished.sources == recorded.sources


async def test_the_next_take_of_that_session_is_recorded_with_the_added_field(tmp_path, own, monkeypatch):
    session, episode_id = await _sealed(tmp_path / "out", own, monkeypatch)
    declared = (session.session_path / "config.yaml").read_bytes()
    service, _ = await _reopened(_upgraded(tmp_path / "out"), session, own)
    assert (session.session_path / "config.yaml").read_bytes() == declared, "what the session froze is kept"
    await service.recover_episode(episode_id)

    result = await record(service, _wider_samples())

    assert result.disposition is Disposition.KEPT
    assert (result.final_path / "tracker" / "grip").is_dir()
    second = read_manifest(session.session_path / ".recording" / "episode_1.json")
    assert second.layout_digest == impl._layout_digest(service._config) != _manifest(session).layout_digest


async def test_a_layout_the_configuration_does_not_name_is_still_refused(tmp_path, own, monkeypatch):
    session, episode_id = await _sealed(tmp_path / "out", own, monkeypatch)
    recorded = _manifest(session)
    service, pending = await _reopened(_upgraded(tmp_path / "out", names_earlier=False), session, own)
    assert not pending.recoverable and pending.issues == ("recorded with a different configuration",)
    with pytest.raises(StateError, match="was recorded with a different configuration"):
        await service.recover_episode(episode_id)
    assert _manifest(session) == recorded


async def test_a_take_of_the_layout_in_force_is_not_taken_for_an_earlier_one(tmp_path, own):
    service = own(impl.RecordingService(_upgraded(tmp_path / "out")))
    session = await service.open_session()
    result = await record(service, _wider_samples())
    assert result.disposition is Disposition.KEPT
    assert _manifest(session).layout_digest == impl._layout_digest(service._config)
    assert CAMERA.name in {s["name"] for s in _manifest(session).sources}
