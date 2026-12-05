# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Capture session facts: built from the native facts, and handed to the take when it stops."""

from __future__ import annotations

import json
from pathlib import Path

import zarr

from capture_server import protocol as p
from capture_server.client import (
    CaptureStatus,
    CaptureStatusType,
    CaptureStopped,
    _to_client_started,
)
from egocap_web.preview_protocol import (
    CAPTURE_FACTS_UNAVAILABLE,
    NativeFacts,
    _capture_started_to_json,
    capture_session_facts,
)
from egocap_web.recording_session import RecordingSessionCoordinator
from recording_service import FieldSpec, NumericSourceSpec, ServiceConfig

ALWAYS_READY = lambda: (True, None)  # noqa: E731
NUMERIC = NumericSourceSpec("s", (FieldSpec("v", "float64"),))


def _started():
    begin = p.BeginRequest(tracking=p.TrackingConfig(sources=(p.SourceType.HEAD,)))
    return _to_client_started(
        p.session_init_event(session_id="s1", mode=p.CaptureMode.MOCK, begin=begin, streams=[])
    )


def _status(snapshot=None):
    return CaptureStatus(
        session_id="s1",
        type=CaptureStatusType.BEGUN,
        running=True,
        startup_stage=None,
        message=None,
        status=snapshot,
    )


_EMPTY_PIPELINE = {
    "ingress": {"offered": 0, "rejected": 0, "by_source": {}, "rows": {}, "failed_items": 0},
    "tracking_skips": {
        "unit": "tracking_frames",
        "run_fields": ["first_sequence", "last_sequence", "left_reason", "right_reason", "ticks"],
        "reasons": {"1": "wrist_invalid", "2": "non_finite_pose", "3": "malformed_hand_fields"},
        "ticks": 0,
        "runs": [],
        "itemised_runs_dropped": 0,
        "ticks_without_sequence": 0,
        "by_side_and_reason": {"left": {}, "right": {}},
    },
    "status": "complete",
}


def test_no_facts_before_a_capture_session_has_started():
    assert capture_session_facts(NativeFacts()) is None


def test_started_session_reports_its_configuration_and_the_unavailable_facts():
    started = _started()
    facts = capture_session_facts(NativeFacts(started=started))
    assert facts == {**_capture_started_to_json(started), "unavailable": list(CAPTURE_FACTS_UNAVAILABLE)}
    assert "latest_status" not in facts and "stopped" not in facts
    json.dumps(facts)


def test_latest_status_and_stopped_are_included_when_present():
    snapshot = p.StatusSnapshot(updated_at_ns=5)
    stopped = CaptureStopped(
        session_id="s1", running=False, reason=None, error_message=None, status=snapshot, streams=None
    )
    facts = capture_session_facts(
        NativeFacts(started=_started(), status=_status(snapshot), stopped=stopped, latest_status=snapshot)
    )
    assert facts["latest_status"]["updated_at_ns"] == "5"
    assert facts["stopped"]["session_id"] == "s1" and facts["stopped"]["streams"] is None
    json.dumps(facts)


def test_a_takes_facts_name_the_glove_calibration_files_as_the_capture_server_does_where_a_viewer_is_told_less():
    files = p.PluginRequest(
        p.PluginType.MANUS, left_calibration="Alex_left.mcal", right_calibration="Alex_right.mcal"
    )
    begin = p.BeginRequest(tracking=p.TrackingConfig(sources=(p.SourceType.HEAD,)), plugins=(files,))
    started = _to_client_started(
        p.session_init_event(session_id="s1", mode=p.CaptureMode.MOCK, begin=begin, streams=[])
    )
    # A viewer reads without the control token and is told only that each glove has a file loaded.
    (told,) = _capture_started_to_json(started)["effective_config"]["plugins"]
    assert (told["left_calibration"], told["right_calibration"]) == (True, True)
    # The take's own record says which, in the capture server's own form: a name, as on a station without gloves
    # the member is a name or absent, never a yes.
    facts = capture_session_facts(NativeFacts(started=started))
    assert facts["effective_config"] == started.effective_config.to_json()
    (recorded,) = facts["effective_config"]["plugins"]
    assert (recorded["left_calibration"], recorded["right_calibration"]) == ("Alex_left.mcal", "Alex_right.mcal")
    # Everything else of the session is as the viewer's form states it.
    rest = {key: value for key, value in facts.items() if key not in ("effective_config", "unavailable")}
    assert rest == {
        key: value for key, value in _capture_started_to_json(started).items() if key != "effective_config"
    }
    json.dumps(facts)


def _coordinator(tmp_path: Path, capture_facts) -> RecordingSessionCoordinator:
    def factory() -> ServiceConfig:
        return ServiceConfig(output_root=tmp_path / "out", numeric_sources=(NUMERIC,), video_sources=())

    return RecordingSessionCoordinator(
        factory, queue_capacity=8, readiness_check=ALWAYS_READY, capture_facts=capture_facts
    )


async def _kept_attrs(tmp_path: Path, capture_facts) -> dict:
    coordinator = _coordinator(tmp_path, capture_facts)
    await coordinator.open()
    coordinator.set_task("t")
    episode = await coordinator.start_episode()
    result = await coordinator.stop_episode(episode.episode_id)
    await coordinator.close()
    assert result.final_path is not None
    return dict(zarr.open_group(str(result.final_path), mode="r").attrs)


async def test_provider_facts_are_written_to_the_kept_episode(tmp_path: Path):
    facts = {"session_id": "s1", "unavailable": ["exposure_gain"]}
    assert (await _kept_attrs(tmp_path, lambda: facts))["capture_session"] == {
        **facts,
        "pipeline": _EMPTY_PIPELINE,
    }


async def test_a_raising_provider_does_not_prevent_the_take_being_saved(tmp_path: Path):
    def boom():
        raise RuntimeError("no capture client")

    assert (await _kept_attrs(tmp_path, boom))["capture_session"] == {"pipeline": _EMPTY_PIPELINE}


async def test_a_provider_with_nothing_to_report_still_records_the_pipeline_counters(tmp_path: Path):
    assert (await _kept_attrs(tmp_path / "none", lambda: None))["capture_session"] == {"pipeline": _EMPTY_PIPELINE}
    assert (await _kept_attrs(tmp_path / "empty", lambda: {}))["capture_session"] == {"pipeline": _EMPTY_PIPELINE}
    assert (await _kept_attrs(tmp_path / "absent", None))["capture_session"] == {"pipeline": _EMPTY_PIPELINE}
