# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A station that aligns its takes and whose file sets no tracking latency is told so, by the setting's name.

Such a station records and keeps its takes, and every one of them reads "Not needed": a tracking source has a
qualified time only when ``alignment.tracking_latency_s`` names it, and a take is aligned only when every source
that took part has one. Nothing fails, so nothing said why. These tests state the three places that now do: a
row of the station checklist that warns and holds no take, a line when the backend starts, and a sentence in
the day's report when takes of the day were left without the timing evidence.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from egocap_web import alignment_state, station_config
from egocap_web import app as app_module
from egocap_web.auto_align import AutoAligner
from egocap_web.setup_checks import ALIGNMENT_ITEM, WARN
from egocap_web.station_config import tracking_without_latency
from tests.backend.test_alignment_switch import AUTH, SESSION, _report_client
from tests.backend.test_auto_align import _write_session_manifest
from tests.backend.test_setup_service import _service, _status, _with_station_in_use

PICO, GLOVE = "pico_controller", "manus_glove"
DETAIL = (
    "the station file sets no alignment.tracking_latency_s for pico_controller: takes are recorded, and none "
    'is time-aligned (each reads "Not needed") until it is set'
)


def _station(tmp_path: Path, alignment: str) -> station_config.ResolvedStation:
    path = tmp_path / "station.yaml"
    path.write_text(f"recording:\n  data_dir: {tmp_path / 'out'}\n{alignment}", encoding="utf-8")
    return station_config.load_station_config(path)


# --- which sources are without a latency ------------------------------------------------------


def test_a_station_that_names_no_index_camera_aligns_nothing_and_is_asked_for_no_latency(tmp_path):
    assert tracking_without_latency(None, gloves=True) == ()
    assert tracking_without_latency(_station(tmp_path, ""), gloves=True) == ()
    switched_off_in_the_file = _station(tmp_path, "alignment:\n  enabled: false\n  index_source: head\n")
    assert tracking_without_latency(switched_off_in_the_file, gloves=True) == ()


def test_a_station_that_names_an_index_camera_is_asked_for_the_latency_of_each_tracking_source_it_records(
    tmp_path,
):
    none_set = _station(tmp_path, "alignment:\n  index_source: head\n")
    assert tracking_without_latency(none_set, gloves=False) == (PICO,)
    assert tracking_without_latency(none_set, gloves=True) == (PICO, GLOVE)
    headset_only = _station(
        tmp_path, "alignment:\n  index_source: head\n  tracking_latency_s: {pico_controller: 0.02}\n"
    )
    # A station without gloves records no glove row, so nothing of theirs keeps a take from being aligned.
    assert tracking_without_latency(headset_only, gloves=False) == ()
    assert tracking_without_latency(headset_only, gloves=True) == (GLOVE,)
    both = _station(
        tmp_path,
        "alignment:\n  index_source: head\n  tracking_latency_s: {pico_controller: 0.02, manus_glove: 0.0}\n",
    )
    assert tracking_without_latency(both, gloves=True) == ()


# --- the station checklist --------------------------------------------------------------------


async def test_the_checklist_warns_by_the_settings_name_and_holds_no_take(tmp_path):
    setup, _stations, _world = await _with_station_in_use(tmp_path)
    asked = []

    def unset(with_gloves):
        asked.append(with_gloves)
        return (PICO,)

    setup._unaligned_tracking = unset
    await setup.refresh()
    (item,) = [item for item in _status(setup)["checks"] if item["id"] == ALIGNMENT_ITEM]
    assert (item["group"], item["label"], item["status"], item["detail"]) == (
        "system",
        "Time alignment",
        WARN,
        DETAIL,
    )
    # A warning: the station is not held, and the gate lets a take start.
    assert setup.block_reason() is None and _status(setup)["blocked_reason"] is None
    assert asked == [False]  # this station has no gloves, and the question is asked with that


async def test_the_checklist_has_no_such_row_while_nothing_is_missing_or_alignment_is_off(tmp_path):
    setup, _stations, _world = await _with_station_in_use(tmp_path)
    assert all(item["id"] != ALIGNMENT_ITEM for item in _status(setup)["checks"])
    setup._unaligned_tracking = lambda with_gloves: ()
    await setup.refresh()
    assert all(item["id"] != ALIGNMENT_ITEM for item in _status(setup)["checks"])


async def test_a_station_with_gloves_is_asked_for_theirs_too_and_the_row_names_both(tmp_path):
    setup, _stations, world = _service(tmp_path)
    world.gloves = SimpleNamespace(problem=None, detail="loaded")
    setup._unaligned_tracking = lambda with_gloves: (PICO, GLOVE) if with_gloves else (PICO,)
    await setup.refresh()
    (item,) = [item for item in _status(setup)["checks"] if item["id"] == ALIGNMENT_ITEM]
    assert "for pico_controller and manus_glove:" in item["detail"]
    assert setup.block_reason() is None


# --- the backend's start ----------------------------------------------------------------------


def _started(monkeypatch, tmp_path, alignment: str, caplog) -> list[str]:
    path = tmp_path / "station.yaml"
    path.write_text(f"recording:\n  data_dir: {tmp_path / 'out'}\n{alignment}", encoding="utf-8")
    monkeypatch.setenv("EGOCAP_STATION_CONFIG", str(path))
    with caplog.at_level(logging.WARNING), TestClient(app_module.app) as client:
        unset = client.app.state.tracking_latency_unset()
    said = [r.getMessage() for r in caplog.records if alignment_state.LATENCY_SETTING in r.getMessage()]
    return [*said, unset]


def test_the_backend_says_at_its_start_that_the_station_file_sets_no_tracking_latency(
    monkeypatch, tmp_path, caplog
):
    said, unset = _started(monkeypatch, tmp_path, "alignment:\n  index_source: head_human_camera\n", caplog)
    assert PICO in unset
    assert said.startswith(
        "Time alignment: the station file names an index camera and sets no alignment.tracking_latency_s for "
        "pico_controller"
    )
    assert said.endswith("setting it helps only takes recorded afterwards.") and "\n" not in said


def test_the_backend_says_nothing_of_it_when_the_latency_is_set_or_no_index_camera_is_named(
    monkeypatch, tmp_path, caplog
):
    everything = (
        "alignment:\n  index_source: head_human_camera\n"
        "  tracking_latency_s: {pico_controller: 0.02, manus_glove: 0.01}\n"
    )
    assert _started(monkeypatch, tmp_path, everything, caplog) == [()]
    caplog.clear()
    assert _started(monkeypatch, tmp_path, "", caplog) == [()]


# --- the day's report -------------------------------------------------------------------------


def _day_without_evidence(root: Path, takes: int) -> None:
    """Today's session: one aligned take, then ``takes`` kept ones whose tracking has no qualified time."""
    _write_session_manifest(root, SESSION, 0, aligned=True)
    for index in range(1, takes + 1):
        _write_session_manifest(root, SESSION, index, qualified=False)
    config = "meta:\n  egocap_station_name: Bench A\nvideo_sources:\n- name: head\n"
    (root / SESSION / "config.yaml").write_text(config)


def _alignment_of_the_day(tmp_path, unset) -> dict:
    client = _report_client(tmp_path, AutoAligner(tmp_path, "head"))
    client.app.state.station_service = SimpleNamespace(label=lambda: "Bench A")
    if unset is not None:
        client.app.state.tracking_latency_unset = lambda: unset
    report = client.get("/api/day-report", headers=AUTH).json()["report"]
    saved = client.post("/api/day-report/save", json={}, headers=AUTH).json()["report"]
    assert saved["alignment"] == report["alignment"]
    states = [episode["alignment"] for episode in report["sessions"][0]["episodes"]]
    assert all(state["reason"] == alignment_state.NO_TIMING_EVIDENCE for state in states[1:])
    return report["alignment"]


def test_the_days_report_says_once_that_the_station_file_sets_no_latency_and_that_it_helps_only_later_takes(
    tmp_path,
):
    _day_without_evidence(tmp_path, 2)
    alignment = _alignment_of_the_day(tmp_path, (PICO,))
    assert alignment["latency_note"] == (
        '2 takes of today read "Not needed" for want of timing evidence, and the station file sets no '
        "alignment.tracking_latency_s for pico_controller. Setting it helps only takes recorded after it is set."
    )
    # They are not faults: nothing is counted as not aligned.
    assert (alignment["not_aligned"], alignment["note"]) == (0, None)
    assert alignment_state.latency_unset_note(1, (PICO, GLOVE)).startswith(
        '1 take of today reads "Not needed" for want of timing evidence, and the station file sets no '
        "alignment.tracking_latency_s for pico_controller and manus_glove."
    )


def test_the_days_report_says_nothing_of_it_once_the_latency_is_set_or_no_take_lacks_the_evidence(tmp_path):
    _day_without_evidence(tmp_path, 2)
    # Set since: the takes still read "Not needed" (the setting does nothing for them), and nothing is missing.
    assert _alignment_of_the_day(tmp_path, ())["latency_note"] is None
    # An application that does not say which latencies are unset.
    assert _alignment_of_the_day(tmp_path, None)["latency_note"] is None
    assert alignment_state.latency_unset_note(0, (PICO,)) is None
