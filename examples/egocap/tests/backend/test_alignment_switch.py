# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The station's switch for automatic time alignment: on by default, off stops every automatic path, on again
takes up the takes kept meanwhile."""

import asyncio
import datetime
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from egocap_web import alignment_state, auto_align, day_report_routes, operator_settings
from egocap_web import upload_text as text
from egocap_web.alignment_state import (
    ALIGNED,
    FAILED,
    REFUSED,
    SWITCHED_OFF,
    WAITING,
    note_failure,
    refused_marker,
)
from egocap_web.auto_align import AutoAligner
from egocap_web.operator_settings import OperatorSettings, OperatorSettingsStore
from egocap_web.station_uptime import UptimeLog
from tests.backend import test_auto_align
from tests.backend.test_alignment_state import _files, _state
from tests.backend.test_auto_align import _result, _stub_calls, _until, _write_session_manifest
from tests.backend.upload_fakes import Station, add_take, make_session, session_name

#: The stand-in for the aligner's tool, and the log of what it was run with: the worker's own tests' fixture.
stub_tool = test_auto_align.stub_tool

TOKEN = "t" * 43
AUTH = {"X-Control-Token": TOKEN}
SESSION = f"session_{datetime.date.today().isoformat().replace('-', '')}-081500_abc123"


class _Switch:
    """The station's setting as a test flips it."""

    def __init__(self, on: bool = True) -> None:
        self.on = on

    def __call__(self) -> bool:
        return self.on


def test_the_setting_is_on_by_default_and_a_file_that_never_switched_it_off_stores_nothing_of_it(tmp_path):
    store = OperatorSettingsStore(tmp_path / "operator_settings.json")
    assert OperatorSettings().auto_align is True and store.auto_align_on() is True
    store.save(OperatorSettings(camera_type="sensing_gmsl"))
    assert "auto_align" not in json.loads(store.path.read_text())
    # A file saved before the switch existed, and one that cannot be read, leave alignment on.
    store.path.write_text('{"require_calibration": true}')
    assert store.load().auto_align is True and store.auto_align_on() is True
    store.path.write_text("not json")
    assert store.auto_align_on() is True
    store.path.write_text('{"auto_align": "no"}')
    assert store.auto_align_on() is True
    with pytest.raises(operator_settings.OperatorSettingsError, match="auto_align must be true or false"):
        store.load()


def test_switching_it_off_and_on_is_kept_in_the_settings_file_and_changes_nothing_else(tmp_path):
    store = OperatorSettingsStore(tmp_path / "operator_settings.json")
    store.update({"require_calibration": True}, None, None)
    assert store.update({"auto_align": False}, None, None).auto_align is False
    assert json.loads(store.path.read_text())["auto_align"] is False and store.auto_align_on() is False
    # Another change leaves it off.
    assert store.update({"camera_type": "sensing_gmsl"}, None, None).auto_align is False
    on = store.update({"auto_align": True}, None, None)
    assert on.auto_align is True and on.require_calibration is True and on.camera_type == "sensing_gmsl"
    assert "auto_align" not in json.loads(store.path.read_text())


async def test_an_aligner_given_no_switch_is_always_on(tmp_path, stub_tool):
    aligner = AutoAligner(tmp_path, "head")
    aligner.submit(_result(index=2, final_path=tmp_path / "good" / "episode_2"))
    task = asyncio.create_task(aligner.run())
    await aligner.close(task, 30)
    assert aligner.on is True and (tmp_path / "good_aligned" / "episode_2").is_dir()


async def test_switched_off_nothing_is_aligned_at_a_start_at_a_stop_or_by_the_retry_timer(
    tmp_path, stub_tool, monkeypatch
):
    monkeypatch.setattr(auto_align, "_RETRY_LOOK_SECONDS", 0.02)
    monkeypatch.setattr(alignment_state, "RETRY_FIRST_WAIT_SECONDS", 0.0)
    # What a start would scan up: a take never tried, and one that failed and is long due for its retry.
    _write_session_manifest(tmp_path, "good", 0)
    _write_session_manifest(tmp_path, "crash", 0)
    note_failure(tmp_path / "crash" / "episode_0", alignment_state.STOPPED, now=0.0)
    recorded = _files(tmp_path / "good")
    aligner = AutoAligner(tmp_path, "head", enabled=_Switch(False))
    aligner._failed[tmp_path / "crash" / "episode_0"] = auto_align._Job(
        "crash", 0, tmp_path / "crash" / "episode_0"
    )
    task = asyncio.create_task(aligner.run())
    await asyncio.sleep(0.2)
    # A take kept now, at its stop.
    _write_session_manifest(tmp_path, "then_good", 1)
    aligner.submit(_result(index=1, session_id="then_good", final_path=tmp_path / "then_good" / "episode_1"))
    await asyncio.sleep(0.4)

    assert _stub_calls(stub_tool) == [] and aligner._queue.empty() and aligner.on is False
    # Each reads "switched off", with the reason; none is a failure or a take "not aligned".
    for session, index in (("good", 0), ("then_good", 1)):
        state = _state(aligner, tmp_path, session, index)
        assert (state["state"], state["word"]) == (SWITCHED_OFF, "Switched off")
        assert state["reason"] == alignment_state.ALIGNMENT_OFF and state["again"] is True
    assert aligner.last_take_state("ep1")["state"] == SWITCHED_OFF
    # A take that failed before stays failed, and says that it is not tried while the switch is off.
    failed = _state(aligner, tmp_path, "crash", 0)
    assert (failed["state"], failed["next_try_at"]) == (FAILED, None)
    assert failed["note"].endswith("It is not tried again while time alignment is switched off.")
    assert _files(tmp_path / "good") == recorded and not (tmp_path / "good_aligned").exists()
    await aligner.close(task, 30)


async def test_switched_on_again_the_takes_kept_meanwhile_are_aligned_one_at_a_time_without_a_restart(
    tmp_path, stub_tool
):
    switch = _Switch(False)
    aligner = AutoAligner(tmp_path, "head", enabled=switch)
    task = asyncio.create_task(aligner.run())
    await asyncio.sleep(0.1)
    for index in range(4):
        _write_session_manifest(tmp_path, f"good{index}", 0)
        aligner.submit(
            _result(index=index, session_id=f"good{index}", final_path=tmp_path / f"good{index}" / "episode_0")
        )
    assert _stub_calls(stub_tool) == [] and aligner.last_take_state("ep3")["state"] == SWITCHED_OFF

    switch.on = True
    await aligner.settings_changed()
    # Found by the scan a start makes: they wait, and the last one the page shows waits too.
    assert aligner.on is True and aligner._queue.qsize() + (aligner._current is not None) == 4
    assert aligner.last_take_state("ep3")["state"] in (WAITING, alignment_state.ALIGNING)
    await _until(lambda: all((tmp_path / f"good{index}_aligned" / "episode_0").is_dir() for index in range(4)))
    await aligner.close(task, 30)
    # In the order the scan found them, each handed to the tool once.
    assert [call[0] for call in _stub_calls(stub_tool)] == [str(tmp_path / f"good{index}") for index in range(4)]
    assert aligner.last_take_state("ep3")["state"] == ALIGNED


async def test_two_looks_at_once_take_turns_and_a_take_kept_meanwhile_is_handed_to_the_tool_once(
    tmp_path, stub_tool
):
    switch = _Switch(False)
    aligner = AutoAligner(tmp_path, "head", enabled=switch)
    task = asyncio.create_task(aligner.run())
    await asyncio.sleep(0.1)
    _write_session_manifest(tmp_path, "good", 0)
    copy = tmp_path / "good_aligned" / "episode_0"
    scans = []
    scan = aligner._backlog

    def scan_then_wait():
        # A second scan made beside the first holds what it found until the first one's take has been
        # aligned and let go: the list a look that did not wait its turn would queue from.
        found = scan()
        scans.append(found)
        if len(scans) > 1:
            for _ in range(300):
                if copy.is_dir() and aligner._current is None:
                    break
                time.sleep(0.05)
        return found

    aligner._backlog = scan_then_wait
    switch.on = True
    # The look a change of the setting asks for, and the timer's, at the same moment.
    await asyncio.gather(aligner.settings_changed(), aligner._look())
    await _until(lambda: copy.is_dir() and aligner._current is None and aligner._queue.empty())
    await aligner.close(task, 30)
    # Only the look that saw the switch go on scanned; the other found it on already.
    assert len(scans) == 1
    assert [call[0] for call in _stub_calls(stub_tool)] == [str(tmp_path / "good")]


async def test_switching_on_tries_no_take_beyond_its_bound_and_none_that_waiting_does_not_mend(
    tmp_path, stub_tool
):
    switch = _Switch(False)
    for name in ("spent", "unread", "due", "later", "good"):
        _write_session_manifest(tmp_path, name, 0)
    for _ in range(alignment_state.MAX_ATTEMPTS):
        note_failure(tmp_path / "spent" / "episode_0", alignment_state.STOPPED, now=0.0)
    note_failure(tmp_path / "unread" / "episode_0", alignment_state.RECORD_UNREADABLE, now=0.0)
    # Failed once long ago, so its wait is over; and failed once just now, so it is not.
    note_failure(tmp_path / "due" / "episode_0", alignment_state.STOPPED, now=0.0)
    note_failure(tmp_path / "later" / "episode_0", alignment_state.STOPPED)
    aligner = AutoAligner(tmp_path, "head", enabled=switch)
    task = asyncio.create_task(aligner.run())
    await asyncio.sleep(0.1)

    switch.on = True
    await aligner.settings_changed()
    await _until(lambda: (tmp_path / "due_aligned" / "episode_0").is_dir() and not aligner._queued)
    # The untried take first, then the one that was due; the other three were not started.
    assert [Path(call[0]).name for call in _stub_calls(stub_tool)] == ["good", "due"]
    spent = alignment_state.read_failure(tmp_path / "spent" / "episode_0")
    assert spent.attempts == alignment_state.MAX_ATTEMPTS
    assert alignment_state.read_failure(tmp_path / "unread" / "episode_0").attempts == 1
    # The one not yet due is the retries' to take when its wait is over.
    assert tmp_path / "later" / "episode_0" in aligner._failed
    await aligner.close(task, 30)


async def test_a_change_made_in_the_settings_file_is_taken_up_at_the_workers_next_look(
    tmp_path, stub_tool, monkeypatch
):
    monkeypatch.setattr(auto_align, "_RETRY_LOOK_SECONDS", 0.02)
    store = OperatorSettingsStore(tmp_path / ".egocap" / "operator_settings.json")
    store.update({"auto_align": False}, None, None)
    _write_session_manifest(tmp_path, "good", 0)
    aligner = AutoAligner(tmp_path, "head", enabled=store.auto_align_on)
    task = asyncio.create_task(aligner.run())
    await asyncio.sleep(0.3)
    assert _stub_calls(stub_tool) == []
    # Nobody tells the worker: the file is what it reads.
    store.update({"auto_align": True}, None, None)
    await _until(lambda: (tmp_path / "good_aligned" / "episode_0").is_dir())
    store.update({"auto_align": False}, None, None)
    await _until(lambda: aligner.on is False)
    await aligner.close(task, 30)


async def test_switched_off_during_an_alignment_that_one_finishes_whole_and_nothing_queued_starts(
    tmp_path, stub_tool
):
    switch = _Switch(True)
    for name in ("a_slow", "good1", "good2"):
        _write_session_manifest(tmp_path, name, 0)
    aligner = AutoAligner(tmp_path, "head", enabled=switch)
    task = asyncio.create_task(aligner.run())
    pid_file = Path(str(stub_tool) + ".pid")
    await _until(lambda: pid_file.exists() and pid_file.read_text())
    assert _state(aligner, tmp_path, "good1", 0)["state"] == WAITING

    switch.on = False
    await aligner.settings_changed()
    # At once: the queued takes no longer wait, and the one in hand is still being aligned.
    assert aligner._queue.empty() and aligner._queued == {tmp_path / "a_slow" / "episode_0"}
    assert _state(aligner, tmp_path, "good1", 0)["state"] == SWITCHED_OFF
    assert _state(aligner, tmp_path, "a_slow", 0)["state"] == alignment_state.ALIGNING
    await _until(lambda: (tmp_path / "a_slow_aligned" / "episode_0").is_dir())
    await asyncio.sleep(0.3)
    # Its copy is whole; nothing was started after it, and nothing half made lies anywhere.
    assert [call[0] for call in _stub_calls(stub_tool)] == [str(tmp_path / "a_slow")]
    assert sorted(entry.name for entry in tmp_path.iterdir() if "aligned" in entry.name) == ["a_slow_aligned"]
    assert _state(aligner, tmp_path, "a_slow", 0)["state"] == ALIGNED
    await aligner.close(task, 30)


async def test_a_take_an_operator_asks_for_is_aligned_while_the_switch_is_off_and_stays_asked_for(
    tmp_path, stub_tool
):
    switch = _Switch(False)
    for name in ("good", "other", "bad"):
        _write_session_manifest(tmp_path, name, 0)
    refused_marker(tmp_path / "bad" / "episode_0").parent.mkdir(parents=True)
    refused_marker(tmp_path / "bad" / "episode_0").write_text("not aligned: head: times go backwards\n")
    aligner = AutoAligner(tmp_path, "head", enabled=switch)
    task = asyncio.create_task(aligner.run())
    await asyncio.sleep(0.1)
    assert (await aligner.align_again("good", 0))["state"] == WAITING
    # Another look at the switch does not drop what was asked for.
    await aligner.settings_changed()
    await _until(lambda: (tmp_path / "good_aligned" / "episode_0").is_dir())
    # A refused take can be asked for too, as with the switch on; the take nobody asked for is left alone.
    await aligner.align_again("bad", 0)
    await _until(lambda: len(_stub_calls(stub_tool)) == 2 and not aligner._queued)
    await aligner.close(task, 30)
    assert [call[0] for call in _stub_calls(stub_tool)] == [str(tmp_path / "good"), str(tmp_path / "bad")]
    assert _state(aligner, tmp_path, "other", 0)["state"] == SWITCHED_OFF
    assert _state(aligner, tmp_path, "bad", 0)["state"] == REFUSED


async def _in_hand(aligner, stub_tool, final):
    """Wait until the stand-in's slow child runs for the take at ``final``."""
    pid_file = Path(str(stub_tool) + ".pid")
    await _until(lambda: aligner._current == final and pid_file.exists() and pid_file.read_text())


async def test_a_take_asked_for_that_waits_behind_another_survives_a_look_while_off(tmp_path, stub_tool):
    switch = _Switch(False)
    for name in ("a_slow", "good"):
        _write_session_manifest(tmp_path, name, 0)
    aligner = AutoAligner(tmp_path, "head", enabled=switch)
    task = asyncio.create_task(aligner.run())
    await asyncio.sleep(0.1)
    await aligner.align_again("a_slow", 0)
    await _in_hand(aligner, stub_tool, tmp_path / "a_slow" / "episode_0")
    await aligner.align_again("good", 0)
    assert aligner._queue.qsize() == 1
    # A look while off drops what nobody asked for, and this take somebody did.
    await aligner.settings_changed()
    assert aligner._queue.qsize() == 1 and _state(aligner, tmp_path, "good", 0)["state"] == WAITING
    await _until(lambda: (tmp_path / "good_aligned" / "episode_0").is_dir())
    assert [call[0] for call in _stub_calls(stub_tool)] == [str(tmp_path / "a_slow"), str(tmp_path / "good")]
    await aligner.close(task, 30)


async def _failed_take_queued_for_its_retry_behind_a_slow_one(aligner, tmp_path, stub_tool):
    """Bring the take "flaky" to where the timer has queued its retry behind the slow take in hand."""
    flaky = tmp_path / "flaky" / "episode_0"
    await _until(lambda: alignment_state.read_failure(flaky) is not None and not aligner._queued)
    _write_session_manifest(tmp_path, "a_slow", 0)
    aligner.submit(_result(index=0, session_id="a_slow", final_path=tmp_path / "a_slow" / "episode_0"))
    await _in_hand(aligner, stub_tool, tmp_path / "a_slow" / "episode_0")
    await asyncio.sleep(0.1)  # the first wait, made short by the test, is over
    await aligner._look()
    assert flaky in aligner._queued and aligner._queue.qsize() == 1


async def test_a_retry_of_a_take_once_asked_for_is_the_timers_and_is_dropped_when_switched_off(
    tmp_path, stub_tool, monkeypatch
):
    monkeypatch.setattr(alignment_state, "RETRY_FIRST_WAIT_SECONDS", 0.05)
    switch = _Switch(True)
    _write_session_manifest(tmp_path, "flaky", 0)
    aligner = AutoAligner(tmp_path, "head", enabled=switch)
    task = asyncio.create_task(aligner.run())
    await _until(lambda: len(_stub_calls(stub_tool)) == 1 and not aligner._queued)
    # An operator asks once; that attempt fails too, and what follows is the timer's retry.
    await aligner.align_again("flaky", 0)
    await _until(lambda: len(_stub_calls(stub_tool)) == 2 and not aligner._queued)
    await _failed_take_queued_for_its_retry_behind_a_slow_one(aligner, tmp_path, stub_tool)

    switch.on = False
    await aligner.settings_changed()
    assert aligner._queue.empty() and tmp_path / "flaky" / "episode_0" not in aligner._queued
    await _until(lambda: (tmp_path / "a_slow_aligned" / "episode_0").is_dir())
    await asyncio.sleep(0.3)
    # With the switch off nothing runs by a timer: the tool was not started for the take again.
    assert [Path(call[0]).name for call in _stub_calls(stub_tool)] == ["flaky", "flaky", "a_slow"]
    assert _state(aligner, tmp_path, "flaky", 0)["state"] == FAILED
    await aligner.close(task, 30)


async def test_align_again_on_a_take_already_queued_for_its_retry_keeps_it_when_switched_off(
    tmp_path, stub_tool, monkeypatch
):
    monkeypatch.setattr(alignment_state, "RETRY_FIRST_WAIT_SECONDS", 0.05)
    switch = _Switch(True)
    _write_session_manifest(tmp_path, "flaky", 0)
    aligner = AutoAligner(tmp_path, "head", enabled=switch)
    task = asyncio.create_task(aligner.run())
    await _failed_take_queued_for_its_retry_behind_a_slow_one(aligner, tmp_path, stub_tool)

    assert (await aligner.align_again("flaky", 0))["state"] == WAITING
    assert aligner._queue.qsize() == 1  # still queued once
    switch.on = False
    await aligner.settings_changed()
    # The operator's request stands: the take keeps its place and is aligned though the switch is off.
    assert aligner._queue.qsize() == 1
    Path(str(stub_tool) + ".ok").write_text("")
    await _until(lambda: (tmp_path / "flaky_aligned" / "episode_0").is_dir())
    await aligner.close(task, 30)


async def test_a_switch_that_cannot_be_read_stays_where_it_was(tmp_path, stub_tool, caplog):
    answers = [False, OSError("unreadable"), OSError("unreadable")]

    def switch() -> bool:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    aligner = AutoAligner(tmp_path, "head", enabled=switch)
    task = asyncio.create_task(aligner.run())
    await asyncio.sleep(0.1)
    await aligner.settings_changed()
    assert aligner.on is False and "could not be read: OSError" in caplog.text
    await aligner.close(task, 30)


def _report_client(root: Path, aligner) -> TestClient:
    small = FastAPI()
    small.include_router(day_report_routes.router)
    small.include_router(operator_settings.router)
    recorder = SimpleNamespace(snapshot=lambda: SimpleNamespace(service=None, active_operation=None))
    small.state.recording_context = SimpleNamespace(control_token=TOKEN, coordinator=recorder)
    small.state.station_service = None
    small.state.station_uptime = UptimeLog(root / "station_status")
    small.state.recording_output_root = root
    small.state.operator_settings_store = OperatorSettingsStore(root / ".egocap" / "operator_settings.json")
    small.state.aligner = aligner
    return TestClient(small)


def _day(root: Path) -> None:
    """Today's session: an aligned take, a refused one, two nobody has tried, and a flagged one."""
    for index, more in enumerate(({"aligned": True}, {}, {}, {}, {"qc_decision": "FLAGGED_BAD"})):
        _write_session_manifest(root, SESSION, index, **more)
    config = "meta:\n  egocap_station_name: Bench A\nvideo_sources:\n- name: head\n"
    (root / SESSION / "config.yaml").write_text(config)
    refused_marker(root / SESSION / "episode_1").write_text("not aligned: head: times go backwards\n")


def test_the_switch_is_changed_through_the_settings_route_with_the_token_and_the_aligner_is_told_at_once(tmp_path):
    store = OperatorSettingsStore(tmp_path / ".egocap" / "operator_settings.json")
    aligner = AutoAligner(tmp_path, "head", enabled=store.auto_align_on)
    client = _report_client(tmp_path, aligner)
    client.app.state.station_service = None
    read = client.get("/api/operator-settings").json()
    assert (read["auto_align"], read["auto_align_available"]) == (True, True)

    for headers in ({}, {"X-Control-Token": "wrong"}):
        refused = client.put("/api/operator-settings", json={"auto_align": False}, headers=headers)
        assert refused.status_code == 403
    assert store.auto_align_on() is True and aligner.on is True

    off = client.put("/api/operator-settings", json={"auto_align": False}, headers=AUTH)
    assert off.status_code == 200 and off.json()["auto_align"] is False
    assert store.auto_align_on() is False and aligner.on is False
    assert client.get("/api/operator-settings").json()["auto_align"] is False

    odd = client.put("/api/operator-settings", json={"auto_align": "off"}, headers=AUTH)
    assert (odd.status_code, odd.json()) == (400, {"detail": "auto_align must be true or false"})
    on = client.put("/api/operator-settings", json={"auto_align": True}, headers=AUTH)
    assert on.json()["auto_align"] is True and aligner.on is True
    # A change of another setting does not disturb the aligner, and a station that aligns nothing says so.
    client.app.state.aligner = None
    kept = client.put("/api/operator-settings", json={"auto_align": False}, headers=AUTH).json()
    assert (kept["auto_align"], kept["auto_align_available"]) == (False, False)


def test_the_days_report_says_the_switch_is_off_and_counts_its_takes_apart_from_the_faults(tmp_path):
    _day(tmp_path)
    switch = _Switch(False)
    aligner = AutoAligner(tmp_path, "head", enabled=switch)
    aligner._on = False
    client = _report_client(tmp_path, aligner)
    client.app.state.station_service = SimpleNamespace(label=lambda: "Bench A")
    report = client.get("/api/day-report", headers=AUTH).json()["report"]
    states = [episode["alignment"]["state"] for episode in report["sessions"][0]["episodes"]]
    assert states == [ALIGNED, REFUSED, SWITCHED_OFF, SWITCHED_OFF, "not_needed"]
    # Only the refusal is a take "not aligned"; the two left alone by the switch are said in their own sentence.
    assert report["alignment"] == {
        "not_aligned": 1,
        "note": "1 take not aligned: its time-aligned copy is missing.",
        "on": False,
        "switched_off": 2,
        "off_note": (
            "Time alignment is switched off in Settings: 2 takes of today have no aligned copy for that reason. "
            "Aligned copies are what those who use the recordings usually want; switching it on again aligns "
            "the takes kept meanwhile."
        ),
        "latency_note": None,
    }
    assert alignment_state.switched_off_note(1).startswith(
        "Time alignment is switched off in Settings: 1 take of today has no aligned copy"
    )
    # Switched on, the same takes wait, and nothing is said about a switch.
    aligner._on = True
    report = client.get("/api/day-report", headers=AUTH).json()["report"]
    assert [episode["alignment"]["state"] for episode in report["sessions"][0]["episodes"]][2:4] == [WAITING] * 2
    assert (report["alignment"]["on"], report["alignment"]["switched_off"], report["alignment"]["off_note"]) == (
        True,
        0,
        None,
    )


def _batch(station: Station) -> None:
    """An ended batch: an aligned take, two nobody tried, one that failed, and a flagged one."""
    session = make_session(station.out, session_name())
    add_take(session, 0, "kept", aligned=True)
    for index in (1, 2, 3):
        add_take(session, index, "kept")
    add_take(session, 4, "flagged")
    note_failure(session / "episode_3", alignment_state.TOOK_TOO_LONG)


def _told(station: Station) -> tuple[int, int, str | None]:
    station.set_up()
    station.service.round()
    described = station.service.describe(True)
    return described["unaligned_takes"], described["unaligned_switched_off"], described["unaligned_note"]


FAULT = "1 kept take has no time-aligned copy, so it is uploaded without one. End of day says which and why."
OFF = (
    "Time alignment is switched off in Settings: 2 kept takes have no time-aligned copy, and they are uploaded "
    "without one."
)


def test_upload_counts_no_practice_take_as_uploaded_without_a_copy_whatever_became_of_its_alignment(
    tmp_path, stand_in
):
    station = Station(tmp_path, stand_in, auto_align=lambda: False)
    # A practice batch: kept takes without a copy, as practice takes are, and one with the record of a failed
    # attempt that an earlier version left. None of them is uploaded, so neither sentence, each of which says
    # "uploaded without one", counts them.
    practice = make_session(station.out, session_name(clock="071500"))
    for index in (0, 1, 2):
        add_take(practice, index, "kept", practice=True)
    note_failure(practice / "episode_2", alignment_state.TOOK_TOO_LONG)
    # Beside it a real batch with one fault and two takes nobody tried: only those are counted.
    _batch(station)
    assert _told(station) == (1, 2, f"{FAULT} {OFF}")
    assert station.service.describe(True)["practice_takes"] == 3


def test_upload_says_that_takes_go_without_a_copy_because_alignment_is_switched_off_and_not_as_a_fault(
    tmp_path, stand_in
):
    station = Station(tmp_path, stand_in, auto_align=lambda: False)
    _batch(station)
    # The take that failed is still a fault to look into; the two nobody tried are the switch's.
    assert _told(station) == (1, 2, f"{FAULT} {OFF}")
    assert text.unaligned_switched_off(2) == OFF and text.unaligned_switched_off(1) == (
        "Time alignment is switched off in Settings: 1 kept take has no time-aligned copy, and it is uploaded "
        "without one."
    )
    # Everything is still sent, as before.
    station.service.upload_now()
    station.service.round()
    (row,) = station.service.describe(True)["batches"]
    assert row["state"] == "uploaded" and station.service.describe(True)["unaligned_note"] == f"{FAULT} {OFF}"


@pytest.mark.parametrize("switch", [lambda: True, None])
def test_upload_says_nothing_of_a_switch_while_it_is_on_or_on_a_station_that_aligns_nothing(
    tmp_path, stand_in, switch
):
    station = Station(tmp_path, stand_in, auto_align=switch)
    _batch(station)
    # Takes that only wait are not spoken of.
    assert _told(station) == (1, 0, FAULT)


def test_upload_says_nothing_of_a_switch_it_cannot_read(tmp_path, stand_in):
    def unreadable() -> bool:
        raise OSError(f"cannot read {tmp_path}")

    station = Station(tmp_path, stand_in, auto_align=unreadable)
    _batch(station)
    assert _told(station) == (1, 0, FAULT)
