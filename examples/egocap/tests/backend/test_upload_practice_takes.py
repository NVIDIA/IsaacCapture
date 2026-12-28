# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A batch started as practice marks its takes, and no way a take is uploaded sends one of them."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from egocap.recording.episode_layout import manifest_path, read_manifest
from egocap_web import day_report_routes, upload_routes
from egocap_web import upload_plan as plan
from egocap_web import upload_text as text
from egocap_web.recording_command import RecordingContext, handle_recording_command, parse_recording_command
from egocap_web.recording_session import PRACTICE_MARKER, _note_practice, _practice_was_left
from egocap_web.session_locks import SessionLocks
from egocap_web.station_uptime import UptimeLog
from recording_service import CloseResult
from tests.backend import qc_takes
from tests.backend.upload_fakes import FILED, FOLDERS, STATION, Station, add_take, make_session, session_name
from tests.support.s3_stand_in import StandIn

TOKEN = "t" * 43
AUTH = {"X-Control-Token": TOKEN}
OTHER_BUCKET = "example-other-bucket"
EARLIER, LATER = session_name(clock="081500", tail="abc123"), session_name(clock="101500", tail="def456")


@pytest.fixture
def station(tmp_path: Path, stand_in: StandIn) -> Station:
    stand_in.buckets.add(OTHER_BUCKET)
    return Station(tmp_path, stand_in)


def _on(method: str, marker: str):
    return lambda sent, path: sent == method and marker in path


def _practice_batch(station: Station, name: str = EARLIER, takes: int = 2) -> Path:
    """An ended practice batch with the most there can be to send: kept takes, each with a time-aligned copy as
    an earlier version made them (a practice take is no longer aligned)."""
    session = make_session(station.out, name)
    for index in range(takes):
        add_take(session, index, "kept", aligned=True, practice=True)
    return session


def _of(station: Station, session: Path) -> list[str]:
    """What the storage holds of one batch, under any folder."""
    return [name for name in station.sent() if session.name in name]


# --- the mark is the batch's, set as the batch starts ------------------------------------------------------


async def _send(context: RecordingContext, action: str, **payload) -> dict:
    """One command through the handler the page's socket uses, with whatever the page chooses to put in it."""
    command = parse_recording_command(
        {
            "request_id": "r",
            "action": action,
            "payload": {"batch_id": context.batch_id, **payload},
            "operator_token": "alex",
            "control_token": TOKEN,
        }
    )
    return await handle_recording_command(command, context)


async def _take(context: RecordingContext, **hostile) -> str:
    started = await _send(context, "start_episode", **hostile)
    assert started["outcome"] == "ok", started["reason"]
    episode_id = started["snapshot"]["current_episode_id"]
    qc_takes.offer(context.coordinator, qc_takes.take_frames())
    stopped = await _send(context, "stop_episode", episode_id=episode_id, **hostile)
    assert stopped["outcome"] == "ok", stopped["reason"]
    # The page's stop is answered once the take is safe; its verdict, which counts it and frees New batch, follows.
    await qc_takes.with_verdict(context, stopped)
    return episode_id


def _mark(root: Path, episode_id: str) -> bool:
    session, episode = episode_id.split("/")
    return read_manifest(manifest_path(root / session, int(episode.split("_")[1]))).practice


async def test_a_batch_started_as_practice_marks_every_take_whatever_the_page_sends_afterwards(tmp_path: Path):
    coordinator = qc_takes.make_coordinator(tmp_path)
    coordinator.set_task("pour water")
    context = RecordingContext(coordinator=coordinator, control_token=TOKEN)
    # A backend starts with a real batch.
    assert context.snapshot()["practice"] is False and coordinator.practice is False
    real_first = await _take(context)
    started = await _send(context, "new_batch", practice=True)
    assert started["outcome"] == "ok" and started["snapshot"]["practice"] is True
    # The mark is the batch's: nothing a take's own commands carry takes it off.
    hostile = {"practice": False, "real": True, "synthetic_capture": False}
    first = await _take(context, **hostile)
    second = await _take(context, **hostile)
    assert context.snapshot()["practice"] is True and context.snapshot()["saved_count"] == 2
    # A rotation no operator chose (a change of station, new glove files, End of day) leaves practice on.
    await coordinator.new_batch()
    assert context.snapshot()["practice"] is True
    third = await _take(context)
    # A page that does not say (one from before practice batches) cannot end practice: the kind is kept.
    unsaid = await _send(context, "new_batch")
    assert unsaid["outcome"] == "ok" and unsaid["snapshot"]["practice"] is True
    # Practice ends only by a command that says so outright.
    left = await _send(context, "new_batch", practice=False)
    assert left["snapshot"]["practice"] is False
    real = await _take(context)
    # And in a real batch a page that does not say starts another real batch.
    plain = await _send(context, "new_batch")
    assert plain["snapshot"]["practice"] is False
    real_too = await _take(context)
    await coordinator.close(final=True)
    assert [_mark(tmp_path, take) for take in (real_first, first, second, third, real, real_too)] == [
        False,
        True,
        True,
        True,
        False,
        False,
    ]
    # One recording session holds takes of one kind, and a practice take's own metadata says what it is.
    assert first.split("/")[0] == second.split("/")[0] != third.split("/")[0]
    assert len({take.split("/")[0] for take in (real_first, first, third, real, real_too)}) == 5
    attributes = json.loads((tmp_path / first / "zarr.json").read_text())["attributes"]
    assert attributes["practice"] is True
    assert "practice" not in json.loads((tmp_path / real / "zarr.json").read_text())["attributes"]
    # The plan sends the real batches' takes and none of the practice batches'.
    root = tmp_path.resolve()
    practice_plan = plan.plan_batch(root, root / first.split("/")[0])
    assert practice_plan.takes == () and practice_plan.never == {"practice": 2}
    assert practice_plan.skipped == {first: "practice", second: "practice"}
    assert [take.episode_id for take in plan.plan_batch(root, root / real.split("/")[0]).takes] == [real]


async def test_a_batch_that_could_not_be_ended_keeps_what_it_was(tmp_path: Path):
    coordinator = qc_takes.make_coordinator(tmp_path)
    coordinator.set_task("pour water")
    context = RecordingContext(coordinator=coordinator, control_token=TOKEN)
    started = await _send(context, "start_episode")
    episode_id = started["snapshot"]["current_episode_id"]
    # A take is being recorded: the batch does not end, and it does not become a practice batch under it.
    refused = await _send(context, "new_batch", practice=True)
    assert refused["outcome"] == "rejected" and coordinator.practice is False
    qc_takes.offer(coordinator, qc_takes.take_frames())
    await _send(context, "stop_episode", episode_id=episode_id)
    await coordinator.close(final=True)
    assert _mark(tmp_path, episode_id) is False


async def test_a_restart_in_the_middle_of_a_practice_batch_goes_on_in_practice(tmp_path: Path, caplog):
    marker = tmp_path / PRACTICE_MARKER
    coordinator = qc_takes.make_coordinator(tmp_path, practice_marker=marker)
    coordinator.set_task("pour water")
    assert coordinator.practice is False and not marker.exists()
    await coordinator.new_batch(practice=True)
    assert marker.is_file()
    # A rotation that says nothing leaves the note as it is.
    await coordinator.new_batch()
    assert marker.is_file()
    await coordinator.close(final=True)
    # The backend starts again: the station is still in practice, and the next take is a practice take.
    restarted = qc_takes.make_coordinator(tmp_path, practice_marker=marker)
    restarted.set_task("pour water")
    context = RecordingContext(coordinator=restarted, control_token=TOKEN)
    assert context.snapshot()["practice"] is True
    taken = await _take(context)
    assert _mark(tmp_path, taken) is True
    # Ending practice, said outright, ends it, and the next start is a real one.
    await _send(context, "new_batch", practice=False)
    assert not marker.exists()
    await restarted.close(final=True)
    assert qc_takes.make_coordinator(tmp_path, practice_marker=marker).practice is False
    # Leaving practice twice is not an error, and a coordinator given no place for the note keeps none.
    assert _note_practice(marker, False) is True and _note_practice(None, True) is True
    assert not marker.exists() and _practice_was_left(None) is False


async def test_a_note_that_cannot_be_read_is_taken_for_practice(tmp_path, caplog, monkeypatch):
    marker = tmp_path / PRACTICE_MARKER
    real_lstat = os.lstat

    def denied(path, *args, **kwargs):
        if Path(path) == marker:
            raise PermissionError("denied")
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", denied)
    with caplog.at_level("WARNING"):
        assert qc_takes.make_coordinator(tmp_path, practice_marker=marker).practice is True
    assert "could not be read (PermissionError)" in caplog.text


@pytest.mark.parametrize("in_the_way", ["folder_is_a_file", "marker_is_a_folder", "folder_not_writable"])
async def test_a_change_of_kind_whose_note_cannot_be_kept_is_refused_and_a_restart_agrees_with_the_page(
    tmp_path: Path, caplog, in_the_way
):
    marker = tmp_path / PRACTICE_MARKER
    if in_the_way == "folder_is_a_file":
        marker.parent.write_text("in the way")
    elif in_the_way == "marker_is_a_folder":
        (marker / "inside").mkdir(parents=True)
    else:
        marker.parent.mkdir()
        marker.parent.chmod(0o500)
    try:
        # A folder standing where the marker belongs reads as a marker: that station starts in practice.
        starts_in_practice = in_the_way == "marker_is_a_folder"
        coordinator = qc_takes.make_coordinator(tmp_path, practice_marker=marker)
        coordinator.set_task("pour water")
        context = RecordingContext(coordinator=coordinator, control_token=TOKEN)
        assert context.snapshot()["practice"] is starts_in_practice
        if not starts_in_practice:
            with caplog.at_level("WARNING"):
                refused = await _send(context, "new_batch", practice=True)
            # Refused in a sentence, with no path in it, and the page never says practice.
            assert refused["outcome"] == "rejected"
            assert refused["reason"].startswith("A practice batch was not started:")
            assert str(tmp_path) not in refused["reason"] and str(tmp_path) not in caplog.text
            assert "the note of a practice batch could not be kept" in caplog.text
            assert refused["snapshot"]["practice"] is False and coordinator.practice is False
            before = await _take(context)
            await coordinator.close(final=True)
            # After a restart the station is what the page said it was: a real batch, before and after.
            restarted = qc_takes.make_coordinator(tmp_path, practice_marker=marker)
            restarted.set_task("pour water")
            again = RecordingContext(coordinator=restarted, control_token=TOKEN)
            assert again.snapshot()["practice"] is False
            after = await _take(again)
            await restarted.close(final=True)
            assert [_mark(tmp_path, before), _mark(tmp_path, after)] == [False, False]
        else:
            # Ending practice cannot remove such a note: refused, and the station stays in practice in memory
            # as it would after a restart.
            with caplog.at_level("WARNING"):
                refused = await _send(context, "new_batch", practice=False)
            assert refused["outcome"] == "rejected" and refused["reason"].startswith("Practice was not ended:")
            assert str(tmp_path) not in refused["reason"] and str(tmp_path) not in caplog.text
            assert coordinator.practice is True
            taken = await _take(context)
            await coordinator.close(final=True)
            assert _mark(tmp_path, taken) is True
            assert qc_takes.make_coordinator(tmp_path, practice_marker=marker).practice is True
    finally:
        # Given back its rights, so that the test's own folder can be removed.
        if marker.parent.is_dir():
            marker.parent.chmod(0o700)


async def test_the_note_is_written_whole_and_nothing_is_left_beside_it(tmp_path: Path, monkeypatch):
    marker = tmp_path / PRACTICE_MARKER
    coordinator = qc_takes.make_coordinator(tmp_path, practice_marker=marker)
    await coordinator.new_batch(practice=True)
    assert marker.read_text() == "practice\n" and os.listdir(marker.parent) == [marker.name]
    # Asked for again, a practice batch after a practice batch writes nothing anew.
    stamp = marker.stat().st_mtime_ns
    await coordinator.new_batch(practice=True)
    assert marker.stat().st_mtime_ns == stamp
    await coordinator.new_batch(practice=False)
    assert not marker.exists()
    # A write that fails at the rename leaves no half-written file beside the marker's place.
    monkeypatch.setattr(os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("no")))
    assert _note_practice(marker, True) is False and os.listdir(marker.parent) == []
    monkeypatch.undo()
    # A folder that is no folder holds no marker: leaving practice there has nothing to remove.
    marker.parent.rmdir()
    marker.parent.write_text("in the way")
    assert _note_practice(marker, False) is True and _practice_was_left(marker) is False
    await coordinator.close(final=True)


async def test_a_batch_whose_session_does_not_close_does_not_change_its_kind(tmp_path: Path, monkeypatch):
    marker = tmp_path / PRACTICE_MARKER
    coordinator = qc_takes.make_coordinator(tmp_path, practice_marker=marker)
    coordinator.set_task("pour water")
    context = RecordingContext(coordinator=coordinator, control_token=TOKEN)
    await _take(context)
    service = coordinator._service
    real_close = service.close

    async def stuck():
        return CloseResult(released=False, issues=("a writer is still running",))

    monkeypatch.setattr(service, "close", stuck)
    refused = await _send(context, "new_batch", practice=True)
    assert refused["outcome"] == "rejected"
    # The session is still the real batch's: neither the mark in memory nor the note on disk changed.
    assert coordinator.practice is False and not marker.exists()
    monkeypatch.setattr(service, "close", real_close)
    await coordinator.close(final=True)


# --- no way a take is uploaded sends a practice take --------------------------------------------------------


def test_a_practice_batch_is_planned_as_nothing_to_send(station: Station):
    session = _practice_batch(station)
    add_take(session, 2, "flagged", practice=True)
    add_take(session, 3, "quarantined", practice=True)
    add_take(session, 4, "rejected", practice=True)
    add_take(session, 5, "kept", practice=True, exempt=True)
    add_take(session, 6, "kept", practice=True, mock=True)
    planned = plan.plan_batch(station.out.resolve(), station.out.resolve() / session.name)
    # Whatever became of a practice take, and whatever else its record says, it is a practice take first.
    assert planned.takes == () and planned.never == {"practice": 7}
    assert set(planned.skipped.values()) == {"practice"}


def test_upload_now_and_the_switch_send_nothing_of_a_practice_batch(station: Station):
    session = _practice_batch(station)
    before = qc_takes.tree(station.out)
    station.set_up()
    described = station.service.describe(True)
    # Nothing waits: a practice batch is not one whose upload is stuck.
    assert described["state"] == "up_to_date" and described["waiting"]["batches"] == 0
    station.service.upload_now()
    station.service.round()
    station.service.set_auto(True)
    for _round in range(3):
        station.service.round()
    assert station.sent() == [] and not any(session.name in path for _m, path, _h in station.store.requests)
    assert {
        name: digest for name, digest in qc_takes.tree(station.out).items() if ".egocap/" not in name
    } == before
    described = station.service.describe(True)
    (row,) = described["batches"]
    assert described["state"] == "up_to_date" and (row["state"], row["word"]) == ("practice", "Practice")
    assert row["sentence"].endswith("2 practice takes, never uploaded.")
    assert (row["takes"], row["copies"], row["never"]) == (0, 0, {"practice": 2})
    # The screen says how many practice takes are held back.
    notice = next(notice for notice in described["notices"] if notice["id"] == "practice")
    assert notice["headline"] == "2 practice takes are held back on this station: never uploaded."
    assert notice["detail"] == text.PRACTICE_DETAIL and described["practice_takes"] == 2
    assert "takes of a practice batch" in described["never_note"]
    assert {"take": "Recorded in a practice batch", "to": "Nowhere"} in described["what_goes_where"]
    # The day's report has a word of its own for them: they do not wait, and nothing about them is stuck.
    states = station.service.take_states(session.name)
    assert states[f"{session.name}/episode_0"] == {
        "state": "practice",
        "at": None,
        "word": "Practice: never uploaded",
    }


def test_a_practice_batch_followed_by_a_real_batch_sends_the_real_one_alone(station: Station):
    practice = _practice_batch(station, EARLIER)
    real = make_session(station.out, LATER)
    add_take(real, 0, "kept", aligned=True)
    add_take(real, 1, "flagged")
    station.set_up()
    station.service.set_auto(True)
    station.service.round()
    assert _of(station, practice) == [] and len(_of(station, real)) > 0
    kept = FOLDERS["kept_folder"]
    assert f"{kept}/{FILED}/{real.name}/episode_0/head.mp4" in station.sent()
    described = station.service.describe(True)
    assert described["state"] == "up_to_date" and described["practice_takes"] == 2
    assert [row["state"] for row in described["batches"]] == ["practice", "uploaded"]
    one = station.service.describe(True)["notices"]
    assert [notice["id"] for notice in one] == ["practice"]


def test_a_retry_after_a_stop_and_the_slow_timer_send_no_practice_take(tmp_path: Path, stand_in: StandIn):
    now = [1000.0]
    station = Station(tmp_path, stand_in, clock=lambda: now[0], come_back=lambda stops: 300.0)
    practice = _practice_batch(station, EARLIER)
    real = make_session(station.out, LATER)
    add_take(real, 0, "kept")
    station.set_up()
    station.store.fail(10, status=503, code="SlowDown", matches=_on("PUT", "episode_0/head.mp4"))
    station.service.set_auto(True)
    station.service.round()
    assert station.state() == "stopped"
    # Retry now, pressed by hand, and then the slow timer: each sends the real batch's take and nothing else.
    station.service.upload_now()
    station.service.round()
    assert station.state() == "stopped"
    now[0] += 300.0
    station.service.round()
    assert station.state() == "up_to_date"
    assert _of(station, practice) == [] and station.puts(real.name, "episode_0/head.mp4") == 11
    assert not any(practice.name in path for _method, path, _headers in station.store.requests)


def test_a_changed_destination_sends_no_practice_take_to_the_new_place(station: Station):
    practice = _practice_batch(station, EARLIER)
    real = make_session(station.out, LATER)
    add_take(real, 0, "kept")
    station.set_up()
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date"
    # Another bucket and another folder: what is finished stays, and nothing new is found to send.
    station.service.save_settings({"bucket": OTHER_BUCKET, "kept_folder": "incoming/moved"}, "alex", merge=True)
    station.service.start_test()
    station.service.round()
    add_take(real, 1, "kept")
    station.service.upload_now()
    station.service.round()
    moved = station.store.names(OTHER_BUCKET)
    assert any(f"{real.name}/episode_1/head.mp4" in name for name in moved)
    assert not any(practice.name in name for name in moved) and _of(station, practice) == []


def test_a_corrected_label_does_not_send_a_practice_take(station: Station):
    practice = _practice_batch(station)
    station.set_up()
    station.service.set_auto(True)
    station.service.round()
    # A correction at End of day marks the takes it rewrote to be sent again: a practice take never was sent.
    station.service.takes_changed(practice, ["episode_0", "episode_1"])
    station.service.round()
    assert station.sent() == [] and station.state() == "up_to_date"


def _routes(station: Station, coordinator) -> TestClient:
    app = FastAPI()
    app.include_router(upload_routes.router)
    app.state.upload = station.service
    app.state.recording_context = SimpleNamespace(control_token=TOKEN, coordinator=coordinator)
    return TestClient(app, base_url="http://localhost", headers={**AUTH, "Origin": "http://localhost"})


async def test_end_of_day_leaves_an_open_practice_batch_open_and_sends_nothing_of_it(tmp_path, stand_in):
    station = Station(tmp_path, stand_in)
    coordinator = qc_takes.make_coordinator(station.out)
    coordinator.set_task("pour water")
    context = RecordingContext(coordinator=coordinator, control_token=TOKEN)
    await _send(context, "new_batch", practice=True)
    episode_id = await _take(context)
    open_session = coordinator.open_session_id()
    assert open_session == episode_id.split("/")[0]
    station.set_up()
    station.service.set_auto(True)
    station.service.observe(recording=False, open_session=open_session)
    station.service.round()
    described = station.service.describe(True)
    (row,) = described["batches"]
    # The open batch is said to be what it is, and nothing is promised for it.
    assert row["open"] is True and (row["state"], row["word"]) == ("practice", "Practice")
    assert row["sentence"].endswith(text.PRACTICE_BATCH_OPEN)
    assert described["detail"].endswith(text.PRACTICE_BATCH_OPEN) and described["end_of_day"] is None
    client = _routes(station, coordinator)
    answer = await _to_thread(lambda: client.post("/api/upload/end-of-day", json={}))
    assert answer.status_code == 200 and answer.json()["ended_open_batch"] is False
    assert coordinator.open_session_id() == open_session and coordinator.practice is True
    # The operator ends it; ended, it still sends nothing.
    await coordinator.new_batch(practice=False)
    station.service.observe(recording=False, open_session=None)
    station.service.round()
    station.service.round()
    await coordinator.close(final=True)
    assert station.sent() == [] and station.state() == "up_to_date"


async def _to_thread(call):
    """Make a blocking request off the event loop the coordinator lives on."""
    return await asyncio.to_thread(call)


def test_an_open_real_batch_is_still_promised_its_upload_at_end_of_day(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    station.service.set_auto(True)
    station.service.observe(recording=False, open_session=session.name)
    station.service.round()
    assert station.service.describe(True)["end_of_day"] == text.END_OF_DAY_WILL_END


@pytest.mark.parametrize("word", [True, None, "no", "false", 0, 1, "", [], {"practice": False}])
def test_only_a_record_that_says_no_is_a_real_take(station: Station, word):
    session = make_session(station.out)
    add_take(session, 0, "kept", aligned=True)
    record = manifest_path(session, 0)
    stored = json.loads(record.read_text())
    stored["practice"] = word
    record.write_text(json.dumps(stored))
    station.set_up()
    station.service.set_auto(True)
    station.service.round()
    (row,) = station.service.describe(True)["batches"]
    assert station.sent() == [] and row["state"] == "practice" and row["never"] == {"practice": 1}


@pytest.mark.parametrize("version", [6, 5])
def test_a_record_written_before_the_mark_existed_is_a_real_take(station: Station, version):
    session = make_session(station.out)
    add_take(session, 0, "kept", mock=False)
    record = manifest_path(session, 0)
    stored = json.loads(record.read_text())
    del stored["practice"]
    stored["schema_version"] = version
    record.write_text(json.dumps(stored))
    station.set_up()
    station.service.set_auto(True)
    station.service.round()
    assert station.state() == "up_to_date" and station.service.describe(True)["batches"][0]["state"] == "uploaded"
    assert station.service.describe(True)["practice_takes"] == 0


def test_practice_takes_beside_real_ones_are_said_in_the_batchs_own_line(station: Station):
    # A session a page could not make (one batch is of one kind), read all the same take by take.
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept", practice=True)
    station.set_up()
    station.service.set_auto(True)
    station.service.round()
    (row,) = station.service.describe(True)["batches"]
    assert row["state"] == "uploaded" and row["sentence"].endswith(" 1 practice take: never uploaded.")
    assert _of(station, session) and not any("episode_1" in name for name in station.sent())
    assert text.practice_takes(1) == "1 practice take is held back on this station: never uploaded."


# --- the day's report -------------------------------------------------------------------------------------------


def test_the_days_report_counts_practice_takes_apart_and_says_they_are_never_uploaded(station: Station):
    practice = _practice_batch(station, EARLIER)
    real = make_session(station.out, LATER)
    add_take(real, 0, "kept")
    station.set_up()
    station.service.set_auto(True)
    station.service.round()
    app = FastAPI()
    app.include_router(day_report_routes.router)
    recorder = SimpleNamespace(snapshot=lambda: SimpleNamespace(service=None))
    app.state.recording_context = SimpleNamespace(control_token=TOKEN, coordinator=recorder)
    app.state.station_service = SimpleNamespace(label=lambda: STATION)
    app.state.station_uptime = UptimeLog(station.out.parent / "station_status")
    app.state.recording_output_root = station.out
    app.state.session_locks = SessionLocks()
    app.state.upload = station.service
    client = TestClient(app)
    report = client.get("/api/day-report", headers=AUTH).json()["report"]
    # The day's count of takes, and of kept ones, is of data that is delivered.
    assert report["totals"]["episodes"] == 1 and report["totals"]["by_disposition"]["kept"]["count"] == 1
    assert report["totals"]["practice"] == {"count": 2, "seconds": 20.0}
    first, second = report["sessions"]
    assert (first["session_id"], second["session_id"]) == (practice.name, real.name)
    assert first["practice"]["count"] == 2 and first["by_disposition"]["kept"]["count"] == 0
    assert [(take["disposition"], take["practice"], take["upload"]["word"]) for take in first["episodes"]] == [
        ("kept", True, "Practice: never uploaded"),
        ("kept", True, "Practice: never uploaded"),
    ]
    (kept,) = second["episodes"]
    assert kept["practice"] is False and kept["upload"]["state"] == "uploaded"
    # Saved, the report holds the same, and the daily log's hours are hours of data.
    saved = client.post("/api/day-report/save", json={}, headers=AUTH).json()
    assert saved["report"]["totals"]["practice"]["count"] == 2
    log = json.loads((station.out.parent / "station_status" / saved["saved"]["activity_log"]).read_text())
    assert (log["data_seconds"], log["valid_seconds"]) == (10.0, 10.0)
