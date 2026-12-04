# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Asking for a take to be aligned again, the day's count of takes left without a copy, and upload's sentence."""

import asyncio
import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from egocap.recording.episode_layout import FINALIZATION_QUARANTINE
from egocap_web import alignment_state, auto_align, day_report_routes
from egocap_web import upload_text as text
from egocap_web.alignment_state import (
    ALIGNED,
    FAILED,
    REFUSED,
    WAITING,
    note_failure,
    read_failure,
    refused_marker,
)
from egocap_web.auto_align import AlignAgainRefused, AutoAligner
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


async def test_a_refused_take_asked_again_loses_its_marker_and_is_aligned(tmp_path, stub_tool):
    _write_session_manifest(tmp_path, "good", 0)
    final = tmp_path / "good" / "episode_0"
    refused_marker(final).parent.mkdir(parents=True)
    refused_marker(final).write_text("not aligned: head: times go backwards\n")
    recorded = _files(tmp_path / "good")
    aligner = AutoAligner(tmp_path, "head")
    task = asyncio.create_task(aligner.run())
    await asyncio.sleep(0.2)
    # A refusal is not tried by itself, at a start or later.
    assert _stub_calls(stub_tool) == [] and _state(aligner, tmp_path, "good", 0)["state"] == REFUSED

    assert (await aligner.align_again("good", 0))["state"] == WAITING
    assert not refused_marker(final).exists()
    await _until(lambda: (tmp_path / "good_aligned" / "episode_0").is_dir())
    await aligner.close(task, 30)
    assert _state(aligner, tmp_path, "good", 0)["state"] == ALIGNED
    # Asking again changes nothing of the recorded take.
    assert _files(tmp_path / "good") == recorded


async def test_a_take_that_used_up_its_attempts_starts_over_when_asked_again(tmp_path, stub_tool, monkeypatch):
    monkeypatch.setattr(auto_align, "_RETRY_LOOK_SECONDS", 0.02)
    _write_session_manifest(tmp_path, "crash", 0)
    final = tmp_path / "crash" / "episode_0"
    aligner = AutoAligner(tmp_path, "head")
    task = asyncio.create_task(aligner.run())
    await _until(lambda: read_failure(final) is not None)
    for _ in range(alignment_state.MAX_ATTEMPTS):
        note_failure(final, alignment_state.STOPPED)
    await asyncio.sleep(0.3)
    assert len(_stub_calls(stub_tool)) == 1 and _state(aligner, tmp_path, "crash", 0)["next_try_at"] is None

    await aligner.align_again("crash", 0)
    # Until the attempt is filed and the worker has let the take go: the record is written a moment before
    # that, and a look in between still finds the take in hand.
    await _until(
        lambda: len(_stub_calls(stub_tool)) == 2 and read_failure(final) is not None and aligner._current is None
    )
    # The count starts over: this was the first attempt since the operator asked.
    state = _state(aligner, tmp_path, "crash", 0)
    assert (state["state"], state["attempts"]) == (FAILED, 1) and state["next_try_at"] is not None
    await aligner.close(task, 30)


async def test_asking_again_is_refused_with_a_sentence_for_every_take_it_does_not_apply_to(tmp_path, stub_tool):
    _write_session_manifest(tmp_path, "s1", 0, aligned=True)
    _write_session_manifest(tmp_path, "s1", 1)
    _write_session_manifest(tmp_path, "s1", 2, qc_decision="FLAGGED_BAD")
    _write_session_manifest(tmp_path, "s1", 3, qualified=False)
    quarantined = dict(storage_phase="QUARANTINED", finalization=FINALIZATION_QUARANTINE, qualified=None)
    _write_session_manifest(tmp_path, "s1", 4, qc_decision="FLAGGED_BAD", **quarantined)
    _write_session_manifest(tmp_path, "s1", 5, storage_phase="REJECTED", qualified=None)
    (tmp_path / "s1" / ".recording" / "episode_6.json").write_text("{not json")
    _write_session_manifest(tmp_path, "s2", 0)
    (tmp_path / "s2" / ".recording" / "episode_0.json").replace(tmp_path / "s1" / ".recording" / "episode_7.json")
    aligner = AutoAligner(tmp_path, "head")

    async def refusal(session: str, index: int) -> str:
        with pytest.raises(AlignAgainRefused) as refused:
            await aligner.align_again(session, index)
        return str(refused.value)

    assert await refusal("s1", 0) == "This take already has its time-aligned copy."
    assert await refusal("s1", 1) == "This take is already waiting to be aligned."
    assert await refusal("s1", 2) == alignment_state.MARKED_BAD
    assert await refusal("s1", 3) == alignment_state.NO_TIMING_EVIDENCE
    assert await refusal("s1", 4) == alignment_state.MARKED_BAD
    # No finished data, no readable record, a record written for another session, no record, no session.
    for session, index in (("s1", 5), ("s1", 6), ("s1", 7), ("s1", 99), ("nowhere", 0)):
        assert await refusal(session, index) == "No such take is recorded here."
    assert aligner._queue.empty() and _stub_calls(stub_tool) == []


async def test_a_take_is_left_as_it_is_when_its_refusal_marker_cannot_be_removed(tmp_path, monkeypatch):
    _write_session_manifest(tmp_path, "s1", 0)
    marker = refused_marker(tmp_path / "s1" / "episode_0")
    marker.parent.mkdir(parents=True)
    marker.write_text("not aligned: head: times go backwards\n")
    real = Path.unlink

    def held(self, missing_ok=False):
        if self == marker:
            raise PermissionError(f"cannot remove {self}")
        return real(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", held)
    aligner = AutoAligner(tmp_path, "head")
    with pytest.raises(AlignAgainRefused) as refused:
        await aligner.align_again("s1", 0)
    assert str(refused.value) == alignment_state.MARKER_STAYS and str(tmp_path) not in str(refused.value)
    assert aligner._queue.empty() and marker.exists()


async def test_the_last_take_shown_on_the_page_waits_again_once_it_is_asked_for(tmp_path, stub_tool):
    aligner = AutoAligner(tmp_path, "head")
    _write_session_manifest(tmp_path, "bad", 3)
    aligner.submit(_result(index=3, session_id="bad", final_path=tmp_path / "bad" / "episode_3"))
    task = asyncio.create_task(aligner.run())
    await _until(lambda: aligner.last_take_state("ep3")["state"] == REFUSED)
    await aligner.close(task, 30)
    await aligner.align_again("bad", 3)
    assert aligner.last_take_state("ep3")["state"] == WAITING


def _client(root: Path, aligner) -> TestClient:
    small = FastAPI()
    small.include_router(day_report_routes.router)
    recorder = SimpleNamespace(snapshot=lambda: SimpleNamespace(service=None, active_operation=None))
    small.state.recording_context = SimpleNamespace(control_token=TOKEN, coordinator=recorder)
    small.state.station_service = SimpleNamespace(label=lambda: "Bench A")
    small.state.station_uptime = UptimeLog(root / "station_status")
    small.state.recording_output_root = root
    small.state.aligner = aligner
    return TestClient(small)


def _day(root: Path) -> None:
    """Today's session: an aligned take, a refused one, a failed one, a waiting one and a flagged one."""
    for index, more in enumerate(({"aligned": True}, {}, {}, {}, {"qc_decision": "FLAGGED_BAD"})):
        _write_session_manifest(root, SESSION, index, **more)
    config = "meta:\n  egocap_station_name: Bench A\nvideo_sources:\n- name: head\n"
    (root / SESSION / "config.yaml").write_text(config)
    refused_marker(root / SESSION / "episode_1").write_text("not aligned: head: times go backwards\n")
    note_failure(root / SESSION / "episode_2", alignment_state.TOOK_TOO_LONG)


def _counted(report: dict) -> dict:
    """The report's count of takes left without a copy by a fault, and its sentence."""
    return {key: report["alignment"][key] for key in ("not_aligned", "note")}


def test_the_report_counts_the_takes_left_without_a_copy_and_says_so_in_one_sentence(tmp_path):
    _day(tmp_path)
    client = _client(tmp_path, AutoAligner(tmp_path, "head"))
    report = client.get("/api/day-report", headers=AUTH).json()["report"]
    # The refused one and the failed one; a take that waits, or is not needed, is not one.
    assert _counted(report) == {
        "not_aligned": 2,
        "note": "2 takes not aligned: their time-aligned copies are missing.",
    }
    refused_marker(tmp_path / SESSION / "episode_1").unlink()
    report = client.get("/api/day-report", headers=AUTH).json()["report"]
    assert _counted(report) == {
        "not_aligned": 1,
        "note": "1 take not aligned: its time-aligned copy is missing.",
    }
    alignment_state.clear_failure(tmp_path / SESSION / "episode_2")
    assert _counted(client.get("/api/day-report", headers=AUTH).json()["report"]) == {
        "not_aligned": 0,
        "note": None,
    }
    # A station that aligns nothing has no count to give.
    client.app.state.aligner = None
    assert "alignment" not in client.get("/api/day-report", headers=AUTH).json()["report"]


def test_align_again_needs_the_control_token_and_names_a_take_of_a_session(tmp_path):
    _day(tmp_path)
    client = _client(tmp_path, AutoAligner(tmp_path, "head"))
    take = {"episode_id": f"{SESSION}/episode_1"}
    assert client.post("/api/day-report/align", json=take).status_code == 403
    assert client.post("/api/day-report/align", json=take, headers={"X-Control-Token": "wrong"}).status_code == 403
    assert refused_marker(tmp_path / SESSION / "episode_1").exists()
    for odd in (
        {},
        {"episode_id": 3},
        {"episode_id": "episode_1"},
        {"episode_id": f"../{SESSION}/episode_1"},
        {"episode_id": "../episode_1"},
        {"episode_id": ".recording/episode_1"},
        {"episode_id": f"{SESSION}/episode_1/x"},
        {"episode_id": f"{SESSION}/episode_one"},
        {"episode_id": f"{SESSION}\\episode_1"},
    ):
        reply = client.post("/api/day-report/align", json=odd, headers=AUTH)
        assert (reply.status_code, reply.json()) == (400, {"detail": "that is not a take of a recorded session"})
    assert refused_marker(tmp_path / SESSION / "episode_1").exists()


def test_align_again_queues_a_refused_take_and_answers_with_its_state(tmp_path):
    _day(tmp_path)
    aligner = AutoAligner(tmp_path, "head")
    client = _client(tmp_path, aligner)
    reply = client.post("/api/day-report/align", json={"episode_id": f"{SESSION}/episode_1"}, headers=AUTH)
    assert reply.status_code == 200 and reply.headers["cache-control"] == "no-store"
    assert reply.json()["episode_id"] == f"{SESSION}/episode_1" and reply.json()["alignment"]["state"] == WAITING
    assert not refused_marker(tmp_path / SESSION / "episode_1").exists()
    assert aligner._queued == {tmp_path / SESSION / "episode_1"}
    # The report now lists it as waiting, and no longer counts it.
    report = client.get("/api/day-report", headers=AUTH).json()["report"]
    assert report["sessions"][0]["episodes"][1]["alignment"]["state"] == WAITING
    assert report["alignment"]["not_aligned"] == 1


def test_align_again_answers_a_take_it_does_not_apply_to_with_the_aligners_sentence(tmp_path):
    _day(tmp_path)
    client = _client(tmp_path, AutoAligner(tmp_path, "head"))
    for index, sentence in (
        (0, "This take already has its time-aligned copy."),
        (3, "This take is already waiting to be aligned."),
        (4, alignment_state.MARKED_BAD),
        (9, "No such take is recorded here."),
    ):
        reply = client.post(
            "/api/day-report/align", json={"episode_id": f"{SESSION}/episode_{index}"}, headers=AUTH
        )
        assert (reply.status_code, reply.json()) == (409, {"detail": sentence})


def test_align_again_says_so_on_a_station_that_aligns_nothing_and_before_the_backend_is_ready(tmp_path):
    client = _client(tmp_path, None)
    reply = client.post("/api/day-report/align", json={"episode_id": f"{SESSION}/episode_1"}, headers=AUTH)
    assert (reply.status_code, reply.json()) == (409, {"detail": "this station does not time-align its takes"})
    del client.app.state.recording_context
    assert client.post("/api/day-report/align", json={}, headers=AUTH).status_code == 503


@pytest.fixture
def station(tmp_path, stand_in) -> Station:
    return Station(tmp_path, stand_in)


def _batch(station: Station) -> Path:
    """An ended batch: an aligned take, one that failed, one that was refused, one that waits, a flagged one."""
    session = make_session(station.out, session_name())
    add_take(session, 0, "kept", aligned=True)
    for index in (1, 2, 3):
        add_take(session, index, "kept")
    add_take(session, 4, "flagged")
    note_failure(session / "episode_1", alignment_state.TOOK_TOO_LONG)
    refused_marker(session / "episode_2").write_text("not aligned: head: times go backwards\n")
    # A marker beside a take that is never aligned counts for nothing.
    refused_marker(session / "episode_4").write_text("left by hand\n")
    return session


def test_upload_says_how_many_kept_takes_go_without_an_aligned_copy_and_still_says_so_once_they_are_sent(
    station: Station,
):
    def told() -> tuple[int, str | None]:
        described = station.service.describe(True)
        return described["unaligned_takes"], described["unaligned_note"]

    _batch(station)
    station.set_up()
    station.service.round()
    said = (
        "2 kept takes have no time-aligned copy, so they are uploaded without one. End of day says which and why."
    )
    assert told() == (2, said) and text.unaligned_takes(2) == said
    station.service.upload_now()
    station.service.round()
    (row,) = station.service.describe(True)["batches"]
    # The batch reads uploaded, as before; the sentence is what tells it from one sent whole.
    assert row["state"] == "uploaded" and told() == (2, said)
    # What is sent is what was always sent: every take, the one copy there is, and none of the aligner's files.
    sent = station.sent()
    copies = [name for name in sent if name.startswith("aligned/") and "/episode_" in name]
    assert {name.split("/episode_")[1].split("/")[0].removesuffix(".json") for name in copies} == {"0"}
    assert not [name for name in sent if ".refused" in name or ".failed" in name]
    assert text.unaligned_takes(1) == (
        "1 kept take has no time-aligned copy, so it is uploaded without one. End of day says which and why."
    )


def test_upload_says_nothing_of_it_when_every_kept_take_has_its_copy_or_only_waits_for_it(station: Station):
    session = make_session(station.out, session_name())
    add_take(session, 0, "kept", aligned=True)
    add_take(session, 1, "kept")
    station.set_up()
    station.service.round()
    described = station.service.describe(True)
    assert (described["unaligned_takes"], described["unaligned_note"]) == (0, None)


def test_upload_says_nothing_of_it_on_a_station_with_no_folder_for_aligned_copies(station: Station):
    _batch(station)
    station.set_up(aligned_folder="")
    station.service.round()
    described = station.service.describe(True)
    assert (described["unaligned_takes"], described["unaligned_note"]) == (0, None)
