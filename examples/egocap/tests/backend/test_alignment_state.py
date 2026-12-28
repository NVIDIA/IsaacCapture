# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A take's alignment state: read from the folder of copies, the same after a restart, and where it is told."""

import asyncio
import datetime
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from egocap.recording.episode_layout import (
    FINALIZATION_QUARANTINE,
    manifest_path,
    read_manifest,
    write_manifest,
)
from egocap_web import alignment_state, day_report_routes
from egocap_web.alignment_state import (
    ALIGNED,
    ALIGNING,
    FAILED,
    NOT_NEEDED,
    REFUSED,
    WAITING,
    failure_record,
    note_failure,
    read_failure,
    refused_marker,
)
from egocap_web.auto_align import AutoAligner
from egocap_web.recording_command import RecordingContext
from egocap_web.station_uptime import UptimeLog
from recording_service import QcDecision
from tests.backend import test_auto_align
from tests.backend.test_auto_align import _result, _stub_calls, _until, _write_session_manifest
from tests.recording.unit.test_align_kept_episode import INDEX, build_raw, make_manifest

TOKEN = "t" * 43
TODAY = datetime.date.today().isoformat()

#: The stand-in for the aligner's tool, and the log of what it was run with: the worker's own tests' fixture.
stub_tool = test_auto_align.stub_tool


def _state(aligner: AutoAligner, root: Path, session: str, index: int) -> dict | None:
    return aligner.describe(read_manifest(manifest_path(root / session, index)))


def _files(directory: Path) -> dict[str, bytes]:
    return {str(path.relative_to(directory)): path.read_bytes() for path in directory.rglob("*") if path.is_file()}


def test_each_state_is_read_from_the_folder_of_copies_and_the_take_record(tmp_path):
    _write_session_manifest(tmp_path, "s1", 0, aligned=True)
    _write_session_manifest(tmp_path, "s1", 1)
    _write_session_manifest(tmp_path, "s1", 2)
    _write_session_manifest(tmp_path, "s1", 3)
    _write_session_manifest(tmp_path, "s1", 4, qc_decision="FLAGGED_BAD")
    _write_session_manifest(
        tmp_path,
        "s1",
        5,
        qc_decision="FLAGGED_BAD",
        storage_phase="QUARANTINED",
        finalization=FINALIZATION_QUARANTINE,
        qualified=None,
    )
    _write_session_manifest(tmp_path, "s1", 6, qualified=False)
    _write_session_manifest(tmp_path, "s1", 7, storage_phase="REJECTED", qualified=None)
    refused_marker(tmp_path / "s1" / "episode_1").write_text("not aligned: head: times go backwards\n")
    note_failure(tmp_path / "s1" / "episode_2", alignment_state.TOOK_TOO_LONG, now=1_800_000_000.0)

    aligner = AutoAligner(tmp_path, "head")
    states = [_state(aligner, tmp_path, "s1", index) for index in range(8)]

    assert [state and state["state"] for state in states] == [
        ALIGNED,
        REFUSED,
        FAILED,
        WAITING,
        NOT_NEEDED,
        NOT_NEEDED,
        NOT_NEEDED,
        None,
    ]
    assert [state and state["word"] for state in states[:5]] == [
        "Aligned",
        "Refused",
        "Failed",
        "Waiting",
        "Not needed",
    ]
    assert states[1]["reason"] == "Head: times go backwards."
    assert states[2]["reason"] == "Alignment took too long and was stopped." and states[2]["attempts"] == 1
    assert states[2]["note"].startswith("Tried once, last at ")
    assert states[4]["reason"] == states[5]["reason"] == alignment_state.MARKED_BAD
    assert states[6]["reason"] == alignment_state.NO_TIMING_EVIDENCE
    # "Align again" is for a take that failed or was refused, and for no other.
    assert [state["again"] for state in states[:7]] == [False, True, True, False, False, False, False]


def test_a_routed_take_is_read_beside_its_group_and_not_beside_its_session(tmp_path):
    routed = {"group": "Lab/20260101", "slot": 4}
    _write_session_manifest(tmp_path, "s1", 0, studio="Lab", assignment=routed)
    aligner = AutoAligner(tmp_path, "head")
    assert _state(aligner, tmp_path, "s1", 0)["state"] == WAITING
    (tmp_path / "Lab" / "20260101_aligned" / "episode_4").mkdir(parents=True)
    assert _state(aligner, tmp_path, "s1", 0)["state"] == ALIGNED


def test_a_refusal_is_shown_in_the_aligners_words_only_when_they_are_one_line_without_a_path(tmp_path):
    final = tmp_path / "s1" / "episode_0"
    marker = refused_marker(final)
    marker.parent.mkdir(parents=True)

    def reason(text: str) -> str:
        marker.write_text(text)
        return alignment_state.take_alignment(final, kept=True, index_source="head")["reason"]

    assert reason("not aligned: sources without a qualified event time: ['head']\n") == (
        "Sources without a qualified event time: ['head']."
    )
    for unfit in (
        "",
        'Traceback (most recent call last):\n  File "align_episode.py", line 3\nValueError: boom\n',
        f"not aligned: {tmp_path}/s1_aligned/episode_0 already exists; it is not replaced\n",
        "not aligned: C:\\recordings\\s1 is not a session\n",
        "x" * 500,
    ):
        assert reason(unfit) == alignment_state.REFUSED_UNSAID
        assert str(tmp_path) not in reason(unfit)


def test_a_failure_record_counts_attempts_and_one_that_cannot_be_read_still_says_the_take_failed(tmp_path):
    final = tmp_path / "s1" / "episode_0"
    assert read_failure(final) is None
    assert note_failure(final, alignment_state.STOPPED, now=10.0).attempts == 1
    assert note_failure(final, alignment_state.RECORD_UNREADABLE, now=20.0) == alignment_state.Failure(
        alignment_state.RECORD_UNREADABLE, 2, 20.0
    )
    assert json.loads(failure_record(final).read_text()) == {
        "kind": "record_unreadable",
        "attempts": 2,
        "at": 20.0,
    }
    failure_record(final).write_text("{half a rec")
    damaged = alignment_state.take_alignment(final, kept=True, index_source="head")
    assert damaged["state"] == FAILED and damaged["attempts"] == 1
    assert damaged["reason"] == "The aligner stopped before it had finished."
    # A kind written by another build is not passed on as it came.
    failure_record(final).write_text(json.dumps({"kind": "/etc/passwd", "attempts": 3, "at": 1.0}))
    unknown = alignment_state.take_alignment(final, kept=True, index_source="head")
    assert unknown["reason"] == "The aligner stopped before it had finished." and unknown["attempts"] == 3
    alignment_state.clear_failure(final)
    alignment_state.clear_failure(final)  # forgetting what is not there is harmless
    assert read_failure(final) is None


async def test_a_failed_take_says_so_after_a_restart_with_the_attempts_counted_across_runs(tmp_path, stub_tool):
    _write_session_manifest(tmp_path, "newer", 0)
    for attempts in (1, 2):
        aligner = AutoAligner(tmp_path, "head")
        task = asyncio.create_task(aligner.run())
        await _until(lambda: len(_stub_calls(stub_tool)) == attempts)  # noqa: B023
        await aligner.close(task, 30)
        # A worker that never ran reads the same from the disk: nothing was kept in the one that did.
        state = _state(AutoAligner(tmp_path, "head"), tmp_path, "newer", 0)
        assert (state["state"], state["attempts"]) == (FAILED, attempts)
        # The stub's status 3 is the real tool's for a session file of a newer layout.
        assert state["reason"] == alignment_state.FAILURE_SENTENCES[alignment_state.NEWER_SOFTWARE]
        assert "exited with status" not in json.dumps(state)


async def test_a_refused_take_says_so_after_a_restart_and_is_not_counted_as_a_failure(tmp_path, stub_tool):
    _write_session_manifest(tmp_path, "bad", 0)
    note_failure(tmp_path / "bad" / "episode_0", alignment_state.STOPPED)
    aligner = AutoAligner(tmp_path, "head")
    task = asyncio.create_task(aligner.run())
    await _until(lambda: refused_marker(tmp_path / "bad" / "episode_0").exists())
    await aligner.close(task, 30)
    state = _state(AutoAligner(tmp_path, "head"), tmp_path, "bad", 0)
    assert (state["state"], state["reason"], state["attempts"]) == (REFUSED, "No qualified latency.", 0)
    # A refusal is a decision about the take: the earlier failed attempt is forgotten with it.
    assert read_failure(tmp_path / "bad" / "episode_0") is None


async def test_a_take_that_is_aligned_after_a_failure_keeps_no_failure_record(tmp_path, stub_tool):
    _write_session_manifest(tmp_path, "good", 0)
    note_failure(tmp_path / "good" / "episode_0", alignment_state.STOPPED)
    aligner = AutoAligner(tmp_path, "head")
    task = asyncio.create_task(aligner.run())
    await _until(lambda: (tmp_path / "good_aligned" / "episode_0").is_dir())
    await aligner.close(task, 30)
    assert _state(aligner, tmp_path, "good", 0)["state"] == ALIGNED
    assert read_failure(tmp_path / "good" / "episode_0") is None


async def test_the_take_in_hand_is_aligning_and_the_queued_one_waits(tmp_path, stub_tool):
    _write_session_manifest(tmp_path, "hang", 0)
    _write_session_manifest(tmp_path, "later", 0)
    aligner = AutoAligner(tmp_path, "head")
    task = asyncio.create_task(aligner.run())
    pid_file = Path(str(stub_tool) + ".pid")
    await _until(lambda: pid_file.exists() and pid_file.read_text())
    assert _state(aligner, tmp_path, "hang", 0)["state"] == ALIGNING
    assert _state(aligner, tmp_path, "later", 0)["state"] == WAITING
    await asyncio.wait_for(aligner.close(task, 0.2), 10)
    # Stopped by a shutdown, the take is nobody's failure: it waits for the next start.
    assert _state(aligner, tmp_path, "hang", 0)["state"] == WAITING
    assert not failure_record(tmp_path / "hang" / "episode_0").exists()


async def test_a_failed_alignment_leaves_the_recorded_take_as_it_was_and_no_part_of_a_copy(tmp_path):
    out = tmp_path / "out"
    session = out / "s1"
    build_raw(session)
    write_manifest(session, make_manifest(session, session_id="s1"))
    manifest = manifest_path(session, 0)
    readable = manifest.read_text()
    aligner = AutoAligner(out, INDEX)
    aligner.submit(_result(index=0, session_id="s1", final_path=session / "episode_0"))
    # The real tool cannot vouch for a take whose record it cannot read: a failure, not a refusal.
    manifest.write_text("{not json")
    before = _files(session)
    task = asyncio.create_task(aligner.run())
    await aligner.close(task, 120)
    manifest.write_text(readable)

    state = _state(AutoAligner(out, INDEX), out, "s1", 0)
    assert (state["state"], state["reason"]) == (FAILED, "The take's record could not be read.")
    manifest.write_text("{not json")
    # Only read: every recorded file is byte for byte what it was.
    assert _files(session) == before
    # Beside it: the count of the attempt and nothing else, neither a copy nor one half made.
    assert sorted(entry.name for entry in out.iterdir()) == ["s1", "s1_aligned"]
    assert [entry.name for entry in (out / "s1_aligned").iterdir()] == [".episode_0.failed"]


def test_the_last_kept_take_is_told_without_a_file_read_and_only_under_its_own_id(tmp_path):
    aligner = AutoAligner(tmp_path, "head")
    assert aligner.last_take_state("ep3") is None
    aligner.submit(_result(index=3, final_path=tmp_path / "g" / "episode_3"))
    assert aligner.last_take_state("ep3")["state"] == WAITING
    assert aligner.last_take_state("ep2") is None
    aligner.submit(_result(index=4, final_path=tmp_path / "g" / "episode_4", qc_decision=QcDecision.FLAGGED_BAD))
    assert aligner.last_take_state("ep4")["reason"] == alignment_state.MARKED_BAD
    aligner.note_video_sources(frozenset({"head"}), frozenset())
    aligner.submit(_result(index=5, final_path=tmp_path / "g" / "episode_5"))
    assert aligner.last_take_state("ep5")["reason"] == alignment_state.NO_TIMING_EVIDENCE
    assert aligner.last_take_state("ep4") is None


async def test_the_last_kept_take_follows_the_worker_from_waiting_to_what_the_disk_says(tmp_path, stub_tool):
    seen = []
    for name, expected in (("good", ALIGNED), ("bad", REFUSED), ("crash", FAILED)):
        aligner = AutoAligner(tmp_path, "head")
        aligner.submit(_result(index=1, final_path=tmp_path / name / "episode_1"))
        assert aligner.last_take_state("ep1")["state"] == WAITING
        task = asyncio.create_task(aligner.run())
        await _until(lambda: aligner.last_take_state("ep1")["state"] == expected)  # noqa: B023
        await aligner.close(task, 30)
        seen.append(aligner.last_take_state("ep1")["state"])
    assert seen == [ALIGNED, REFUSED, FAILED]


async def test_the_last_kept_take_reads_aligning_while_its_child_runs(tmp_path, stub_tool):
    aligner = AutoAligner(tmp_path, "head")
    aligner.submit(_result(index=1, final_path=tmp_path / "hang" / "episode_1"))
    task = asyncio.create_task(aligner.run())
    await _until(lambda: aligner.last_take_state("ep1")["state"] == ALIGNING)
    await asyncio.wait_for(aligner.close(task, 0.2), 10)


class _Coordinator:
    """The least of a recording coordinator that a snapshot reads."""

    on_episode_started = on_episode_result = on_batch_rotated = None
    #: The batch's kind, which a snapshot states since practice batches.
    practice = False

    def snapshot(self):
        context = SimpleNamespace(task_text="Pour water.", task_details="", operator="")
        return SimpleNamespace(service=None, status="OPEN", active_operation=None, context=context)

    def readiness(self):
        return True, None

    def pending_takes(self):
        return []


def test_the_snapshot_carries_the_last_takes_alignment_and_a_change_of_it_is_a_new_revision():
    told: dict[str, dict | None] = {"s/episode_0": alignment_state.stated(WAITING)}
    context = RecordingContext(coordinator=_Coordinator(), control_token=TOKEN, alignment=told.get)
    assert context.snapshot()["last_result"] is None
    context.last_result = {"episode_id": "s/episode_0", "outcome": "kept"}
    first = context.snapshot()
    assert first["last_result"] == {
        "episode_id": "s/episode_0",
        "outcome": "kept",
        "alignment": alignment_state.stated(WAITING),
    }
    assert context.snapshot()["revision"] == first["revision"]
    told["s/episode_0"] = alignment_state.stated(ALIGNED)
    later = context.snapshot()
    assert later["last_result"]["alignment"]["state"] == ALIGNED and later["revision"] == first["revision"] + 1
    # A take the aligner was not told of (one that was not kept) has no word, and the field says so.
    context.last_result = {"episode_id": "s/episode_1", "outcome": "discarded"}
    assert context.snapshot()["last_result"]["alignment"] is None


def test_a_station_that_aligns_nothing_sends_the_last_result_as_it_always_did():
    context = RecordingContext(coordinator=_Coordinator(), control_token=TOKEN)
    context.last_result = {"episode_id": "s/episode_0", "outcome": "kept"}
    assert context.snapshot()["last_result"] == {"episode_id": "s/episode_0", "outcome": "kept"}


def _report_client(root: Path) -> TestClient:
    small = FastAPI()
    small.include_router(day_report_routes.router)
    recorder = SimpleNamespace(snapshot=lambda: SimpleNamespace(service=None, active_operation=None))
    small.state.recording_context = SimpleNamespace(control_token=TOKEN, coordinator=recorder)
    small.state.station_service = SimpleNamespace(label=lambda: "Bench A")
    small.state.station_uptime = UptimeLog(root / "station_status")
    small.state.recording_output_root = root
    return TestClient(small)


def _day(root: Path) -> str:
    """A session of today with an aligned take, a refused one, a failed one and a flagged one."""
    session = f"session_{TODAY.replace('-', '')}-081500_abc123"
    for index, more in enumerate(({"aligned": True}, {}, {}, {"qc_decision": "FLAGGED_BAD"})):
        _write_session_manifest(root, session, index, **more)
    (root / session / "config.yaml").write_text(
        "meta:\n  egocap_station_name: Bench A\nvideo_sources:\n- name: head\n"
    )
    refused_marker(root / session / "episode_1").write_text("not aligned: head: times go backwards\n")
    note_failure(root / session / "episode_2", alignment_state.TOOK_TOO_LONG)
    return session


def test_the_days_report_lists_each_takes_alignment_and_the_saved_report_keeps_it(tmp_path):
    session = _day(tmp_path)
    client = _report_client(tmp_path)
    client.app.state.aligner = AutoAligner(tmp_path, "head")
    reply = client.get("/api/day-report", headers={"X-Control-Token": TOKEN})
    assert reply.status_code == 200
    (listed,) = reply.json()["report"]["sessions"]
    assert listed["session_id"] == session
    assert [episode["alignment"]["state"] for episode in listed["episodes"]] == [
        ALIGNED,
        REFUSED,
        FAILED,
        NOT_NEEDED,
    ]
    assert listed["episodes"][1]["alignment"]["reason"] == "Head: times go backwards."
    saved = client.post("/api/day-report/save", headers={"X-Control-Token": TOKEN}, json={})
    stored = json.loads((tmp_path / "station_status" / saved.json()["saved"]["report"]).read_text())
    assert [episode["alignment"]["state"] for episode in stored["report"]["sessions"][0]["episodes"]] == [
        ALIGNED,
        REFUSED,
        FAILED,
        NOT_NEEDED,
    ]


def test_a_station_that_aligns_nothing_has_a_report_without_the_field(tmp_path):
    _day(tmp_path)
    client = _report_client(tmp_path)
    for aligner in ("absent", None):
        if aligner is None:
            client.app.state.aligner = None
        report = client.get("/api/day-report", headers={"X-Control-Token": TOKEN}).json()["report"]
        assert "alignment" not in report["sessions"][0]["episodes"][0]


def test_the_report_does_not_fail_over_an_aligner_that_cannot_read_its_files(tmp_path, caplog):
    _day(tmp_path)
    client = _report_client(tmp_path)

    def broken(_manifest):
        raise OSError(f"cannot read {tmp_path}")

    client.app.state.aligner = SimpleNamespace(describe=broken)
    reply = client.get("/api/day-report", headers={"X-Control-Token": TOKEN})
    assert reply.status_code == 200
    assert [episode["alignment"] for episode in reply.json()["report"]["sessions"][0]["episodes"]] == [None] * 4
    assert "OSError" in caplog.text and str(tmp_path) not in caplog.text


def test_a_take_with_its_copy_is_not_left_unaligned_whatever_an_earlier_attempt_left_beside_it(tmp_path):
    final = tmp_path / "s1" / "episode_0"
    alignment_state.note_failure(final, alignment_state.STOPPED)
    alignment_state.refused_marker(final).write_text("no qualified latency\n")
    assert alignment_state.left_unaligned(final) is True
    # The copy is published while a record of an earlier failure, and a marker, still lie there.
    alignment_state.aligned_copy(final).mkdir()
    assert alignment_state.left_unaligned(final) is False
    assert (
        alignment_state.take_alignment(final, kept=True, index_source="head")["state"] == alignment_state.ALIGNED
    )


async def test_a_take_without_its_own_timing_evidence_reads_not_needed_when_it_is_kept_as_at_a_start(
    tmp_path, stub_tool
):
    # The session's cameras all have a capture time, so the session can be aligned; the take's own evidence
    # says a source that took part has no qualified event time (a station with no tracking delay set).
    _write_session_manifest(tmp_path, "unqualified", 0, qualified=False)
    final = tmp_path / "unqualified" / "episode_0"
    not_needed = alignment_state.stated(NOT_NEEDED, alignment_state.NO_TIMING_EVIDENCE)
    aligner = AutoAligner(tmp_path, "head")
    aligner.note_video_sources(frozenset({"head"}), frozenset({"head"}))
    task = asyncio.create_task(aligner.run())
    await asyncio.sleep(0.1)
    # Kept now: judged by the take's own evidence, as the scan at a start judges it. Nothing is queued, so no
    # child refuses it and no marker is left that would read "Refused".
    aligner.submit(_result(index=0, session_id="unqualified", final_path=final))
    assert aligner.last_take_state("ep0") == not_needed and not aligner._queued
    await asyncio.sleep(0.3)
    await aligner.close(task, 30)
    assert _stub_calls(stub_tool) == [] and not refused_marker(final).exists()
    # The same word by both paths: the last take on the page, the day's list, and a start's scan.
    assert _state(aligner, tmp_path, "unqualified", 0) == not_needed
    assert AutoAligner(tmp_path, "head").scan() == []


def test_a_take_whose_timing_evidence_cannot_be_read_is_still_handed_to_the_aligner(tmp_path):
    # Nothing can be said of it here; the aligner's child reads the take and files what it finds.
    _write_session_manifest(tmp_path, "unread", 0, qualified=None)
    final = tmp_path / "unread" / "episode_0"
    assert alignment_state.timing_evidence(final, "head") is None
    aligner = AutoAligner(tmp_path, "head")
    aligner.submit(_result(index=0, session_id="unread", final_path=final))
    assert aligner.last_take_state("ep0")["state"] == WAITING and aligner._queued == {final}
    # A take with evidence that qualifies every source is queued as ever, and one without is not.
    _write_session_manifest(tmp_path, "good", 0)
    assert alignment_state.timing_evidence(tmp_path / "good" / "episode_0", "head") is True
    _write_session_manifest(tmp_path, "bad", 0, qualified=False)
    assert alignment_state.timing_evidence(tmp_path / "bad" / "episode_0", "head") is False
