# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Background alignment of kept episodes: what is queued, scanned, aligned in a child process, and refused."""

import asyncio
import json
import logging
import os
import threading
import time
from pathlib import Path

import pytest
import yaml
import zarr

from egocap.calibration.files import HEAD_EXTRINSICS
from egocap.recording.episode_layout import (
    FINALIZATION_KEEP,
    FINALIZATION_QUARANTINE,
    FINALIZATION_RETAIN,
    EpisodeManifest,
    episode_dir_names,
    write_manifest,
)
from egocap_web import alignment_state, auto_align, session_locks
from egocap_web.auto_align import AutoAligner
from egocap_web.session_locks import ALIGNER, CORRECTION, SessionLocks
from recording_service import Disposition, EpisodeResult, QcDecision
from tests.recording.unit.test_align_kept_episode import (
    INDEX,
    build_raw,
    make_manifest,
    state_a_lag,
    timing_under,
)

STUB = """
import json, os, sys, time
from pathlib import Path

argv = sys.argv[1:]
with open(os.environ["STUB_LOG"], "a") as log:
    log.write(json.dumps(argv) + "\\n")
group = Path(argv[0])
slot = argv[argv.index("--episode") + 1]
if "hang" in group.name or "stubborn" in group.name:
    if "stubborn" in group.name:
        import signal

        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    # What the real tool has on disk while it works: a copy half built, under a hidden name beside the copies.
    staging = group.with_name(f".{group.name}_aligned.staging-{os.getpid()}-stub")
    (staging / f"episode_{slot}").mkdir(parents=True, exist_ok=True)
    (staging / f"episode_{slot}" / "half_written").write_text("x")
    Path(os.environ["STUB_LOG"] + ".pid").write_text(str(os.getpid()))
    time.sleep(60)
if "slow" in group.name:
    Path(os.environ["STUB_LOG"] + ".pid").write_text(str(os.getpid()))
    time.sleep(0.8)
if "bad" in group.name:
    print("no qualified latency", file=sys.stderr)
    sys.exit(1)
if "crash" in group.name:
    sys.exit(4)
# The real tool's statuses for a record it cannot read and for a session file of a newer layout.
if "unread" in group.name:
    sys.exit(2)
if "newer" in group.name:
    sys.exit(3)
if "flaky" in group.name and not Path(os.environ["STUB_LOG"] + ".ok").exists():
    sys.exit(4)
if "says" in group.name:
    print(f"aligned episode_{slot}: 46 of 48 frames, no camera lag taken off")
if "chatty" in group.name:
    for row in range(500):
        print(f"a library's progress line {row}")
    print("aligned " + "x" * 5000)
    print()
(group.with_name(group.name + "_aligned") / f"episode_{slot}").mkdir(parents=True)
"""


def _result(
    index=3, disposition=Disposition.KEPT, final_path="default", session_id="session_a", qc_decision=None, **more
):
    if final_path == "default":
        final_path = Path("/routed/group") / "episode_000007"
    return EpisodeResult(
        session_id=session_id,
        episode_id=f"ep{index}",
        episode_index=index,
        disposition=disposition,
        final_path=final_path,
        pending_path=None,
        counts=(),
        duration_seconds=1.0,
        quality=None,
        qc_decision=qc_decision,
        **more,
    )


@pytest.fixture
def stub_tool(tmp_path, monkeypatch):
    tool = tmp_path / "stub_tool" / "align_stub.py"
    tool.parent.mkdir()
    tool.write_text(STUB, encoding="utf-8")
    log = tmp_path / "stub_tool" / "calls.log"
    monkeypatch.setattr(auto_align, "_ALIGN_TOOL", tool)
    monkeypatch.setenv("STUB_LOG", str(log))
    return log


def _stub_calls(log):
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


@pytest.mark.parametrize(
    "result",
    [
        _result(disposition=Disposition.DISCARDED),
        _result(final_path=None),
    ],
)
def test_results_that_are_not_a_kept_episode_with_a_path_are_ignored(result):
    aligner = AutoAligner(Path("/out"), "head")
    aligner.submit(result)
    assert aligner._queue.empty()


@pytest.mark.parametrize(
    "result",
    [
        # Marked bad and kept with its session.
        _result(qc_decision=QcDecision.FLAGGED_BAD),
        # Marked bad and set apart: not a kept episode, and it has no published path.
        _result(
            disposition=Disposition.QUARANTINED,
            final_path=None,
            qc_decision=QcDecision.FLAGGED_BAD,
            quarantine_path=Path("/out/_quarantine/session_a/episode_3"),
        ),
    ],
)
def test_a_take_the_checks_marked_bad_is_never_queued_for_alignment(result):
    aligner = AutoAligner(Path("/out"), "head")
    aligner.submit(result)
    assert aligner._queue.empty()


@pytest.mark.parametrize("decision", [QcDecision.PASSED, QcDecision.SKIPPED, None])
def test_a_kept_take_that_passed_or_was_not_judged_is_queued(decision):
    aligner = AutoAligner(Path("/out"), "head")
    aligner.submit(_result(qc_decision=decision))
    assert aligner._queue.qsize() == 1


def test_kept_results_are_queued_before_any_session_has_reported_its_sources():
    aligner = AutoAligner(Path("/out"), "head")
    aligner.submit(_result())
    assert aligner._queue.qsize() == 1


def test_kept_results_are_queued_when_the_index_source_and_every_recorded_camera_are_qualified():
    aligner = AutoAligner(Path("/out"), "head")
    aligner.note_video_sources(frozenset({"head", "wrist"}), frozenset({"head", "wrist", "other"}))
    aligner.submit(_result())
    assert aligner._queue.qsize() == 1


def test_kept_results_are_not_queued_when_the_index_source_is_recorded_without_a_sensor_capture_time():
    aligner = AutoAligner(Path("/out"), "head")
    aligner.note_video_sources(frozenset({"head"}), frozenset())
    aligner.submit(_result())
    assert aligner._queue.empty()


def test_kept_results_are_not_queued_when_the_index_source_is_not_recorded():
    aligner = AutoAligner(Path("/out"), "head")
    aligner.note_video_sources(frozenset({"wrist"}), frozenset({"wrist"}))
    aligner.submit(_result())
    assert aligner._queue.empty()


def test_kept_results_are_not_queued_when_another_recorded_camera_is_not_qualified():
    aligner = AutoAligner(Path("/out"), "head")
    aligner.note_video_sources(frozenset({"head", "wrist"}), frozenset({"head"}))
    aligner.submit(_result())
    assert aligner._queue.empty()


def test_the_not_alignable_warning_is_logged_once_per_transition(caplog):
    aligner = AutoAligner(Path("/out"), "head")
    with caplog.at_level(logging.WARNING, logger="isaaccapture"):
        aligner.note_video_sources(frozenset({"wrist"}), frozenset({"wrist"}))
        aligner.note_video_sources(frozenset(), frozenset())
        assert len(caplog.records) == 1
        assert "'head'" in caplog.text and "sensor capture time" in caplog.text
        aligner.note_video_sources(frozenset({"head"}), frozenset({"head"}))
        aligner.note_video_sources(frozenset({"wrist"}), frozenset())
    assert len(caplog.records) == 2


def test_queueing_resumes_when_a_later_session_is_alignable():
    aligner = AutoAligner(Path("/out"), "head")
    aligner.note_video_sources(frozenset({"head"}), frozenset())
    aligner.note_video_sources(frozenset({"head"}), frozenset({"head"}))
    aligner.submit(_result())
    assert aligner._queue.qsize() == 1


async def test_cancelling_an_idle_worker_ends_it_cleanly(tmp_path):
    task = asyncio.create_task(AutoAligner(tmp_path / "out", "head").run())
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        _ = await task
    assert task.cancelled()


def _write_evidence(group_dir, slot, *, qualified):
    group_dir.mkdir(parents=True, exist_ok=True)
    (group_dir / "config.yaml").write_text(yaml.safe_dump({"video_sources": [{"name": "head"}]}), encoding="utf-8")
    episode = zarr.open_group(str(group_dir / f"episode_{slot}"), mode="w")
    episode.attrs["timing"] = {"event_time": {"head": {"qualified": qualified}}}


def _write_session_manifest(output_root, session, index, *, aligned=False, qualified=True, **overrides):
    pending, final = episode_dir_names(index)
    fields = {
        "session_id": session,
        "episode_id": f"e{index}",
        "episode_index": index,
        "config_digest": "d",
        "task": "t",
        "operator": "o",
        "sources": [],
        "pending_path": pending,
        "final_path": final,
        "storage_phase": "FINALIZED",
        "finalization": FINALIZATION_KEEP,
    }
    fields.update(overrides)
    (output_root / session).mkdir(parents=True, exist_ok=True)
    write_manifest(output_root / session, EpisodeManifest(**fields))
    assignment = fields.get("assignment")
    group = output_root / assignment["group"] if assignment else output_root / session
    slot = assignment["slot"] if assignment else index
    if qualified is not None:
        _write_evidence(group, slot, qualified=qualified)
    if aligned:
        (group.with_name(f"{group.name}_aligned") / f"episode_{slot}").mkdir(parents=True)
    return final


def test_scan_finds_only_kept_episodes_without_an_aligned_copy(tmp_path):
    _write_session_manifest(tmp_path, "s1", 0)
    _write_session_manifest(tmp_path, "s1", 1, aligned=True)
    _write_session_manifest(tmp_path, "s1", 2, finalization=FINALIZATION_RETAIN)
    _write_session_manifest(tmp_path, "s1", 3, storage_phase="WRITING")
    aligner = AutoAligner(tmp_path, "head")
    jobs = aligner.scan()
    assert jobs == [auto_align._Job("s1", 0, tmp_path / "s1" / episode_dir_names(0)[1])]


def test_scan_skips_a_flagged_take_and_a_quarantined_one(tmp_path):
    _write_session_manifest(tmp_path, "s1", 0, qc_decision="PASSED")
    _write_session_manifest(tmp_path, "s1", 1, qc_decision="FLAGGED_BAD")
    _write_session_manifest(
        tmp_path,
        "s1",
        2,
        qc_decision="FLAGGED_BAD",
        storage_phase="QUARANTINED",
        finalization=FINALIZATION_QUARANTINE,
        qualified=None,
    )
    _write_session_manifest(tmp_path, "s1", 3, qc_decision="SKIPPED")
    assert [job.episode_index for job in AutoAligner(tmp_path, "head").scan()] == [0, 3]


def test_scan_finds_older_sessions_work_even_when_the_newest_session_is_empty(tmp_path):
    _write_session_manifest(tmp_path, "s1", 0)
    _write_session_manifest(tmp_path, "s2", 0)
    (tmp_path / "s3" / auto_align.MANIFEST_DIR).mkdir(parents=True)
    aligner = AutoAligner(tmp_path, "head")
    jobs = aligner.scan()
    assert [job.session_id for job in jobs] == ["s1", "s2"]


def test_scan_skips_an_episode_whose_timing_is_not_qualified(tmp_path):
    _write_session_manifest(tmp_path, "s1", 0, qualified=False)
    _write_session_manifest(tmp_path, "s1", 1)
    aligner = AutoAligner(tmp_path, "head")
    jobs = aligner.scan()
    assert [job.episode_index for job in jobs] == [1]


def test_scan_skips_an_episode_with_no_readable_evidence(tmp_path):
    _write_session_manifest(tmp_path, "s1", 0, qualified=None)
    aligner = AutoAligner(tmp_path, "head")
    assert aligner.scan() == []


def test_scan_skips_an_unreadable_manifest_and_keeps_the_rest(tmp_path):
    _write_session_manifest(tmp_path, "s1", 1)
    (tmp_path / "s1" / auto_align.MANIFEST_DIR / "episode_0.json").write_text("{not json")
    aligner = AutoAligner(tmp_path, "head")
    jobs = aligner.scan()
    assert [job.episode_index for job in jobs] == [1]


def test_scan_uses_the_routed_destination_for_a_routed_episode(tmp_path):
    _write_session_manifest(tmp_path, "s1", 0, studio="Lab", assignment={"group": "Lab/20260101", "slot": 4})
    aligner = AutoAligner(tmp_path, "head")
    jobs = aligner.scan()
    assert jobs == [auto_align._Job("s1", 0, tmp_path / "Lab/20260101/episode_4")]


def test_scan_skips_a_routed_episode_that_is_already_aligned(tmp_path):
    _write_session_manifest(
        tmp_path, "s1", 0, aligned=True, studio="Lab", assignment={"group": "Lab/20260101", "slot": 4}
    )
    aligner = AutoAligner(tmp_path, "head")
    jobs = aligner.scan()
    assert jobs == []


@pytest.mark.parametrize("create_root", [False, True])
def test_scan_with_no_sessions_finds_nothing(tmp_path, create_root):
    root = tmp_path / "out"
    if create_root:
        root.mkdir()
    aligner = AutoAligner(root, "head")
    assert aligner.scan() == []


def test_scan_is_not_vetoed_by_a_declared_source_the_episode_did_not_record(tmp_path):
    _write_session_manifest(tmp_path, "s1", 0)
    (tmp_path / "s1" / "config.yaml").write_text(
        yaml.safe_dump({"video_sources": [{"name": "head"}, {"name": "optional_camera"}]}), encoding="utf-8"
    )
    aligner = AutoAligner(tmp_path, "head")
    jobs = aligner.scan()
    assert [job.episode_index for job in jobs] == [0]


def test_the_logger_is_in_the_isaaccapture_tree():
    assert auto_align.logger.name == "isaaccapture.egocap_web.auto_align"


async def test_a_kept_episode_is_aligned_by_a_child_process_with_its_slot_and_manifest(tmp_path, stub_tool):
    aligner = AutoAligner(tmp_path / "out", "head")
    aligner.submit(_result(index=3, final_path=tmp_path / "out" / "Lab" / "g" / "episode_000007"))
    task = asyncio.create_task(aligner.run())
    await aligner.close(task, 30)
    (argv,) = _stub_calls(stub_tool)
    assert argv == [
        str(tmp_path / "out" / "Lab" / "g"),
        "--episode",
        "7",
        "--index-source",
        "head",
        "--manifest-session",
        str(tmp_path / "out" / "session_a"),
        "--manifest-episode",
        "3",
    ]
    assert (tmp_path / "out" / "Lab" / "g_aligned" / "episode_7").is_dir()


async def test_an_episode_that_already_has_an_aligned_copy_is_not_aligned_again(tmp_path, stub_tool):
    (tmp_path / "group_aligned" / "episode_7").mkdir(parents=True)
    aligner = AutoAligner(tmp_path, "head")
    aligner.submit(_result(final_path=tmp_path / "group" / "episode_7"))
    task = asyncio.create_task(aligner.run())
    await aligner.close(task, 30)
    assert _stub_calls(stub_tool) == []


async def test_a_plain_file_at_the_copys_place_is_no_copy_to_the_scan_or_the_worker(tmp_path, stub_tool):
    _write_session_manifest(tmp_path, "s1", 0)
    (tmp_path / "s1_aligned").mkdir()
    (tmp_path / "s1_aligned" / "episode_0").write_text("not a copy")
    aligner = AutoAligner(tmp_path, "head")
    # The state does not take the file for a copy, so the scan must not either: the take would wait for ever.
    assert [job.final for job in aligner.scan()] == [tmp_path / "s1" / "episode_0"]
    task = asyncio.create_task(aligner.run())
    await _until(lambda: _stub_calls(stub_tool))
    await aligner.close(task, 30)
    assert [call[0] for call in _stub_calls(stub_tool)] == [str(tmp_path / "s1")]
    assert (tmp_path / "s1_aligned" / "episode_0").read_text() == "not a copy"


async def test_many_submits_are_all_aligned_in_order_and_close_drains_them(tmp_path, stub_tool):
    aligner = AutoAligner(tmp_path, "head")
    for index in range(6):
        aligner.submit(_result(index=index, final_path=tmp_path / f"g{index}" / f"episode_{index}"))
    task = asyncio.create_task(aligner.run())
    await aligner.close(task, 60)
    assert [call[0] for call in _stub_calls(stub_tool)] == [str(tmp_path / f"g{i}") for i in range(6)]
    assert aligner._queue.empty() and task.cancelled()


async def test_a_refusal_writes_a_marker_and_the_next_episode_is_still_aligned(tmp_path, stub_tool, caplog):
    aligner = AutoAligner(tmp_path, "head")
    aligner.submit(_result(index=1, final_path=tmp_path / "bad" / "episode_1"))
    aligner.submit(_result(index=2, final_path=tmp_path / "good" / "episode_2"))
    task = asyncio.create_task(aligner.run())
    with caplog.at_level(logging.INFO, logger=auto_align.logger.name):
        await aligner.close(task, 30)
    assert (tmp_path / "bad_aligned" / ".episode_1.refused").read_text() == "no qualified latency\n"
    assert (tmp_path / "good_aligned" / "episode_2").is_dir()
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "session_a episode 1" in warnings[0] and "no qualified latency" in warnings[0]
    assert any("session_a episode 2 was time-aligned" in r.getMessage() for r in caplog.records)


async def test_a_crash_is_logged_without_a_marker_and_the_next_episode_is_still_aligned(
    tmp_path, stub_tool, caplog
):
    aligner = AutoAligner(tmp_path, "head")
    aligner.submit(_result(index=1, final_path=tmp_path / "crash" / "episode_1"))
    aligner.submit(_result(index=2, final_path=tmp_path / "good" / "episode_2"))
    task = asyncio.create_task(aligner.run())
    with caplog.at_level(logging.WARNING, logger=auto_align.logger.name):
        await aligner.close(task, 30)
    # No copy and no refusal: the folder of copies holds only the count of the attempt that failed.
    assert [entry.name for entry in (tmp_path / "crash_aligned").iterdir()] == [".episode_1.failed"]
    assert "exited with status 4" in caplog.text
    assert (tmp_path / "good_aligned" / "episode_2").is_dir()


async def test_a_refused_episode_is_not_queued_again_until_its_marker_is_deleted(tmp_path, stub_tool):
    _write_session_manifest(tmp_path, "bad", 0)
    aligner = AutoAligner(tmp_path, "head")
    (job,) = aligner.scan()
    aligner.submit(_result(index=0, session_id="bad", final_path=job.final))
    task = asyncio.create_task(aligner.run())
    await aligner.close(task, 30)
    assert job.refused_marker.is_file() and aligner.scan() == []
    job.refused_marker.unlink()
    assert aligner.scan() == [job]


async def test_the_worker_aligns_what_the_startup_scan_finds_without_a_submit(tmp_path, stub_tool):
    _write_session_manifest(tmp_path, "s1", 0)
    _write_session_manifest(tmp_path, "s1", 1, aligned=True)
    aligner = AutoAligner(tmp_path, "head")
    task = asyncio.create_task(aligner.run())
    for _ in range(300):
        if (tmp_path / "s1_aligned" / "episode_0").is_dir():
            break
        await asyncio.sleep(0.05)
    await aligner.close(task, 30)
    assert len(_stub_calls(stub_tool)) == 1


async def test_a_failing_scan_is_logged_and_the_worker_still_aligns_submitted_episodes(
    tmp_path, stub_tool, monkeypatch, caplog
):
    def broken_scan():
        raise OSError("disk unavailable")

    aligner = AutoAligner(tmp_path, "head")
    monkeypatch.setattr(aligner, "scan", broken_scan)
    aligner.submit(_result(index=2, final_path=tmp_path / "good" / "episode_2"))
    task = asyncio.create_task(aligner.run())
    with caplog.at_level(logging.WARNING, logger=auto_align.logger.name):
        await aligner.close(task, 30)
    assert "recovery failed: disk unavailable" in caplog.text
    assert (tmp_path / "good_aligned" / "episode_2").is_dir()


async def test_close_kills_an_alignment_still_running_at_the_deadline_and_returns(tmp_path, stub_tool, caplog):
    aligner = AutoAligner(tmp_path, "head")
    aligner.submit(_result(index=1, final_path=tmp_path / "hang" / "episode_1"))
    task = asyncio.create_task(aligner.run())
    pid_file = Path(str(stub_tool) + ".pid")
    for _ in range(300):
        if pid_file.exists() and pid_file.read_text():
            break
        await asyncio.sleep(0.05)
    pid = int(pid_file.read_text())
    with caplog.at_level(logging.WARNING, logger=auto_align.logger.name):
        await asyncio.wait_for(aligner.close(task, 0.2), 10)
    assert "still has queued episodes" in caplog.text
    assert task.cancelled() and aligner._process is None
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert not (tmp_path / "hang_aligned").exists()


async def _until(condition) -> None:
    for _ in range(300):
        if condition():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("the condition never held")


async def test_the_worker_holds_the_session_it_is_aligning_and_no_other_and_lets_go_when_it_ends(
    tmp_path, stub_tool
):
    locks = SessionLocks()
    aligner = AutoAligner(tmp_path, "head", locks)
    aligner.submit(_result(index=1, final_path=tmp_path / "hang" / "episode_1"))
    aligner.submit(_result(index=2, final_path=tmp_path / "waiting" / "episode_2"))
    task = asyncio.create_task(aligner.run())
    pid_file = Path(str(stub_tool) + ".pid")
    await _until(lambda: pid_file.exists() and pid_file.read_text())
    hang, waiting = (tmp_path / "hang").resolve(), (tmp_path / "waiting").resolve()
    # Held for the whole alignment, so a correction of that session is refused until its copy is published.
    assert locks.acquire(hang, CORRECTION) == ALIGNER
    # An episode still waiting holds nothing: a correction of its session may run before its turn comes.
    assert locks.acquire(waiting, CORRECTION) is None
    locks.release(waiting)
    await asyncio.wait_for(aligner.close(task, 0.2), 10)
    assert locks.acquire(hang, CORRECTION) is None  # a killed alignment lets go as well


async def test_a_queued_episode_does_not_start_while_its_session_is_being_corrected(
    tmp_path, stub_tool, monkeypatch
):
    monkeypatch.setattr(auto_align, "_LOCK_RETRY_SECONDS", 0.01)
    locks = SessionLocks()
    aligner = AutoAligner(tmp_path, "head", locks)
    group = tmp_path / "group"
    group.mkdir()
    # A correction of the session is being written when the episode's turn comes.
    assert locks.acquire(group.resolve(), CORRECTION) is None
    aligner.submit(_result(index=1, final_path=group / "episode_1"))
    task = asyncio.create_task(aligner.run())
    await asyncio.sleep(0.3)
    assert _stub_calls(stub_tool) == []  # no label was copied while the correction held the session
    locks.release(group.resolve())
    await _until(lambda: (tmp_path / "group_aligned" / "episode_1").is_dir())
    assert len(_stub_calls(stub_tool)) == 1
    await asyncio.wait_for(aligner.close(task, 5), 10)
    assert locks.acquire(group.resolve(), CORRECTION) is None


async def test_waiting_for_a_session_being_corrected_asks_the_filesystem_nothing_on_the_event_loop(
    tmp_path, stub_tool, monkeypatch
):
    monkeypatch.setattr(auto_align, "_LOCK_RETRY_SECONDS", 0.01)
    locks = SessionLocks()
    aligner = AutoAligner(tmp_path, "head", locks)
    group = tmp_path / "group"
    group.mkdir()
    assert locks.acquire(group.resolve(), CORRECTION) is None
    loop_thread, asked_on_loop, real_stat = threading.get_ident(), [], session_locks.os.stat

    def stat(path, *args, **kwargs):
        if threading.get_ident() == loop_thread:
            asked_on_loop.append(path)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(session_locks.os, "stat", stat)
    aligner.submit(_result(index=1, final_path=group / "episode_1"))
    task = asyncio.create_task(aligner.run())
    await asyncio.sleep(0.3)  # many tries at the lock
    held_while_waiting = list(asked_on_loop)
    locks.release(group.resolve())
    await _until(lambda: (tmp_path / "group_aligned" / "episode_1").is_dir())
    await asyncio.wait_for(aligner.close(task, 5), 10)
    assert held_while_waiting == []


def test_a_lock_taken_with_its_identity_is_the_same_lock_and_asks_the_filesystem_nothing(tmp_path, monkeypatch):
    locks = SessionLocks()
    session = tmp_path / "session"
    session.mkdir()
    key = session_locks.identity(session)
    monkeypatch.setattr(session_locks.os, "stat", lambda *_a, **_k: pytest.fail("the filesystem was asked"))
    assert locks.acquire(session, ALIGNER, key=key) is None
    assert locks.acquire(session, CORRECTION, key=key) == ALIGNER
    monkeypatch.undo()
    assert locks.acquire(session, CORRECTION) == ALIGNER
    locks.release(session)
    assert locks.acquire(session, CORRECTION) is None


def test_a_session_lock_has_one_holder_and_keeps_nothing_once_released(tmp_path):
    locks = SessionLocks()
    one, other = tmp_path / "one", tmp_path / "other"
    assert locks.acquire(one, ALIGNER) is None
    assert locks.acquire(one, CORRECTION) == ALIGNER and locks.acquire(one, ALIGNER) == ALIGNER
    assert locks.acquire(other, CORRECTION) is None
    locks.release(one)
    locks.release(other)
    locks.release(other)  # releasing what is not held is harmless
    # Only held sessions are listed, so the registry does not grow with the sessions on disk.
    assert locks._held == {}
    assert locks.acquire(one, CORRECTION) is None


async def test_a_kept_episode_is_aligned_for_real_through_the_command_line_tool(tmp_path):
    session = tmp_path / "out" / "s1"
    build_raw(session)
    write_manifest(session, make_manifest(session, session_id="s1"))
    aligner = AutoAligner(tmp_path / "out", INDEX)
    assert [job.episode_index for job in aligner.scan()] == [0]
    task = asyncio.create_task(aligner.run())
    for _ in range(1200):
        if (tmp_path / "out" / "s1_aligned" / "episode_0").is_dir():
            break
        await asyncio.sleep(0.1)
    await aligner.close(task, 120)
    assert (tmp_path / "out" / "s1_aligned" / "episode_0").is_dir()
    assert aligner.scan() == []


@pytest.mark.parametrize(
    ("stated", "said"), [(True, "70.0 ms of camera lag taken off"), (False, "no camera lag taken off")]
)
async def test_the_camera_lag_a_session_states_is_taken_off_by_the_real_tool_and_the_log_says_what_was(
    tmp_path, caplog, stated, said
):
    session = tmp_path / "out" / "s1"
    # Recorded with 20 ms taken off the tracking's times; the headset calibration stored 50 ms under none.
    build_raw(session, timing=timing_under(0.02))
    if stated:
        state_a_lag(session)
    write_manifest(session, make_manifest(session, session_id="s1"))
    aligner = AutoAligner(tmp_path / "out", INDEX)
    aligner.submit(_result(index=0, session_id="s1", final_path=session / "episode_0"))
    task = asyncio.create_task(aligner.run())
    with caplog.at_level(logging.INFO, logger=auto_align.logger.name):
        await aligner.close(task, 120)
    episode = zarr.open_group(str(tmp_path / "out" / "s1_aligned" / "episode_0"), mode="r")
    recorded = zarr.open_group(str(session / "episode_0"), mode="r")[INDEX]["capture_time"][:]
    kept = recorded[episode["valid_indices"][:]]
    if stated:
        assert episode.attrs["latency"]["camera_lag"] == 0.05 + 0.02
        assert episode["valid_timestamps"][:].tolist() == (kept - (0.05 + 0.02)).tolist()
    else:
        assert "camera_lag" not in dict(episode.attrs).get("latency", {})
        assert episode["valid_timestamps"][:].tolist() == kept.tolist()
    (message,) = [record.getMessage() for record in caplog.records if record.levelno == logging.INFO]
    assert message.startswith("s1 episode 0 was time-aligned (aligned episode_0: ")
    assert message.endswith(f" of 36 frames, {said})")


async def test_a_summary_the_tool_printed_is_carried_in_the_log_line_and_no_summary_leaves_the_line_bare(
    tmp_path, stub_tool, caplog
):
    aligner = AutoAligner(tmp_path, "head")
    aligner.submit(_result(index=1, final_path=tmp_path / "says" / "episode_1"))
    aligner.submit(_result(index=2, final_path=tmp_path / "good" / "episode_2"))
    task = asyncio.create_task(aligner.run())
    with caplog.at_level(logging.INFO, logger=auto_align.logger.name):
        await aligner.close(task, 30)
    assert [record.getMessage() for record in caplog.records] == [
        "session_a episode 1 was time-aligned (aligned episode_1: 46 of 48 frames, no camera lag taken off)",
        "session_a episode 2 was time-aligned",
    ]


async def test_only_the_last_line_the_tool_printed_is_logged_and_no_more_than_a_bounded_length_of_it(
    tmp_path, stub_tool, caplog
):
    """A tool that prints before its summary, or a summary of any length, cannot fill the backend's log."""
    aligner = AutoAligner(tmp_path, "head")
    aligner.submit(_result(index=1, final_path=tmp_path / "chatty" / "episode_1"))
    task = asyncio.create_task(aligner.run())
    with caplog.at_level(logging.INFO, logger=auto_align.logger.name):
        await aligner.close(task, 30)
    assert [record.getMessage() for record in caplog.records] == [
        "session_a episode 1 was time-aligned (aligned "
        + "x" * (auto_align._MAX_SUMMARY_CHARS - len("aligned "))
        + ")"
    ]
    assert auto_align._summary_line(b"") == auto_align._summary_line(b" \n\n") == ""
    assert auto_align._summary_line(b"first\r\n  last  \n") == "last"


async def test_an_episode_the_tool_refuses_is_marked_with_its_reason_and_left_unaligned(tmp_path):
    session = tmp_path / "out" / "s1"
    build_raw(session)
    # A take whose own timing evidence qualifies every source, so it is handed to the tool, and whose record
    # holds no evidence that its rows are continuous, which the tool refuses.
    write_manifest(session, make_manifest(session, session_id="s1", continuity=None))
    aligner = AutoAligner(tmp_path / "out", INDEX)
    aligner.submit(_result(index=0, session_id="s1", final_path=session / "episode_0"))
    assert aligner._queued == {session / "episode_0"}
    task = asyncio.create_task(aligner.run())
    await aligner.close(task, 120)
    marker = tmp_path / "out" / "s1_aligned" / ".episode_0.refused"
    assert marker.read_text().strip() and not (tmp_path / "out" / "s1_aligned" / "episode_0").exists()


async def test_a_take_kept_with_an_index_camera_its_evidence_does_not_qualify_is_not_handed_to_the_tool(tmp_path):
    # What the test above used to make a refusal of: an index camera the take has no evidence for. Kept, such
    # a take is now judged as the scan at a start judges it, and is not handed to the tool at all.
    session = tmp_path / "out" / "s1"
    build_raw(session)
    write_manifest(session, make_manifest(session, session_id="s1"))
    aligner = AutoAligner(tmp_path / "out", "not_a_camera")
    aligner.submit(_result(index=0, session_id="s1", final_path=session / "episode_0"))
    assert not aligner._queued and aligner.scan() == []
    state = aligner.last_take_state("ep0")
    assert (state["state"], state["reason"]) == ("not_needed", alignment_state.NO_TIMING_EVIDENCE)
    assert not (tmp_path / "out" / "s1_aligned").exists()


#: What the child runs first when "the software has been updated": a build that reads the next layout.
UPDATED_BUILD = "from egocap.calibration import provenance\n\nprovenance.SCHEMA_VERSION = 2\n"


async def _one_start(out: Path, done) -> list[str]:
    """One start of the backend's aligner on the output ``out``: what its start-up scan finds, the worker left
    to run until ``done`` holds, then stopped as a shutdown stops it."""
    aligner = AutoAligner(out, INDEX)
    found = [f"{job.session_id}/episode_{job.episode_index}" for job in aligner.scan()]
    task = asyncio.create_task(aligner.run())
    # The child is a whole interpreter with its imports to load.
    for _ in range(1200):
        if done():
            break
        await asyncio.sleep(0.1)
    await aligner.close(task, 120)
    assert done()
    return found


async def test_a_take_refused_over_a_newer_session_file_is_not_marked_and_is_aligned_once_the_software_is_updated(
    tmp_path, monkeypatch, caplog
):
    out = tmp_path / "out"
    session = out / "s1"
    build_raw(session, timing=timing_under(0.02))
    state_a_lag(session)
    stated = json.loads((session / HEAD_EXTRINSICS).read_text())
    (session / HEAD_EXTRINSICS).write_text(json.dumps({**stated, "schema_version": 2}))
    write_manifest(session, make_manifest(session, session_id="s1"))
    marker = out / "s1_aligned" / ".episode_0.refused"
    aligned = out / "s1_aligned" / "episode_0"
    caplog.set_level(logging.WARNING, logger=auto_align.logger.name)

    def recorded() -> dict[str, bytes]:
        return {str(path.relative_to(session)): path.read_bytes() for path in session.rglob("*") if path.is_file()}

    before = recorded()

    # This build reads layout 1: the take is not aligned, the log says what to do, and nothing marks the take
    # as refused, so every later start finds it again.
    for _ in range(2):
        caplog.clear()
        assert await _one_start(out, lambda: len(caplog.records) > 0) == ["s1/episode_0"]
        assert [record.getMessage() for record in caplog.records] == [
            "s1 episode 0 was not time-aligned: not aligned: this session's head_camera_extrinsics.json is "
            "written in layout 2, and this software reads up to layout 1: the take is not aligned, since the "
            "camera's lag is stated in that file; update the software to align it"
        ]
        assert not marker.exists() and not aligned.exists()

    # The software is updated, as the sentence asks: the next start aligns the take, with its lag taken off.
    newer = tmp_path / "newer_build"
    newer.mkdir()
    (newer / "sitecustomize.py").write_text(UPDATED_BUILD)
    monkeypatch.setenv("PYTHONPATH", f"{newer}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    assert await _one_start(out, aligned.is_dir) == ["s1/episode_0"]
    assert not marker.exists()
    assert zarr.open_group(str(aligned), mode="r").attrs["latency"]["camera_lag"] == 0.05 + 0.02
    assert AutoAligner(out, INDEX).scan() == []
    # Refused or aligned, the recording itself is only read.
    assert recorded() == before


async def test_only_the_good_take_of_a_session_with_a_newer_file_is_tried_again_and_a_bad_one_is_never_aligned(
    tmp_path, monkeypatch, caplog
):
    """The real tool on a session whose stated lag is in a layout this build does not read, holding a good
    take, one the capture checks flagged, and one they set apart."""
    out = tmp_path / "out"
    session = out / "s1"
    build_raw(session, timing=timing_under(0.02))
    state_a_lag(session)
    stated = json.loads((session / HEAD_EXTRINSICS).read_text())
    (session / HEAD_EXTRINSICS).write_text(json.dumps({**stated, "schema_version": 2}))
    write_manifest(session, make_manifest(session, session_id="s1", qc_decision="PASSED"))
    write_manifest(session, make_manifest(session, 1, session_id="s1", qc_decision="FLAGGED_BAD"))
    set_apart = dict(storage_phase="QUARANTINED", finalization=FINALIZATION_QUARANTINE, qc_decision="FLAGGED_BAD")
    _write_session_manifest(out, "s1", 2, qualified=None, **set_apart)
    copies = out / "s1_aligned"
    caplog.set_level(logging.WARNING, logger=auto_align.logger.name)

    # Every start tries the good take alone: it is the only one handed to the tool, and the only one the log
    # speaks of. It leaves no marker, since a newer file is no refusal of the take for what it is.
    for _ in range(2):
        caplog.clear()
        assert await _one_start(out, lambda: len(caplog.records) > 0) == ["s1/episode_0"]
        assert [record.getMessage().split(":")[0] for record in caplog.records] == [
            "s1 episode 0 was not time-aligned"
        ]
        # Neither a copy nor a refusal: only the count of the attempts that failed.
        assert [entry.name for entry in copies.iterdir()] == [".episode_0.failed"]

    # With the software updated the good take is aligned. The takes the checks marked bad are not, and they are
    # not marked as refused either: they were never the tool's to refuse.
    newer = tmp_path / "newer_build"
    newer.mkdir()
    (newer / "sitecustomize.py").write_text(UPDATED_BUILD)
    monkeypatch.setenv("PYTHONPATH", f"{newer}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    assert await _one_start(out, (copies / "episode_0").is_dir) == ["s1/episode_0"]
    assert sorted(entry.name for entry in copies.iterdir() if entry.name.startswith((".", "episode_"))) == [
        "episode_0"
    ]
    assert AutoAligner(out, INDEX).scan() == []


async def test_an_unreadable_manifest_leaves_no_marker_and_a_later_scan_queues_the_episode_again(tmp_path):
    session = tmp_path / "out" / "s1"
    build_raw(session)
    write_manifest(session, make_manifest(session, session_id="s1"))
    aligner = AutoAligner(tmp_path / "out", INDEX)
    (job,) = aligner.scan()
    manifest = session / auto_align.MANIFEST_DIR / "episode_0.json"
    original = manifest.read_text()
    aligner.submit(_result(index=0, session_id="s1", final_path=job.final))
    manifest.write_text("{not json")
    task = asyncio.create_task(aligner.run())
    await aligner.close(task, 120)
    assert not job.refused_marker.exists() and not job.aligned.exists()
    manifest.write_text(original)
    assert aligner.scan() == [job]


async def test_a_missing_manifest_exits_2_without_a_marker(tmp_path):
    session = tmp_path / "out" / "s1"
    build_raw(session)
    aligner = AutoAligner(tmp_path / "out", INDEX)
    aligner.submit(_result(index=0, session_id="s1", final_path=session / "episode_0"))
    task = asyncio.create_task(aligner.run())
    await aligner.close(task, 120)
    assert [entry.name for entry in (tmp_path / "out" / "s1_aligned").iterdir()] == [".episode_0.failed"]


def _old(path, days=2):
    stamp = time.time() - days * 86400
    os.utime(path, (stamp, stamp))


def test_scan_lists_a_sessions_takes_by_their_number_and_not_by_their_names_spelling(tmp_path):
    for session, index in (("s2", 0), ("s1", 10), ("s1", 2), ("s1", 1)):
        _write_session_manifest(tmp_path, session, index)
    listed = [(job.session_id, job.episode_index) for job in AutoAligner(tmp_path, "head").scan()]
    assert listed == [("s1", 1), ("s1", 2), ("s1", 10), ("s2", 0)]


def test_scan_removes_old_staging_directories_beside_a_group_and_keeps_fresh_ones(tmp_path):
    _write_session_manifest(tmp_path, "s1", 0)
    stale = tmp_path / ".s1_aligned.staging-abc"
    fresh = tmp_path / ".s1_aligned.staging-def"
    unrelated = tmp_path / ".other_aligned.staging-xyz"
    for directory in (stale, fresh, unrelated):
        (directory / "episode_0").mkdir(parents=True)
    _old(stale)
    _old(unrelated)
    AutoAligner(tmp_path, "head").scan()
    assert not stale.exists() and fresh.is_dir() and unrelated.is_dir()


def test_a_group_whose_name_reads_like_a_pattern_finds_its_own_staging_and_no_other_groups(tmp_path):
    _write_session_manifest(tmp_path, "a[b]", 0)
    own = tmp_path / ".a[b]_aligned.staging-7-x"
    # What the unescaped name would match as a pattern: the staging of a group named "ab".
    others = tmp_path / ".ab_aligned.staging-7-y"
    for directory in (own, others):
        (directory / "episode_0").mkdir(parents=True)
    assert auto_align._staging_of(auto_align._Job("a[b]", 0, tmp_path / "a[b]" / "episode_0"), 7) == [own]
    _old(own)
    _old(others)
    AutoAligner(tmp_path, "head").scan()
    assert not own.exists() and others.is_dir()
