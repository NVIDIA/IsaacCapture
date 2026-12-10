# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What the page receives about a take and its pending takes, and what its two commands for a pending take do.

Every take is recorded through the real coordinator and the real recording service from frames built in the test
(see qc_takes.py), and every command goes through the command handler the WebSocket uses. Where a command leads
to recorded media being removed, the whole recording output is compared file by file before and after.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json

import pytest

import recording_service.output_scan as output_scan
import recording_service.recording_service as service_module
from egocap.recording import episode_layout
from egocap.recording.capture_qc_policy import CaptureQcPolicy, resolve_policy
from egocap.recording.episode_layout import read_manifest
from egocap_web import recording_adapter
from egocap_web.recording_command import (
    RecordingCommandError,
    RecordingContext,
    handle_recording_command,
    parse_recording_command,
)
from egocap_web.recording_session import RecordingSessionCoordinator
from recording_service import RecordingPhase, SessionNotFoundError
from tests.backend.qc_takes import (
    ALWAYS_READY,
    CAMERA,
    changed,
    config_factory,
    make_coordinator,
    offer,
    take_frames,
    tree,
    with_verdict,
)

TOKEN = "<test-token>"
HEAD_FROZEN = (
    "The headset did not move for 2.0 s (limit 1 s). "
    "Check that the headset and both controllers are on, charged and in view."
)
CAMERA_SLOW = (
    "Camera head_human_camera averaged 15.5 fps, below the minimum of 25.8 fps (0.86 of 30 fps). "
    "Check the camera's cable and the load on this PC, then record the take again."
)
CAMERA_STALE = "camera 'head_human_camera' is stale or has no sample yet"
INTERRUPTED = f"A capture source stopped while the take was recording: {CAMERA_STALE}."


def _no_hand_tracked(tracking, sensors=False):
    """The adapter's glove row when neither wrist is tracked: no row, and the reason for each side."""
    return None, (recording_adapter.SKIP_WRIST_INVALID, recording_adapter.SKIP_WRIST_INVALID)


def _context(coordinator: RecordingSessionCoordinator) -> RecordingContext:
    coordinator.set_task("pour water")
    return RecordingContext(coordinator=coordinator, control_token=TOKEN)


async def _send(context: RecordingContext, action: str, request_id: str = "r", **payload) -> dict:
    """One command through the handler the WebSocket uses; returns the whole reply."""
    command = parse_recording_command(
        {
            "request_id": request_id,
            "action": action,
            "payload": {"batch_id": context.batch_id, **payload},
            "operator_token": "alex",
            "control_token": TOKEN,
        }
    )
    reply = await handle_recording_command(command, context)
    # What a take's checks made of it is published after its stop is answered: these tests read the verdict.
    return await with_verdict(context, reply) if action == "stop_episode" else reply


async def _take(context: RecordingContext, frames=None) -> dict:
    """Record one take from Record to Stop through the commands; returns the snapshot after Stop."""
    started = await _send(context, "start_episode")
    assert started["outcome"] == "ok", started["reason"]
    episode_id = started["snapshot"]["current_episode_id"]
    offer(context.coordinator, take_frames() if frames is None else frames)
    stopped = await _send(context, "stop_episode", episode_id=episode_id)
    assert stopped["outcome"] == "ok", stopped["reason"]
    return stopped["snapshot"]


async def _interrupt(context: RecordingContext, frames=None) -> dict:
    """Start a take and lose a capture source during it; returns the snapshot once the take is retained."""
    started = await _send(context, "start_episode")
    assert started["outcome"] == "ok", started["reason"]
    offer(context.coordinator, take_frames(seconds=1.0) if frames is None else frames)
    context.coordinator.on_capture_lost(CAMERA_STALE)
    for _ in range(500):
        snapshot = context.coordinator.snapshot()
        if snapshot.service.phase is RecordingPhase.RECOVERY_REQUIRED and snapshot.active_operation is None:
            break
        await asyncio.sleep(0.01)
    return context.snapshot()


def _session_of(snapshot: dict) -> str:
    return snapshot["last_result"]["episode_id"].split("/")[0]


# --- the outcome of each take ----------------------------------------------------------------


async def test_a_kept_take_is_sent_with_its_outcome_and_counts_as_saved(tmp_path):
    context = _context(make_coordinator(tmp_path / "out"))
    snapshot = await _take(context)
    session = _session_of(snapshot)
    assert snapshot["last_result"] == {
        "episode_id": f"{session}/episode_0",
        "disposition": "KEPT",
        "outcome": "kept",
        "qc_decision": "PASSED",
        "reasons": [],
        "warnings": [],
        "media_removed": False,
        "location": f"{session}/episode_0",
        "issues": [],
        "duration_ms": 2000,
        "earlier_session": False,
    }
    counts = {
        name: snapshot[name] for name in ("saved_count", "flagged_count", "quarantined_count", "rejected_count")
    }
    assert counts == {"saved_count": 1, "flagged_count": 0, "quarantined_count": 0, "rejected_count": 0}
    assert snapshot["pending_takes"] == [] and snapshot["episode_phase"] == "IDLE"
    json.dumps(snapshot)
    await context.coordinator.close()


async def test_a_frozen_take_is_sent_as_quarantined_with_the_stream_the_measure_the_limit_and_what_to_check(
    tmp_path,
):
    context = _context(make_coordinator(tmp_path / "out"))
    snapshot = await _take(context, take_frames(frozen_head=True))
    result, session = snapshot["last_result"], _session_of(snapshot)
    assert (result["disposition"], result["outcome"], result["qc_decision"]) == (
        "QUARANTINED",
        "quarantined",
        "FLAGGED_BAD",
    )
    assert result["reasons"] == [HEAD_FROZEN] and result["media_removed"] is False
    assert result["location"] == f"_quarantine/{session}/episode_0"
    # Its warnings are the same finding seen by the advisories: nearly still, and unchanged for the whole take.
    assert result["warnings"] == [
        "The headset barely moved for 2.0 s (limit 2 s).",
        "The headset did not change for the whole take.",
    ]
    assert (snapshot["saved_count"], snapshot["quarantined_count"], snapshot["flagged_count"]) == (0, 1, 0)
    # A quarantined take is resolved: nothing is pending and the next take can start.
    assert snapshot["pending_takes"] == [] and snapshot["ready_to_record"] is True
    await context.coordinator.close()


async def test_with_quarantine_off_the_same_take_is_sent_as_flagged_and_stays_in_its_session(tmp_path):
    policy = resolve_policy({}, {"guardrails": {"quarantine": False}})
    context = _context(make_coordinator(tmp_path / "out", policy))
    snapshot = await _take(context, take_frames(frozen_head=True))
    result, session = snapshot["last_result"], _session_of(snapshot)
    assert (result["disposition"], result["outcome"], result["qc_decision"]) == ("KEPT", "flagged", "FLAGGED_BAD")
    assert result["reasons"] == [HEAD_FROZEN] and result["location"] == f"{session}/episode_0"
    assert (snapshot["saved_count"], snapshot["flagged_count"], snapshot["quarantined_count"]) == (0, 1, 0)
    await context.coordinator.close()


async def test_a_camera_rejection_is_sent_with_the_camera_its_rate_and_the_limit_and_its_media_is_gone(tmp_path):
    root = tmp_path / "out"
    context = _context(make_coordinator(root))
    await _take(context)
    before = tree(root)
    snapshot = await _take(context, take_frames(camera_hole=1.0))
    result, session = snapshot["last_result"], _session_of(snapshot)
    assert (result["disposition"], result["outcome"], result["qc_decision"]) == (
        "REJECTED",
        "rejected",
        "REJECTED_CAMERA",
    )
    assert result["reasons"] == [CAMERA_SLOW] and result["media_removed"] is True and result["location"] is None
    assert (snapshot["saved_count"], snapshot["rejected_count"]) == (1, 1)
    # The rejected take's manifest, and the session's failure log with its line.
    new = {f"{session}/.recording/episode_1.json", f"{session}/errors.jsonl"}
    assert changed(before, tree(root)) == (set(), new, set())
    await context.coordinator.close()


async def test_an_integrity_rejection_is_sent_as_rejected_with_its_data_kept(tmp_path, monkeypatch):
    policy = resolve_policy({}, {"guardrails": {"gloves_expected": True}})
    context = _context(make_coordinator(tmp_path / "out", policy))
    monkeypatch.setattr(recording_adapter, "build_manus_glove_row", _no_hand_tracked)
    snapshot = await _take(context)
    result, session = snapshot["last_result"], _session_of(snapshot)
    assert (result["disposition"], result["outcome"], result["qc_decision"]) == (
        "REJECTED",
        "rejected_data_kept",
        "SKIPPED",
    )
    assert result["reasons"] == [
        "The recorded data failed an integrity check: manus_glove: required source has no rows."
    ]
    assert result["media_removed"] is False and result["location"] == f"{session}/episode_0.pending"
    assert (tmp_path / "out" / session / "episode_0.pending").is_dir()
    assert snapshot["rejected_count"] == 1 and snapshot["saved_count"] == 0
    await context.coordinator.close()


async def test_a_discarded_take_is_sent_as_discarded_and_adds_to_no_count(tmp_path):
    context = _context(make_coordinator(tmp_path / "out"))
    started = await _send(context, "start_episode")
    offer(context.coordinator, take_frames(seconds=0.5))
    reply = await _send(context, "discard_episode", episode_id=started["snapshot"]["current_episode_id"])
    result = reply["snapshot"]["last_result"]
    assert (result["disposition"], result["outcome"], result["media_removed"]) == ("DISCARDED", "discarded", True)
    assert result["reasons"] == [] and result["location"] is None
    counts = [
        reply["snapshot"][n] for n in ("saved_count", "flagged_count", "quarantined_count", "rejected_count")
    ]
    assert counts == [0, 0, 0, 0]
    await context.coordinator.close()


async def test_a_new_batch_starts_every_count_again(tmp_path):
    context = _context(make_coordinator(tmp_path / "out"))
    await _take(context)
    await _take(context, take_frames(frozen_head=True))
    await _take(context, take_frames(camera_hole=1.0))
    before = context.snapshot()
    assert (before["saved_count"], before["quarantined_count"], before["rejected_count"]) == (1, 1, 1)
    reply = await _send(context, "new_batch")
    snapshot = reply["snapshot"]
    assert reply["outcome"] == "ok" and snapshot["last_result"] is None
    assert [snapshot[n] for n in ("saved_count", "flagged_count", "quarantined_count", "rejected_count")] == [
        0
    ] * 4
    await context.coordinator.close()


# --- a pending take of the open session ------------------------------------------------------


async def test_an_interrupted_take_is_sent_as_interrupted_and_listed_as_the_one_blocking_record(tmp_path):
    context = _context(make_coordinator(tmp_path / "out"))
    snapshot = await _interrupt(context)
    result, session = snapshot["last_result"], _session_of(snapshot)
    assert (result["disposition"], result["outcome"], result["qc_decision"]) == (
        "RECOVERY_REQUIRED",
        "interrupted",
        None,
    )
    assert result["reasons"] == [INTERRUPTED] and result["issues"] == [INTERRUPTED]
    assert result["location"] == f"{session}/episode_0.pending" and result["media_removed"] is False
    assert snapshot["episode_phase"] == "RECOVERY_REQUIRED" and snapshot["ready_to_record"] is False
    (pending,) = snapshot["pending_takes"]
    assert pending == {
        "episode_id": f"{session}/episode_0",
        "session_id": session,
        "index": 0,
        "phase": "WRITING",
        "recoverable": False,
        "recoverable_known": True,
        "discardable": True,
        "needs_restart": False,
        "blocks_new_batch": False,
        "current": True,
        "reason": INTERRUPTED,
        "recover_note": "This take was cut off while it was being written, so it is incomplete. "
        "It can only be discarded.",
        "task": "pour water",
        "operator": "alex",
        "duration_ms": 0,
    }
    assert snapshot["saved_count"] == 0
    json.dumps(snapshot)
    await context.coordinator.close()


async def test_recover_on_a_take_cut_off_while_writing_is_rejected_with_the_reason_and_changes_nothing(tmp_path):
    root = tmp_path / "out"
    context = _context(make_coordinator(root))
    snapshot = await _interrupt(context)
    before = tree(root)
    reply = await _send(context, "recover_pending", episode_id=snapshot["pending_takes"][0]["episode_id"])
    assert (reply["outcome"], reply["reason"]) == (
        "rejected",
        "This take was cut off while it was being written and cannot be recovered; discard it.",
    )
    assert tree(root) == before and reply["snapshot"]["pending_takes"] == snapshot["pending_takes"]
    assert str(root) not in reply["reason"]
    await context.coordinator.close()


async def test_discarding_the_pending_take_removes_only_it_and_returns_the_session_to_idle(tmp_path):
    root = tmp_path / "out"
    context = _context(make_coordinator(root))
    kept = await _take(context)
    quarantined = await _take(context, take_frames(frozen_head=True))
    (root / "notes.txt").write_text("operator notes")
    snapshot = await _interrupt(context)
    session = _session_of(kept)
    before = tree(root)
    pending_files = {path for path in before if path.startswith(f"{session}/episode_2.pending/")}
    assert pending_files
    reply = await _send(context, "discard_pending", episode_id=snapshot["pending_takes"][0]["episode_id"])
    assert reply["outcome"] == "ok" and reply["reason"] is None
    after = reply["snapshot"]
    assert (after["last_result"]["outcome"], after["last_result"]["media_removed"]) == ("discarded", True)
    assert after["pending_takes"] == [] and after["episode_phase"] == "IDLE" and after["ready_to_record"] is True
    # Only the pending take's own files are gone, and only its manifest changed.
    assert changed(before, tree(root)) == (pending_files, set(), {f"{session}/.recording/episode_2.json"})
    assert (root / kept["last_result"]["location"]).is_dir()
    assert (root / quarantined["last_result"]["location"]).is_dir()
    # Record works again in the same session, without a new batch.
    assert (await _take(context))["last_result"]["episode_id"] == f"{session}/episode_3"
    assert context.snapshot()["saved_count"] == 2
    await context.coordinator.close()


def _fail_first_removal(monkeypatch):
    """Make the recording service's next removal of a rejected take fail after one directory is gone."""
    real_remove, state = service_module.remove_owned_episode, {"failing": True}

    def remove(session_path, manifest):
        if not state["failing"]:
            return real_remove(session_path, manifest)
        state["failing"] = False
        real_rmtree, deleted = episode_layout.shutil.rmtree, []

        def rmtree(path, *args, **kwargs):
            if deleted:
                raise OSError("device error")
            deleted.append(path)
            real_rmtree(path, *args, **kwargs)

        episode_layout.shutil.rmtree = rmtree
        try:
            return real_remove(session_path, manifest)
        finally:
            episode_layout.shutil.rmtree = real_rmtree

    monkeypatch.setattr(service_module, "remove_owned_episode", remove)


async def test_a_rejection_whose_removal_failed_part_way_is_listed_and_recover_finishes_removing_only_it(
    tmp_path, monkeypatch
):
    root = tmp_path / "out"
    context = _context(make_coordinator(root))
    kept = await _take(context)
    session = _session_of(kept)
    before_take = tree(root)
    _fail_first_removal(monkeypatch)
    snapshot = await _take(context, take_frames(camera_hole=1.0))
    assert snapshot["last_result"]["outcome"] == "interrupted"
    assert snapshot["last_result"]["reasons"] == ["Finishing the take failed part-way; see the backend log."]
    assert snapshot["last_result"]["qc_decision"] == "REJECTED_CAMERA"
    (pending,) = snapshot["pending_takes"]
    assert (pending["phase"], pending["recoverable"], pending["current"]) == ("CHECKED", True, True)
    assert pending["recover_note"] == "The camera check rejected this take. Recover finishes removing its media."
    assert snapshot["ready_to_record"] is False and snapshot["rejected_count"] == 0
    reply = await _send(context, "recover_pending", episode_id=pending["episode_id"])
    assert reply["outcome"] == "ok"
    after = reply["snapshot"]
    assert (after["last_result"]["outcome"], after["last_result"]["media_removed"]) == ("rejected", True)
    assert after["last_result"]["reasons"] == [CAMERA_SLOW]
    assert after["pending_takes"] == [] and after["ready_to_record"] is True and after["rejected_count"] == 1
    # Against the output before the take started, only the rejected take's manifest and the session's failure
    # log, with one line for the take, are new.
    new = {f"{session}/.recording/episode_1.json", f"{session}/errors.jsonl"}
    assert changed(before_take, tree(root)) == (set(), new, set())
    assert len((root / session / "errors.jsonl").read_text().splitlines()) == 1
    await context.coordinator.close()


async def test_a_take_whose_checks_could_not_run_is_recovered_judged_and_counted(tmp_path, monkeypatch):
    context = _context(make_coordinator(tmp_path / "out"))
    real_check = service_module.check_capture_quality
    monkeypatch.setattr(service_module, "check_capture_quality", lambda *_: (_ for _ in ()).throw(OSError("busy")))
    snapshot = await _take(context, take_frames(frozen_head=True))
    (pending,) = snapshot["pending_takes"]
    assert (pending["phase"], pending["recoverable"]) == ("SEALED", True)
    assert pending["recover_note"] == "Recover runs the checks on this take and finishes it."
    monkeypatch.setattr(service_module, "check_capture_quality", real_check)
    reply = await _send(context, "recover_pending", episode_id=pending["episode_id"])
    after = reply["snapshot"]
    assert reply["outcome"] == "ok" and after["last_result"]["outcome"] == "quarantined"
    assert after["last_result"]["reasons"] == [HEAD_FROZEN]
    assert after["quarantined_count"] == 1 and after["pending_takes"] == []
    await context.coordinator.close()


async def test_a_command_for_a_take_that_is_not_pending_is_rejected(tmp_path):
    context = _context(make_coordinator(tmp_path / "out"))
    kept = await _take(context)
    for action in ("recover_pending", "discard_pending"):
        reply = await _send(context, action, episode_id=kept["last_result"]["episode_id"])
        assert (reply["outcome"], reply["reason"]) == ("rejected", "That take is no longer pending.")
        reply = await _send(context, action, episode_id="session_none/episode_0")
        assert (reply["outcome"], reply["reason"]) == ("rejected", "That take is no longer pending.")
    await context.coordinator.close()


@pytest.mark.parametrize("action", ["recover_pending", "discard_pending"])
def test_the_two_commands_need_a_batch_and_an_episode_id(action):
    for payload in ({"batch_id": "b"}, {"episode_id": "s/episode_0"}, {"batch_id": "b", "episode_id": ""}):
        with pytest.raises(RecordingCommandError):
            parse_recording_command({"request_id": "r", "action": action, "payload": payload})
    parsed = parse_recording_command(
        {"request_id": "r", "action": action, "payload": {"batch_id": "b", "episode_id": "s/episode_0"}}
    )
    assert parsed.action == action


@pytest.mark.parametrize("action", ["recover_pending", "discard_pending"])
async def test_the_two_commands_need_the_control_token_an_operator_and_the_current_batch(tmp_path, action):
    root = tmp_path / "out"
    context = _context(make_coordinator(root))
    snapshot = await _interrupt(context)
    episode_id, before = snapshot["pending_takes"][0]["episode_id"], tree(root)

    async def send(**overrides):
        raw = {
            "request_id": "r",
            "action": action,
            "payload": {"batch_id": context.batch_id, "episode_id": episode_id},
            "operator_token": "alex",
            "control_token": TOKEN,
        }
        raw.update(overrides)
        return await handle_recording_command(parse_recording_command(raw), context)

    assert (await send(control_token="wrong"))["reason"] == "Enter the current recording control token"
    assert (await send(operator_token=None))["reason"] == "Enter an operator name before using recording controls"
    stale = await send(payload={"batch_id": "another-batch", "episode_id": episode_id})
    assert (stale["outcome"], stale["reason"]) == ("rejected", "no matching batch")
    assert tree(root) == before and len(context.snapshot()["pending_takes"]) == 1
    await context.coordinator.close()


# --- pending takes of earlier sessions -------------------------------------------------------


async def _restart(root, policy=CaptureQcPolicy(), **kwargs) -> RecordingContext:
    """A new coordinator and context over the same output, as after a backend restart; reads what was left."""
    context = _context(make_coordinator(root, policy, **kwargs))
    await context.coordinator.refresh_pending()
    return context


async def _leave_like_a_killed_backend(context: RecordingContext) -> str:
    """Start a take and leave it as a killed process would: files half-written, its manifest still WRITING with
    no note, and the session's lock gone with the process. Returns the episode id."""
    started = await _send(context, "start_episode")
    offer(context.coordinator, take_frames(seconds=1.0))
    coordinator = context.coordinator
    await coordinator._current_ingress.stop()  # what was offered reaches the disk, as it would have by then
    service = coordinator._service
    take = service._take
    take.worker.cancel()
    await service._call(take, take.store.abort)
    service._lock.release()
    return started["snapshot"]["current_episode_id"]


async def test_a_take_left_writing_by_a_killed_recorder_is_listed_after_a_restart_and_discarded_from_the_page(
    tmp_path,
):
    root = tmp_path / "out"
    first = _context(make_coordinator(root))
    kept = await _take(first)
    episode_id = await _leave_like_a_killed_backend(first)
    session = _session_of(kept)
    (root / "notes.txt").write_text("operator notes")

    context = await _restart(root)
    snapshot = context.snapshot()
    (pending,) = snapshot["pending_takes"]
    assert pending == {
        "episode_id": episode_id,
        "session_id": session,
        "index": 1,
        "phase": "WRITING",
        "recoverable": False,
        "recoverable_known": True,
        "discardable": True,
        "needs_restart": False,
        "blocks_new_batch": False,
        "current": False,
        "reason": "The recorder stopped while this take was being written.",
        "recover_note": "This take was cut off while it was being written, so it is incomplete. "
        "It can only be discarded.",
        "task": "pour water",
        "operator": "alex",
        "duration_ms": 0,
    }
    # A take of an earlier session blocks nothing: Record is ready, in a session of its own.
    assert snapshot["episode_phase"] == "IDLE" and snapshot["ready_to_record"] is True
    assert snapshot["last_result"] is None

    refused = await _send(context, "recover_pending", episode_id=episode_id)
    assert (refused["outcome"], refused["reason"]) == (
        "rejected",
        "This take was cut off while it was being written and cannot be recovered; discard it.",
    )
    before = tree(root)
    pending_files = {path for path in before if path.startswith(f"{session}/episode_1.pending/")}
    assert pending_files
    reply = await _send(context, "discard_pending", episode_id=episode_id)
    assert reply["outcome"] == "ok"
    after = reply["snapshot"]
    assert after["pending_takes"] == [] and after["last_result"]["outcome"] == "discarded"
    assert after["last_result"]["episode_id"] == episode_id
    assert changed(before, tree(root)) == (pending_files, set(), {f"{session}/.recording/episode_1.json"})
    assert (root / kept["last_result"]["location"]).is_dir()
    # It was not recorded in this batch, so it adds to none of its counts.
    assert [after[n] for n in ("saved_count", "flagged_count", "quarantined_count", "rejected_count")] == [0] * 4
    assert read_manifest(root / session / ".recording" / "episode_1.json").storage_phase == "DISCARDED"
    await context.coordinator.close()


async def test_a_sealed_take_of_an_earlier_session_is_recovered_and_judged_after_a_restart(tmp_path, monkeypatch):
    root = tmp_path / "out"
    first = _context(make_coordinator(root))
    real_check = service_module.check_capture_quality
    monkeypatch.setattr(service_module, "check_capture_quality", lambda *_: (_ for _ in ()).throw(OSError("busy")))
    left = await _take(first, take_frames(frozen_head=True))
    episode_id, session = left["pending_takes"][0]["episode_id"], _session_of(left)
    await first.coordinator.close()
    monkeypatch.setattr(service_module, "check_capture_quality", real_check)

    context = await _restart(root)
    (pending,) = context.snapshot()["pending_takes"]
    assert (pending["phase"], pending["recoverable"], pending["current"]) == ("SEALED", True, False)
    assert pending["reason"] == "Finishing the take failed part-way; see the backend log."
    assert pending["recover_note"] == "Recover runs the checks on this take and finishes it."
    reply = await _send(context, "recover_pending", episode_id=episode_id)
    assert reply["outcome"] == "ok"
    after = reply["snapshot"]
    assert after["last_result"]["outcome"] == "quarantined" and after["last_result"]["reasons"] == [HEAD_FROZEN]
    assert after["last_result"]["location"] == f"_quarantine/{session}/episode_0"
    assert (root / "_quarantine" / session / "episode_0").is_dir() and after["pending_takes"] == []
    assert after["quarantined_count"] == 0 and after["episode_phase"] == "IDLE"
    assert read_manifest(root / session / ".recording" / "episode_0.json").storage_phase == "QUARANTINED"
    await context.coordinator.close()


async def test_a_healthy_sealed_take_of_an_earlier_session_is_recovered_as_kept_and_sent_to_the_aligner(
    tmp_path, monkeypatch
):
    root = tmp_path / "out"
    first = _context(make_coordinator(root))
    real_check = service_module.check_capture_quality
    monkeypatch.setattr(service_module, "check_capture_quality", lambda *_: (_ for _ in ()).throw(OSError("busy")))
    left = await _take(first)
    await first.coordinator.close()
    monkeypatch.setattr(service_module, "check_capture_quality", real_check)
    context = await _restart(root)
    kept = []
    context.coordinator.on_episode_kept = kept.append
    reply = await _send(context, "recover_pending", episode_id=left["pending_takes"][0]["episode_id"])
    assert reply["snapshot"]["last_result"]["outcome"] == "kept" and reply["snapshot"]["saved_count"] == 0
    # It is not a take of the open batch, and the result says so for the page's headline.
    assert reply["snapshot"]["last_result"]["earlier_session"] is True
    assert [result.episode_id for result in kept] == [left["pending_takes"][0]["episode_id"]]
    await context.coordinator.close()


async def test_a_session_whose_frozen_declarations_no_longer_match_is_refused_with_its_reason_and_left_untouched(
    tmp_path,
):
    root = tmp_path / "out"
    first = _context(make_coordinator(root))
    left = await _interrupt(first)
    episode_id = left["pending_takes"][0]["episode_id"]
    await first.coordinator.close()

    recording = config_factory(root)

    def changed_declarations():
        config = recording()
        pico, manus = config.numeric_sources
        return dataclasses.replace(config, numeric_sources=(dataclasses.replace(pico, frame_type="Other"), manus))

    coordinator = RecordingSessionCoordinator(
        changed_declarations, queue_capacity=8192, readiness_check=ALWAYS_READY, watch_seconds=0.0
    )
    context = _context(coordinator)
    await coordinator.refresh_pending()
    assert [take["episode_id"] for take in context.snapshot()["pending_takes"]] == [episode_id]
    before = tree(root)
    for action in ("discard_pending", "recover_pending"):
        reply = await _send(context, action, episode_id=episode_id)
        assert (reply["outcome"], reply["reason"]) == (
            "rejected",
            "This take's session cannot be reopened under the current settings: its source declarations or "
            "calibration files have changed. The take was left on disk.",
        )
        assert str(root) not in reply["reason"]
    assert tree(root) == before
    assert [take["episode_id"] for take in context.snapshot()["pending_takes"]] == [episode_id]
    await coordinator.close()


async def test_a_session_that_cannot_be_reopened_for_another_cause_is_not_blamed_on_its_declarations(tmp_path):
    root = tmp_path / "out"
    first = _context(make_coordinator(root))
    left = await _interrupt(first)
    episode_id = left["pending_takes"][0]["episode_id"]
    await first.coordinator.close()

    recording, broken = config_factory(root), []

    def settings():
        config = recording()
        return dataclasses.replace(config, queue_capacity=0) if broken else config

    coordinator = RecordingSessionCoordinator(
        settings, queue_capacity=8192, readiness_check=ALWAYS_READY, watch_seconds=0.0
    )
    context = _context(coordinator)
    await coordinator.refresh_pending()
    assert [take["episode_id"] for take in context.snapshot()["pending_takes"]] == [episode_id]
    # Settings the recorder refuses as a whole: nothing about this session changed.
    broken.append(True)
    before = tree(root)
    reply = await _send(context, "discard_pending", episode_id=episode_id)
    assert (reply["outcome"], reply["reason"]) == (
        "rejected",
        "This take's session cannot be reopened while the station's recording settings are not valid; see the "
        "backend log. The take was left on disk.",
    )
    assert tree(root) == before
    broken.clear()
    # The session's folder taken away by hand after it was listed.
    session = root / episode_id.split("/")[0]
    session.rename(root.parent / "moved-away")
    reply = await _send(context, "discard_pending", episode_id=episode_id)
    assert (reply["outcome"], reply["reason"]) == (
        "rejected",
        "This take's session is no longer in the recordings folder. Nothing was changed.",
    )

    # The same when the folder goes between the coordinator's look and the recorder's own.
    async def gone(_episode_id):
        raise SessionNotFoundError("no session 'x' under /somewhere")

    coordinator.discard_pending = gone
    again = await _send(context, "discard_pending", episode_id=episode_id)
    assert (again["outcome"], again["reason"]) == (reply["outcome"], reply["reason"])
    await coordinator.close()


async def test_a_new_batch_past_an_interrupted_take_keeps_it_listed_as_an_earlier_sessions(tmp_path):
    root = tmp_path / "out"
    context = _context(make_coordinator(root))
    interrupted = await _interrupt(context)
    episode_id = interrupted["pending_takes"][0]["episode_id"]
    reply = await _send(context, "new_batch")
    snapshot = reply["snapshot"]
    assert reply["outcome"] == "ok"
    (pending,) = snapshot["pending_takes"]
    assert (pending["episode_id"], pending["current"], pending["recoverable"]) == (episode_id, False, False)
    assert pending["reason"] == INTERRUPTED
    # The next take opens a session of its own, and the old take is still there to resolve afterwards.
    assert snapshot["episode_phase"] == "IDLE" and snapshot["ready_to_record"] is True
    kept = await _take(context)
    assert kept["last_result"]["outcome"] == "kept" and _session_of(kept) != episode_id.split("/")[0]
    assert [take["episode_id"] for take in kept["pending_takes"]] == [episode_id]
    # It was written a moment ago by this very backend, which held its session until New batch: no time on the
    # disk is compared with the clock, so it is discarded at once.
    discarded = await _send(context, "discard_pending", episode_id=episode_id)
    assert discarded["outcome"] == "ok" and discarded["snapshot"]["pending_takes"] == []
    assert discarded["snapshot"]["saved_count"] == 1
    await context.coordinator.close()


async def test_an_earlier_sessions_take_cannot_be_resolved_while_a_take_is_being_recorded(tmp_path):
    root = tmp_path / "out"
    first = _context(make_coordinator(root))
    left = await _interrupt(first)
    episode_id = left["pending_takes"][0]["episode_id"]
    await first.coordinator.close()
    context = await _restart(root)
    started = await _send(context, "start_episode")
    before = tree(root)
    for action in ("recover_pending", "discard_pending"):
        reply = await _send(context, action, episode_id=episode_id)
        assert (reply["outcome"], reply["reason"]) == (
            "rejected",
            "Finish or discard the take being recorded first.",
        )
    assert {path for path in before if "episode_0.pending" in path} <= set(tree(root))
    await _send(context, "discard_episode", episode_id=started["snapshot"]["current_episode_id"])
    assert (await _send(context, "discard_pending", episode_id=episode_id))["outcome"] == "ok"
    await context.coordinator.close()


async def test_whether_an_earlier_take_can_be_recovered_follows_the_cameras_accepted_by_now(tmp_path, monkeypatch):
    root = tmp_path / "out"
    first = _context(make_coordinator(root))
    monkeypatch.setattr(service_module, "check_capture_quality", lambda *_: (_ for _ in ()).throw(OSError("busy")))
    left = await _take(first)
    await first.coordinator.close()
    monkeypatch.undo()

    accepted = {"cameras": ()}
    coordinator = RecordingSessionCoordinator(
        lambda: config_factory(root, cameras=accepted["cameras"])(),
        queue_capacity=8192,
        readiness_check=ALWAYS_READY,
        watch_seconds=0.0,
    )
    context = _context(coordinator)
    await coordinator.refresh_pending()
    (pending,) = context.snapshot()["pending_takes"]
    # No camera is accepted yet, so there is nothing to compare the take's settings with: nothing is said
    # about whether it can be recovered, and nothing tells the operator to discard it.
    assert (pending["recoverable"], pending["recoverable_known"], pending["discardable"]) == (False, False, True)
    assert pending["recover_note"] == "Whether this take can be finished is known once the cameras are connected."
    revision = context.snapshot()["revision"]
    accepted["cameras"] = (CAMERA,)
    await coordinator.refresh_pending()
    snapshot = context.snapshot()
    assert snapshot["pending_takes"][0]["recoverable"] is True and snapshot["revision"] > revision
    assert snapshot["pending_takes"][0]["recoverable_known"] is True
    assert snapshot["pending_takes"][0]["episode_id"] == left["pending_takes"][0]["episode_id"]
    await coordinator.close()


async def test_after_its_first_read_the_periodic_read_opens_only_the_sessions_that_still_hold_a_take(
    tmp_path, monkeypatch
):
    root = tmp_path / "out"
    for _ in range(3):  # sessions with nothing left to resolve
        finished = _context(make_coordinator(root))
        await _take(finished)
        await finished.coordinator.close()
    first = _context(make_coordinator(root))
    left = await _interrupt(first)
    await first.coordinator.close()
    opened = []
    real_scan = output_scan.scan_session
    monkeypatch.setattr(output_scan, "scan_session", lambda path: opened.append(path.name) or real_scan(path))
    coordinator = make_coordinator(root)
    await coordinator.refresh_pending()
    assert len(opened) == 4 and len(coordinator.pending_takes()) == 1
    opened.clear()
    for _ in range(3):
        await coordinator.refresh_pending()
    # Three more reads opened one session each: the one that holds the take, never the three that hold none.
    assert opened == [left["pending_takes"][0]["session_id"]] * 3
    assert len(coordinator.pending_takes()) == 1
    await coordinator.close()


async def test_the_open_sessions_own_takes_are_not_listed_twice(tmp_path):
    context = _context(make_coordinator(tmp_path / "out"))
    await _interrupt(context)
    await context.coordinator.refresh_pending()
    (pending,) = context.snapshot()["pending_takes"]
    assert pending["current"] is True
    await context.coordinator.close()


async def test_a_configuration_that_cannot_be_built_keeps_the_last_list(tmp_path):
    root = tmp_path / "out"
    first = _context(make_coordinator(root))
    left = await _interrupt(first)
    await first.coordinator.close()
    failing = {"now": False}

    def factory():
        if failing["now"]:
            raise RuntimeError("no configuration yet")
        return config_factory(root)()

    coordinator = RecordingSessionCoordinator(
        factory, queue_capacity=8192, readiness_check=ALWAYS_READY, watch_seconds=0.0
    )
    await coordinator.refresh_pending()
    listed = coordinator.pending_takes()
    assert [take.episode.episode_id for take in listed] == [left["pending_takes"][0]["episode_id"]]
    failing["now"] = True
    await coordinator.refresh_pending()
    assert coordinator.pending_takes() == listed
    await coordinator.close()


async def test_an_output_with_nothing_recorded_lists_nothing(tmp_path):
    coordinator = make_coordinator(tmp_path / "never_created")
    await coordinator.refresh_pending()
    assert coordinator.pending_takes() == () and coordinator.open_session_id() is None
    await coordinator.close()
