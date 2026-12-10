# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What the page is told about the takes that wait for the operator, and what its two commands may do to them.

The recording output is shared and can hold anything: another recorder's live take, a take that only needs the
station set up as before, a folder the backend may not read, a quarantine folder that cannot be used, a session
directory copied by hand. Every scenario is run through the command handler the WebSocket uses, against the real
coordinator and the real recording service, with takes built in the test (see qc_takes.py). Where a command could
delete, the whole output is compared file by file before and after.
"""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import os
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import recording_service.output_scan as output_scan
import recording_service.recording_service as service_module
from egocap.recording import episode_layout, route
from egocap.recording.capture_qc_policy import resolve_policy
from egocap.recording.episode_layout import read_manifest
from egocap.recording.episode_store import EpisodeStore
from egocap_web import recording_adapter
from egocap_web.recording_command import RecordingContext, handle_recording_command, parse_recording_command
from tests.backend.qc_takes import (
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
OTHER_CAMERA = SimpleNamespace(name="wrist_camera", width=64, height=48, fps=30.0)
NEEDS_SAME_SETUP = (
    "This take can be finished once the station is set up as when it was recorded: the same cameras and settings."
)
NOT_KNOWN_YET = "Whether this take can be finished is known once the cameras are connected."
OPEN_ELSEWHERE = "That take's session is open in another recorder."
#: How far apart the coordinator's two looks at a beat are in the tests about another recorder, and how often a
#: recorder beats there: the production values are 2.5 s and 1 s.
WATCH, BEAT = 0.25, 0.02
MISPLACED = (
    "This take's record was written for another session: its folder was copied or renamed by hand. "
    "Nothing was changed."
)
HEAD_FROZEN = (
    "The headset did not move for 2.0 s (limit 1 s). "
    "Check that the headset and both controllers are on, charged and in view."
)


def _no_hand_tracked(tracking, sensors=False):
    """The adapter's glove row when neither wrist is tracked: no row, and the reason for each side."""
    return None, (recording_adapter.SKIP_WRIST_INVALID, recording_adapter.SKIP_WRIST_INVALID)


def _context(coordinator) -> RecordingContext:
    coordinator.set_task("pour water")
    return RecordingContext(coordinator=coordinator, control_token=TOKEN)


async def _send(context: RecordingContext, action: str, **payload) -> dict:
    """One command through the handler the WebSocket uses; returns the whole reply."""
    command = parse_recording_command(
        {
            "request_id": "r",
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
    offer(context.coordinator, take_frames() if frames is None else frames)
    stopped = await _send(context, "stop_episode", episode_id=started["snapshot"]["current_episode_id"])
    assert stopped["outcome"] == "ok", stopped["reason"]
    return stopped["snapshot"]


async def _restart(root: Path, **kwargs) -> RecordingContext:
    """A new backend over the same output; it reads what was left."""
    context = _context(make_coordinator(root, **kwargs))
    await context.coordinator.refresh_pending()
    return context


async def _lose_capture(context: RecordingContext) -> None:
    """Lose a capture source during the take being recorded, and wait until the take is retained."""
    context.coordinator.on_capture_lost("capture is not running")
    for _ in range(1000):
        if context.coordinator.pending_takes() and context.coordinator.snapshot().active_operation is None:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the take was not retained")


def _rows(snapshot: dict) -> dict[str, dict]:
    return {row["episode_id"]: row for row in snapshot["pending_takes"]}


def _no_path_or_state_name(reply: dict, root: Path) -> None:
    """No sentence sent to the page names a directory above the recording output, a recorder state or an error."""
    result = reply["snapshot"]["last_result"] or {}
    sentences = [reply["reason"] or ""]
    sentences += [*result.get("reasons", []), *result.get("warnings", []), *result.get("issues", [])]
    sentences += [row[key] for row in reply["snapshot"]["pending_takes"] for key in ("reason", "recover_note")]
    said = json.dumps(sentences)
    assert str(root) not in said and str(root.parent) not in said
    assert "RECOVERY_REQUIRED" not in said and "Errno" not in said and "Error" not in said
    # Nothing else in the reply holds a directory above the recording output either.
    assert str(root) not in json.dumps(reply)


# --- another recorder's live take ------------------------------------------------------------


async def test_a_take_another_recorder_is_writing_is_not_offered_and_cannot_be_discarded(tmp_path):
    root = tmp_path / "out"
    theirs, ours = _context(make_coordinator(root)), _context(make_coordinator(root))
    started = await _send(theirs, "start_episode")
    live = started["snapshot"]["current_episode_id"]
    offer(theirs.coordinator, take_frames(seconds=1.0))
    await ours.coordinator.refresh_pending()
    # Its record says WRITING, which is also what an interrupted take looks like. It is not listed.
    assert ours.snapshot()["pending_takes"] == []
    before = tree(root)
    for action in ("discard_pending", "recover_pending"):
        reply = await _send(ours, action, episode_id=live)
        assert (reply["outcome"], reply["reason"]) == ("rejected", "That take is no longer pending.")
    assert tree(root) == before
    stopped = await _send(theirs, "stop_episode", episode_id=live)
    assert stopped["snapshot"]["last_result"]["outcome"] == "kept"
    await theirs.coordinator.close()
    await ours.coordinator.close()


@pytest.fixture
def another_machine(monkeypatch):
    """A second recorder on a shared disk where no lock reaches from one machine to the other, beating fast."""
    monkeypatch.setattr(episode_layout, "BEAT_SECONDS", BEAT)
    monkeypatch.setattr(episode_layout.fcntl, "flock", lambda *_: None)


async def _two_looks(context: RecordingContext) -> None:
    """What the backend's periodic read does over a few seconds: two looks, a watch time apart."""
    await context.coordinator.refresh_pending()
    await asyncio.sleep(WATCH + 2 * BEAT)
    await context.coordinator.refresh_pending()


async def test_where_no_lock_reaches_a_take_being_recorded_elsewhere_is_never_listed_or_discarded(
    tmp_path, another_machine
):
    """Both backends carry the same station name, and the lock of one is not seen by the other."""
    root = tmp_path / "out"
    theirs = _context(make_coordinator(root))
    ours = _context(make_coordinator(root, watch_seconds=WATCH))
    started = await _send(theirs, "start_episode")
    live = started["snapshot"]["current_episode_id"]
    offer(theirs.coordinator, take_frames(seconds=1.0))
    before = tree(root)
    for _ in range(3):
        await _two_looks(ours)
        # Its record says WRITING, like a take a dead recorder left; its beat says its recorder is there.
        assert ours.snapshot()["pending_takes"] == []
        reply = await _send(ours, "discard_pending", episode_id=live)
        assert (reply["outcome"], reply["reason"]) == ("rejected", "That take is no longer pending.")
    assert {path: digest for path, digest in tree(root).items() if "session.lock" not in path} == before
    # The other recorder never noticed, and its take is whole.
    stopped = await _send(theirs, "stop_episode", episode_id=live)
    assert stopped["snapshot"]["last_result"]["outcome"] == "kept"
    assert (root / stopped["snapshot"]["last_result"]["location"] / f"{CAMERA.name}.mp4").is_file()
    await theirs.coordinator.close()
    await ours.coordinator.close()


async def test_where_no_lock_reaches_a_take_whose_checks_are_running_elsewhere_is_never_listed_or_discarded(
    tmp_path, another_machine, monkeypatch
):
    """The take sits sealed and nothing is written to it for as long as its checks run."""
    root = tmp_path / "out"
    theirs = _context(make_coordinator(root))
    ours = _context(make_coordinator(root, watch_seconds=WATCH))
    checking, finish = threading.Event(), threading.Event()
    real_check = service_module.check_capture_quality

    def slow_check(*args):
        checking.set()
        finish.wait(20.0)
        return real_check(*args)

    monkeypatch.setattr(service_module, "check_capture_quality", slow_check)
    started = await _send(theirs, "start_episode")
    live = started["snapshot"]["current_episode_id"]
    offer(theirs.coordinator, take_frames())
    stopping = asyncio.ensure_future(_send(theirs, "stop_episode", episode_id=live))
    while not checking.is_set():
        await asyncio.sleep(0.01)
    session, index = live.split("/")
    assert read_manifest(root / session / ".recording" / f"{index}.json").storage_phase == "SEALED"
    for _ in range(3):
        await _two_looks(ours)
        assert ours.snapshot()["pending_takes"] == []
        for action in ("discard_pending", "recover_pending"):
            reply = await _send(ours, action, episode_id=live)
            assert (reply["outcome"], reply["reason"]) == ("rejected", "That take is no longer pending.")
    assert (root / session / f"{index}.pending").is_dir()
    finish.set()
    stopped = await stopping
    assert stopped["snapshot"]["last_result"]["outcome"] == "kept" and (root / live).is_dir()
    await theirs.coordinator.close()
    await ours.coordinator.close()


async def test_a_listed_take_whose_session_another_recorder_has_since_opened_is_not_acted_on(
    tmp_path, another_machine
):
    """Listed while nobody held its session; then another machine opens that session to resolve it itself."""
    root = tmp_path / "out"
    episode_id = await _a_take_left_interrupted(root)
    session = episode_id.split("/")[0]
    ours = _context(make_coordinator(root, watch_seconds=WATCH))
    await _two_looks(ours)
    assert list(_rows(ours.snapshot())) == [episode_id]
    other = service_module.RecordingService(config_factory(root)())
    await other.open_session(session)
    await asyncio.sleep(3 * BEAT)
    before = tree(root)
    for action in ("discard_pending", "recover_pending"):
        reply = await _send(ours, action, episode_id=episode_id)
        assert (reply["outcome"], reply["reason"]) == ("rejected", OPEN_ELSEWHERE)
        _no_path_or_state_name(reply, root)
    assert {path: digest for path, digest in tree(root).items() if "session.lock" not in path} == {
        path: digest for path, digest in before.items() if "session.lock" not in path
    }
    assert (root / session / "episode_0.pending").is_dir()
    # Once that recorder is gone and the session has been at rest for a watch time, the command acts.
    await other.close()
    await _two_looks(ours)
    await asyncio.sleep(WATCH)
    reply = await _send(ours, "discard_pending", episode_id=episode_id)
    assert (reply["outcome"], reply["reason"]) == ("ok", None)
    assert reply["snapshot"]["last_result"]["outcome"] == "discarded"
    await ours.coordinator.close()


async def test_a_command_for_a_take_whose_session_was_just_seen_waits_for_its_own_second_look(tmp_path):
    """The list is read with one look here; the command then looks twice itself before it reopens the session."""
    root = tmp_path / "out"
    episode_id = await _a_take_left_interrupted(root)
    context = _context(make_coordinator(root, watch_seconds=WATCH))
    await context.coordinator.refresh_pending()
    assert context.snapshot()["pending_takes"] == []  # a first look lists nothing
    await asyncio.sleep(WATCH + 0.05)  # the read the coordinator schedules itself after a first look
    assert list(_rows(context.snapshot())) == [episode_id]
    # A session just released by this very backend needs no wait at all.
    started = asyncio.get_running_loop().time()
    reply = await _send(context, "discard_pending", episode_id=episode_id)
    assert (reply["outcome"], reply["reason"]) == ("ok", None)
    assert asyncio.get_running_loop().time() - started < WATCH
    await context.coordinator.close()


async def test_a_take_whose_files_carry_times_in_the_future_is_listed_and_discarded_from_the_page(tmp_path):
    """The clock was set back after the take was recorded, or the file server's clock runs ahead."""
    root = tmp_path / "out"
    episode_id = await _a_take_left_interrupted(root)
    session = root / episode_id.split("/")[0]
    ahead = time.time() + 3600
    for path in (session, *session.rglob("*")):
        os.utime(path, (ahead, ahead))
    context = _context(make_coordinator(root, watch_seconds=WATCH))
    await _two_looks(context)
    assert list(_rows(context.snapshot())) == [episode_id]
    reply = await _send(context, "discard_pending", episode_id=episode_id)
    assert (reply["outcome"], reply["reason"]) == ("ok", None)
    assert reply["snapshot"]["last_result"]["outcome"] == "discarded" and reply["snapshot"]["pending_takes"] == []
    assert not (session / "episode_0.pending").exists()
    await context.coordinator.close()


# --- every name the station has had ---------------------------------------------------------------


@pytest.mark.parametrize("action", ["discard_pending", "new_batch"])
async def test_a_session_just_released_is_noted_in_a_thread_never_on_the_event_loop(tmp_path, monkeypatch, action):
    """The note waits for a read of the whole output in flight: on the loop it would stop the preview and every
    viewer for that long."""
    root = tmp_path / "out"
    episode_id = await _a_take_left_interrupted(root)
    context = await _restart(root)
    if action == "new_batch":
        await _take(context)  # a session of this batch is open, so New batch has one to close
    noted_on: list[int] = []
    note_closed = output_scan.OutputScan.note_closed

    def noting(self, session_path):
        noted_on.append(threading.get_ident())
        note_closed(self, session_path)

    monkeypatch.setattr(output_scan.OutputScan, "note_closed", noting)
    reply = await _send(context, action, **({"episode_id": episode_id} if action == "discard_pending" else {}))
    assert (reply["outcome"], reply["reason"]) == ("ok", None)
    assert len(noted_on) == 1 and noted_on[0] != threading.get_ident()
    await context.coordinator.close()


async def test_a_take_left_before_the_station_was_renamed_is_still_listed_and_discarded(tmp_path):
    root = tmp_path / "out"
    episode_id = await _a_take_left_interrupted(root)  # recorded as "Bench A"
    # The station is "Bench A2" now. With only that name the take would be on no page at all.
    forgetful = _context(make_coordinator(root, station="Bench A2"))
    await forgetful.coordinator.refresh_pending()
    assert forgetful.snapshot()["pending_takes"] == []
    await forgetful.coordinator.close()
    renamed = _context(make_coordinator(root, station="Bench A2", station_names=lambda: {"Bench A2", "Bench A"}))
    await renamed.coordinator.refresh_pending()
    assert list(_rows(renamed.snapshot())) == [episode_id]
    reply = await _send(renamed, "discard_pending", episode_id=episode_id)
    assert (reply["outcome"], reply["reason"]) == ("ok", None)
    await renamed.coordinator.close()


async def test_a_take_left_before_a_rename_made_on_a_day_without_a_timeline_is_still_listed_and_discarded(
    tmp_path,
):
    """The names come from the real uptime log, which never observed the station on the day of the rename."""
    from egocap_web.station_uptime import UPTIME_DIR, UptimeLog

    root = tmp_path / "out"
    episode_id = await _a_take_left_interrupted(root)  # recorded as "Bench A"
    UptimeLog(root / UPTIME_DIR).rename("Bench A", "Bench A2")
    # A backend started afterwards reads the rename from the log's file.
    uptime = UptimeLog(root / UPTIME_DIR)
    assert uptime.all_names("Bench A2") == {"Bench A2", "Bench A"}
    renamed = _context(
        make_coordinator(root, station="Bench A2", station_names=lambda: uptime.all_names("Bench A2"))
    )
    await renamed.coordinator.refresh_pending()
    assert list(_rows(renamed.snapshot())) == [episode_id]
    reply = await _send(renamed, "discard_pending", episode_id=episode_id)
    assert (reply["outcome"], reply["reason"]) == ("ok", None)
    await renamed.coordinator.close()


async def test_a_take_left_before_the_station_had_a_name_is_listed_once_it_has_one(tmp_path):
    root = tmp_path / "out"
    unnamed = _context(make_coordinator(root, station=None))
    await _send(unnamed, "start_episode")
    offer(unnamed.coordinator, take_frames(seconds=1.0))
    await _lose_capture(unnamed)
    episode_id = unnamed.snapshot()["pending_takes"][0]["episode_id"]
    await unnamed.coordinator.close()
    named = await _restart(root, station="Bench A")
    assert list(_rows(named.snapshot())) == [episode_id]
    reply = await _send(named, "discard_pending", episode_id=episode_id)
    assert (reply["outcome"], reply["reason"]) == ("ok", None)
    await named.coordinator.close()


async def test_a_take_another_station_left_in_the_same_output_is_not_this_stations_to_resolve(tmp_path):
    root = tmp_path / "out"
    theirs = _context(make_coordinator(root, station="Bench B"))
    started = await _send(theirs, "start_episode")
    offer(theirs.coordinator, take_frames(seconds=1.0))
    episode_id = started["snapshot"]["current_episode_id"]
    await _lose_capture(theirs)
    await theirs.coordinator.close()
    ours = await _restart(root)
    assert ours.snapshot()["pending_takes"] == []
    reply = await _send(ours, "discard_pending", episode_id=episode_id)
    assert (reply["outcome"], reply["reason"]) == ("rejected", "That take is no longer pending.")
    # Its own station still sees it.
    back = await _restart(root, station="Bench B")
    assert list(_rows(back.snapshot())) == [episode_id]
    await ours.coordinator.close()
    await back.coordinator.close()


# --- a take that passed its checks is never called a take to discard ----------------------------


async def _a_good_take_stopped_between_its_checks_and_its_rename(root: Path, monkeypatch) -> str:
    context = _context(make_coordinator(root))
    with monkeypatch.context() as patched:
        patched.setattr(
            service_module, "write_episode_attributes", lambda *_: (_ for _ in ()).throw(OSError("io error"))
        )
        snapshot = await _take(context)
    (left,) = snapshot["pending_takes"]
    assert (left["phase"], left["recoverable"]) == ("CHECKED", True)
    manifest = read_manifest(root / left["session_id"] / ".recording" / "episode_0.json")
    assert (manifest.finalization, manifest.qc_decision) == ("KEEP", "PASSED")
    await context.coordinator.close()
    return left["episode_id"]


async def test_while_no_camera_is_accepted_nothing_is_said_about_whether_a_good_take_can_be_recovered(
    tmp_path, monkeypatch
):
    root = tmp_path / "out"
    episode_id = await _a_good_take_stopped_between_its_checks_and_its_rename(root, monkeypatch)
    context = await _restart(root, cameras=())  # CaptureServer is not connected yet
    row = _rows(context.snapshot())[episode_id]
    assert (row["recoverable"], row["recoverable_known"], row["discardable"]) == (False, False, True)
    assert row["recover_note"] == NOT_KNOWN_YET
    before = tree(root)
    reply = await _send(context, "recover_pending", episode_id=episode_id)
    assert (reply["outcome"], reply["reason"]) == ("rejected", NOT_KNOWN_YET)
    assert tree(root) == before
    for text in (row["recover_note"], row["reason"], reply["reason"]):
        assert "discard" not in text.lower()
    await context.coordinator.close()


async def test_with_other_cameras_a_good_take_says_what_it_needs_and_with_the_same_ones_it_is_saved(
    tmp_path, monkeypatch
):
    root = tmp_path / "out"
    episode_id = await _a_good_take_stopped_between_its_checks_and_its_rename(root, monkeypatch)
    other_day = await _restart(root, cameras=(OTHER_CAMERA,))
    row = _rows(other_day.snapshot())[episode_id]
    assert (row["recoverable"], row["recoverable_known"]) == (False, True) and row[
        "recover_note"
    ] == NEEDS_SAME_SETUP
    before = tree(root)
    reply = await _send(other_day, "recover_pending", episode_id=episode_id)
    assert (reply["outcome"], reply["reason"]) == ("rejected", NEEDS_SAME_SETUP)
    assert tree(root) == before
    for text in (row["recover_note"], row["reason"], reply["reason"]):
        assert "discard" not in text.lower()
    await other_day.coordinator.close()
    same_setup = await _restart(root)
    row = _rows(same_setup.snapshot())[episode_id]
    assert row["recoverable"] is True and row["recover_note"] == "Recover finishes saving this take."
    reply = await _send(same_setup, "recover_pending", episode_id=episode_id)
    assert reply["outcome"] == "ok" and reply["snapshot"]["last_result"]["outcome"] == "kept"
    assert reply["snapshot"]["pending_takes"] == []
    await same_setup.coordinator.close()


# --- one unreadable entry breaks nothing --------------------------------------------------------


def _unreadable(monkeypatch, name: str) -> None:
    """Make the folder ``name`` of the output one the reader of the output may not look into."""

    def stat(path, *args, **kwargs):
        if name in Path(path).parts:
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return os.stat(path, *args, **kwargs)

    # Only the reader's own view of the file system: everything else in the test still sees the folder.
    monkeypatch.setattr(output_scan, "os", SimpleNamespace(scandir=os.scandir, stat=stat))


async def _a_take_left_interrupted(root: Path) -> str:
    context = _context(make_coordinator(root))
    await _send(context, "start_episode")
    offer(context.coordinator, take_frames(seconds=1.0))
    await _lose_capture(context)
    episode_id = context.snapshot()["pending_takes"][0]["episode_id"]
    await context.coordinator.close()
    return episode_id


async def test_a_folder_the_backend_may_not_read_does_not_hide_the_takes_left_behind(tmp_path, monkeypatch):
    root = tmp_path / "out"
    episode_id = await _a_take_left_interrupted(root)
    closed = root / "lost+found"
    closed.mkdir()
    # A folder with no permission at all, as a data disk has. The superuser can look into it all the same, so
    # the reader's own view of it is closed as well: the test means the same whoever runs it.
    closed.chmod(0o000)
    _unreadable(monkeypatch, "lost+found")
    try:
        context = _context(make_coordinator(root))
        await context.coordinator.refresh_pending()
        assert list(_rows(context.snapshot())) == [episode_id]
        # New batch reads the output too: it rotates the batch and says nothing of any directory.
        batch = context.batch_id
        reply = await _send(context, "new_batch")
        assert (reply["outcome"], reply["reason"]) == ("ok", None) and reply["snapshot"]["batch_id"] != batch
        reply = await _send(context, "discard_pending", episode_id=episode_id)
        assert (reply["outcome"], reply["reason"]) == ("ok", None)
        after = reply["snapshot"]
        assert after["last_result"]["outcome"] == "discarded" and after["pending_takes"] == []
        _no_path_or_state_name(reply, root)
        session, index = episode_id.split("/")
        assert not (root / session / f"{index}.pending").exists()
        await context.coordinator.close()
    finally:
        closed.chmod(0o700)


async def test_when_the_output_cannot_be_read_a_new_batch_still_rotates_and_a_discard_is_still_reported(
    tmp_path, monkeypatch
):
    root = tmp_path / "out"
    episode_id = await _a_take_left_interrupted(root)
    context = await _restart(root)
    assert list(_rows(context.snapshot())) == [episode_id]
    await _take(context)  # a session of this batch is open, so New batch has something to close

    def cannot_read(self, **_kwargs):
        raise PermissionError(errno.EACCES, "Permission denied", str(root / "lost+found" / ".recording"))

    monkeypatch.setattr(service_module.RecordingService, "pending_under_output_root", cannot_read)
    batch = context.batch_id
    reply = await _send(context, "new_batch")
    assert (reply["outcome"], reply["reason"]) == ("ok", None)
    assert reply["snapshot"]["batch_id"] != batch and reply["snapshot"]["saved_count"] == 0
    _no_path_or_state_name(reply, root)
    # The list could not be read again, so it shows what was last read: the take is still there to resolve.
    assert list(_rows(reply["snapshot"])) == [episode_id]
    reply = await _send(context, "discard_pending", episode_id=episode_id)
    assert (reply["outcome"], reply["reason"]) == ("ok", None)
    result = reply["snapshot"]["last_result"]
    assert (result["episode_id"], result["outcome"], result["media_removed"]) == (episode_id, "discarded", True)
    # What the discard did is what the page shows, although the read after it failed too.
    assert reply["snapshot"]["pending_takes"] == []
    _no_path_or_state_name(reply, root)
    session, index = episode_id.split("/")
    assert read_manifest(root / session / ".recording" / f"{index}.json").storage_phase == "DISCARDED"
    assert not (root / session / f"{index}.pending").exists()
    await context.coordinator.close()


async def test_a_read_that_keeps_failing_keeps_the_last_list_and_is_reported_once(tmp_path, monkeypatch, caplog):
    root = tmp_path / "out"
    episode_id = await _a_take_left_interrupted(root)
    context = await _restart(root)
    real_read = service_module.RecordingService.pending_under_output_root

    def cannot_read(self, **_kwargs):
        raise PermissionError(errno.EACCES, "Permission denied")

    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.recording_session"):
        with monkeypatch.context() as patched:
            patched.setattr(service_module.RecordingService, "pending_under_output_root", cannot_read)
            for _ in range(4):  # what the periodic duty does every few seconds
                await context.coordinator.refresh_pending()
                assert list(_rows(context.snapshot())) == [episode_id]
        reported = [r for r in caplog.records if "were not read" in r.getMessage()]
        assert len(reported) == 1
        # Once the output can be read again, a later failure is news again.
        await context.coordinator.refresh_pending()
        monkeypatch.setattr(service_module.RecordingService, "pending_under_output_root", cannot_read)
        await context.coordinator.refresh_pending()
        assert len([r for r in caplog.records if "were not read" in r.getMessage()]) == 2
    monkeypatch.setattr(service_module.RecordingService, "pending_under_output_root", real_read)
    await context.coordinator.close()


async def test_new_batch_and_discard_do_not_wait_for_a_read_of_the_output_that_is_in_flight(tmp_path, monkeypatch):
    root = tmp_path / "out"
    earlier = await _a_take_left_interrupted(root)
    context = await _restart(root)
    # A second interrupted take, in the session this batch has open: New batch leaves it behind.
    await _send(context, "start_episode")
    offer(context.coordinator, take_frames(seconds=1.0))
    context.coordinator.on_capture_lost("capture is not running")
    await _eventually(lambda: len(context.coordinator.pending_takes()) == 2)
    await _eventually(lambda: context.coordinator.snapshot().active_operation is None)
    left = next(row for row in context.snapshot()["pending_takes"] if row["episode_id"] != earlier)["episode_id"]
    reading, release = threading.Event(), threading.Event()
    real_read = service_module.RecordingService.pending_under_output_root

    def slow_read(self, **kwargs):
        reading.set()
        release.wait(30)
        return real_read(self, **kwargs)

    monkeypatch.setattr(service_module.RecordingService, "pending_under_output_root", slow_read)
    in_flight = asyncio.create_task(context.coordinator.refresh_pending())
    assert await asyncio.to_thread(reading.wait, 5)
    try:
        batch = context.batch_id
        reply = await asyncio.wait_for(_send(context, "new_batch"), 5)
        assert (reply["outcome"], reply["reason"]) == ("ok", None) and reply["snapshot"]["batch_id"] != batch
        # The take the closed session left stays on the list, as it was last known, until the read comes back.
        assert set(_rows(reply["snapshot"])) == {earlier, left}
        reply = await asyncio.wait_for(_send(context, "discard_pending", episode_id=earlier), 5)
        assert (reply["outcome"], reply["reason"]) == ("ok", None)
        assert set(_rows(reply["snapshot"])) == {left}
    finally:
        release.set()
    await in_flight
    await _eventually(lambda: not context.coordinator._asked_reads)
    assert set(_rows(context.snapshot())) == {left}
    await context.coordinator.close()


# --- the recorder's own beat: a session that would look closed to another machine ----------------

BEAT_STOPPED = (
    "The recorder has not been able to write to the recordings folder for a few seconds. "
    "Check the recordings disk; if this stays, finish any take in progress and restart the backend."
)
BEAT_STOPPED_DURING_THE_TAKE = (
    "The recorder could not write to the recordings folder for a few seconds during this take. If another "
    "PC shares that folder, check there that the take was not treated as left behind."
)


@pytest.fixture
def short_watch(monkeypatch):
    """A beat every 20 ms, and a recorder that counts its beat as missing after 300 ms without one."""
    monkeypatch.setattr(episode_layout, "BEAT_SECONDS", 0.02)
    monkeypatch.setattr(episode_layout, "BEAT_WATCH_SECONDS", 0.3)


async def _eventually(condition, seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "the condition never came true"
        await asyncio.sleep(0.005)


async def test_record_is_refused_in_a_sentence_while_the_recorders_beat_is_missing_and_works_again_after(
    tmp_path, monkeypatch, short_watch
):
    root = tmp_path / "out"
    context = _context(make_coordinator(root))
    await _take(context)  # the session is open from here on, idle between takes
    assert context.snapshot()["ready_to_record"] is True
    real_beat, broken = episode_layout.SessionLock.beat, threading.Event()

    def beat(lock):
        if broken.is_set():
            raise RuntimeError("nothing a beat expects")  # not an operating-system error
        real_beat(lock)

    monkeypatch.setattr(episode_layout.SessionLock, "beat", beat)
    broken.set()
    # No command is sent: the page is told by the snapshot it is pushed when readiness changes.
    await _eventually(lambda: context.snapshot()["ready_to_record"] is False)
    snapshot = context.snapshot()
    assert snapshot["not_ready_reason"] == BEAT_STOPPED and snapshot["episode_phase"] == "IDLE"
    reply = await _send(context, "start_episode")
    assert (reply["outcome"], reply["reason"]) == ("rejected", BEAT_STOPPED)
    _no_path_or_state_name(reply, root)
    # The thread that beats did not end with the failure: the beat comes back, and so does Record.
    broken.clear()
    await _eventually(lambda: context.snapshot()["ready_to_record"] is True)
    after = context.snapshot()
    assert after["not_ready_reason"] is None and after["revision"] > snapshot["revision"]
    assert (await _take(context))["last_result"]["outcome"] == "kept"
    await context.coordinator.close()


async def test_a_take_during_which_the_beat_hung_is_not_interrupted_and_says_what_happened(
    tmp_path, monkeypatch, short_watch
):
    """A stalled disk: one beat's write does not return for a while. The take goes on and is kept."""
    root = tmp_path / "out"
    context = _context(make_coordinator(root))
    assert (await _take(context))["last_result"]["issues"] == []
    real_utime, hanging, let_go = os.utime, threading.Event(), threading.Event()

    def utime(target, *args, **kwargs):
        if not let_go.is_set():
            hanging.set()
            let_go.wait(5.0)
        return real_utime(target, *args, **kwargs)

    started = await _send(context, "start_episode")
    assert started["outcome"] == "ok"
    monkeypatch.setattr(episode_layout.os, "utime", utime)
    await _eventually(hanging.is_set)
    offer(context.coordinator, take_frames())
    await _eventually(lambda: context.snapshot()["not_ready_reason"] == BEAT_STOPPED)
    # The take is still being recorded: a missing beat interrupts nothing.
    assert context.snapshot()["episode_phase"] == "RECORDING"
    let_go.set()
    stopped = await _send(context, "stop_episode", episode_id=started["snapshot"]["current_episode_id"])
    result = stopped["snapshot"]["last_result"]
    assert (stopped["outcome"], result["outcome"]) == ("ok", "kept")
    assert result["issues"] == [BEAT_STOPPED_DURING_THE_TAKE]
    _no_path_or_state_name(stopped, root)
    # With the beat back, the next take has nothing to say about it.
    await _eventually(lambda: context.snapshot()["ready_to_record"] is True)
    assert (await _take(context))["last_result"]["issues"] == []
    await context.coordinator.close()


# --- the one fact the operator can act on: what the recordings disk refused ----------------------

FULL = "The recordings disk is full. Free space, then record again."


def _full(root: Path) -> OSError:
    return OSError(
        errno.ENOSPC, "No space left on device", str(root / "session" / ".recording" / "episode_1.json")
    )


async def test_a_full_disk_is_named_when_record_is_pressed(tmp_path, monkeypatch):
    root = tmp_path / "out"
    context = _context(make_coordinator(root))
    await _take(context)
    with monkeypatch.context() as patched:
        patched.setattr(service_module, "write_manifest", lambda *a, **k: (_ for _ in ()).throw(_full(root)))
        reply = await _send(context, "start_episode")
    assert (reply["outcome"], reply["reason"]) == ("rejected", FULL)
    _no_path_or_state_name(reply, root)
    # Nothing was left half started: with room on the disk again, Record works.
    assert (await _take(context))["last_result"]["outcome"] == "kept"
    await context.coordinator.close()


async def test_a_disk_that_fills_during_a_take_is_named_in_the_result_and_on_the_takes_row(tmp_path, monkeypatch):
    root = tmp_path / "out"
    context = _context(make_coordinator(root))
    with monkeypatch.context() as patched:
        patched.setattr(EpisodeStore, "append_video", lambda self, *a, **k: (_ for _ in ()).throw(_full(root)))
        snapshot = await _take(context)
    result = snapshot["last_result"]
    assert result["outcome"] == "interrupted"
    assert result["reasons"][:2] == ["Writing the take to disk failed; see the backend log.", FULL]
    (row,) = snapshot["pending_takes"]
    assert row["reason"] == FULL
    assert str(root) not in json.dumps(snapshot) and "Errno" not in json.dumps(snapshot)
    while context.coordinator.snapshot().active_operation is not None:  # the failed take is still being settled
        await asyncio.sleep(0.01)
    reply = await _send(context, "discard_pending", episode_id=row["episode_id"])
    assert (reply["outcome"], reply["reason"]) == ("ok", None) and reply["snapshot"]["pending_takes"] == []
    await context.coordinator.close()


async def test_a_disk_that_is_full_when_a_take_is_finished_is_named_and_recover_saves_the_take(
    tmp_path, monkeypatch
):
    root = tmp_path / "out"
    context = _context(make_coordinator(root))
    with monkeypatch.context() as patched:
        patched.setattr(service_module, "finalize_episode_dir", lambda *a, **k: (_ for _ in ()).throw(_full(root)))
        snapshot = await _take(context)
    result = snapshot["last_result"]
    assert result["outcome"] == "interrupted"
    assert result["reasons"] == ["Finishing the take failed part-way; see the backend log.", FULL]
    (row,) = snapshot["pending_takes"]
    assert (row["reason"], row["recoverable"]) == (FULL, True)
    reply = await _send(context, "recover_pending", episode_id=row["episode_id"])
    assert reply["outcome"] == "ok" and reply["snapshot"]["last_result"]["outcome"] == "kept"
    await context.coordinator.close()


async def test_a_take_already_saved_whose_last_record_failed_is_never_told_to_be_discarded_again(
    tmp_path, monkeypatch
):
    """The take is in its final place; only its last checkpoint is missing. Discard cannot remove it, ever."""
    root = tmp_path / "out"
    context = _context(make_coordinator(root))
    real_write = service_module.write_manifest

    def fail_the_last_checkpoint(session_path, manifest):
        if manifest.storage_phase == "FINALIZED":
            raise OSError(errno.EIO, "Input/output error")
        real_write(session_path, manifest)

    with monkeypatch.context() as patched:
        patched.setattr(service_module, "write_manifest", fail_the_last_checkpoint)
        snapshot = await _take(context)
    (row,) = snapshot["pending_takes"]
    assert (row["phase"], row["recoverable"], row["recover_note"]) == (
        "CHECKED",
        True,
        "Recover finishes saving this take.",
    )
    before = tree(root)
    reply = await _send(context, "discard_pending", episode_id=row["episode_id"])
    assert (reply["outcome"], reply["reason"]) == ("ok", None)
    result = reply["snapshot"]["last_result"]
    assert result["outcome"] == "interrupted"
    assert result["reasons"][-1] == (
        "This take is already saved; only its last record is missing. Use Recover to finish it."
    )
    assert "discard it again" not in json.dumps(reply)
    removed, added, _modified = changed(before, tree(root))
    assert removed == set() and added == set()
    reply = await _send(context, "recover_pending", episode_id=row["episode_id"])
    assert reply["outcome"] == "ok" and reply["snapshot"]["last_result"]["outcome"] == "kept"
    await context.coordinator.close()


async def test_a_full_disk_found_by_a_sync_that_names_no_file_is_still_named_when_record_is_pressed(
    tmp_path, monkeypatch
):
    """As the system reports it: the sync of the take's first record fails, and the error names no file."""
    root = tmp_path / "out"
    context = _context(make_coordinator(root))
    await _take(context)

    def no_room(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patched:
        patched.setattr(episode_layout.os, "fsync", no_room)
        reply = await _send(context, "start_episode")
    assert (reply["outcome"], reply["reason"]) == ("rejected", FULL)
    _no_path_or_state_name(reply, root)
    assert (await _take(context))["last_result"]["outcome"] == "kept"
    await context.coordinator.close()


GENERAL = "The recording command failed; see the backend log."


async def test_a_calibration_file_that_cannot_be_read_is_not_put_on_the_recordings_folder(tmp_path, monkeypatch):
    """A real permission failure, in the calibration folder: the recordings folder is fine."""
    root, calibration = tmp_path / "out", tmp_path / "calibration"
    calibration.mkdir()
    unreadable = calibration / "head_camera_intrinsics.json"
    unreadable.write_text("{}")
    unreadable.chmod(0)
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(calibration))
    context = _context(make_coordinator(root))
    try:
        reply = await _send(context, "start_episode")
    finally:
        unreadable.chmod(0o600)
    assert (reply["outcome"], reply["reason"]) == ("rejected", GENERAL)
    assert os.access(root, os.W_OK)  # the folder the old sentence sent the operator to
    _no_path_or_state_name(reply, root)
    assert str(calibration) not in json.dumps(reply)
    await context.coordinator.close()


async def test_an_encoder_program_that_cannot_be_run_is_not_put_on_the_recordings_folder(tmp_path, monkeypatch):
    """A real permission failure, on the encoder program: a file of its name without the execute bit."""
    from egocap.recording.capture_qc_policy import CaptureQcPolicy
    from egocap_web import app as app_module
    from egocap_web.recording_session import RecordingSessionCoordinator

    root, programs = tmp_path / "out", tmp_path / "bin"
    programs.mkdir()
    (programs / "ffmpeg").write_text("#!/bin/sh\nexit 0\n")
    (programs / "ffmpeg").chmod(0o644)
    monkeypatch.setenv("PATH", str(programs))
    monitor = SimpleNamespace(camera_descriptors=(CAMERA,), native=SimpleNamespace(started=None))
    factory = app_module._recording_config_factory(
        monitor, "Bench A", root, video_encoder="ffmpeg_h264", qc_policy=CaptureQcPolicy()
    )
    coordinator = RecordingSessionCoordinator(
        factory, queue_capacity=8192, readiness_check=lambda: (True, None), watch_seconds=0.0
    )
    context = _context(coordinator)
    reply = await _send(context, "start_episode")
    assert (reply["outcome"], reply["reason"]) == ("rejected", GENERAL)
    # The take that failed to start waits to be discarded, and its row does not name the recordings folder.
    (row,) = reply["snapshot"]["pending_takes"]
    assert row["reason"] == "The take failed to start; see the backend log."
    _no_path_or_state_name(reply, root)
    assert str(programs) not in json.dumps(reply)
    discarded = await _send(context, "discard_pending", episode_id=row["episode_id"])
    assert discarded["outcome"] == "ok" and discarded["snapshot"]["pending_takes"] == []
    await context.coordinator.close()


# --- a quarantine folder that cannot be used ----------------------------------------------------


async def test_record_is_refused_in_a_sentence_about_the_folder_while_the_quarantine_folder_is_a_link(tmp_path):
    root, elsewhere = tmp_path / "out", tmp_path / "another_disk"
    root.mkdir()
    elsewhere.mkdir()
    (root / "_quarantine").symlink_to(elsewhere, target_is_directory=True)
    context = _context(make_coordinator(root))
    reply = await _send(context, "start_episode")
    assert (reply["outcome"], reply["reason"]) == (
        "rejected",
        "The quarantine folder in the recording output is a link, so a take marked bad could not be set aside. "
        "Make it a plain folder on the recordings disk.",
    )
    _no_path_or_state_name(reply, root)
    assert [p.name for p in root.iterdir()] == ["_quarantine"] and list(elsewhere.iterdir()) == []
    # Refused before anything was recorded, and Record works as soon as the folder is a folder.
    (root / "_quarantine").unlink()
    snapshot = await _take(context, take_frames(frozen_head=True))
    assert snapshot["last_result"]["outcome"] == "quarantined"
    await context.coordinator.close()


async def test_a_take_whose_quarantine_folder_went_bad_is_never_left_where_neither_command_works(tmp_path):
    root, elsewhere = tmp_path / "out", tmp_path / "another_disk"
    elsewhere.mkdir()
    context = _context(make_coordinator(root))
    kept = await _take(context)
    session = kept["last_result"]["episode_id"].split("/")[0]
    started = await _send(context, "start_episode")
    offer(context.coordinator, take_frames(frozen_head=True))
    (root / "_quarantine").symlink_to(elsewhere, target_is_directory=True)  # replaced while the take records
    stopped = await _send(context, "stop_episode", episode_id=started["snapshot"]["current_episode_id"])
    snapshot = stopped["snapshot"]
    assert snapshot["last_result"]["outcome"] == "interrupted"
    (row,) = snapshot["pending_takes"]
    assert (row["phase"], row["current"]) == ("CHECKED", True)
    before = tree(root)
    reply = await _send(context, "recover_pending", episode_id=row["episode_id"])
    assert (reply["outcome"], reply["reason"]) == (
        "rejected",
        "This take cannot be set aside: the quarantine folder in the recording output is a link. Make it a plain "
        "folder on the recordings disk. The take was left as it is; it can also be discarded.",
    )
    _no_path_or_state_name(reply, root)
    assert tree(root) == before
    reply = await _send(context, "discard_pending", episode_id=row["episode_id"])
    assert (reply["outcome"], reply["reason"]) == ("ok", None)
    after = reply["snapshot"]
    assert after["last_result"]["outcome"] == "discarded" and after["last_result"]["reasons"] == [HEAD_FROZEN]
    assert after["pending_takes"] == [] and after["episode_phase"] == "IDLE"
    removed, added, modified = changed(before, tree(root))
    assert removed and all(path.startswith(f"{session}/episode_1.pending/") for path in removed)
    assert added == set() and modified == {f"{session}/.recording/episode_1.json"}
    assert list(elsewhere.iterdir()) == []
    await context.coordinator.close()


async def test_a_stamp_that_cannot_be_written_once_does_not_strand_the_first_bad_take_of_a_session(
    tmp_path, monkeypatch
):
    """The disk is full for a moment while the session's quarantine folder is made."""
    root = tmp_path / "out"
    context = _context(make_coordinator(root))
    real_write, failed = route.write_json_atomic, []

    def full_for_a_moment(path, data):
        if not failed and path.parent.name == route.QUARANTINE_CLAIM:
            failed.append(path)
            raise OSError(errno.ENOSPC, "No space left on device", str(path))
        return real_write(path, data)

    monkeypatch.setattr(route, "write_json_atomic", full_for_a_moment)
    snapshot = await _take(context, take_frames(frozen_head=True))
    assert failed and snapshot["last_result"]["outcome"] == "interrupted"
    (row,) = snapshot["pending_takes"]
    assert row["recoverable"] is True
    reply = await _send(context, "recover_pending", episode_id=row["episode_id"])
    assert (reply["outcome"], reply["reason"]) == ("ok", None)
    after = reply["snapshot"]
    assert after["last_result"]["outcome"] == "quarantined" and after["pending_takes"] == []
    assert (root / after["last_result"]["location"]).is_dir()
    assert (await _take(context))["last_result"]["outcome"] == "kept"  # Record works again
    await context.coordinator.close()


async def test_a_take_whose_place_in_quarantine_is_taken_can_be_discarded_and_record_works_again(tmp_path):
    root = tmp_path / "out"
    context = _context(make_coordinator(root))
    first = await _take(context, take_frames(frozen_head=True))
    session = first["last_result"]["episode_id"].split("/")[0]
    in_the_way = root / "_quarantine" / session / "episode_1"
    in_the_way.mkdir()
    (in_the_way / "notes.txt").write_text("put here by hand")
    snapshot = await _take(context, take_frames(frozen_head=True))
    assert snapshot["last_result"]["outcome"] == "interrupted"
    episode_id = snapshot["pending_takes"][0]["episode_id"]
    again = await _send(context, "recover_pending", episode_id=episode_id)
    assert again["outcome"] == "ok" and again["snapshot"]["last_result"]["outcome"] == "interrupted"
    reply = await _send(context, "discard_pending", episode_id=episode_id)
    assert reply["outcome"] == "ok" and reply["snapshot"]["last_result"]["outcome"] == "discarded"
    assert reply["snapshot"]["pending_takes"] == []
    assert (in_the_way / "notes.txt").read_text() == "put here by hand"
    assert (await _take(context))["last_result"]["outcome"] == "kept"
    await context.coordinator.close()


# --- a session directory copied or renamed by hand ----------------------------------------------


async def test_the_takes_of_a_copied_session_directory_are_shown_and_no_command_acts_on_them(tmp_path):
    root = tmp_path / "out"
    episode_id = await _a_take_left_interrupted(root)
    session = episode_id.split("/")[0]
    shutil.copytree(root / session, root / f"{session}_copy")
    context = await _restart(root)
    rows = _rows(context.snapshot())
    copy_id = f"{session}_copy/episode_0"
    assert sorted(rows) == sorted([episode_id, copy_id])
    assert (rows[episode_id]["discardable"], rows[episode_id]["session_id"]) == (True, session)
    copied = rows[copy_id]
    assert (copied["recoverable"], copied["discardable"], copied["session_id"]) == (
        False,
        False,
        f"{session}_copy",
    )
    assert copied["reason"] == (
        "This take's record was written for another session: its folder was copied or renamed by hand."
    )
    # The row says what to do about it, and names the session the folder is a copy of.
    assert copied["recover_note"] == (
        "Nothing is done with this take from this page. On the recordings disk, delete its folder if it is a "
        f"copy, or give the folder back the name {session} if it was renamed."
    )
    before = tree(root)
    for action in ("discard_pending", "recover_pending"):
        reply = await _send(context, action, episode_id=copy_id)
        assert (reply["outcome"], reply["reason"]) == ("rejected", MISPLACED)
    assert tree(root) == before
    # The original is discarded by its own row, and only its own files go.
    reply = await _send(context, "discard_pending", episode_id=episode_id)
    assert reply["outcome"] == "ok" and list(_rows(reply["snapshot"])) == [copy_id]
    removed, _added, _modified = changed(before, tree(root))
    assert removed and all(path.startswith(f"{session}/episode_0.pending/") for path in removed)
    assert (root / f"{session}_copy" / "episode_0.pending").is_dir()
    await context.coordinator.close()


async def test_the_take_of_a_renamed_session_directory_is_shown_as_what_it_is(tmp_path):
    root = tmp_path / "out"
    episode_id = await _a_take_left_interrupted(root)
    (root / episode_id.split("/")[0]).rename(root / "renamed_by_hand")
    context = await _restart(root)
    (row,) = context.snapshot()["pending_takes"]
    assert (row["episode_id"], row["discardable"], row["recoverable"]) == (
        "renamed_by_hand/episode_0",
        False,
        False,
    )
    before = tree(root)
    for action in ("discard_pending", "recover_pending"):
        reply = await _send(context, action, episode_id=row["episode_id"])
        assert (reply["outcome"], reply["reason"]) == ("rejected", MISPLACED)
    assert tree(root) == before
    await context.coordinator.close()


# --- a take rejected for integrity whose data was kept ------------------------------------------


async def _an_integrity_rejection(root: Path, monkeypatch) -> tuple[RecordingContext, dict]:
    policy = resolve_policy({}, {"guardrails": {"gloves_expected": True}})
    context = _context(make_coordinator(root, policy))
    with monkeypatch.context() as patched:
        patched.setattr(recording_adapter, "build_manus_glove_row", _no_hand_tracked)
        snapshot = await _take(context)
    assert snapshot["last_result"]["outcome"] == "rejected_data_kept"
    return context, snapshot


async def test_a_take_rejected_for_integrity_is_listed_with_its_state_offers_discard_only_and_blocks_nothing(
    tmp_path, monkeypatch
):
    root = tmp_path / "out"
    context, snapshot = await _an_integrity_rejection(root, monkeypatch)
    episode_id = snapshot["last_result"]["episode_id"]
    session = episode_id.split("/")[0]
    (row,) = snapshot["pending_takes"]
    assert row == {
        "episode_id": episode_id,
        "session_id": session,
        "index": 0,
        "phase": "REJECTED",
        "recoverable": False,
        "recoverable_known": True,
        "discardable": True,
        "needs_restart": False,
        "blocks_new_batch": False,
        "current": False,
        "reason": "This take failed its integrity check; its data was kept on disk.",
        "recover_note": "This take failed its integrity check and cannot be recovered. Discard removes its data.",
        "task": "pour water",
        "operator": "alex",
        "duration_ms": 2000,
    }
    assert snapshot["episode_phase"] == "IDLE" and snapshot["ready_to_record"] is True
    reply = await _send(context, "recover_pending", episode_id=episode_id)
    assert (reply["outcome"], reply["reason"]) == (
        "rejected",
        "This take failed its integrity check and cannot be recovered. It can only be discarded.",
    )
    # It is not removed while another take is being recorded.
    started = await _send(context, "start_episode")
    reply = await _send(context, "discard_pending", episode_id=episode_id)
    assert (reply["outcome"], reply["reason"]) == ("rejected", "Finish or discard the take being recorded first.")
    await _send(context, "discard_episode", episode_id=started["snapshot"]["current_episode_id"])
    before = tree(root)
    reply = await _send(context, "discard_pending", episode_id=episode_id)
    assert (reply["outcome"], reply["reason"]) == ("ok", None)
    after = reply["snapshot"]
    result = after["last_result"]
    assert (result["outcome"], result["media_removed"], result["location"]) == ("discarded", True, None)
    assert result["reasons"] == [
        "The recorded data failed an integrity check: manus_glove: required source has no rows."
    ]
    assert after["pending_takes"] == [] and after["rejected_count"] == 1
    removed, added, modified = changed(before, tree(root))
    assert removed and all(path.startswith(f"{session}/episode_0.pending/") for path in removed)
    assert added == set() and modified == {f"{session}/.recording/episode_0.json"}
    await context.coordinator.close()


async def test_a_take_rejected_for_integrity_is_a_row_of_the_session_that_recorded_it_only(tmp_path, monkeypatch):
    """After New batch, and after a restart, it is not a row: its data stays where it was, as it always has."""
    root = tmp_path / "out"
    context, snapshot = await _an_integrity_rejection(root, monkeypatch)
    episode_id = snapshot["last_result"]["episode_id"]
    session, index = episode_id.split("/")
    assert [row["phase"] for row in snapshot["pending_takes"]] == ["REJECTED"]
    reply = await _send(context, "new_batch")
    assert reply["outcome"] == "ok" and reply["snapshot"]["pending_takes"] == []
    assert (root / session / f"{index}.pending").is_dir()
    reply = await _send(context, "discard_pending", episode_id=episode_id)
    assert (reply["outcome"], reply["reason"]) == ("rejected", "That take is no longer pending.")
    await context.coordinator.close()
    restarted = await _restart(root)
    assert restarted.snapshot()["pending_takes"] == [] and restarted.snapshot()["ready_to_record"] is True
    assert (root / session / f"{index}.pending").is_dir()
    await restarted.coordinator.close()


# --- a take too short for its camera's rate -----------------------------------------------------


async def test_a_take_with_one_camera_frame_is_kept_and_told_why_the_rate_rule_said_nothing(tmp_path):
    root = tmp_path / "out"
    context = _context(make_coordinator(root))
    frames = [frame for frame in take_frames(seconds=0.2) if getattr(frame, "jpeg", None) is None]
    frames.insert(1, next(frame for frame in take_frames(seconds=0.2) if getattr(frame, "jpeg", None) is not None))
    snapshot = await _take(context, frames)
    result = snapshot["last_result"]
    assert (result["outcome"], result["qc_decision"], result["media_removed"]) == ("kept", "PASSED", False)
    assert (root / result["location"] / f"{CAMERA.name}.mp4").is_file()
    assert (
        f"Camera {CAMERA.name} recorded 1 frame in 0.00 s, too short to measure its rate (that takes 0.33 s), "
        "so the camera rate rule did not judge this take."
    ) in result["warnings"]
    assert "The take lasted 0.2 s; the limits are 1 s to 600 s." in result["warnings"]
    assert snapshot["saved_count"] == 1 and snapshot["rejected_count"] == 0
    await context.coordinator.close()


async def test_a_take_of_ordinary_length_whose_camera_delivered_one_frame_is_rejected_not_saved(tmp_path):
    """One frame of the forty-six due in 1.5 s: there is no rate to give, and the take held about 45."""
    root = tmp_path / "out"
    kept_takes = []
    coordinator = make_coordinator(root)
    coordinator.on_episode_kept = kept_takes.append  # what hands a kept take to time alignment
    context = _context(coordinator)
    frames = [frame for frame in take_frames(seconds=1.5) if getattr(frame, "jpeg", None) is None]
    frames.insert(1, next(frame for frame in take_frames(seconds=1.5) if getattr(frame, "jpeg", None) is not None))
    snapshot = await _take(context, frames)
    result = snapshot["last_result"]
    assert (result["outcome"], result["qc_decision"], result["media_removed"]) == (
        "rejected",
        "REJECTED_CAMERA",
        True,
    )
    assert result["reasons"] == [
        f"Camera {CAMERA.name} recorded 1 frame; a take of 1.5 s holds about 45. Check the camera's cable and "
        "the load on this PC, then record the take again."
    ]
    assert not any("too short to measure" in warning for warning in result["warnings"])
    assert (snapshot["saved_count"], snapshot["rejected_count"]) == (0, 1) and kept_takes == []
    session = result["episode_id"].split("/")[0]
    assert not (root / session / "episode_0").exists() and not (root / session / "episode_0.pending").exists()
    await context.coordinator.close()


@pytest.mark.parametrize("action", ["start_episode", "new_batch"])
async def test_a_waiting_take_is_named_as_such_never_by_the_recorders_state_name(tmp_path, action):
    root = tmp_path / "out"
    context = _context(make_coordinator(root))
    await _send(context, "start_episode")
    offer(context.coordinator, take_frames(seconds=1.0))
    await _lose_capture(context)
    reply = await _send(context, action)
    _no_path_or_state_name(reply, root)
    if action == "start_episode":
        assert (reply["outcome"], reply["reason"]) == (
            "rejected",
            "A take is waiting to be recovered or discarded. Resolve it, or start a new batch, before recording.",
        )
    else:
        assert reply["outcome"] == "ok"
    await context.coordinator.close()
