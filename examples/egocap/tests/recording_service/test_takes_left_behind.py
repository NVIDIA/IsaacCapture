# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Which takes a read of the recording output lists as left behind, and which of them a command may act on.

The output is shared: other stations record into it, another recorder may have a session open right now (where
its lock can be seen, or on another machine where it cannot), a session directory may have been copied or
renamed by hand, and a folder in it may not be readable at all. Each test builds one of those outputs with real
sessions recorded through the real service, and compares the whole tree file by file around every command that
could delete.

A session that is open is told by its beat: the recorder rewrites its lock file on a period, and a reader that
looks twice, far enough apart by its own clock, sees the change. The tests shorten the period and give the
reader a clock they move by hand, so nothing here waits for seconds or depends on the time of day.
"""

import asyncio
import contextlib
import errno
import logging
import os
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import zarr
from synthetic import changed, make_config, record, submit_all, take_samples, tree

import recording_service.native_recorder as native
import recording_service.output_scan as output_scan
import recording_service.recording_service as impl
from egocap.recording import episode_layout, episode_store, route
from egocap.recording.episode_layout import read_manifest, session_beat
from recording_service import (
    ConfigurationError,
    Disposition,
    NumericSample,
    OutputScan,
    RecordingPhase,
    RecordingService,
    StateError,
    storage_problem,
)

NO_CAMERA = [sample for sample in take_samples() if isinstance(sample, NumericSample)]
STATION = "Bench A"
WATCH = 2.5


def _config(root: Path, station: str | None = STATION, **overrides):
    return make_config(root, quarantine=True, station_label=station, **overrides)


async def _interrupted_take(service):
    """A take cut off while it was being written: pending, and its completeness unknown."""
    episode = await service.start_episode("t", "op")
    await submit_all(service, episode.episode_id, take_samples(seconds=1.0))
    result = await service.interrupt_episode(episode.episode_id, "the capture pipeline stopped")
    assert result.disposition is Disposition.RECOVERY_REQUIRED
    return result


async def _left_by_a_recorder_that_is_gone(root: Path, station: str | None = STATION, **overrides):
    """A session with one kept take and one take interrupted while writing, its recorder closed."""
    service = RecordingService(_config(root, station, **overrides))
    session = await service.open_session()
    assert (await record(service)).disposition is Disposition.KEPT
    interrupted = await _interrupted_take(service)
    assert (await service.close()).released
    return session, interrupted


def _listed(root: Path, station: str | None = STATION, **kwargs):
    """One look with no memory: it asks each session's lock and nothing else."""
    return RecordingService(_config(root, station)).pending_under_output_root(**kwargs)


class _Reader:
    """A reader of the output with a clock of its own that the test moves: its looks are as far apart as said."""

    def __init__(self, root: Path, stations=(STATION,), watch: float = WATCH):
        self.root, self.stations, self.now = root, stations, 1000.0
        self.scan = OutputScan(watch_seconds=watch, clock=lambda: self.now)

    def look(self, later: float = 0.0, **kwargs) -> list[str]:
        """Read the output ``later`` seconds after the last look; the ids of the takes listed."""
        self.now += later
        return sorted(
            f"{item.session_path.name}/{item.manifest.final_path}"
            for item in self.scan.read(self.root, self.stations, **kwargs)
        )


def _wait_for(condition, seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "the condition never came true"
        time.sleep(0.005)


def _next_beat(session_path: Path) -> None:
    """Wait until the session's holder has written its next beat."""
    before = session_beat(session_path)
    _wait_for(lambda: session_beat(session_path) != before)


@pytest.fixture
def fast_beat(monkeypatch):
    """Recorders beat every 20 ms instead of every second, so a test sees several beats without waiting."""
    monkeypatch.setattr(episode_layout, "BEAT_SECONDS", 0.02)


@pytest.fixture
def lock_does_not_reach(monkeypatch):
    """A shared disk on which a lock taken by one machine is not seen by another: every lock is granted."""
    monkeypatch.setattr(episode_layout.fcntl, "flock", lambda *_: None)


# --- a session some recorder has open: its lock, where the lock reaches -----------------------


async def test_a_session_another_recorder_has_open_is_not_listed_until_that_recorder_is_gone(tmp_path, own):
    root = tmp_path / "out"
    _session, left = await _left_by_a_recorder_that_is_gone(root)
    other = own(RecordingService(_config(root)))
    other_session = await other.open_session()
    episode = await other.start_episode("t", "op")
    await submit_all(other, episode.episode_id, take_samples(seconds=1.0))
    # The other recorder is writing its take right now. Its record looks exactly like an interrupted take's.
    live = read_manifest(other_session.session_path / ".recording" / "episode_0.json")
    assert live.storage_phase == "WRITING"
    assert [p.episode_id for p in _listed(root)] == [left.episode_id]
    assert (await other.stop_episode(episode.episode_id)).disposition is Disposition.KEPT
    interrupted = await _interrupted_take(other)
    assert [p.episode_id for p in _listed(root)] == [left.episode_id]
    await other.close()
    assert sorted(p.episode_id for p in _listed(root)) == sorted([left.episode_id, interrupted.episode_id])
    # A caller leaves out the session it has open itself by name.
    skipped = _listed(root, skip_session=other_session.session_id)
    assert [p.episode_id for p in skipped] == [left.episode_id]


async def test_looking_changes_nothing_under_the_output_and_keeps_no_lock(tmp_path, own):
    root = tmp_path / "out"
    session, left = await _left_by_a_recorder_that_is_gone(root)
    before = tree(root)
    reader = _Reader(root)
    assert reader.look() == [] and reader.look(WATCH) == [left.episode_id]
    assert reader.scan.judge(session.session_path) == (True, 0.0)
    assert tree(root) == before
    reopened = own(RecordingService(_config(root)))
    await reopened.open_session(session.session_id)
    assert (await reopened.discard_pending(left.episode_id)).disposition is Disposition.DISCARDED


# --- a session some recorder has open: its beat, wherever the directory can be seen -----------


async def test_where_the_lock_does_not_reach_a_session_that_is_open_is_told_by_its_beat(
    tmp_path, own, fast_beat, lock_does_not_reach
):
    root = tmp_path / "out"
    _session, left = await _left_by_a_recorder_that_is_gone(root)
    other = own(RecordingService(_config(root)))  # the same station name, on another machine
    other_session = await other.open_session()
    episode = await other.start_episode("t", "op")
    await submit_all(other, episode.episode_id, take_samples(seconds=1.0))
    live = f"{other_session.session_id}/episode_0"
    reader = _Reader(root)
    # Nothing is listed on a first look: one look cannot tell an open session from an abandoned one.
    assert reader.look() == [] and reader.scan.first_looks() == 2
    for _ in range(4):
        _next_beat(other_session.session_path)
        # The session nobody holds is listed from the second look on; the one that beats never is.
        assert reader.look(WATCH) == [left.episode_id]
        # Asked about it before a command: not known yet right after a look that saw a beat, and open as
        # soon as the next beat is seen.
        quiet, wait = reader.scan.judge(other_session.session_path)
        assert quiet is not True and (quiet is False or wait == WATCH)
        _next_beat(other_session.session_path)
        assert reader.scan.judge(other_session.session_path) == (False, 0.0)
    # Its recorder is gone, the take cut off. It is listed once two looks found the beat at rest.
    await other.interrupt_episode(episode.episode_id, "the capture pipeline stopped")
    await other.close()
    assert reader.look() == [left.episode_id]  # whatever its last beat was, the watch counts from a look
    assert reader.look(1.0) == [left.episode_id]  # at rest, and not yet for long enough
    assert reader.look(WATCH) == sorted([left.episode_id, live])


async def test_a_take_that_sits_sealed_while_its_checks_run_is_in_an_open_session(
    tmp_path, own, fast_beat, lock_does_not_reach, monkeypatch
):
    """Nothing is written to the take for as long as its checks run; only the beat says its recorder is there."""
    root = tmp_path / "out"
    other = own(RecordingService(_config(root)))
    other_session = await other.open_session()
    checking, finish = threading.Event(), threading.Event()
    real_check = native.check_capture_quality

    def slow_check(*args):
        checking.set()
        finish.wait(10.0)
        return real_check(*args)

    monkeypatch.setattr(native, "check_capture_quality", slow_check)
    episode = await other.start_episode("t", "op")
    await submit_all(other, episode.episode_id, take_samples())
    stopping = asyncio.ensure_future(other.stop_episode(episode.episode_id))
    while not checking.is_set():
        await asyncio.sleep(0.01)
    assert read_manifest(other_session.session_path / ".recording" / "episode_0.json").storage_phase == "SEALED"
    quiet_files = tree(other_session.session_path / "episode_0.pending")
    reader = _Reader(root)
    reader.look()
    for _ in range(4):
        _next_beat(other_session.session_path)
        assert reader.look(WATCH) == []
        _next_beat(other_session.session_path)
        assert reader.scan.judge(other_session.session_path) == (False, 0.0)
    assert tree(other_session.session_path / "episode_0.pending") == quiet_files  # the take itself was at rest
    finish.set()
    assert (await stopping).disposition is Disposition.KEPT


async def test_a_session_that_is_open_and_idle_is_never_remembered_as_finished(
    tmp_path, own, fast_beat, lock_does_not_reach
):
    root = tmp_path / "out"
    other = own(RecordingService(_config(root)))
    other_session = await other.open_session()
    assert (await record(other)).disposition is Disposition.KEPT  # nothing waits in it: only a kept take
    reader = _Reader(root)
    reader.look()
    for _ in range(3):
        _next_beat(other_session.session_path)
        assert reader.look(WATCH) == []
    # The same recorder goes on, leaves a take behind and is gone. A reader that had filed the session as
    # finished while it was idle would never list this take.
    interrupted = await _interrupted_take(other)
    await other.close()
    reader.look(WATCH)
    assert reader.look(WATCH) == [interrupted.episode_id]


async def test_a_take_whose_files_carry_times_in_the_future_is_listed_and_discarded(tmp_path, own):
    """The clock was set back after the take was recorded, or the file server's clock runs ahead."""
    root = tmp_path / "out"
    session, left = await _left_by_a_recorder_that_is_gone(root)
    ahead = time.time() + 3600
    for path in (session.session_path, *session.session_path.rglob("*")):
        os.utime(path, (ahead, ahead))
    reader = _Reader(root)
    assert reader.look() == [] and reader.look(WATCH) == [left.episode_id]
    assert reader.scan.judge(session.session_path) == (True, 0.0)
    reopened = own(RecordingService(_config(root)))
    await reopened.open_session(session.session_id)
    before = tree(root)
    assert (await reopened.discard_pending(left.episode_id)).disposition is Disposition.DISCARDED
    removed, added, modified = changed(before, tree(root))
    assert removed and all(path.startswith(f"{session.session_id}/episode_1.pending/") for path in removed)
    assert added == set() and modified == {f"{session.session_id}/.recording/episode_1.json"}


async def test_a_take_written_a_moment_ago_by_a_recorder_that_is_gone_is_discarded_at_once(tmp_path, own):
    """No time on the disk is compared with this machine's clock: what counts is that nobody holds the session."""
    root = tmp_path / "out"
    session, left = await _left_by_a_recorder_that_is_gone(root)
    reopened = own(RecordingService(_config(root)))
    await reopened.open_session(session.session_id)
    assert (await reopened.discard_pending(left.episode_id)).disposition is Disposition.DISCARDED


async def test_a_look_tells_how_long_until_it_can_judge_a_session_it_has_not_watched(tmp_path, fast_beat):
    root = tmp_path / "out"
    session, _left = await _left_by_a_recorder_that_is_gone(root)
    reader = _Reader(root)
    # A reader left to itself watches for the production time; a caller reads it to time its next look.
    assert OutputScan().watch_seconds == episode_layout.BEAT_WATCH_SECONDS == reader.scan.watch_seconds == WATCH
    assert reader.scan.judge(session.session_path) == (None, WATCH)  # a first look
    reader.now += 1.0
    assert reader.scan.judge(session.session_path) == (None, WATCH - 1.0)  # at rest, not yet for long enough
    reader.now += WATCH
    assert reader.scan.judge(session.session_path) == (True, 0.0)
    # A recorder takes the session: the next look sees its beat, and the watch starts over.
    holder = episode_layout.SessionLock(session.session_path)
    assert reader.scan.judge(session.session_path) == (False, 0.0)
    holder.release()
    # The release writes a last beat, which the next look sees like any other; the watch starts from it.
    assert reader.scan.judge(session.session_path) == (False, 0.0)
    reader.now += 0.5
    quiet, wait = reader.scan.judge(session.session_path)
    assert quiet is None and 0 < wait <= WATCH


async def test_a_session_the_reader_itself_just_released_needs_no_second_look(tmp_path, fast_beat):
    root = tmp_path / "out"
    session, left = await _left_by_a_recorder_that_is_gone(root)
    reader = _Reader(root)
    assert reader.look() == []
    own_use = episode_layout.SessionLock(session.session_path)  # the reader's own recorder reopens it
    _next_beat(session.session_path)
    own_use.release()
    reader.scan.note_closed(session.session_path)
    assert reader.look() == [left.episode_id] and reader.scan.judge(session.session_path) == (True, 0.0)


async def test_one_look_with_no_memory_asks_the_lock_alone(tmp_path, own, fast_beat, lock_does_not_reach):
    """What a caller gets that reads once: it cannot see a beat, and the documentation says so."""
    root = tmp_path / "out"
    other = own(RecordingService(_config(root)))
    await other.open_session()
    episode = await other.start_episode("t", "op")
    await submit_all(other, episode.episode_id, take_samples(seconds=1.0))
    assert [p.episode_id for p in _listed(root)] == [episode.episode_id]
    await other.discard_episode(episode.episode_id)


# --- a writer that is not a recorder holds a session the same rule calls closed ---------------


def _held(reader: "_Reader", session_path: Path):
    """The reader's hold on a session, with a wait that moves the reader's own clock; the waits it made."""
    waits: list[float] = []

    def wait(seconds: float) -> None:
        waits.append(seconds)
        reader.now += seconds

    return reader.scan.held_closed(session_path, sleep=wait), waits


async def test_a_closed_session_is_held_without_a_beat_and_its_take_stays_listed(tmp_path, own):
    root = tmp_path / "out"
    session, left = await _left_by_a_recorder_that_is_gone(root)
    reader = _Reader(root)
    assert reader.look() == [] and reader.look(WATCH) == [left.episode_id]
    before = tree(root)
    hold, waits = _held(reader, session.session_path)
    with hold:
        # No recorder opens the session meanwhile, and nothing was written to say one has it.
        with pytest.raises(StateError, match="owned by another recorder"):
            await RecordingService(_config(root)).open_session(session.session_id)
        assert tree(root) == before
        # A read of the output that meets the hold sees a lock that is taken, and lists nothing of the session.
        assert reader.look() == []
    # The session was watched and quiet, so the hold waited for nothing; released, it is quiet as before: its
    # take is listed by the very next read and can be resolved at once.
    assert waits == [] and tree(root) == before
    assert reader.look() == [left.episode_id]
    assert reader.scan.judge(session.session_path) == (True, 0.0)
    reopened = own(RecordingService(_config(root)))
    await reopened.open_session(session.session_id)
    assert (await reopened.discard_pending(left.episode_id)).disposition is Disposition.DISCARDED


async def test_a_session_the_reader_has_not_watched_is_held_after_its_second_look(tmp_path):
    root = tmp_path / "out"
    session, _left = await _left_by_a_recorder_that_is_gone(root)
    reader = _Reader(root)
    hold, waits = _held(reader, session.session_path)
    with hold:
        assert waits == [WATCH]
        assert not episode_layout.session_lock_is_free(session.session_path)
    assert episode_layout.session_lock_is_free(session.session_path)


async def test_a_session_a_recorder_has_open_is_not_held_and_its_beat_is_left_alone(tmp_path, own):
    root = tmp_path / "out"
    other = own(RecordingService(_config(root)))
    session = await other.open_session()
    assert (await record(other)).disposition is Disposition.KEPT
    reader = _Reader(root, watch=0.0)  # one look: the lock alone says it
    ran = []
    with pytest.raises(output_scan.SessionOpen):
        with reader.scan.held_closed(session.session_path):
            ran.append("the block")
    assert ran == []
    # Refused, it wrote nothing into the lock file: the recorder's own beat is the only one there.
    token = session_beat(session.session_path)[0].split()[0]
    assert (await record(other)).disposition is Disposition.KEPT
    assert session_beat(session.session_path)[0].split()[0] == token


async def test_where_the_lock_does_not_reach_a_session_that_beats_is_not_held(
    tmp_path, own, fast_beat, lock_does_not_reach
):
    root = tmp_path / "out"
    other = own(RecordingService(_config(root)))  # on another machine: its lock is not seen here
    session = await other.open_session()
    reader = _Reader(root)
    waits: list[float] = []

    def wait_for_a_beat(seconds: float) -> None:
        waits.append(seconds)
        reader.now += seconds
        _next_beat(session.session_path)

    ran = []
    with pytest.raises(output_scan.SessionOpen):
        with reader.scan.held_closed(session.session_path, sleep=wait_for_a_beat):
            ran.append("the block")
    # Judged by two looks a watch time apart, as a take of the session would be before it is resolved.
    assert ran == [] and waits == [WATCH]
    await other.close()
    # At rest again for a watch time, it is held.
    assert reader.scan.judge(session.session_path)[0] is not True
    reader.now += WATCH
    with reader.scan.held_closed(session.session_path, sleep=wait_for_a_beat):
        ran.append("the block")
    assert ran == ["the block"]


async def test_a_recorder_that_took_the_session_during_a_hold_is_seen_by_its_beat_afterwards(
    tmp_path, own, fast_beat, lock_does_not_reach
):
    root = tmp_path / "out"
    session, left = await _left_by_a_recorder_that_is_gone(root)
    reader = _Reader(root)
    assert reader.look() == [] and reader.look(WATCH) == [left.episode_id]
    hold, _waits = _held(reader, session.session_path)
    with hold:
        other = own(RecordingService(_config(root)))  # where the lock does not reach, it is not kept out
        await other.open_session(session.session_id)
        assert reader.look() == []
    # What the reader knew before the hold is not put back over a beat that changed: the session is open.
    _next_beat(session.session_path)
    assert reader.look() == [] and reader.scan.judge(session.session_path)[0] is not True


def test_a_session_no_recorder_ever_locked_has_nothing_to_hold_and_nothing_is_made(tmp_path):
    session = tmp_path / "out" / "session_by_hand"
    (session / ".recording").mkdir(parents=True)
    reader = _Reader(tmp_path / "out")
    hold, waits = _held(reader, session)
    ran = []
    with hold:
        ran.append("the block")
    assert ran == ["the block"] and waits == []
    assert list((session / ".recording").iterdir()) == []
    # The same for a session that is gone.
    with reader.scan.held_closed(tmp_path / "out" / "gone"):
        ran.append("the block")
    assert len(ran) == 2 and not (tmp_path / "out" / "gone").exists()


async def test_a_failure_inside_the_hold_releases_it_and_is_passed_on(tmp_path):
    root = tmp_path / "out"
    session, left = await _left_by_a_recorder_that_is_gone(root)
    reader = _Reader(root, watch=0.0)
    assert reader.look() == [left.episode_id]
    with pytest.raises(BlockingIOError, match="the block's own"):
        with reader.scan.held_closed(session.session_path):
            # Not taken for a held lock: only the hold's own refusal says a recorder has the session.
            raise BlockingIOError("the block's own")
    assert episode_layout.session_lock_is_free(session.session_path)
    assert reader.look() == [left.episode_id]


# --- which takes wait: one rule ---------------------------------------------------------------


async def test_the_takes_that_wait_are_the_unfinished_ones_whatever_else_the_session_holds(
    tmp_path, own, monkeypatch
):
    root = tmp_path / "out"
    service = own(RecordingService(_config(root)))
    session = await service.open_session()
    assert (await record(service)).disposition is Disposition.KEPT
    rejected = await record(service, NO_CAMERA)
    assert rejected.disposition is Disposition.REJECTED
    interrupted = await _interrupted_take(service)
    await service.close()
    path = session.session_path
    waiting = output_scan.takes_left_behind(path, episode_layout.scan_session(path))
    # The take rejected for integrity is finished, though its data is still on disk: it is not one of them.
    assert (path / "episode_1.pending").is_dir()
    assert [(left.manifest.episode_id, left.misplaced) for left in waiting] == [(interrupted.episode_id, False)]
    # A discard that was started and did not finish leaves the take waiting, marked.
    reopened = own(RecordingService(_config(root)))
    await reopened.open_session(session.session_id)
    with monkeypatch.context() as patched:
        patched.setattr(
            episode_layout.shutil, "rmtree", lambda *a, **k: (_ for _ in ()).throw(OSError("device error"))
        )
        assert (
            await reopened.discard_pending(interrupted.episode_id)
        ).disposition is Disposition.RECOVERY_REQUIRED
    await reopened.close()
    (marked,) = output_scan.takes_left_behind(path, episode_layout.scan_session(path))
    assert marked.manifest.discard_requested and marked.manifest.episode_id == interrupted.episode_id
    # In a copy of the directory the same record is listed as one nothing may act on.
    shutil.copytree(path, root / "a_copy")
    copied = output_scan.takes_left_behind(root / "a_copy", episode_layout.scan_session(root / "a_copy"))
    assert [(left.manifest.episode_id, left.misplaced) for left in copied] == [(interrupted.episode_id, True)]


async def test_a_session_whose_sidecar_cannot_be_listed_is_never_remembered_as_finished(tmp_path):
    root = tmp_path / "out"
    session, left = await _left_by_a_recorder_that_is_gone(root)
    sidecar = session.session_path / ".recording"
    reader = _Reader(root, watch=0.0)
    sidecar.chmod(0o300)  # its files can be opened by name, and it cannot be listed
    try:
        if os.access(sidecar, os.R_OK):
            pytest.skip("this account lists a directory whatever its mode")
        assert episode_layout.scan_session(session.session_path).problems == ("the take records cannot be listed",)
        assert reader.look() == [] and reader.look() == []
    finally:
        sidecar.chmod(0o755)
    # Nothing was concluded from the listing that failed: the take is found once the sidecar can be listed.
    assert reader.look() == [left.episode_id]


# --- probe before judging: nothing is concluded from a session that is being opened -----------


async def test_a_session_read_while_it_is_being_opened_is_looked_at_again(tmp_path, monkeypatch):
    """A new session has its sidecar before its config.yaml: read in between, it names no station yet."""
    root = tmp_path / "out"
    reader = _Reader(root, watch=0.0)
    seen = {}
    real_write = impl.write_yaml_atomic

    def read_in_between(path, data):
        if path.name == "config.yaml" and "listed" not in seen:
            with monkeypatch.context() as patched:
                # The worst case: the opener's lock is not seen either.
                patched.setattr(episode_layout.fcntl, "flock", lambda *_: None)
                seen["listed"] = reader.look()
            seen["config_was_there"] = path.exists()
        return real_write(path, data)

    monkeypatch.setattr(impl, "write_yaml_atomic", read_in_between)
    service = RecordingService(_config(root))
    await service.open_session()
    assert seen == {"listed": [], "config_was_there": False}
    interrupted = await _interrupted_take(service)
    await service.close()
    # Nothing was concluded from the look in between: the take is listed once the session is at rest.
    reader.look(1.0)
    assert reader.look(1.0) == [interrupted.episode_id]


async def test_a_session_whose_config_cannot_be_read_is_listed_and_never_remembered(tmp_path, monkeypatch):
    root = tmp_path / "out"
    session, left = await _left_by_a_recorder_that_is_gone(root)
    (session.session_path / "config.yaml").write_text(": :\n  - [")
    opened = []
    real_scan = output_scan.scan_session
    monkeypatch.setattr(output_scan, "scan_session", lambda path: opened.append(path.name) or real_scan(path))
    reader = _Reader(root, watch=0.0)
    assert reader.look() == [left.episode_id]
    # Even with nothing left in it, a session that could not be read in full is looked at again.
    reopened = RecordingService(_config(root))
    with pytest.raises(ConfigurationError, match="no readable source declarations"):
        await reopened.open_session(session.session_id)
    shutil.rmtree(session.session_path / "episode_1.pending")
    (session.session_path / ".recording" / "episode_1.json").unlink()
    opened.clear()
    reader.scan.note_closed(session.session_path)
    assert reader.look() == [] and reader.look() == []
    assert opened == [session.session_id, session.session_id]


async def test_a_directory_replaced_by_another_of_the_same_name_is_read_as_the_new_one(tmp_path):
    root, side = tmp_path / "out", tmp_path / "side"
    finished = RecordingService(_config(root))
    first = await finished.open_session()
    assert (await record(finished)).disposition is Disposition.KEPT
    await finished.close()
    reader = _Reader(root, watch=0.0)
    assert reader.look() == [] and reader.look() == []  # settled: nothing is left in it
    # The session is restored from a copy that holds an unresolved take, under the same name.
    restored, left = await _left_by_a_recorder_that_is_gone(side)
    shutil.rmtree(first.session_path)
    shutil.copytree(restored.session_path, first.session_path)
    for record_file in (first.session_path / ".recording").glob("episode_*.json"):
        record_file.write_text(record_file.read_text().replace(restored.session_id, first.session_id))
    assert reader.look() == [f"{first.session_id}/episode_1"]
    assert left.episode_id == f"{restored.session_id}/episode_1"


class _FileSystemThatReuses:
    """The reader's ``os`` on a file system that hands a new directory the number of the one it replaced and
    stamps both within one tick of its clock: every entry has one number, and every file one set of times."""

    NUMBER, TICK = 7, 1_700_000_000_000_000_000

    def __getattr__(self, name):
        return getattr(os, name)

    @contextlib.contextmanager
    def scandir(self, path):
        with os.scandir(path) as listing:
            yield [SimpleNamespace(name=entry.name, inode=lambda: self.NUMBER) for entry in listing]

    def _same(self, found):
        times = dict.fromkeys(("st_atime_ns", "st_mtime_ns", "st_ctime_ns"), self.TICK)
        return SimpleNamespace(st_mode=found.st_mode, st_ino=self.NUMBER, st_dev=found.st_dev, **times)

    def stat(self, path, **kwargs):
        return self._same(os.stat(path, **kwargs))

    def fstat(self, descriptor):
        return self._same(os.fstat(descriptor))


@pytest.fixture
def numbers_and_times_are_reused(monkeypatch):
    """Whatever the reader asks the file system, a directory's number and every time are the same before and
    after it is replaced, as on a file system that frees and hands out a number at once."""
    reusing = _FileSystemThatReuses()
    monkeypatch.setattr(output_scan, "os", reusing)

    def beat(session_path):
        found = session_beat(session_path)
        return None if found is None else (found[0], reusing.TICK)

    monkeypatch.setattr(output_scan, "session_beat", beat)
    return reusing


async def test_a_replaced_directory_is_read_as_the_new_one_where_its_number_and_times_are_the_old_ones(
    tmp_path, numbers_and_times_are_reused
):
    root, side = tmp_path / "out", tmp_path / "side"
    finished = RecordingService(_config(root))
    first = await finished.open_session()
    assert (await record(finished)).disposition is Disposition.KEPT
    await finished.close()
    reader = _Reader(root)
    reader.look()
    assert reader.look(WATCH) == [] and reader.look(1.0) == []  # settled: nothing is left in it
    restored, _left = await _left_by_a_recorder_that_is_gone(side)
    shutil.rmtree(first.session_path)
    shutil.copytree(restored.session_path, first.session_path)
    for record_file in (first.session_path / ".recording").glob("episode_*.json"):
        record_file.write_text(record_file.read_text().replace(restored.session_id, first.session_id))
    # The directory that took the name is watched as one first seen, then read.
    assert reader.look(1.0) == [] and reader.scan.first_looks() == 1
    assert reader.look(WATCH) == [f"{first.session_id}/episode_1"]


async def test_a_settled_session_a_recorder_opens_again_and_leaves_a_take_in_is_read_again(tmp_path, own):
    root = tmp_path / "out"
    finished = RecordingService(_config(root))
    session = await finished.open_session()
    assert (await record(finished)).disposition is Disposition.KEPT
    await finished.close()
    reader = _Reader(root, watch=0.0)
    assert reader.look() == [] and reader.look() == []  # settled: nothing is left in it
    again = own(RecordingService(_config(root)))
    await again.open_session(session.session_id)
    interrupted = await _interrupted_take(again)
    assert reader.look() == []  # open: its recorder's to report
    await again.close()
    # The look after the close sees the recorder's last beat, as it sees any beat; the next one lists the take.
    assert reader.look() == []
    assert reader.look() == [interrupted.episode_id]


async def test_a_session_that_stays_as_it_was_settled_is_not_opened_again_though_its_beat_is_read(
    tmp_path, monkeypatch
):
    root = tmp_path / "out"
    finished = RecordingService(_config(root))
    session = await finished.open_session()
    assert (await record(finished)).disposition is Disposition.KEPT
    await finished.close()
    opened, beats = [], []
    real_scan, real_value = output_scan.scan_session, output_scan.session_lock_value
    monkeypatch.setattr(output_scan, "scan_session", lambda path: opened.append(path.name) or real_scan(path))
    monkeypatch.setattr(
        output_scan, "session_lock_value", lambda path: beats.append(path.name) or real_value(path)
    )
    reader = _Reader(root, watch=0.0)
    assert reader.look() == [] and opened == [session.session_id]
    beats.clear()
    # A file of its own that is rewritten, or a time that moves, is not a recorder's doing.
    os.utime(session.session_path / episode_layout.MANIFEST_DIR / episode_layout.SESSION_LOCK_FILE)
    os.utime(session.session_path)
    assert reader.look() == [] and opened == [session.session_id] and beats == [session.session_id]


async def test_a_settled_session_whose_lock_file_can_no_longer_be_read_is_passed_over_and_logged(
    tmp_path, monkeypatch, caplog
):
    root = tmp_path / "out"
    finished = RecordingService(_config(root))
    session = await finished.open_session()
    assert (await record(finished)).disposition is Disposition.KEPT
    await finished.close()
    reader = _Reader(root, watch=0.0)
    assert reader.look() == []

    def refuse(session_path):
        raise PermissionError(errno.EACCES, "Permission denied", str(session_path))

    monkeypatch.setattr(output_scan, "session_lock_value", refuse)
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.output_scan"):
        assert reader.look() == [] and reader.look() == []
    passed_over = "an entry of the recording output cannot be read and is passed over"
    assert [r.getMessage() for r in caplog.records] == [f"{passed_over}: {session.session_id} (PermissionError)"]


def test_a_session_no_recorder_ever_locked_is_read_every_time(tmp_path, monkeypatch):
    root = tmp_path / "out"
    (root / "session_by_hand" / ".recording").mkdir(parents=True)
    opened = []
    real_scan = output_scan.scan_session
    monkeypatch.setattr(output_scan, "scan_session", lambda path: opened.append(path.name) or real_scan(path))
    reader = _Reader(root, watch=0.0)
    # Nothing in it says who wrote it last, so nothing tells it from another put in its place.
    assert reader.look() == [] and reader.look() == [] and opened == ["session_by_hand"] * 2


def _lock_file(session_path: Path) -> Path:
    return session_path / episode_layout.MANIFEST_DIR / episode_layout.SESSION_LOCK_FILE


def _put_in_place_of(session_path: Path, other: Path, other_id: str | None = None) -> None:
    """Replace a session directory by a copy of another, under its name; ``other_id`` is the session the other's
    records were written for, where they are to read as this one's own."""
    shutil.rmtree(session_path)
    shutil.copytree(other, session_path, symlinks=True)
    if other_id is not None:
        for record_file in (session_path / episode_layout.MANIFEST_DIR).glob("episode_*.json"):
            record_file.write_text(record_file.read_text().replace(other_id, session_path.name))


async def _kept_only(root: Path):
    """A session with one kept take and nothing waiting, its recorder closed."""
    service = RecordingService(_config(root))
    session = await service.open_session()
    assert (await record(service)).disposition is Disposition.KEPT
    assert (await service.close()).released
    return session


async def test_a_session_whose_lock_file_is_empty_is_read_at_every_look_and_one_put_in_its_place_is_listed(
    tmp_path, monkeypatch
):
    """A recorder that wrote no beat left its lock file empty: nothing in it tells such sessions apart."""
    root, side = tmp_path / "out", tmp_path / "side"
    first = await _kept_only(root)
    _lock_file(first.session_path).write_bytes(b"")
    opened = []
    real_scan = output_scan.scan_session
    monkeypatch.setattr(output_scan, "scan_session", lambda path: opened.append(path.name) or real_scan(path))
    reader = _Reader(root, watch=0.0)
    assert reader.look() == [] and reader.look() == []
    # Never remembered: an empty lock is no value to know a session by.
    assert opened == [first.session_id] * 2 and reader.scan._settled == {}
    restored, _left = await _left_by_a_recorder_that_is_gone(side)
    _lock_file(restored.session_path).write_bytes(b"")
    _put_in_place_of(first.session_path, restored.session_path, restored.session_id)
    # Watched like any session that was never remembered: the other file's time reads as a beat at the first
    # look, and the take is listed at the latest by the one after.
    assert [reader.look(), reader.look()][-1] == [f"{first.session_id}/episode_1"]


async def test_a_copy_taken_while_a_recorder_held_the_session_is_told_from_the_session_as_the_recorder_left_it(
    tmp_path,
):
    root, backup = tmp_path / "out", tmp_path / "backup"
    service = RecordingService(_config(root))
    session = await service.open_session()
    episode = await service.start_episode("t", "op")
    await submit_all(service, episode.episode_id, take_samples(seconds=0.2))
    # A live copy, taken while the take is written. The recorder then finishes within the same beat.
    shutil.copytree(session.session_path, backup)
    at_copy = _lock_file(backup).read_bytes()
    await service.stop_episode(episode.episode_id)
    assert (await service.close()).released
    # What the recorder left is a value the copy cannot hold: its release wrote a beat of its own.
    assert _lock_file(session.session_path).read_bytes() != at_copy
    reader = _Reader(root, watch=0.0)
    assert reader.look() == [] and reader.look() == []
    _put_in_place_of(session.session_path, backup)
    assert reader.look() == [f"{session.session_id}/episode_0"]


async def test_a_copy_of_an_earlier_moment_of_the_same_holding_is_told_by_the_count_of_its_beats(tmp_path):
    root, backup = tmp_path / "out", tmp_path / "backup"
    service = RecordingService(_config(root))
    session = await service.open_session()
    interrupted = await _interrupted_take(service)
    shutil.copytree(session.session_path, backup)  # a take waits in the copy
    assert (await service.discard_pending(interrupted.episode_id)).disposition is Disposition.DISCARDED
    assert (await service.close()).released
    earlier, left = _lock_file(backup).read_bytes().split(), _lock_file(session.session_path).read_bytes().split()
    # One holder, so one token: only the count says that the copy is of an earlier moment.
    assert earlier[0] == left[0] and earlier[1] != left[1]
    reader = _Reader(root, watch=0.0)
    assert reader.look() == [] and reader.look() == []
    _put_in_place_of(session.session_path, backup)
    assert reader.look() == [interrupted.episode_id]


async def test_a_session_without_a_lock_file_is_never_remembered_though_its_config_reads_and_nothing_waits(
    tmp_path, monkeypatch
):
    root, side = tmp_path / "out", tmp_path / "side"
    quiet = await _kept_only(side / "quiet")
    waiting, _left = await _left_by_a_recorder_that_is_gone(side / "waiting")
    by_hand = root / "by_hand"
    shutil.copytree(quiet.session_path, by_hand)
    _lock_file(by_hand).unlink()
    opened = []
    real_scan = output_scan.scan_session
    monkeypatch.setattr(output_scan, "scan_session", lambda path: opened.append(path.name) or real_scan(path))
    reader = _Reader(root, watch=0.0)
    # Everything that lets a session settle is there but a recorder's word of who held it last.
    assert reader.look() == [] and reader.look() == []
    assert opened == ["by_hand"] * 2 and reader.scan._settled == {}
    _put_in_place_of(by_hand, waiting.session_path)
    _lock_file(by_hand).unlink()
    # Listed as another session's records found here, which is what they are.
    assert reader.look() == ["by_hand/episode_1"]


async def test_a_recorder_that_takes_the_session_while_its_records_are_read_has_it_read_again(
    tmp_path, monkeypatch
):
    root = tmp_path / "out"
    session = await _kept_only(root)
    real_scan = output_scan.scan_session
    acted: list[str] = []

    def read_then_a_recorder_acts(path):
        found = real_scan(path)
        if not acted:
            # Right after the records were read: a recorder opens the session, leaves a take and closes.
            async def a_recorder() -> None:
                again = RecordingService(_config(root))
                await again.open_session(session.session_id)
                acted.append((await _interrupted_take(again)).episode_id)
                assert (await again.close()).released

            worker = threading.Thread(target=lambda: asyncio.run(a_recorder()))
            worker.start()
            worker.join()
        return found

    monkeypatch.setattr(output_scan, "scan_session", read_then_a_recorder_acts)
    reader = _Reader(root, watch=0.0)
    # The look saw the session as it was before the recorder came, and remembers it by what its lock held then.
    assert reader.look() == [] and len(acted) == 1
    assert reader.look() == acted


async def test_a_lock_file_that_is_a_link_is_not_followed_and_its_session_is_never_remembered(
    tmp_path, monkeypatch
):
    root = tmp_path / "out"
    session = await _kept_only(root)
    lock = _lock_file(session.session_path)
    elsewhere = tmp_path / "elsewhere.lock"
    lock.rename(elsewhere)
    lock.symlink_to(elsewhere)
    opened = []
    real_scan = output_scan.scan_session
    monkeypatch.setattr(output_scan, "scan_session", lambda path: opened.append(path.name) or real_scan(path))
    reader = _Reader(root, watch=0.0)
    # A link is nobody's lock file: what it points at is not taken for the word of a recorder of this session.
    assert reader.look() == [] and reader.look() == []
    assert opened == [session.session_id] * 2 and reader.scan._settled == {}
    assert episode_layout.session_lock_value(session.session_path) is None


# --- the station: every name it has had, and sessions that carry none -------------------------


async def test_a_take_left_under_an_earlier_name_of_the_station_is_still_listed(tmp_path):
    root = tmp_path / "out"
    _a, under_old_name = await _left_by_a_recorder_that_is_gone(root, "Bench A")
    _b, theirs = await _left_by_a_recorder_that_is_gone(root, "Cart B")
    renamed = RecordingService(_config(root, "Bench A2"))
    # With only its present name the station would never list what it left before the rename.
    assert renamed.pending_under_output_root() == ()
    listed = renamed.pending_under_output_root(stations=("Bench A2", "Bench A"))
    assert [p.episode_id for p in listed] == [under_old_name.episode_id]
    assert theirs.episode_id not in {p.episode_id for p in listed}


async def test_a_session_that_carries_no_station_name_is_listed_by_a_station_that_has_one(tmp_path):
    """Recorded before the station was given its first name: it is nobody else's."""
    root = tmp_path / "out"
    _n, unnamed = await _left_by_a_recorder_that_is_gone(root, None)
    _a, named = await _left_by_a_recorder_that_is_gone(root, "Bench A")
    assert sorted(p.episode_id for p in _listed(root, "Bench A")) == sorted([unnamed.episode_id, named.episode_id])
    assert [p.episode_id for p in _listed(root, "Cart B")] == [unnamed.episode_id]
    # A recorder with no name lists the sessions that carry none, never a named station's.
    assert [p.episode_id for p in _listed(root, None)] == [unnamed.episode_id]
    assert [p.episode_id for p in _listed(root, "")] == [unnamed.episode_id]


async def test_another_stations_session_is_remembered_as_such_only_once_its_config_was_read(tmp_path, monkeypatch):
    root = tmp_path / "out"
    _a, ours = await _left_by_a_recorder_that_is_gone(root, "Bench A")
    theirs_session, _theirs = await _left_by_a_recorder_that_is_gone(root, "Cart B")
    opened = []
    real_station = output_scan.frozen_station
    monkeypatch.setattr(output_scan, "frozen_station", lambda path: opened.append(path.name) or real_station(path))
    reader = _Reader(root, watch=0.0)
    assert reader.look() == [ours.episode_id] and theirs_session.session_id in opened
    opened.clear()
    assert reader.look() == [ours.episode_id]
    assert theirs_session.session_id not in opened  # its name never changes: it is not opened again


async def test_what_was_settled_for_one_set_of_names_is_not_assumed_for_another(tmp_path):
    root = tmp_path / "out"
    _a, ours = await _left_by_a_recorder_that_is_gone(root, "Bench A")
    _b, theirs = await _left_by_a_recorder_that_is_gone(root, "Cart B")
    reader = _Reader(root, watch=0.0)
    assert reader.look() == [ours.episode_id]
    reader.stations = ("Cart B",)
    assert reader.look() == [theirs.episode_id]
    reader.stations = "Bench A"  # one name may be given by itself
    assert reader.look() == [ours.episode_id]


# --- one unreadable entry breaks nothing ------------------------------------------------------


async def test_an_entry_that_cannot_be_looked_into_is_passed_over_and_logged_once(tmp_path, monkeypatch, caplog):
    root = tmp_path / "out"
    _session, left = await _left_by_a_recorder_that_is_gone(root)
    (root / "lost+found").mkdir()

    def stat(path, *args, **kwargs):
        if "lost+found" in Path(path).parts:
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return os.stat(path, *args, **kwargs)

    # Only the reader's own view of the file system: everything else in the test still sees the folder.
    monkeypatch.setattr(output_scan, "os", SimpleNamespace(scandir=os.scandir, stat=stat))
    reader = _Reader(root, watch=0.0)
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.output_scan"):
        for _ in range(3):
            assert reader.look() == [left.episode_id]
    logged = [r.getMessage() for r in caplog.records if r.name == "isaaccapture.egocap.output_scan"]
    assert logged == [
        "an entry of the recording output cannot be read and is passed over: lost+found (PermissionError)"
    ]
    assert str(root) not in logged[0]


@pytest.mark.skipif(os.geteuid() == 0, reason="the superuser can look into any folder")
async def test_a_folder_this_user_may_not_search_is_passed_over(tmp_path):
    root = tmp_path / "out"
    _session, left = await _left_by_a_recorder_that_is_gone(root)
    closed = root / "lost+found"
    closed.mkdir()
    closed.chmod(0o000)
    try:
        assert [p.episode_id for p in _listed(root)] == [left.episode_id]
    finally:
        closed.chmod(0o700)


async def test_a_session_whose_records_cannot_be_listed_is_passed_over_and_tried_again(tmp_path, monkeypatch):
    root = tmp_path / "out"
    session, left = await _left_by_a_recorder_that_is_gone(root)
    reader = _Reader(root, watch=0.0)
    with monkeypatch.context() as patched:
        patched.setattr(
            output_scan,
            "scan_session",
            lambda path: (_ for _ in ()).throw(PermissionError(errno.EACCES, "Permission denied", str(path))),
        )
        assert reader.look() == []
    # Nothing was concluded from the failed read: the take is found as soon as the session can be read.
    assert reader.look() == [left.episode_id] and left.session_id == session.session_id


def test_an_output_that_cannot_be_listed_has_nothing_left_behind(tmp_path):
    (tmp_path / "out").write_text("a file where the output should be")
    assert _listed(tmp_path / "out") == ()


# --- a record acts only in the session it was written for -------------------------------------


async def test_a_copied_session_directory_is_listed_as_misplaced_and_no_command_acts_on_it(tmp_path, own):
    root = tmp_path / "out"
    session, left = await _left_by_a_recorder_that_is_gone(root)
    copy_name = f"{session.session_id}_copy"
    shutil.copytree(session.session_path, root / copy_name)
    found = {p.episode_id: p for p in _listed(root)}
    # Two rows, each named after the directory its record is in, so that they cannot be mistaken for each other.
    assert sorted(found) == sorted([left.episode_id, f"{copy_name}/episode_1"])
    original, copied = found[left.episode_id], found[f"{copy_name}/episode_1"]
    assert (original.misplaced, original.session_id, original.written_for) == (False, session.session_id, "")
    assert (copied.misplaced, copied.session_id, copied.recoverable) == (True, copy_name, False)
    # The row says which session the record was written for: what the folder is a copy of, or was named.
    assert copied.written_for == session.session_id
    assert copied.pending_path == root / copy_name / "episode_1.pending"
    assert copied.issues == ("written for another session; this session directory was copied or renamed",)
    # Reopening the copy finds nothing it may act on, under either name, and will not record into it.
    before = tree(root)
    on_copy = own(RecordingService(_config(root)))
    await on_copy.open_session(copy_name)
    assert on_copy.pending_episodes() == () and on_copy.retained_rejections() == ()
    for episode_id in (left.episode_id, f"{copy_name}/episode_1"):
        for act in (on_copy.discard_pending, on_copy.recover_episode):
            with pytest.raises(StateError, match="no pending episode"):
                await act(episode_id)
    with pytest.raises(StateError, match="unreadable episode manifests must be resolved first"):
        await on_copy.start_episode("t", "op")
    await on_copy.close()
    assert tree(root) == before
    # The original is still the original's to discard, and the copy's files stay where they are.
    on_original = own(RecordingService(_config(root)))
    await on_original.open_session(session.session_id)
    assert (await on_original.discard_pending(left.episode_id)).disposition is Disposition.DISCARDED
    removed, _added, _modified = changed(before, tree(root))
    assert removed and all(path.startswith(f"{session.session_id}/episode_1.pending/") for path in removed)
    assert (root / copy_name / "episode_1.pending").is_dir()


async def test_a_renamed_session_directory_is_listed_as_misplaced_under_its_new_name(tmp_path):
    root = tmp_path / "out"
    session, _left = await _left_by_a_recorder_that_is_gone(root)
    session.session_path.rename(root / "renamed_by_hand")
    (only,) = _listed(root)
    assert (only.episode_id, only.session_id, only.misplaced) == (
        "renamed_by_hand/episode_1",
        "renamed_by_hand",
        True,
    )
    assert not only.recoverable and only.storage_phase == "WRITING" and only.written_for == session.session_id


async def test_a_resolved_take_of_a_copied_directory_is_not_listed(tmp_path):
    root = tmp_path / "out"
    service = RecordingService(_config(root))
    session = await service.open_session()
    assert (await record(service)).disposition is Disposition.KEPT
    await service.close()
    shutil.copytree(session.session_path, root / "a_copy")
    assert _listed(root) == ()


# --- reading again stays cheap ----------------------------------------------------------------


async def test_reading_again_opens_only_the_sessions_that_hold_something_and_the_ones_that_appeared(
    tmp_path, own, monkeypatch
):
    root = tmp_path / "out"
    for _ in range(3):  # sessions with nothing left to resolve
        settled = RecordingService(_config(root))
        await settled.open_session()
        assert (await record(settled)).disposition is Disposition.KEPT
        await settled.close()
    session, left = await _left_by_a_recorder_that_is_gone(root)
    (root / "Kitchen" / "2026-10-20-09-30-00").mkdir(parents=True)  # a studio folder: not a session
    opened = []
    real_scan = output_scan.scan_session
    monkeypatch.setattr(output_scan, "scan_session", lambda path: opened.append(path.name) or real_scan(path))
    reader = _Reader(root)

    def read(later: float = 0.0):
        opened.clear()
        return reader.look(later), sorted(opened)

    assert read() == ([], [])  # a first look opens no session: it only notes each one's beat
    listed, second = read(WATCH)
    assert listed == [left.episode_id] and len(second) == 4  # the second look reads every session, once
    assert read(1.0) == ([left.episode_id], [session.session_id])  # then only the one that holds something
    # A session that appears later is watched, then read.
    late_session, late = await _left_by_a_recorder_that_is_gone(root)
    assert read(1.0) == ([left.episode_id], [session.session_id])
    listed, looked_at = read(WATCH)
    assert listed == sorted([left.episode_id, late.episode_id])
    assert looked_at == sorted([session.session_id, late_session.session_id])
    # Once a session holds nothing any more it is read one last time and then left alone.
    for held, episode_id in ((session, left.episode_id), (late_session, late.episode_id)):
        resolver = own(RecordingService(_config(root)))
        await resolver.open_session(held.session_id)
        assert (await resolver.discard_pending(episode_id)).disposition is Disposition.DISCARDED
        await resolver.close()
        reader.scan.note_closed(held.session_path)
    assert read() == ([], sorted([session.session_id, late_session.session_id]))
    assert read(60.0) == ([], [])
    # Without a memory of earlier reads, every session is read every time.
    opened.clear()
    assert RecordingService(_config(root)).pending_under_output_root() == ()
    assert len(opened) == 5


async def test_a_take_rejected_for_integrity_in_an_earlier_session_is_no_row_and_lets_the_read_settle(
    tmp_path, monkeypatch
):
    """Every Record-then-Stop with no camera frame leaves one; it stays on disk and costs later reads nothing."""
    root = tmp_path / "out"
    service = RecordingService(_config(root))
    session = await service.open_session()
    rejected = await record(service, NO_CAMERA)
    assert rejected.disposition is Disposition.REJECTED
    await service.close()
    opened = []
    real_scan = output_scan.scan_session
    monkeypatch.setattr(output_scan, "scan_session", lambda path: opened.append(path.name) or real_scan(path))
    reader = _Reader(root, watch=0.0)
    assert reader.look() == [] and opened == [session.session_id]
    assert reader.look() == [] and reader.look() == [] and opened == [session.session_id]
    assert _listed(root) == ()
    # Its data is where it was left.
    assert (session.session_path / "episode_0.pending").is_dir()


async def test_a_session_directory_that_is_removed_is_forgotten(tmp_path):
    root = tmp_path / "out"
    service = RecordingService(_config(root))
    session = await service.open_session()
    assert (await record(service)).disposition is Disposition.KEPT
    await service.close()
    reader = _Reader(root, watch=0.0)
    assert reader.look() == []
    shutil.rmtree(session.session_path)
    assert reader.look() == [] and reader.scan._settled == {} and reader.scan._watches == {}


def test_a_file_named_like_a_sessions_sidecar_is_not_a_session(tmp_path):
    root = tmp_path / "out"
    (root / "odd").mkdir(parents=True)
    (root / "odd" / ".recording").write_text("a file, not a sidecar directory")
    assert _listed(root) == ()


# --- a take rejected for integrity, in the session that recorded it ---------------------------


async def test_a_take_rejected_for_integrity_is_listed_blocks_nothing_and_a_discard_removes_only_its_data(
    tmp_path, own
):
    root = tmp_path / "out"
    service = own(RecordingService(_config(root)))
    session = await service.open_session()
    assert (await record(service)).disposition is Disposition.KEPT
    rejected = await record(service, NO_CAMERA)
    assert rejected.disposition is Disposition.REJECTED and rejected.pending_path.is_dir()
    (listed,) = service.retained_rejections()
    assert (listed.episode_id, listed.storage_phase, listed.recoverable) == (
        rejected.episode_id,
        "REJECTED",
        False,
    )
    assert listed.issues == ("rejected by the integrity check; its data was kept",)
    # It is resolved as far as recording goes: nothing is pending and the next take records.
    assert service.pending_episodes() == () and service.snapshot().phase is RecordingPhase.IDLE
    assert (await record(service)).disposition is Disposition.KEPT
    with pytest.raises(StateError, match="rejected by the integrity check, so it cannot be recovered"):
        await service.recover_episode(rejected.episode_id)
    before = tree(root)
    discarded = await service.discard_pending(rejected.episode_id)
    assert discarded.disposition is Disposition.DISCARDED and discarded.pending_path is None
    removed, added, modified = changed(before, tree(root))
    assert removed and all(path.startswith(f"{session.session_id}/episode_1.pending/") for path in removed)
    assert added == set() and modified == {f"{session.session_id}/.recording/episode_1.json"}
    assert service.retained_rejections() == ()
    manifest = read_manifest(session.session_path / ".recording" / "episode_1.json")
    # The record still says why it was rejected, and now that its data is gone.
    assert (manifest.storage_phase, manifest.quality["outcome"]) == ("DISCARDED", "FAILED")


async def test_a_recorder_that_reopens_the_session_can_still_remove_a_rejected_takes_data(tmp_path, own):
    root = tmp_path / "out"
    service = RecordingService(_config(root))
    session = await service.open_session()
    rejected = await record(service, NO_CAMERA)
    await service.close()
    reopened = own(RecordingService(_config(root)))
    await reopened.open_session(session.session_id)
    assert [p.episode_id for p in reopened.retained_rejections()] == [rejected.episode_id]
    assert reopened.pending_episodes() == ()
    assert (await reopened.discard_pending(rejected.episode_id)).disposition is Disposition.DISCARDED
    assert not (session.session_path / "episode_0.pending").exists()


async def test_a_discard_of_a_rejected_take_that_fails_part_way_keeps_it_listed_and_still_blocks_nothing(
    tmp_path, own, monkeypatch
):
    root = tmp_path / "out"
    service = own(RecordingService(_config(root)))
    session = await service.open_session()
    rejected = await record(service, NO_CAMERA)
    with monkeypatch.context() as patched:
        patched.setattr(
            episode_layout.shutil, "rmtree", lambda *a, **k: (_ for _ in ()).throw(OSError("device error"))
        )
        failed = await service.discard_pending(rejected.episode_id)
    assert failed.disposition is Disposition.RECOVERY_REQUIRED
    (listed,) = service.retained_rejections()
    assert listed.discard_requested and listed.storage_phase == "REJECTED"
    assert listed.issues[-1] == "a discard of this take was started and did not finish"
    assert service.pending_episodes() == ()
    assert (await record(service)).disposition is Disposition.KEPT  # still blocks nothing
    assert (await service.discard_pending(rejected.episode_id)).disposition is Disposition.DISCARDED
    assert not (session.session_path / "episode_0.pending").exists() and service.retained_rejections() == ()


# --- the recorder watches its own beat ----------------------------------------------------------


@pytest.fixture
def short_watch(monkeypatch, fast_beat):
    """A beat every 20 ms, and a holder that counts its beat as missing after 300 ms without one."""
    monkeypatch.setattr(episode_layout, "BEAT_WATCH_SECONDS", 0.3)


async def _until(condition, seconds: float = 5.0) -> None:
    """Wait for ``condition`` without stopping the recorder's event loop."""
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "the condition never came true"
        await asyncio.sleep(0.005)


BEAT_ISSUE = "the session's beat has not been written for"


async def test_a_beat_made_to_fail_is_kept_trying_and_the_recorder_says_its_session_looks_closed(
    tmp_path, own, monkeypatch, short_watch, caplog
):
    root = tmp_path / "out"
    service = own(RecordingService(_config(root)))
    session = await service.open_session()
    assert service.beat_silence() is None and not any(BEAT_ISSUE in issue for issue in service.snapshot().issues)
    real_beat, broken = episode_layout.SessionLock.beat, threading.Event()

    def beat(lock):
        if broken.is_set():
            raise ValueError("nothing a beat expects")  # not an operating-system error
        real_beat(lock)

    monkeypatch.setattr(episode_layout.SessionLock, "beat", beat)
    broken.set()
    with caplog.at_level(logging.ERROR, logger="isaaccapture.egocap.episode_layout"):
        await _until(lambda: service.beat_silence() is not None)
    assert len([r for r in caplog.records if "beat could not be written" in r.getMessage()]) == 1
    (issue,) = [issue for issue in service.snapshot().issues if BEAT_ISSUE in issue]
    assert issue.endswith("another recorder may take this session for one nobody has open")
    # What the reviewer showed: with no beat, a reader the lock does not reach takes the session for closed.
    stopped_at = session_beat(session.session_path)
    await asyncio.sleep(0.1)
    assert session_beat(session.session_path) == stopped_at
    # A take recorded meanwhile is kept, and its record and result say what happened during it.
    result = await record(service)
    assert result.disposition is Disposition.KEPT and impl.BEAT_STOPPED_NOTE in result.issues
    assert impl.BEAT_STOPPED_NOTE in read_manifest(session.session_path / ".recording" / "episode_0.json").issues
    # The thread that beats never ended: once the failure is gone the beat is back, and nothing more is said.
    broken.clear()
    await _until(lambda: service.beat_silence() is None)
    assert session_beat(session.session_path) != stopped_at
    assert not any(BEAT_ISSUE in issue for issue in service.snapshot().issues)
    # A take that begins after the beat is back has nothing to say about it.
    assert (await record(service)).issues == ()


async def test_a_beat_that_hangs_is_known_while_it_hangs_and_noted_on_the_take_it_spanned(
    tmp_path, own, monkeypatch, short_watch
):
    """A stalled disk: one beat's write does not return. The recorder records on, and knows."""
    root = tmp_path / "out"
    service = own(RecordingService(_config(root)))
    session = await service.open_session()
    assert (await record(service)).issues == ()
    real_utime, hanging, let_go = os.utime, threading.Event(), threading.Event()

    def utime(target, *args, **kwargs):
        if not let_go.is_set():
            hanging.set()
            let_go.wait(5.0)
        return real_utime(target, *args, **kwargs)

    episode = await service.start_episode("t", "op")
    monkeypatch.setattr(episode_layout.os, "utime", utime)
    await _until(hanging.is_set)
    await submit_all(service, episode.episode_id, take_samples(seconds=1.0))
    await _until(lambda: service.beat_silence() is not None)
    assert any(BEAT_ISSUE in issue for issue in service.snapshot().issues)
    # The write returns before Stop: the beat is healthy again, and the take still carries what happened.
    let_go.set()
    await _until(lambda: service.beat_silence() is None)
    result = await service.stop_episode(episode.episode_id)
    assert result.disposition is Disposition.KEPT and result.issues == (impl.BEAT_STOPPED_NOTE,)
    assert read_manifest(session.session_path / ".recording" / "episode_1.json").issues == [impl.BEAT_STOPPED_NOTE]
    assert (await record(service)).issues == ()


async def test_a_take_that_is_interrupted_while_the_beat_is_missing_carries_both_notes(
    tmp_path, own, monkeypatch, short_watch
):
    service = own(RecordingService(_config(tmp_path / "out")))
    await service.open_session()
    monkeypatch.setattr(episode_layout.SessionLock, "beat", lambda lock: (_ for _ in ()).throw(KeyError("x")))
    episode = await service.start_episode("t", "op")
    await _until(lambda: service.beat_silence() is not None)
    result = await service.interrupt_episode(episode.episode_id, "the capture pipeline stopped")
    assert result.issues[-2:] == (impl.BEAT_STOPPED_NOTE, "the capture pipeline stopped")


def test_with_no_session_open_there_is_no_beat_to_miss(tmp_path):
    service = RecordingService(_config(tmp_path / "out"))
    assert service.beat_silence() is None and service.snapshot().issues == ()


# --- what the recorder notes about the disk, and about a discard it refused -------------------


@pytest.mark.parametrize(
    ("number", "word"),
    [
        (errno.ENOSPC, "full"),
        (errno.EDQUOT, "quota"),
        (errno.EROFS, "read-only"),
        (errno.EACCES, "denied"),
        (errno.EPERM, "denied"),
    ],
)
def test_what_the_disk_refused_is_decided_from_the_error_number_of_a_failure_under_the_output(
    tmp_path, number, word
):
    root = tmp_path / "out"
    inside = str(root / "session_1" / ".recording" / "episode_0.json")
    assert storage_problem(OSError(number, "whatever the system says", inside), root) == word
    # A rename that fails names two files; either one under the output is the output's failure.
    moved = OSError(number, "x", str(tmp_path / "elsewhere"), None, inside)
    assert moved.filename2 == inside and storage_problem(moved, root) == word
    # Also when another failure was raised from it.
    try:
        try:
            raise OSError(number, "x", inside)
        except OSError as cause:
            raise RuntimeError("could not finish") from cause
    except RuntimeError as wrapped:
        assert storage_problem(wrapped, root) == word
    # The output itself counts, and it is found through a link to it.
    assert storage_problem(OSError(number, "x", str(root)), root) == word
    root.mkdir()
    (tmp_path / "link").symlink_to(root, target_is_directory=True)
    assert storage_problem(OSError(number, "x", str(tmp_path / "link" / "session_1")), root) == word


@pytest.mark.parametrize("number", [errno.ENOSPC, errno.EDQUOT, errno.EROFS, errno.EACCES, errno.EPERM])
def test_a_failure_elsewhere_or_one_that_names_no_file_is_not_put_on_the_recordings_disk(tmp_path, number):
    root = tmp_path / "out"
    # A calibration file, an encoder program, a temporary directory: full or forbidden, and not the output.
    for elsewhere in (tmp_path / "calibration" / "head.json", tmp_path / "bin" / "ffmpeg", tmp_path / "outside"):
        assert storage_problem(OSError(number, "x", str(elsewhere)), root) is None
    # A name that only begins like the output's is another directory.
    assert storage_problem(OSError(number, "x", str(tmp_path / "out_of_it" / "file")), root) is None
    # No file name: signalling a process, a socket, anything; nothing says it was the recordings disk.
    assert storage_problem(OSError(number, "x"), root) is None
    assert storage_problem(OSError(number, "x", 7), root) is None  # a descriptor is not a name
    # An error that was only being handled when another failure was raised is not that failure's cause.
    try:
        try:
            raise OSError(number, "x", str(root / "session_1"))
        except OSError:
            raise RuntimeError("the capture source went away")  # noqa: B904 - the point: no cause is given
    except RuntimeError as unrelated:
        assert unrelated.__context__ is not None and storage_problem(unrelated, root) is None


def test_a_failure_that_only_says_the_disk_is_full_is_not_taken_for_one(tmp_path):
    inside = str(tmp_path / "session_1")
    assert storage_problem(OSError(errno.EIO, "No space left on device", inside), tmp_path) is None
    assert storage_problem(RuntimeError("[Errno 28] No space left on device"), tmp_path) is None
    assert storage_problem(OSError("no number at all"), tmp_path) is None
    assert storage_problem(None, tmp_path) is None


async def test_a_take_that_cannot_be_finished_because_the_disk_is_full_says_so_in_its_note(
    tmp_path, own, monkeypatch
):
    root = tmp_path / "out"
    service = own(RecordingService(_config(root)))
    await service.open_session()
    full = OSError(errno.ENOSPC, "No space left on device", str(root / "anywhere"))
    with monkeypatch.context() as patched:
        patched.setattr(native, "finalize_episode_dir", lambda *_: (_ for _ in ()).throw(full))
        result = await record(service)
    assert result.disposition is Disposition.RECOVERY_REQUIRED
    # The recorder's own word comes right after the kind of note, before anything the system said.
    assert result.issues[-1].startswith("checked step failed [storage: full]: ")
    assert (await service.recover_episode(result.episode_id)).disposition is Disposition.KEPT


async def test_a_write_that_fails_during_a_take_is_noted_beside_the_reason_the_take_was_interrupted_for(
    tmp_path, own, monkeypatch
):
    root = tmp_path / "out"
    service = own(RecordingService(_config(root)))
    await service.open_session()

    def no_room(*_args, **_kwargs):
        # As the system raises it when a write finds the disk full: with no file name.
        raise OSError(errno.ENOSPC, "No space left on device")

    # Rows are written every few samples here, so that the write fails while the take is recorded.
    monkeypatch.setattr(episode_store, "FLUSH_ROWS", 4)
    episode = await service.start_episode("t", "op")
    monkeypatch.setattr(zarr.Array, "append", no_room)
    for sample in take_samples(seconds=0.5):
        try:
            service.submit_sample(episode.episode_id, sample)
        except StateError:
            break  # the recorder stopped admitting samples once the write failed
        await asyncio.sleep(0)
    result = await service.interrupt_episode(episode.episode_id, "recording pipeline failed during recording: x")
    assert result.disposition is Disposition.RECOVERY_REQUIRED
    manifest = read_manifest(service.snapshot().session.session_path / ".recording" / "episode_0.json")
    assert manifest.issues[0].startswith("write failed [storage: full]: ")
    assert manifest.issues[-1] == "recording pipeline failed during recording: x"


async def test_a_record_that_cannot_be_written_for_lack_of_room_is_put_on_the_recordings_disk(
    tmp_path, own, monkeypatch
):
    """A full disk as the system reports it at a sync: no file name. The recorder knows which file it wrote."""
    root = tmp_path / "out"
    service = own(RecordingService(_config(root)))
    await service.open_session()
    real_fsync = os.fsync

    def no_room(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patched:
        patched.setattr(episode_layout.os, "fsync", no_room)
        with pytest.raises(OSError) as raised:
            await service.start_episode("t", "op")
    assert os.fsync is real_fsync
    # The take's first record was the file: the failure is the caller's to report, and it says which disk.
    assert Path(raised.value.filename).name == "episode_0.json" and storage_problem(raised.value, root) == "full"
    # Nothing was left half started, and with room again the session records.
    assert service.pending_episodes() == () and (await record(service)).disposition is Disposition.KEPT


@pytest.mark.parametrize(
    ("number", "where"),
    [
        (errno.EACCES, "calibration/head_camera_intrinsics.json"),
        (errno.EACCES, "bin/ffmpeg"),
        (errno.ENOSPC, "scratch/file"),
        (errno.EPERM, None),
    ],
    ids=["a calibration file", "an encoder program", "a temporary directory", "no file at all"],
)
async def test_a_take_that_fails_on_something_outside_the_output_says_nothing_about_the_recordings_disk(
    tmp_path, own, monkeypatch, number, where
):
    root = tmp_path / "out"
    service = own(RecordingService(_config(root)))
    await service.open_session()
    named = () if where is None else (str(tmp_path / where),)
    failure = OSError(number, "whatever the system says", *named)
    with monkeypatch.context() as patched:
        patched.setattr(native, "finalize_episode_dir", lambda *_: (_ for _ in ()).throw(failure))
        result = await record(service)
    assert result.disposition is Disposition.RECOVERY_REQUIRED
    assert result.issues[-1].startswith("checked step failed: ") and "[storage" not in " ".join(result.issues)
    assert (await service.recover_episode(result.episode_id)).disposition is Disposition.KEPT


async def test_a_discard_of_a_take_already_in_its_final_place_is_noted_as_refused_not_as_failed(
    tmp_path, own, monkeypatch
):
    root = tmp_path / "out"
    service = own(RecordingService(_config(root)))
    await service.open_session()
    real_write = impl.write_manifest

    def fail_the_last_checkpoint(session_path, manifest):
        if manifest.storage_phase == "FINALIZED":
            raise OSError("disk full")
        real_write(session_path, manifest)

    monkeypatch.setattr(impl, "write_manifest", fail_the_last_checkpoint)
    result = await record(service)
    monkeypatch.setattr(impl, "write_manifest", real_write)
    refused = await service.discard_pending(result.episode_id)
    assert refused.disposition is Disposition.RECOVERY_REQUIRED
    assert refused.issues[-1] == "discard refused: the take is already in its final place; recover it to finish"
    assert (await service.recover_episode(result.episode_id)).disposition is Disposition.KEPT


async def test_a_discard_of_a_directory_that_is_not_the_takes_own_is_noted_as_refused(tmp_path, own):
    root = tmp_path / "out"
    service = own(RecordingService(_config(root)))
    session = await service.open_session()
    interrupted = await _interrupted_take(service)
    # Its ownership stamp is replaced by another take's: the directory is not this take's to delete.
    stamp = session.session_path / "episode_0.pending" / "zarr.json"
    stamp.write_text(stamp.read_text().replace(interrupted.episode_id, f"{session.session_id}/episode_9"))
    before = tree(root)
    refused = await service.discard_pending(interrupted.episode_id)
    assert refused.disposition is Disposition.RECOVERY_REQUIRED
    assert refused.issues[-1] == "discard refused: the directory under the take's name is not the take's own"
    removed, added, _modified = changed(before, tree(root))
    assert removed == set() and added == set()
    # Put right by hand, the same take is discarded.
    stamp.write_text(stamp.read_text().replace(f"{session.session_id}/episode_9", interrupted.episode_id))
    assert (await service.discard_pending(interrupted.episode_id)).disposition is Disposition.DISCARDED


async def test_a_discard_clears_the_claim_an_interrupted_quarantine_left_in_the_sidecar(
    tmp_path, own, monkeypatch
):
    """Stopped while the quarantine folder was being built, then discarded instead of recovered."""
    root = tmp_path / "out"
    service = own(RecordingService(_config(root)))
    session = await service.open_session()
    real_rename = os.rename

    def stop_before_the_folder_is_put_in_place(source, target, *args, **kwargs):
        if Path(source).name == "quarantine_claim":
            raise OSError(errno.EIO, "input/output error")
        return real_rename(source, target, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(os, "rename", stop_before_the_folder_is_put_in_place)
        # The claim's own tidying does nothing, as if the recorder had died before it.
        patched.setattr(route, "shutil", SimpleNamespace(rmtree=lambda *a, **k: None))
        result = await record(service, take_samples(frozen=True))
    assert result.disposition is Disposition.RECOVERY_REQUIRED
    staging = session.session_path / ".recording" / "quarantine_claim"
    assert (staging / "zarr.json").is_file()
    before = tree(root)
    assert (await service.discard_pending(result.episode_id)).disposition is Disposition.DISCARDED
    assert not staging.exists()
    removed, added, modified = changed(before, tree(root))
    own_files = (f"{session.session_id}/episode_0.pending/", f"{session.session_id}/.recording/quarantine_claim/")
    assert removed and all(path.startswith(own_files) for path in removed) and added == set()
    assert modified == {f"{session.session_id}/.recording/episode_0.json"}


async def test_a_recorder_refuses_to_open_a_session_whose_lock_file_is_a_link_and_writes_nothing(tmp_path):
    root = tmp_path / "out"
    session, _left = await _left_by_a_recorder_that_is_gone(root)
    lock_file = session.session_path / ".recording" / "session.lock"
    elsewhere = tmp_path / "elsewhere.lock"
    lock_file.rename(elsewhere)
    lock_file.symlink_to(elsewhere)
    before = tree(root), elsewhere.read_bytes()
    service = RecordingService(_config(root))
    # A reader does not look through the link, so a recorder holding the session through it would not be seen.
    with pytest.raises(StateError, match="cannot be opened: its lock file is a link"):
        await service.open_session(session.session_id)
    assert (tree(root), elsewhere.read_bytes()) == before
    assert service.snapshot().session is None
    assert (await service.close()).released
    # With an ordinary file back in its place the session opens as before.
    lock_file.unlink()
    elsewhere.rename(lock_file)
    again = RecordingService(_config(root))
    assert (await again.open_session(session.session_id)).session_id == session.session_id
    assert (await again.close()).released
