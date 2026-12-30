# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""``shard.discard()``: abandon an unpublished shard, wait for in-flight work, leave nothing behind."""

from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from data_quality_toolkit.human1m.writer import UsageError, begin_shard, core
from support import (
    MAIN,
    add_episode,
    calibration,
    close,
    encode_episode_videos,
    make_world,
    metadata,
    read_shard,
    timestamps,
    values,
)

N = 4
STAMPS = timestamps(8)
TIMEOUT = 30


def partial(world):
    return world.destination.with_name(world.destination.name + ".partial")


def assert_gone(world):
    assert not world.destination.exists() and not partial(world).exists()


def write_frame(episode, i, on_complete=None):
    frame = episode.begin_frame(i, STAMPS[i])
    for name, value in values(i).items():
        frame.write(name, value)
    frame.end(on_complete=on_complete)


def snapshot(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def in_thread(fn, name=None, *, daemon=True):
    """Run ``fn`` on a thread; return ``(thread, outcome)`` where outcome holds ``error`` once done."""
    outcome = SimpleNamespace(error=None, done=threading.Event())

    def run():
        try:
            fn()
        except BaseException as error:  # noqa: BLE001
            outcome.error = error
        finally:
            outcome.done.set()

    thread = threading.Thread(target=run, name=name, daemon=daemon)
    thread.start()
    return thread, outcome


def park_worker(world, episode):
    """Write frame 0 with an on_complete that parks the writer thread; return ``(entered, gate)`` events."""
    entered, gate = threading.Event(), threading.Event()

    def parked():
        entered.set()
        assert gate.wait(TIMEOUT)

    write_frame(episode, 0, on_complete=parked)
    assert entered.wait(TIMEOUT)
    return entered, gate


# -- basic abandonment and retry ------------------------------------------------------------------------------
def test_discard_then_same_destination_publishes_a_full_shard(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    for i in range(2):
        write_frame(episode, i)
    world.shard.discard()
    assert_gone(world)
    assert world.findings == []

    retry = make_world(tmp_path)
    ep = add_episode(retry, "ep-1", N)
    path = close(retry, ep)
    assert path == retry.destination and not partial(retry).exists()
    assert read_shard(path).data.column("frame_index").to_pylist() == list(range(N))
    assert retry.findings == []


def test_discard_with_open_episode_and_open_frame(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    called = []
    write_frame(episode, 0, on_complete=lambda: called.append(0))
    frame = episode.begin_frame(1, STAMPS[1])
    frame.write("left_hand_mask", 1)
    world.shard.discard()
    assert_gone(world)
    assert world.blocked() == [] and world.rules(None) == []  # an abandoned frame is not a finding
    with pytest.raises(UsageError):
        frame.write("right_hand_mask", 1)
    with pytest.raises(UsageError):
        frame.end()
    assert called in ([], [0])  # frame 0 may have flushed before the discard; nothing after it


def test_discard_with_episodes_already_closed(tmp_path):
    world = make_world(tmp_path)
    first = add_episode(world, "ep-1", N)
    first.end_episode()
    second = world.shard.begin_episode(metadata("ep-2"), calibration())
    entered, gate = park_worker(world, second)
    second.end_episode()  # its verification is queued behind the parked callback
    thread, outcome = in_thread(world.shard.discard)
    assert not outcome.done.wait(0.3)
    gate.set()
    thread.join(TIMEOUT)
    assert outcome.error is None
    assert_gone(world)
    assert world.rules(None) == []  # no verification ran for the cancelled episodes


# -- in-flight work -------------------------------------------------------------------------------------------
def test_discard_waits_for_an_outstanding_callback_and_cancels_queued_frames(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    entered, gate = park_worker(world, episode)
    cancelled = []
    for i in (1, 2, 3):
        write_frame(episode, i, on_complete=lambda i=i: cancelled.append(i))
    thread, outcome = in_thread(world.shard.discard)
    assert not outcome.done.wait(0.3)  # blocked on the parked callback
    assert partial(world).exists()
    gate.set()
    thread.join(TIMEOUT)
    assert outcome.error is None and outcome.done.is_set()
    assert cancelled == []
    assert_gone(world)
    assert world.rules(None) == []


def test_discard_waits_for_an_outstanding_handler_call(tmp_path):
    entered, gate, seen = threading.Event(), threading.Event(), []

    def handler(finding):
        seen.append(finding.code)
        if finding.code == "video.frame_count_mismatch":
            entered.set()
            assert gate.wait(TIMEOUT)

    world = make_world(tmp_path, handler=handler)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    for i in range(N):
        write_frame(episode, i)
    encode_episode_videos(episode, N, submit=False)
    from support import VIEW_IDS

    for video_id in VIEW_IDS:
        episode.submit_video_file(video_id, N + 1)  # verification will report a count mismatch
    episode.end_episode()
    assert entered.wait(TIMEOUT)  # the worker is parked inside the handler
    thread, outcome = in_thread(world.shard.discard)
    assert not outcome.done.wait(0.3)
    gate.set()
    thread.join(TIMEOUT)
    assert outcome.error is None
    assert_gone(world)


# -- cleanup failures -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["leaves_directory", "reports_error"])
def test_cleanup_failure_is_a_finding_and_a_retry_succeeds(tmp_path, monkeypatch, mode):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    write_frame(episode, 0)

    def stuck(path, onexc=None, **_):
        if mode == "reports_error":
            onexc(None, str(path), PermissionError("denied"))

    monkeypatch.setattr(core, "shutil", SimpleNamespace(rmtree=stuck))
    accepted = world.shard.discard()
    assert accepted is False
    (finding,) = world.of(code="shard.discard")
    assert (finding.severity, finding.effect, finding.phase) == ("error", "publication_blocked", "shard_close")
    assert finding.path == partial(world).name
    assert finding.message
    if mode == "reports_error":
        assert "denied" in finding.message
    assert partial(world).is_dir() and not world.destination.exists()

    monkeypatch.undo()
    accepted = world.shard.discard()
    assert accepted is True  # a later attempt may succeed
    assert_gone(world)
    assert len(world.of(code="shard.discard")) == 1
    accepted = world.shard.discard()
    assert accepted is True


# -- idempotence and protection -------------------------------------------------------------------------------
def test_repeated_discard_is_harmless(tmp_path):
    world = make_world(tmp_path)
    world.shard.begin_episode(metadata("ep-1"), calibration())
    for _ in range(3):
        world.shard.discard()
    assert_gone(world)
    assert world.findings == []
    retry = make_world(tmp_path)  # the destination is reusable straight away
    published = close(retry, add_episode(retry, "ep-1", N))
    assert published is not None
    for _ in range(3):
        world.shard.discard()  # the old handle still does nothing, and does not touch the new shard
    assert (retry.destination / "meta" / "info.json").is_file()


def test_discard_after_publication_leaves_the_shard_intact(tmp_path):
    world = make_world(tmp_path)
    published = close(world, add_episode(world, "ep-1", N))
    assert published is not None
    before = snapshot(world.destination)
    for _ in range(3):
        with pytest.raises(UsageError):
            world.shard.discard()
    assert snapshot(world.destination) == before
    assert not partial(world).exists() and world.findings == []


def test_discard_after_a_blocked_end_shard_removes_the_leftover(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    for i in range(N):
        write_frame(episode, i)
    published = close(world, episode)
    assert published is None  # no videos: blocked
    assert partial(world).is_dir()
    world.shard.discard()
    assert_gone(world)
    world.shard.discard()


def test_discard_never_removes_an_unrelated_partial_directory(tmp_path):
    unrelated = tmp_path / "other.partial"
    unrelated.mkdir()
    (unrelated / "keep.txt").write_text("not ours")
    findings = []
    with pytest.raises(UsageError):
        begin_shard(
            tmp_path / "other",
            {"layout": "collection", "fps": 30, "views": [MAIN]},
            on_validation=findings.append,
        )
    assert findings == []
    assert (unrelated / "keep.txt").read_text() == "not ours"
    mine = make_world(tmp_path, name="mine")
    mine.shard.discard()
    assert (unrelated / "keep.txt").read_text() == "not ours"


# -- admission after discard ----------------------------------------------------------------------------------
def test_calls_after_discard_raise_usage_error(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    frame = episode.begin_frame(0, STAMPS[0])
    world.shard.discard()
    with pytest.raises(UsageError):
        world.shard.begin_episode(metadata("ep-2"), calibration())
    with pytest.raises(UsageError):
        world.shard.end_shard()
    with pytest.raises(UsageError):
        episode.begin_frame(0, STAMPS[0])
    with pytest.raises(UsageError):
        episode.reserve_video_path(MAIN)
    with pytest.raises(UsageError):
        episode.submit_video_file(MAIN, 1)
    with pytest.raises(UsageError):
        episode.write_subtask("a", start=0.0, end=1.0, source_id="s")
    with pytest.raises(UsageError):
        episode.end_episode()
    with pytest.raises(UsageError):
        frame.write("left_hand_mask", 1)
    with pytest.raises(UsageError):
        frame.end()
    assert_gone(world)


def test_discard_releases_buffer_slots_and_leaves_no_thread(tmp_path):
    world = make_world(tmp_path, max_open_rows=2)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    entered, gate = park_worker(world, episode)
    write_frame(episode, 1)
    thread, outcome = in_thread(world.shard.discard)
    assert not outcome.done.wait(0.2)
    gate.set()
    thread.join(TIMEOUT)
    assert outcome.error is None
    assert world.shard.unwritten == 0
    assert not world.shard._thread.is_alive()


# -- concurrency with end_shard -------------------------------------------------------------------------------
def test_discard_during_end_shard_waits_and_then_does_nothing(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    entered, gate = threading.Event(), threading.Event()

    def slow_callback():
        entered.set()
        assert gate.wait(TIMEOUT)

    for i in range(N):
        write_frame(episode, i, on_complete=slow_callback if i == 0 else None)
    encode_episode_videos(episode, N)
    episode.end_episode()
    assert entered.wait(TIMEOUT)  # the worker is parked, so end_shard cannot finish before the discard starts
    closer, closed = in_thread(world.shard.end_shard)
    deadline = time.monotonic() + TIMEOUT
    while not world.shard._closed and time.monotonic() < deadline:
        time.sleep(0.001)  # end_shard has taken the close lock and queued the shard close
    assert world.shard._closed
    discarder, discarded = in_thread(world.shard.discard)
    assert not discarded.done.wait(0.3)  # the discard is waiting behind end_shard
    assert not closed.done.is_set()
    gate.set()
    closer.join(TIMEOUT)
    discarder.join(TIMEOUT)
    assert closed.error is None
    assert isinstance(discarded.error, UsageError)  # the shard was published by then
    assert (world.destination / "meta" / "info.json").is_file()
    assert not partial(world).exists()
    assert world.findings == []
    assert read_shard(world.destination).data.num_rows == N


def test_end_shard_after_discard_in_another_thread_is_refused(tmp_path):
    world = make_world(tmp_path)
    world.shard.begin_episode(metadata("ep-1"), calibration()).end_episode()
    discarder, discarded = in_thread(world.shard.discard)
    discarder.join(TIMEOUT)
    assert discarded.error is None
    with pytest.raises(UsageError):
        world.shard.end_shard()
    assert_gone(world)


# -- discard versus a producer call that is in flight ---------------------------------------------------------
def park_inside(monkeypatch, owner, name, *, thread_name="producer"):
    """Patch ``owner.name`` so the thread called ``thread_name`` parks inside it until ``gate`` is set."""
    entered, gate = threading.Event(), threading.Event()
    real = getattr(owner, name)

    def parked(*args, **kwargs):
        if threading.current_thread().name == thread_name and not gate.is_set():
            entered.set()
            assert gate.wait(TIMEOUT)
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, parked)
    return entered, gate


def producer_thread(fn):
    return in_thread(fn, name="producer")


def assert_discard_waits(world, entered, gate, producer_outcome):
    """discard() from another thread stays blocked while the producer call is parked, then completes."""
    assert entered.wait(TIMEOUT)
    thread, outcome = in_thread(world.shard.discard)
    assert not outcome.done.wait(0.4)  # a bounded wait: discard has not returned while the call is in flight
    assert thread.is_alive() and partial(world).exists()
    gate.set()
    thread.join(TIMEOUT)
    assert outcome.done.is_set() and outcome.error is None
    assert producer_outcome.done.wait(TIMEOUT)
    assert not partial(world).exists() and not world.destination.exists()


def assert_producers_refused(world, tmp_path, episode, frame=None):
    queued_before = world.shard._tasks.qsize()
    calls = [
        lambda: world.shard.begin_episode(metadata("ep-9"), calibration()),
        lambda: episode.reserve_video_path(MAIN),
        lambda: episode.submit_video_file(MAIN, 1),
        lambda: episode.write_subtask("a", start=0.0, end=1.0, source_id="s"),
        lambda: episode.begin_frame(0, STAMPS[0]),
        lambda: episode.end_episode(),
        lambda: world.shard.end_shard(),
    ]
    if frame is not None:
        calls += [lambda: frame.write("left_hand_mask", 1), lambda: frame.end()]
    for call in calls:
        with pytest.raises(UsageError):
            call()
    assert world.shard._tasks.qsize() == queued_before
    assert list(tmp_path.iterdir()) == []


def test_discard_waits_for_an_in_flight_frame_write(tmp_path, monkeypatch):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    frame = episode.begin_frame(0, STAMPS[0])
    entered, gate = park_inside(monkeypatch, core.checks, "check_value")
    thread, producer = producer_thread(lambda: frame.write("left_hand_mask", 1))
    assert_discard_waits(world, entered, gate, producer)
    thread.join(TIMEOUT)
    assert producer.error is None  # the in-flight write finished before the discard began
    assert_producers_refused(world, tmp_path, episode, frame)


def test_discard_waits_for_an_in_flight_frame_end(tmp_path, monkeypatch):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    called = []
    frame = episode.begin_frame(0, STAMPS[0])
    for name, value in values(0).items():
        frame.write(name, value)
    entered, gate = park_inside(monkeypatch, core.checks, "check_hand")
    thread, producer = producer_thread(lambda: frame.end(on_complete=lambda: called.append(0)))
    assert_discard_waits(world, entered, gate, producer)
    thread.join(TIMEOUT)
    assert producer.error is None
    assert called in ([], [0])  # the row was queued before the discard: written first or cancelled, never both
    assert_producers_refused(world, tmp_path, episode, frame)


def test_discard_waits_for_an_in_flight_begin_episode(tmp_path, monkeypatch):
    world = make_world(tmp_path)
    entered, gate = park_inside(monkeypatch, core.checks, "check_metadata")
    box = []
    thread, producer = producer_thread(
        lambda: box.append(world.shard.begin_episode(metadata("ep-1"), calibration()))
    )
    assert_discard_waits(world, entered, gate, producer)
    thread.join(TIMEOUT)
    assert producer.error is None and len(box) == 1
    assert_producers_refused(world, tmp_path, box[0])


def test_discard_waits_for_an_in_flight_submit_video_file(tmp_path, monkeypatch):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    path = episode.reserve_video_path(MAIN)
    path.write_bytes(b"x")
    entered, gate = park_inside(monkeypatch, Path, "is_file")
    thread, producer = producer_thread(lambda: episode.submit_video_file(MAIN, 1))
    assert_discard_waits(world, entered, gate, producer)
    thread.join(TIMEOUT)
    assert producer.error is None
    assert_producers_refused(world, tmp_path, episode)


def test_discard_waits_for_an_in_flight_reserve_video_path(tmp_path, monkeypatch):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    entered, gate = park_inside(monkeypatch, Path, "mkdir")
    thread, producer = producer_thread(lambda: episode.reserve_video_path(MAIN))
    assert_discard_waits(world, entered, gate, producer)
    thread.join(TIMEOUT)
    assert producer.error is None
    assert_producers_refused(world, tmp_path, episode)


# -- worker-thread callbacks that call producer APIs while the shard closes -------------------------------------
def test_worker_callback_calling_producer_apis_during_discard_does_not_deadlock(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    entered, gate = threading.Event(), threading.Event()
    frame1 = episode.begin_frame(0, STAMPS[0])
    for name, value in values(0).items():
        frame1.write(name, value)
    attempts: list[type | None] = []

    def callback():
        entered.set()
        assert gate.wait(TIMEOUT)
        for call in (
            lambda: episode.write_subtask("late", start=0.0, end=1.0, source_id="s"),
            lambda: episode.begin_frame(1, STAMPS[1]),
            lambda: world.shard.begin_episode(metadata("ep-2"), calibration()),
        ):
            try:
                call()
                attempts.append(None)
            except UsageError as error:
                attempts.append(type(error))

    frame1.end(on_complete=callback)
    assert entered.wait(TIMEOUT)
    thread, outcome = in_thread(world.shard.discard)
    deadline = time.monotonic() + TIMEOUT
    while not world.shard._cancelled and time.monotonic() < deadline:
        time.sleep(0.005)  # discard has closed admission and is now waiting for the worker
    assert world.shard._cancelled and thread.is_alive()
    gate.set()
    thread.join(TIMEOUT)
    assert not thread.is_alive() and outcome.error is None  # no deadlock
    assert attempts == [UsageError] * 3
    assert episode.subtasks == [] and len(world.shard.episodes) == 1
    assert_gone(world)
    assert list(tmp_path.iterdir()) == []


def test_worker_handler_calling_producer_apis_during_end_shard_does_not_deadlock(tmp_path):
    entered, gate, attempts = threading.Event(), threading.Event(), []
    box = {}

    def handler(finding):
        if finding.code != "video.frame_parity" or gate.is_set():
            return
        entered.set()
        assert gate.wait(TIMEOUT)
        for call in (
            lambda: box["episode"].write_subtask("late", start=0.0, end=1.0, source_id="s"),
            lambda: box["world"].shard.begin_episode(metadata("ep-2"), calibration()),
            lambda: box["episode"].begin_frame(0, STAMPS[0]),
        ):
            try:
                call()
                attempts.append(None)
            except UsageError as error:
                attempts.append(type(error))

    world = make_world(tmp_path, handler=handler)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    box.update(world=world, episode=episode)
    for i in range(N):
        write_frame(episode, i)
    encode_episode_videos(episode, N - 1)  # one image short: verification reports a count mismatch
    episode.end_episode()
    closer, closed = in_thread(world.shard.end_shard)
    assert entered.wait(TIMEOUT)  # the worker is inside the handler while end_shard waits
    gate.set()
    closer.join(TIMEOUT)
    assert not closer.is_alive() and closed.error is None  # no deadlock
    assert attempts == [UsageError] * 3
    assert episode.subtasks == [] and len(world.shard.episodes) == 1
    assert world.destination.exists() is False and partial(world).is_dir()


# -- config and staging edge cases ----------------------------------------------------------------------------
def test_staging_mkdir_failures_propagate_as_os_error(tmp_path, monkeypatch):
    real_mkdir = Path.mkdir

    def failing(self, *args, **kwargs):
        if self.name == "contested.partial":
            winner = self.parent / "contested.partial"
            real_mkdir(winner)  # another process wins the race
            (winner / "theirs.txt").write_text("winner")
            raise FileExistsError(str(self))
        if self.name == "denied.partial":
            raise PermissionError("read-only")
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", failing)
    config = {"layout": "collection", "fps": 30, "views": [MAIN]}
    for name in ("contested", "denied"):  # a lost race and a permission failure are both real OSErrors
        findings = []
        with pytest.raises(OSError) as raised:
            begin_shard(tmp_path / name, config, on_validation=findings.append)
        assert not isinstance(raised.value, UsageError) and findings == []
        assert not (tmp_path / name).exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["contested.partial"]  # no other leftovers
    assert [p.name for p in (tmp_path / "contested.partial").iterdir()] == ["theirs.txt"]
    assert (tmp_path / "contested.partial" / "theirs.txt").read_text() == "winner"


@pytest.mark.parametrize("terminal", ["end_shard", "discard"])
def test_discard_joins_a_terminal_request_after_its_wait_is_interrupted(tmp_path, monkeypatch, terminal):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    _, gate = park_worker(world, episode)
    if terminal == "end_shard":
        episode.end_episode()
    real_put = world.shard._tasks.put

    def interrupt_wait(task):
        if task[0] in ("shard", "discard"):
            event = task[1]
            real_wait = event.wait

            def once(timeout=None):
                event.wait = real_wait
                raise KeyboardInterrupt

            event.wait = once
        real_put(task)

    with monkeypatch.context() as patch:
        patch.setattr(world.shard._tasks, "put", interrupt_wait)
        with pytest.raises(KeyboardInterrupt):
            getattr(world.shard, terminal)()
    thread, outcome = in_thread(world.shard.discard, daemon=True)
    gate.set()
    thread.join(5)
    assert outcome.done.is_set(), "recovery queued a second terminal request behind an exiting worker"
    assert outcome.error is None
    assert_gone(world)
    assert not world.shard._thread.is_alive() and not world.shard._verifier.is_alive()


def test_interrupted_discard_cannot_remove_a_successor_reservation(tmp_path, monkeypatch):
    world = make_world(tmp_path)
    real_put = world.shard._tasks.put

    def interrupt_after_cleanup(task):
        if task[0] == "discard":
            event = task[1]
            real_wait = event.wait

            def once(timeout=None):
                event.wait = real_wait
                assert real_wait(TIMEOUT)
                raise KeyboardInterrupt

            event.wait = once
        real_put(task)

    with monkeypatch.context() as patch:
        patch.setattr(world.shard._tasks, "put", interrupt_after_cleanup)
        with pytest.raises(KeyboardInterrupt):
            world.shard.discard()
    world.shard._thread.join(TIMEOUT)
    successor = make_world(tmp_path)
    sentinel = partial(successor) / "keep.bin"
    sentinel.write_bytes(b"successor recording")
    try:
        result = world.shard.discard()
        assert result is True
        assert sentinel.read_bytes() == b"successor recording"
        assert successor.shard._thread.is_alive() and successor.shard._verifier.is_alive()
    finally:
        successor.shard.discard()


def test_a_retried_discard_leaves_a_later_reservation_of_the_same_path_alone(tmp_path, monkeypatch):
    world = make_world(tmp_path)
    monkeypatch.setattr(
        core,
        "shutil",
        SimpleNamespace(rmtree=lambda path, onexc=None, **_: onexc(None, str(path), OSError("busy"))),
    )
    result = world.shard.discard()
    assert result is False  # reported as a shard.discard finding
    monkeypatch.undo()
    shutil.rmtree(
        partial(world)
    )  # an operator removes the remnant, and another writer reserves the same destination
    successor = make_world(tmp_path)
    sentinel = partial(successor) / "keep.bin"
    sentinel.write_bytes(b"successor recording")
    try:
        result = world.shard.discard()
        assert result is True
        assert sentinel.read_bytes() == b"successor recording"
    finally:
        successor.shard.discard()


def test_a_retried_discard_of_a_tree_that_is_already_gone_succeeds(tmp_path, monkeypatch):
    world = make_world(tmp_path)
    monkeypatch.setattr(
        core,
        "shutil",
        SimpleNamespace(rmtree=lambda path, onexc=None, **_: onexc(None, str(path), OSError("busy"))),
    )
    result = world.shard.discard()
    assert result is False  # reported as a shard.discard finding
    monkeypatch.undo()
    shutil.rmtree(partial(world))
    result = world.shard.discard()
    assert result is True


def test_a_destination_created_after_open_is_never_replaced_by_publication(tmp_path):
    world = make_world(tmp_path)
    episode = add_episode(world, "ep-1", N)
    world.destination.mkdir()  # an empty directory that appears between open and publication
    close(world, episode)
    (finding,) = world.of(code="shard.publish")
    assert finding.effect == "publication_blocked"
    assert world.destination.is_dir() and not any(world.destination.iterdir())
    assert partial(world).is_dir() and not world.published
    world.shard.discard()
    assert not partial(world).exists() and world.destination.is_dir()
