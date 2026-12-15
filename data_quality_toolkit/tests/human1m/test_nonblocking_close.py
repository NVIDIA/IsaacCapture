# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Nonblocking close: producers never wait for the handler or the rules, completion is signaled once after every
finding, and ``wait_for_validation`` and the boolean results report what a caller waited for.

Every test steps its threads with events; the only timed waits are bounded "has not happened yet" checks.
"""

from __future__ import annotations

import functools
import sys
import threading
import time
from pathlib import Path

import pytest
import support
from data_quality_toolkit.human1m.writer import UsageError, core, tables
from data_quality_toolkit.human1m.writer.validator import backlog as backlog_module
from data_quality_toolkit.human1m.writer.validator.backlog import Backlog
from data_quality_toolkit.human1m.writer.validator.tracking import EpisodeTracking
from support import MAIN, World, calibration, metadata, timestamps

sys.path.insert(0, str(Path(__file__).parent / "validator"))
import vsupport  # noqa: E402
from vsupport import open_world, put_videos  # noqa: E402

TIMEOUT = 30
BRIEF = 0.3  # bounded wait for something that must not have happened yet
STAMPS = timestamps(2400)
BURST = core.MAX_OPEN_ROWS + 50  # more frames than the row buffer holds
LEVELS = ("integrity", "capture", "audit")
TRACKED = ("capture", "audit")


def const_pose(i):
    """Every pose constant, so the capture rules raise freeze and hand-liveness findings."""
    return vsupport.pose(i, camera="const", right="const", left="const")


def worker_names(before):
    return sorted(t.name for t in threading.enumerate() if t.name.startswith("human1m-") and t not in before)


@pytest.fixture(autouse=True)
def no_leaked_threads():
    """A shard a test left open is discarded and no writer thread outlives the test."""
    before = {t for t in threading.enumerate() if t.name.startswith("human1m-")}
    yield
    for world in list(support.ALL_WORLDS):
        shard = world.shard
        if not world.published and (shard._thread.is_alive() or shard._findings.thread is not None):
            try:
                shard.discard()
            except Exception:  # noqa: BLE001 - cleanup only
                pass
    leaked = [t for t in threading.enumerate() if t.name.startswith("human1m-") and t not in before]
    for thread in leaked:
        thread.join(2)
    assert not [t.name for t in leaked if t.is_alive()], "a writer thread outlived its test"


@pytest.fixture
def gates():
    """Events every paused thread waits on; all are released at teardown so a failed test cannot hang."""
    opened: list[threading.Event] = []
    yield opened
    for gate in opened:
        gate.set()


class Gate:
    """A thread parked until ``release``; ``entered`` says the first thread got there."""

    def __init__(self, gates, *, closed=True):
        self.entered = threading.Event()
        self.open = threading.Event()
        if not closed:
            self.open.set()
        gates.append(self.open)

    def pause(self):
        self.entered.set()
        self.open.wait(TIMEOUT)

    def release(self):
        self.open.set()


class Probe:
    """Handler and completion callback of one shard, recording one ordered list of both."""

    def __init__(self, gates, *, pause=False):
        self.log: list[tuple[str, object]] = []
        self.gate = Gate(gates, closed=pause)
        self.done = threading.Event()
        self.threads: set[str] = set()
        self.hook = None

    def handler(self, finding):
        self.threads.add(threading.current_thread().name)
        self.gate.pause()
        self.log.append(("finding", finding))
        if self.hook is not None:
            hook, self.hook = self.hook, None
            hook()

    def complete(self):
        self.log.append(("complete", None))
        self.done.set()

    @property
    def findings(self):
        return [f for kind, f in self.log if kind == "finding"]

    def codes(self, prefix=""):
        return [f.code for f in self.findings if f.code.startswith(prefix)]

    def tracking(self):
        return [(f.code, f.frame_index, f.source_id) for f in self.findings if f.code.startswith("tracking.")]

    @property
    def completions(self):
        return sum(1 for kind, _ in self.log if kind == "complete")


class Counter:
    """Counts per-frame ``on_complete`` calls and signals when the expected number arrived."""

    def __init__(self, expected):
        self.expected = expected
        self.count = 0
        self.done = threading.Event()

    def hit(self):
        self.count += 1
        if self.count == self.expected:
            self.done.set()


class Call:
    """``fn()`` on a helper thread, so a call that must block can be observed without hanging the test."""

    def __init__(self, fn):
        self.done = threading.Event()
        self.result = None
        self.error = None
        self.fn = fn
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            self.result = self.fn()
        except BaseException as error:  # noqa: BLE001
            self.error = error
        finally:
            self.done.set()

    def get(self):
        assert self.done.wait(TIMEOUT), "the call did not return"
        if self.error is not None:
            raise self.error
        return self.result

    def pending(self):
        return not self.done.wait(BRIEF)


def open_probe(tmp_path, level, probe, *, name="shard", handler=True, **cfg) -> World:
    world = open_world(tmp_path, level, name=name, handler=probe.handler if handler else None, **cfg)
    world.findings = probe.findings if handler else world.findings
    return world


def start(world, *, episode_id="ep-1", meta=None):
    """An episode whose missing country raises ``backfill.country`` at once, so a paused handler is entered."""
    return world.shard.begin_episode(meta or metadata(episode_id, country=None), calibration())


def put_frame(episode, i, *, fields=const_pose, on_complete=None, end=True, **end_kwargs):
    """Begin, fill and (by default) end frame ``i``, retrying a full buffer; the open frame when ``end=False``."""
    deadline = time.monotonic() + TIMEOUT
    while True:
        try:
            frame = episode.begin_frame(i, STAMPS[i])
            break
        except BlockingIOError:
            assert time.monotonic() < deadline, "admission never reopened"
            time.sleep(0.0005)
    for name, value in fields(i).items():
        frame.write(name, value)
    return frame.end(on_complete=on_complete, **end_kwargs) if end else frame


def put_frames(episode, count, *, counter=None, first=0, **kwargs):
    for i in range(first, first + count):
        put_frame(episode, i, on_complete=counter.hit if counter else None, **kwargs)


def fail_main_video(episode, count, reason):
    """Every view delivered except the main one, which is reported as failed."""
    put_videos(episode, count, skip=(MAIN,))
    vsupport.put_video(episode, MAIN, count, submit=False)
    episode.submit_video_file(MAIN, failure_reason=reason)


def settle(world):
    """Discard a shard whose publication was blocked, which also ends its delivery thread."""
    if not world.published:
        world.shard.discard()


def tracking_baseline(tmp_path, level, count):
    """The tracking findings a normal run of ``count`` constant frames raises, in order."""
    probe = Probe([])
    world = open_probe(tmp_path, level, probe, name="baseline")
    episode = start(world)
    put_frames(episode, count)
    put_videos(episode, count)
    episode.end_episode()
    world.shard.end_shard()
    settle(world)
    assert probe.tracking(), "the workload must raise tracking findings"
    return probe.tracking()


def pause_tracking(monkeypatch, gates):
    """Park the tracking rules on their first row; ``seen`` records frame indexes in the order observed."""
    gate, seen = Gate(gates), []
    real = EpisodeTracking.observe

    def observe(self, row):
        gate.pause()
        seen.append(row["frame_index"])
        return real(self, row)

    monkeypatch.setattr(EpisodeTracking, "observe", observe)
    return gate, seen


def park_finalize(monkeypatch, gates):
    """Park the verification of every episode until released."""
    gate = Gate(gates)
    real = tables.finalize_episode

    def parked(episode):
        gate.pause()
        return real(episode)

    monkeypatch.setattr(tables, "finalize_episode", parked)
    return gate


def break_writes(monkeypatch, gate=None):
    """Make every row flush fail; with ``gate`` the first flush parks first."""

    def broken(episode, rows):
        if gate is not None:
            gate.pause()
        raise OSError(28, "No space left on device", str(episode.shard.staging / ".rows" / "x.parquet"))

    monkeypatch.setattr(tables, "append_rows", broken)


def assert_completed_once(probe, world):
    """One completion, last in the log; nothing is delivered after it."""
    assert probe.done.wait(TIMEOUT)
    completer = world.shard._completer
    if completer is not None:
        completer.join(TIMEOUT)
    world.shard._await_deliveries()
    assert probe.completions == 1
    assert probe.log[-1][0] == "complete"


# -- 1. a paused handler ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("level", LEVELS)
def test_a_paused_handler_never_delays_producers_or_completion_of_writes(tmp_path, gates, level):
    probe = Probe(gates, pause=True)
    world = open_probe(tmp_path, level, probe)
    episode = start(world)
    assert probe.gate.entered.wait(TIMEOUT)  # the handler is parked inside its first finding

    counter = Counter(BURST)
    put_frames(episode, BURST, counter=counter)
    assert counter.done.wait(TIMEOUT) and counter.count == BURST  # slots were released, callbacks fired
    put_videos(episode, BURST)
    result = episode.end_episode()
    assert result is True
    probe_call = world.shard.end_shard(on_complete=probe.complete)
    assert probe_call is True
    assert not probe.done.wait(BRIEF)  # the findings are not delivered yet, so completion waits

    probe.gate.release()
    assert_completed_once(probe, world)
    assert world.published is not None
    assert probe.threads == {"human1m-findings"}
    assert "backfill.country" in probe.codes()


# -- 2. a paused rule engine -----------------------------------------------------------------------------------
@pytest.mark.parametrize("level", TRACKED)
def test_paused_tracking_never_delays_producers_and_completion_waits(tmp_path, monkeypatch, gates, level):
    expected = tracking_baseline(tmp_path, level, BURST)
    tracker, seen = pause_tracking(monkeypatch, gates)
    probe = Probe(gates)
    world = open_probe(tmp_path, level, probe)
    episode = start(world)

    counter = Counter(BURST)
    put_frames(episode, BURST, counter=counter)
    assert counter.done.wait(TIMEOUT) and counter.count == BURST  # more frames than slots, rules never ran
    assert tracker.entered.wait(TIMEOUT)
    assert probe.tracking() == []
    put_videos(episode, BURST)
    result = episode.end_episode()
    assert result is True
    result = world.shard.end_shard(on_complete=probe.complete)
    assert result is True
    assert not probe.done.wait(BRIEF)

    tracker.release()
    assert_completed_once(probe, world)
    assert probe.tracking() == expected  # every finding arrived, in the order of an unpaused run
    assert seen == list(range(BURST))
    assert max(i for i, (kind, _) in enumerate(probe.log) if kind == "finding") < len(probe.log) - 1
    # The parked tracker holds the first batch (at most one row buffer); everything after it waits in the backlog.
    assert world.shard.validator.peak_backlog >= BURST - core.MAX_OPEN_ROWS
    assert world.published is not None


# -- 3. both gates ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("first", ["handler", "tracker"])
def test_completion_waits_for_both_the_handler_and_the_rules(tmp_path, monkeypatch, gates, first):
    expected = tracking_baseline(tmp_path, "capture", BURST)
    tracker, _ = pause_tracking(monkeypatch, gates)
    probe = Probe(gates, pause=True)
    world = open_probe(tmp_path, "capture", probe)
    episode = start(world)
    assert probe.gate.entered.wait(TIMEOUT)
    put_frames(episode, BURST)
    put_videos(episode, BURST)
    episode.end_episode()
    result = world.shard.end_shard(on_complete=probe.complete)
    assert result is True

    gate_a, gate_b = (probe.gate, tracker) if first == "handler" else (tracker, probe.gate)
    gate_a.release()
    assert not probe.done.wait(BRIEF)
    gate_b.release()
    assert_completed_once(probe, world)
    assert probe.tracking() == expected


# -- 4. the backlog --------------------------------------------------------------------------------------------
def test_a_small_memory_limit_spills_without_losing_or_reordering_rows(tmp_path, monkeypatch, gates):
    expected = tracking_baseline(tmp_path, "capture", BURST)
    monkeypatch.setattr(backlog_module, "MEMORY_ROWS", 8)
    tracker, seen = pause_tracking(monkeypatch, gates)
    probe = Probe(gates)
    world = open_probe(tmp_path, "capture", probe)
    episode = start(world)
    put_frames(episode, BURST)
    assert tracker.entered.wait(TIMEOUT)
    assert (world.shard.staging / ".rows").is_dir()  # the overflow lives under staging
    assert world.shard.validator.peak_backlog > 8  # rows really spilled while the rules were parked
    put_videos(episode, BURST)
    episode.end_episode()
    result = world.shard.end_shard(on_complete=probe.complete)
    assert result is True
    tracker.release()
    assert_completed_once(probe, world)
    assert seen == list(range(BURST))  # every spilled row was read back, in order
    assert probe.tracking() == expected


def test_a_tracking_mark_queued_behind_spilled_rows_is_released_only_after_they_were_consumed(
    tmp_path, monkeypatch, gates
):
    monkeypatch.setattr(backlog_module, "MEMORY_ROWS", 8)
    tracker, seen = pause_tracking(monkeypatch, gates)
    probe = Probe(gates)
    world = open_probe(tmp_path, "capture", probe)
    episode = start(world)
    last = 40
    put_frames(episode, last)
    assert tracker.entered.wait(TIMEOUT)
    waiting = Call(lambda: put_frame(episode, last, wait_for_validation=True))
    assert waiting.pending()
    assert world.shard.validator.peak_backlog > 8  # the mark sits behind spilled rows
    tracker.release()
    assert waiting.get() is True
    assert seen == list(range(last + 1))  # the mark was released after every row before it
    put_videos(episode, last + 1)
    episode.end_episode()
    result = world.shard.end_shard()
    assert result is True


def test_the_default_memory_limit_is_exceeded_without_blocking_producers(tmp_path, monkeypatch, gates):
    count = backlog_module.MEMORY_ROWS + 100
    tracker, seen = pause_tracking(monkeypatch, gates)
    probe = Probe(gates)
    world = open_probe(tmp_path, "capture", probe)
    episode = start(world)
    counter = Counter(count)
    put_frames(episode, count, counter=counter)
    assert counter.done.wait(TIMEOUT)
    assert tracker.entered.wait(TIMEOUT)
    put_videos(episode, count)
    episode.end_episode()
    result = world.shard.end_shard(on_complete=probe.complete)
    assert result is True
    tracker.release()
    assert_completed_once(probe, world)
    assert world.shard.validator.peak_backlog > backlog_module.MEMORY_ROWS
    assert seen == list(range(count))


def test_backlog_keeps_first_in_first_out_order_across_the_spill(tmp_path):
    log = Backlog(tmp_path / "rows", memory_rows=3)
    for n in range(10):
        log.put(n)
    assert len(log) == 10 and log.peak == 10
    assert [log.get() for _ in range(4)] == [0, 1, 2, 3]
    log.put(10)  # a spill is in progress, so a new item queues behind it
    assert [log.get() for _ in range(7)] == [4, 5, 6, 7, 8, 9, 10]
    assert len(log) == 0
    log.release()


def test_backlog_restarts_its_file_once_drained_and_stays_in_memory_below_the_limit(tmp_path):
    log = Backlog(tmp_path / "rows", memory_rows=2)
    for n in range(5):
        log.put({"n": n})
    assert [log.get()["n"] for _ in range(5)] == [0, 1, 2, 3, 4]
    assert log._spilled == 0 and log._write_at == 0 and log._read_at == 0  # the file was reset when emptied
    log.put("a")
    log.put("b")
    assert log._spilled == 0 and len(log._memory) == 2  # below the limit again: nothing on disk
    log.put("c")
    assert [log.get() for _ in range(3)] == ["a", "b", "c"]
    log.release()


def test_backlog_get_waits_for_an_item_and_returns_none_once_closed_and_empty(tmp_path):
    log = Backlog(tmp_path / "rows", memory_rows=2)
    waiting = Call(log.get)
    assert waiting.pending()
    log.put("x")
    assert waiting.get() == "x"
    for n in range(4):
        log.put(n)
    log.close()
    assert [log.get() for _ in range(4)] == [0, 1, 2, 3]  # the consumer finishes what was queued
    assert log.get() is None and log.get() is None
    log.release()
    log.release()  # releasing twice is harmless


def test_backlog_blocked_getter_is_released_by_close(tmp_path):
    log = Backlog(tmp_path / "rows")
    waiting = Call(log.get)
    assert waiting.pending()
    log.close()
    assert waiting.get() is None


# -- 5. a write failure ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("level", LEVELS)
def test_a_write_failure_is_delivered_before_the_single_completion(tmp_path, monkeypatch, gates, level):
    break_writes(monkeypatch)
    probe = Probe(gates)
    world = open_probe(tmp_path, level, probe)
    episode = start(world)
    called = Counter(2)
    put_frames(episode, 2, counter=called)
    episode.end_episode()
    result = world.shard.end_shard(on_complete=probe.complete)
    assert result is True
    assert_completed_once(probe, world)
    failures = [f for f in probe.findings if f.code == "writer.io_failed"]
    assert failures and all(f.effect == "publication_blocked" for f in failures)
    assert called.count == 0  # a failed write never fires the frame callback
    assert world.published is None and not world.destination.exists()
    assert world.destination.with_name("shard.partial").is_dir()


# -- 6. success and a blocked publication ----------------------------------------------------------------------
@pytest.mark.parametrize("level", LEVELS)
def test_success_completes_once_after_its_findings_and_publishes(tmp_path, gates, level):
    probe = Probe(gates)
    world = open_probe(tmp_path, level, probe)
    episode = start(world)
    put_frames(episode, 40)
    put_videos(episode, 40)
    episode.end_episode()
    result = world.shard.end_shard(on_complete=probe.complete)
    assert result is True
    assert_completed_once(probe, world)
    assert world.published is not None and world.destination.is_dir()
    assert not world.destination.with_name("shard.partial").exists()
    assert world.blocked() == [] and "backfill.country" in probe.codes()


@pytest.mark.parametrize("level", LEVELS)
def test_a_blocked_shard_completes_once_after_its_findings_and_is_not_published(tmp_path, gates, level):
    probe = Probe(gates)
    world = open_probe(tmp_path, level, probe)
    episode = start(world)
    put_frames(episode, 40)
    fail_main_video(episode, 40, "camera unplugged")
    episode.end_episode()
    result = world.shard.end_shard(on_complete=probe.complete)
    assert result is True
    assert_completed_once(probe, world)
    assert "video.capture_failed" in probe.codes()
    assert world.published is None and not world.destination.exists()
    assert world.destination.with_name("shard.partial").is_dir()


# -- 7. exact ordering -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("level", LEVELS)
def test_every_finding_precedes_the_one_completion_in_a_single_list(tmp_path, gates, level):
    order: list[str] = []
    done = threading.Event()

    def handler(finding):
        order.append(f"finding:{finding.code}")

    def complete():
        order.append("complete")
        done.set()

    world = open_world(tmp_path, level, handler=handler)
    episode = start(world)
    put_frames(episode, 70)
    put_videos(episode, 69)  # one row more than images: a frame parity finding as well
    episode.end_episode()
    world.shard.end_shard(on_complete=complete)
    assert done.wait(TIMEOUT)
    world.shard._completer.join(TIMEOUT)
    assert order.count("complete") == 1 and order[-1] == "complete"
    assert "finding:video.frame_parity" in order and "finding:backfill.country" in order
    settle(world)


# -- 8. blocking close and misuse ------------------------------------------------------------------------------
def test_blocking_end_shard_returns_only_after_every_finding_was_delivered(tmp_path, gates):
    probe = Probe(gates, pause=True)
    world = open_probe(tmp_path, "capture", probe)
    episode = start(world)
    assert probe.gate.entered.wait(TIMEOUT)
    put_frames(episode, 40)
    put_videos(episode, 40)
    episode.end_episode()
    closing = Call(world.shard.end_shard)
    assert closing.pending()
    probe.gate.release()
    assert closing.get() is True
    assert world.shard._findings.thread is None  # nothing is left to deliver
    assert {"backfill.country", "tracking.freeze"} <= set(probe.codes())


def test_close_calls_from_a_handler_thread_raise_usage_error(tmp_path, gates):
    probe = Probe(gates)
    world = open_probe(tmp_path, "capture", probe, handler=True)
    outcomes: list[object] = []

    def misuse():
        for attempt in (
            world.shard.end_shard,
            world.shard.discard,
            functools.partial(world.shard.end_shard, on_complete=lambda: None),
            functools.partial(world.shard.end_shard, wait_for_validation=False),
            functools.partial(episode.end_episode, wait_for_validation=True),
        ):
            try:
                attempt()
                outcomes.append(None)
            except UsageError as error:
                outcomes.append(error)

    probe.hook = misuse
    episode = start(world)
    assert world.shard._await_deliveries() is None
    assert len(outcomes) == 5 and all(isinstance(o, UsageError) for o in outcomes), outcomes
    put_frames(episode, 40)
    put_videos(episode, 40)
    episode.end_episode()
    result = world.shard.end_shard()
    assert result is True  # the shard was never closed by the refused calls


def test_close_and_wait_from_on_complete_raise_usage_error(tmp_path, gates):
    probe = Probe(gates)
    world = open_probe(tmp_path, "integrity", probe)
    episode = start(world)
    outcomes: list[object] = []

    def completion():
        for attempt in (
            world.shard.end_shard,
            world.shard.discard,
            functools.partial(episode.end_episode, wait_for_validation=True),
            functools.partial(world.shard.end_shard, on_complete=lambda: None, wait_for_validation=True),
        ):
            try:
                attempt()
                outcomes.append(None)
            except UsageError as error:
                outcomes.append(error)
        probe.complete()

    put_frames(episode, 3)
    put_videos(episode, 3)
    episode.end_episode()
    world.shard.end_shard(on_complete=completion)
    assert_completed_once(probe, world)
    assert len(outcomes) == 4 and all(isinstance(o, UsageError) for o in outcomes), outcomes


def test_waiting_from_a_frame_callback_raises_usage_error(tmp_path, gates):
    probe = Probe(gates)
    world = open_probe(tmp_path, "capture", probe)
    episode = start(world)
    outcome: list[object] = []
    callback_done = threading.Event()
    frame = put_frame(episode, 0, end=False)

    def from_the_writer_thread():
        for attempt in (
            functools.partial(frame.end, wait_for_validation=True),
            functools.partial(episode.end_episode, wait_for_validation=True),
            world.shard.end_shard,
        ):
            try:
                attempt()
                outcome.append(None)
            except UsageError as error:
                outcome.append(error)
        callback_done.set()

    result = frame.end(on_complete=from_the_writer_thread)
    assert result is True
    assert callback_done.wait(TIMEOUT)
    assert len(outcome) == 3 and all(isinstance(o, UsageError) for o in outcome), outcome
    put_videos(episode, 1)
    result = episode.end_episode()
    assert result is True
    result = world.shard.end_shard()
    assert result is True  # the refused calls closed nothing


def test_a_non_callable_on_complete_is_refused_without_closing_the_shard(tmp_path, gates):
    world = open_probe(tmp_path, "integrity", Probe(gates), handler=False)
    episode = start(world)
    put_frames(episode, 3)
    put_videos(episode, 3)
    episode.end_episode()
    for bad in (5, "done", object()):
        with pytest.raises(UsageError):
            world.shard.end_shard(on_complete=bad)
    result = world.shard.end_shard()
    assert result is True and world.published is not None


# -- 9. discard and a handler-less shard -----------------------------------------------------------------------
def test_discard_after_a_blocked_end_shard_still_delivers_its_findings(tmp_path, monkeypatch, gates):
    break_writes(monkeypatch)
    probe = Probe(gates)
    world = open_probe(tmp_path, "integrity", probe)
    episode = start(world)
    put_frames(episode, 2)
    episode.end_episode()
    result = world.shard.end_shard(on_complete=probe.complete)
    assert result is True
    assert_completed_once(probe, world)
    assert world.shard._findings.thread is None  # a blocked shard keeps no idle delivery thread

    real, attempts = core.shutil.rmtree, []

    def failing(path, onexc=None, **kwargs):
        if not attempts:
            attempts.append(path)
            return onexc(None, str(path), OSError(13, "Permission denied"))
        return real(path, onexc=onexc, **kwargs)

    monkeypatch.setattr(core.shutil, "rmtree", failing)
    accepted = world.shard.discard()
    assert accepted is False
    assert "shard.discard" in probe.codes()  # delivered by the discard that returned False, after completion
    assert probe.log[-1][1].code == "shard.discard"
    accepted = world.shard.discard()
    assert accepted is True  # the retry succeeds and leaves no delivery thread
    assert world.shard._findings.thread is None
    assert not world.destination.with_name("shard.partial").exists()


@pytest.mark.parametrize("level", LEVELS)
def test_a_shard_without_a_handler_completes_and_has_no_delivery_thread(tmp_path, gates, level):
    before = {t for t in threading.enumerate() if t.name.startswith("human1m-")}
    done = threading.Event()
    world = open_probe(tmp_path, level, Probe(gates), handler=False)
    assert world.shard._findings.thread is None
    episode = start(world)
    put_frames(episode, 40)
    put_videos(episode, 40)
    episode.end_episode()
    assert "human1m-findings" not in worker_names(before)
    result = world.shard.end_shard(on_complete=done.set)
    assert result is True
    assert done.wait(TIMEOUT)
    world.shard._completer.join(TIMEOUT)
    assert world.published is not None


# -- 10. thread inventory --------------------------------------------------------------------------------------
@pytest.mark.parametrize("handler", [True, False])
@pytest.mark.parametrize("level", LEVELS)
def test_each_level_runs_exactly_its_threads_and_they_end_with_the_shard(tmp_path, gates, level, handler):
    before = {t for t in threading.enumerate() if t.name.startswith("human1m-")}
    world = open_probe(tmp_path, level, Probe(gates), handler=handler)
    expected = ["human1m-verify", "human1m-writer"]
    if handler:
        expected.append("human1m-findings")
    if level != "integrity":
        expected += ["human1m-validator", "human1m-validator-monitor", "human1m-validator-tracking"]
    assert worker_names(before) == sorted(expected)
    episode = start(world)
    put_frames(episode, 5)
    put_videos(episode, 5)
    episode.end_episode()
    world.shard.end_shard()
    assert worker_names(before) == []


# -- 11. waiting and results -----------------------------------------------------------------------------------
def freeze_frame(tmp_path):
    """The frame at which constant poses first raise ``tracking.freeze``."""
    return next(
        frame for code, frame, _ in tracking_baseline(tmp_path, "capture", 60) if code == "tracking.freeze"
    )


def test_waiting_on_a_frame_returns_after_its_tracking_finding_reached_the_handler(tmp_path, gates):
    at = freeze_frame(tmp_path)
    probe = Probe(gates)
    world = open_probe(tmp_path, "capture", probe)
    episode = start(world)
    put_frames(episode, at)
    assert put_frame(episode, at, wait_for_validation=True) is True  # a warning never makes it False
    assert ("tracking.freeze", at) in [(f.code, f.frame_index) for f in probe.findings]
    put_videos(episode, at + 1)
    episode.end_episode()
    result = world.shard.end_shard()
    assert result is True


def test_waiting_on_a_frame_blocks_while_the_rules_are_paused(tmp_path, monkeypatch, gates):
    at = freeze_frame(tmp_path)
    tracker, _ = pause_tracking(monkeypatch, gates)
    probe = Probe(gates)
    world = open_probe(tmp_path, "capture", probe)
    episode = start(world)
    put_frames(episode, at)
    waiting = Call(lambda: put_frame(episode, at, wait_for_validation=True))
    assert tracker.entered.wait(TIMEOUT) and waiting.pending()
    tracker.release()
    assert waiting.get() is True
    assert ("tracking.freeze", at) in [(f.code, f.frame_index) for f in probe.findings]
    put_videos(episode, at + 1)
    episode.end_episode()
    result = world.shard.end_shard()
    assert result is True


def test_waiting_on_a_frame_blocks_while_the_handler_is_paused(tmp_path, gates):
    at = freeze_frame(tmp_path)
    probe = Probe(gates, pause=True)
    world = open_probe(tmp_path, "capture", probe)
    episode = start(world)
    assert probe.gate.entered.wait(TIMEOUT)
    put_frames(episode, at)
    waiting = Call(lambda: put_frame(episode, at, wait_for_validation=True))
    assert waiting.pending()  # the finding is stored but the handler has not taken it
    probe.gate.release()
    assert waiting.get() is True
    assert ("tracking.freeze", at) in [(f.code, f.frame_index) for f in probe.findings]
    put_videos(episode, at + 1)
    episode.end_episode()
    result = world.shard.end_shard()
    assert result is True


@pytest.mark.parametrize("paused", [False, True])
def test_waiting_on_a_frame_at_integrity_returns_once_the_row_is_flushed(tmp_path, gates, paused):
    probe = Probe(gates, pause=paused)
    world = open_probe(tmp_path, "integrity", probe)
    episode = start(world)
    flushed = threading.Event()
    if paused:
        assert probe.gate.entered.wait(TIMEOUT)
    waiting = Call(lambda: put_frame(episode, 0, on_complete=flushed.set, wait_for_validation=True))
    if paused:
        assert waiting.pending()  # a finding is still undelivered
        probe.gate.release()
    assert waiting.get() is True
    assert flushed.is_set()  # the row group was written before the wait ended
    put_videos(episode, 1)
    episode.end_episode()
    result = world.shard.end_shard()
    assert result is True


def test_waiting_on_a_frame_returns_false_when_its_row_could_not_be_written(tmp_path, monkeypatch, gates):
    break_writes(monkeypatch)
    probe = Probe(gates)
    world = open_probe(tmp_path, "capture", probe)
    episode = start(world)
    assert put_frame(episode, 0, wait_for_validation=True) is False
    assert [f.frame_index for f in probe.findings if f.code == "writer.io_failed"] == [0]
    episode.end_episode()
    result = world.shard.end_shard()
    assert result is False


def test_waiting_on_a_later_frame_of_a_failed_batch_returns_false(tmp_path, monkeypatch, gates):
    flush = Gate(gates)
    break_writes(monkeypatch, flush)
    probe = Probe(gates)
    world = open_probe(tmp_path, "integrity", probe)
    episode = start(world)
    put_frame(episode, 0)
    assert flush.entered.wait(TIMEOUT)  # frame 0 alone is in the parked flush
    put_frame(episode, 1)
    waiting = Call(lambda: put_frame(episode, 2, wait_for_validation=True))
    assert waiting.pending()
    flush.release()  # frames 1 and 2 are then flushed as one failing batch
    assert waiting.get() is False


def test_a_refused_frame_end_returns_false_before_any_wait(tmp_path, gates):
    probe = Probe(gates, pause=True)
    world = open_probe(tmp_path, "capture", probe)
    episode = start(world)
    assert probe.gate.entered.wait(TIMEOUT)  # a wait would now block on the paused handler
    frame = episode.begin_frame(0, STAMPS[0])
    call = Call(lambda: frame.end(wait_for_validation=True))  # no field was written
    assert call.done.wait(TIMEOUT)  # it did not wait on the paused handler
    assert call.error is None and call.result is False
    assert not frame._finished  # the frame stays open
    probe.gate.release()


def test_end_episode_default_returns_before_the_close_findings(tmp_path, monkeypatch, gates):
    verify = park_finalize(monkeypatch, gates)
    probe = Probe(gates)
    world = open_probe(tmp_path, "integrity", probe)
    episode = start(world)
    put_frames(episode, 6)
    put_videos(episode, 5)
    result = episode.end_episode()
    assert result is True
    assert verify.entered.wait(TIMEOUT)
    world.shard._await_deliveries()
    assert "video.frame_parity" not in probe.codes()
    verify.release()
    result = world.shard.end_shard()
    assert result is False
    assert "video.frame_parity" in probe.codes()


def test_end_episode_waiting_returns_only_after_its_close_findings_and_reports_a_block(
    tmp_path, monkeypatch, gates
):
    verify = park_finalize(monkeypatch, gates)
    probe = Probe(gates)
    world = open_probe(tmp_path, "integrity", probe)
    episode = start(world)
    put_frames(episode, 6)
    put_videos(episode, 5)
    waiting = Call(lambda: episode.end_episode(wait_for_validation=True))
    assert verify.entered.wait(TIMEOUT) and waiting.pending()
    verify.release()
    assert waiting.get() is False  # frame parity blocks publication
    assert "video.frame_parity" in probe.codes()
    result = world.shard.end_shard()
    assert result is False


def test_end_episode_waiting_returns_false_for_a_failed_video(tmp_path, gates):
    probe = Probe(gates)
    world = open_probe(tmp_path, "capture", probe)
    episode = start(world)
    put_frames(episode, 6)
    fail_main_video(episode, 6, "lens cap on")
    result = episode.end_episode(wait_for_validation=True)
    assert result is False
    assert "video.capture_failed" in probe.codes()
    result = world.shard.end_shard()
    assert result is False


@pytest.mark.parametrize("level", LEVELS)
def test_end_episode_waiting_returns_true_for_a_clean_episode_with_warnings(tmp_path, gates, level):
    probe = Probe(gates)
    world = open_probe(tmp_path, level, probe)
    episode = start(world)
    put_frames(episode, 40)
    put_videos(episode, 40)
    result = episode.end_episode(wait_for_validation=True)
    assert result is True
    assert "backfill.country" in probe.codes() and world.blocked() == []
    if level != "integrity":
        assert "tracking.freeze" in probe.codes()  # the rules finished before the wait returned
    result = world.shard.end_shard()
    assert result is True


@pytest.mark.parametrize("level", TRACKED)
def test_end_episode_waiting_waits_for_the_paused_rules(tmp_path, monkeypatch, gates, level):
    expected = tracking_baseline(tmp_path, level, 40)
    tracker, _ = pause_tracking(monkeypatch, gates)
    probe = Probe(gates)
    world = open_probe(tmp_path, level, probe)
    episode = start(world)
    put_frames(episode, 40)
    put_videos(episode, 40)
    waiting = Call(lambda: episode.end_episode(wait_for_validation=True))
    assert tracker.entered.wait(TIMEOUT) and waiting.pending()
    tracker.release()
    assert waiting.get() is True
    assert probe.tracking() == expected
    result = world.shard.end_shard()
    assert result is True


@pytest.mark.parametrize("level", LEVELS)
def test_end_shard_result_is_true_when_published_and_false_when_blocked(tmp_path, gates, level):
    good = open_probe(tmp_path, level, Probe(gates), name="good")
    episode = start(good)
    put_frames(episode, 6)
    put_videos(episode, 6)
    episode.end_episode()
    result = good.shard.end_shard()
    assert result is True and good.published is not None

    bad = open_probe(tmp_path, level, Probe(gates), name="bad")
    episode = start(bad)
    put_frames(episode, 6)
    put_videos(episode, 5)
    episode.end_episode()
    result = bad.shard.end_shard()
    assert result is False and bad.published is None
    settle(bad)


def test_end_shard_without_waiting_returns_at_once_and_still_publishes(tmp_path, monkeypatch, gates):
    verify = park_finalize(monkeypatch, gates)
    world = open_probe(tmp_path, "capture", Probe(gates))
    episode = start(world)
    put_frames(episode, 40)
    put_videos(episode, 40)
    episode.end_episode()
    assert verify.entered.wait(TIMEOUT)
    result = world.shard.end_shard(wait_for_validation=False)
    assert result is True  # verification is still parked
    assert world.published is None
    with pytest.raises(UsageError):
        world.shard.end_shard()  # admission is closed
    verify.release()
    assert vsupport.wait_for(lambda: world.published is not None, TIMEOUT)


@pytest.mark.parametrize("blocked", [False, True])
def test_end_shard_with_on_complete_and_waiting_has_called_back_by_return(tmp_path, gates, blocked):
    probe = Probe(gates)
    world = open_probe(tmp_path, "capture", probe)
    episode = start(world)
    put_frames(episode, 40)
    put_videos(episode, 39 if blocked else 40)
    episode.end_episode()
    outcome = world.shard.end_shard(on_complete=probe.complete, wait_for_validation=True)
    assert probe.done.is_set() and probe.completions == 1  # no waiting needed after the return
    assert probe.log[-1][0] == "complete"
    assert outcome is (not blocked)
    settle(world)


def test_end_shard_with_on_complete_and_no_waiting_defaults_to_background(tmp_path, monkeypatch, gates):
    verify = park_finalize(monkeypatch, gates)
    probe = Probe(gates)
    world = open_probe(tmp_path, "integrity", probe)
    episode = start(world)
    put_frames(episode, 3)
    put_videos(episode, 3)
    episode.end_episode()
    result = world.shard.end_shard(on_complete=probe.complete)
    assert result is True
    assert not probe.done.is_set()
    verify.release()
    assert_completed_once(probe, world)


def test_discard_releases_a_waiting_frame_and_it_returns_false(tmp_path, monkeypatch, gates):
    tracker, _ = pause_tracking(monkeypatch, gates)
    probe = Probe(gates)
    world = open_probe(tmp_path, "capture", probe)
    episode = start(world)
    waiting = Call(lambda: put_frame(episode, 0, wait_for_validation=True))
    assert tracker.entered.wait(TIMEOUT) and waiting.pending()
    discarding = Call(world.shard.discard)  # stops the rules, which are parked, so it blocks until released
    assert waiting.get() is False  # released by the discard request itself
    assert discarding.pending()
    tracker.release()
    discarding.get()
    assert not world.destination.with_name("shard.partial").exists()


def test_discard_releases_a_waiting_episode_and_it_returns_false(tmp_path, monkeypatch, gates):
    verify = park_finalize(monkeypatch, gates)
    probe = Probe(gates)
    world = open_probe(tmp_path, "integrity", probe)
    episode = start(world)
    put_frames(episode, 3)
    put_videos(episode, 3)
    waiting = Call(lambda: episode.end_episode(wait_for_validation=True))
    assert verify.entered.wait(TIMEOUT) and waiting.pending()
    discarding = Call(world.shard.discard)
    assert waiting.get() is False
    verify.release()
    discarding.get()


# -- 12. a tracking rule that raises ---------------------------------------------------------------------------
def fail_tracking_on(monkeypatch, frame_index):
    """Make the tracking rules raise on one frame; ``seen`` records every frame that reached them."""
    real = EpisodeTracking.observe
    seen = []

    def observe(self, row):
        seen.append(row["frame_index"])
        if row["frame_index"] == frame_index:
            raise RuntimeError("tracking exploded")
        return real(self, row)

    monkeypatch.setattr(EpisodeTracking, "observe", observe)
    return seen


def assert_tracking_failure_is_blocking(world, frame_index=0):
    (finding,) = world.of(code="writer.io_failed")
    assert (finding.severity, finding.effect, finding.phase) == ("error", "publication_blocked", "observation")
    assert (finding.episode_index, finding.frame_index) == (0, frame_index)
    assert finding.message == "tracking rules failed: RuntimeError: tracking exploded"


@pytest.mark.parametrize("level", TRACKED)
def test_a_tracking_rule_that_raises_blocks_the_shard_when_its_frame_was_waited_on(tmp_path, monkeypatch, level):
    seen = fail_tracking_on(monkeypatch, 0)
    world = open_world(tmp_path, level)
    episode = start(world)
    assert put_frame(episode, 0, wait_for_validation=True) is False  # the waiter learns of the failure
    put_frames(episode, 4, first=1)  # the tracking thread keeps running: later frames still validate
    assert put_frame(episode, 5, wait_for_validation=True) is True
    put_videos(episode, 6)  # one image per frame in every view
    result = episode.end_episode(wait_for_validation=True)
    assert result is False
    result = world.shard.end_shard()
    assert result is False
    assert world.published is None and not world.destination.exists()
    assert world.destination.with_name("shard.partial").is_dir()
    assert_tracking_failure_is_blocking(world)
    assert seen == list(range(6)) and "shard.incomplete" in world.blocked()
    settle(world)


@pytest.mark.parametrize("level", TRACKED)
def test_a_tracking_rule_that_raises_blocks_the_shard_with_no_one_waiting(tmp_path, monkeypatch, level):
    seen = fail_tracking_on(monkeypatch, 0)
    world = open_world(tmp_path, level)
    episode = start(world)
    assert put_frame(episode, 0) is True  # nobody waits, so the failure cannot reach this return value
    put_frames(episode, 4, first=1)
    put_videos(episode, 5)
    result = episode.end_episode(wait_for_validation=True)
    assert result is False
    result = world.shard.end_shard()
    assert result is False
    assert world.published is None and not world.destination.exists()
    assert_tracking_failure_is_blocking(world)
    assert seen == list(range(5))
    settle(world)


@pytest.mark.parametrize("level", TRACKED)
def test_a_tracking_rule_that_raises_on_a_later_frame_blocks_only_through_that_frame(tmp_path, monkeypatch, level):
    fail_tracking_on(monkeypatch, 3)
    world = open_world(tmp_path, level)
    episode = start(world)
    put_frames(episode, 3)
    assert put_frame(episode, 3, wait_for_validation=True) is False
    assert put_frame(episode, 4, wait_for_validation=True) is True
    put_videos(episode, 5)
    result = episode.end_episode()
    assert result is True  # the immediate check passed; the block shows when waiting
    result = world.shard.end_shard()
    assert result is False
    assert_tracking_failure_is_blocking(world, 3)
    settle(world)


# -- 13. one hand-off item per flushed row batch ----------------------------------------------------------------
def test_the_tracking_thread_gets_one_backlog_item_per_flushed_batch(tmp_path, monkeypatch, gates):
    handoffs = []
    real_put = Backlog.put

    def spy(self, item, weight=1):
        if isinstance(item, tuple) and item[0] == 0 and isinstance(item[1], list):
            handoffs.append((len(item[1]), weight))
        return real_put(self, item, weight)

    monkeypatch.setattr(Backlog, "put", spy)
    flush, real_append = Gate(gates), tables.append_rows

    def parked(episode, rows):
        if not flush.entered.is_set():
            flush.pause()
        return real_append(episode, rows)

    monkeypatch.setattr(tables, "append_rows", parked)
    validated = []
    probe = Probe(gates)
    world = open_probe(tmp_path, "capture", probe)
    real_validated = world.shard._frame_validated
    monkeypatch.setattr(
        world.shard,
        "_frame_validated",
        lambda index, frame: (validated.append((index, frame)), real_validated(index, frame))[1],
    )
    episode = start(world)
    put_frame(episode, 0)
    assert flush.entered.wait(TIMEOUT)  # frame 0 alone is in the parked flush
    put_frames(episode, 3, first=1)
    waiting = Call(lambda: put_frame(episode, 4, wait_for_validation=True))
    assert waiting.pending()
    flush.release()  # frames 1-4 are flushed as one batch
    assert waiting.get() is True
    assert handoffs == [(1, 1), (4, 4)]  # one item per batch, weighing its rows
    put_videos(episode, 5)
    result = episode.end_episode(wait_for_validation=True)
    assert result is True
    result = world.shard.end_shard()
    assert result is True
    assert sorted(validated) == [(0, i) for i in range(5)]  # every row was still signaled to its waiter
    assert world.shard.validator.peak_backlog >= 1


# -- 14. a failed shard keeps no idle delivery thread -----------------------------------------------------------
def findings_threads():
    return [t for t in threading.enumerate() if t.name == "human1m-findings" and t.is_alive()]


@pytest.mark.parametrize("level", LEVELS)
def test_a_blocked_shard_leaves_no_delivery_thread_without_discard_and_a_late_finding_is_delivered(
    tmp_path, monkeypatch, level
):
    before = set(findings_threads())
    world = open_world(tmp_path, level)
    episode = start(world)
    put_frames(episode, 5)
    fail_main_video(episode, 5, "encoder died")
    episode.end_episode()
    result = world.shard.end_shard()
    assert result is False
    assert [t for t in findings_threads() if t not in before] == []  # no discard() was ever called
    assert world.shard._findings.thread is None and "video.capture_failed" in world.rules()
    delivered = len(world.settle())

    real = core.shutil.rmtree
    attempts = []

    def failing(path, onexc=None, **kwargs):
        if not attempts:
            attempts.append(path)
            return onexc(None, str(path), OSError(13, "Permission denied"))
        return real(path, onexc=onexc, **kwargs)

    monkeypatch.setattr(core.shutil, "rmtree", failing)
    accepted = world.shard.discard()
    assert accepted is False
    assert [f.code for f in world.settle()[delivered:]] == ["shard.discard"]  # a new thread delivered it
    result = world.shard.discard()
    assert result is True
    assert [t for t in findings_threads() if t not in before] == []
    assert not world.destination.with_name("shard.partial").exists()


# -- 15. a lost finding blocks publication ----------------------------------------------------------------------
def test_a_lost_finding_blocks_publication_of_an_otherwise_good_shard(tmp_path, monkeypatch):
    world = open_world(tmp_path, "integrity")
    backlog = world.shard._findings._backlog

    def broken(item, weight=1):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(backlog, "put", broken)
        episode = start(world)  # the country backfill warning cannot be queued
    assert world.shard._findings.lost == 1
    put_frames(episode, 5)
    put_videos(episode, 5)
    result = episode.end_episode()
    assert result is True
    result = world.shard.end_shard(wait_for_validation=True)
    assert result is False
    assert world.shard.published is False and not world.destination.exists()
    blocking = [f for f in world.settle() if f.code == "writer.io_failed" and f.effect == "publication_blocked"]
    assert blocking, world.findings
    assert world.destination.with_name("shard.partial").is_dir()
    settle(world)
