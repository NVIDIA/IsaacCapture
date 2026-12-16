# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The weighted ``Backlog`` and the findings ``Dispatcher`` built on it, and what a lost finding does to a shard.

Threads are stepped with events; the only timed waits are bounded checks that something has not happened yet.
"""

from __future__ import annotations

import logging
import threading
from types import SimpleNamespace

import pytest
from data_quality_toolkit.human1m.writer import delivery
from data_quality_toolkit.human1m.writer.delivery import Dispatcher
from data_quality_toolkit.human1m.writer.validator.backlog import Backlog
from support import calibration, make_world, metadata, timestamps, values

TIMEOUT = 30
BRIEF = 0.3


def finding(n):
    return SimpleNamespace(code=f"f{n}", n=n)


class Held:
    """A handler that records what it received and parks every call until ``release``."""

    def __init__(self, *, parked=True):
        self.received: list[int] = []
        self.entered = threading.Event()
        self.gate = threading.Event()
        if not parked:
            self.gate.set()

    def __call__(self, item):
        self.entered.set()
        assert self.gate.wait(TIMEOUT)
        self.received.append(item.n)

    def release(self):
        self.gate.set()


@pytest.fixture
def dispatchers():
    """Every dispatcher a test made is stopped and every parked handler released at teardown."""
    made, held = [], []
    yield made, held
    for h in held:
        h.release()
    for d in made:
        d.stop()
        assert d.thread is None or not d.thread.is_alive()


def make(dispatchers, handler=None, **kwargs):
    made, held = dispatchers
    handler = handler if handler is not None else Held()
    if isinstance(handler, Held):
        held.append(handler)
    d = Dispatcher(handler, **kwargs)
    made.append(d)
    return d, handler


def in_thread(fn):
    done = threading.Event()
    box = []

    def run():
        box.append(fn())
        done.set()

    threading.Thread(target=run, daemon=True).start()
    return done, box


# -- Backlog weights --------------------------------------------------------------------------------------------
def test_backlog_weights_count_in_len_and_peak(tmp_path):
    log = Backlog(tmp_path / "rows", memory_rows=100)
    log.put("a", weight=3)
    log.put("b")
    log.put("c", weight=5)
    assert len(log) == 9 and log.peak == 9
    assert log.get() == "a" and len(log) == 6
    log.put("d", weight=2)
    assert len(log) == 8 and log.peak == 9  # the peak never drops
    assert [log.get() for _ in range(3)] == ["b", "c", "d"] and len(log) == 0
    log.release()


def test_backlog_spills_when_the_memory_weight_reaches_the_limit(tmp_path):
    log = Backlog(tmp_path / "rows", memory_rows=4)
    log.put("a", weight=2)
    log.put("b", weight=2)  # 2 < 4 at its arrival, so it still stays in memory: the weight is now 4
    assert log._spilled == 0 and log._weight == 4
    log.put("c", weight=1)  # the limit is reached, so this goes to disk
    log.put("d", weight=3)  # a spill is in progress: later items queue behind it
    assert (log._spilled, log._spilled_weight, log._weight) == (2, 4, 4)
    assert len(log) == 8 and log.peak == 8
    assert [log.get() for _ in range(4)] == ["a", "b", "c", "d"]  # first in, first out across memory and disk
    assert len(log) == 0 and log._spilled == 0 and log._spilled_weight == 0
    log.release()


def test_one_heavy_item_does_not_spill_below_the_limit_but_the_next_item_does(tmp_path):
    log = Backlog(tmp_path / "rows", memory_rows=10)
    log.put("heavy", weight=500)  # a batch heavier than the limit is still one in-memory item
    assert log._spilled == 0 and len(log) == 500
    log.put("next")
    assert log._spilled == 1 and log.peak == 501
    assert [log.get(), log.get()] == ["heavy", "next"]
    log.release()


def test_backlog_keeps_fifo_order_when_memory_and_disk_interleave(tmp_path):
    log = Backlog(tmp_path / "rows", memory_rows=3)
    for n in range(8):
        log.put(n, weight=1 + n % 2)
    assert [log.get() for _ in range(3)] == [0, 1, 2]
    for n in range(8, 12):
        log.put(n)
    assert [log.get() for _ in range(9)] == list(range(3, 12))
    assert len(log) == 0
    log.release()


def test_a_failed_spill_raises_and_queues_nothing(tmp_path, monkeypatch):
    log = Backlog(tmp_path / "rows", memory_rows=1)
    log.put("a", weight=2)

    def broken(item, weight):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(log, "_spill_item", broken)
    with pytest.raises(OSError):
        log.put("b", weight=4)
    assert len(log) == 2 and log.peak == 2  # nothing was queued and the peak did not move
    monkeypatch.undo()
    log.close()
    assert [log.get(), log.get()] == ["a", None]
    log.release()


def test_a_spill_directory_that_cannot_be_made_raises_and_queues_nothing(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    log = Backlog(blocker / "rows", memory_rows=1)
    log.put("a")
    with pytest.raises(OSError):
        log.put("b")
    assert len(log) == 1
    assert log.get() == "a"
    log.release()


# -- Dispatcher -------------------------------------------------------------------------------------------------
def test_findings_beyond_the_memory_limit_spill_in_order_and_none_is_dropped(dispatchers, tmp_path):
    d, held = make(dispatchers, memory=4)
    d.spill_to(tmp_path / "spill")
    d.post(finding(0))
    assert held.entered.wait(TIMEOUT)  # the handler is parked inside the first finding
    done, _ = in_thread(lambda: [d.post(finding(n)) for n in range(1, 60)])
    assert done.wait(TIMEOUT)  # posting never waits for the handler
    assert d._backlog._spilled > 0 and d.lost == 0
    drained, _ = in_thread(d.drain)
    assert not drained.wait(BRIEF)
    held.release()
    assert drained.wait(TIMEOUT)
    assert held.received == list(range(60))


def test_post_does_not_wait_for_a_parked_handler(dispatchers):
    d, held = make(dispatchers)
    done, _ = in_thread(lambda: [d.post(finding(n)) for n in range(10)])
    assert done.wait(TIMEOUT) and held.received == []


def test_a_finding_that_cannot_be_spilled_is_logged_counted_lost_and_drain_returns(
    dispatchers, monkeypatch, caplog
):
    d, held = make(dispatchers, memory=1)
    d.post(finding(0))
    assert held.entered.wait(TIMEOUT)
    d.post(finding(1))  # fills the one memory slot

    def broken(self, item, weight):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Backlog, "_spill_item", broken)
    with caplog.at_level(logging.ERROR, logger="isaaccapture.human1m.writer"):
        d.post(finding(2))
    monkeypatch.undo()
    assert d.lost == 1 and any("could not queue" in r.message for r in caplog.records)
    held.release()
    drained, _ = in_thread(d.drain)
    assert drained.wait(TIMEOUT)  # the lost finding is not waited for
    assert held.received == [0, 1]


def test_findings_that_cannot_be_read_back_are_counted_lost_and_drain_returns(dispatchers, tmp_path):
    d, held = make(dispatchers, memory=1)
    d.spill_to(tmp_path / "spill")
    d.post(finding(0))
    assert held.entered.wait(TIMEOUT)  # parked inside the first finding
    for n in range(1, 5):
        d.post(finding(n))  # one stays in memory; the rest spill
    d._backlog._spill.seek(0)
    d._backlog._spill.write(b"\x00garbage")  # the spill file can no longer be unpickled
    held.release()
    drained, _ = in_thread(d.drain)
    assert drained.wait(TIMEOUT)  # the unreadable findings are not waited for
    assert d.lost == 3 and held.received == [0, 1]
    d.post(finding(9))  # delivery carries on afterwards
    drained, _ = in_thread(d.drain)
    assert drained.wait(TIMEOUT) and held.received == [0, 1, 9]


def test_drain_waits_only_for_what_was_posted_before_it_was_called(dispatchers):
    seen, gates = [], {n: threading.Event() for n in (0, 1)}
    entered = {n: threading.Event() for n in (0, 1)}

    def handler(item):
        entered[item.n].set()
        assert gates[item.n].wait(TIMEOUT)
        seen.append(item.n)

    d, _ = make(dispatchers, handler)
    d.post(finding(0))
    assert entered[0].wait(TIMEOUT)
    drained, _ = in_thread(d.drain)
    assert not drained.wait(BRIEF)
    d.post(finding(1))  # posted after drain began: drain must not wait for it
    gates[0].set()
    assert drained.wait(TIMEOUT)
    assert entered[1].wait(TIMEOUT) and seen == [0]  # finding 1 is still parked in its handler
    gates[1].set()


def test_idle_stop_delivers_what_is_queued_then_ends_the_thread_and_a_later_post_restarts_it(dispatchers):
    d, held = make(dispatchers)
    first = d.thread
    for n in range(3):
        d.post(finding(n))
    assert held.entered.wait(TIMEOUT)
    stopped, _ = in_thread(d.idle_stop)
    assert not stopped.wait(BRIEF)  # it waits for the queued findings
    held.release()
    assert stopped.wait(TIMEOUT)
    assert held.received == [0, 1, 2] and d.thread is None and not first.is_alive()
    d.post(finding(3))  # a later finding starts a new thread
    assert d.thread is not None and d.thread is not first
    d.drain()
    assert held.received == [0, 1, 2, 3]
    d.idle_stop()
    assert d.thread is None


def test_idle_stop_with_nothing_posted_and_repeated_is_harmless(dispatchers):
    d, held = make(dispatchers)
    d.idle_stop()
    d.idle_stop()
    assert d.thread is None
    d.post(finding(0))
    held.release()
    d.drain()
    assert held.received == [0]


def test_stop_is_final(dispatchers):
    d, held = make(dispatchers, Held(parked=False))
    d.post(finding(0))
    d.stop()
    assert held.received == [0] and d.thread is None
    d.post(finding(1))
    d.stop()
    d.idle_stop()
    d.drain()
    assert held.received == [0] and d.thread is None


def test_a_handler_exception_does_not_end_delivery(dispatchers, caplog):
    seen = []

    def handler(item):
        seen.append(item.n)
        if item.n == 0:
            raise RuntimeError("handler blew up")

    d, _ = make(dispatchers, handler)
    with caplog.at_level(logging.ERROR, logger="isaaccapture.human1m.writer"):
        for n in range(3):
            d.post(finding(n))
        d.drain()
    assert seen == [0, 1, 2] and d.thread is not None and d.thread.is_alive()
    assert any("handler raised" in r.message for r in caplog.records)


def test_a_dispatcher_without_a_handler_has_no_thread_and_posts_nothing(dispatchers):
    made, _ = dispatchers
    d = Dispatcher(None)
    made.append(d)
    d.post(finding(0))
    d.drain()
    d.idle_stop()
    d.stop()
    assert d.thread is None and d.lost == 0


# -- a lost finding makes the waiting calls report it -----------------------------------------------------------
def test_a_lost_finding_makes_every_waiting_call_return_false(tmp_path, monkeypatch):
    monkeypatch.setattr(delivery, "MEMORY_FINDINGS", 1)
    held = Held()
    world = make_world(tmp_path, handler=held)
    try:
        # Three backfill warnings: one is in the handler, one queued, and the third cannot be spilled.
        monkeypatch.setattr(
            Backlog, "_spill_item", lambda self, item, weight: (_ for _ in ()).throw(OSError("disk full"))
        )
        episode = world.shard.begin_episode(
            metadata("ep-1", country=None, scene=None, task=None, rig_id=None), calibration()
        )
        assert held.entered.wait(TIMEOUT) and world.shard._findings.lost >= 1
        held.release()
        monkeypatch.undo()
        frame = episode.begin_frame(0, timestamps(1)[0])
        for name, value in values(0).items():
            frame.write(name, value)
        result = frame.end(wait_for_validation=True)
        assert result is False  # the row was fine; delivery was not
        result = episode.end_episode(wait_for_validation=True)
        assert result is False
        result = world.shard.end_shard()
        assert result is False
    finally:
        held.release()
        world.shard.discard()


def test_a_lost_backlog_never_counts_the_stop_marker_as_a_finding(dispatchers, tmp_path):
    gates = [threading.Event(), threading.Event()]
    entered = [threading.Event(), threading.Event()]

    def handler(item):
        slot = {0: 0, 9: 1}.get(item.n)  # only the first and the sixth finding park
        if slot is not None:
            entered[slot].set()
            assert gates[slot].wait(TIMEOUT)

    d, _ = make(dispatchers, handler, memory=1)
    d.spill_to(tmp_path / "spill")
    d.post(finding(0))
    assert entered[0].wait(TIMEOUT)  # parked inside the first finding
    for n in range(1, 5):
        d.post(finding(n))  # one stays in memory; three spill
    d._backlog._spill.seek(0)
    d._backlog._spill.write(b"\x00garbage")
    marker_queued = threading.Event()
    put = d._backlog.put

    def watching(item, *args, **kwargs):
        put(item, *args, **kwargs)
        if isinstance(item, str):
            marker_queued.set()

    d._backlog.put = watching
    stopper, _ = in_thread(d.idle_stop)
    assert marker_queued.wait(TIMEOUT)  # the marker is queued behind the findings that cannot be read back
    gates[0].set()
    assert stopper.wait(TIMEOUT)
    assert d.lost == 3 and d._done == d._posted == 5
    d.post(finding(9))  # an idle-stopped dispatcher starts a new thread
    assert entered[1].wait(TIMEOUT)
    drained, _ = in_thread(d.drain)
    assert not drained.wait(BRIEF)  # waits for the sixth finding's callback
    gates[1].set()
    assert drained.wait(TIMEOUT)
    assert d.lost == 3 and d._done == d._posted == 6


def test_stop_without_waiting_returns_while_the_handler_is_parked(dispatchers):
    d, held = make(dispatchers)
    d.post(finding(0))
    assert held.entered.wait(TIMEOUT)
    thread = d.thread
    stopped, _ = in_thread(lambda: d.stop(wait=False))
    assert stopped.wait(TIMEOUT)  # the parked handler is not waited for
    assert thread.is_alive()
    held.release()
    thread.join(TIMEOUT)
    assert not thread.is_alive() and held.received == [0]
