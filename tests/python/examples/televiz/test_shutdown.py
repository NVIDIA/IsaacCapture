# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How televiz stops.

Whoever starts televiz also stops it: an operator with Ctrl-C, a launcher
with Ctrl-C and then SIGTERM, an operator UI with SIGTERM alone. What they
need from it:

- SIGTERM stops the pipeline the way Ctrl-C does (it used to kill the
  process with nothing cleaned up);
- all stages stop within ONE time budget (it used to be one budget per
  stage, in turn), and a stuck stage does not keep the others from
  cleaning up;
- once shutdown is under way no signal cuts it short, however many arrive
  and whenever: the app's handlers only set a flag;
- a shutdown that hangs in native code ends by itself, with every thread's
  stack printed (pipeline/lifecycle.py), instead of a process that has to
  be killed.
"""

from __future__ import annotations

from typing import ClassVar

import os
import signal
import subprocess
import sys
import threading
import time

import pytest
from _app import PACKAGE_DIR

from isaaccapture_examples.televiz.pipeline import lifecycle
from isaaccapture_examples.televiz.pipeline.lifecycle import ShutdownWatchdog
from isaaccapture_examples.televiz.pipeline.pipeline import Pipeline
from isaaccapture_examples.televiz.pipeline.stage import Stage


class Worker(Stage):
    """A stage that does nothing, takes ``teardown_s`` to clean up, and can
    be made to ignore stop (``stuck``) the way a hung native call does."""

    made: ClassVar[
        list
    ] = []  # every Worker of the running test (see no_worker_left_behind)

    def __init__(self, name, *, teardown_s=0.0, events=None) -> None:
        super().__init__(name)
        Worker.made.append(self)
        self._teardown_s = teardown_s
        self._events = events if events is not None else []
        self.stuck = threading.Event()
        self.is_stuck = threading.Event()  # step() is inside the wait
        self.release = threading.Event()
        self.torn_down = False

    def step(self) -> bool:
        if self.stuck.is_set():
            self.is_stuck.set()
            self.release.wait()  # deaf to stop until released
        time.sleep(0.002)
        return False

    def request_stop(self) -> None:
        self._events.append(("asked", self.name))
        super().request_stop()

    def teardown(self) -> None:
        time.sleep(self._teardown_s)
        self.torn_down = True
        self._events.append(("down", self.name))


@pytest.fixture(autouse=True)
def no_worker_left_behind():
    """However a test ends, its worker threads are stopped: a failing test
    must not leave the test run unable to exit."""
    Worker.made = []
    yield
    for stage in Worker.made:
        stage.release.set()
        if stage.running:
            stage.stop(2.0)


class Stray(Exception):
    """A signal reached the test runner itself."""


@pytest.fixture()
def send_later():
    """``send_later(event, *signums)``: deliver signals to this process
    once ``event`` is set, which a test sets from the phase the signals
    are meant for. While the test runs, a signal nobody handles raises
    Stray in the test instead of ending the whole test run; afterwards the
    process's own handlers are back."""

    def stray(signum, frame):
        raise Stray(signal.Signals(signum).name)

    saved = {s: signal.signal(s, stray) for s in (signal.SIGINT, signal.SIGTERM)}
    over = threading.Event()  # the test has ended: nothing more is sent
    senders = []

    def send(event, *signums):
        def fire():
            while not (event.wait(0.01) or over.is_set()):
                pass
            if not over.is_set():
                for signum in signums:
                    os.kill(os.getpid(), signum)

        senders.append(threading.Thread(target=fire, daemon=True))
        senders[-1].start()

    send.guard = stray
    try:
        yield send
    finally:
        over.set()
        for sender in senders:
            sender.join(2.0)
        for signum, handler in saved.items():
            signal.signal(signum, handler)


#: Every run that waits for a stop also carries this as its maximum
#: runtime, so that a stop that never comes fails the test (it took too
#: long) instead of hanging the test run.
GIVE_UP_S = 5.0


def set_later(event, after_s) -> None:
    timer = threading.Timer(after_s, event.set)
    timer.daemon = True
    timer.start()


# -- one budget for all stages -------------------------------------------------


def test_every_stage_is_told_first_and_they_stop_together():
    """Three stages that each need 0.3 s to clean up stop in about 0.3 s,
    not 0.9 s: all are told before any is waited for."""
    events = []
    stages = [
        Worker(n, teardown_s=0.3, events=events) for n in ("camera", "pose", "view")
    ]
    pipeline = Pipeline(stages)
    assert pipeline.last_stop_clean is None  # not stopped yet
    pipeline.start()
    time.sleep(0.05)
    began = time.monotonic()
    assert pipeline.stop() is True and pipeline.last_stop_clean is True
    assert time.monotonic() - began < 0.6
    assert all(stage.torn_down for stage in stages)
    # Told in reverse order (consumers before producers), all before the
    # first of them has finished.
    assert events[:3] == [("asked", "view"), ("asked", "pose"), ("asked", "camera")]


@pytest.mark.parametrize(
    "stuck_at",
    [(2, 3), (0, 1)],
    ids=["stuck-first-in-the-stop-order", "stuck-last-in-the-stop-order"],
)
def test_stuck_stages_cost_the_budget_once_and_the_rest_still_clean_up(stuck_at):
    stages = [Worker(n) for n in ("camera", "pose", "depth", "view")]
    stuck = [stages[i] for i in stuck_at]
    pipeline = Pipeline(stages, stop_timeout_s=0.3)
    pipeline.start()
    for stage in stuck:
        stage.stuck.set()
    try:
        assert all(stage.is_stuck.wait(GIVE_UP_S) for stage in stuck)
        began = time.monotonic()
        assert pipeline.stop() is False  # the caller must not destroy shared things
        assert pipeline.last_stop_clean is False  # and can ask again later
        assert 0.25 < time.monotonic() - began < 0.5  # one budget, not two
        assert [stage.torn_down for stage in stages] == [
            stage not in stuck for stage in stages
        ]
    finally:
        for stage in stuck:
            stage.release.set()
            assert stage.stop(2.0)


def test_the_budget_is_the_pipelines_and_can_be_given_per_call():
    assert Pipeline([Worker("a")]).stop_timeout_s == 5.0
    stage = Worker("a")
    pipeline = Pipeline([stage], stop_timeout_s=30.0)
    pipeline.start()
    stage.stuck.set()
    try:
        assert stage.is_stuck.wait(GIVE_UP_S)
        began = time.monotonic()
        assert pipeline.stop(0.1) is False
        assert time.monotonic() - began < 0.5
    finally:
        stage.release.set()
        assert stage.stop(2.0)


class CannotStart(Worker):
    def start(self, start_barrier=None) -> None:
        raise RuntimeError("cannot start")


def test_a_failed_start_stops_the_stages_already_running():
    stages = [Worker("camera"), Worker("pose"), CannotStart("view")]
    with pytest.raises(RuntimeError, match="cannot start"):
        Pipeline(stages).start()
    assert not any(stage.running for stage in stages)


def test_a_stage_whose_thread_cannot_be_launched_leaves_nothing_to_join(monkeypatch):
    def refuse(thread):
        raise RuntimeError("can't start new thread")

    stage = Worker("camera")
    monkeypatch.setattr(threading.Thread, "start", refuse)
    with pytest.raises(RuntimeError, match="can't start new thread"):
        stage.start()
    monkeypatch.undo()
    # join() on a thread that never started would raise here.
    assert stage.stop(1.0) is True


def test_a_teardown_that_fails_is_the_failure_of_its_stage():
    class CannotLetGo(Worker):
        def teardown(self) -> None:
            super().teardown()
            raise RuntimeError("cannot let go")

    stages = [Worker("camera"), CannotLetGo("view")]
    pipeline = Pipeline(stages)
    pipeline.start()
    assert pipeline.stop() is True
    assert pipeline.failed_stage is stages[1]
    assert str(stages[1].error) == "cannot let go"


# -- the supervision loop ------------------------------------------------------


def test_a_stop_event_stops_the_pipeline_cleanly():
    stages = [Worker("camera"), Worker("view")]
    stop = threading.Event()
    began = time.monotonic()
    set_later(stop, 0.15)
    assert Pipeline(stages).run_until_interrupt(
        stop_event=stop, max_runtime_s=GIVE_UP_S
    )
    # Ended by the event, not by the deadline that only bounds the test.
    assert stop.is_set() and time.monotonic() - began < GIVE_UP_S
    assert all(stage.torn_down for stage in stages)


def test_on_shutdown_runs_once_before_any_stage_is_stopped():
    stages = [Worker("camera"), Worker("view")]
    seen = []
    stopped = Pipeline(stages).run_until_interrupt(
        max_runtime_s=0.05,
        on_shutdown=lambda: seen.append([stage.stop_requested for stage in stages]),
    )
    assert stopped and seen == [[False, False]]


def test_without_a_stop_event_ctrl_c_still_stops_it(send_later, monkeypatch):
    """A caller that leaves signals alone gets Ctrl-C as it always did."""
    signal.signal(signal.SIGINT, signal.default_int_handler)
    stages = [Worker("camera"), Worker("view")]
    # Sent once the loop is watching, where Ctrl-C becomes a stop; the
    # loop says so by asking for the statistics.
    watching = threading.Event()
    monkeypatch.setattr(Pipeline, "stats_report", lambda self: watching.set() or "")
    send_later(watching, signal.SIGINT)
    began = time.monotonic()
    try:
        assert (
            Pipeline(stages).run_until_interrupt(
                stats_interval_s=0.01, max_runtime_s=GIVE_UP_S
            )
            is True
        )
    except KeyboardInterrupt:  # fail this test, do not end the test run
        raise AssertionError("Ctrl-C was not turned into a stop") from None
    assert time.monotonic() - began < 2.0
    assert all(stage.torn_down for stage in stages)
    # Ignored while the stages stopped, and the caller's again after.
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def closed_output(self):
    raise BrokenPipeError("the output is closed")


def test_a_failure_while_watching_still_stops_every_stage(monkeypatch):
    """As when the stats go to a pipe whose reader has left."""
    monkeypatch.setattr(Pipeline, "stats_report", closed_output)
    stages = [Worker("camera"), Worker("view")]
    pipeline = Pipeline(stages)
    with pytest.raises(BrokenPipeError, match="the output is closed"):
        pipeline.run_until_interrupt(
            stats_interval_s=0.01,
            stop_event=threading.Event(),
            max_runtime_s=GIVE_UP_S,
        )
    assert all(stage.torn_down for stage in stages)
    assert pipeline.last_stop_clean is True


class ClockFailsOnce:
    """In place of the pipeline's ``time``: the first reading taken while a
    stage runs raises, as anything after the start can."""

    sleep = staticmethod(time.sleep)

    def __init__(self, stages) -> None:
        self._stages = stages
        self._failed = False

    def monotonic(self) -> float:
        if not self._failed and any(stage.running for stage in self._stages):
            self._failed = True
            raise OSError("the clock failed")
        return time.monotonic()


def test_a_failure_right_after_the_start_still_stops_every_stage(monkeypatch):
    stages = [Worker("camera"), Worker("view")]
    monkeypatch.setattr(f"{Pipeline.__module__}.time", ClockFailsOnce(stages))
    pipeline = Pipeline(stages)
    shutdowns = []
    with pytest.raises(OSError, match="the clock failed"):
        pipeline.run_until_interrupt(
            stop_event=threading.Event(),
            max_runtime_s=GIVE_UP_S,
            on_shutdown=lambda: shutdowns.append(True),
        )
    assert all(stage.torn_down for stage in stages)
    assert shutdowns == [True] and pipeline.last_stop_clean is True


def test_a_failed_start_of_the_loop_stops_what_it_started_and_shuts_nothing_down():
    stages = [Worker("camera"), CannotStart("view")]
    pipeline = Pipeline(stages)
    shutdowns = []
    with pytest.raises(RuntimeError, match="cannot start"):
        pipeline.run_until_interrupt(
            stop_event=threading.Event(),
            max_runtime_s=GIVE_UP_S,
            on_shutdown=lambda: shutdowns.append(True),
        )
    assert not any(stage.running for stage in stages)
    # No pipeline ran, so none was shut down: the callback is not called.
    assert shutdowns == [] and pipeline.last_stop_clean is True


class StopsDuringSetup(Worker):
    """A stage still in setup() when the stop it asks for reaches it."""

    def __init__(self, name, ask) -> None:
        super().__init__(name)
        self._ask = ask
        self._told = threading.Event()

    def setup(self) -> None:
        self._ask()
        self._told.wait(GIVE_UP_S)

    def request_stop(self) -> None:
        super().request_stop()
        self._told.set()


class FailsSetup(Worker):
    def setup(self) -> None:
        raise RuntimeError("no camera")


def test_a_stop_during_setup_is_a_cancellation_and_no_stage_failed(caplog):
    """As Ctrl-C while a camera is still opening."""
    stop = threading.Event()
    stages = [Worker("camera"), StopsDuringSetup("view", ask=stop.set)]
    pipeline = Pipeline(stages)
    with caplog.at_level("INFO"):
        assert pipeline.run_until_interrupt(stop_event=stop, max_runtime_s=GIVE_UP_S)
    assert [stage.error for stage in stages] == [None, None]
    assert pipeline.failed_stage is None
    assert all(stage.torn_down for stage in stages)
    for stage in stages:
        assert f"stage {stage.name}: start aborted (stop requested)" in caplog.text


def test_a_failed_setup_is_the_failure_of_that_stage_and_not_of_those_waiting(caplog):
    stages = [Worker("camera"), Worker("pose"), FailsSetup("view")]
    pipeline = Pipeline(stages)
    with caplog.at_level("INFO"):
        assert pipeline.run_until_interrupt(
            stop_event=threading.Event(), max_runtime_s=GIVE_UP_S
        )
    assert pipeline.failed_stage is stages[2]
    assert [stage.error for stage in stages[:2]] == [None, None]
    assert all(stage.torn_down for stage in stages)
    for waiting in stages[:2]:
        assert f"stage {waiting.name}: start aborted (stage view failed)" in caplog.text
    assert "stage view failed: no camera" in caplog.text


def test_a_failing_shutdown_callback_still_stops_every_stage():
    def fails():
        raise RuntimeError("the callback failed")

    stages = [Worker("camera"), Worker("view")]
    with pytest.raises(RuntimeError, match="the callback failed"):
        Pipeline(stages).run_until_interrupt(
            stop_event=threading.Event(), max_runtime_s=0.05, on_shutdown=fails
        )
    assert all(stage.torn_down for stage in stages)


def test_the_loop_can_run_off_the_main_thread(send_later):
    """A host that runs the pipeline on another thread stops it with the
    event; no signal handler is touched."""
    stop, result = threading.Event(), []
    # A daemon: a run that never returns fails this test and leaves the
    # test run free to exit.
    runner = threading.Thread(
        target=lambda: result.append(
            Pipeline([Worker("a")]).run_until_interrupt(
                stop_event=stop, max_runtime_s=GIVE_UP_S
            )
        ),
        daemon=True,
    )
    began = time.monotonic()
    runner.start()
    set_later(stop, 0.1)
    runner.join(2 * GIVE_UP_S)
    assert result == [True] and time.monotonic() - began < 2.0
    assert signal.getsignal(signal.SIGTERM) is send_later.guard


# -- the watchdog --------------------------------------------------------------


def test_watchdog_arms_once_and_cancels(monkeypatch):
    calls = []
    monkeypatch.setattr(
        lifecycle.faulthandler,
        "dump_traceback_later",
        lambda timeout, exit=False: calls.append(("arm", timeout, exit)),
    )
    monkeypatch.setattr(
        lifecycle.faulthandler,
        "cancel_dump_traceback_later",
        lambda: calls.append("cancel"),
    )
    watchdog = ShutdownWatchdog(8.0)
    watchdog.cancel()  # nothing armed: nothing to cancel
    watchdog.arm()
    watchdog.arm()
    watchdog.cancel()
    watchdog.cancel()
    assert calls == [("arm", 8.0, True), "cancel"]


def test_watchdog_ends_a_process_whose_shutdown_hangs():
    """A real hang, in a child process: armed with 0.3 s, then stuck."""
    script = (
        "import threading\n"
        "from isaaccapture_examples.televiz.pipeline.lifecycle import ShutdownWatchdog\n"
        "ShutdownWatchdog(0.3).arm()\n"
        "threading.Event().wait()\n"
    )
    # The child does not inherit conftest's sys.path.
    paths = [str(PACKAGE_DIR.parents[1]), os.environ.get("PYTHONPATH", "")]
    began = time.monotonic()
    done = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in paths if p)},
    )
    assert time.monotonic() - began < 10
    assert done.returncode != 0
    assert "Timeout" in done.stderr and "threading.py" in done.stderr  # the stacks
