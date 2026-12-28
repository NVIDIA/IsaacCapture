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
from _app import PACKAGE_DIR, ZED_SOURCE, no_runtime

from isaaccapture_examples.televiz import app as televiz
from isaaccapture_examples.televiz.pipeline import lifecycle
from isaaccapture_examples.televiz.pipeline.lifecycle import (
    ShutdownWatchdog,
    StopFlag,
)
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
        self.stepping = threading.Event()  # step() has run: the pipeline is up
        self.stuck = threading.Event()
        self.is_stuck = threading.Event()  # step() is inside the wait
        self.release = threading.Event()
        self.torn_down = False

    def step(self) -> bool:
        self.stepping.set()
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


# -- the app -------------------------------------------------------------------


class Recorder:
    """Stands in for the display session, the watchdog and, where a test
    asks, the runtime; one shared log."""

    def __init__(self) -> None:
        self.log = []
        self.while_destroying = lambda: None  # what happens mid-destroy

    def session(self):
        record = self

        class Session:
            def destroy(self):
                record.log.append("session destroy begins")
                record.while_destroying()
                record.log.append("session destroyed")

        return Session()

    def runtime(self):
        """A CloudXR runtime context that starts nothing and logs its end."""
        log = self.log

        class Runtime:
            owns_runtime = False
            wss_log_path = None

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                log.append("runtime closed")

        return Runtime()

    def watchdog(self, timeout_s):
        log = self.log
        log.append(("watchdog", timeout_s))

        class Watchdog:
            armed = False

            def arm(self):
                # Once, like the one it stands in for.
                if not self.armed:
                    log.append("armed")
                self.armed = True

            def cancel(self):
                log.append("cancelled")

        return Watchdog()


@pytest.fixture()
def app(monkeypatch, tmp_path, send_later):
    """televiz.main with stand-ins for the display session and the stages:
    ``app.run(stages, *args)`` -> exit code; ``app.log`` is what happened,
    in order."""
    record = Recorder()
    config = tmp_path / "app.yaml"
    config.write_text("display: {mode: xr}\n" + ZED_SOURCE)
    monkeypatch.setattr(
        televiz, "_make_session", lambda config, wait_s: record.session()
    )
    monkeypatch.setattr(televiz, "_cloudxr_runtime", lambda args: no_runtime())
    monkeypatch.setattr(televiz, "_install_recenter_inputs", lambda: None)
    monkeypatch.setattr(televiz, "_configure_logging", lambda verbose: None)
    monkeypatch.setattr(televiz, "ShutdownWatchdog", record.watchdog)

    def run(stages, *args):
        for stage in stages:
            stage._events = record.log
        monkeypatch.setattr(
            televiz,
            "build_pipeline",
            lambda config, session, window: Pipeline(stages, stop_timeout_s=0.5),
        )
        try:
            return televiz.main([str(config), *args])
        except KeyboardInterrupt:
            # Fail this test; do not let it end the whole test run.
            raise AssertionError("a signal escaped the app's shutdown") from None
        finally:
            # Whatever went wrong, leave no worker thread behind (a test
            # with a stuck stage releases and stops it itself).
            for stage in stages:
                if stage.running and not stage.stuck.is_set():
                    stage.stop(2.0)

    record.run = run
    record.config = config
    return record


class Exited(BaseException):
    """The app called os._exit."""


def hard_exit(app, monkeypatch) -> None:
    """os._exit raises Exited instead of ending the test run, and the
    terminal's restoring is on the app's log, as the exit is."""

    def exit_now(code):
        app.log.append("exit")
        raise Exited(code)

    monkeypatch.setattr(televiz.os, "_exit", exit_now)
    monkeypatch.setattr(televiz.logging, "shutdown", lambda: None)
    monkeypatch.setattr(
        televiz,
        "_drop_cloudxr_settings",
        lambda args: app.log.append("settings file removed"),
    )
    monkeypatch.setattr(
        televiz,
        "_install_recenter_inputs",
        lambda: lambda: app.log.append("terminal restored"),
    )


def assert_stopped_in_order(app, stages) -> None:
    log = app.log
    # The hard deadline covers the stages' stop budget and the session.
    assert log[0] == ("watchdog", 0.5 + televiz.SESSION_DESTROY_ALLOWANCE_S)
    assert log[1] == "armed" and log.count("armed") == 1  # before anything is stopped
    assert all(stage.torn_down for stage in stages)
    stopped = max(log.index(("down", stage.name)) for stage in stages)
    assert log.index("session destroy begins") > stopped  # only after every stage
    assert log[-2:] == ["session destroyed", "cancelled"]


@pytest.mark.parametrize(
    "signums",
    [
        (signal.SIGTERM,),
        (signal.SIGINT,),
        # An operator's Ctrl-C at the moment a launcher sends SIGTERM: the
        # second one used to escape the shutdown and leave every stage
        # running.
        (signal.SIGINT, signal.SIGTERM),
        (signal.SIGTERM, signal.SIGINT),
    ],
    ids=["SIGTERM", "Ctrl-C", "Ctrl-C+SIGTERM-together", "SIGTERM+Ctrl-C-together"],
)
def test_the_app_stops_in_order_on_a_signal(app, send_later, signums):
    stages = [Worker("camera"), Worker("view")]
    send_later(stages[0].stepping, *signums)
    began = time.monotonic()
    assert app.run(stages, "--max-runtime", str(GIVE_UP_S)) == 0
    assert time.monotonic() - began < 2.0
    assert_stopped_in_order(app, stages)
    # The process has its own handlers back.
    assert signal.getsignal(signal.SIGTERM) is send_later.guard
    assert signal.getsignal(signal.SIGINT) is send_later.guard


def test_signals_during_the_shutdown_change_nothing(app, send_later):
    """An impatient second and third Ctrl-C, and the launcher's SIGTERM,
    while the stages are still cleaning up."""

    class Signalled(Worker):
        def teardown(self) -> None:
            for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGINT):
                os.kill(os.getpid(), signum)
            super().teardown()  # the cleanup goes on for teardown_s

    stages = [Worker("camera", teardown_s=0.2), Signalled("view", teardown_s=0.2)]
    send_later(stages[0].stepping, signal.SIGINT)
    began = time.monotonic()
    assert app.run(stages, "--max-runtime", str(GIVE_UP_S)) == 0
    assert time.monotonic() - began < 2.0
    assert_stopped_in_order(app, stages)


def test_a_signal_while_the_session_is_destroyed_changes_nothing(app):
    stages = [Worker("camera"), Worker("view")]

    def signalled_mid_destroy():
        os.kill(os.getpid(), signal.SIGTERM)
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.05)

    app.while_destroying = signalled_mid_destroy
    assert app.run(stages, "--max-runtime", "0.1") == 0
    assert_stopped_in_order(app, stages)


def test_ctrl_c_during_setup_stops_the_app_and_is_not_an_error(app):
    stages = [
        Worker("camera"),
        StopsDuringSetup("view", ask=lambda: os.kill(os.getpid(), signal.SIGINT)),
    ]
    assert app.run(stages, "--max-runtime", str(GIVE_UP_S)) == 0
    assert_stopped_in_order(app, stages)


def test_a_stage_whose_setup_fails_ends_the_app_with_an_error(app):
    stages = [Worker("camera"), FailsSetup("view")]
    assert app.run(stages, "--max-runtime", str(GIVE_UP_S)) == 1
    assert all(stage.torn_down for stage in stages)
    assert app.log[-2:] == ["session destroyed", "cancelled"]


def test_a_failing_session_destroy_still_hands_everything_back(app, send_later):
    """The app is not left with a hard deadline running, or with its
    handlers, when its own cleanup raises."""

    def fails():
        raise RuntimeError("destroy failed")

    app.while_destroying = fails
    with pytest.raises(RuntimeError, match="destroy failed"):
        app.run([Worker("camera")], "--max-runtime", "0.1")
    assert app.log[-1] == "cancelled"
    assert signal.getsignal(signal.SIGTERM) is send_later.guard
    assert signal.getsignal(signal.SIGINT) is send_later.guard


def test_the_app_leaves_the_session_alone_when_a_stage_is_stuck(
    app, send_later, monkeypatch
):
    """Destroying the display session under a stage that is still inside it
    is a use-after-free: the app exits instead, without cleaning up."""

    hard_exit(app, monkeypatch)
    stages = [Worker("camera"), Worker("view")]
    stages[1].stuck.set()
    # As a launcher sends it, once the stage is inside the wait that
    # ignores stop.
    send_later(stages[1].is_stuck, signal.SIGTERM)
    try:
        with pytest.raises(Exited) as exited:
            app.run(stages, "--max-runtime", str(GIVE_UP_S))
        assert exited.value.args == (1,)
        assert "armed" in app.log
        assert "session destroy begins" not in app.log
        # That exit runs no exit handler: the terminal is put back first,
        # and the runtime's settings file this run wrote is removed.
        assert app.log.index("terminal restored") < app.log.index("exit")
        assert app.log.index("settings file removed") < app.log.index("exit")
    finally:
        stages[1].release.set()
        assert stages[1].stop(2.0)


def test_a_run_that_fails_with_a_stage_stuck_exits_the_same_way(app, monkeypatch):
    """The error cannot propagate past the stuck stage's thread: the
    interpreter would wait for it."""
    hard_exit(app, monkeypatch)
    stages = [Worker("camera"), Worker("view")]

    def closed_once_stuck(self):
        assert stages[1].is_stuck.wait(GIVE_UP_S)
        closed_output(self)

    monkeypatch.setattr(Pipeline, "stats_report", closed_once_stuck)
    stages[1].stuck.set()
    try:
        with pytest.raises(Exited) as exited:
            app.run(stages, "--stats", "0.01", "--max-runtime", str(GIVE_UP_S))
        assert exited.value.args == (1,)
        assert "session destroy begins" not in app.log
        assert app.log.index("terminal restored") < app.log.index("exit")
    finally:
        stages[1].release.set()
        assert stages[1].stop(2.0)


def test_a_run_that_fails_with_every_stage_stopped_reports_its_error(app, monkeypatch):
    monkeypatch.setattr(Pipeline, "stats_report", closed_output)
    monkeypatch.setattr(televiz, "_cloudxr_runtime", lambda args: app.runtime())
    stages = [Worker("camera"), Worker("view")]
    with pytest.raises(BrokenPipeError, match="the output is closed"):
        app.run(stages, "--stats", "0.01", "--max-runtime", str(GIVE_UP_S))
    # The runtime the session lives in is closed last, after the session
    # was destroyed as on a stop.
    last = app.log.pop()
    assert last == "runtime closed"
    assert_stopped_in_order(app, stages)


def test_a_start_that_fails_destroys_the_session_before_its_runtime_is_closed(
    app, monkeypatch
):
    monkeypatch.setattr(televiz, "_cloudxr_runtime", lambda args: app.runtime())
    stages = [Worker("camera"), CannotStart("view")]
    with pytest.raises(RuntimeError, match="cannot start"):
        app.run(stages, "--max-runtime", str(GIVE_UP_S))
    assert stages[0].torn_down
    # A start that failed shut nothing down, so the deadline is armed here.
    assert app.log.index("armed") < app.log.index("session destroy begins")
    assert app.log[-3:] == ["session destroyed", "cancelled", "runtime closed"]


# A session destroyed before any stage started: under a deadline of its own.
UNDER_A_DEADLINE = [("watchdog", televiz.SESSION_DESTROY_ALLOWANCE_S), "armed"]
DESTROYED = ["session destroy begins", "session destroyed", "cancelled"]


class View(Worker):
    """A stage with inputs that ride on the session, as the view's do."""

    def release_inputs(self) -> None:
        self._events.append("inputs released")


class ViewCannotStart(View, CannotStart):
    pass


def test_a_view_that_never_started_has_its_inputs_released_before_the_session(
    app, monkeypatch
):
    monkeypatch.setattr(televiz, "_cloudxr_runtime", lambda args: app.runtime())
    with pytest.raises(RuntimeError, match="cannot start"):
        app.run([Worker("camera"), ViewCannotStart("view")], "--max-runtime", "1")
    assert app.log.index("inputs released") < app.log.index("session destroy begins")
    assert app.log[-3:] == ["session destroyed", "cancelled", "runtime closed"]


def test_inputs_that_cannot_be_installed_release_the_view_s_before_the_session(
    app, monkeypatch
):
    def no_terminal():
        raise OSError("no terminal")

    monkeypatch.setattr(televiz, "_cloudxr_runtime", lambda args: app.runtime())
    monkeypatch.setattr(televiz, "_install_recenter_inputs", no_terminal)
    with pytest.raises(OSError, match="no terminal"):
        app.run([Worker("camera"), View("view")])
    assert app.log == [
        *UNDER_A_DEADLINE,
        "inputs released",
        "session destroy begins",
        "session destroyed",
        "cancelled",
        "runtime closed",
    ]


def test_a_run_time_of_zero_on_the_command_line_ends_the_run_at_once(app):
    """The config sets no run time: a 0 taken for an option left out would
    run until stopped."""
    began = time.monotonic()
    assert app.run([Worker("camera")], "--max-runtime", "0") == 0
    assert time.monotonic() - began < GIVE_UP_S


def test_the_stop_request_the_app_waits_on_is_one_a_signal_handler_may_set(
    app, monkeypatch
):
    seen = []
    run_until_interrupt = Pipeline.run_until_interrupt

    def spy(self, *args, **kwargs):
        seen.append(kwargs["stop_event"])
        return run_until_interrupt(self, *args, **kwargs)

    monkeypatch.setattr(Pipeline, "run_until_interrupt", spy)
    assert app.run([Worker("camera")], "--max-runtime", "0.1") == 0
    assert [type(flag) for flag in seen] == [StopFlag]


def test_a_pipeline_that_cannot_be_built_still_destroys_the_session_first(
    app, monkeypatch
):
    monkeypatch.setattr(televiz, "_cloudxr_runtime", lambda args: app.runtime())
    # Two stages of one name: the pipeline refuses to be built.
    with pytest.raises(ValueError, match="duplicate stage names"):
        app.run([Worker("view"), Worker("view")])
    assert app.log == [*UNDER_A_DEADLINE, *DESTROYED, "runtime closed"]


def test_inputs_that_cannot_be_installed_still_destroy_the_session_first(
    app, monkeypatch
):
    def no_terminal():
        raise OSError("no terminal")

    monkeypatch.setattr(televiz, "_cloudxr_runtime", lambda args: app.runtime())
    monkeypatch.setattr(televiz, "_install_recenter_inputs", no_terminal)
    with pytest.raises(OSError, match="no terminal"):
        app.run([Worker("camera")])
    assert app.log == [*UNDER_A_DEADLINE, *DESTROYED, "runtime closed"]


def test_a_pipeline_that_cannot_be_built_destroys_the_session_under_a_deadline(
    app, monkeypatch
):
    def cannot_build(config, session, window):
        raise RuntimeError("cannot build")

    monkeypatch.setattr(televiz, "build_pipeline", cannot_build)
    with pytest.raises(RuntimeError, match="cannot build"):
        televiz.main([str(app.config)])
    assert app.log == [*UNDER_A_DEADLINE, *DESTROYED]


def test_the_terminal_is_put_back_when_shutdown_begins(app, monkeypatch):
    """The watchdog ends a shutdown that hangs without an exit handler."""
    monkeypatch.setattr(
        televiz,
        "_install_recenter_inputs",
        lambda: lambda: app.log.append("terminal restored"),
    )
    stages = [Worker("camera"), Worker("view")]
    assert app.run(stages, "--max-runtime", "0.1") == 0
    restored = app.log.index("terminal restored")
    assert app.log.index("armed") < restored
    assert restored < min(app.log.index(("asked", stage.name)) for stage in stages)


def test_off_the_main_thread_the_app_touches_no_signal_handler(app, send_later):
    result = []
    runner = threading.Thread(
        target=lambda: result.append(
            app.run([Worker("camera")], "--max-runtime", "0.1")
        ),
        daemon=True,  # a run that never returns must not keep pytest alive
    )
    runner.start()
    runner.join(5.0)
    assert result == [0]
    assert signal.getsignal(signal.SIGTERM) is send_later.guard


# --- the desktop window, through main() ---------------------------------------


class Window:
    """Stands in for the desktop window. It stays open for ``ticks`` rounds
    of the main thread, and what happens to it is on the app's log."""

    def __init__(self, log, *, opens=True, ticks=10**6) -> None:
        self._log, self._opens, self._ticks = log, opens, ticks

    def open(self) -> None:
        self._log.append("window opened")
        if not self._opens:
            raise RuntimeError("display.mode window needs a desktop session")

    def tick(self) -> bool:
        time.sleep(0.002)
        self._ticks -= 1
        return self._ticks > 0

    def close(self) -> None:
        self._log.append("window closed")


@pytest.fixture()
def windowed(app, monkeypatch):
    """``app`` in window mode: ``windowed(stages, **window)`` -> exit code."""

    def run(stages, **window):
        monkeypatch.setattr(
            televiz, "_make_window", lambda config: Window(app.log, **window)
        )
        return app.run(stages, "--mode", "window")

    return run


def test_a_window_that_cannot_open_ends_the_app_with_its_message(app, windowed, caplog):
    stages = [Worker("camera"), Worker("view")]
    with caplog.at_level("ERROR"):
        assert windowed(stages, opens=False) == 1
    assert "display.mode window needs a desktop session" in caplog.text
    assert not any(stage.stepping.is_set() for stage in stages)  # nothing started
    assert app.log == ["window opened", "window closed"]


def test_closing_the_window_ends_the_app_cleanly(app, windowed):
    stages = [Worker("camera"), Worker("view")]
    assert windowed(stages, ticks=5) == 0
    assert all(stage.torn_down for stage in stages)
    # Closed once, after every stage has stopped drawing into it.
    assert app.log.count("window closed") == 1
    assert app.log.index("window closed") > max(
        app.log.index(("down", stage.name)) for stage in stages
    )


class FailsWhileRunning(Worker):
    def step(self) -> bool:
        self.stepping.set()
        raise RuntimeError("the camera stopped delivering")


def test_a_stage_that_fails_under_an_open_window_ends_the_app_with_an_error(
    app, windowed
):
    stages = [FailsWhileRunning("camera"), Worker("view")]
    assert windowed(stages) == 1
    assert all(stage.torn_down for stage in stages)
    assert app.log.count("window closed") == 1
    assert app.log[-1] == "window closed"
