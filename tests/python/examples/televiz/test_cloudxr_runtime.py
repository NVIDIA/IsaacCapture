# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""xr mode and the CloudXR runtime: started before the session, stopped
after the run, and left alone in the other modes. Stand-ins throughout: no
runtime is started and no headset is waited for."""

import argparse
import os
import signal
import sys
import time
import types
from types import SimpleNamespace

import pytest
from _app import ZED_SOURCE

from isaaccapture_examples.televiz import app as televiz
from isaaccapture_examples.televiz.pipeline.config import BindingsConfig
from isaaccapture_examples.televiz.render import controller_actions

#: What _make_session reads of a config: one that binds a button, and one
#: that binds none.
BOUND = SimpleNamespace(bindings=BindingsConfig(recenter="right_primary"))
NOTHING_BOUND = SimpleNamespace(bindings=BindingsConfig())


@pytest.fixture()
def app(monkeypatch, tmp_path):
    """televiz.main with stand-ins for the runtime, the session and the
    run. ``app.run(*args)`` is the exit code; ``app.events`` is what
    happened, in order."""
    events = []

    class Runtime:
        owns_runtime = True
        wss_log_path = "wss.log"

        def __enter__(self):
            events.append("runtime started")
            return self

        def __exit__(self, *exc):
            events.append("runtime stopped")

    def runtime(args):
        events.append(("launch", args.launch_cloudxr_runtime))
        return Runtime()

    def session(config, wait_s):
        events.append(("session", wait_s))
        return SimpleNamespace()

    def run(config, args, session, window):
        events.append("run")
        return 0

    monkeypatch.setattr(televiz, "_cloudxr_runtime", runtime)
    monkeypatch.setattr(televiz, "_make_session", session)
    monkeypatch.setattr(televiz, "_run", run)
    monkeypatch.setattr(televiz, "_configure_logging", lambda verbose: None)
    config = tmp_path / "app.yaml"
    config.write_text(ZED_SOURCE)  # display.mode is xr unless said otherwise
    return SimpleNamespace(
        events=events, run=lambda *args: televiz.main([str(config), *args])
    )


def test_xr_mode_starts_the_runtime_before_the_session_and_stops_it_after_the_run(
    app,
):
    assert app.run() == 0
    assert app.events == [
        ("launch", True),
        "runtime started",
        ("session", televiz.WAIT_FOR_HEADSET),
        "run",
        "runtime stopped",
    ]


def test_a_runtime_that_is_already_up_is_used_when_asked(app):
    assert app.run("--no-launch-cloudxr-runtime") == 0
    assert app.events[0] == ("launch", False)


def test_told_not_to_launch_the_launcher_starts_nothing():
    args = argparse.Namespace(launch_cloudxr_runtime=False)
    with televiz._cloudxr_runtime(args) as runtime:
        assert not runtime.owns_runtime


@pytest.mark.parametrize("mode", ["window", "none"])
def test_the_other_modes_start_no_runtime(app, monkeypatch, mode):
    window = SimpleNamespace(open=lambda: None, close=lambda: None)
    monkeypatch.setattr(televiz, "_make_window", lambda config: window)
    assert app.run("--mode", mode) == 0
    assert app.events == ["run"]


def test_the_wait_for_the_headset_can_be_bounded(app):
    assert app.run("--xr-wait", "5") == 0
    assert ("session", 5) in app.events


def test_ctrl_c_before_the_headset_connects_stops_the_runtime_and_exits_cleanly(
    app, monkeypatch
):
    def interrupted(config, wait_s):
        raise KeyboardInterrupt

    monkeypatch.setattr(televiz, "_make_session", interrupted)
    assert app.run() == 0
    assert app.events == [("launch", True), "runtime started", "runtime stopped"]


def test_sigterm_ends_the_wait_for_the_headset_as_ctrl_c_does(app, monkeypatch):
    def waiting(config, wait_s):
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(1.0)  # the app's handler raises into this wait
        raise AssertionError("the wait went on")

    monkeypatch.setattr(televiz, "_make_session", waiting)
    # A harmless handler first: if the app stopped installing its own, the
    # signal must fail this test, not end the test run.
    before = signal.signal(signal.SIGTERM, lambda *args: None)
    try:
        assert app.run() == 0
        assert signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL
    finally:
        signal.signal(signal.SIGTERM, before)
    assert app.events[-1] == "runtime stopped"


def test_a_session_that_cannot_be_made_stops_the_runtime(app, monkeypatch, caplog):
    def refused(config, wait_s):
        raise RuntimeError("no headset")

    monkeypatch.setattr(televiz, "_make_session", refused)
    with caplog.at_level("ERROR"):
        assert app.run() == 1
    assert app.events[-1] == "runtime stopped"
    # Said in one line, as the reason the run ended.
    assert [r.getMessage() for r in caplog.records] == ["no headset"]


@pytest.fixture()
def viz(monkeypatch):
    """In place of ``isaaccapture.viz``. ``viz.asked`` holds the extensions
    each session was asked with; ``viz.refuses(extensions)`` says which
    of those requests the runtime turns down."""
    viz = types.ModuleType("isaaccapture.viz")
    viz.asked, viz.configs, viz.refuses = [], [], lambda extensions: False

    def create(cfg):
        extensions = list(getattr(cfg, "required_extensions", []))
        viz.asked.append(extensions)
        viz.configs.append(cfg)
        if viz.refuses(extensions):
            raise RuntimeError("the runtime does not support an extension")
        return "session"

    viz.VizSessionConfig = SimpleNamespace
    viz.DisplayMode = SimpleNamespace(kXr="xr")
    viz.VizSession = SimpleNamespace(create=create)
    package = types.ModuleType("isaaccapture")
    package.viz = viz
    monkeypatch.setitem(sys.modules, "isaaccapture", package)
    monkeypatch.setitem(sys.modules, "isaaccapture.viz", viz)
    monkeypatch.setattr(televiz, "_require_same_gpu", lambda session: None)
    return viz


@pytest.mark.parametrize("wait_s", [televiz.WAIT_FOR_HEADSET, 7])
def test_the_session_is_told_how_long_to_wait_for_the_headset(viz, wait_s):
    assert televiz._make_session(NOTHING_BOUND, wait_s) == "session"
    assert viz.configs[0].xr_system_wait_seconds == wait_s


def test_a_runtime_without_the_controller_extensions_still_gets_a_session(
    viz, monkeypatch, caplog
):
    monkeypatch.setattr(
        controller_actions,
        "required_extensions_for_controllers",
        lambda: ["XR_controller_extension"],
    )
    viz.refuses = bool  # any session that asks for an extension
    with caplog.at_level("WARNING"):
        assert televiz._make_session(BOUND) == "session"
    assert viz.asked == [["XR_controller_extension"], []]
    assert "controller input disabled" in caplog.text


def test_a_config_that_binds_nothing_asks_for_no_controller_extensions(
    viz, monkeypatch, caplog
):
    monkeypatch.setattr(
        controller_actions,
        "required_extensions_for_controllers",
        lambda: ["XR_controller_extension"],
    )
    viz.refuses = bool  # any session that asks for an extension
    with caplog.at_level("WARNING"):
        assert televiz._make_session(NOTHING_BOUND) == "session"
    assert viz.asked == [[]]
    assert "controller input disabled" not in caplog.text


def test_a_headset_that_does_not_connect_in_time_is_not_waited_for_twice(
    viz, monkeypatch, caplog
):
    monkeypatch.setattr(
        controller_actions,
        "required_extensions_for_controllers",
        lambda: ["XR_controller_extension"],
    )

    def no_headset(cfg):
        viz.configs.append(SimpleNamespace(**vars(cfg)))
        raise RuntimeError(f"no headset after {cfg.xr_system_wait_seconds}s")

    viz.VizSession = SimpleNamespace(create=no_headset)
    with caplog.at_level("WARNING"):
        with pytest.raises(RuntimeError, match="no headset after 30s"):
            televiz._make_session(BOUND, 30)
    # Not an extension the runtime lacks: there is nothing to try without.
    assert [c.xr_system_wait_seconds for c in viz.configs] == [30]
    assert "controller input disabled" not in caplog.text


def test_without_the_extensions_the_headset_gets_the_whole_wait_and_its_own_error(
    viz, monkeypatch
):
    monkeypatch.setattr(
        controller_actions,
        "required_extensions_for_controllers",
        lambda: ["XR_controller_extension"],
    )

    def create(cfg):
        viz.configs.append(SimpleNamespace(**vars(cfg)))
        if getattr(cfg, "required_extensions", []):
            raise RuntimeError("requested extension is not advertised by the runtime")
        raise RuntimeError(f"no headset after {cfg.xr_system_wait_seconds}s")

    viz.VizSession = SimpleNamespace(create=create)
    with pytest.raises(RuntimeError, match="no headset after 30s"):
        televiz._make_session(BOUND, 30)
    assert [c.xr_system_wait_seconds for c in viz.configs] == [30, 30]


def test_a_held_space_is_one_press():
    clock = SimpleNamespace(now=10.0)
    key = televiz._HeldKey(clock=lambda: clock.now)
    assert not key.repeats()  # the press
    for _ in range(30):  # a second of the terminal's repeats
        clock.now += 1 / 30
        assert key.repeats()
    clock.now += televiz.SPACE_REPEAT_S + 0.01
    assert not key.repeats()  # a new press


def test_a_session_refused_without_any_extension_is_not_asked_for_twice(
    viz, monkeypatch
):
    monkeypatch.setattr(controller_actions, "required_extensions_for_controllers", list)
    viz.refuses = lambda extensions: True
    with pytest.raises(RuntimeError, match="does not support"):
        televiz._make_session(BOUND)
    assert viz.asked == [[]]
