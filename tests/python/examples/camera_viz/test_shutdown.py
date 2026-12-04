# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""camera_viz shutdown and startup-error paths, run through camera_viz_child.py
(isaaccapture and the display stubbed, so only camera_viz's own signal handling
and teardown run for real)."""

from __future__ import annotations

import os
import signal
import time

import pytest

# The source stop bound in the child; a stuck stop takes this long.
STOP_TIMEOUT_S = 1.0
# A healthy source stop that is slow but within STOP_TIMEOUT_S.
SLOW_STOP_S = 0.6
# Interpreter startup and exit on top of the stop bound.
EXIT_SLACK_S = 5.0
STUCK_EXIT_STATUS = 1
TRACEBACK = "Traceback (most recent call last):"
CAUSE = "The above exception was the direct cause of the following exception:"
CONTEXT = "During handling of the above exception, another exception occurred:"
START_ERROR = "RuntimeError: cam_b start failed (synthetic)"
RUNTIME_ERROR = "RuntimeError: CloudXR runtime exited with code -11"
# The runner's bound on joining a worker thread, and its warning past it.
WORKER_JOIN_S = 5.0
RENDER_STUCK_WARNING = "render thread did not exit within 5s"


def _stuck_line(*names):
    return (
        "isaaccapture_examples.camera_viz.pipeline.runner.SourcesStuckError: "
        f"did not stop within {STOP_TIMEOUT_S:g}s: "
        + ", ".join(repr(name) for name in names)
    )


def _stuck_lines(child):
    return [line for line in child.lines if "did not stop" in line]


def _env(**extra):
    return {"CHILD_STOP_TIMEOUT_S": str(STOP_TIMEOUT_S), **extra}


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_stuck_source_stop_exits_bounded_after_one_signal(camera_viz_child, signum):
    child = camera_viz_child("sources", env=_env(CHILD_STUCK="cam_b"))
    child.wait_for("EVENT render")
    sent = time.monotonic()
    child.send_signal(signum)
    code = child.finish()
    elapsed = time.monotonic() - sent

    assert code == STUCK_EXIT_STATUS, child.output
    assert elapsed < STOP_TIMEOUT_S + EXIT_SLACK_S, child.output
    assert f"camera_viz: stopping (signal {int(signum)})..." in child.lines
    assert _stuck_lines(child) == [_stuck_line("cam_b")], child.output
    # No other exception was in flight: one traceback, ending in the stuck line.
    assert child.lines.count(TRACEBACK) == 1, child.output
    assert child.lines[-1] == _stuck_line("cam_b"), child.output
    # The sources after the stuck one still get stopped; neither the session
    # nor the launcher is touched while a stop is still running.
    assert "cam_c.stopped" in child.events
    assert child.events[-1] == "cam_c.stopped"
    assert "launcher.exit" not in child.events
    assert "session.destroy" not in child.events


# The teardown a healthy run does after one signal: each source is stopped
# once, in start order, before the session and the launcher.
HEALTHY_TEARDOWN = [
    "launcher.enter",
    "cam_a.start",
    "cam_b.start",
    "cam_c.start",
    "render",
    "cam_a.stop",
    "cam_a.stopped",
    "cam_b.stop",
    "cam_b.stopped",
    "cam_c.stop",
    "cam_c.stopped",
    "session.destroy",
    "launcher.exit",
]


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("stop_delay_s", [0.0, SLOW_STOP_S])
def test_healthy_teardown_stops_each_source_once_and_exits_0(
    camera_viz_child, signum, stop_delay_s
):
    child = camera_viz_child("sources", env=_env(CHILD_STOP_DELAY_S=str(stop_delay_s)))
    child.wait_for("EVENT render")
    child.send_signal(signum)
    code = child.finish()

    assert code == os.EX_OK, child.output
    assert child.events == HEALTHY_TEARDOWN, child.output
    assert _stuck_lines(child) == []
    assert TRACEBACK not in child.lines
    stopping = [line for line in child.lines if line.startswith("camera_viz: stopping")]
    assert stopping == [f"camera_viz: stopping (signal {int(signum)})..."]


# Window mode runs no launcher, so the stuck stop is its last event.
@pytest.mark.parametrize(
    ("mode", "last_event"), [("xr", "launcher.exit"), ("window", "cam_a.stop")]
)
def test_stuck_start_rollback_exits_bounded_with_the_start_error(
    camera_viz_child, mode, last_event
):
    # cam_b's start() fails; rolling back cam_a, whose stop() never returns.
    child = camera_viz_child(
        "sources",
        mode=mode,
        env=_env(CHILD_STUCK="cam_a", CHILD_START_FAIL="cam_b"),
    )
    child.wait_for("EVENT cam_a.stop")
    began = time.monotonic()
    code = child.finish()
    elapsed = time.monotonic() - began

    assert code == STUCK_EXIT_STATUS, child.output
    assert elapsed < STOP_TIMEOUT_S + EXIT_SLACK_S, child.output
    lines = child.lines
    assert lines.index(START_ERROR) < lines.index(CAUSE), child.output
    assert _stuck_lines(child) == [_stuck_line("cam_a")], child.output
    assert lines[-1] == _stuck_line("cam_a"), child.output
    assert child.events[-1] == last_event
    assert "cam_c.start" not in child.events
    assert "session.destroy" not in child.events


def test_every_stuck_source_is_named_in_rollback_order(camera_viz_child):
    child = camera_viz_child(
        "sources", env=_env(CHILD_STUCK="cam_a,cam_b", CHILD_START_FAIL="cam_c")
    )
    code = child.finish()

    assert code == STUCK_EXIT_STATUS, child.output
    assert _stuck_lines(child) == [_stuck_line("cam_b", "cam_a")], child.output


def test_error_in_flight_at_stuck_exit_is_printed(camera_viz_child):
    # The CloudXR runtime dies (health check raises) while a source is stuck:
    # the error must not vanish behind the stuck source.
    child = camera_viz_child(
        "sources", env=_env(CHILD_STUCK="cam_b", CHILD_HEALTH_FAIL="1")
    )
    code = child.finish()

    assert code == STUCK_EXIT_STATUS, child.output
    lines = child.lines
    assert lines.index(RUNTIME_ERROR) < lines.index(CONTEXT), child.output
    assert _stuck_lines(child) == [_stuck_line("cam_b")], child.output
    assert lines[-1] == _stuck_line("cam_b"), child.output
    assert "launcher.exit" not in child.events
    assert "session.destroy" not in child.events


def test_stuck_source_and_stuck_render_thread_are_both_reported(camera_viz_child):
    # The render thread is stuck in render() when the runtime dies, and a
    # source stop() never returns either: both are reported, and neither the
    # session nor the launcher is touched.
    child = camera_viz_child(
        "sources",
        env=_env(CHILD_STUCK="cam_b", CHILD_HEALTH_FAIL="1", CHILD_RENDER_STUCK="1"),
    )
    child.wait_for("EVENT render")
    began = time.monotonic()
    code = child.finish()
    elapsed = time.monotonic() - began

    assert code == STUCK_EXIT_STATUS, child.output
    assert elapsed < WORKER_JOIN_S + STOP_TIMEOUT_S + EXIT_SLACK_S, child.output
    lines = child.lines
    assert lines.count(RENDER_STUCK_WARNING) == 1, child.output
    assert lines.index(RENDER_STUCK_WARNING) < lines.index(TRACEBACK), child.output
    assert _stuck_lines(child) == [_stuck_line("cam_b")], child.output
    assert lines[-1] == _stuck_line("cam_b"), child.output
    assert "cam_c.stopped" in child.events
    assert "launcher.exit" not in child.events
    assert "session.destroy" not in child.events


RENDER_STUCK_LEFT_ALIVE = (
    "camera_viz: worker thread did not exit; leaving VizSession, "
    "the controller session and the CloudXR runtime alive to avoid "
    "use-after-free. Process will keep running until the stuck thread completes."
)


def test_signal_with_stuck_render_thread_still_stops_every_source(camera_viz_child):
    # render() never returns: a signal still gets the bounded worker join, its
    # warning, and every source stopped once; the session and the launcher are
    # left, and the stuck non-daemon thread keeps the process alive.
    child = camera_viz_child("sources", env=_env(CHILD_RENDER_STUCK="1"))
    child.wait_for("EVENT render.stuck")
    child.send_signal(signal.SIGINT)
    child.wait_for("Process will keep running", deadline_s=WORKER_JOIN_S + EXIT_SLACK_S)
    alive = child.running()
    child.kill()

    assert alive, child.output
    assert child.lines.count(RENDER_STUCK_WARNING) == 1, child.output
    assert child.events == [
        "launcher.enter",
        "cam_a.start",
        "cam_b.start",
        "cam_c.start",
        "render",
        "render.stuck",
        "cam_a.stop",
        "cam_a.stopped",
        "cam_b.stop",
        "cam_b.stopped",
        "cam_c.stop",
        "cam_c.stopped",
    ], child.output
    assert " ".join(child.output.split()).count(RENDER_STUCK_LEFT_ALIVE) == 1
    assert TRACEBACK not in child.lines


def test_signal_with_stuck_render_thread_and_stuck_source_exits_1(camera_viz_child):
    child = camera_viz_child(
        "sources", env=_env(CHILD_STUCK="cam_b", CHILD_RENDER_STUCK="1")
    )
    child.wait_for("EVENT render.stuck")
    sent = time.monotonic()
    child.send_signal(signal.SIGINT)
    code = child.finish(deadline_s=WORKER_JOIN_S + STOP_TIMEOUT_S + EXIT_SLACK_S)
    elapsed = time.monotonic() - sent

    assert code == STUCK_EXIT_STATUS, child.output
    assert elapsed < WORKER_JOIN_S + STOP_TIMEOUT_S + EXIT_SLACK_S, child.output
    lines = child.lines
    assert lines.count(RENDER_STUCK_WARNING) == 1, child.output
    assert lines.index(RENDER_STUCK_WARNING) < lines.index(TRACEBACK), child.output
    assert child.lines.count(TRACEBACK) == 1, child.output
    assert _stuck_lines(child) == [_stuck_line("cam_b")], child.output
    assert lines[-1] == _stuck_line("cam_b"), child.output
    assert "cam_c.stopped" in child.events
    assert "launcher.exit" not in child.events
    assert "session.destroy" not in child.events


def test_repeat_signals_do_not_cut_a_healthy_teardown_short(camera_viz_child):
    # A second and third Ctrl-C while slow sources stop must neither skip the
    # session / launcher cleanup nor change the exit status.
    child = camera_viz_child("sources", env=_env(CHILD_STOP_DELAY_S=str(SLOW_STOP_S)))
    for marker in ("EVENT render", "EVENT cam_a.stop", "EVENT cam_b.stop"):
        child.wait_for(marker)
        child.send_signal(signal.SIGINT)
    code = child.finish()

    assert code == os.EX_OK, child.output
    assert child.events == HEALTHY_TEARDOWN, child.output
    stopping = [line for line in child.lines if line.startswith("camera_viz: stopping")]
    assert stopping == [f"camera_viz: stopping (signal {int(signal.SIGINT)})..."] * 3
    assert _stuck_lines(child) == []
