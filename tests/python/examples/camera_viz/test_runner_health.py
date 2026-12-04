# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runtime-health monitoring tests for VizRunner."""

from __future__ import annotations

import threading

import pytest

import isaaccapture_examples.camera_viz.pipeline.runner as runner_module
from isaaccapture_examples.camera_viz.pipeline import VizRunner


class _AliveThread:
    def is_alive(self) -> bool:
        return True

    def join(self, timeout: float) -> None:
        assert timeout == 0.1


def test_wait_propagates_health_check_failure() -> None:
    runner = VizRunner(object(), [], [])
    runner._render_thread = _AliveThread()
    checks = 0

    def health_check() -> None:
        nonlocal checks
        checks += 1
        raise RuntimeError("CloudXR runtime exited")

    with pytest.raises(RuntimeError, match="CloudXR runtime exited"):
        runner.wait(health_check=health_check)

    assert checks == 1


class _XrSession:
    """An XR session whose render() blocks while ``stuck`` is set."""

    def __init__(self) -> None:
        self.stuck = threading.Event()
        self.release = threading.Event()

    def is_xr_mode(self) -> bool:
        return True

    def render(self) -> None:
        if self.stuck.is_set():
            self.release.wait()
        self.release.wait(timeout=0.001)

    def should_close(self) -> bool:
        return False


def test_each_start_gets_its_own_worker_join(monkeypatch) -> None:
    monkeypatch.setattr(runner_module, "WORKER_JOIN_TIMEOUT_S", 0.2)
    session = _XrSession()
    runner = VizRunner(session, [], [])
    runner.start()
    assert runner.stop() is True

    # Restarted, the render thread now sticks: stop() must join it again
    # rather than report the first run's result.
    session.stuck.set()
    runner.start()
    try:
        assert runner.stop() is False
    finally:
        session.release.set()
        runner._render_thread.join()
