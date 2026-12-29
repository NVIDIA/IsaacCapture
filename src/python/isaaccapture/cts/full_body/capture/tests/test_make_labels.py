# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The sidecar, for devices that send slower and faster than the capture polls.

The capture loop runs as written, on a fake clock and a tracker that behaves like
``SchemaTracker``: a poll records every sample that arrived and keeps the last pose.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import synth

import make_labels
from full_body_cts.frames import NUM_JOINTS
from full_body_cts.labels import StepTimeline
from session import STEPS
from steps import KEYBOARD, Phase, Take, Window

SECOND = 1_000_000_000
BOOT_NS = 25_000 * SECOND
POSE = SimpleNamespace(
    all_joint_poses_tracked=True,
    joints=SimpleNamespace(
        positions=[(0.0, 1.0, 0.0)] * NUM_JOINTS,
        orientations=[(0.0, 0.0, 0.0, 1.0)] * NUM_JOINTS,
        is_valid=[True] * NUM_JOINTS,
    ),
)


class Clock:
    def __init__(self) -> None:
        self.now_ns = BOOT_NS

    def monotonic(self) -> float:
        return self.now_ns / SECOND

    def monotonic_ns(self) -> int:
        return self.now_ns

    def sleep(self, seconds: float) -> None:
        self.now_ns += round(seconds * SECOND)


class Suit:
    """The session and the tracker of a device that samples at ``rate_hz``."""

    deviceio_session = None

    def __init__(self, clock: Clock, rate_hz: float, stops_at_ns: int | None) -> None:
        self._clock = clock
        self._period_ns = round(SECOND / rate_hz)
        self._next_ns = clock.now_ns
        self._stops_at_ns = stops_at_ns
        self.recorded_ns: list[int] = []

    def get_tracker(self) -> Suit:
        return self

    def step(self) -> dict:
        until = self._clock.now_ns
        if self._stops_at_ns is not None:
            until = min(until, self._stops_at_ns)
        while self._next_ns <= until:
            self.recorded_ns.append(self._next_ns)
            self._next_ns += self._period_ns
        idle = SimpleNamespace(is_none=True)
        return {"controller_left": idle, "controller_right": idle}

    def get_body_pose(self, _session) -> SimpleNamespace | None:
        return POSE if self.recorded_ns else None


@pytest.fixture
def capture(monkeypatch):
    """``capture_panel`` without isaaccapture or viser, silent, on a fake clock."""
    for name in (
        "viser",
        "isaaccapture",
        "isaaccapture.cloudxr",
        "isaaccapture.cloudxr.oob_teleop_env",
        "isaaccapture.deviceio",
        "isaaccapture.retargeting_engine",
        "isaaccapture.retargeting_engine.deviceio_source_nodes",
        "isaaccapture.retargeting_engine.interface",
        "isaaccapture.retargeting_engine.tensor_types",
        "isaaccapture.retargeting_engine.tensor_types.indices",
        "isaaccapture.teleop_session_manager",
        "cts_common.panel.skeleton",
    ):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    for name in ("live", "capture_panel"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    module = importlib.import_module("capture_panel")
    monkeypatch.setattr(module, "time", Clock())
    monkeypatch.setattr(module.cues, "play", lambda _path: None)
    yield module
    for name in ("live", "capture_panel"):
        sys.modules.pop(name, None)


def record(
    capture, path: Path, rate_hz: float, stops_after_s: float | None = None
) -> tuple[Path, list[tuple[str, int, int]], tuple[Window, ...]]:
    """One take: the file, each step's label, press time and hold, and the panel's windows."""
    clock = capture.time
    stops_at = (
        None if stops_after_s is None else BOOT_NS + round(stops_after_s * SECOND)
    )
    suit = Suit(clock, rate_hz, stops_at)
    take = Take(cue_seconds={label: 1.0 for label, _, _ in STEPS}, end_tone_s=0.5)
    panel = capture.CapturePanel(MagicMock(), MagicMock(), path)
    monitor = capture.LiveFrameSource(suit, suit)
    performed: list[tuple[str, int, int]] = []

    def perform() -> object:
        """The performer presses as soon as the panel waits for it."""
        if take.phase is Phase.WAITING:
            hold = round(take.duration_s * SECOND)
            performed.append((take.label, clock.now_ns, hold))
            panel._key.set()
        return step()

    step, monitor.step = monitor.step, perform
    panel._draw_sidebar = lambda *_: None
    panel._loop(monitor, take)
    synth.write_recording(
        path,
        [
            synth.frame(i, sample_ns=sample_ns)
            for i, sample_ns in enumerate(suit.recorded_ns)
        ],
    )
    return path, performed, take.windows


@pytest.mark.parametrize("rate_hz", [20.0, 59.0, 60.0, 90.0, 240.0])
def test_every_window_is_where_the_pose_was_held(capture, tmp_path, rate_hz):
    recording, performed, windows = record(capture, tmp_path / "take.mcap", rate_hz)
    _, checks = make_labels.write(recording, windows)
    rows = {name: ok for name, ok, _ in checks}
    assert rows["frames recorded"] and rows["windows labelled"], checks

    steps = StepTimeline.beside(recording).steps
    assert [step.label for step in steps] == [label for label, _, _ in STEPS]
    # A pose begins on the poll that sees the press and ends on the first one after the hold.
    tolerance = 2 * round(capture.STEP_PERIOD_S * SECOND) + round(SECOND / rate_hz)
    for step, (label, pressed_ns, hold_ns) in zip(steps, performed, strict=True):
        assert step.label == label
        assert step.start_ns == pytest.approx(pressed_ns, abs=tolerance)
        assert step.end_ns == pytest.approx(pressed_ns + hold_ns, abs=tolerance)


def test_a_device_that_stops_is_reported_and_keeps_every_step(capture, tmp_path):
    """No step goes missing without a word: the checker sees a window with no frames."""
    recording, _, windows = record(
        capture, tmp_path / "take.mcap", 60.0, stops_after_s=40.0
    )
    _, checks = make_labels.write(recording, windows)
    rows = {name: (ok, detail) for name, ok, detail in checks}
    assert rows["frames recorded"][0] is False
    assert "t_pose_hold_close" in rows["frames recorded"][1]
    assert rows["windows labelled"][0] is False
    assert len(StepTimeline.beside(recording).steps) == len(STEPS)


def test_no_windows_writes_no_sidecar(tmp_path):
    recording = synth.write_recording(tmp_path / "take.mcap", synth.frames(10))
    sidecar, _ = make_labels.write(recording, [])
    assert sidecar is None
    assert StepTimeline.beside(recording) is None


def test_a_recording_with_no_records_keeps_its_labels(tmp_path):
    recording = synth.write_recording(tmp_path / "take.mcap", [])
    window = Window(0, "a_pose_still", BOOT_NS, BOOT_NS + SECOND, True, KEYBOARD)
    sidecar, checks = make_labels.write(recording, [window])
    assert sidecar is not None
    [step] = StepTimeline.beside(recording).steps
    assert (step.start_ns, step.end_ns) == (window.start_ns, window.end_ns)
    assert ("frames recorded", False) in [(name, ok) for name, ok, _ in checks]
