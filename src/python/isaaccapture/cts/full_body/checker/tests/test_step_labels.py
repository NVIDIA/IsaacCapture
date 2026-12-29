# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A labels file that lacks a step cannot give a pass."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import synth

from cts_common.checks.base import Status
from full_body_cts.checks import build
from full_body_cts.labels import SCRIPT, STILL_LABELS, Step, StepTimeline
from full_body_cts.report import run

WELLFORMED = "segmentation.label_windows_wellformed"


def result(labels: tuple[str, ...]):
    steps = tuple(
        Step(index, label, index * 1000, index * 1000 + 900, False)
        for index, label in enumerate(labels)
    )
    [check] = build([WELLFORMED], StepTimeline(steps=steps))
    check.update(synth.frame())
    return check, check.result()


def test_a_take_with_every_step_labelled_is_well_formed():
    _, outcome = result(SCRIPT)
    assert outcome.status is Status.PASS
    assert outcome.detail.startswith(f"{len(SCRIPT)} windows")


@pytest.mark.parametrize("missing", SCRIPT)
def test_a_step_with_no_label_is_named_and_left_open(missing):
    check, outcome = result(tuple(label for label in SCRIPT if label != missing))
    assert outcome.status is Status.INSUFFICIENT_DATA and check.required
    assert outcome.measurements["steps_without_label"] == [missing]
    assert missing in outcome.detail


def test_a_take_that_would_pass_does_not_when_steps_have_no_label():
    frames = synth.arms_down_frames()
    assert run(synth.StubSource(frames)).verdict == "pass"
    times = [frame.sample_time_ns for frame in frames]
    only = Step(0, SCRIPT[0], min(times), max(times) + 1, True)
    report = run(synth.StubSource(frames), timeline=StepTimeline(steps=(only,)))
    [open_] = [r for r in report.results if r.name == WELLFORMED]
    assert open_.status is Status.INSUFFICIENT_DATA
    assert report.verdict != "pass"


def test_the_script_is_the_one_the_capture_cues():
    path = Path(__file__).resolve().parents[2] / "capture" / "session.py"
    spec = importlib.util.spec_from_file_location("capture_session", path)
    session = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(session)
    assert tuple(label for label, _, _ in session.STEPS) == SCRIPT
    assert session.STILL_LABELS == STILL_LABELS
