# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A labels file that lacks a step cannot give a pass."""

from __future__ import annotations

import pytest
import synth

from cts_common.checks.base import Status
from hand_cts.checks import build
from hand_cts.labels import SCRIPT, Step, StepTimeline
from hand_cts.report import run

WELLFORMED = "segmentation.label_windows_wellformed"


def result(labels: tuple[str, ...]):
    steps = tuple(
        Step(index, label, index * 1000, index * 1000 + 900, False)
        for index, label in enumerate(labels)
    )
    [check] = build([WELLFORMED], StepTimeline(steps=steps))
    check.update(synth.frame(0, "left"))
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
    frames = [
        synth.frame(i, side, synth.right_local(0.02 * i), wrist=(0.2 + 0.001 * i, 1, 0))
        for i in range(60)
        for side in ("left", "right")
    ]
    assert run(synth.StubSource(frames)).verdict == "pass"
    times = [frame.sample_time_ns for frame in frames]
    only = Step(0, SCRIPT[0], min(times), max(times) + 1, True)
    report = run(synth.StubSource(frames), timeline=StepTimeline(steps=(only,)))
    [open_] = [r for r in report.results if r.name == WELLFORMED]
    assert open_.status is Status.INSUFFICIENT_DATA
    assert report.verdict != "pass"
