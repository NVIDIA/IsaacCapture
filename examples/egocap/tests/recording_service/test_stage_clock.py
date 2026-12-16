# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The clock that says where the time of starting or finishing a take went."""

from __future__ import annotations

import logging

import pytest

from recording_service.stage_clock import StageClock


class Time:
    """A clock the test moves."""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_the_line_names_each_stage_in_the_order_it_was_entered_and_what_no_stage_covers():
    time = Time()
    clock = StageClock(time)
    time.now += 0.010  # before any stage
    with clock.stage("seal"):
        time.now += 0.300
    with clock.stage("integrity check"):
        time.now += 0.620
    time.now += 0.070
    assert clock.seconds() == pytest.approx(1.0)
    assert clock.line() == "1000 ms (seal 300 ms, integrity check 620 ms, the rest 80 ms)"


def test_a_stage_entered_again_adds_to_its_time_and_one_that_raises_is_still_timed():
    time = Time()
    clock = StageClock(time)
    with clock.stage("checkpoint"):
        time.now += 0.004
    with pytest.raises(OSError, match="disk full"), clock.stage("checkpoint"):
        time.now += 0.006
        raise OSError("disk full")
    assert clock.line() == "10 ms (checkpoint 10 ms, the rest 0 ms)"


def test_an_operation_with_no_stage_is_its_time_alone():
    time = Time()
    clock = StageClock(time)
    time.now += 0.012
    assert clock.line() == "12 ms"


@pytest.mark.parametrize(("took", "level"), [(0.2, logging.INFO), (1.5, logging.WARNING)])
def test_it_is_logged_as_a_warning_only_when_it_took_longer_than_the_limit(caplog, took, level):
    time = Time()
    clock = StageClock(time)
    with clock.stage("seal"):
        time.now += took
    logger = logging.getLogger("isaaccapture.egocap.test_stage_clock")
    with caplog.at_level(logging.INFO, logger=logger.name):
        clock.log(logger, 1.0, "episode s/episode_3: stop")
    (record,) = caplog.records
    assert record.levelno == level
    assert (
        record.getMessage()
        == f"episode s/episode_3: stop took {took * 1e3:.0f} ms (seal {took * 1e3:.0f} ms, the rest 0 ms)"
    )
