# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The stop request a signal handler sets (pipeline/lifecycle.py)."""

from __future__ import annotations

import os
import signal
import time

from isaaccapture_examples.televiz.pipeline import lifecycle
from isaaccapture_examples.televiz.pipeline.lifecycle import StopFlag


def test_a_flag_that_is_set_ends_the_wait_at_once():
    flag = StopFlag()
    assert not flag.is_set()
    flag.set()
    began = time.monotonic()
    assert flag.wait(5.0) is True
    assert time.monotonic() - began < 1.0


def test_a_flag_that_is_not_set_waits_out_its_timeout():
    flag = StopFlag()
    began = time.monotonic()
    assert flag.wait(0.05) is False
    assert time.monotonic() - began >= 0.05


def test_a_signal_that_arrives_during_the_wait_ends_it(monkeypatch):
    flag = StopFlag()
    naps = []

    def nap(seconds):
        # Inside wait(): the handler runs in this thread, as Ctrl-C's does.
        naps.append(seconds)
        os.kill(os.getpid(), signal.SIGUSR1)

    monkeypatch.setattr(lifecycle.time, "sleep", nap)
    previous = signal.signal(signal.SIGUSR1, lambda signum, frame: flag.set())
    try:
        assert flag.wait(5.0) is True
    finally:
        signal.signal(signal.SIGUSR1, previous)
    assert len(naps) == 1
