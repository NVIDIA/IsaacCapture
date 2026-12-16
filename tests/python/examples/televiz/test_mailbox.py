# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The mailbox between stages, and the short history the pose feed keeps.

A mailbox hands over the newest publish and nothing else: a slow consumer
skips, it never queues. The joins are the exception that needs more: they
match a pose to an image by exact timestamp and they poll, so two poses
published in quick succession used to lose the first. The pose mailbox
therefore keeps its last few publishes for ``newer_than``; every other
mailbox stays single-slot.
"""

from __future__ import annotations

import pytest

from isaaccapture_examples.televiz import app as televiz
from _app import SETUP_IDS, SETUPS, stand_in_session
from isaaccapture_examples.televiz.pipeline.config import AppConfig
from isaaccapture_examples.televiz.pipeline.mailbox import Mailbox


@pytest.mark.parametrize("history_size", [1, 4])
def test_latest_and_wait_return_only_the_newest(history_size):
    box = Mailbox("x", history_size=history_size)
    assert box.latest() is None and box.newer_than(0) == []
    for value in ("a", "b", "c"):
        box.publish(value)
    assert box.latest() == ("c", 3)
    assert box.wait_newer(0, timeout=0) == ("c", 3)  # "a" and "b" are skipped
    assert box.wait_newer(3, timeout=0) is None


def test_without_a_history_only_the_newest_can_be_found():
    box = Mailbox("x")
    for value in ("a", "b", "c"):
        box.publish(value)
    assert box.newer_than(0) == [("c", 3)]
    assert box.newer_than(3) == []


def test_a_history_keeps_the_last_few_in_order():
    box = Mailbox("x", history_size=3)
    for value in "abcde":
        box.publish(value)
    assert box.newer_than(0) == [("c", 3), ("d", 4), ("e", 5)]  # "a", "b" fell out
    assert box.newer_than(4) == [("e", 5)]
    assert box.newer_than(5) == []


def test_reading_the_history_consumes_nothing():
    """Two consumers each pass the last version they saw; neither takes
    anything away from the other."""
    box = Mailbox("x", history_size=4)
    box.publish("a")
    box.publish("b")
    assert box.newer_than(0) == box.newer_than(0) == [("a", 1), ("b", 2)]
    box.publish("c")
    assert box.newer_than(2) == [("c", 3)]  # the reader that saw up to "b"
    assert box.newer_than(0) == [("a", 1), ("b", 2), ("c", 3)]  # a slower one


@pytest.mark.parametrize("size", [0, -1])
def test_a_history_holds_at_least_the_newest(size):
    with pytest.raises(ValueError, match="history_size"):
        Mailbox("x", history_size=size)


@pytest.mark.parametrize("setup", SETUPS, ids=SETUP_IDS)
def test_only_the_pose_feed_keeps_a_history(setup, monkeypatch):
    """Images stay single-slot: several kept frames would pin the buffers
    their producer reuses."""
    made = {}

    class Recorded(Mailbox):
        def __init__(self, name="", **options) -> None:
            made[name] = options
            super().__init__(name, **options)

    monkeypatch.setattr(televiz, "Mailbox", Recorded)
    televiz.build_pipeline(AppConfig.load(setup.path), session=stand_in_session())
    pose_options = made.pop("pose_samples")
    assert pose_options == {"history_size": 16}
    assert made and all(options == {} for options in made.values())
