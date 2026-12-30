# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``clock.latency_overrides``: delivery-declared latencies by source type, gated on a session source type."""

import pytest

from egocap_to_human1m import metadata as meta

OVERRIDES = {"when_session_streams": "arrival_cam", "latency_s": {"arrival_cam": 0.083, "pico": 0.0, "manus": 0.0}}


class FakeTake:
    def __init__(self, sources, recorded=None):
        self._config = {
            "video_sources": [s for s in sources if s["type"] == "arrival_cam"],
            "numeric_sources": [s for s in sources if s["type"] != "arrival_cam"],
        }
        self.attrs = {"latency": recorded} if recorded else {}

    def session_yaml(self, name):
        return self._config


def _delivery(spec=OVERRIDES):
    return meta.load({"version": meta.VERSION, "clock": {"latency_overrides": spec}})


SOURCES = [
    {"name": "cam", "type": "arrival_cam", "latency": 0.5},
    {"name": "ctl", "type": "pico", "latency": 0.2},
    {"name": "glove", "type": "manus"},
    {"name": "other", "type": "imu", "latency": 0.01},
]


def test_override_applies_to_listed_types_over_recorded_latency():
    take = FakeTake(SOURCES, recorded={"cam": 0.9})
    delivery = _delivery()
    assert meta.source_latency(take, "cam", delivery) == (0.083, "delivery_override")
    assert meta.source_latency(take, "ctl", delivery) == (0.0, "delivery_override")
    assert meta.source_latency(take, "glove", delivery) == (0.0, "delivery_override")
    assert meta.source_latency(take, "other", delivery) == (0.01, "config")


def test_unlisted_session_ignores_the_mapping():
    take = FakeTake([s for s in SOURCES if s["type"] != "arrival_cam"])
    assert meta.source_latency(take, "ctl", _delivery()) == (0.2, "config")
    assert meta.source_latency(FakeTake(SOURCES), "ctl") == (0.2, "config")


@pytest.mark.parametrize(
    "spec",
    [
        "x",
        {"latency_s": {"pico": 0.0}},
        {"when_session_streams": "", "latency_s": {"pico": 0.0}},
        {"when_session_streams": "a", "latency_s": {}},
        {"when_session_streams": "a", "latency_s": {"pico": -1}},
        {"when_session_streams": "a", "latency_s": {"pico": float("nan")}},
        {"when_session_streams": "a", "latency_s": {"pico": "0.1"}},
        {"when_session_streams": "a", "latency_s": {"": 0.1}},
    ],
)
def test_malformed_mapping_is_rejected(spec):
    with pytest.raises(ValueError, match="latency_overrides"):
        _delivery(spec)


def test_receive_derived_times_are_qualified_only_by_a_latency_the_episode_recorded():
    take = FakeTake(SOURCES, recorded={"cam": 0.9})
    take.qualified = lambda source: True  # the recorded capture clock is qualified for every source
    plain = meta.load({"version": meta.VERSION})
    click = meta.load({"version": meta.VERSION, "clock": {"latency": meta.LATENCY_CLICK_REFERENCE}})
    assert meta.timing_qualified(take, "ctl", plain)  # the capture clock itself is used
    assert meta.timing_qualified(take, "cam", click)  # the episode recorded this latency
    assert not meta.timing_qualified(take, "ctl", click)  # only the session config states it
    overridden = _delivery()
    overridden.latency = meta.LATENCY_CLICK_REFERENCE
    assert not meta.timing_qualified(take, "cam", overridden)  # the delivery supplies it
