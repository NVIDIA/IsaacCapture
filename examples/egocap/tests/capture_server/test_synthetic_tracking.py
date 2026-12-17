# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The shipped synthetic tracking mock, and the production adapter serving it beside one real SDK session."""

from __future__ import annotations

import numpy as np
import pytest

from capture_server import protocol as p
from capture_server.acquisition.isaac_capture import IsaacCaptureAdapter, TrackingSelection
from capture_server.acquisition.sdk_shape import MANUS_PLUGIN_NAME, ControllersSource, HandsSource, HeadSource
from capture_server.acquisition.tensor_indices import HeadInputIndex
from capture_server.launch import _restrict
from capture_server.mock.synthetic_tracking import SyntheticTracking
from tests.support import fake_isaac_capture


class _Clock:
    def __init__(self, t: float = 100.0) -> None:
        self.t = t

    def monotonic(self) -> float:
        return self.t


ALL = TrackingSelection(
    head=True, controller_left=True, controller_right=True, hand_left=True, hand_right=True,
    manus_enabled=True, manus_sensors=True,
)  # fmt: skip


def _ns(seconds: float) -> int:
    return int(seconds * 1e9)


NO_GROUPS = dict(head=False, controller_left=False, controller_right=False, hand_left=False, hand_right=False)


def _synthetic(devices, clock=None, selection=ALL) -> SyntheticTracking:
    tracking = SyntheticTracking(frozenset(devices), selection)
    tracking.start((clock or _Clock()).t)
    return tracking


def test_the_same_elapsed_time_gives_the_same_pose():
    a, b = _Clock(10.0), _Clock(500.0)
    first, second = _synthetic({"pico"}, a), _synthetic({"pico"}, b)
    a.t, b.t = 12.5, 502.5
    head_a = first.sample(_ns(a.t))["head"][HeadInputIndex.POSITION]
    head_b = second.sample(_ns(b.t))["head"][HeadInputIndex.POSITION]
    np.testing.assert_array_equal(head_a, head_b)
    a.t = 14.0
    assert not np.array_equal(first.sample(_ns(a.t))["head"][HeadInputIndex.POSITION], head_a)


def test_sample_fills_only_the_selected_groups():
    only_head = TrackingSelection(**{**NO_GROUPS, "head": True})
    assert set(_synthetic({"pico", "manus"}, selection=only_head).sample(_ns(105.0))) == {"head"}
    everything = _synthetic({"pico", "manus"}).sample(_ns(105.0))
    assert set(everything) == {"head", "controller_left", "controller_right", "hand_left", "hand_right"}
    assert all(not group.is_none for group in everything.values())


def test_sensor_fields_have_five_fingertips_per_glove():
    tracking = _synthetic({"manus"})
    tracking.sample(_ns(105.0))
    fields = tracking.sensor_fields("manus_left")
    assert fields["manus_left.sensor_present"] == 1
    assert len(fields["manus_left.sensor_positions"]) == len(fields["manus_left.sensor_orientations"]) == 5
    assert all(len(row) == 3 for row in fields["manus_left.sensor_positions"])
    assert all(len(row) == 4 for row in fields["manus_left.sensor_orientations"])


def _names(snapshot):
    return {pr.name for pr in snapshot[0]}, {d.type for d in snapshot[1]}, {d.id for d in snapshot[1]}


def test_status_lists_only_the_synthetic_devices():
    providers, kinds, ids = _names(_synthetic({"manus"}).status())
    assert providers == {MANUS_PLUGIN_NAME}
    assert kinds == {"hand"} and "device-headset" not in ids

    providers, kinds, ids = _names(_synthetic({"pico"}).status())
    assert providers == {"OpenXR Runtime"}  # no Manus provider
    assert kinds == {"headset", "controller"}

    providers, _, _ = _names(
        _synthetic({"manus"}, selection=TrackingSelection(**{**NO_GROUPS, "head": True})).status()
    )
    assert providers == set()  # Manus not requested


def test_status_adds_no_pico_row_when_only_manus_was_requested_with_both_mocked():
    only_gloves = _restrict(ALL, frozenset({"manus"}))
    providers, kinds, _ = _names(_synthetic({"pico", "manus"}, selection=only_gloves).status())
    assert providers == {MANUS_PLUGIN_NAME} and kinds == {"hand"}


def test_hands_without_the_glove_plugin_belong_to_the_headset():
    hands = TrackingSelection(**{**NO_GROUPS, "hand_left": True, "hand_right": True})
    assert _restrict(hands, frozenset({"manus"})) is None
    assert _restrict(hands, frozenset({"pico"})).hand_left
    providers, _, _ = _names(_synthetic({"pico"}, selection=_restrict(hands, frozenset({"pico"}))).status())
    assert providers == {"OpenXR Runtime"}


# --------------------------------------------------------------------------- IsaacCaptureAdapter with synthetic


class _Recorder:
    """Records the config the real session factory is handed and builds the fake session from it."""

    def __init__(self) -> None:
        self.configs: list = []
        self.sessions: list = []

    def __call__(self, config):
        self.configs.append(config)
        session = fake_isaac_capture.TeleopSession(config)
        self.sessions.append(session)
        return session


def _leaves(config) -> dict:
    kinds = {HeadSource: "head", ControllersSource: "controllers", HandsSource: "hands"}
    return {leaf: kinds[type(source)] for leaf, (source, _) in config.pipeline.outputs.items()}


def _adapter(synthetic_devices, recorder, clock=None, selection=ALL) -> IsaacCaptureAdapter:
    """An adapter over ``selection``, split between synthetic and real devices as launch.py splits it."""
    devices = frozenset(synthetic_devices)
    return IsaacCaptureAdapter(
        sdk=fake_isaac_capture,
        session_factory=recorder,
        selection=_restrict(selection, frozenset({"pico", "manus"}) - devices) if devices else selection,
        rate_hz=30,
        clock=clock or _Clock(),
        synthetic=SyntheticTracking(devices, _restrict(selection, devices)) if devices else None,
    )


@pytest.mark.parametrize(
    "synthetic,leaves,manus_plugin",
    [
        (set(), {"head", "controller_left", "controller_right", "hand_left", "hand_right"}, True),
        ({"pico"}, {"hand_left", "hand_right"}, True),
        ({"manus"}, {"head", "controller_left", "controller_right"}, False),
    ],
)
async def test_the_real_session_is_built_only_for_the_real_devices(synthetic, leaves, manus_plugin):
    recorder = _Recorder()
    adapter = _adapter(synthetic, recorder)
    await adapter.enter()
    try:
        assert len(recorder.configs) == 1
        config = recorder.configs[0]
        assert set(config.pipeline.outputs) == leaves
        assert any(pl.plugin_name == MANUS_PLUGIN_NAME for pl in config.plugins) is manus_plugin
        assert bool(config.trackers) is manus_plugin  # raw sensor trackers belong to the real Manus only
    finally:
        await adapter.close()


async def test_no_session_is_built_when_every_device_is_synthetic():
    recorder = _Recorder()
    clock = _Clock()
    adapter = _adapter({"pico", "manus"}, recorder, clock)
    await adapter.enter()
    try:
        sample_ns, fields = adapter._step_and_map_sync()
        assert recorder.configs == []
        assert sample_ns == int(clock.t * 1e9)
        assert fields["head.present"] == 1 and fields["hand_left.present"] == 1
        assert fields["manus_left.sensor_present"] == 1
        providers, devices = (await adapter.status(7)).providers, (await adapter.status(7)).devices
        assert {pr.name for pr in providers} == {"OpenXR Runtime", MANUS_PLUGIN_NAME}
        assert len(devices) == 5
    finally:
        await adapter.close()


async def test_a_mixed_sample_has_one_timestamp_with_synthetic_and_real_groups_both_valid():
    recorder = _Recorder()
    clock = _Clock()
    adapter = _adapter({"manus"}, recorder, clock)  # synthetic gloves, real headset and controllers
    await adapter.enter()
    try:
        clock.t += 1.0
        sample_ns, fields = adapter._step_and_map_sync()
        assert sample_ns == int(clock.t * 1e9)
        assert fields["head.present"] == 1  # from the real (fake) session
        assert fields["hand_left.present"] == 1 and fields["hand_right.present"] == 1  # synthetic
        status = await adapter.status(7)
        assert "device-headset" in {d.id for d in status.devices}  # real status kept
        assert {d.id for d in status.devices if d.type == "hand"} == {"device-hand-left", "device-hand-right"}
        assert [pr.name for pr in status.providers if pr.type == p.ProviderType.PLUGIN] == [MANUS_PLUGIN_NAME]
    finally:
        await adapter.close()


async def test_a_synthetic_pico_beside_real_manus_serves_the_headset_and_adds_no_manus_provider():
    adapter = _adapter({"pico"}, _Recorder())
    await adapter.enter()
    try:
        _, fields = adapter._step_and_map_sync()
        assert fields["head.present"] == 1 and fields["hand_left.present"] == 1
        status = await adapter.status(7)
        assert [pr.name for pr in status.providers].count(MANUS_PLUGIN_NAME) == 1  # the real one only
        assert [d.id for d in status.devices].count("device-headset") == 1
        assert [pr.name for pr in status.providers].count("OpenXR Runtime") == 1
    finally:
        await adapter.close()


async def test_close_closes_the_real_session():
    recorder = _Recorder()
    adapter = _adapter({"pico"}, recorder)
    await adapter.enter()
    session = recorder.sessions[0]
    assert session._entered
    await adapter.close()
    assert not session._entered


def test_sensor_fields_exist_on_the_first_sample_with_head_only_groups():
    selection = TrackingSelection(
        head=True, controller_left=False, controller_right=False, hand_left=False, hand_right=False,
        manus_enabled=True, manus_sensors=True,
    )  # fmt: skip
    tracking = _synthetic({"pico", "manus"}, selection=selection)
    assert set(tracking.sample(_ns(101.0))) == {"head"}
    for prefix in ("manus_left", "manus_right"):
        assert tracking.sensor_fields(prefix)[f"{prefix}.sensor_present"] == 1


async def test_a_plugin_only_real_request_builds_a_valid_graph_and_publishes_no_extra_stream():
    recorder = _Recorder()
    selection = TrackingSelection(
        head=True, controller_left=False, controller_right=False, hand_left=False, hand_right=False,
        manus_enabled=True,
    )  # fmt: skip
    adapter = _adapter({"pico"}, recorder, selection=selection)
    await adapter.enter()
    try:
        assert recorder.configs[0].pipeline.outputs  # the SDK refuses an empty graph
        _, fields = adapter._step_and_map_sync()
        assert fields["head.present"] == 1
        assert fields["hand_left.present"] == 0 and fields["hand_right.present"] == 0
        assert not [k for k in fields if "unpublished" in k]
    finally:
        await adapter.close()
