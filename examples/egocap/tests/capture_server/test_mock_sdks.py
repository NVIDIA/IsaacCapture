# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the SDK-shaped test double (tests.support.fake_isaac_capture), the synthetic operator it shares
with the shipped mock, and the production adapter that consumes it.

Deliberately NOT protocol-shaped-generator tests: most assertions here either call the double's classes
directly in their own native shape (TeleopSession.step()/get_status()), or go through the real
IsaacCaptureAdapter/Acquisition path via tests.support.fake_isaac_capture.build_mock_source_factory.
"""

from __future__ import annotations

import numpy as np
import pytest

from capture_server import protocol as p
from capture_server.acquisition import Acquisition, SourceError, isaac_capture, sdk_shape
from capture_server.acquisition.tensor_indices import (
    ControllerInputIndex,
    HandInputIndex,
    HandJointIndex,
    HeadInputIndex,
)
from capture_server.mock import synthetic_tracking as st
from tests.support import fake_isaac_capture as mic
from tests.support.fake_isaac_capture import build_mock_source_factory

# ---------------------------------------------------------------------------
# synthetic_tracking: deterministic motion math (private, white-box).
# ---------------------------------------------------------------------------


def test_operator_core_is_deterministic_for_time():
    head_a, left_a, right_a = st.Operator().core(2.5)
    head_b, left_b, right_b = st.Operator().core(2.5)
    np.testing.assert_array_equal(head_a, head_b)
    np.testing.assert_array_equal(left_a.joints, left_b.joints)
    np.testing.assert_array_equal(right_a.joints, right_b.joints)


def test_operator_head_height_is_near_configured_constant():
    head, _, _ = st.Operator().core(0.0)
    assert abs(float(head[1]) - st.HEAD_HEIGHT_M) < 0.05


def test_rotation_helpers_round_trip_through_quaternion():
    for fn, angle in ((st._rot_x, 0.3), (st._rot_y, -0.6), (st._rot_z, 1.1)):
        m = fn(angle)
        q = st._mat_to_quat(m)
        assert q.shape == (4,)
        np.testing.assert_allclose(np.linalg.norm(q), 1.0, atol=1e-9)
        assert q[3] >= 0.0


def test_mat_to_quat_covers_every_largest_diagonal_branch():
    for matrix in (
        np.diag([1.0, -1.0, -1.0]),
        np.diag([-1.0, 1.0, -1.0]),
        np.diag([-1.0, -1.0, 1.0]),
    ):
        q = st._mat_to_quat(matrix)
        assert q.shape == (4,)
        np.testing.assert_allclose(np.linalg.norm(q), 1.0, atol=1e-9)


def test_min_jerk_clamps_and_is_monotonic_increasing():
    assert st._min_jerk(-1.0) == 0.0
    assert st._min_jerk(2.0) == 1.0
    xs = [0.0, 0.25, 0.5, 0.75, 1.0]
    ys = [st._min_jerk(x) for x in xs]
    assert ys == sorted(ys)


def test_hand_joint_radii_matches_joint_name_count_and_order():
    assert len(mic.HAND_JOINT_RADII) == 26
    assert mic.HAND_JOINT_RADII[0] == 0.045  # PALM
    assert mic.HAND_JOINT_RADII[1] == 0.014  # WRIST
    assert mic.HAND_JOINT_RADII[-1] == 0.005  # LITTLE_TIP


def test_joint_radius_rejects_unrecognized_name():
    with pytest.raises(AssertionError):
        sdk_shape._joint_radius("NOT_A_JOINT")


def test_hand_joint_index_matches_protocol_openxr_layout():
    assert p.HAND_JOINT_NAMES[0] == "PALM"
    assert p.HAND_JOINT_NAMES[1] == "WRIST"
    assert [j.name for j in HandJointIndex] == list(p.HAND_JOINT_NAMES)


# ---------------------------------------------------------------------------
# OptionalTensorGroup: the real is_none/__getitem__/__setitem__ contract.
# ---------------------------------------------------------------------------


def test_optional_tensor_group_starts_absent_and_raises_on_read():
    group = mic.OptionalTensorGroup(len(HeadInputIndex))
    assert group.is_none
    with pytest.raises(ValueError):
        _ = group[HeadInputIndex.POSITION]


def test_optional_tensor_group_setitem_makes_it_present():
    group = mic.OptionalTensorGroup(len(HeadInputIndex))
    group[HeadInputIndex.POSITION] = np.zeros(3, dtype=np.float32)
    assert not group.is_none
    np.testing.assert_array_equal(group[HeadInputIndex.POSITION], np.zeros(3, dtype=np.float32))


# ---------------------------------------------------------------------------
# TeleopSession: construction, step(), fault injection, status.
# ---------------------------------------------------------------------------


def _full_config() -> mic.TeleopSessionConfig:
    head = mic.HeadSource(name="head")
    controllers = mic.ControllersSource(name="controllers")
    hands = mic.HandsSource(name="hands")
    pipeline = mic.OutputCombiner(
        {
            "head": head.output("head"),
            "controller_left": controllers.output(mic.ControllersSource.LEFT),
            "controller_right": controllers.output(mic.ControllersSource.RIGHT),
            "hand_left": hands.output(mic.HandsSource.LEFT),
            "hand_right": hands.output(mic.HandsSource.RIGHT),
        }
    )
    plugins = [mic.PluginConfig(plugin_name=mic.MANUS_PLUGIN_NAME, plugin_root_id="manus", search_paths=[])]
    return mic.TeleopSessionConfig(app_name="test", pipeline=pipeline, plugins=plugins)


def test_mock_manus_plugin_name_is_the_manifest_name_the_adapter_requests():
    assert mic.MANUS_PLUGIN_NAME == isaac_capture.MANUS_PLUGIN_NAME == "manus_hand_plugin"


def test_mock_ignores_a_plugin_request_that_does_not_use_the_manifest_name():
    plugins = [mic.PluginConfig(plugin_name="Manus", plugin_root_id="manus", search_paths=[])]
    config = mic.TeleopSessionConfig(
        app_name="test",
        pipeline=mic.OutputCombiner({"head": mic.HeadSource(name="head").output("head")}),
        plugins=plugins,
    )
    with mic.TeleopSession(config, scenario="demo", seed=0) as session:
        status = session.get_status()
    assert all(pr.type != mic.ProviderType.PLUGIN for pr in status.providers)


def test_teleop_session_step_before_enter_raises():
    session = mic.TeleopSession(_full_config(), scenario="demo", seed=0)
    with pytest.raises(RuntimeError, match="before __enter__"):
        session.step()


def test_teleop_session_step_returns_only_configured_leaves():
    config = mic.TeleopSessionConfig(
        app_name="test",
        pipeline=mic.OutputCombiner({"head": mic.HeadSource(name="head").output("head")}),
    )
    with mic.TeleopSession(config, scenario="demo", seed=0) as session:
        result = session.step()
    assert set(result) == {"head"}
    assert not result["head"].is_none
    assert result["head"][HeadInputIndex.POSITION].shape == (3,)


def test_teleop_session_step_populates_every_group_shape():
    with mic.TeleopSession(_full_config(), scenario="demo", seed=1) as session:
        result = session.step()
    assert result["head"][HeadInputIndex.ORIENTATION].shape == (4,)
    assert len(ControllerInputIndex) == 14
    assert result["controller_left"][ControllerInputIndex.GRIP_POSITION].shape == (3,)
    assert result["hand_right"][HandInputIndex.JOINT_POSITIONS].shape == (26, 3)
    assert result["hand_right"][HandInputIndex.JOINT_RADII].shape == (26,)


def test_teleop_session_step_is_deterministic_for_a_fixed_clock():
    class _FixedClock:
        def monotonic(self) -> float:
            return 10.0

    config = mic.TeleopSessionConfig(
        app_name="test",
        pipeline=mic.OutputCombiner({"head": mic.HeadSource(name="head").output("head")}),
    )
    with mic.TeleopSession(config, scenario="demo", seed=3, clock=_FixedClock()) as session:
        a = session.step()
    with mic.TeleopSession(config, scenario="demo", seed=3, clock=_FixedClock()) as session:
        b = session.step()
    np.testing.assert_array_equal(a["head"][HeadInputIndex.POSITION], b["head"][HeadInputIndex.POSITION])


class _SettableClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now


def _step_at(elapsed: float, **delays):
    clock = _SettableClock()
    with mic.TeleopSession(_full_config(), scenario="demo", seed=2, clock=clock, **delays) as session:
        clock.now = elapsed
        return session.step()


def _controller_position(result):
    return result["controller_left"][ControllerInputIndex.GRIP_POSITION]


def _hand_positions(result):
    return result["hand_left"][HandInputIndex.JOINT_POSITIONS]


def _head_position(result):
    return result["head"][HeadInputIndex.POSITION]


def _equal(a, b):
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_zero_delay_output_matches_the_session_built_without_delay_options():
    plain, zero = _step_at(5.0), _step_at(5.0, controller_delay_s=0.0, glove_delay_s=0.0, delay_jitter_s=0.0)
    for read in (_head_position, _controller_position, _hand_positions):
        _equal(read(plain), read(zero))
    for index in ControllerInputIndex:
        _equal(plain["controller_right"][index], zero["controller_right"][index])


def test_a_delayed_controller_shows_the_pose_from_the_delay_earlier_and_the_head_is_unchanged():
    delayed, earlier, now = _step_at(5.0, controller_delay_s=0.3), _step_at(4.7), _step_at(5.0)
    _equal(_controller_position(delayed), _controller_position(earlier))
    assert not np.allclose(_controller_position(delayed), _controller_position(now))
    _equal(_head_position(delayed), _head_position(now))


def test_the_glove_and_controller_delays_are_independent():
    glove_only = _step_at(5.0, glove_delay_s=0.3)
    controller_only = _step_at(5.0, controller_delay_s=0.3)
    now, earlier = _step_at(5.0), _step_at(4.7)
    _equal(_hand_positions(glove_only), _hand_positions(earlier))
    _equal(_controller_position(glove_only), _controller_position(now))
    _equal(_controller_position(controller_only), _controller_position(earlier))
    _equal(_hand_positions(controller_only), _hand_positions(now))


def _entered_session(**delays):
    session = mic.TeleopSession(_full_config(), scenario="demo", seed=7, clock=_SettableClock(), **delays)
    return session.__enter__()


def test_jitter_is_deterministic_for_a_seed_and_bounded_by_the_jitter():
    kwargs = {"controller_delay_s": 0.2, "delay_jitter_s": 0.05}
    session_a, session_b = _entered_session(**kwargs), _entered_session(**kwargs)
    a = [session_a._delayed(10.0, "controller") for _ in range(50)]
    b = [session_b._delayed(10.0, "controller") for _ in range(50)]
    assert a == b
    assert len(set(a)) > 1
    assert all(10.0 - 0.25 - 1e-9 <= value <= 10.0 - 0.15 + 1e-9 for value in a)


def test_a_delay_never_reaches_before_the_start_of_the_session():
    session = _entered_session(controller_delay_s=0.01, glove_delay_s=5.0, delay_jitter_s=0.5)
    assert all(session._delayed(0.1, "controller") >= 0.0 for _ in range(50))
    assert session._delayed(1.0, "glove") == 0.0


def test_a_source_without_a_delay_reads_the_current_instant_exactly():
    assert _entered_session(controller_delay_s=0.2)._delayed(3.0, "glove") == 3.0


def test_jitter_never_moves_a_source_that_has_no_delay():
    session = _entered_session(controller_delay_s=0.2, delay_jitter_s=0.5)
    assert all(session._delayed(3.0, "glove") == 3.0 for _ in range(50))


def test_startup_error_fault_raises_on_enter():
    session = mic.TeleopSession(_full_config(), scenario="demo", seed=0, faults={"startup_error"})
    with pytest.raises(RuntimeError, match="startup_error"):
        session.__enter__()


def test_fatal_acquisition_error_fault_raises_after_threshold_steps():
    config = mic.TeleopSessionConfig(
        app_name="test",
        pipeline=mic.OutputCombiner({"head": mic.HeadSource(name="head").output("head")}),
    )
    with mic.TeleopSession(config, scenario="demo", seed=0, faults={"fatal_acquisition_error"}) as session:
        for _ in range(session._FATAL_AFTER_STEPS - 1):
            session.step()
        with pytest.raises(RuntimeError, match="exited"):
            session.step()


def test_set_faults_takes_effect_live_on_an_already_entered_session():
    config = mic.TeleopSessionConfig(
        app_name="test",
        pipeline=mic.OutputCombiner({"head": mic.HeadSource(name="head").output("head")}),
    )
    with mic.TeleopSession(config, scenario="demo", seed=0) as session:
        session.step()  # no fault yet
        session.set_faults({"fatal_acquisition_error"})
        session.frame_count = session._FATAL_AFTER_STEPS
        with pytest.raises(RuntimeError):
            session.step()


def test_get_status_omits_manus_without_plugin_request():
    config = mic.TeleopSessionConfig(
        app_name="test",
        pipeline=mic.OutputCombiner({"head": mic.HeadSource(name="head").output("head")}),
    )
    with mic.TeleopSession(config, scenario="demo", seed=0) as session:
        status = session.get_status()
    assert all(pr.name != mic.MANUS_PLUGIN_NAME for pr in status.providers)
    assert all("hand" not in d.id for d in status.devices)


def test_get_status_includes_manus_when_plugin_enabled():
    with mic.TeleopSession(_full_config(), scenario="demo", seed=0) as session:
        status = session.get_status()
    manus = next(pr for pr in status.providers if pr.name == mic.MANUS_PLUGIN_NAME)
    assert manus.status == mic.ProviderState.AVAILABLE
    hand_devices = [d for d in status.devices if d.provider_id == manus.id]
    assert len(hand_devices) == 2


def test_get_status_declares_controllers_regardless_of_leaf_label():
    """Controller device inventory must be derived from the configured
    ControllersSource + its LEFT/RIGHT selector, not from whatever leaf
    label an application's OutputCombiner dict happens to use -- an
    application is free to key its graph's outputs with arbitrary
    strings; that labeling must never make an otherwise-selected real
    controller vanish from inventory."""
    controllers = mic.ControllersSource(name="controllers")
    config = mic.TeleopSessionConfig(
        app_name="test",
        pipeline=mic.OutputCombiner(
            {
                "my_left_stick": controllers.output(mic.ControllersSource.LEFT),
                "weird-key-2": controllers.output(mic.ControllersSource.RIGHT),
            }
        ),
    )
    with mic.TeleopSession(config, scenario="demo", seed=0) as session:
        status = session.get_status()
        fields = session.step()
    device_ids = {d.id for d in status.devices}
    assert "device-controller-left" in device_ids
    assert "device-controller-right" in device_ids
    assert set(fields) == {"my_left_stick", "weird-key-2"}


def test_provider_failed_fault_degrades_manus_and_both_hand_devices():
    with mic.TeleopSession(_full_config(), scenario="demo", seed=0, faults={"provider_failed"}) as session:
        status = session.get_status()
    manus = next(pr for pr in status.providers if pr.name == mic.MANUS_PLUGIN_NAME)
    assert manus.status == mic.ProviderState.FAILED
    hands = [d for d in status.devices if d.provider_id == manus.id]
    assert all(d.status == mic.DeviceState.UNAVAILABLE for d in hands)


def test_sample_freeze_fault_repeats_head_position():
    config = mic.TeleopSessionConfig(
        app_name="test",
        pipeline=mic.OutputCombiner({"head": mic.HeadSource(name="head").output("head")}),
    )
    positions = []

    class _AdvancingClock:
        def __init__(self) -> None:
            self.t = 0.0

        def monotonic(self) -> float:
            self.t += 0.05
            return self.t

    clock = _AdvancingClock()
    with mic.TeleopSession(config, scenario="demo", seed=0, faults={"sample_freeze"}, clock=clock) as session:
        for _ in range(3):
            positions.append(np.array(session.step()["head"][HeadInputIndex.POSITION]))
    assert all(np.array_equal(positions[0], pos) for pos in positions[1:])


# ---------------------------------------------------------------------------
# mock_depthai: Pipeline/MessageQueue, faults, pacing, calibration.
# ---------------------------------------------------------------------------


class _FakeClock:
    """A fully controllable clock -- no real-time wall-clock race:
    ``advance()`` is the only thing that ever moves time forward."""

    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def monotonic(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def _poll_at(queue, clock, start: float, offsets) -> list[bool]:
    """Poll at ``start`` plus each offset; True where a frame came."""
    got = []
    for offset in offsets:
        clock.t = start + offset
        got.append(queue.tryGet() is not None)
    return got


def _after_each_frame(count: int, later: float = 0.0) -> list[float]:
    """Poll offsets one frame interval apart at 10 fps, each 0.03 s after a frame becomes due.

    ``later`` moves every poll but the first a little further. A stall cycle starts at the first frame asked for
    with the fault on, so that keeps the later polls clear of the instants at which a stall begins or ends: no
    result then hangs on the last bit of a float.
    """
    return [0.13 + 0.1 * k + (later if k else 0.0) for k in range(count)]


# ---------------------------------------------------------------------------
# Same-adapter path: through IsaacCaptureAdapter/DepthAIAdapter/Acquisition,
# not a protocol-shaped generator called directly.
# ---------------------------------------------------------------------------


async def test_adapter_path_produces_a_valid_tracking_payload():
    factory = build_mock_source_factory(scenario="demo", seed=1)
    begin = p.BeginRequest(
        tracking=p.TrackingConfig(sources=(p.SourceType.HEAD, p.SourceType.CONTROLLERS, p.SourceType.HANDS)),
        plugins=(p.PluginRequest(plugin=p.PluginType.MANUS, enabled=True),),
    )
    acq: Acquisition = factory(begin)
    await acq.enter()
    try:
        _, fields = await acq.next_tracking_sample()
        payload = p.encode_tracking_frame(fields)
        assert len(payload) == p.IC_TRACKING_V1_PAYLOAD_SIZE
        status = await acq.status(123)
        assert any(pr.plugin == p.PluginType.MANUS for pr in status.providers)
    finally:
        await acq.close()


async def test_adapter_path_capture_time_ns_is_frozen_at_the_real_sample_point():
    """capture_time_ns marks the host SAMPLING step (step()), not later
    publish/assembly time. Make the mapping work that
    runs AFTER step() artificially slow (advances the injected clock),
    and confirm the returned timestamp reflects the moment BEFORE that
    slow work ran, not after -- proving the value is captured eagerly at
    the real sample point and never re-read later."""
    factory = build_mock_source_factory(scenario="demo", seed=1)
    begin = p.BeginRequest(tracking=p.TrackingConfig(sources=(p.SourceType.HEAD,)))
    acq: Acquisition = factory(begin)
    await acq.enter()
    try:
        adapter = acq.tracking
        assert adapter is not None
        # build_mock_source_factory wires the real wall-clock MonotonicClock
        # by default -- swap in a fully controllable one for this test. Only
        # the sync methods are called directly below, which don't depend on
        # adapter._deadline (only the async pacing wrapper does), so this
        # swap needs no further adapter state fixup.
        fake_clock = _FakeClock(t=100.0)
        adapter._clock = fake_clock
        before_ns = int(fake_clock.monotonic() * 1_000_000_000)
        real_map_tracking = adapter._map_tracking

        def slow_map_tracking(native):
            # Simulate a slow mapping/encode step by advancing the SAME
            # clock the timestamp was (or wasn't) captured from.
            fake_clock.advance(5.0)
            return real_map_tracking(native)

        adapter._map_tracking = slow_map_tracking
        sample_time_ns, _ = adapter._step_and_map_sync()
        # The returned timestamp must equal BEFORE the 5s advance exactly,
        # not 5s later -- proves it was stamped prior to step()/mapping,
        # not read again afterward.
        assert sample_time_ns == before_ns
    finally:
        adapter._map_tracking = real_map_tracking
        await acq.close()


async def test_adapter_path_startup_error_raises_source_error():
    factory = build_mock_source_factory(scenario="demo", seed=1, ic_faults={"startup_error"})
    begin = p.BeginRequest(tracking=p.TrackingConfig(sources=(p.SourceType.HEAD,)))
    acq = factory(begin)
    with pytest.raises(SourceError):
        await acq.enter()


async def test_adapter_path_required_manus_plugin_load_failure_raises_source_error():
    """A required Manus plugin that fails to load must fail session
    establishment entirely (IC_ERROR) -- distinct from
    test_adapter_path_manus_requested_but_unavailable_with_head_and_
    controllers above, which uses provider_failed to degrade an already
    -loaded plugin post-entry without failing enter() at all."""
    factory = build_mock_source_factory(scenario="demo", seed=1, ic_faults={"manus_plugin_load_failed"})
    begin = p.BeginRequest(
        tracking=p.TrackingConfig(sources=(p.SourceType.HEAD,)),
        plugins=(p.PluginRequest(plugin=p.PluginType.MANUS, enabled=True, required=True),),
    )
    acq = factory(begin)
    with pytest.raises(SourceError):
        await acq.enter()


async def test_adapter_path_optional_manus_plugin_undiscovered_omits_inventory_without_raising():
    """The same load-failure fault on an OPTIONAL (required=False, the
    PluginRequest default) Manus plugin must not fail session
    establishment -- enter() succeeds and head tracking proceeds
    normally. Unlike test_adapter_path_manus_requested_but_unavailable_
    with_head_and_controllers below (provider_failed: a plugin that DID
    launch and later failed, genuinely FAILED/UNAVAILABLE), an optional
    plugin the real SDK could never discover at startup in the first
    place gets NO inventory entry at all -- same as never having been
    requested -- matching TeleopSession._resolve_plugin's silent skip."""
    factory = build_mock_source_factory(scenario="demo", seed=1, ic_faults={"manus_plugin_load_failed"})
    begin = p.BeginRequest(
        tracking=p.TrackingConfig(sources=(p.SourceType.HEAD,)),
        plugins=(p.PluginRequest(plugin=p.PluginType.MANUS, enabled=True, required=False),),
    )
    acq = factory(begin)
    await acq.enter()
    try:
        _, fields = await acq.next_tracking_sample()
        assert fields["head.present"] == 1
        status = await acq.status(1)
        assert not any(pr.plugin == p.PluginType.MANUS for pr in status.providers)
        assert "device-hand-left" not in {d.id for d in status.devices}
        assert "device-hand-right" not in {d.id for d in status.devices}
    finally:
        await acq.close()


async def test_adapter_path_undiscovered_vs_launched_then_failed_manus_are_distinct():
    """The two "no usable Manus" scenarios must map to genuinely
    different statuses, not collapse into one: an optional plugin that
    could never be discovered (manus_plugin_load_failed) gets absent
    inventory, while a plugin that DID launch and later failed
    (provider_failed) is reported FAILED/UNAVAILABLE and keeps its
    inventory entries."""
    begin = p.BeginRequest(
        tracking=p.TrackingConfig(sources=(p.SourceType.HEAD,)),
        plugins=(p.PluginRequest(plugin=p.PluginType.MANUS, enabled=True, required=False),),
    )

    undiscovered_factory = build_mock_source_factory(
        scenario="demo", seed=1, ic_faults={"manus_plugin_load_failed"}
    )
    acq = undiscovered_factory(begin)
    await acq.enter()
    try:
        status = await acq.status(1)
        assert not any(pr.plugin == p.PluginType.MANUS for pr in status.providers)
    finally:
        await acq.close()

    failed_factory = build_mock_source_factory(scenario="demo", seed=1, ic_faults={"provider_failed"})
    acq = failed_factory(begin)
    await acq.enter()
    try:
        status = await acq.status(1)
        manus = next(pr for pr in status.providers if pr.plugin == p.PluginType.MANUS)
        assert manus.status == p.ProviderState.FAILED
        assert "device-hand-left" in {d.id for d in status.devices}
    finally:
        await acq.close()


async def test_adapter_path_manus_requested_but_unavailable_with_head_and_controllers():
    """(a) head+controllers available but a requested Manus plugin is
    unavailable -- provider_failed fault through the real adapter path,
    with controllers independently selected and healthy."""
    factory = build_mock_source_factory(scenario="demo", seed=1, ic_faults={"provider_failed"})
    begin = p.BeginRequest(
        tracking=p.TrackingConfig(sources=(p.SourceType.HEAD, p.SourceType.CONTROLLERS)),
        plugins=(p.PluginRequest(plugin=p.PluginType.MANUS, enabled=True),),
    )
    acq = factory(begin)
    await acq.enter()
    try:
        _, fields = await acq.next_tracking_sample()
        assert fields["head.present"] == 1
        assert fields["controller_left.present"] == 1
        assert fields["controller_right.present"] == 1
        status = await acq.status(1)
        manus = next(pr for pr in status.providers if pr.plugin == p.PluginType.MANUS)
        assert manus.status == p.ProviderState.FAILED
        # Controller devices are registered independently of Manus's state.
        assert {d.id for d in status.devices} >= {
            "device-headset",
            "device-controller-left",
            "device-controller-right",
        }
    finally:
        await acq.close()


@pytest.mark.parametrize("absent_side", ["left", "right"])
async def test_adapter_path_one_controller_side_absent_independently(absent_side):
    """(b) independent left/right controller absence -- tested in both
    directions through the real adapter path. The absent side's device
    stays registered (it was selected/present a moment ago); only this
    sample's presence is affected."""
    factory = build_mock_source_factory(scenario="demo", seed=1, ic_faults={f"controller_{absent_side}_absent"})
    present_side = "right" if absent_side == "left" else "left"
    begin = p.BeginRequest(tracking=p.TrackingConfig(sources=(p.SourceType.CONTROLLERS,)))
    acq = factory(begin)
    await acq.enter()
    try:
        _, fields = await acq.next_tracking_sample()
        assert fields[f"controller_{absent_side}.present"] == 0
        assert fields[f"controller_{present_side}.present"] == 1
        status = await acq.status(1)
        device_ids = {d.id for d in status.devices}
        assert f"device-controller-{absent_side}" in device_ids
        assert f"device-controller-{present_side}" in device_ids
    finally:
        await acq.close()


@pytest.mark.parametrize("absent_side", ["left", "right"])
async def test_adapter_path_one_hand_absent_independently(absent_side):
    """A selected hand output can return an absent OptionalTensorGroup
    while every other selected group (head, controllers, the other
    hand) continues reporting present/valid normally -- same pattern as
    controller_left_absent/controller_right_absent, tested in both
    directions. Independent of Manus/provider state: no vendor
    inference, this is plain HandsSource output absence."""
    factory = build_mock_source_factory(scenario="demo", seed=1, ic_faults={f"hand_{absent_side}_absent"})
    present_side = "right" if absent_side == "left" else "left"
    begin = p.BeginRequest(
        tracking=p.TrackingConfig(sources=(p.SourceType.HEAD, p.SourceType.CONTROLLERS, p.SourceType.HANDS)),
        plugins=(p.PluginRequest(plugin=p.PluginType.MANUS, enabled=True),),
    )
    acq = factory(begin)
    await acq.enter()
    try:
        _, fields = await acq.next_tracking_sample()
        assert fields[f"hand_{absent_side}.present"] == 0
        assert fields[f"hand_{present_side}.present"] == 1
        # Everything else keeps reporting present/valid, unaffected.
        assert fields["head.present"] == 1
        assert fields["head.is_valid"] == 1
        assert fields["controller_left.present"] == 1
        assert fields["controller_left.grip_is_valid"] == 1
        assert fields["controller_right.present"] == 1
        assert fields["controller_right.grip_is_valid"] == 1
    finally:
        await acq.close()


async def test_adapter_path_present_controller_with_invalid_pose():
    """(c) a present group with an invalid pose -- not absent, just
    unusable this sample."""
    factory = build_mock_source_factory(scenario="demo", seed=1, ic_faults={"controller_pose_invalid"})
    begin = p.BeginRequest(tracking=p.TrackingConfig(sources=(p.SourceType.CONTROLLERS,)))
    acq = factory(begin)
    await acq.enter()
    try:
        _, fields = await acq.next_tracking_sample()
        assert fields["controller_left.present"] == 1
        assert fields["controller_left.grip_is_valid"] == 0
        assert fields["controller_left.aim_is_valid"] == 0
    finally:
        await acq.close()


async def test_adapter_path_present_hand_with_invalid_joints():
    """(c) a present hand group with EVERY joint invalid -- the whole
    hand untracked, not absent."""
    factory = build_mock_source_factory(scenario="demo", seed=1, ic_faults={"hand_pose_invalid"})
    begin = p.BeginRequest(tracking=p.TrackingConfig(sources=(p.SourceType.HANDS,)))
    acq = factory(begin)
    await acq.enter()
    try:
        _, fields = await acq.next_tracking_sample()
        assert fields["hand_left.present"] == 1
        assert int(fields["hand_left.joint_valid"].sum()) == 0
    finally:
        await acq.close()


async def test_adapter_path_present_hand_with_mixed_joint_validity():
    """Distinct from the all-invalid case above: SOME joints untracked
    (every fingertip, deterministically), the rest still valid -- a
    present, partially-usable hand, not an all-or-nothing one. Generic
    hand output absence/validity here never implies anything about
    Manus provenance -- no vendor filtering, this is plain HandsSource
    output."""
    factory = build_mock_source_factory(scenario="demo", seed=1, ic_faults={"hand_pose_partially_invalid"})
    begin = p.BeginRequest(tracking=p.TrackingConfig(sources=(p.SourceType.HANDS,)))
    acq = factory(begin)
    await acq.enter()
    try:
        _, fields = await acq.next_tracking_sample()
        valid = fields["hand_left.joint_valid"]
        assert fields["hand_left.present"] == 1
        assert 0 < int(valid.sum()) < 26  # neither all-valid nor all-invalid
        for index in HandJointIndex:
            expected = 0 if "TIP" in index.name else 1
            assert valid[int(index)] == expected, index.name
    finally:
        await acq.close()
