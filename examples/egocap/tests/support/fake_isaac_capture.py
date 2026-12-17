# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Test double for ``IsaacCapture``'s ``TeleopSession`` with injectable faults and synthetic delay.

The shipped mock is :class:`capture_server.mock.synthetic_tracking.SyntheticTracking`: deterministic, no faults.
This session wraps the same operator in the SDK shape so tests can drive the production adapter through failures
(startup, provider, absent or invalid groups, frozen samples) and a configured device-to-host delay. Fault state
lives on the session instance; there is no process-global registry.
"""

from __future__ import annotations

import random
import sys
from functools import partial
from typing import Any

import numpy as np

from capture_server import protocol as p
from capture_server.acquisition import Acquisition
from capture_server.acquisition.clock import Clock, MonotonicClock
from capture_server.acquisition.sdk_shape import *  # noqa: F403
from capture_server.acquisition.sdk_shape import (
    MANUS_PLUGIN_NAME,
    ControllersSource,
    DeviceState,
    DeviceStatus,
    HandsSource,
    HeadSource,
    OptionalTensorGroup,
    ProviderState,
    ProviderStatus,
    ProviderType,
    StatusReason,
    StatusSnapshot,
    TeleopSessionConfig,
    sensor_frame,
)
from capture_server.acquisition.tensor_indices import (
    ControllerInputIndex,
    HandInputIndex,
    HandJointIndex,
)
from capture_server.mock.synthetic_tracking import (
    _TIP_JOINTS,
    Operator,
    controller_group,
    hand_group,
    head_group,
)

_OPENXR_PROVIDER_ID = "provider-openxr"
_MANUS_PROVIDER_ID = "provider-manus"
_HEADSET_DEVICE_ID = "device-headset"
_LEFT_HAND_DEVICE_ID = "device-hand-left"
_RIGHT_HAND_DEVICE_ID = "device-hand-right"
_LEFT_CONTROLLER_DEVICE_ID = "device-controller-left"
_RIGHT_CONTROLLER_DEVICE_ID = "device-controller-right"

KNOWN_FAULTS = frozenset(
    {
        "startup_error",
        "provider_failed",
        "provider_recovered",
        # Distinct from both of the above: "startup_error" fails the whole
        # native entry; "provider_failed" degrades an already-loaded Manus
        # provider post-entry. This fault instead fails ONLY the Manus
        # plugin's own load step during __enter__ -- per the
        # PluginRequest.required policy, a required plugin failing to load
        # must fail session establishment (IC_ERROR), an optional one must
        # not. Meaningless unless the configured plugins actually include
        # an enabled Manus PluginConfig.
        "manus_plugin_load_failed",
        "sample_freeze",
        "fatal_acquisition_error",
        # Per-sample group presence/validity -- independent of device
        # inventory (get_status()) and of the static tracking selection
        # (whether a group is in config.pipeline.outputs at all): a
        # selected, registered device can still report this specific
        # sample as absent or present-but-invalid.
        "controller_left_absent",
        "controller_right_absent",
        "hand_left_absent",
        "hand_right_absent",
        "controller_pose_invalid",
        "hand_pose_invalid",
        # Distinct from hand_pose_invalid (every joint invalid, the whole
        # hand untracked): a mixed validity mask where only some joints
        # are untracked -- a present, partially-usable hand, not an
        # all-or-nothing one.
        "hand_pose_partially_invalid",
    }
)

# --------------------------------------------------------------------------- native status types
# Reproduced field-for-field from teleop_session_manager/status.py.


# --------------------------------------------------------------------------- TeleopSession
class TeleopSession:
    """Approximates ``teleop_session_manager.teleop_session.TeleopSession``'s
    construction/context/``step()``/``get_status()`` shape. All scenario/
    fault state lives on this instance; faults are read live from
    ``self._faults`` each call (settable via :meth:`set_faults`) so an
    already-running session reflects a fault flipped on it mid-capture --
    an explicitly injected, instance-owned set, never process-global
    module state."""

    _FATAL_AFTER_STEPS = 30

    def __init__(
        self,
        config: TeleopSessionConfig,
        *,
        scenario: str = "demo",
        seed: int = 0,
        faults: set[str] | frozenset[str] | None = None,
        clock: Clock | None = None,
        controller_delay_s: float = 0.0,
        glove_delay_s: float = 0.0,
        delay_jitter_s: float = 0.0,
    ) -> None:
        self.config = config
        self.frame_count = 0
        # The real session's DeviceIO handle, which trackers are read against; there is none to open here.
        self.deviceio_session = None
        # Synthetic device-to-host delay: a source's content is what the operator was doing this long before the
        # poll, plus seeded bounded jitter, so a configured latency can be checked against a known truth.
        self._delays = {"controller": controller_delay_s, "glove": glove_delay_s}
        self._jitter_s = delay_jitter_s
        self._delay_rng = random.Random(seed)
        self._operator = Operator()
        self._faults: set[str] = set(faults) if faults else set()
        self._clock = clock or MonotonicClock()
        self._entered = False
        self._enter_t0: float | None = None
        self._frozen_t: float | None = None
        self._worker_exited = False
        # Set during __enter__ only for an OPTIONAL Manus plugin that
        # could not be discovered/loaded -- a required one instead raises
        # and never reaches a fully-entered state at all. Matches the real
        # SDK's TeleopSession._resolve_plugin, which silently SKIPS an
        # undiscoverable optional plugin (no exception, no monitored
        # inventory entry for it at all): an optional skipped plugin means
        # absent inventory, not a reported failure.
        # Read by get_status() to omit Manus's provider/device entries
        # entirely, distinct from "provider_failed" below (a plugin that
        # DID launch and later failed, which genuinely is FAILED/
        # UNAVAILABLE -- a different scenario this flag must not touch).
        self._manus_undiscovered = False

    def set_faults(self, names: set[str] | frozenset[str] | None) -> None:
        """Replace this session's active fault set (``None``/empty means
        none). Live: takes effect on the next ``step()``/``get_status()``
        call, including on an already-entered session."""
        self._faults = set() if names is None else set(names)

    def active_faults(self) -> set[str]:
        return set(self._faults)

    def __enter__(self) -> "TeleopSession":
        if "startup_error" in self._faults:
            raise RuntimeError("mock startup_error fault: native entry failed")
        if "manus_plugin_load_failed" in self._faults:
            manus_plugin = next(
                (
                    plugin
                    for plugin in self.config.plugins
                    if plugin.plugin_name == MANUS_PLUGIN_NAME and plugin.enabled
                ),
                None,
            )
            if manus_plugin is not None:
                if manus_plugin.required:
                    raise RuntimeError("mock manus_plugin_load_failed fault: required Manus plugin failed to load")
                self._manus_undiscovered = True
        self._enter_t0 = self._clock.monotonic()
        self._entered = True
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self._entered = False
        return None

    def _elapsed(self) -> float:
        assert self._enter_t0 is not None, "TeleopSession.step() called before __enter__"
        now = self._clock.monotonic()
        if "sample_freeze" in self._faults:
            if self._frozen_t is None:
                self._frozen_t = now
            now = self._frozen_t
        else:
            self._frozen_t = None
        return now - self._enter_t0

    def _delayed(self, t: float, source: str) -> float:
        """The instant ``source``'s content is from: ``t`` less its synthetic delay and jitter, never before 0."""
        delay = self._delays[source]
        # A source with no delay is read at the poll instant; jitter on it would only skew it late.
        jitter = self._delay_rng.uniform(-self._jitter_s, self._jitter_s) if self._jitter_s and delay else 0.0
        return max(0.0, t - max(0.0, delay + jitter))

    def step(
        self,
        *,
        external_inputs: dict[str, Any] | None = None,
        graph_time: Any | None = None,
        execution_events: Any | None = None,
    ) -> dict[str, Any]:
        """Produce the configured output mapping at call-time elapsed time.
        Synchronous and unpaced, matching the real API: no sleep, no
        background thread, no rate limiter -- the caller decides when to
        invoke it."""
        if not self._entered:
            raise RuntimeError("TeleopSession.step() called before __enter__")
        self.frame_count += 1
        if "fatal_acquisition_error" in self._faults and self.frame_count >= self._FATAL_AFTER_STEPS:
            # Real, typed exit evidence for the caller to check via
            # get_status() -- StatusReason.PROCESS_EXITED, below -- not
            # something inferred from this exception's own message text.
            self._worker_exited = True
            raise RuntimeError("mock fatal_acquisition_error fault: acquisition worker exited")

        t = self._elapsed()
        head_pose, _, _ = self._operator.core(t)
        # Each source reads the operator at its own delayed instant (the head is not delayed).
        t_controller, t_glove = self._delayed(t, "controller"), self._delayed(t, "glove")
        _, left_ctrl, right_ctrl = self._operator.core(t_controller)
        _, left_hand, right_hand = self._operator.core(t_glove)
        inputs = self._operator.inputs(left_ctrl, right_ctrl)
        # A registered sensor tracker reads the fingertips of the same delayed hand the skeleton comes from.
        for tracker in self.config.trackers:
            hand = left_hand if tracker.collection_id.endswith("left") else right_hand
            tracker.frame = sensor_frame(hand.joints[_TIP_JOINTS])

        result: dict[str, OptionalTensorGroup] = {}
        for leaf_key, (source_node, selector) in self.config.pipeline.outputs.items():
            if isinstance(source_node, HeadSource):
                result[leaf_key] = head_group(head_pose)
            elif isinstance(source_node, ControllersSource):
                side = "left" if selector == ControllersSource.LEFT else "right"
                if f"controller_{side}_absent" in self._faults:
                    # Registered/selected but absent THIS sample -- stays
                    # is_none=True, distinct from never being selected at
                    # all (which would simply not appear in this dict).
                    result[leaf_key] = OptionalTensorGroup(len(ControllerInputIndex))
                    continue
                hand = left_ctrl if side == "left" else right_ctrl
                valid = "controller_pose_invalid" not in self._faults
                result[leaf_key] = controller_group(hand, inputs, side, valid=valid)
            elif isinstance(source_node, HandsSource):
                side = "left" if selector == HandsSource.LEFT else "right"
                if f"hand_{side}_absent" in self._faults:
                    # Registered/selected but absent THIS sample -- stays
                    # is_none=True, same pattern as controller_*_absent.
                    # Independent of every other group: the other hand,
                    # head and controllers keep reporting normally.
                    result[leaf_key] = OptionalTensorGroup(len(HandInputIndex))
                    continue
                hand = left_hand if side == "left" else right_hand
                if "hand_pose_invalid" in self._faults:
                    joint_valid = np.zeros(26, dtype=np.uint8)
                elif "hand_pose_partially_invalid" in self._faults:
                    # Deterministic mixed mask: every fingertip joint
                    # (HandJointIndex.*_TIP) is untracked, everything else
                    # (palm/wrist/metacarpal/proximal/intermediate/distal)
                    # stays valid -- a present, partially-usable hand,
                    # never all-or-nothing.
                    joint_valid = np.array([0 if "TIP" in j.name else 1 for j in HandJointIndex], dtype=np.uint8)
                else:
                    joint_valid = np.ones(26, dtype=np.uint8)
                result[leaf_key] = hand_group(hand, joint_valid=joint_valid)
            else:
                raise ValueError(f"unsupported source node in pipeline.outputs: {source_node!r}")
        return result

    def get_status(self) -> StatusSnapshot:
        """Return IC-shaped provider/device status. Camera status is not
        part of this SDK's status surface -- the production DepthAI
        adapter reports that independently; the shared mapper merges both
        into one protocol ``StatusSnapshot``."""
        active = self._faults
        openxr_state, openxr_reason = ProviderState.AVAILABLE, StatusReason.NONE
        manus_state, manus_reason = ProviderState.AVAILABLE, StatusReason.NONE
        left_state = right_state = DeviceState.CONNECTED
        left_reason = right_reason = StatusReason.NONE
        if "provider_failed" in active:
            manus_state, manus_reason = ProviderState.FAILED, StatusReason.STARTUP_FAILED
            left_state = right_state = DeviceState.UNAVAILABLE
            left_reason = right_reason = StatusReason.PROVIDER_FAILED
        if self._worker_exited:
            # Real, typed exit evidence -- IsaacCaptureAdapter checks this
            # (never this fault's step()-raised exception text) to decide
            # SourceExited vs a plain SourceError.
            openxr_state, openxr_reason = ProviderState.FAILED, StatusReason.PROCESS_EXITED
        providers = [
            ProviderStatus(
                id=_OPENXR_PROVIDER_ID, type=ProviderType.OPENXR_RUNTIME, name="OpenXR Runtime",
                status=openxr_state, reason=openxr_reason, error="",
            ),
        ]  # fmt: skip
        devices = [
            DeviceStatus(
                id=_HEADSET_DEVICE_ID, path="/head/headset", type="headset",
                description="Pico headset", provider_id=_OPENXR_PROVIDER_ID,
                status=DeviceState.CONNECTED, reason=StatusReason.NONE, error="",
            ),
        ]  # fmt: skip
        # Controller DEVICE inventory is a separate, more static concept
        # from per-sample presence/validity (controller_*_absent/
        # controller_pose_invalid, in step() above): it reflects whether
        # this side was registered/selected for the session at all, not
        # whether its pose happens to be usable on any given sample --
        # declaring the device here does not depend on either fault.
        # Owned by the OpenXR provider, like the headset (OpenXR is what
        # reports controller poses, unlike the plugin-provided Manus
        # hands below). Derived from the configured ControllersSource +
        # its LEFT/RIGHT selector directly -- NOT from the leaf label a
        # particular graph happens to key its OutputCombiner dict with
        # (an application is free to call that key anything; the
        # selector, not the label, is what the real SDK actually
        # selected). set() dedupes in case the same selector is somehow
        # wired to more than one leaf.
        selected_sides = {
            selector
            for source_node, selector in self.config.pipeline.outputs.values()
            if isinstance(source_node, ControllersSource)
        }
        if ControllersSource.LEFT in selected_sides:
            devices.append(
                DeviceStatus(
                    id=_LEFT_CONTROLLER_DEVICE_ID, path="/controller/left", type="controller",
                    description="Left controller", provider_id=_OPENXR_PROVIDER_ID,
                    status=DeviceState.CONNECTED, reason=StatusReason.NONE, error="",
                )
            )  # fmt: skip
        if ControllersSource.RIGHT in selected_sides:
            devices.append(
                DeviceStatus(
                    id=_RIGHT_CONTROLLER_DEVICE_ID, path="/controller/right", type="controller",
                    description="Right controller", provider_id=_OPENXR_PROVIDER_ID,
                    status=DeviceState.CONNECTED, reason=StatusReason.NONE, error="",
                )
            )  # fmt: skip
        # No Manus inventory unless the configured graph's plugin selection
        # actually requested/enabled it: no inventory entry unless the
        # native-style plugin config requested/launched it. Independent of
        # which tracking groups were
        # selected: a session can request Manus without selecting hand
        # output (it still shows up, degraded/failed/etc.) and selecting
        # HANDS does not request Manus by itself -- without a Manus
        # request, the server does not launch Manus merely because HANDS
        # was selected. A missing/unrequested plugin has no inventory
        # entry, never a synthesized disconnected one.
        # An optional Manus plugin this session's __enter__ could not
        # discover (manus_plugin_load_failed fault, required=False) gets
        # the SAME treatment -- real TeleopSession._resolve_plugin skips
        # it silently, so it is exactly as absent from inventory as an
        # unrequested one. Independent of generic hand tracking: hand_
        # left/hand_right sample presence (step()) is driven entirely by
        # the configured pipeline outputs, not by Manus provenance.
        manus_enabled = (
            any(plugin.plugin_name == MANUS_PLUGIN_NAME and plugin.enabled for plugin in self.config.plugins)
            and not self._manus_undiscovered
        )
        if manus_enabled:
            providers.append(
                ProviderStatus(
                    id=_MANUS_PROVIDER_ID, type=ProviderType.PLUGIN, name=MANUS_PLUGIN_NAME,
                    status=manus_state, reason=manus_reason, error="",
                )
            )  # fmt: skip
            devices.append(
                DeviceStatus(
                    id=_LEFT_HAND_DEVICE_ID, path="/hand/left", type="hand",
                    description="Left hand", provider_id=_MANUS_PROVIDER_ID,
                    status=left_state, reason=left_reason, error="",
                )
            )  # fmt: skip
            devices.append(
                DeviceStatus(
                    id=_RIGHT_HAND_DEVICE_ID, path="/hand/right", type="hand",
                    description="Right hand", provider_id=_MANUS_PROVIDER_ID,
                    status=right_state, reason=right_reason, error="",
                )
            )  # fmt: skip
        return StatusSnapshot(
            updated_at_ns=int(self._clock.monotonic() * 1e9),
            providers=tuple(providers),
            devices=tuple(devices),
        )


def build_mock_source_factory(
    *,
    scenario: str = "demo",
    seed: int = 0,
    ic_faults: set[str] | frozenset[str] = frozenset(),
    delays: dict[str, float] | None = None,
):
    """A source factory over fake tracking sessions with injectable faults and delays.

    The shipped mock has neither; this drives the production adapter through the failures and pacing its
    policies exist for. ``scenario`` is accepted for the callers' sake and unused."""
    from capture_server.launch import _tracking_adapter

    def source_factory(begin: p.BeginRequest) -> Acquisition:
        """Build this session's acquisition: tracking only if requested."""
        tracking = _tracking_adapter(
            begin,
            sdk=sys.modules[__name__],
            session_factory=partial(TeleopSession, seed=seed, faults=set(ic_faults), **(delays or {})),
            replay=True,
        )
        return Acquisition(tracking=tracking)

    source_factory.mock = True  # type: ignore[attr-defined]
    return source_factory
