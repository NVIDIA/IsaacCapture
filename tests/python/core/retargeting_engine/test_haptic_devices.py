# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for ``isaaccapture.haptic_devices`` adapters.

``ControllerHapticDevice`` is the in-process device archetype and
``PushTensorHapticDevice`` (with the ``haptic_glove_device`` factory) is the
cross-process archetype. Both store per-endpoint values in ``apply()`` (called
inside the retargeting graph, no session in scope) and write them out in
``flush(session)`` (called by ``TeleopSession`` after the graph). We lock down:

* Store/emit semantics (latest-wins coalescing per endpoint, flush clears).
* Shape validation on ``apply()``.
* ``flush`` forwards each stored value to the device's tracker — the controller
  device calls the per-side ``apply_left_haptic_feedback`` /
  ``apply_right_haptic_feedback``; the push device encodes a ``HapticCommand``
  and ``push``-es it.
* ``flush`` swallows tracker exceptions and only logs once per endpoint.
* ``get_tracker`` / ``endpoints`` / ``accepted_type`` reflect construction.
"""

from typing import List, Tuple

import numpy as np
import pytest

from isaaccapture.haptic_devices.controller import ControllerHapticDevice
from isaaccapture.retargeting_engine.tensor_types import (
    ControllerHapticPulse,
    FingerPowerVector,
)


_PulseCall = Tuple[object, str, float, float, float]


class _RecordingControllerTracker:
    """Test double for ``ControllerTracker``.

    Implements just enough of the surface ``ControllerHapticDevice`` uses: the
    per-side ``apply_left_haptic_feedback`` / ``apply_right_haptic_feedback``
    record the call (tagged with the side); ``fail_endpoints`` makes selected
    sides raise so we can exercise the once-per-endpoint error gate.
    """

    def __init__(self, fail_endpoints: tuple[str, ...] = ()) -> None:
        self.calls: List[_PulseCall] = []
        self.fail_endpoints = set(fail_endpoints)

    def apply_left_haptic_feedback(self, session, amplitude, frequency_hz, duration_s):
        self._record("left", session, amplitude, frequency_hz, duration_s)

    def apply_right_haptic_feedback(self, session, amplitude, frequency_hz, duration_s):
        self._record("right", session, amplitude, frequency_hz, duration_s)

    def _record(self, side, session, amplitude, frequency_hz, duration_s):
        if side in self.fail_endpoints:
            raise RuntimeError(f"simulated tracker failure on {side}")
        self.calls.append((session, side, amplitude, frequency_hz, duration_s))


class TestControllerHapticDevice:
    def test_accepted_type_is_controller_haptic_pulse(self) -> None:
        device = ControllerHapticDevice(_RecordingControllerTracker())
        assert device.accepted_type().name == ControllerHapticPulse().name

    def test_endpoints_reflect_constructor(self) -> None:
        device = ControllerHapticDevice(
            _RecordingControllerTracker(), endpoints=("right",)
        )
        assert device.endpoints() == ("right",)

    def test_rejects_unsupported_endpoints(self) -> None:
        with pytest.raises(ValueError, match="only supports 'left'/'right'"):
            ControllerHapticDevice(
                _RecordingControllerTracker(), endpoints=("left", "device")
            )

    def test_get_tracker_returns_constructor_handle(self) -> None:
        tracker = _RecordingControllerTracker()
        device = ControllerHapticDevice(tracker)
        assert device.get_tracker() is tracker

    def test_apply_then_flush_forwards_per_endpoint(self) -> None:
        tracker = _RecordingControllerTracker()
        device = ControllerHapticDevice(tracker)

        device.apply("left", np.array([0.4, 200.0, 0.05], dtype=np.float32))
        device.apply("right", np.array([0.7, 100.0, 0.10], dtype=np.float32))

        sentinel_session = object()
        device.flush(sentinel_session)

        assert len(tracker.calls) == 2
        # Verify the session sentinel and field ordering reach the C++ binding
        # exactly as the tracker expects.
        endpoints = sorted(call[1] for call in tracker.calls)
        assert endpoints == ["left", "right"]
        for session, _endpoint, amplitude, frequency_hz, duration_s in tracker.calls:
            assert session is sentinel_session
            assert isinstance(amplitude, float)
            assert isinstance(frequency_hz, float)
            assert isinstance(duration_s, float)

    def test_apply_coalesces_to_latest_per_endpoint(self) -> None:
        """``xrApplyHapticFeedback`` already supersedes any in-flight pulse on
        the same action, so coalescing to "latest wins" per endpoint within one
        frame is correct, not lossy."""
        tracker = _RecordingControllerTracker()
        device = ControllerHapticDevice(tracker)

        device.apply("left", np.array([0.1, 0.0, 0.0], dtype=np.float32))
        device.apply("left", np.array([0.9, 0.0, 0.0], dtype=np.float32))
        device.flush(object())

        assert len(tracker.calls) == 1
        assert tracker.calls[0][1] == "left"
        assert tracker.calls[0][2] == pytest.approx(0.9)

    def test_flush_clears_pending(self) -> None:
        tracker = _RecordingControllerTracker()
        device = ControllerHapticDevice(tracker)

        device.apply("left", np.array([0.4, 0.0, 0.0], dtype=np.float32))
        device.flush(object())
        device.flush(object())

        assert len(tracker.calls) == 1

    def test_apply_rejects_wrong_shape(self) -> None:
        device = ControllerHapticDevice(_RecordingControllerTracker())
        with pytest.raises(ValueError, match="3-element"):
            device.apply("left", np.array([0.1, 0.2], dtype=np.float32))

    def test_flush_swallows_exceptions(self) -> None:
        """A failing tracker call must not propagate; haptic feedback is a
        nice-to-have and a hardware hiccup must not tear the session down."""
        tracker = _RecordingControllerTracker(fail_endpoints=("left",))
        device = ControllerHapticDevice(tracker)

        device.apply("left", np.array([0.4, 0.0, 0.0], dtype=np.float32))
        device.apply("right", np.array([0.6, 0.0, 0.0], dtype=np.float32))

        # No exception should escape, even though "left" raises internally.
        device.flush(object())

        # The right endpoint still gets through.
        assert [call[1] for call in tracker.calls] == ["right"]

    def test_flush_logs_failure_at_most_once_per_endpoint(self, caplog) -> None:
        """Once-per-endpoint log gate keeps a chronically failing endpoint from
        flooding the log every frame."""
        tracker = _RecordingControllerTracker(fail_endpoints=("left",))
        device = ControllerHapticDevice(tracker)

        for _ in range(3):
            device.apply("left", np.array([0.4, 0.0, 0.0], dtype=np.float32))
            with caplog.at_level("WARNING"):
                device.flush(object())

        warnings = [
            r for r in caplog.records if "ControllerHapticDevice" in r.getMessage()
        ]
        assert len(warnings) == 1, (
            "expected a single once-per-endpoint warning, "
            f"got {[r.getMessage() for r in warnings]}"
        )


class _RecordingHapticPushTracker:
    """Test double for ``HapticCommandPushTracker``.

    Records ``push(session, command)`` calls; ``fail=True`` makes every push
    raise so we can exercise ``PushTensorHapticDevice``'s once-per-endpoint
    error gate.
    """

    def __init__(self, fail: bool = False) -> None:
        self.pushes: List[Tuple[object, object]] = []
        self._fail = fail

    def get_name(self) -> str:
        return "HapticCommandPushTracker"

    def push(self, session, command) -> None:
        if self._fail:
            raise RuntimeError("simulated push failure")
        self.pushes.append((session, command))


class TestPushTensorHapticDevice:
    """Cross-process device: ``apply`` stores, ``flush`` builds one
    ``HapticCommand`` per endpoint and pushes it through a
    ``HapticCommandPushTracker``. The real tracker is swapped for a recording
    double so ``flush`` can run without a live DeviceIO session."""

    def _device(self, **kwargs):
        from isaaccapture.haptic_devices.push_tensor import PushTensorHapticDevice

        return PushTensorHapticDevice("test_collection", FingerPowerVector(5), **kwargs)

    def test_accepted_type_reflects_constructor(self) -> None:
        device = self._device()
        assert device.accepted_type().name == FingerPowerVector(5).name

    def test_endpoints_reflect_constructor(self) -> None:
        device = self._device(endpoints=("device",))
        assert device.endpoints() == ("device",)

    def test_glove_factory_builds_finger_power_device(self) -> None:
        from isaaccapture.haptic_devices.glove import haptic_glove_device

        device = haptic_glove_device("manus_glove_haptic")
        assert device.accepted_type().name == FingerPowerVector(5).name
        assert device.endpoints() == ("left", "right")

    def test_apply_then_flush_pushes_encoded_command_per_endpoint(self) -> None:
        device = self._device()
        recorder = _RecordingHapticPushTracker()
        device._tracker = recorder  # swap in the double; flush() needs no session

        device.apply("left", np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float32))
        device.apply("right", np.zeros(5, dtype=np.float32))

        sentinel_session = object()
        device.flush(sentinel_session)

        assert len(recorder.pushes) == 2
        for session, command in recorder.pushes:
            assert session is sentinel_session
            assert command.endpoint in ("left", "right")
            assert len(command.values) == 5

    def test_apply_coalesces_to_latest_per_endpoint(self) -> None:
        device = self._device()
        recorder = _RecordingHapticPushTracker()
        device._tracker = recorder

        device.apply("left", np.full(5, 0.1, dtype=np.float32))
        device.apply("left", np.full(5, 0.9, dtype=np.float32))
        device.flush(object())

        assert len(recorder.pushes) == 1

    def test_flush_clears_pending(self) -> None:
        device = self._device()
        recorder = _RecordingHapticPushTracker()
        device._tracker = recorder

        device.apply("left", np.zeros(5, dtype=np.float32))
        device.flush(object())
        device.flush(object())

        assert len(recorder.pushes) == 1

    def test_discard_clears_both_endpoints_without_pushing(self) -> None:
        device = self._device()
        recorder = _RecordingHapticPushTracker()
        device._tracker = recorder
        for side in device.endpoints():
            device.apply(side, np.ones(5, dtype=np.float32))
        device.discard_pending()
        device.flush(object())
        assert not recorder.pushes

        device.apply("left", np.zeros(5, dtype=np.float32))
        device.flush(object())
        assert [command.endpoint for _, command in recorder.pushes] == ["left"]

    def test_flush_swallows_exceptions_and_logs_once_per_endpoint(self, caplog) -> None:
        device = self._device(endpoints=("left",))
        device._tracker = _RecordingHapticPushTracker(fail=True)

        for _ in range(3):
            device.apply("left", np.zeros(5, dtype=np.float32))
            with caplog.at_level("WARNING"):
                device.flush(object())  # must not raise

        warnings = [
            r for r in caplog.records if "PushTensorHapticDevice" in r.getMessage()
        ]
        assert len(warnings) == 1


def _replay_session(tracker):
    """A real ``ITrackerSession`` holding ``tracker``, with no MCAP file behind it.

    A push tracker has no replay stream -- its replay impl is a no-op and the factory
    never opens the recording -- so replay is the one session kind that can be built
    off-device. That is enough to drive a push down the production path: the pybind
    conversion, the generated facade, ``session.get_tracker_impl()``, and the impl call.
    """
    from isaaccapture.deviceio_session import McapReplayConfig, ReplaySession

    return ReplaySession.run(McapReplayConfig("", [(tracker, "haptic_command")]))


class _ForwardingHapticPushTracker:
    """Records each push while still forwarding it to the real tracker.

    The doubles above replace the tracker outright, so the binding under it never runs.
    This one wraps rather than replaces: the real ``push`` executes, and the recorded
    endpoints give the assertions something positive to check.
    """

    def __init__(self, real) -> None:
        self._real = real
        self.pushed_endpoints: List[str] = []

    def get_name(self) -> str:
        return self._real.get_name()

    def push(self, session, command) -> None:
        self._real.push(session, command)
        self.pushed_endpoints.append(command.endpoint)


class TestPushTensorHapticDeviceAgainstRealTracker:
    """``PushTensorHapticDevice`` driving the real ``HapticCommandPushTracker``.

    The suite above swaps the tracker for a double, which leaves the binding between
    the two unexercised. That gap hides a whole failure class: ``flush`` catches every
    tracker exception and logs one warning per endpoint, so a binding that rejects the
    payload it is handed drops haptics silently rather than raising. These tests assert
    both halves -- the push arrived, and nothing was logged.
    """

    def _device(self, **kwargs):
        from isaaccapture.haptic_devices.push_tensor import PushTensorHapticDevice

        return PushTensorHapticDevice("test_collection", FingerPowerVector(5), **kwargs)

    def test_flush_pushes_every_endpoint_without_logging(self, caplog) -> None:
        device = self._device()
        recorder = _ForwardingHapticPushTracker(device.get_tracker())
        session = _replay_session(device.get_tracker())
        device._tracker = recorder

        device.apply("left", np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float32))
        device.apply("right", np.zeros(5, dtype=np.float32))

        with caplog.at_level("WARNING"):
            device.flush(session)

        assert recorder.pushed_endpoints == ["left", "right"]
        assert [r.getMessage() for r in caplog.records] == []

    def test_tracker_accepts_a_constructed_haptic_command(self) -> None:
        """The call ``flush`` makes, without the exception gate that hides its failure."""
        from isaaccapture.schema import HapticCommand

        tracker = self._device().get_tracker()
        session = _replay_session(tracker)

        tracker.push(
            session, HapticCommand(endpoint="left", values=[0.1, 0.2, 0.3, 0.4, 0.5])
        )


class TestHapticCommandEncoding:
    """The ``HapticCommand`` constructor encodes, so what ``flush`` builds is already
    the wire payload. Reading the fields back off the result is what shows the encode
    ran and round-trips."""

    def test_constructor_round_trips_endpoint_and_values(self) -> None:
        from isaaccapture.schema import HapticCommand

        command = HapticCommand("left", [0.1, 0.2, 0.3, 0.4, 0.5])

        assert command.endpoint == "left"
        assert command.values == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5])

    def test_constructor_defaults_to_an_empty_command(self) -> None:
        from isaaccapture.schema import HapticCommand

        command = HapticCommand()

        assert command.endpoint == ""
        assert command.values == []
