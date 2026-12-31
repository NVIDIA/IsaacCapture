# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Robot-side pieces of ``SessionMode.REMOTE``: HELLO, STATUS and a stand-in for the server's headset.

The JSON shapes are the remote session protocol's; the Teleop Session Server reads the same ones.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterable, Sequence
from types import SimpleNamespace
from typing import Any

PROTOCOL_VERSION = 1
# Version of the robot-state link messages, offered in HELLO and answered in HELLO_ACK.
ROBOT_STATE_VERSION = 1

# Stage named when the server never answered HELLO.
SERVER_DID_NOT_ANSWER = "server did not answer"
# How RemoteSession.start's RuntimeError starts when nothing accepted the connection
# (tcp_transport.cpp); TeleopSession retries it.
CONNECT_FAILURE_PREFIX = "cannot connect to "
# How a failed WebSocket upgrade of a ws:// endpoint starts (websocket_transport.cpp); a
# RemotePeerClosedError with this text is retried instead.
UPGRADE_FAILURE_PREFIX = "WebSocket upgrade to "
# Longest TCP connect attempt, so an unreachable host is retried instead of awaited.
CONNECT_ATTEMPT_S = 2.0
# Shortest one worth starting: a shorter one reports a refused connection as timed out.
CONNECT_ATTEMPT_MIN_S = 0.1
# Connect attempts that nothing accepted, or that the server closed unanswered, start at most
# this often.
CONNECT_RETRY_S = 0.5

# Hand-written trackers the server rebuilds from their type alone.
_PARAMETERLESS_TRACKERS = frozenset(
    {"HeadTracker", "HandTracker", "ControllerTracker", "FullBodyTracker"}
)
# Its payload times are on the server's clock, so the robot side cannot judge their age.
_PLUGIN_STATUS_TRACKER = "PluginDeviceStatusTracker"

# The STATUS headset entry before the server's OpenXR session exists (teleop_session_server/_session.py).
NO_HEADSET_ENTRY = {"state": "", "headset_state": "", "reason": ""}
CONNECTING_OPENXR = "connecting_openxr"
# The stages of READY and of every STATUS after it.
_READY_STAGES = ("ready", "running")


def has_metadata(tracker: Any) -> bool:
    """Whether a tracker or tracker class has metadata, as ``TactileTracker`` does.

    Only generated trackers with metadata bind ``get_metadata``. A remote session does not carry
    them: the robot side reads a tracker's metadata once, before any sample arrives.
    """
    return hasattr(tracker, "get_metadata")


def reject_unsupported_inputs(sources: Iterable[Any], trackers: Iterable[Any]) -> None:
    """Raise ``ValueError`` for keyboard and message-channel inputs and trackers with metadata."""
    from isaaccapture.deviceio_trackers import KeyboardTracker, MessageChannelTracker
    from isaaccapture.retargeting_engine.deviceio_source_nodes import (
        KeyboardSource,
        MessageChannelSource,
    )

    for source in sources:
        if isinstance(source, KeyboardSource):
            raise ValueError(
                f"KeyboardSource {source.name!r} is not supported in SessionMode.REMOTE: "
                "its key events come from this machine, not from the Teleop Session Server"
            )
        if isinstance(source, MessageChannelSource):
            raise ValueError(
                f"MessageChannelSource {source.name!r} is not supported in "
                "SessionMode.REMOTE yet"
            )
        if has_metadata(source.get_tracker()):
            raise ValueError(
                f"{type(source).__name__} {source.name!r} is not supported in "
                "SessionMode.REMOTE yet: its tracker's metadata is not forwarded"
            )
    unsupported = (KeyboardTracker, MessageChannelTracker)
    for tracker in trackers:
        if isinstance(tracker, unsupported) or has_metadata(tracker):
            raise ValueError(
                f"{type(tracker).__name__} in TeleopSessionConfig.trackers is not "
                "supported in SessionMode.REMOTE"
            )


def collect_trackers(
    sources: Sequence[Any], extra_trackers: Sequence[Any]
) -> list[tuple[Any, Any, str]]:
    """``(tracker, vendor, owner)`` for each tracker the server must read, deduplicated by identity.

    Source trackers come first, then ``TeleopSessionConfig.trackers``, even when a sink shares
    one. Skip plugin device-status trackers. ``vendor`` comes from the first owning source and
    ``owner`` names the tracker in error messages.
    """
    entries: dict[int, list[Any]] = {}
    candidates = [
        (source.get_tracker(), source.get_vendor(), f"source {source.name!r}")
        for source in sources
    ]
    candidates += [
        (tracker, None, f"TeleopSessionConfig.trackers[{index}]")
        for index, tracker in enumerate(extra_trackers)
    ]
    for tracker, vendor, owner in candidates:
        if tracker is None:
            continue
        if _tracker_type(tracker, owner) == _PLUGIN_STATUS_TRACKER:
            continue
        entry = entries.setdefault(id(tracker), [tracker, vendor, owner])
        if entry[1] is None:
            entry[1] = vendor
    return [tuple(entry) for entry in entries.values()]


def describe_tracker(tracker: Any, name: str, vendor: Any, owner: str) -> dict:
    """The HELLO descriptor from which the server builds a matching tracker."""
    type_name = _tracker_type(tracker, owner)
    if type_name in _PARAMETERLESS_TRACKERS:
        params: dict[str, Any] = {}
    elif hasattr(tracker, "collection_id") and hasattr(tracker, "max_flatbuffer_size"):
        # A generated pull tracker (see deviceio_trackers/trackers.toml).
        params = {
            "collection_id": tracker.collection_id,
            "max_flatbuffer_size": int(tracker.max_flatbuffer_size),
        }
    else:
        raise ValueError(
            f"{type_name} ({owner}) is not supported over a remote session "
            "(SessionMode.REMOTE)"
        )
    return {
        "name": name,
        "type": type_name,
        "params": params,
        "vendor": None
        if vendor is None
        else {"id": vendor.id, "params": dict(vendor.params)},
    }


def build_hello(
    *,
    app_name: str,
    tick_rate_hz: float,
    trackers: list[dict],
    topics: list[str],
    robot_state: bool = False,
) -> str:
    """The HELLO JSON; with ``robot_state`` it offers to send robot state."""
    import isaaccapture

    hello: dict[str, Any] = {
        "protocol": PROTOCOL_VERSION,
        "isaaccapture_version": isaaccapture.__version__,
        "app_name": app_name,
        "tick_rate_hz": float(tick_rate_hz),
        "trackers": trackers,
        "topics": list(topics),
    }
    if robot_state:
        hello["robot_state"] = {"version": ROBOT_STATE_VERSION}
    return json.dumps(hello)


def describe_stage(status: dict | None) -> str:
    """The stage of a STATUS, with its message, for a timeout error."""
    if not status:
        return "no status from the server yet"
    stage = str(status.get("stage") or "unknown stage")
    message = status.get("message")
    return f"{stage} ({message})" if message else stage


def ready_reported(status: dict | None) -> bool:
    """Whether the server has sent READY: READY carries stage "ready", every later STATUS "running"."""
    return bool(status) and status.get("stage") in _READY_STAGES


def not_ready_message(endpoint: str, stage: str, timeout_s: float | None) -> str:
    after = "" if timeout_s is None else f" after {timeout_s:g} s"
    return f"Teleop Session Server at {endpoint} was not ready{after}: {stage}"


def server_version(hello_ack: str) -> str:
    """The ``server_version`` of a HELLO_ACK, or ``"unknown"``."""
    version = (_parse_object(hello_ack) or {}).get("server_version")
    return version if isinstance(version, str) and version else "unknown"


def robot_state_agreed(hello_ack: str) -> bool:
    """Whether a HELLO_ACK takes robot state in the version this robot app sends."""
    entry = (_parse_object(hello_ack) or {}).get("robot_state")
    if not isinstance(entry, dict):
        return False
    version = entry.get("version")
    return type(version) is int and version == ROBOT_STATE_VERSION


class Deadline:
    """The end of ``timeout_s`` from now; ``None`` never ends."""

    def __init__(self, timeout_s: float | None) -> None:
        self.timeout_s = timeout_s
        self._end = None if timeout_s is None else time.monotonic() + timeout_s

    def remaining_s(self) -> float | None:
        return None if self._end is None else max(0.0, self._end - time.monotonic())

    def remaining_ms(self, cap_s: float | None = None) -> int:
        """Milliseconds left, at most ``cap_s``; -1 (no limit) when neither bounds it."""
        remaining = self.remaining_s()
        if cap_s is not None:
            remaining = cap_s if remaining is None else min(remaining, cap_s)
        return -1 if remaining is None else round(remaining * 1000)

    def expired(self) -> bool:
        return self._end is not None and time.monotonic() >= self._end


class RemoteStatus:
    """The server's newest STATUS (or READY), parsed again only when it changes. Thread-safe."""

    def __init__(self, session: Any) -> None:
        self._session = session
        self._lock = threading.Lock()
        self._text: str | None = None
        self._status: dict | None = None

    def latest(self) -> dict | None:
        text = self._session.latest_status()
        with self._lock:
            if text is not None and text != self._text:
                status = _parse_object(text)
                if status is None:
                    raise ValueError(
                        "STATUS from the Teleop Session Server must be a JSON object"
                    )
                if "stage" in status and not isinstance(status["stage"], str):
                    raise ValueError(
                        "STATUS from the Teleop Session Server must have a string stage"
                    )
                self._text = text
                self._status = status
            return self._status

    def reports_ready(self) -> bool:
        """Leave malformed STATUS reporting to the provider poll during a step."""
        try:
            return ready_reported(self.latest())
        except ValueError:
            return False


class RemoteOpenXRSession:
    """Stands in for the server's OpenXR session; its provider snapshot comes from STATUS.

    With ``no_headset_before_openxr`` the time before the server's OpenXR session exists
    reads as a headset that is not connected, not as a malformed STATUS.
    """

    def __init__(
        self, status: RemoteStatus, *, no_headset_before_openxr: bool = False
    ) -> None:
        self._status = status
        self._no_headset_before_openxr = no_headset_before_openxr

    def get_provider_snapshot(self) -> SimpleNamespace:
        """The newest STATUS headset entry as ``oxr.OpenXRSession.get_provider_snapshot()`` returns it.

        Raises ``ValueError`` when the entry is missing or malformed.
        """
        from isaaccapture import oxr

        status = self._status.latest()
        if self._no_headset_before_openxr and _before_openxr(status):
            return SimpleNamespace(
                state=oxr.OpenXRProviderState.AVAILABLE,
                headset_state=oxr.OpenXRHeadsetState.DISCONNECTED,
                reason=oxr.OpenXRProviderReason.TRACKING_UNAVAILABLE,
                result_code=None,
                error=f"Teleop Session Server: {describe_stage(status)}",
            )
        entry = (status or {}).get("headset")
        try:
            state = oxr.OpenXRProviderState.__members__[entry["state"]]
            headset_state = oxr.OpenXRHeadsetState.__members__[entry["headset_state"]]
            reason = oxr.OpenXRProviderReason.__members__[entry["reason"]]
        except (KeyError, TypeError) as error:
            raise ValueError(
                f"STATUS from the Teleop Session Server has no valid headset entry: {entry!r}"
            ) from error
        healthy = (
            state == oxr.OpenXRProviderState.AVAILABLE
            and headset_state == oxr.OpenXRHeadsetState.CONNECTED
        )
        return SimpleNamespace(
            state=state,
            headset_state=headset_state,
            reason=reason,
            result_code=None,
            error=""
            if healthy
            else (
                f"Teleop Session Server reports OpenXR {state.name}, headset "
                f"{headset_state.name} ({reason.name})"
            ),
        )


def _before_openxr(status: dict | None) -> bool:
    """Whether no STATUS came yet, or the newest one is of a server without an OpenXR session."""
    if status is None:
        return True
    return (
        status.get("stage") == CONNECTING_OPENXR
        and status.get("headset") == NO_HEADSET_ENTRY
    )


def _tracker_type(tracker: Any, owner: str) -> str:
    get_name = getattr(tracker, "get_name", None)
    if not callable(get_name):
        raise ValueError(f"{owner} is not a DeviceIO tracker: {type(tracker).__name__}")
    return get_name()


def _parse_object(text: str) -> dict | None:
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None
