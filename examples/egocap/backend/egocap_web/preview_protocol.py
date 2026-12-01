# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""WS /api/session snapshot adapter and the 32-byte browser binary tracking
header. This is a browser-facing envelope distinct from CaptureServer's own
wire protocol: SNAPSHOT=3/version=1 is a capture-preview projection of
native CaptureStarted/CaptureStatus/CaptureStopped facts, not a new hardware
schema, and the binary header's bytes are not the upstream GTC1 header.
"""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass
from typing import Any

from capture_server import protocol as p
from capture_server.client import CaptureStarted, CaptureStatus, CaptureStopped

from .capture_preview import CameraSlot, TrackingSlot


@dataclass(frozen=True)
class NativeFacts:
    """The one owner value for every native CaptureClient callback fact --
    CaptureStatusMonitor replaces this atomically per callback instead of
    hand-syncing three separate mutable attributes. Both the HTTP response
    (CaptureStatusMonitor.snapshot(), derived fresh from this value, not a
    second independently-updated copy) and this module's WS snapshot derive
    their native-fact fields from the same value; the transport-local facts
    each serves beyond these (HTTP's connecting/error_message, the WS
    snapshot's binary_generation) stay local to their own caller.

    ``latest_status`` is the last non-None ``CaptureStatus.status`` seen --
    a STARTING observation's ``status.status`` is None before any
    StatusSnapshot exists; once one has been observed, retain it even
    across a later observation that happens not to carry one, rather than
    letting a response flicker back to an empty status."""

    started: CaptureStarted | None = None
    status: CaptureStatus | None = None
    stopped: CaptureStopped | None = None
    latest_status: p.StatusSnapshot | None = None


PREVIEW_VERSION = 1
SNAPSHOT_TYPE = 3

# Browser binary envelope: <uint32 generation><uint8 kind><uint8 reserved>
# <uint16 stream_id><uint64 sequence><uint64 capture_time_ns><uint64 receive_time_ns>
BINARY_HEADER_SIZE = 32
BINARY_KIND_TRACKING = 1
BINARY_KIND_IMAGE = 2  # not emitted in this increment
_HEADER_STRUCT = struct.Struct("<IBBHQQQ")

# Initial application limits for this preview relay.
MAX_WS_VIEWERS = 4
MAX_MJPEG_VIEWERS_PER_CAMERA = 4
MAX_JSON_SNAPSHOT_BYTES = 128 * 1024
SEND_TIMEOUT_S = 2.0
SENDER_INTERVAL_S = 0.1
HEARTBEAT_INTERVAL_S = 1.0


def _sample_hz(env_name: str, default: float) -> float:
    """Read a positive sampling rate (Hz) from ``env_name``, falling back to ``default``.

    The browser preview is deliberately decimated below the capture rate (60 Hz cameras, 60+ Hz
    tracking) because every viewer pays for each sample over the WebSocket/MJPEG relay. A station
    that wants the page to show the native rate -- e.g. to verify a 60 Hz camera feed by eye --
    raises the rate at deployment time rather than by editing this module.
    """
    raw = os.environ.get(env_name)
    # Unset or blank keeps the conservative default; a non-positive or unparsable value is a
    # deployment typo and stops startup rather than silently running at the default.
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{env_name} must be a number of Hz, got {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"{env_name} must be > 0 Hz, got {raw!r}")
    return value


TRACKING_SAMPLE_HZ = _sample_hz("EGOCAP_TRACKING_SAMPLE_HZ", 10.0)
CAMERA_SAMPLE_HZ = _sample_hz("EGOCAP_CAMERA_SAMPLE_HZ", 10.0)

# Recording commands: a small, bounded JSON command from the browser gets a
# real accept/reject reply -- see recording_command.py for the actual
# parse/handling logic. The bound is tiny because every recognized action's
# payload is itself small (a batch/episode id, a task string); anything
# larger is rejected as a protocol violation rather than silently truncated.
MAX_RECORDING_COMMAND_BYTES = 8 * 1024
PENDING_REPLY_QUEUE_SIZE = 8

#: The members of a plugin's configuration that name the glove calibration file loaded for a hand.
_CALIBRATION_KEYS = ("left_calibration", "right_calibration")
#: A glove calibration file's name wherever it stands in a text: the characters CaptureServer's rule for such a
#: name admits, up to its extension.
_CALIBRATION_FILE = re.compile(r"[A-Za-z0-9_.-]+\.mcal")
#: What stands in a text where it named a glove calibration file.
A_CALIBRATION_FILE = "(a glove calibration file)"


def pack_tracking_header(
    *, generation: int, stream_id: int, sequence: int, capture_time_ns: int, receive_time_ns: int
) -> bytes:
    """Packs the 32-byte browser binary envelope prefix for one tracking sample."""
    return _HEADER_STRUCT.pack(
        generation, BINARY_KIND_TRACKING, 0, stream_id, sequence, capture_time_ns, receive_time_ns
    )


def without_file_names(value: Any) -> Any:
    """A text, or a JSON value and every text in it, with the name of each glove calibration file replaced.

    A glove calibration file is named after its operator, and the capture status and the viewers' socket are
    read without the control token. CaptureServer's own words for a failure (a refused start, a session's end,
    a device's error) are passed on there, and can name the file they are about.
    """
    if isinstance(value, str):
        return _CALIBRATION_FILE.sub(A_CALIBRATION_FILE, value)
    if isinstance(value, dict):
        return {key: without_file_names(item) for key, item in value.items()}
    if isinstance(value, list):
        return [without_file_names(item) for item in value]
    return value


def _effective_config_to_json(config: p.CaptureConfiguration) -> dict:
    """The configuration a session runs with, as a viewer is told it: whether each glove has a calibration
    file loaded, and never the file's name, which is its operator's. A hand without a file has no key, as in
    CaptureServer's own form."""
    data = config.to_json()
    for plugin in data["plugins"]:
        for key in _CALIBRATION_KEYS:
            if key in plugin:
                plugin[key] = True
    return data


def _capture_started_to_json(started: CaptureStarted) -> dict:
    """Boundary adapter for the snapshot's capture.started member."""
    return {
        "session_id": started.session_id,
        "running": started.running,
        "mode": int(started.mode),
        "effective_config": _effective_config_to_json(started.effective_config),
        "clock": started.clock.to_json(),
        "streams": [s.to_json() for s in started.streams],
    }


def _capture_status_to_json(status: CaptureStatus) -> dict:
    """Boundary adapter for the snapshot's capture.status member."""
    return {
        "session_id": status.session_id,
        "type": int(status.type),
        "running": status.running,
        "startup_stage": None if status.startup_stage is None else int(status.startup_stage),
        "message": status.message,
        "status": None if status.status is None else _status_snapshot_to_json(status.status),
    }


def _capture_stopped_to_json(stopped: CaptureStopped) -> dict:
    """Boundary adapter for the snapshot's capture.stopped member, preserving
    the final native status rather than an earlier observation."""
    return {
        "session_id": stopped.session_id,
        "running": stopped.running,
        "reason": None if stopped.reason is None else int(stopped.reason),
        "error_message": stopped.error_message,
        "status": None if stopped.status is None else _status_snapshot_to_json(stopped.status),
        "streams": (None if stopped.streams is None else [s.to_json() for s in stopped.streams]),
    }


#: Facts the capture protocol does not carry, so a reader never mistakes their absence for a clean value.
CAPTURE_FACTS_UNAVAILABLE = ("per_stream_counters_at_episode_boundaries", "sync_lock_telemetry", "exposure_gain")


def capture_session_facts(native: NativeFacts) -> dict | None:
    """The capture session behind a take: effective configuration, clock, streams and the latest device status.

    None before any capture session has started. Stream counters are included only once the session has
    ended; the protocol reports no counters at episode boundaries.
    """
    if native.started is None:
        return None
    facts = _capture_started_to_json(native.started)
    # A take's own record states the configuration as CaptureServer does, the glove calibration files by name:
    # the form above is the viewers', who read without the control token and are told only that a file is
    # loaded. The take names its operator already, and a reader of it must find the same members with the
    # same kinds of value whichever station recorded it.
    facts["effective_config"] = native.started.effective_config.to_json()
    if native.latest_status is not None:
        facts["latest_status"] = _status_snapshot_to_json(native.latest_status)
    if native.stopped is not None:
        facts["stopped"] = _capture_stopped_to_json(native.stopped)
    facts["unavailable"] = list(CAPTURE_FACTS_UNAVAILABLE)
    return facts


def _status_snapshot_to_json(status: p.StatusSnapshot) -> dict:
    """Boundary adapter for one native StatusSnapshot (providers/devices)."""
    # Same nanosecond-timestamp-as-decimal-string boundary rule as the
    # existing /api/capture-status response -- JS floats lose precision
    # above 2**53.
    data = status.to_json()
    data["updated_at_ns"] = str(data["updated_at_ns"])
    return data


def _age_ms(slot_monotonic: float, now_monotonic: float) -> int:
    """Backend-local age of a sample, from its receipt time to now."""
    return max(0, round((now_monotonic - slot_monotonic) * 1000))


def _tracking_descriptor(native: NativeFacts) -> p.TrackingStream | None:
    """The accepted tracking stream descriptor, if any."""
    if native.started is None:
        return None
    return next((s for s in native.started.streams if isinstance(s, p.TrackingStream)), None)


def _camera_descriptors(native: NativeFacts) -> tuple[p.CameraStream, ...]:
    """The accepted camera stream descriptors, if any."""
    if native.started is None:
        return ()
    return tuple(s for s in native.started.streams if isinstance(s, p.CameraStream))


def _sample_entry(slot: TrackingSlot | CameraSlot | None, diagnostic: str | None, now_monotonic: float) -> dict:
    """Boundary adapter for one samples.tracking/cameras[] entry."""
    if slot is None:
        return {"sequence": None, "age_ms": None, "diagnostic": diagnostic}
    return {
        "sequence": str(slot.sequence),
        "age_ms": _age_ms(slot.received_monotonic, now_monotonic),
        "diagnostic": diagnostic,
    }


def build_snapshot(
    *,
    backend_instance_id: str,
    revision: int,
    station_label: str,
    profile_label: str,
    connecting: bool,
    native: NativeFacts,
    error_message: str | None,
    binary_generation: int | None,
    tracking_slot: TrackingSlot | None,
    tracking_diagnostic: str | None,
    camera_slots_by_name: dict[str, CameraSlot],
    camera_diagnostics: dict[str, str],
    now_monotonic: float,
) -> dict:
    """Builds one SNAPSHOT=3 JSON message from one coherent native
    observation (``native``) plus the latest preview samples and the
    genuinely connection-specific ``binary_generation``. Everything else
    advertised (tracking/camera descriptors, the session ID in each camera
    URL) is derived from ``native.started`` here, not passed in separately
    by the caller. ``now_monotonic`` must come from the same monotonic
    clock used to record slot receipt times. The message is for viewers,
    who need no token: it names no glove calibration file."""
    tracking_descriptor = _tracking_descriptor(native)
    camera_descriptors = _camera_descriptors(native)
    session_id_for_url = native.started.session_id if native.started is not None else ""

    samples_tracking = None
    if tracking_descriptor is not None:
        samples_tracking = _sample_entry(tracking_slot, tracking_diagnostic, now_monotonic)

    samples_cameras = []
    for cam in camera_descriptors:
        entry = _sample_entry(camera_slots_by_name.get(cam.name), camera_diagnostics.get(cam.name), now_monotonic)
        entry["stream_id"] = cam.stream_id
        entry["name"] = cam.name
        entry["url"] = (
            f"/stream{cam.stream_id}?backend_instance_id={backend_instance_id}&session_id={session_id_for_url}"
        )
        samples_cameras.append(entry)

    # What CaptureServer said of the session in its own words goes out without the name of a calibration file.
    capture = without_file_names(
        {
            "connecting": connecting,
            "started": None if native.started is None else _capture_started_to_json(native.started),
            "status": None if native.status is None else _capture_status_to_json(native.status),
            "stopped": None if native.stopped is None else _capture_stopped_to_json(native.stopped),
            "error_message": error_message,
            "binary_generation": binary_generation,
        }
    )
    return {
        "version": PREVIEW_VERSION,
        "type": SNAPSHOT_TYPE,
        "backend_instance_id": backend_instance_id,
        "revision": revision,
        "station_label": station_label,
        "profile_label": profile_label,
        "capture": capture,
        "samples": {
            "tracking": samples_tracking,
            "cameras": samples_cameras,
        },
    }
