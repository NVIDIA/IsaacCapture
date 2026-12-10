# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Wire protocol for the generic IsaacCapture (IC) + OAK-D CaptureServer.

Implements the 32-byte GTC1 binary header, the ``ic_tracking_v1`` tracking
payload codec, the request models, the server event dataclasses and their
JSON encode/decode (``to_json``/``from_json``), and strict wire parsing for
Begin/Stop. This module performs no numeric tracking-payload decoding for
delivery to applications -- ``capture_server.client``'s ``CaptureFrame``
hands the raw payload through unchanged: no automatic pose/joint/button/
presence decoding.

Every closed protocol choice is a Python ``IntEnum`` sent as a JSON or
binary integer on the wire -- never an enum name or other string.

This module is acquisition-free: it only packs/unpacks bytes and JSON
dicts, never opens a socket or a device (``capture_server.client`` owns the
WebSocket transport and calls into this module to encode/decode messages).
``ProtocolError`` is raised for a received wire violation: parsing
Begin/Stop (the two families CaptureServer itself receives) and parsing any
server-to-client JSON/binary message or status record (what a client
receives). ``ValueError`` is raised for local construction mistakes in any
of this module's dataclasses -- e.g. building a ``BeginRequest`` or a
``SessionStopped`` with invalid field values before ever touching JSON.
"""

from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from dataclasses import fields as dataclasses_fields
from enum import IntEnum
from types import MappingProxyType
from typing import Any, TypedDict

import numpy as np

PROTOCOL_VERSION = 1


class ProtocolError(ValueError):
    """Raised for a received envelope, descriptor, header or payload that
    violates the protocol. Distinct from ``ValueError``, which this
    module's dataclasses raise for a local construction mistake (building
    a request/event with invalid field values before it ever touches the
    wire). Defined early (before the header/tracking-payload codecs below)
    so ``HeaderError``/``TrackingPayloadError`` can subclass it -- every
    malformed-header or malformed-payload condition IS a protocol
    violation, and callers that catch ``ProtocolError`` (e.g.
    ``CaptureClient``'s receive loop) must catch those too."""


# ---------------------------------------------------------------------------
# Wire IntEnums. Every closed protocol choice is sent on the wire as an
# integer, never an enum name or other string. Values are assigned
# explicitly and never reordered or reused.
# ---------------------------------------------------------------------------


class MessageType(IntEnum):
    BEGIN = 1
    STOP = 2
    SESSION_STARTING = 3
    SESSION_BEGUN = 4
    SESSION_STATUS = 5
    SESSION_STOPPED = 6
    CAPTURE_FRAME = 7
    CAPTURE_IMAGE = 8
    SESSION_INIT = 9
    REQUEST_REJECTED = 10
    # Station queries on the read-only /query route: one request, one reply, no session and no ownership.
    QUERY_DEVICES = 11
    DEVICES = 12
    # Calibration operations. The numeric names below are the wire form of the symbolic operation names
    # startCalibration, confirmCalibrationStep, stopCalibration, CalibrationStarted, CalibrationStatus,
    # CalibrationStepAccepted and CalibrationStopped.
    START_CALIBRATION = 13
    CONFIRM_CALIBRATION_STEP = 14
    STOP_CALIBRATION = 15
    CALIBRATION_STARTED = 16
    CALIBRATION_STATUS = 17
    CALIBRATION_STEP_ACCEPTED = 18
    CALIBRATION_STOPPED = 19
    # Asks the server to run its camera delivery check again; the answer is the network_check in the next status.
    RUN_NETWORK_CHECK = 20
    # A read-only query of the server's general status on the /query route: one request, one reply, no session.
    QUERY_STATUS = 21
    SERVER_STATUS = 22


class SourceType(IntEnum):
    HEAD = 1
    CONTROLLERS = 2
    HANDS = 3


class PluginType(IntEnum):
    MANUS = 1


class ManusDataset(IntEnum):
    HUMAN = 1
    #: The gloves' raw fingertip sensors. Off unless requested.
    SENSORS = 2


class ManusCalibrationCatalogStatus(IntEnum):
    """Whether the Manus MCAL folder listing is usable."""

    READY = 1
    DISABLED = 2
    UNAVAILABLE = 3


class CaptureMode(IntEnum):
    MOCK = 0
    LIVE = 1


class StartupStage(IntEnum):
    INITIALIZING = 1
    WAITING_FOR_HEADSET = 2
    CONNECTING = 3
    STARTING_SOURCES = 4


class StopReason(IntEnum):
    REQUESTED = 1
    OWNER_DISCONNECTED = 4
    SERVER_SHUTDOWN = 6
    IC_ERROR = 7
    IC_EXITED = 8
    CAMERA_ERROR = 9


class RejectionReason(IntEnum):
    INVALID_CONFIG = 1
    BUSY = 2
    UNKNOWN_SESSION = 3


class HandSide(IntEnum):
    LEFT = 1
    RIGHT = 2


class CalibrationPhase(IntEnum):
    CONNECTING = 1
    AWAITING_STEP = 2
    CAPTURING_STEP = 3
    SAVING = 4
    STOPPING = 5


class CalibrationStepMode(IntEnum):
    HOLD = 0
    MOTION = 1


class CalibrationStopReason(IntEnum):
    COMPLETED = 0
    CANCELLED = 1
    FAILED = 2
    # The server could not establish what the worker did (for example it stopped answering and was
    # terminated); no files are offered.
    UNCERTAIN = 3


class StreamKind(IntEnum):
    TRACKING = 1
    IMAGE = 2
    # A camera offered through a LiveKit room: described here, never sent as frames by this server.
    LIVEKIT_IMAGE = 3


class BinaryKind(IntEnum):
    CAPTURE_FRAME = 1
    CAPTURE_IMAGE = 2


class TrackingSchema(IntEnum):
    IC_TRACKING_V1 = 1


class WireDType(IntEnum):
    UINT8 = 1
    FLOAT32_LE = 2
    FLOAT64_LE = 3


class CameraType(IntEnum):
    OAK_D_COLOR = 1


class ImageCodec(IntEnum):
    JPEG = 1


class ClockDomain(IntEnum):
    CAPTURE_HOST_MONOTONIC = 1


class TimeUnit(IntEnum):
    NANOSECONDS = 1


class LiveKitTimestampBasis(IntEnum):
    """What a LiveKit frame's ``user_timestamp_us`` means.

    Recording accepts the two monotonic bases: the frame-ready time (1) and the sensor capture event (4).
    """

    # The publisher host's monotonic clock in microseconds, read when the frame is ready to encode: after capture
    # and conversion, so later than the sensor's capture event. Recordable: the PC maps it onto its own monotonic
    # clock with the publisher's four-timestamp clock-sync exchanges.
    PUBLISHER_MONOTONIC_US = 1
    # Unix time in microseconds on the publisher host when the frame finished conversion: processing time,
    # later than capture by the capture and conversion delay.
    PUBLISHER_PROCESSING_UNIX_US = 2
    # The sensor's capture event in microseconds on the publisher host's monotonic clock, mapped from the sensor's
    # own counter by a sender that has verified the mapping. Recordable the same way as PUBLISHER_MONOTONIC_US.
    SENSOR_CAPTURE_MONOTONIC_US = 4


class SampleTimeSemantics(IntEnum):
    HOST_POLL = 1


class PoseRepresentation(IntEnum):
    POSITION_QUATERNION = 1


class QuaternionOrder(IntEnum):
    XYZW = 1


class PositionUnit(IntEnum):
    METERS = 1


class Axes(IntEnum):
    RIGHT_HANDED_Y_UP_MINUS_Z_FORWARD = 1


class HandJointOrder(IntEnum):
    OPENXR_26 = 1


class ProviderType(IntEnum):
    PLUGIN = 1
    OPENXR_RUNTIME = 2


class ProviderState(IntEnum):
    INITIALIZING = 1
    AVAILABLE = 2
    FAILED = 3
    STOPPED = 4


class DeviceState(IntEnum):
    INITIALIZING = 1
    UNKNOWN = 2
    CONNECTED = 3
    DISCONNECTED = 4
    DEGRADED = 5
    FAILED = 6
    UNAVAILABLE = 7
    DISABLED = 8


class StatusReason(IntEnum):
    NONE = 0
    PROVIDER_INITIALIZING = 1
    PROVIDER_FAILED = 2
    PROVIDER_STOPPED = 3
    NO_REPORT = 4
    STALE_REPORT = 5
    MALFORMED_REPORT = 6
    UNSUPPORTED_SCHEMA_VERSION = 7
    NO_HARDWARE_SIGNAL = 8
    CALIBRATION_FAILED = 9
    NO_CURRENT_DATA = 10
    DEVICE_ERROR = 11
    DISABLED_BY_CONFIGURATION = 12
    PROCESS_EXITED = 13
    PROCESS_SIGNALED = 14
    PROCESS_OBSERVATION_ERROR = 15
    STARTUP_FAILED = 16
    RUNTIME_UPDATE_FAILED = 17
    OPENXR_SESSION_READY = 18
    EXTERNAL_OPENXR_HEALTH_UNKNOWN = 19
    OPENXR_FORM_FACTOR_UNAVAILABLE = 20
    OPENXR_SESSION_LOST = 21
    OPENXR_INSTANCE_LOST = 22
    OPENXR_POLL_ERROR = 23


# ---------------------------------------------------------------------------
# Binary header: GTC1, 32 bytes, no implicit padding.
# ---------------------------------------------------------------------------

_HEADER_STRUCT = struct.Struct("<4sBBHQQQ")
HEADER_SIZE = _HEADER_STRUCT.size
assert HEADER_SIZE == 32

_MAGIC = b"GTC1"


@dataclass(frozen=True)
class FrameMetadata:
    """The decoded Python values from one binary message's 32-byte header.
    ``stream_id`` identifies which SessionInit stream descriptor this
    message belongs to; the session ID is never repeated per-frame -- it
    comes from the owner connection's active SessionBegun association."""

    kind: BinaryKind
    stream_id: int
    sequence: int
    capture_time_ns: int
    receive_time_ns: int


class HeaderError(ProtocolError):
    """Raised for a binary message whose header is malformed."""


def encode_header(header: FrameMetadata, payload: bytes) -> bytes:
    packed = _HEADER_STRUCT.pack(
        _MAGIC,
        PROTOCOL_VERSION,
        int(header.kind),
        header.stream_id,
        header.sequence,
        header.capture_time_ns,
        header.receive_time_ns,
    )
    return packed + payload


def decode_header(message: bytes) -> tuple[FrameMetadata, bytes]:
    """Split one binary WebSocket message into its header and payload."""
    if len(message) < HEADER_SIZE:
        raise HeaderError(f"message too short for a header: {len(message)} bytes")
    magic, version, kind, stream_id, sequence, capture_time_ns, receive_time_ns = _HEADER_STRUCT.unpack(
        message[:HEADER_SIZE]
    )
    if magic != _MAGIC:
        raise HeaderError(f"bad magic {magic!r}, expected {_MAGIC!r}")
    if version != PROTOCOL_VERSION:
        raise HeaderError(f"unsupported version {version}, expected {PROTOCOL_VERSION}")
    try:
        kind_enum = BinaryKind(kind)
    except ValueError as exc:
        raise HeaderError(f"unknown binary kind {kind}") from exc
    header = FrameMetadata(
        kind=kind_enum,
        stream_id=stream_id,
        sequence=sequence,
        capture_time_ns=capture_time_ns,
        receive_time_ns=receive_time_ns,
    )
    return header, message[HEADER_SIZE:]


# ---------------------------------------------------------------------------
# ic_tracking_v1: the combined tracking payload, stream ID 0.
# ---------------------------------------------------------------------------

_WIRE_DTYPE_BY_NUMPY: dict[str, WireDType] = {
    "u1": WireDType.UINT8,
    "f4": WireDType.FLOAT32_LE,
    "f8": WireDType.FLOAT64_LE,
}


@dataclass(frozen=True)
class Field:
    name: str
    dtype: str  # numpy dtype string: "u1", "f4", "f8"
    shape: tuple[int, ...]
    offset: int

    @property
    def numpy_dtype(self) -> np.dtype:
        return np.dtype(self.dtype)

    @property
    def wire_dtype(self) -> WireDType:
        return _WIRE_DTYPE_BY_NUMPY[self.dtype]

    @property
    def nbytes(self) -> int:
        count = 1
        for dim in self.shape:
            count *= dim
        return count * self.numpy_dtype.itemsize


def _hand_fields(prefix: str, start_offset: int) -> list[Field]:
    offset = start_offset
    fields = [Field(f"{prefix}.present", "u1", (), offset)]
    offset += fields[-1].nbytes
    fields.append(Field(f"{prefix}.joint_positions", "f4", (26, 3), offset))
    offset += fields[-1].nbytes
    fields.append(Field(f"{prefix}.joint_orientations", "f4", (26, 4), offset))
    offset += fields[-1].nbytes
    fields.append(Field(f"{prefix}.joint_radii", "f4", (26,), offset))
    offset += fields[-1].nbytes
    fields.append(Field(f"{prefix}.joint_valid", "u1", (26,), offset))
    return fields


def _sensor_fields(prefix: str, start_offset: int) -> list[Field]:
    """One glove's raw fingertip sensors, thumb to little finger."""
    offset = start_offset
    fields = [Field(f"{prefix}.sensor_present", "u1", (), offset)]
    offset += fields[-1].nbytes
    fields.append(Field(f"{prefix}.sensor_positions", "f4", (5, 3), offset))
    offset += fields[-1].nbytes
    fields.append(Field(f"{prefix}.sensor_orientations", "f4", (5, 4), offset))
    return fields


def _controller_fields(prefix: str, start_offset: int) -> list[Field]:
    offset = start_offset
    names_dtypes_shapes = [
        ("present", "u1", ()),
        ("grip_position", "f4", (3,)),
        ("grip_orientation", "f4", (4,)),
        ("grip_is_valid", "u1", ()),
        ("aim_position", "f4", (3,)),
        ("aim_orientation", "f4", (4,)),
        ("aim_is_valid", "u1", ()),
        ("primary_click", "f8", ()),
        ("secondary_click", "f8", ()),
        ("thumbstick_x", "f8", ()),
        ("thumbstick_y", "f8", ()),
        ("thumbstick_click", "f8", ()),
        ("menu_click", "f8", ()),
        ("squeeze_value", "f8", ()),
        ("trigger_value", "f8", ()),
    ]
    fields = []
    for name, dtype, shape in names_dtypes_shapes:
        f = Field(f"{prefix}.{name}", dtype, shape, offset)
        fields.append(f)
        offset += f.nbytes
    return fields


def _build_ic_tracking_v1_fields() -> tuple[Field, ...]:
    fields: list[Field] = []
    offset = 0

    head_spec = [
        ("head.present", "u1", ()),
        ("head.position", "f4", (3,)),
        ("head.orientation", "f4", (4,)),
        ("head.is_valid", "u1", ()),
        ("head.is_tracked", "u1", ()),
    ]
    for name, dtype, shape in head_spec:
        f = Field(name, dtype, shape, offset)
        fields.append(f)
        offset += f.nbytes

    left_controller = _controller_fields("controller_left", offset)
    fields.extend(left_controller)
    offset = left_controller[-1].offset + left_controller[-1].nbytes

    right_controller = _controller_fields("controller_right", offset)
    fields.extend(right_controller)
    offset = right_controller[-1].offset + right_controller[-1].nbytes

    left_hand = _hand_fields("hand_left", offset)
    fields.extend(left_hand)
    offset = left_hand[-1].offset + left_hand[-1].nbytes

    right_hand = _hand_fields("hand_right", offset)
    fields.extend(right_hand)
    offset = right_hand[-1].offset + right_hand[-1].nbytes

    left_sensors = _sensor_fields("manus_left", offset)
    fields.extend(left_sensors)
    offset = left_sensors[-1].offset + left_sensors[-1].nbytes

    right_sensors = _sensor_fields("manus_right", offset)
    fields.extend(right_sensors)

    return tuple(fields)


IC_TRACKING_V1_FIELDS: tuple[Field, ...] = _build_ic_tracking_v1_fields()
IC_TRACKING_V1_PAYLOAD_SIZE = IC_TRACKING_V1_FIELDS[-1].offset + IC_TRACKING_V1_FIELDS[-1].nbytes
assert IC_TRACKING_V1_PAYLOAD_SIZE == 2277, (
    f"ic_tracking_v1 payload size drifted: {IC_TRACKING_V1_PAYLOAD_SIZE}, "
    "expected the fixed 2277-byte tracking payload"
)

# 26-joint OpenXR hand order: palm, wrist, four thumb joints, then five each
# for index/middle/ring/little. Never reordered, never reduced to 25 (that
# is a client-side conversion, not something CaptureServer performs).
HAND_JOINT_NAMES: tuple[str, ...] = (
    "PALM",
    "WRIST",
    "THUMB_METACARPAL",
    "THUMB_PROXIMAL",
    "THUMB_DISTAL",
    "THUMB_TIP",
    "INDEX_METACARPAL",
    "INDEX_PROXIMAL",
    "INDEX_INTERMEDIATE",
    "INDEX_DISTAL",
    "INDEX_TIP",
    "MIDDLE_METACARPAL",
    "MIDDLE_PROXIMAL",
    "MIDDLE_INTERMEDIATE",
    "MIDDLE_DISTAL",
    "MIDDLE_TIP",
    "RING_METACARPAL",
    "RING_PROXIMAL",
    "RING_INTERMEDIATE",
    "RING_DISTAL",
    "RING_TIP",
    "LITTLE_METACARPAL",
    "LITTLE_PROXIMAL",
    "LITTLE_INTERMEDIATE",
    "LITTLE_DISTAL",
    "LITTLE_TIP",
)
assert len(HAND_JOINT_NAMES) == 26


class TrackingPayloadError(ProtocolError):
    """Raised for a tracking payload that doesn't match ic_tracking_v1."""


_FIELDS_BY_NAME: dict[str, Field] = {f.name: f for f in IC_TRACKING_V1_FIELDS}


def encode_tracking_frame(values: dict[str, Any]) -> bytes:
    """Pack *values* (field name -> array-like/scalar) into one
    ic_tracking_v1 payload. Every declared field must be present; this
    function does not fill in defaults -- callers (the mock source) decide
    what an absent group's zeroed/identity placeholder values are."""
    missing = [f.name for f in IC_TRACKING_V1_FIELDS if f.name not in values]
    if missing:
        raise TrackingPayloadError(f"missing required field(s): {missing}")
    buf = bytearray(IC_TRACKING_V1_PAYLOAD_SIZE)
    for field_ in IC_TRACKING_V1_FIELDS:
        arr = np.asarray(values[field_.name], dtype=field_.numpy_dtype).reshape(field_.shape)
        buf[field_.offset : field_.offset + field_.nbytes] = arr.tobytes()
    return bytes(buf)


def decode_tracking_frame(payload: bytes) -> dict[str, np.ndarray]:
    """Unpack one ic_tracking_v1 payload into field name -> numpy array."""
    if len(payload) != IC_TRACKING_V1_PAYLOAD_SIZE:
        raise TrackingPayloadError(f"payload is {len(payload)} bytes, expected {IC_TRACKING_V1_PAYLOAD_SIZE}")
    result: dict[str, np.ndarray] = {}
    for field_ in IC_TRACKING_V1_FIELDS:
        raw = payload[field_.offset : field_.offset + field_.nbytes]
        arr = np.frombuffer(raw, dtype=field_.numpy_dtype).reshape(field_.shape)
        result[field_.name] = arr.copy()
    return result


def field(name: str) -> Field:
    try:
        return _FIELDS_BY_NAME[name]
    except KeyError:
        raise TrackingPayloadError(f"no such ic_tracking_v1 field: {name!r}") from None


def _intrinsics_to_json(
    intrinsics: tuple[tuple[float, float, float], ...] | None,
) -> list[list[float]] | None:
    return [list(row) for row in intrinsics] if intrinsics is not None else None


def _parse_intrinsics(data: Any, context: str) -> tuple[tuple[float, float, float], ...] | None:
    if data is None:
        return None
    if (
        not isinstance(data, list)
        or len(data) != 3
        or not all(isinstance(row, list) and len(row) == 3 for row in data)
    ):
        raise ProtocolError(f"{context} must be null or a [3,3] numeric array")
    try:
        return tuple(tuple(float(v) for v in row) for row in data)
    except (TypeError, ValueError) as exc:
        raise ProtocolError(f"{context} must contain only numbers") from exc


@dataclass(frozen=True)
class FieldDescriptor:
    """One field of a TrackingLayout."""

    name: str
    dtype: WireDType
    shape: tuple[int, ...]
    offset: int

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dtype": int(self.dtype),
            "shape": list(self.shape),
            "offset": self.offset,
        }

    @classmethod
    def from_json(cls, data: Any) -> FieldDescriptor:
        _require_keys(data, {"name", "dtype", "shape", "offset"}, "a field descriptor")
        name = data.get("name")
        if not isinstance(name, str) or not name:
            raise ProtocolError("field.name must be a nonempty string")
        dtype = _require_int_enum(data.get("dtype"), WireDType, "field.dtype")
        shape_raw = data.get("shape")
        if not isinstance(shape_raw, list) or not all(type(d) is int and d > 0 for d in shape_raw):
            raise ProtocolError("field.shape must be a list of positive integers")
        offset = data.get("offset")
        if type(offset) is not int or offset < 0:
            raise ProtocolError("field.offset must be a nonnegative integer")
        return cls(name=name, dtype=dtype, shape=tuple(shape_raw), offset=offset)


@dataclass(frozen=True)
class TrackingLayout:
    """The complete ic_tracking_v1 byte-level decoding contract. Only used
    to parse the wire ``layout`` object into ``TrackingStream.payload_size``/
    ``fields`` -- ``TrackingStream.to_json()`` builds the wire ``layout``
    dict directly, so this type has no ``to_json()`` of its own."""

    payload_size: int
    fields: tuple[FieldDescriptor, ...]

    @classmethod
    def from_json(cls, data: Any) -> TrackingLayout:
        _require_keys(data, {"payload_size", "fields"}, "layout")
        payload_size = data.get("payload_size")
        if type(payload_size) is not int or payload_size <= 0:
            raise ProtocolError("layout.payload_size must be a positive integer")
        fields_raw = data.get("fields")
        if not isinstance(fields_raw, list):
            raise ProtocolError("layout.fields must be a list")
        fields = tuple(FieldDescriptor.from_json(f) for f in fields_raw)
        return cls(payload_size=payload_size, fields=fields)


def ic_tracking_v1_layout() -> TrackingLayout:
    return TrackingLayout(
        payload_size=IC_TRACKING_V1_PAYLOAD_SIZE,
        fields=tuple(
            FieldDescriptor(name=f.name, dtype=f.wire_dtype, shape=f.shape, offset=f.offset)
            for f in IC_TRACKING_V1_FIELDS
        ),
    )


@dataclass(frozen=True)
class TrackingStream:
    """The stream_id=0 descriptor of SessionInit's ``streams`` array,
    re-exported as ``FrameDescription`` from ``capture_server.client``: applications
    decode ``CaptureFrame.payload`` themselves using ``payload_size``/
    ``fields`` here, so this Python type carries the same byte-level
    information as the wire ``layout`` object it serializes to/from."""

    stream_id: int
    kind: StreamKind
    name: str
    schema: TrackingSchema
    sources: tuple[SourceType, ...]
    rate_hz: float
    pose_representation: PoseRepresentation
    quaternion_order: QuaternionOrder
    position_unit: PositionUnit
    axes: Axes
    reference_space: str
    hand_joint_order: HandJointOrder
    payload_size: int
    fields: tuple[FieldDescriptor, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "stream_id": self.stream_id,
            "kind": int(self.kind),
            "name": self.name,
            "schema": int(self.schema),
            "sources": [int(s) for s in self.sources],
            "rate_hz": self.rate_hz,
            "pose_representation": int(self.pose_representation),
            "quaternion_order": int(self.quaternion_order),
            "position_unit": int(self.position_unit),
            "axes": int(self.axes),
            "reference_space": self.reference_space,
            "hand_joint_order": int(self.hand_joint_order),
            "layout": {
                "payload_size": self.payload_size,
                "fields": [f.to_json() for f in self.fields],
            },
        }

    @classmethod
    def from_json(cls, data: Any) -> TrackingStream:
        _require_keys(
            data,
            {
                "stream_id",
                "kind",
                "name",
                "schema",
                "sources",
                "rate_hz",
                "pose_representation",
                "quaternion_order",
                "position_unit",
                "axes",
                "reference_space",
                "hand_joint_order",
                "layout",
            },
            "a tracking stream descriptor",
        )
        stream_id = data.get("stream_id")
        if stream_id != 0:
            raise ProtocolError("tracking stream descriptor stream_id must be 0")
        kind = _require_int_enum(data.get("kind"), StreamKind, "stream.kind")
        name = data.get("name")
        if not isinstance(name, str) or not name:
            raise ProtocolError("stream.name must be a nonempty string")
        schema = _require_int_enum(data.get("schema"), TrackingSchema, "stream.schema")
        sources_raw = data.get("sources")
        if not isinstance(sources_raw, list):
            raise ProtocolError("stream.sources must be a list")
        sources = tuple(_require_int_enum(s, SourceType, "stream.sources[]") for s in sources_raw)
        _require_unique_sources(sources, "stream.sources")
        rate_hz = _require_rate_hz(data.get("rate_hz"), "stream.rate_hz")
        reference_space = data.get("reference_space")
        if not isinstance(reference_space, str) or not reference_space:
            raise ProtocolError("stream.reference_space must be a nonempty string")
        layout = TrackingLayout.from_json(data.get("layout"))
        return cls(
            stream_id=stream_id,
            kind=kind,
            name=name,
            schema=schema,
            sources=sources,
            rate_hz=rate_hz,
            pose_representation=_require_int_enum(
                data.get("pose_representation"), PoseRepresentation, "stream.pose_representation"
            ),
            quaternion_order=_require_int_enum(
                data.get("quaternion_order"), QuaternionOrder, "stream.quaternion_order"
            ),
            position_unit=_require_int_enum(data.get("position_unit"), PositionUnit, "stream.position_unit"),
            axes=_require_int_enum(data.get("axes"), Axes, "stream.axes"),
            reference_space=reference_space,
            hand_joint_order=_require_int_enum(
                data.get("hand_joint_order"), HandJointOrder, "stream.hand_joint_order"
            ),
            payload_size=layout.payload_size,
            fields=layout.fields,
        )


def tracking_stream_descriptor(
    sources: tuple[SourceType, ...],
    rate_hz: float,
    *,
    reference_space: str = "session_floor",
) -> TrackingStream:
    """The stream_id=0 entry of SessionInit's ``streams`` array."""
    layout = ic_tracking_v1_layout()
    return TrackingStream(
        stream_id=0,
        kind=StreamKind.TRACKING,
        name="tracking",
        schema=TrackingSchema.IC_TRACKING_V1,
        sources=sources,
        rate_hz=rate_hz,
        pose_representation=PoseRepresentation.POSITION_QUATERNION,
        quaternion_order=QuaternionOrder.XYZW,
        position_unit=PositionUnit.METERS,
        axes=Axes.RIGHT_HANDED_Y_UP_MINUS_Z_FORWARD,
        reference_space=reference_space,
        hand_joint_order=HandJointOrder.OPENXR_26,
        payload_size=layout.payload_size,
        fields=layout.fields,
    )


# ---------------------------------------------------------------------------
# Camera stream descriptor (stream IDs 1-3).
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ImageOrientation:
    rotation_degrees: int = 0
    mirrored: bool = False

    def to_json(self) -> dict[str, Any]:
        return {"rotation_degrees": self.rotation_degrees, "mirrored": self.mirrored}

    @classmethod
    def from_json(cls, data: Any) -> ImageOrientation:
        _require_keys(data, {"rotation_degrees", "mirrored"}, "orientation")
        rotation_degrees = data.get("rotation_degrees")
        if rotation_degrees != 0:
            raise ProtocolError("orientation.rotation_degrees must be 0")
        mirrored = _require_strict_bool(data.get("mirrored"), "orientation.mirrored")
        if mirrored:
            raise ProtocolError("orientation.mirrored must be false")
        return cls(rotation_degrees=rotation_degrees, mirrored=mirrored)


@dataclass(frozen=True)
class CameraStreamConfig:
    """The server-resolved settings for one accepted camera request,
    returned in SessionInit and never negotiated through Begin."""

    stream_id: int
    name: str
    type: CameraType
    required: bool
    width: int
    height: int
    fps: float
    jpeg_quality: int
    intrinsics: tuple[tuple[float, float, float], ...] | None = None
    rotation_degrees: int = 0
    mirrored: bool = False


@dataclass(frozen=True)
class CameraStream:
    """One camera descriptor (stream_id 1-3) of SessionInit's ``streams``
    array."""

    stream_id: int
    kind: StreamKind
    name: str
    type: CameraType
    required: bool
    width: int
    height: int
    fps: float
    codec: ImageCodec
    jpeg_quality: int
    orientation: ImageOrientation
    intrinsics: tuple[tuple[float, float, float], ...] | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "stream_id": self.stream_id,
            "kind": int(self.kind),
            "name": self.name,
            "type": int(self.type),
            "required": self.required,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "codec": int(self.codec),
            "jpeg_quality": self.jpeg_quality,
            "orientation": self.orientation.to_json(),
            "intrinsics": _intrinsics_to_json(self.intrinsics),
        }

    @classmethod
    def from_json(cls, data: Any) -> CameraStream:
        _require_keys(
            data,
            {
                "stream_id",
                "kind",
                "name",
                "type",
                "required",
                "width",
                "height",
                "fps",
                "codec",
                "jpeg_quality",
                "orientation",
                "intrinsics",
            },
            "a camera stream descriptor",
        )
        stream_id = data.get("stream_id")
        if type(stream_id) is not int or not (1 <= stream_id <= 3):
            raise ProtocolError("camera stream descriptor stream_id must be an integer 1-3")
        name = data.get("name")
        if not isinstance(name, str) or not name:
            raise ProtocolError("camera stream.name must be a nonempty string")
        width, height = data.get("width"), data.get("height")
        if type(width) is not int or width <= 0:
            raise ProtocolError("camera stream.width must be a positive integer")
        if type(height) is not int or height <= 0:
            raise ProtocolError("camera stream.height must be a positive integer")
        fps = data.get("fps")
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or fps <= 0:
            raise ProtocolError("camera stream.fps must be a positive number")
        jpeg_quality = data.get("jpeg_quality")
        if type(jpeg_quality) is not int or not (1 <= jpeg_quality <= 100):
            raise ProtocolError("camera stream.jpeg_quality must be an integer 1-100")
        return cls(
            stream_id=stream_id,
            kind=_require_int_enum(data.get("kind"), StreamKind, "camera stream.kind"),
            name=name,
            type=_require_int_enum(data.get("type"), CameraType, "camera stream.type"),
            required=_require_strict_bool(data.get("required"), "camera stream.required"),
            width=width,
            height=height,
            fps=float(fps),
            codec=_require_int_enum(data.get("codec"), ImageCodec, "camera stream.codec"),
            jpeg_quality=jpeg_quality,
            orientation=ImageOrientation.from_json(data.get("orientation")),
            intrinsics=_parse_intrinsics(data.get("intrinsics"), "camera stream.intrinsics"),
        )


def camera_stream_descriptor(camera: CameraStreamConfig) -> CameraStream:
    return CameraStream(
        stream_id=camera.stream_id,
        kind=StreamKind.IMAGE,
        name=camera.name,
        type=camera.type,
        required=camera.required,
        width=camera.width,
        height=camera.height,
        fps=camera.fps,
        codec=ImageCodec.JPEG,
        jpeg_quality=camera.jpeg_quality,
        orientation=ImageOrientation(rotation_degrees=camera.rotation_degrees, mirrored=camera.mirrored),
        intrinsics=camera.intrinsics,
    )


# ---------------------------------------------------------------------------
# LiveKit stream descriptors. Separate from the tracking/camera ``streams``
# above: these are not frames CaptureServer produces. Video goes straight from
# the publisher to each consumer through a LiveKit room; the descriptor only says
# where to find it and what it contains.
# ---------------------------------------------------------------------------

_MAX_LIVEKIT_STREAMS = 8
_MAX_LIVEKIT_TEXT_LEN = 512
#: LiveKit streams take stream_ids above the JPEG cameras' 1-3 so one registry has one id space.
LIVEKIT_STREAM_ID_BASE = 16


def _require_text(value: Any, context: str) -> str:
    """A nonempty bounded string field."""
    if not isinstance(value, str) or not value or len(value) > _MAX_LIVEKIT_TEXT_LEN:
        raise ProtocolError(f"{context} must be a nonempty string of at most {_MAX_LIVEKIT_TEXT_LEN} characters")
    return value


def _optional_positive_int(value: Any, context: str) -> int | None:
    """A positive integer, or None when the value is not known."""
    if value is None:
        return None
    if type(value) is not int or value <= 0:
        raise ProtocolError(f"{context} must be a positive integer or null")
    return value


@dataclass(frozen=True)
class LiveKitCameraStream:
    """One camera offered through a LiveKit room: a ``streams`` entry that locates video instead of carrying it.

    ``width``/``height``/``fps`` are the configured values, or None when not known; a consumer learns the
    actual values from the video itself. Offering a stream does not mean frames are arriving.
    """

    stream_id: int
    name: str
    url: str
    room: str
    publisher: str
    track: str
    timestamp_basis: LiveKitTimestampBasis = LiveKitTimestampBasis.PUBLISHER_MONOTONIC_US
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    kind: StreamKind = dataclass_field(default=StreamKind.LIVEKIT_IMAGE, init=False)

    def to_json(self) -> dict[str, Any]:
        return {
            "stream_id": self.stream_id,
            "kind": int(self.kind),
            "name": self.name,
            "url": self.url,
            "room": self.room,
            "publisher": self.publisher,
            "track": self.track,
            "timestamp_basis": int(self.timestamp_basis),
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
        }

    @classmethod
    def from_json(cls, data: Any) -> LiveKitCameraStream:
        keys = {
            "stream_id", "kind", "name", "url", "room", "publisher", "track", "timestamp_basis", "width", "height",
            "fps",
        }  # fmt: skip
        _require_keys(data, keys, "a LiveKit camera stream descriptor")
        if data.get("kind") != int(StreamKind.LIVEKIT_IMAGE):
            raise ProtocolError("LiveKit camera stream.kind must be LIVEKIT_IMAGE")
        stream_id = data.get("stream_id")
        if type(stream_id) is not int or not (
            LIVEKIT_STREAM_ID_BASE <= stream_id < LIVEKIT_STREAM_ID_BASE + _MAX_LIVEKIT_STREAMS
        ):
            raise ProtocolError(
                f"LiveKit camera stream.stream_id must be an integer from {LIVEKIT_STREAM_ID_BASE} to "
                f"{LIVEKIT_STREAM_ID_BASE + _MAX_LIVEKIT_STREAMS - 1}"
            )
        url = _require_text(data.get("url"), "LiveKit camera stream.url")
        if not url.startswith(("ws://", "wss://")):
            raise ProtocolError("LiveKit camera stream.url must start with ws:// or wss://")
        fps = data.get("fps")
        # NaN and infinity pass an ordinary `<= 0` check but are not valid JSON numbers, so require a finite value.
        if fps is not None and (
            isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0
        ):
            raise ProtocolError("LiveKit camera stream.fps must be a finite positive number or null")
        return cls(
            stream_id=stream_id,
            name=_require_text(data.get("name"), "LiveKit camera stream.name"),
            url=url,
            room=_require_text(data.get("room"), "LiveKit camera stream.room"),
            publisher=_require_text(data.get("publisher"), "LiveKit camera stream.publisher"),
            track=_require_text(data.get("track"), "LiveKit camera stream.track"),
            timestamp_basis=_require_int_enum(
                data.get("timestamp_basis"), LiveKitTimestampBasis, "LiveKit camera stream.timestamp_basis"
            ),
            width=_optional_positive_int(data.get("width"), "LiveKit camera stream.width"),
            height=_optional_positive_int(data.get("height"), "LiveKit camera stream.height"),
            fps=None if fps is None else float(fps),
        )


def check_livekit_streams(streams: Any) -> None:
    """Reject a registry whose LiveKit entries are too many, ambiguous, or spread over several rooms.

    Consumers join one room as one publisher, so every entry must share the same url, room and publisher.
    Names are checked against the JPEG cameras too: one camera name must mean one stream. Stream ids are unique
    across the whole registry already (checked by the caller).
    """
    livekit = [s for s in streams if isinstance(s, LiveKitCameraStream)]
    if len(livekit) > _MAX_LIVEKIT_STREAMS:
        raise ProtocolError(f"at most {_MAX_LIVEKIT_STREAMS} LiveKit camera streams may be offered")
    if len({(s.url, s.room, s.publisher) for s in livekit}) > 1:
        raise ProtocolError("LiveKit camera streams must all use the same url, room and publisher")
    other_names = {s.name for s in streams if isinstance(s, CameraStream)}
    names = [s.name for s in livekit]
    if len(names) != len(set(names)) or other_names & set(names):
        raise ProtocolError("LiveKit camera stream names must be unique among camera streams")
    locations = [(s.publisher, s.track) for s in livekit]
    if len(locations) != len(set(locations)):
        raise ProtocolError("two LiveKit camera streams name the same publisher and track")


# ---------------------------------------------------------------------------
# Shared JSON validation helpers, used only by the wire-parsing functions
# below (parse_begin/parse_stop) -- the only two families CaptureServer
# itself receives.
# ---------------------------------------------------------------------------

_MAX_SESSION_ID_LEN = 128
_MAX_RATE_HZ = 120.0
_MAX_CAMERAS = 3


def _require_keys(data: Any, allowed: set[str], context: str) -> dict:
    if not isinstance(data, dict):
        raise ProtocolError(f"{context} must be a JSON object")
    unknown = set(data) - allowed
    if unknown:
        raise ProtocolError(f"{context} has unknown key(s): {sorted(unknown)}")
    return data


def _require_strict_bool(value: Any, context: str) -> bool:
    # bool is a subclass of int in Python; isinstance(True, int) is True,
    # so check the exact type rather than isinstance to reject an integer
    # where a boolean is required.
    if type(value) is not bool:
        raise ProtocolError(f"{context} must be a boolean, got {type(value).__name__}")
    return value


def _require_positive_rate(value: Any, context: str) -> float:
    """A positive finite frame rate; a reply carries any rate the stream descriptors accept."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < float("inf"):
        raise ProtocolError(f"{context} must be a positive finite number")
    return float(value)


def _require_rate_hz(value: Any, context: str) -> float:
    # `0 < value <= _MAX_RATE_HZ` already rejects NaN (every comparison
    # with NaN is False) and +/-inf (inf is never <= a finite bound), so
    # one range check covers "a number, finite, positive, in range" --
    # no separate math.isfinite/isnan call is needed.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProtocolError(f"{context} must be a number")
    value = float(value)
    if not (0 < value <= _MAX_RATE_HZ):
        raise ProtocolError(f"{context} must be finite, positive and at most {_MAX_RATE_HZ}")
    return value


def _require_unique_sources(sources: tuple[SourceType, ...], context: str) -> None:
    if len(sources) != len(set(sources)):
        raise ProtocolError(f"{context} has duplicate entries: {[int(s) for s in sources]}")


def _require_int_enum(value: Any, enum_cls: type[IntEnum], context: str) -> Any:
    # type(x) is int, not isinstance: a JSON boolean decodes to Python
    # bool, a subclass of int, and must not silently become a valid enum
    # member (e.g. SourceType(True) would otherwise resolve to HEAD).
    if type(value) is not int:
        raise ProtocolError(f"{context} must be an integer, got {type(value).__name__}")
    try:
        return enum_cls(value)
    except ValueError:
        raise ProtocolError(f"{context} must be one of {[m.value for m in enum_cls]}, got {value}") from None


def _require_version(data: dict) -> None:
    version = data.get("version")
    if type(version) is not int or version != PROTOCOL_VERSION:
        raise ProtocolError(f"expected version {PROTOCOL_VERSION}")


def _require_message_type(data: dict, expected: MessageType) -> None:
    actual = data.get("type")
    if type(actual) is not int or actual != int(expected):
        raise ProtocolError(f"expected type {int(expected)} ({expected.name}), got {actual!r}")


def _require_session_id(data: dict) -> str:
    session_id = data.get("session_id")
    if not isinstance(session_id, str) or not session_id or len(session_id) > _MAX_SESSION_ID_LEN:
        raise ProtocolError(f"session_id must be a nonempty string of at most {_MAX_SESSION_ID_LEN} characters")
    return session_id


# A bare filename: no separators, no leading dot, bounded length.
_MCAL_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\.mcal")
_MAX_TOKEN_LEN = 128


def is_mcal_name(value: object) -> bool:
    """True for a name the protocol can carry: ASCII letters, digits, ``_``, ``.`` and ``-``, starting with a
    letter or digit, lower-case ``.mcal`` extension, at most 133 characters."""
    return type(value) is str and _MCAL_NAME_RE.fullmatch(value) is not None


def _require_mcal_name(value: Any, context: str) -> str | None:
    """An optional ``.mcal`` basename, or ``ProtocolError`` when present but not one."""
    if value is None:
        return None
    if not is_mcal_name(value):
        raise ProtocolError(f"{context} must be an .mcal basename or null")
    return value


def _require_token(value: Any, context: str) -> str:
    """A nonempty, bounded string identifier."""
    if not isinstance(value, str) or not value or len(value) > _MAX_TOKEN_LEN:
        raise ProtocolError(f"{context} must be a nonempty string of at most {_MAX_TOKEN_LEN} characters")
    return value


def _require_seconds(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not (0 <= value < float("inf")):
        raise ProtocolError(f"{context} must be a finite nonnegative number")
    return float(value)


def require_envelope(data: dict, expected_type: MessageType) -> str:
    """Envelope-level validation shared by every message kind that needs
    it: message type, protocol version, and the canonical session_id rule
    (nonempty string, bounded length) -- the exact split between a
    malformed envelope (closes 1002) and a merely unsupported
    configuration (RequestRejected). Returns the validated
    session_id. Used both by ``parse_begin``/``parse_stop`` (which go on
    to validate message-specific content) and directly by
    ``CaptureServer``'s own pre-dispatch envelope check, so there is
    exactly one definition of a valid envelope, never two independently
    maintained ones that can quietly drift apart."""
    _require_message_type(data, expected_type)
    _require_version(data)
    return _require_session_id(data)


# ---------------------------------------------------------------------------
# Request models. Each raises ValueError from __post_init__ for a local
# construction mistake.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HeadsetConfig:
    device_index: int = dataclass_field(default=0, kw_only=True)

    def __post_init__(self) -> None:
        # type(x) is int, not isinstance: a caller-supplied bool must not
        # silently pass as 0/1 (False != 0 is False, so a plain != check
        # would wrongly accept False).
        if type(self.device_index) is not int or self.device_index != 0:
            raise ValueError("HeadsetConfig.device_index must be 0 (the only supported headset index)")


@dataclass(frozen=True)
class TrackingConfig:
    sources: tuple[SourceType, ...]
    rate_hz: float = dataclass_field(default=60.0, kw_only=True)
    headset: HeadsetConfig = dataclass_field(default_factory=HeadsetConfig, kw_only=True)

    def __post_init__(self) -> None:
        if not all(type(s) is SourceType for s in self.sources):
            raise ValueError(
                "TrackingConfig.sources must contain only SourceType members, got "
                f"{[type(s).__name__ for s in self.sources]}"
            )
        if len(self.sources) != len(set(self.sources)):
            raise ValueError(f"TrackingConfig.sources has duplicate entries: {[int(s) for s in self.sources]}")
        if isinstance(self.rate_hz, bool) or not isinstance(self.rate_hz, (int, float)):
            raise ValueError("TrackingConfig.rate_hz must be a number")
        if not (0 < self.rate_hz <= _MAX_RATE_HZ):
            raise ValueError(f"TrackingConfig.rate_hz must be in (0, {_MAX_RATE_HZ}]")


@dataclass(frozen=True)
class PluginRequest:
    plugin: PluginType
    enabled: bool = dataclass_field(default=True, kw_only=True)
    required: bool = dataclass_field(default=False, kw_only=True)
    datasets: tuple[ManusDataset, ...] = dataclass_field(default=(ManusDataset.HUMAN,), kw_only=True)
    # MCAL basenames in the server's managed directory for the Manus plugin; resolved by the server, never paths.
    left_calibration: str | None = dataclass_field(default=None, kw_only=True)
    right_calibration: str | None = dataclass_field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if type(self.plugin) is not PluginType:
            raise ValueError(f"PluginRequest.plugin must be a PluginType, got {self.plugin!r}")
        for name in (self.left_calibration, self.right_calibration):
            if name is not None and not is_mcal_name(name):
                raise ValueError(f"PluginRequest calibration must be an .mcal basename, got {name!r}")
        if self.left_calibration is not None and self.left_calibration == self.right_calibration:
            raise ValueError("left_calibration and right_calibration must name different files")
        if type(self.enabled) is not bool:
            raise ValueError("PluginRequest.enabled must be a boolean")
        if type(self.required) is not bool:
            raise ValueError("PluginRequest.required must be a boolean")
        if not self.datasets:
            raise ValueError("PluginRequest.datasets must be nonempty")
        if not all(type(d) is ManusDataset for d in self.datasets):
            raise ValueError(
                "PluginRequest.datasets must contain only ManusDataset members, got "
                f"{[type(d).__name__ for d in self.datasets]}"
            )
        if len(self.datasets) != len(set(self.datasets)):
            raise ValueError(f"PluginRequest.datasets has duplicate entries: {[int(d) for d in self.datasets]}")


@dataclass(frozen=True)
class CameraRequest:
    name: str
    type: CameraType

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("CameraRequest.name must be a nonempty string")
        if type(self.type) is not CameraType:
            raise ValueError(f"CameraRequest.type must be a CameraType, got {self.type!r}")


@dataclass(frozen=True)
class BeginRequest:
    tracking: TrackingConfig
    plugins: tuple[PluginRequest, ...] = dataclass_field(default=(), kw_only=True)
    cameras: tuple[CameraRequest, ...] = dataclass_field(default=(), kw_only=True)
    session_id: str | None = dataclass_field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.session_id is not None and (not self.session_id or len(self.session_id) > _MAX_SESSION_ID_LEN):
            raise ValueError(
                "BeginRequest.session_id must be None or a nonempty string of at most "
                f"{_MAX_SESSION_ID_LEN} characters"
            )
        kinds = [p.plugin for p in self.plugins]
        if len(kinds) != len(set(kinds)):
            raise ValueError(f"BeginRequest.plugins has duplicate plugin kind(s): {[int(k) for k in kinds]}")
        if len(self.cameras) > _MAX_CAMERAS:
            raise ValueError(f"BeginRequest.cameras supports at most {_MAX_CAMERAS} entries")
        names = [c.name for c in self.cameras]
        if len(names) != len(set(names)):
            raise ValueError(f"BeginRequest.cameras has duplicate name(s): {names}")


class CameraSelection(TypedDict):
    """A station-configured logical camera selection. Contains only name
    and type."""

    name: str
    type: CameraType


def _camera_selection_to_json(selection: CameraSelection) -> dict[str, Any]:
    return {"name": selection["name"], "type": int(selection["type"])}


def _parse_camera_selection(data: Any) -> CameraSelection:
    _require_keys(data, {"name", "type"}, "a camera selection")
    name = data.get("name")
    if not isinstance(name, str) or not name:
        raise ProtocolError("camera selection name must be a nonempty string")
    camera_type = _require_int_enum(data.get("type"), CameraType, "camera selection type")
    # CameraSelection is a TypedDict, a plain dict at runtime; wrap it so a
    # received CaptureConfiguration snapshot can't be mutated in place by a
    # caller holding onto it, matching the documented immutable-snapshot
    # contract. CameraSelection({...}) still accepts a plain dict (`start`'s
    # own input shape), since MappingProxyType only wraps the return value.
    return MappingProxyType(CameraSelection(name=name, type=camera_type))  # type: ignore[return-value]


@dataclass(frozen=True)
class HeadsetConfiguration:
    """The resolved headset selection echoed back in
    ``CaptureConfiguration.tracking.headset``."""

    device_index: int = 0

    def to_json(self) -> dict[str, Any]:
        return {"device_index": self.device_index}

    @classmethod
    def from_json(cls, data: Any) -> HeadsetConfiguration:
        _require_keys(data, {"device_index"}, "headset configuration")
        device_index = data.get("device_index")
        if type(device_index) is not int or device_index != 0:
            raise ProtocolError("headset configuration device_index must be integer 0")
        return cls(device_index=device_index)


@dataclass(frozen=True)
class TrackingConfiguration:
    """The resolved tracking selection echoed back in
    ``CaptureConfiguration.tracking``."""

    sources: tuple[SourceType, ...]
    rate_hz: float
    headset: HeadsetConfiguration

    def to_json(self) -> dict[str, Any]:
        return {
            "sources": [int(s) for s in self.sources],
            "rate_hz": self.rate_hz,
            "headset": self.headset.to_json(),
        }

    @classmethod
    def from_json(cls, data: Any) -> TrackingConfiguration:
        _require_keys(data, {"sources", "rate_hz", "headset"}, "tracking configuration")
        sources_raw = data.get("sources")
        if not isinstance(sources_raw, list):
            raise ProtocolError("tracking configuration sources must be a list")
        sources = tuple(_require_int_enum(s, SourceType, "tracking configuration sources[]") for s in sources_raw)
        _require_unique_sources(sources, "tracking configuration sources")
        rate_hz = _require_rate_hz(data.get("rate_hz"), "tracking configuration rate_hz")
        return cls(
            sources=sources,
            rate_hz=rate_hz,
            headset=HeadsetConfiguration.from_json(data.get("headset")),
        )


@dataclass(frozen=True)
class PluginConfiguration:
    """The resolved plugin selection echoed back in
    ``CaptureConfiguration.plugins``."""

    plugin: PluginType
    enabled: bool
    required: bool
    datasets: tuple[ManusDataset, ...]
    left_calibration: str | None = None
    right_calibration: str | None = None

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "plugin": int(self.plugin),
            "enabled": self.enabled,
            "required": self.required,
            "datasets": [int(d) for d in self.datasets],
        }
        # Omitted, not null, so a selection without files keeps its exact earlier wire form.
        if self.left_calibration is not None:
            data["left_calibration"] = self.left_calibration
        if self.right_calibration is not None:
            data["right_calibration"] = self.right_calibration
        return data

    @classmethod
    def from_json(cls, data: Any) -> PluginConfiguration:
        _require_keys(
            data,
            {"plugin", "enabled", "required", "datasets", "left_calibration", "right_calibration"},
            "plugin configuration",
        )
        datasets_raw = data.get("datasets")
        if not isinstance(datasets_raw, list) or not datasets_raw:
            raise ProtocolError("plugin configuration datasets must be a nonempty list")
        return cls(
            plugin=_require_int_enum(data.get("plugin"), PluginType, "plugin configuration plugin"),
            enabled=_require_strict_bool(data.get("enabled"), "plugin configuration enabled"),
            required=_require_strict_bool(data.get("required"), "plugin configuration required"),
            datasets=tuple(
                _require_int_enum(d, ManusDataset, "plugin configuration datasets[]") for d in datasets_raw
            ),
            left_calibration=_require_mcal_name(data.get("left_calibration"), "plugin configuration left"),
            right_calibration=_require_mcal_name(data.get("right_calibration"), "plugin configuration right"),
        )


@dataclass(frozen=True)
class CaptureConfiguration:
    """``SessionInit.effective_config``: the accepted Begin selections with
    all defaults resolved."""

    tracking: TrackingConfiguration
    plugins: tuple[PluginConfiguration, ...]
    cameras: tuple[CameraSelection, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "tracking": self.tracking.to_json(),
            "plugins": [p.to_json() for p in self.plugins],
            "cameras": [_camera_selection_to_json(c) for c in self.cameras],
        }

    @classmethod
    def from_json(cls, data: Any) -> CaptureConfiguration:
        _require_keys(data, {"tracking", "plugins", "cameras"}, "effective_config")
        plugins_raw = data.get("plugins")
        cameras_raw = data.get("cameras")
        if not isinstance(plugins_raw, list):
            raise ProtocolError("effective_config.plugins must be a list")
        if not isinstance(cameras_raw, list):
            raise ProtocolError("effective_config.cameras must be a list")
        return cls(
            tracking=TrackingConfiguration.from_json(data.get("tracking")),
            plugins=tuple(PluginConfiguration.from_json(p) for p in plugins_raw),
            cameras=tuple(_parse_camera_selection(c) for c in cameras_raw),
        )


def effective_config(begin: BeginRequest) -> CaptureConfiguration:
    """The ``effective_config`` object SessionInit echoes back: the resolved
    Begin configuration, including defaults."""
    return CaptureConfiguration(
        tracking=TrackingConfiguration(
            sources=begin.tracking.sources,
            rate_hz=begin.tracking.rate_hz,
            headset=HeadsetConfiguration(device_index=begin.tracking.headset.device_index),
        ),
        plugins=tuple(
            PluginConfiguration(
                plugin=p.plugin,
                enabled=p.enabled,
                required=p.required,
                datasets=p.datasets,
                left_calibration=p.left_calibration,
                right_calibration=p.right_calibration,
            )
            for p in begin.plugins
        ),
        cameras=tuple(CameraSelection(name=c.name, type=c.type) for c in begin.cameras),
    )


@dataclass(frozen=True)
class CaptureClock:
    """Explains how to interpret binary-header timestamps."""

    domain: ClockDomain
    unit: TimeUnit
    sample_time_semantics: SampleTimeSemantics

    def to_json(self) -> dict[str, Any]:
        return {
            "domain": int(self.domain),
            "unit": int(self.unit),
            "sample_time_semantics": int(self.sample_time_semantics),
        }

    @classmethod
    def from_json(cls, data: Any) -> CaptureClock:
        _require_keys(data, {"domain", "unit", "sample_time_semantics"}, "clock")
        return cls(
            domain=_require_int_enum(data.get("domain"), ClockDomain, "clock.domain"),
            unit=_require_int_enum(data.get("unit"), TimeUnit, "clock.unit"),
            sample_time_semantics=_require_int_enum(
                data.get("sample_time_semantics"), SampleTimeSemantics, "clock.sample_time_semantics"
            ),
        )


def _capture_clock() -> CaptureClock:
    return CaptureClock(
        domain=ClockDomain.CAPTURE_HOST_MONOTONIC,
        unit=TimeUnit.NANOSECONDS,
        sample_time_semantics=SampleTimeSemantics.HOST_POLL,
    )


# ---------------------------------------------------------------------------
# Begin/Stop wire parsing (client -> server; the only two families
# CaptureServer itself receives).
# ---------------------------------------------------------------------------


def parse_begin(data: dict) -> BeginRequest:
    _require_keys(data, {"type", "version", "session_id", "tracking", "plugins", "cameras"}, "Begin")
    session_id = require_envelope(data, MessageType.BEGIN)

    tracking = _parse_tracking_request(data.get("tracking"))
    plugins = _parse_plugin_requests(data.get("plugins", []))
    cameras = _parse_camera_requests(data.get("cameras", []))

    return BeginRequest(session_id=session_id, tracking=tracking, plugins=plugins, cameras=cameras)


def _parse_tracking_request(data: Any) -> TrackingConfig:
    _require_keys(data, {"sources", "rate_hz", "headset"}, "Begin.tracking")

    sources_raw = data.get("sources")
    if not isinstance(sources_raw, list):
        raise ProtocolError("tracking.sources must be a list")
    sources = tuple(_require_int_enum(s, SourceType, "tracking.sources[]") for s in sources_raw)
    if len(sources) != len(set(sources)):
        raise ProtocolError(f"tracking.sources has duplicate entries: {[int(s) for s in sources]}")

    rate_hz = data.get("rate_hz", 60)
    if type(rate_hz) is bool or not isinstance(rate_hz, (int, float)):
        raise ProtocolError("tracking.rate_hz must be a number")
    rate_hz = float(rate_hz)
    if not (0 < rate_hz <= _MAX_RATE_HZ):
        raise ProtocolError(f"tracking.rate_hz must be in (0, {_MAX_RATE_HZ}]")

    headset_raw = data.get("headset")
    if headset_raw is None:
        headset = HeadsetConfig()
    else:
        _require_keys(headset_raw, {"device_index"}, "tracking.headset")
        device_index = headset_raw.get("device_index", 0)
        if type(device_index) is not int or device_index != 0:
            raise ProtocolError("tracking.headset.device_index must be integer 0")
        headset = HeadsetConfig(device_index=device_index)

    return TrackingConfig(sources=sources, rate_hz=rate_hz, headset=headset)


def _parse_plugin_requests(data: Any) -> tuple[PluginRequest, ...]:
    if not isinstance(data, list):
        raise ProtocolError("plugins must be a list")
    requests = tuple(_parse_plugin_request(p) for p in data)
    kinds = [r.plugin for r in requests]
    if len(kinds) != len(set(kinds)):
        raise ProtocolError(f"plugins has duplicate plugin kind(s): {[int(k) for k in kinds]}")
    return requests


def _parse_plugin_request(data: Any) -> PluginRequest:
    _require_keys(
        data,
        {"plugin", "enabled", "required", "datasets", "left_calibration", "right_calibration"},
        "a plugin request",
    )
    plugin = _require_int_enum(data.get("plugin"), PluginType, "plugin.plugin")
    enabled = _require_strict_bool(data.get("enabled", True), "plugin.enabled")
    required = _require_strict_bool(data.get("required", False), "plugin.required")

    datasets_raw = data.get("datasets", [int(ManusDataset.HUMAN)])
    if not isinstance(datasets_raw, list) or not datasets_raw:
        raise ProtocolError("plugin.datasets must be a nonempty list")
    datasets = tuple(_require_int_enum(d, ManusDataset, "plugin.datasets[]") for d in datasets_raw)
    if len(datasets) != len(set(datasets)):
        raise ProtocolError(f"plugin.datasets has duplicate entries: {[int(d) for d in datasets]}")

    left = _require_mcal_name(data.get("left_calibration"), "plugin.left_calibration")
    right = _require_mcal_name(data.get("right_calibration"), "plugin.right_calibration")
    if left is not None and left == right:
        raise ProtocolError("plugin.left_calibration and plugin.right_calibration must name different files")
    return PluginRequest(
        plugin=plugin,
        enabled=enabled,
        required=required,
        datasets=datasets,
        left_calibration=left,
        right_calibration=right,
    )


def _parse_camera_requests(data: Any) -> tuple[CameraRequest, ...]:
    if not isinstance(data, list):
        raise ProtocolError("cameras must be a list")
    if len(data) > _MAX_CAMERAS:
        raise ProtocolError(f"at most {_MAX_CAMERAS} camera requests are supported")
    cameras = tuple(_parse_camera_request(c) for c in data)
    names = [c.name for c in cameras]
    if len(names) != len(set(names)):
        raise ProtocolError(f"duplicate camera name(s) in cameras: {names}")
    return cameras


def _parse_camera_request(data: Any) -> CameraRequest:
    _require_keys(data, {"name", "type"}, "a camera request")
    name = data.get("name")
    if not isinstance(name, str) or not name:
        raise ProtocolError("camera.name must be a nonempty string")
    camera_type = _require_int_enum(data.get("type"), CameraType, "camera.type")
    return CameraRequest(name=name, type=camera_type)


@dataclass(frozen=True)
class StopRequest:
    session_id: str


def parse_stop(data: dict) -> StopRequest:
    _require_keys(data, {"type", "version", "session_id"}, "Stop")
    session_id = require_envelope(data, MessageType.STOP)
    return StopRequest(session_id=session_id)


# ---------------------------------------------------------------------------
# Status value objects. SessionStarting/SessionBegun/SessionStatus/
# SessionStopped all reuse this one schema.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProviderStatus:
    id: str
    type: ProviderType
    plugin: PluginType | None
    name: str
    status: ProviderState
    reason: StatusReason
    error: str
    pid: int | None = None
    exit_code: int | None = None
    term_signal: int | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": int(self.type),
            "plugin": int(self.plugin) if self.plugin is not None else None,
            "name": self.name,
            "status": int(self.status),
            "reason": int(self.reason),
            "error": self.error,
            "pid": self.pid,
            "exit_code": self.exit_code,
            "term_signal": self.term_signal,
        }

    @classmethod
    def from_json(cls, data: Any) -> ProviderStatus:
        _require_keys(
            data,
            {"id", "type", "plugin", "name", "status", "reason", "error", "pid", "exit_code", "term_signal"},
            "a provider status record",
        )
        provider_id = data.get("id")
        if not isinstance(provider_id, str) or not provider_id:
            raise ProtocolError("provider.id must be a nonempty string")
        plugin_raw = data.get("plugin")
        plugin = None if plugin_raw is None else _require_int_enum(plugin_raw, PluginType, "provider.plugin")
        name = data.get("name")
        if not isinstance(name, str):
            raise ProtocolError("provider.name must be a string")
        error = data.get("error")
        if not isinstance(error, str):
            raise ProtocolError("provider.error must be a string")
        return cls(
            id=provider_id,
            type=_require_int_enum(data.get("type"), ProviderType, "provider.type"),
            plugin=plugin,
            name=name,
            status=_require_int_enum(data.get("status"), ProviderState, "provider.status"),
            reason=_require_int_enum(data.get("reason"), StatusReason, "provider.reason"),
            error=error,
            pid=data.get("pid"),
            exit_code=data.get("exit_code"),
            term_signal=data.get("term_signal"),
        )


@dataclass(frozen=True)
class DeviceStatus:
    id: str
    path: str
    type: str
    description: str
    provider_id: str
    status: DeviceState
    reason: StatusReason
    error: str

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "path": self.path,
            "type": self.type,
            "description": self.description,
            "provider_id": self.provider_id,
            "status": int(self.status),
            "reason": int(self.reason),
            "error": self.error,
        }

    @classmethod
    def from_json(cls, data: Any) -> DeviceStatus:
        _require_keys(
            data,
            {"id", "path", "type", "description", "provider_id", "status", "reason", "error"},
            "a device status record",
        )
        device_id = data.get("id")
        if not isinstance(device_id, str) or not device_id:
            raise ProtocolError("device.id must be a nonempty string")
        for key in ("path", "type", "description", "provider_id", "error"):
            if not isinstance(data.get(key), str):
                raise ProtocolError(f"device.{key} must be a string")
        return cls(
            id=device_id,
            path=data["path"],
            type=data["type"],
            description=data["description"],
            provider_id=data["provider_id"],
            status=_require_int_enum(data.get("status"), DeviceState, "device.status"),
            reason=_require_int_enum(data.get("reason"), StatusReason, "device.reason"),
            error=data["error"],
        )


@dataclass(frozen=True)
class CameraStatus:
    name: str
    stream_id: int
    status: DeviceState
    reason: StatusReason
    error: str
    intrinsics: tuple[tuple[float, float, float], ...] | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "stream_id": self.stream_id,
            "status": int(self.status),
            "reason": int(self.reason),
            "error": self.error,
            "intrinsics": ([list(row) for row in self.intrinsics] if self.intrinsics is not None else None),
        }

    @classmethod
    def from_json(cls, data: Any) -> CameraStatus:
        _require_keys(
            data,
            {"name", "stream_id", "status", "reason", "error", "intrinsics"},
            "a camera status record",
        )
        name = data.get("name")
        if not isinstance(name, str) or not name:
            raise ProtocolError("camera status name must be a nonempty string")
        stream_id = data.get("stream_id")
        if type(stream_id) is not int or not (1 <= stream_id <= 3):
            raise ProtocolError("camera status stream_id must be an integer 1-3")
        error = data.get("error")
        if not isinstance(error, str):
            raise ProtocolError("camera status error must be a string")
        return cls(
            name=name,
            stream_id=stream_id,
            status=_require_int_enum(data.get("status"), DeviceState, "camera status.status"),
            reason=_require_int_enum(data.get("reason"), StatusReason, "camera status.reason"),
            error=error,
            intrinsics=_parse_intrinsics(data.get("intrinsics"), "camera status.intrinsics"),
        )


class NetworkCheckState(IntEnum):
    """Where the server's camera delivery check is. STALE is a pass that has aged out and so no longer counts."""

    NOT_TESTED = 0
    CHECKING = 1
    READY = 2
    UNSUITABLE = 3
    STALE = 4


def _require_optional_number(value: Any, context: str, *, integer: bool = False) -> float | int | None:
    """None, or a finite nonnegative number (an integer when ``integer``): a measurement that may be unknown.

    Unknown is None, never zero: zero means the thing was measured and none was seen.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)):
        raise ProtocolError(f"{context} must be {'an integer' if integer else 'a number'} or null")
    if not 0 <= value < float("inf"):
        raise ProtocolError(f"{context} must be finite and nonnegative")
    return value if integer else float(value)


def _require_optional_signed(value: Any, context: str) -> float | None:
    """None, or a finite number that may be negative: an age can be (a frame stamped slightly ahead of arrival),
    and a stream that recovers has negative growth."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not -float("inf") < value < float("inf"):
        raise ProtocolError(f"{context} must be a finite number or null")
    return float(value)


def _require_optional_text(value: Any, context: str) -> str | None:
    if value is not None and (not isinstance(value, str) or not value):
        raise ProtocolError(f"{context} must be a nonempty string or null")
    return value


def _require_text_tuple(value: Any, context: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ProtocolError(f"{context} must be a list of strings")
    return tuple(value)


@dataclass(frozen=True)
class NetworkCheckCamera:
    """What the delivery check measured for one camera; every measurement is None when it could not be made."""

    stream_id: int
    name: str
    #: None while the camera has not been judged (checking, or no result yet).
    passed: bool | None
    expected_fps: float
    usable_frames: int | None = None
    delivered_fps: float | None = None
    missing_frames: int | None = None
    max_capture_gap_ms: float | None = None
    max_arrival_gap_ms: float | None = None
    start_silence_ms: float | None = None
    end_silence_ms: float | None = None
    age_median_ms: float | None = None
    age_max_ms: float | None = None
    age_growth_ms: float | None = None
    reasons: tuple[str, ...] = ()
    #: The LiveKit track the camera was measured on; a consumer that finds another has a republished camera.
    track_id: str | None = None

    _NUMERIC = (
        "usable_frames",
        "delivered_fps",
        "missing_frames",
        "max_capture_gap_ms",
        "max_arrival_gap_ms",
        "start_silence_ms",
        "end_silence_ms",
        "age_median_ms",
        "age_max_ms",
        "age_growth_ms",
    )

    _SIGNED = ("age_median_ms", "age_max_ms", "age_growth_ms")

    def to_json(self) -> dict[str, Any]:
        """The camera result as a wire object."""
        data: dict[str, Any] = {
            "stream_id": self.stream_id,
            "name": self.name,
            "passed": self.passed,
            "expected_fps": self.expected_fps,
            "reasons": list(self.reasons),
            "track_id": self.track_id,
        }
        data.update({key: getattr(self, key) for key in self._NUMERIC})
        return data

    @classmethod
    def from_json(cls, data: Any) -> NetworkCheckCamera:
        """Strict parse of one camera result."""
        _require_keys(
            data,
            {"stream_id", "name", "passed", "expected_fps", "reasons", "track_id", *cls._NUMERIC},
            "a network check camera",
        )
        stream_id, name, passed = data.get("stream_id"), data.get("name"), data.get("passed")
        if type(stream_id) is not int or stream_id < 0:
            raise ProtocolError("network check camera.stream_id must be a nonnegative integer")
        if not isinstance(name, str) or not name:
            raise ProtocolError("network check camera.name must be a nonempty string")
        if passed is not None and not isinstance(passed, bool):
            raise ProtocolError("network check camera.passed must be a boolean or null")
        measured = {
            key: (
                _require_optional_signed(data.get(key), f"network check camera.{key}")
                if key in cls._SIGNED
                else _require_optional_number(
                    data.get(key),
                    f"network check camera.{key}",
                    integer=key in ("usable_frames", "missing_frames"),
                )
            )
            for key in cls._NUMERIC
        }
        return cls(
            stream_id=stream_id,
            name=name,
            passed=passed,
            expected_fps=_require_positive_rate(data.get("expected_fps"), "network check camera.expected_fps"),
            reasons=_require_text_tuple(data.get("reasons"), "network check camera.reasons"),
            track_id=_require_optional_text(data.get("track_id"), "network check camera.track_id"),
            **measured,
        )


@dataclass(frozen=True)
class NetworkCheckStatus:
    """The server's own verdict on whether its cameras' frames reach it well enough to record.

    Network and media delivery only: recorder CPU, disk and the take's own validity checks are separate facts.
    ``generation`` names the camera identities, geometry and rates that were tested; a consumer that now sees a
    different generation must not rely on a READY result.
    """

    state: NetworkCheckState
    #: The capture session this verdict was reached in; a consumer must not apply it to another.
    session_id: str | None
    generation: str
    #: The media endpoint the result describes, and the hops it did and did not exercise.
    endpoint: str
    legs_tested: tuple[str, ...]
    legs_not_tested: tuple[str, ...]
    window_s: float
    valid_for_s: float
    #: "starting" while the room is joined and clocks settle, "measuring" during the window; None otherwise.
    phase: str | None = None
    #: Whole seconds of the current phase that have elapsed; None when no check is running.
    progress_s: int | None = None
    #: Wall-clock time the result was reached, for display only; freshness is judged by the server (STALE).
    completed_at_unix_ns: int | None = None
    reason: str | None = None
    cameras: tuple[NetworkCheckCamera, ...] = ()

    def to_json(self) -> dict[str, Any]:
        """The status as a wire object."""
        return {
            "state": int(self.state),
            "session_id": self.session_id,
            "generation": self.generation,
            "endpoint": self.endpoint,
            "legs_tested": list(self.legs_tested),
            "legs_not_tested": list(self.legs_not_tested),
            "window_s": self.window_s,
            "valid_for_s": self.valid_for_s,
            "phase": self.phase,
            "progress_s": self.progress_s,
            "completed_at_unix_ns": self.completed_at_unix_ns,
            "reason": self.reason,
            "cameras": [c.to_json() for c in self.cameras],
        }

    @classmethod
    def from_json(cls, data: Any) -> NetworkCheckStatus:
        """Strict parse of the network check status."""
        keys = {
            "state",
            "session_id",
            "generation",
            "endpoint",
            "legs_tested",
            "legs_not_tested",
            "window_s",
            "valid_for_s",
            "phase",
            "progress_s",
            "completed_at_unix_ns",
            "reason",
            "cameras",
        }
        _require_keys(data, keys, "the network check status")
        session_id, generation, endpoint, phase, reason = (
            data.get(k) for k in ("session_id", "generation", "endpoint", "phase", "reason")
        )
        if session_id is not None and (not isinstance(session_id, str) or not session_id):
            raise ProtocolError("network_check.session_id must be a nonempty string or null")
        if not isinstance(generation, str) or not generation:
            raise ProtocolError("network_check.generation must be a nonempty string")
        if not isinstance(endpoint, str) or not endpoint:
            raise ProtocolError("network_check.endpoint must be a nonempty string")
        if phase is not None and not isinstance(phase, str):
            raise ProtocolError("network_check.phase must be a string or null")
        if reason is not None and not isinstance(reason, str):
            raise ProtocolError("network_check.reason must be a string or null")
        cameras_raw = data.get("cameras")
        if not isinstance(cameras_raw, list):
            raise ProtocolError("network_check.cameras must be a list")
        return cls(
            state=_require_int_enum(data.get("state"), NetworkCheckState, "network_check.state"),
            session_id=session_id,
            generation=generation,
            endpoint=endpoint,
            legs_tested=_require_text_tuple(data.get("legs_tested"), "network_check.legs_tested"),
            legs_not_tested=_require_text_tuple(data.get("legs_not_tested"), "network_check.legs_not_tested"),
            window_s=_require_seconds(data.get("window_s"), "network_check.window_s"),
            valid_for_s=_require_seconds(data.get("valid_for_s"), "network_check.valid_for_s"),
            phase=phase,
            progress_s=_require_optional_number(data.get("progress_s"), "network_check.progress_s", integer=True),
            completed_at_unix_ns=_require_optional_number(
                data.get("completed_at_unix_ns"), "network_check.completed_at_unix_ns", integer=True
            ),
            reason=reason,
            cameras=tuple(NetworkCheckCamera.from_json(c) for c in cameras_raw),
        )


@dataclass(frozen=True)
class RunNetworkCheckRequest:
    """Ask the server to run its camera delivery check again; refused while one is already running."""

    session_id: str

    def to_json(self) -> dict[str, Any]:
        """The request as a wire object."""
        return {
            "type": int(MessageType.RUN_NETWORK_CHECK),
            "version": PROTOCOL_VERSION,
            "session_id": self.session_id,
        }


def parse_run_network_check(data: dict) -> RunNetworkCheckRequest:
    """Strict parse of a network check request."""
    _require_keys(data, {"type", "version", "session_id"}, "RunNetworkCheck")
    return RunNetworkCheckRequest(session_id=require_envelope(data, MessageType.RUN_NETWORK_CHECK))


@dataclass(frozen=True)
class StatusSnapshot:
    updated_at_ns: int
    providers: tuple[ProviderStatus, ...] = ()
    devices: tuple[DeviceStatus, ...] = ()
    cameras: tuple[CameraStatus, ...] = ()
    #: The server's camera delivery check; None when this server does not run one.
    network_check: NetworkCheckStatus | None = None

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "updated_at_ns": self.updated_at_ns,
            "providers": [p.to_json() for p in self.providers],
            "devices": [d.to_json() for d in self.devices],
            "cameras": [c.to_json() for c in self.cameras],
        }
        # Absent rather than null, so a server without the check sends the status it always has.
        if self.network_check is not None:
            data["network_check"] = self.network_check.to_json()
        return data

    @classmethod
    def from_json(cls, data: Any) -> StatusSnapshot:
        _require_keys(
            data, {"updated_at_ns", "providers", "devices", "cameras", "network_check"}, "a status snapshot"
        )
        updated_at_ns = data.get("updated_at_ns")
        if type(updated_at_ns) is not int or updated_at_ns < 0:
            raise ProtocolError("status.updated_at_ns must be a nonnegative integer")
        providers_raw, devices_raw, cameras_raw = (data.get("providers"), data.get("devices"), data.get("cameras"))
        if not isinstance(providers_raw, list):
            raise ProtocolError("status.providers must be a list")
        if not isinstance(devices_raw, list):
            raise ProtocolError("status.devices must be a list")
        if not isinstance(cameras_raw, list):
            raise ProtocolError("status.cameras must be a list")
        return cls(
            updated_at_ns=updated_at_ns,
            providers=tuple(ProviderStatus.from_json(p) for p in providers_raw),
            devices=tuple(DeviceStatus.from_json(d) for d in devices_raw),
            cameras=tuple(CameraStatus.from_json(c) for c in cameras_raw),
            network_check=(
                None if data.get("network_check") is None else NetworkCheckStatus.from_json(data["network_check"])
            ),
        )


def _parse_optional_status(data: Any) -> StatusSnapshot | None:
    return None if data is None else StatusSnapshot.from_json(data)


# ---------------------------------------------------------------------------
# Server event classes. CaptureServer constructs and serializes these;
# capture_server.client parses received JSON back into them.
# ---------------------------------------------------------------------------


def _parse_stream(data: Any) -> TrackingStream | CameraStream | LiveKitCameraStream:
    """One entry of SessionInit's ``streams``, dispatched on its ``kind``.

    A non-dict entry (e.g. a string or list, however malformed) still reaches a ``from_json`` and its own
    ``_require_keys`` check, which raises a clean ProtocolError, never AttributeError from calling ``.get`` on
    something that is not a dict.
    """
    kind = data.get("kind") if isinstance(data, dict) else None
    if kind == int(StreamKind.TRACKING):
        return TrackingStream.from_json(data)
    if kind == int(StreamKind.LIVEKIT_IMAGE):
        return LiveKitCameraStream.from_json(data)
    return CameraStream.from_json(data)


@dataclass(frozen=True)
class SessionInit:
    session_id: str
    mode: CaptureMode
    effective_config: CaptureConfiguration
    clock: CaptureClock
    streams: tuple[TrackingStream | CameraStream | LiveKitCameraStream, ...]
    type: MessageType = dataclass_field(default=MessageType.SESSION_INIT, init=False)
    version: int = dataclass_field(default=PROTOCOL_VERSION, init=False)

    def to_json(self) -> dict[str, Any]:
        return {
            "type": int(self.type),
            "version": self.version,
            "session_id": self.session_id,
            "mode": int(self.mode),
            "effective_config": self.effective_config.to_json(),
            "clock": self.clock.to_json(),
            "streams": [s.to_json() for s in self.streams],
        }

    @classmethod
    def from_json(cls, data: Any) -> SessionInit:
        _require_keys(
            data,
            {"type", "version", "session_id", "mode", "effective_config", "clock", "streams"},
            "SessionInit",
        )
        _require_message_type(data, MessageType.SESSION_INIT)
        _require_version(data)
        session_id = _require_session_id(data)
        mode = _require_int_enum(data.get("mode"), CaptureMode, "SessionInit.mode")
        streams_raw = data.get("streams")
        if not isinstance(streams_raw, list):
            raise ProtocolError("SessionInit.streams must be a list")
        streams = tuple(_parse_stream(s) for s in streams_raw)
        stream_ids = [s.stream_id for s in streams]
        if len(stream_ids) != len(set(stream_ids)):
            raise ProtocolError(f"SessionInit.streams has duplicate stream_id(s): {stream_ids}")
        check_livekit_streams(streams)
        return cls(
            session_id=session_id,
            mode=mode,
            effective_config=CaptureConfiguration.from_json(data.get("effective_config")),
            clock=CaptureClock.from_json(data.get("clock")),
            streams=streams,
        )


def session_init_event(
    *,
    session_id: str,
    mode: CaptureMode,
    begin: BeginRequest,
    streams: list[TrackingStream | CameraStream | LiveKitCameraStream],
) -> SessionInit:
    return SessionInit(
        session_id=session_id,
        mode=mode,
        effective_config=effective_config(begin),
        clock=_capture_clock(),
        streams=tuple(streams),
    )


@dataclass(frozen=True)
class SessionStarting:
    session_id: str
    stage: StartupStage
    message: str
    status: StatusSnapshot | None
    type: MessageType = dataclass_field(default=MessageType.SESSION_STARTING, init=False)
    version: int = dataclass_field(default=PROTOCOL_VERSION, init=False)

    def __post_init__(self) -> None:
        if not self.message:
            raise ValueError("SessionStarting.message must be a nonempty string")

    def to_json(self) -> dict[str, Any]:
        return {
            "type": int(self.type),
            "version": self.version,
            "session_id": self.session_id,
            "stage": int(self.stage),
            "message": self.message,
            "status": self.status.to_json() if self.status is not None else None,
        }

    @classmethod
    def from_json(cls, data: Any) -> SessionStarting:
        _require_keys(
            data,
            {"type", "version", "session_id", "stage", "message", "status"},
            "SessionStarting",
        )
        _require_message_type(data, MessageType.SESSION_STARTING)
        _require_version(data)
        session_id = _require_session_id(data)
        message = data.get("message")
        if not isinstance(message, str) or not message:
            raise ProtocolError("SessionStarting.message must be a nonempty string")
        return cls(
            session_id=session_id,
            stage=_require_int_enum(data.get("stage"), StartupStage, "SessionStarting.stage"),
            message=message,
            status=_parse_optional_status(data.get("status")),
        )


@dataclass(frozen=True)
class SessionBegun:
    session_id: str
    status: StatusSnapshot
    type: MessageType = dataclass_field(default=MessageType.SESSION_BEGUN, init=False)
    version: int = dataclass_field(default=PROTOCOL_VERSION, init=False)

    def to_json(self) -> dict[str, Any]:
        return {
            "type": int(self.type),
            "version": self.version,
            "session_id": self.session_id,
            "status": self.status.to_json(),
        }

    @classmethod
    def from_json(cls, data: Any) -> SessionBegun:
        _require_keys(data, {"type", "version", "session_id", "status"}, "SessionBegun")
        _require_message_type(data, MessageType.SESSION_BEGUN)
        _require_version(data)
        session_id = _require_session_id(data)
        return cls(session_id=session_id, status=StatusSnapshot.from_json(data.get("status")))


@dataclass(frozen=True)
class SessionStatus:
    session_id: str
    status: StatusSnapshot
    type: MessageType = dataclass_field(default=MessageType.SESSION_STATUS, init=False)
    version: int = dataclass_field(default=PROTOCOL_VERSION, init=False)

    def to_json(self) -> dict[str, Any]:
        return {
            "type": int(self.type),
            "version": self.version,
            "session_id": self.session_id,
            "status": self.status.to_json(),
        }

    @classmethod
    def from_json(cls, data: Any) -> SessionStatus:
        _require_keys(data, {"type", "version", "session_id", "status"}, "SessionStatus")
        _require_message_type(data, MessageType.SESSION_STATUS)
        _require_version(data)
        session_id = _require_session_id(data)
        return cls(session_id=session_id, status=StatusSnapshot.from_json(data.get("status")))


@dataclass(frozen=True)
class StreamCounters:
    """Final per-stream delivery accounting. ``produced`` must equal
    ``sent + dropped``."""

    stream_id: int
    produced: int
    sent: int
    dropped: int

    def __post_init__(self) -> None:
        if self.produced != self.sent + self.dropped:
            raise ValueError(
                f"stream {self.stream_id} counters violate produced=sent+dropped: "
                f"{self.produced} != {self.sent}+{self.dropped}"
            )

    def to_json(self) -> dict[str, Any]:
        return {
            "stream_id": self.stream_id,
            "produced": self.produced,
            "sent": self.sent,
            "dropped": self.dropped,
        }

    @classmethod
    def from_json(cls, data: Any) -> StreamCounters:
        _require_keys(data, {"stream_id", "produced", "sent", "dropped"}, "stream counters")
        stream_id = data.get("stream_id")
        if type(stream_id) is not int or not (0 <= stream_id <= 3):
            raise ProtocolError("stream counters stream_id must be an integer 0-3")
        values = {}
        for key in ("produced", "sent", "dropped"):
            value = data.get(key)
            if type(value) is not int or value < 0:
                raise ProtocolError(f"stream counters {key} must be a nonnegative integer")
            values[key] = value
        return cls(stream_id=stream_id, **values)


@dataclass(frozen=True)
class SessionStopped:
    session_id: str
    reason: StopReason
    error_message: str | None
    status: StatusSnapshot | None
    streams: tuple[StreamCounters, ...] = ()
    type: MessageType = dataclass_field(default=MessageType.SESSION_STOPPED, init=False)
    version: int = dataclass_field(default=PROTOCOL_VERSION, init=False)

    def __post_init__(self) -> None:
        if self.error_message is not None and not self.error_message:
            raise ValueError("SessionStopped.error_message must be None or a nonempty string")

    def to_json(self) -> dict[str, Any]:
        return {
            "type": int(self.type),
            "version": self.version,
            "session_id": self.session_id,
            "reason": int(self.reason),
            "error_message": self.error_message,
            "status": self.status.to_json() if self.status is not None else None,
            "streams": [s.to_json() for s in self.streams],
        }

    @classmethod
    def from_json(cls, data: Any) -> SessionStopped:
        _require_keys(
            data,
            {"type", "version", "session_id", "reason", "error_message", "status", "streams"},
            "SessionStopped",
        )
        _require_message_type(data, MessageType.SESSION_STOPPED)
        _require_version(data)
        session_id = _require_session_id(data)
        error_message = data.get("error_message")
        if error_message is not None and (not isinstance(error_message, str) or not error_message):
            raise ProtocolError("SessionStopped.error_message must be null or a nonempty string")
        streams_raw = data.get("streams")
        if not isinstance(streams_raw, list):
            raise ProtocolError("SessionStopped.streams must be a list")
        return cls(
            session_id=session_id,
            reason=_require_int_enum(data.get("reason"), StopReason, "SessionStopped.reason"),
            error_message=error_message,
            status=_parse_optional_status(data.get("status")),
            streams=tuple(StreamCounters.from_json(s) for s in streams_raw),
        )


# ---------------------------------------------------------------------------
# Calibration. A calibration session is exclusive with a capture session and emits control/status
# messages only. Operation names map to numeric discriminators (see MessageType).
# ---------------------------------------------------------------------------


def _require_hand_sides(value: Any, context: str) -> tuple[HandSide, ...]:
    if not isinstance(value, list) or not value:
        raise ProtocolError(f"{context} must be a nonempty list")
    sides = tuple(_require_int_enum(item, HandSide, f"{context}[]") for item in value)
    if len(sides) != len(set(sides)):
        raise ProtocolError(f"{context} has duplicate entries: {[int(side) for side in sides]}")
    return sides


@dataclass(frozen=True)
class StartCalibrationRequest:
    session_id: str
    sides: tuple[HandSide, ...]

    def __post_init__(self) -> None:
        if not self.sides or len(self.sides) != len(set(self.sides)):
            raise ValueError("sides must be a nonempty sequence of unique HandSide values")
        if not all(type(side) is HandSide for side in self.sides):
            raise ValueError("sides must contain only HandSide members")

    def to_json(self) -> dict[str, Any]:
        return {
            "type": int(MessageType.START_CALIBRATION),
            "version": PROTOCOL_VERSION,
            "session_id": self.session_id,
            "sides": [int(side) for side in self.sides],
        }


def parse_start_calibration(data: dict) -> StartCalibrationRequest:
    _require_keys(data, {"type", "version", "session_id", "sides"}, "StartCalibration")
    session_id = require_envelope(data, MessageType.START_CALIBRATION)
    return StartCalibrationRequest(
        session_id=session_id, sides=_require_hand_sides(data.get("sides"), "StartCalibration.sides")
    )


@dataclass(frozen=True)
class ConfirmCalibrationStepRequest:
    session_id: str
    step_token: str

    def to_json(self) -> dict[str, Any]:
        return {
            "type": int(MessageType.CONFIRM_CALIBRATION_STEP),
            "version": PROTOCOL_VERSION,
            "session_id": self.session_id,
            "step_token": self.step_token,
        }


def parse_confirm_calibration_step(data: dict) -> ConfirmCalibrationStepRequest:
    _require_keys(data, {"type", "version", "session_id", "step_token"}, "ConfirmCalibrationStep")
    session_id = require_envelope(data, MessageType.CONFIRM_CALIBRATION_STEP)
    return ConfirmCalibrationStepRequest(
        session_id=session_id,
        step_token=_require_token(data.get("step_token"), "ConfirmCalibrationStep.step_token"),
    )


@dataclass(frozen=True)
class StopCalibrationRequest:
    session_id: str

    def to_json(self) -> dict[str, Any]:
        return {
            "type": int(MessageType.STOP_CALIBRATION),
            "version": PROTOCOL_VERSION,
            "session_id": self.session_id,
        }


def parse_stop_calibration(data: dict) -> StopCalibrationRequest:
    _require_keys(data, {"type", "version", "session_id"}, "StopCalibration")
    return StopCalibrationRequest(session_id=require_envelope(data, MessageType.STOP_CALIBRATION))


@dataclass(frozen=True)
class CalibrationGlove:
    side: HandSide
    glove_id: int

    def to_json(self) -> dict[str, Any]:
        return {"side": int(self.side), "glove_id": self.glove_id}

    @classmethod
    def from_json(cls, data: Any) -> CalibrationGlove:
        _require_keys(data, {"side", "glove_id"}, "CalibrationGlove")
        glove_id = data.get("glove_id")
        if type(glove_id) is not int or glove_id < 0:
            raise ProtocolError("CalibrationGlove.glove_id must be a nonnegative integer")
        return cls(side=_require_int_enum(data.get("side"), HandSide, "CalibrationGlove.side"), glove_id=glove_id)


@dataclass(frozen=True)
class CalibrationStep:
    """One SDK-provided step awaiting confirmation or running.

    ``duration_seconds`` is a timed sampling window (positive only for MOTION). A continuous step
    (``continuous``) has no completion signal from the vendor: ``estimated_seconds`` is the SDK's estimate,
    guidance for the operator only, and never a guaranteed completion time.
    """

    token: str
    side: HandSide
    index: int
    count: int
    title: str
    instruction: str
    mode: CalibrationStepMode
    duration_seconds: float
    continuous: bool
    estimated_seconds: float

    def __post_init__(self) -> None:
        if not self.token or self.count <= 0 or not 0 <= self.index < self.count:
            raise ValueError("CalibrationStep needs a token and 0 <= index < count")
        if (self.mode is CalibrationStepMode.HOLD) != (self.duration_seconds == 0):
            raise ValueError("duration_seconds must be 0 for HOLD and positive for MOTION")
        if self.continuous and (self.mode is not CalibrationStepMode.HOLD or self.estimated_seconds <= 0):
            raise ValueError("a continuous step is a HOLD with a positive estimated_seconds")
        if not self.continuous and self.estimated_seconds != 0:
            raise ValueError("estimated_seconds must be 0 unless the step is continuous")

    def to_json(self) -> dict[str, Any]:
        return {
            "token": self.token,
            "side": int(self.side),
            "index": self.index,
            "count": self.count,
            "title": self.title,
            "instruction": self.instruction,
            "mode": int(self.mode),
            "duration_seconds": self.duration_seconds,
            "continuous": self.continuous,
            "estimated_seconds": self.estimated_seconds,
        }

    @classmethod
    def from_json(cls, data: Any) -> CalibrationStep:
        _require_keys(
            data,
            {
                "token",
                "side",
                "index",
                "count",
                "title",
                "instruction",
                "mode",
                "duration_seconds",
                "continuous",
                "estimated_seconds",
            },
            "CalibrationStep",
        )
        index, count = data.get("index"), data.get("count")
        if type(index) is not int or type(count) is not int:
            raise ProtocolError("CalibrationStep.index and count must be integers")
        title, instruction = data.get("title"), data.get("instruction")
        if not isinstance(title, str) or not isinstance(instruction, str) or not instruction:
            raise ProtocolError("CalibrationStep.title must be a string and instruction a nonempty string")
        try:
            return cls(
                token=_require_token(data.get("token"), "CalibrationStep.token"),
                side=_require_int_enum(data.get("side"), HandSide, "CalibrationStep.side"),
                index=index,
                count=count,
                title=title,
                instruction=instruction,
                mode=_require_int_enum(data.get("mode"), CalibrationStepMode, "CalibrationStep.mode"),
                duration_seconds=_require_seconds(
                    data.get("duration_seconds"), "CalibrationStep.duration_seconds"
                ),
                continuous=_require_strict_bool(data.get("continuous"), "CalibrationStep.continuous"),
                estimated_seconds=_require_seconds(
                    data.get("estimated_seconds"), "CalibrationStep.estimated_seconds"
                ),
            )
        except ValueError as exc:
            raise ProtocolError(str(exc)) from None


@dataclass(frozen=True)
class McalFile:
    side: HandSide
    filename: str

    def to_json(self) -> dict[str, Any]:
        return {"side": int(self.side), "filename": self.filename}

    @classmethod
    def from_json(cls, data: Any) -> McalFile:
        _require_keys(data, {"side", "filename"}, "McalFile")
        filename = _require_mcal_name(data.get("filename"), "McalFile.filename")
        if filename is None:
            raise ProtocolError("McalFile.filename is required")
        return cls(side=_require_int_enum(data.get("side"), HandSide, "McalFile.side"), filename=filename)


@dataclass(frozen=True)
class CalibrationResult:
    files: tuple[McalFile, ...]

    def to_json(self) -> dict[str, Any]:
        return {"files": [f.to_json() for f in self.files]}

    @classmethod
    def from_json(cls, data: Any) -> CalibrationResult:
        _require_keys(data, {"files"}, "CalibrationResult")
        files = data.get("files")
        if not isinstance(files, list) or not files:
            raise ProtocolError("CalibrationResult.files must be a nonempty list")
        parsed = tuple(McalFile.from_json(f) for f in files)
        if len({f.side for f in parsed}) != len(parsed):
            raise ProtocolError("CalibrationResult.files has two files for one side")
        return cls(files=parsed)


@dataclass(frozen=True)
class CalibrationStarted:
    session_id: str
    sides: tuple[HandSide, ...]
    type: MessageType = dataclass_field(default=MessageType.CALIBRATION_STARTED, init=False)
    version: int = dataclass_field(default=PROTOCOL_VERSION, init=False)

    def to_json(self) -> dict[str, Any]:
        return {
            "type": int(self.type),
            "version": self.version,
            "session_id": self.session_id,
            "sides": [int(side) for side in self.sides],
        }

    @classmethod
    def from_json(cls, data: Any) -> CalibrationStarted:
        _require_keys(data, {"type", "version", "session_id", "sides"}, "CalibrationStarted")
        _require_message_type(data, MessageType.CALIBRATION_STARTED)
        _require_version(data)
        return cls(
            session_id=_require_session_id(data),
            sides=_require_hand_sides(data.get("sides"), "CalibrationStarted.sides"),
        )


@dataclass(frozen=True)
class CalibrationStatus:
    """A complete replacement snapshot of calibration progress, never a delta."""

    session_id: str
    phase: CalibrationPhase
    gloves: tuple[CalibrationGlove, ...]
    step: CalibrationStep | None
    step_elapsed_seconds: float | None
    type: MessageType = dataclass_field(default=MessageType.CALIBRATION_STATUS, init=False)
    version: int = dataclass_field(default=PROTOCOL_VERSION, init=False)

    def to_json(self) -> dict[str, Any]:
        return {
            "type": int(self.type),
            "version": self.version,
            "session_id": self.session_id,
            "phase": int(self.phase),
            "gloves": [g.to_json() for g in self.gloves],
            "step": self.step.to_json() if self.step is not None else None,
            "step_elapsed_seconds": self.step_elapsed_seconds,
        }

    @classmethod
    def from_json(cls, data: Any) -> CalibrationStatus:
        _require_keys(
            data,
            {"type", "version", "session_id", "phase", "gloves", "step", "step_elapsed_seconds"},
            "CalibrationStatus",
        )
        _require_message_type(data, MessageType.CALIBRATION_STATUS)
        _require_version(data)
        gloves = data.get("gloves")
        if not isinstance(gloves, list):
            raise ProtocolError("CalibrationStatus.gloves must be a list")
        step = data.get("step")
        elapsed = data.get("step_elapsed_seconds")
        return cls(
            session_id=_require_session_id(data),
            phase=_require_int_enum(data.get("phase"), CalibrationPhase, "CalibrationStatus.phase"),
            gloves=tuple(CalibrationGlove.from_json(g) for g in gloves),
            step=None if step is None else CalibrationStep.from_json(step),
            step_elapsed_seconds=None if elapsed is None else _require_seconds(elapsed, "step_elapsed_seconds"),
        )


@dataclass(frozen=True)
class CalibrationStepAccepted:
    """The worker accepted starting the step; it does not mean the step or the calibration finished."""

    session_id: str
    step_token: str
    type: MessageType = dataclass_field(default=MessageType.CALIBRATION_STEP_ACCEPTED, init=False)
    version: int = dataclass_field(default=PROTOCOL_VERSION, init=False)

    def to_json(self) -> dict[str, Any]:
        return {
            "type": int(self.type),
            "version": self.version,
            "session_id": self.session_id,
            "step_token": self.step_token,
        }

    @classmethod
    def from_json(cls, data: Any) -> CalibrationStepAccepted:
        _require_keys(data, {"type", "version", "session_id", "step_token"}, "CalibrationStepAccepted")
        _require_message_type(data, MessageType.CALIBRATION_STEP_ACCEPTED)
        _require_version(data)
        return cls(
            session_id=_require_session_id(data),
            step_token=_require_token(data.get("step_token"), "CalibrationStepAccepted.step_token"),
        )


@dataclass(frozen=True)
class CalibrationStopped:
    """The one terminal message of an accepted calibration, sent after cleanup. Files only for COMPLETED."""

    session_id: str
    reason: CalibrationStopReason
    result: CalibrationResult | None
    error_message: str | None
    type: MessageType = dataclass_field(default=MessageType.CALIBRATION_STOPPED, init=False)
    version: int = dataclass_field(default=PROTOCOL_VERSION, init=False)

    def __post_init__(self) -> None:
        if (self.reason is CalibrationStopReason.COMPLETED) != (self.result is not None):
            raise ValueError("a result is present exactly when the calibration COMPLETED")
        if self.error_message is not None and not self.error_message:
            raise ValueError("error_message must be nonempty or null")
        if self.reason is CalibrationStopReason.COMPLETED and self.error_message is not None:
            raise ValueError("a COMPLETED calibration has no error_message")

    def to_json(self) -> dict[str, Any]:
        return {
            "type": int(self.type),
            "version": self.version,
            "session_id": self.session_id,
            "reason": int(self.reason),
            "result": self.result.to_json() if self.result is not None else None,
            "error_message": self.error_message,
        }

    @classmethod
    def from_json(cls, data: Any) -> CalibrationStopped:
        _require_keys(
            data, {"type", "version", "session_id", "reason", "result", "error_message"}, "CalibrationStopped"
        )
        _require_message_type(data, MessageType.CALIBRATION_STOPPED)
        _require_version(data)
        result = data.get("result")
        error_message = data.get("error_message")
        if error_message is not None and (not isinstance(error_message, str) or not error_message):
            raise ProtocolError("CalibrationStopped.error_message must be a nonempty string or null")
        try:
            return cls(
                session_id=_require_session_id(data),
                reason=_require_int_enum(data.get("reason"), CalibrationStopReason, "CalibrationStopped.reason"),
                result=None if result is None else CalibrationResult.from_json(result),
                error_message=error_message,
            )
        except ValueError as exc:
            raise ProtocolError(str(exc)) from None


# Client request types a RequestRejected can answer.
_REJECTABLE_REQUESTS = (
    MessageType.BEGIN,
    MessageType.STOP,
    MessageType.START_CALIBRATION,
    MessageType.CONFIRM_CALIBRATION_STEP,
    MessageType.STOP_CALIBRATION,
    MessageType.RUN_NETWORK_CHECK,
)


@dataclass(frozen=True)
class RequestRejected:
    session_id: str
    request_type: MessageType
    reason: RejectionReason
    error_message: str
    # The attempted token of a rejected CONFIRM_CALIBRATION_STEP, so the client can tell which prompt failed.
    step_token: str | None = None
    type: MessageType = dataclass_field(default=MessageType.REQUEST_REJECTED, init=False)
    version: int = dataclass_field(default=PROTOCOL_VERSION, init=False)

    def __post_init__(self) -> None:
        if self.request_type not in _REJECTABLE_REQUESTS:
            raise ValueError("RequestRejected.request_type must be a client request type")
        if not self.error_message:
            raise ValueError("RequestRejected.error_message must be a nonempty string")
        if self.step_token is not None and self.request_type != MessageType.CONFIRM_CALIBRATION_STEP:
            raise ValueError("RequestRejected.step_token is only valid for CONFIRM_CALIBRATION_STEP")

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "type": int(self.type),
            "version": self.version,
            "session_id": self.session_id,
            "request_type": int(self.request_type),
            "reason": int(self.reason),
            "error_message": self.error_message,
        }
        # Omitted rather than null, so Begin and Stop rejections keep their exact earlier wire form.
        if self.step_token is not None:
            data["step_token"] = self.step_token
        return data

    @classmethod
    def from_json(cls, data: Any) -> RequestRejected:
        _require_keys(
            data,
            {"type", "version", "session_id", "request_type", "reason", "error_message", "step_token"},
            "RequestRejected",
        )
        _require_message_type(data, MessageType.REQUEST_REJECTED)
        _require_version(data)
        session_id = _require_session_id(data)
        request_type = _require_int_enum(data.get("request_type"), MessageType, "RequestRejected.request_type")
        if request_type not in _REJECTABLE_REQUESTS:
            raise ProtocolError("RequestRejected.request_type must be a client request type")
        error_message = data.get("error_message")
        if not isinstance(error_message, str) or not error_message:
            raise ProtocolError("RequestRejected.error_message must be a nonempty string")
        step_token = data.get("step_token")
        if step_token is not None:
            if request_type != MessageType.CONFIRM_CALIBRATION_STEP:
                raise ProtocolError("RequestRejected.step_token is only valid for CONFIRM_CALIBRATION_STEP")
            step_token = _require_token(step_token, "RequestRejected.step_token")
        return cls(
            session_id=session_id,
            request_type=request_type,
            reason=_require_int_enum(data.get("reason"), RejectionReason, "RequestRejected.reason"),
            error_message=error_message,
            step_token=step_token,
        )


# ---------------------------------------------------------------------------
# Station queries. A query is one request and one reply on the read-only /query route; it carries a
# ``request_id`` (never a session) and neither takes the control connection's ownership nor touches a session.
# ---------------------------------------------------------------------------

# A larger MCAL listing is an error, never a silently truncated list.
MAX_MCAL_FILES = 2000
# The serialized reply must fit well inside the transport's message ceiling whatever the file count.
MAX_QUERY_REPLY_BYTES = 1024 * 1024


@dataclass(frozen=True)
class QueryDevicesRequest:
    """Ask which devices this server offers and what each can be configured with."""

    request_id: str

    def to_json(self) -> dict[str, Any]:
        """The request as a wire object."""
        return {"type": int(MessageType.QUERY_DEVICES), "version": PROTOCOL_VERSION, "request_id": self.request_id}


def parse_query_devices(data: dict) -> QueryDevicesRequest:
    """Strict parse of a device query; the reply is addressed by its ``request_id``."""
    _require_keys(data, {"type", "version", "request_id"}, "QueryDevices")
    _require_message_type(data, MessageType.QUERY_DEVICES)
    _require_version(data)
    return QueryDevicesRequest(request_id=_require_token(data.get("request_id"), "request_id"))


@dataclass(frozen=True)
class DeviceEntry:
    """One device and its configuration choices.

    For the Manus device, ``mcal_files`` are the basenames in the server's managed MCAL folder that a Begin
    can select. ``mcal_status`` says whether that listing is usable: READY (possibly empty), DISABLED (the
    server has no MCAL folder) or UNAVAILABLE (the folder could not be read, with ``error_message``).
    """

    device: PluginType
    mcal_status: ManusCalibrationCatalogStatus
    mcal_files: tuple[str, ...] = ()
    error_message: str | None = None

    def __post_init__(self) -> None:
        """Enforce that the status, error message and file list agree with each other."""
        # The error message exists exactly when the listing is unavailable, and is never empty.
        unavailable = self.mcal_status is ManusCalibrationCatalogStatus.UNAVAILABLE
        if unavailable != (self.error_message is not None):
            raise ValueError("error_message is present exactly when the MCAL listing is UNAVAILABLE")
        if self.error_message is not None and not self.error_message:
            raise ValueError("error_message must be nonempty or null")
        # Only a READY listing carries files, and they must fit one reply as unique basenames.
        if self.mcal_status is not ManusCalibrationCatalogStatus.READY and self.mcal_files:
            raise ValueError("mcal_files are present only for a READY listing")
        if len(self.mcal_files) > MAX_MCAL_FILES:
            raise ValueError(f"at most {MAX_MCAL_FILES} MCAL files fit in one reply")
        if not all(is_mcal_name(name) for name in self.mcal_files):
            raise ValueError("mcal_files must be .mcal basenames")
        if len(set(self.mcal_files)) != len(self.mcal_files):
            raise ValueError("an MCAL file appears twice in the listing")

    def to_json(self) -> dict[str, Any]:
        """The entry as a wire object."""
        return {
            "device": int(self.device),
            "mcal_status": int(self.mcal_status),
            "mcal_files": list(self.mcal_files),
            "error_message": self.error_message,
        }

    @classmethod
    def from_json(cls, data: Any) -> DeviceEntry:
        """Strict parse of one device entry."""
        _require_keys(data, {"device", "mcal_status", "mcal_files", "error_message"}, "device entry")
        files, error_message = data.get("mcal_files"), data.get("error_message")
        if not isinstance(files, list) or not all(isinstance(f, str) for f in files):
            raise ProtocolError("device entry mcal_files must be a list of strings")
        if error_message is not None and not isinstance(error_message, str):
            raise ProtocolError("device entry error_message must be a string or null")
        try:
            return cls(
                device=_require_int_enum(data.get("device"), PluginType, "device entry device"),
                mcal_status=_require_int_enum(
                    data.get("mcal_status"), ManusCalibrationCatalogStatus, "device entry mcal_status"
                ),
                mcal_files=tuple(files),
                error_message=error_message,
            )
        except ValueError as exc:
            raise ProtocolError(str(exc)) from None


@dataclass(frozen=True)
class DevicesReply:
    """The reply to a device query: one entry per device kind the server knows."""

    request_id: str
    devices: tuple[DeviceEntry, ...]
    type: MessageType = dataclass_field(default=MessageType.DEVICES, init=False)
    version: int = dataclass_field(default=PROTOCOL_VERSION, init=False)

    def __post_init__(self) -> None:
        """Reject a reply that lists the same device kind twice."""
        # One entry per device kind keeps a client's lookup unambiguous.
        kinds = [d.device for d in self.devices]
        if len(kinds) != len(set(kinds)):
            raise ValueError("a device appears twice in the reply")

    def to_json(self) -> dict[str, Any]:
        """The reply as a wire object."""
        return {
            "type": int(self.type),
            "version": self.version,
            "request_id": self.request_id,
            "devices": [d.to_json() for d in self.devices],
        }

    @classmethod
    def from_json(cls, data: Any) -> DevicesReply:
        """Strict parse of a device reply."""
        _require_keys(data, {"type", "version", "request_id", "devices"}, "Devices")
        _require_message_type(data, MessageType.DEVICES)
        _require_version(data)
        devices = data.get("devices")
        if not isinstance(devices, list):
            raise ProtocolError("Devices.devices must be a list")
        try:
            return cls(
                request_id=_require_token(data.get("request_id"), "request_id"),
                devices=tuple(DeviceEntry.from_json(d) for d in devices),
            )
        except ValueError as exc:
            raise ProtocolError(str(exc)) from None


@dataclass(frozen=True)
class QueryStatusRequest:
    """Ask for the server's general status, without owning a session or joining any media."""

    request_id: str

    def to_json(self) -> dict[str, Any]:
        """The request as a wire object."""
        return {"type": int(MessageType.QUERY_STATUS), "version": PROTOCOL_VERSION, "request_id": self.request_id}


def parse_query_status(data: dict) -> QueryStatusRequest:
    """Strict parse of a status query; the reply is addressed by its ``request_id``."""
    _require_keys(data, {"type", "version", "request_id"}, "QueryStatus")
    _require_message_type(data, MessageType.QUERY_STATUS)
    _require_version(data)
    return QueryStatusRequest(request_id=_require_token(data.get("request_id"), "request_id"))


@dataclass(frozen=True)
class ServerCamera:
    """One camera the server knows of, from its configuration and what a running session has observed of it.

    Configured is not detected: ``state`` is None until a session has observed the camera, and a LiveKit camera is
    offered by the server but never opened by it, so it has no observed state of its own (its delivery is the
    network check's). Unknown values are None, never zero or empty.
    """

    name: str
    #: "capture_server" for a camera the server opens itself, "livekit" for one published into a LiveKit room.
    transport: str
    #: Whether the running session includes this camera; False when no session runs.
    selected: bool
    device_id: str | None = None
    room: str | None = None
    publisher: str | None = None
    track: str | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    stream_id: int | None = None
    state: DeviceState | None = None
    error: str | None = None

    def to_json(self) -> dict[str, Any]:
        """The camera as a wire object."""
        return {
            "name": self.name,
            "transport": self.transport,
            "selected": self.selected,
            "device_id": self.device_id,
            "room": self.room,
            "publisher": self.publisher,
            "track": self.track,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "stream_id": self.stream_id,
            "state": None if self.state is None else int(self.state),
            "error": self.error,
        }

    @classmethod
    def from_json(cls, data: Any) -> ServerCamera:
        """Strict parse of one camera entry."""
        keys = {f.name for f in dataclasses_fields(cls)}
        _require_keys(data, keys, "a server camera")
        name, transport, selected = data.get("name"), data.get("transport"), data.get("selected")
        if not isinstance(name, str) or not name:
            raise ProtocolError("server camera.name must be a nonempty string")
        if transport not in ("capture_server", "livekit"):
            raise ProtocolError("server camera.transport must be capture_server or livekit")
        if not isinstance(selected, bool):
            raise ProtocolError("server camera.selected must be a boolean")
        state = data.get("state")
        fps = data.get("fps")
        return cls(
            name=name,
            transport=transport,
            selected=selected,
            device_id=_require_optional_text(data.get("device_id"), "server camera.device_id"),
            room=_require_optional_text(data.get("room"), "server camera.room"),
            publisher=_require_optional_text(data.get("publisher"), "server camera.publisher"),
            track=_require_optional_text(data.get("track"), "server camera.track"),
            width=_require_optional_number(data.get("width"), "server camera.width", integer=True),
            height=_require_optional_number(data.get("height"), "server camera.height", integer=True),
            fps=None if fps is None else _require_positive_rate(fps, "server camera.fps"),
            stream_id=_require_optional_number(data.get("stream_id"), "server camera.stream_id", integer=True),
            state=None if state is None else _require_int_enum(state, DeviceState, "server camera.state"),
            error=_require_optional_text(data.get("error"), "server camera.error"),
        )


@dataclass(frozen=True)
class ServerStatusReply:
    """The server's general status: its mode, its current session if any, and the same status snapshot a session
    owner receives (sources, devices, cameras and, when the server runs one, the network check).

    ``status`` is None when no session is running. ``network_check`` is the server's check whether or not a
    session is running, and None when the server runs none, so its absence never hides the rest.
    """

    request_id: str
    mode: CaptureMode
    session_id: str | None
    status: StatusSnapshot | None
    network_check: NetworkCheckStatus | None
    #: Every camera the server is configured with, merged with what a running session has observed.
    cameras: tuple[ServerCamera, ...] = ()
    type: MessageType = dataclass_field(default=MessageType.SERVER_STATUS, init=False)
    version: int = dataclass_field(default=PROTOCOL_VERSION, init=False)

    def to_json(self) -> dict[str, Any]:
        """The reply as a wire object."""
        return {
            "type": int(self.type),
            "version": self.version,
            "request_id": self.request_id,
            "mode": int(self.mode),
            "session_id": self.session_id,
            "status": None if self.status is None else self.status.to_json(),
            "network_check": None if self.network_check is None else self.network_check.to_json(),
            "cameras": [c.to_json() for c in self.cameras],
        }

    @classmethod
    def from_json(cls, data: Any) -> ServerStatusReply:
        """Strict parse of a status reply."""
        _require_keys(
            data,
            {"type", "version", "request_id", "mode", "session_id", "status", "network_check", "cameras"},
            "ServerStatus",
        )
        _require_message_type(data, MessageType.SERVER_STATUS)
        _require_version(data)
        session_id = data.get("session_id")
        if session_id is not None and (not isinstance(session_id, str) or not session_id):
            raise ProtocolError("ServerStatus.session_id must be a nonempty string or null")
        status, check, cameras = data.get("status"), data.get("network_check"), data.get("cameras")
        if not isinstance(cameras, list):
            raise ProtocolError("ServerStatus.cameras must be a list")
        return cls(
            cameras=tuple(ServerCamera.from_json(c) for c in cameras),
            request_id=_require_token(data.get("request_id"), "request_id"),
            mode=_require_int_enum(data.get("mode"), CaptureMode, "ServerStatus.mode"),
            session_id=session_id,
            status=None if status is None else StatusSnapshot.from_json(status),
            network_check=None if check is None else NetworkCheckStatus.from_json(check),
        )


# A server-to-client JSON message, dispatched by its envelope's "type".
ServerJsonMessage = (
    SessionInit
    | SessionStarting
    | SessionBegun
    | SessionStatus
    | SessionStopped
    | RequestRejected
    | CalibrationStarted
    | CalibrationStatus
    | CalibrationStepAccepted
    | CalibrationStopped
    | DevicesReply
    | ServerStatusReply
)

_JSON_PARSERS_BY_TYPE: dict[MessageType, Any] = {
    MessageType.SESSION_INIT: SessionInit.from_json,
    MessageType.SESSION_STARTING: SessionStarting.from_json,
    MessageType.SESSION_BEGUN: SessionBegun.from_json,
    MessageType.SESSION_STATUS: SessionStatus.from_json,
    MessageType.SESSION_STOPPED: SessionStopped.from_json,
    MessageType.REQUEST_REJECTED: RequestRejected.from_json,
    MessageType.CALIBRATION_STARTED: CalibrationStarted.from_json,
    MessageType.CALIBRATION_STATUS: CalibrationStatus.from_json,
    MessageType.CALIBRATION_STEP_ACCEPTED: CalibrationStepAccepted.from_json,
    MessageType.CALIBRATION_STOPPED: CalibrationStopped.from_json,
}


def parse_server_message(data: Any) -> ServerJsonMessage:
    """Parse one received JSON text message into its typed event class,
    dispatching on the envelope's ``type``. Raises ProtocolError for an
    unknown or wrong-direction type (e.g. Begin/Stop, which only
    CaptureServer itself receives)."""
    if not isinstance(data, dict):
        raise ProtocolError("a received JSON message must be an object")
    message_type = _require_int_enum(data.get("type"), MessageType, "message.type")
    parser = _JSON_PARSERS_BY_TYPE.get(message_type)
    if parser is None:
        raise ProtocolError(f"unexpected message type for a client to receive: {message_type!r}")
    return parser(data)
