# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The public IsaacCapture API subset the capture server's adapter and the recorded-episode replay build against:
native status enums and dataclasses (``str`` enums, unlike ``capture_server.protocol``'s integers), the
head/controller/hand source selectors, ``OutputCombiner``/``PluginConfig``/``TeleopSessionConfig``, the Manus
fingertip tracker shape and the no-op CloudXR launcher. Shapes follow ``teleop_session_manager`` and
``retargeting_engine`` in the IsaacCapture checkout; nothing here starts hardware or imports the protocol.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from types import SimpleNamespace
from typing import Any

import numpy as np

from .tensor_indices import HandJointIndex

__all__ = [
    "HAND_JOINT_RADII",
    "MANUS_PLUGIN_NAME",
    "CloudXRLauncher",
    "ControllersSource",
    "DeviceState",
    "DeviceStatus",
    "HandsSource",
    "HeadSource",
    "JointName",
    "JointSe3PoseTracker",
    "NoopContext",
    "OptionalTensorGroup",
    "OutputCombiner",
    "PluginConfig",
    "ProviderState",
    "ProviderStatus",
    "ProviderType",
    "StatusReason",
    "StatusSnapshot",
    "TeleopSessionConfig",
    "sensor_frame",
]


class ProviderType(str, Enum):
    PLUGIN = "plugin"
    OPENXR_RUNTIME = "openxr_runtime"


class ProviderState(str, Enum):
    INITIALIZING = "initializing"
    AVAILABLE = "available"
    FAILED = "failed"
    STOPPED = "stopped"


class DeviceState(str, Enum):
    INITIALIZING = "initializing"
    UNKNOWN = "unknown"
    CONNECTED = "connected"
    DISCONNECTED = "disconnected"
    DEGRADED = "degraded"
    FAILED = "failed"
    UNAVAILABLE = "unavailable"
    DISABLED = "disabled"


class StatusReason(str, Enum):
    NONE = "none"
    PROVIDER_INITIALIZING = "provider_initializing"
    PROVIDER_FAILED = "provider_failed"
    PROVIDER_STOPPED = "provider_stopped"
    NO_REPORT = "no_report"
    STALE_REPORT = "stale_report"
    MALFORMED_REPORT = "malformed_report"
    UNSUPPORTED_SCHEMA_VERSION = "unsupported_schema_version"
    NO_HARDWARE_SIGNAL = "no_hardware_signal"
    CALIBRATION_FAILED = "calibration_failed"
    NO_CURRENT_DATA = "no_current_data"
    DEVICE_ERROR = "device_error"
    DISABLED_BY_CONFIGURATION = "disabled_by_configuration"
    PROCESS_EXITED = "process_exited"
    PROCESS_SIGNALED = "process_signaled"
    PROCESS_OBSERVATION_ERROR = "process_observation_error"
    STARTUP_FAILED = "startup_failed"
    RUNTIME_UPDATE_FAILED = "runtime_update_failed"
    OPENXR_SESSION_READY = "openxr_session_ready"
    EXTERNAL_OPENXR_HEALTH_UNKNOWN = "external_openxr_health_unknown"
    OPENXR_FORM_FACTOR_UNAVAILABLE = "openxr_form_factor_unavailable"
    OPENXR_SESSION_LOST = "openxr_session_lost"
    OPENXR_INSTANCE_LOST = "openxr_instance_lost"
    OPENXR_POLL_ERROR = "openxr_poll_error"


@dataclass(frozen=True, slots=True)
class ProviderStatus:
    id: str
    type: ProviderType
    name: str
    status: ProviderState
    reason: StatusReason
    error: str
    pid: int | None = None
    exit_code: int | None = None
    term_signal: int | None = None


@dataclass(frozen=True, slots=True)
class DeviceStatus:
    id: str
    path: str
    type: str
    description: str
    provider_id: str
    status: DeviceState
    reason: StatusReason
    error: str


@dataclass(frozen=True, slots=True)
class StatusSnapshot:
    updated_at_ns: int
    providers: tuple[ProviderStatus, ...]
    devices: tuple[DeviceStatus, ...]


#: Mirrors the real Manus manifest name (src/plugins/manus/plugin.yaml: ``name: manus_hand_plugin``). The
#: real plugin manager resolves ``PluginConfig.plugin_name`` by exact match against that field and names the
#: provider after it, so the mock accepts and reports exactly that spelling -- a mock that accepted a looser
#: name would pass while the live request went undiscovered. A test asserts this equals the adapter's
#: ``MANUS_PLUGIN_NAME``; this file must not import the adapter (it would pull in ``capture_server.protocol``).
MANUS_PLUGIN_NAME = "manus_hand_plugin"


# --------------------------------------------------------------------------- native tensor groups
def _joint_radius(name: str) -> float:
    if "TIP" in name:
        return 0.005
    if "DISTAL" in name:
        return 0.007
    if "INTERMEDIATE" in name:
        return 0.008
    if "PROXIMAL" in name:
        return 0.009
    if "METACARPAL" in name:
        return 0.010
    if name == "WRIST":
        return 0.014
    if name == "PALM":
        return 0.045
    raise AssertionError(f"unrecognized hand joint name: {name!r}")  # pragma: no cover


HAND_JOINT_RADII: tuple[float, ...] = tuple(_joint_radius(j.name) for j in HandJointIndex)
assert len(HAND_JOINT_RADII) == 26


class OptionalTensorGroup:
    """Reproduces retargeting_engine/interface/tensor_group.py's
    ``OptionalTensorGroup``: starts absent (``is_none`` True); writing any
    index via ``__setitem__`` makes it present; reading while absent
    raises ``ValueError``, matching the real class exactly (minus its
    DLPack/snapshot/tensor-type-validation machinery, which no caller the
    production adapter uses needs)."""

    def __init__(self, size: int) -> None:
        self._values: list[Any] = [None] * size
        self._is_none = True

    @property
    def is_none(self) -> bool:
        return self._is_none

    def set_none(self) -> None:
        self._is_none = True

    def __getitem__(self, index: IntEnum) -> Any:
        if self._is_none:
            # ValueError (not LookupError) is intentional: matches the real
            # production class's documented contract exactly -- see class docstring.
            raise ValueError("cannot read from an absent OptionalTensorGroup")
        return self._values[int(index)]

    def __setitem__(self, index: IntEnum, value: Any) -> None:
        self._is_none = False
        self._values[int(index)] = value


# --------------------------------------------------------------------------- selectors/config
# Reproduced from retargeting_engine/deviceio_source_nodes/{head,controllers,
# hands}_source.py's public construction/selector surface: each source node
# is constructed with a channel ``name`` and exposes ``.output(selector)``
# for wiring into an OutputCombiner -- examples/deviceio_live_view/python/
# isaaccapture_examples/deviceio_live_view/deviceio_viser.py:
# build_all_human_pipeline is the reference construction pattern.
class HeadSource:
    def __init__(self, name: str) -> None:
        self.name = name

    def output(self, selector: str) -> tuple["HeadSource", str]:
        return (self, selector)


class ControllersSource:
    LEFT = "left"
    RIGHT = "right"

    def __init__(self, name: str) -> None:
        self.name = name

    def output(self, selector: str) -> tuple["ControllersSource", str]:
        return (self, selector)


class HandsSource:
    LEFT = "left"
    RIGHT = "right"

    def __init__(self, name: str) -> None:
        self.name = name

    def output(self, selector: str) -> tuple["HandsSource", str]:
        return (self, selector)


class OutputCombiner:
    """Reproduces retargeting_engine/interface/output_combiner.py's public
    construction shape: a plain ``{leaf_key: source.output(selector)}``
    dict, keyed exactly like ``step()``'s returned result dict. The real
    constructor rejects an empty ``output_mapping`` with ``ValueError`` --
    reproduced here too, rather than silently accepting a graph shape the
    native API has no equivalent for."""

    def __init__(self, outputs: dict[str, tuple[Any, str]]) -> None:
        if not outputs:
            raise ValueError("OutputCombiner requires at least one output mapping entry")
        self.outputs = outputs


@dataclass(frozen=True)
class PluginConfig:
    """Reproduces the real ``PluginConfig``'s public construction shape
    (teleop_session_manager/config.py), field-for-field."""

    plugin_name: str
    plugin_root_id: str
    search_paths: list[Any] = field(default_factory=list)
    enabled: bool = True
    plugin_args: list[str] = field(default_factory=list)
    required: bool = False


@dataclass(frozen=True)
class TeleopSessionConfig:
    """Reproduces the real ``TeleopSessionConfig``'s public construction
    shape (``app_name``/``pipeline``/``plugins``/``trackers``) -- not a graph engine:
    this mock only inspects ``pipeline.outputs`` to know which leaf keys
    and source-node types to synthesize samples for."""

    app_name: str
    pipeline: OutputCombiner
    plugins: list[PluginConfig] = field(default_factory=list)
    trackers: list[Any] = field(default_factory=list)


class JointName(IntEnum):
    """The real schema's raw fingertip-sensor joints (src/core/schema/fbs/joint_se3_pose.fbs)."""

    HAND_RAW_THUMB_TIP = 1100
    HAND_RAW_INDEX_TIP = 1101
    HAND_RAW_MIDDLE_TIP = 1102
    HAND_RAW_RING_TIP = 1103
    HAND_RAW_LITTLE_TIP = 1104


class JointSe3PoseTracker:
    """Reproduces the real tracker's construction and read shape. The session a tracker is registered with
    sets ``frame`` on each step; ``get_data`` is None until then, as the real one is until a plugin pushes."""

    def __init__(self, collection_id: str) -> None:
        self.collection_id = collection_id
        self.frame: Any = None

    def get_data(self, session: Any) -> Any:
        """The frame of the last step, or None."""
        return self.frame


def sensor_frame(poses: np.ndarray) -> Any:
    """A ``JointSe3PoseOutput``-shaped frame from five ``[x, y, z, qx, qy, qz, qw]`` rows, thumb to little
    finger."""
    joints = {
        joint: SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=float(pose[0]), y=float(pose[1]), z=float(pose[2])),
                orientation=SimpleNamespace(
                    x=float(pose[3]), y=float(pose[4]), z=float(pose[5]), w=float(pose[6])
                ),
            )
        )
        for joint, pose in zip(JointName, poses)
    }
    return SimpleNamespace(lookup=joints.__getitem__)


# --------------------------------------------------------------------------- CloudXRLauncher
class NoopContext:
    """Mirrors the real SDK's own no-launched-runtime context -- this mock
    never starts a real CloudXR runtime, so it always behaves this way."""

    @property
    def owns_runtime(self) -> bool:
        return False

    def __enter__(self) -> "NoopContext":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        return None


class CloudXRLauncher:
    """Only the entry point the production adapter calls."""

    @staticmethod
    def launch_context(*_args: Any, **_kwargs: Any) -> NoopContext:
        return NoopContext()
