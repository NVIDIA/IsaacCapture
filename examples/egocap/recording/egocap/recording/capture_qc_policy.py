# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The capture-QC policy a station records with: the documented defaults file plus a station's overrides.

Resolution order: the built-in values (the defaults of :class:`CaptureQcPolicy`), then the defaults file
(``config/data_check/data_check_config.yaml``, or another file a site names), then the ``data_check`` section of
the station file. Every key is optional; an unknown key, a wrong type or a value out of range is a
:class:`CaptureQcPolicyError` naming the key, never a silent fallback.

The policy holds thresholds and switches only. Which streams each check reads is derived from what a session
records, by :func:`capture_config_for`.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from .capture_qc import CaptureQcConfig, PolicySource

__all__ = [
    "SHIPPED_POLICY_FILE",
    "CaptureQcPolicy",
    "CaptureQcPolicyError",
    "capture_config_for",
    "effective_mapping",
    "load_policy",
    "resolve_policy",
    "validate_section",
]

#: The documented defaults shipped with the package (package data, so an installed copy has it too).
SHIPPED_POLICY_FILE = Path(__file__).resolve().parents[1] / "config" / "data_check" / "data_check_config.yaml"

#: The one authority for every number the checks and this policy share.
_BUILT_IN = CaptureQcConfig()


class CaptureQcPolicyError(ValueError):
    """A defaults file or station section that cannot be used; the message names the offending key."""


@dataclass(frozen=True)
class CaptureQcPolicy:
    """Every switch and threshold of capture QC, resolved for one station. The defaults are the built-in values."""

    enabled: bool = True
    #: A take the checks mark bad is finalized in the quarantine folder instead of its session.
    quarantine: bool = True
    camera_min_fps_enabled: bool = True
    camera_min_fps_ratio: float = _BUILT_IN.camera_min_fps_ratio
    camera_frame_parity_enabled: bool = False
    camera_frame_parity_max_diff: int = _BUILT_IN.camera_parity_max_diff
    freeze_enabled: bool = True
    freeze_seconds: float = _BUILT_IN.freeze_seconds
    freeze_eps: float = _BUILT_IN.freeze_eps
    #: Gloves are recorded at this station: their streams are judged and the glove source must hold rows.
    gloves_expected: bool = False
    tracking_gap_seconds: float = _BUILT_IN.tracking_gap_seconds
    tracking_gap_marks_bad: bool = False
    max_dropped_frames: int = _BUILT_IN.max_dropped_frames
    drop_window_s: float = _BUILT_IN.drop_window_s
    flat_seconds: float = _BUILT_IN.flat_seconds
    flat_motion_eps: float = _BUILT_IN.flat_eps
    zero_pose_eps: float = _BUILT_IN.zero_pose_eps
    dead_stream_enabled: bool = True
    dead_std_eps: float = _BUILT_IN.dead_std_eps
    dead_frac_identical: float = _BUILT_IN.dead_frac_identical
    fps_deviation_pct: float = _BUILT_IN.fps_deviation_pct
    min_duration_s: float = 1.0
    max_duration_s: float = 600.0
    duration_marks_bad: bool = False
    resolution_enabled: bool = True
    #: Station section only: (camera, rate in Hz) replacing that camera's declared rate.
    camera_expected_fps: tuple[tuple[str, float], ...] = ()
    #: Where the values came from: the defaults file and the station's overrides. Not a threshold.
    source: PolicySource = PolicySource()


def _is_number(value: Any) -> bool:
    """A real number; a bool is not one, although Python counts it as an int."""
    return isinstance(value, int | float) and not isinstance(value, bool)


def _boolean(value: Any) -> bool:
    """A YAML boolean, never a number or string standing in for one."""
    if not isinstance(value, bool):
        raise ValueError("must be true or false")
    return value


def _positive(value: Any) -> float:
    """A finite number above zero."""
    if not _is_number(value) or not 0 < value < math.inf:
        raise ValueError("must be a finite number > 0")
    return float(value)


def _non_negative(value: Any) -> float:
    """A finite number at or above zero."""
    if not _is_number(value) or not 0 <= value < math.inf:
        raise ValueError("must be a finite number >= 0")
    return float(value)


def _ratio(value: Any) -> float:
    """A fraction above zero and at most one."""
    if not _is_number(value) or not 0 < value <= 1:
        raise ValueError("must be a number > 0 and <= 1")
    return float(value)


def _count(value: Any) -> int:
    """A whole number at or above zero."""
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError("must be an integer >= 0")
    return value


def _camera_rates(value: Any) -> tuple[tuple[str, float], ...]:
    """A mapping of camera name to its expected rate in Hz."""
    if not isinstance(value, Mapping) or not all(isinstance(name, str) and name for name in value):
        raise ValueError("must map camera names to rates in Hz")
    rates = []
    for name, rate in value.items():
        if not _is_number(rate) or not 0 < rate < math.inf:
            raise ValueError(f"rate for {name!r} must be a finite number > 0")
        rates.append((name, float(rate)))
    return tuple(rates)


#: Every key of the defaults file, by dotted path: the policy field it sets and the rule its value must meet.
_FILE_KEYS: dict[str, tuple[str, Callable[[Any], Any]]] = {
    "guardrails.enabled": ("enabled", _boolean),
    "guardrails.quarantine": ("quarantine", _boolean),
    "guardrails.camera_min_fps_enabled": ("camera_min_fps_enabled", _boolean),
    "guardrails.camera_min_fps_ratio": ("camera_min_fps_ratio", _ratio),
    "guardrails.camera_frame_parity_enabled": ("camera_frame_parity_enabled", _boolean),
    "guardrails.camera_frame_parity_max_diff": ("camera_frame_parity_max_diff", _count),
    "guardrails.freeze_enabled": ("freeze_enabled", _boolean),
    "guardrails.freeze_seconds": ("freeze_seconds", _positive),
    "guardrails.freeze_eps": ("freeze_eps", _positive),
    "guardrails.gloves_expected": ("gloves_expected", _boolean),
    "guardrails.tracking_gap_seconds": ("tracking_gap_seconds", _positive),
    "guardrails.tracking_gap_marks_bad": ("tracking_gap_marks_bad", _boolean),
    "guardrails.max_dropped_frames": ("max_dropped_frames", _count),
    "guardrails.drop_window_s": ("drop_window_s", _positive),
    "guardrails.flat_seconds": ("flat_seconds", _positive),
    "guardrails.flat_motion_eps": ("flat_motion_eps", _positive),
    "guardrails.zero_pose_eps": ("zero_pose_eps", _positive),
    "guardrails.dead_stream_enabled": ("dead_stream_enabled", _boolean),
    "guardrails.dead_std_eps": ("dead_std_eps", _positive),
    "guardrails.dead_frac_identical": ("dead_frac_identical", _ratio),
    "timestamp.fps_deviation_pct": ("fps_deviation_pct", _positive),
    "duration.default.min_duration_s": ("min_duration_s", _non_negative),
    "duration.default.max_duration_s": ("max_duration_s", _positive),
    "duration.marks_bad": ("duration_marks_bad", _boolean),
    "resolution.enabled": ("resolution_enabled", _boolean),
}
#: Keys a station section may add: they describe that station's cameras, so the shared defaults cannot hold them.
_STATION_KEYS: dict[str, tuple[str, Callable[[Any], Any]]] = {
    "guardrails.camera_expected_fps": ("camera_expected_fps", _camera_rates),
}
#: Dotted paths that are sections (mappings), not values.
_SECTIONS = frozenset(
    key.rsplit(".", depth)[0] for key in (*_FILE_KEYS, *_STATION_KEYS) for depth in range(1, key.count(".") + 1)
)


def _flatten(section: Any, prefix: str = "") -> dict[str, Any]:
    """A nested section as dotted key -> value, descending only into the known sections."""
    if not isinstance(section, Mapping):
        raise CaptureQcPolicyError(f"{prefix.rstrip('.') or 'the data-check configuration'} must be a mapping")
    flat: dict[str, Any] = {}
    for name, value in section.items():
        key = f"{prefix}{name}"
        if key in _SECTIONS:
            # An empty section is written as a bare key, which YAML reads as null.
            flat.update(_flatten({} if value is None else value, f"{key}."))
        else:
            flat[key] = value
    return flat


def validate_section(section: Any, *, station: bool) -> dict[str, Any]:
    """The values of a defaults mapping, or of a station's ``data_check`` section, by dotted key.

    Raises :class:`CaptureQcPolicyError` naming the first key that is unknown, of the wrong type or out of range.
    """
    known = {**_FILE_KEYS, **(_STATION_KEYS if station else {})}
    values: dict[str, Any] = {}
    for key, raw in _flatten(section).items():
        # A key nobody reads is refused, not ignored: a misspelt threshold would otherwise silently keep its
        # default while the file says something else.
        if key not in known:
            if key in _STATION_KEYS:
                raise CaptureQcPolicyError(f"{key} is allowed only in a station's data_check section")
            raise CaptureQcPolicyError(f"unknown key {key!r}")
        # Each rule returns the value in the type its field holds, or says what the value must be.
        try:
            values[key] = known[key][1](raw)
        except ValueError as exc:
            raise CaptureQcPolicyError(f"{key} {exc}, got {raw!r}") from None
    return values


def _apply(policy: CaptureQcPolicy, values: Mapping[str, Any]) -> CaptureQcPolicy:
    """``policy`` with the validated dotted-key ``values`` set on their fields."""
    known = {**_FILE_KEYS, **_STATION_KEYS}
    return replace(policy, **{known[key][0]: value for key, value in values.items()})


def resolve_policy(
    defaults: Any = None, station: Any = None, *, defaults_file: str = "", defaults_sha256: str = ""
) -> CaptureQcPolicy:
    """The policy from a parsed defaults mapping and a parsed station section, either of which may be absent.

    ``defaults_file`` and ``defaults_sha256`` name the file the defaults were read from, for the record kept with
    each take; a base name only, never a path.
    """
    # Each layer is validated on its own, so an error names the key in the file that holds it.
    file_values = validate_section(defaults, station=False) if defaults is not None else {}
    station_values = validate_section(station, station=True) if station is not None else {}
    # Built-in values, then the defaults file, then the station's section.
    policy = _apply(_apply(CaptureQcPolicy(), file_values), station_values)
    # Checked on the merged result: either file may move one bound past the other.
    if policy.min_duration_s >= policy.max_duration_s:
        raise CaptureQcPolicyError(
            f"duration.default.max_duration_s must be above min_duration_s, got {policy.max_duration_s!r} "
            f"with a minimum of {policy.min_duration_s!r}"
        )
    # What the station changed is kept by key, in a stable order, as part of the record stored with each take.
    overrides = tuple(sorted(station_values.items()))
    return replace(policy, source=PolicySource(defaults_file, defaults_sha256, overrides))


def _plain(value: Any) -> Any:
    """A validated value in the form it is reported in: camera rates as a name -> rate mapping."""
    return dict(value) if isinstance(value, tuple) else value


class _NoDuplicateKeys(yaml.SafeLoader):
    """A safe loader that refuses a repeated key instead of keeping the last one."""


def _mapping_without_duplicates(loader: yaml.SafeLoader, node: yaml.MappingNode) -> dict:
    """Build one mapping, raising on a key that appears twice: the earlier value would be dropped unseen."""
    mapping: dict = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        if key in mapping:
            raise CaptureQcPolicyError(f"duplicate key {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=True)
    return mapping


_NoDuplicateKeys.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping_without_duplicates)


def load_policy(defaults_path: Path | None = None, station: Any = None) -> CaptureQcPolicy:
    """Read the defaults file (the shipped one when none is named) and merge a station's section over it.

    Raises :class:`CaptureQcPolicyError` when the file cannot be read or parsed, or a key is refused.
    """
    path = SHIPPED_POLICY_FILE if defaults_path is None else Path(defaults_path)
    try:
        raw = path.read_bytes()
        # An empty file is a valid one that sets nothing.
        defaults = yaml.load(raw.decode("utf-8"), Loader=_NoDuplicateKeys) or {}  # noqa: S506 - a SafeLoader
    except (OSError, UnicodeDecodeError, yaml.YAMLError, TypeError) as exc:
        # A TypeError is an unhashable mapping key, which the duplicate check trips over.
        raise CaptureQcPolicyError(f"data-check file {path.name} cannot be read: {exc}") from exc
    return resolve_policy(
        defaults, station, defaults_file=path.name, defaults_sha256=hashlib.sha256(raw).hexdigest()
    )


def effective_mapping(policy: CaptureQcPolicy) -> dict[str, Any]:
    """The policy in the shape of the defaults file, so a reader can compare the two key by key."""
    nested: dict[str, Any] = {}
    for key, (field_name, _rule) in {**_FILE_KEYS, **_STATION_KEYS}.items():
        # Rebuild the file's nesting from the dotted key, creating each section on first use.
        *sections, name = key.split(".")
        target = nested
        for section in sections:
            target = target.setdefault(section, {})
        target[name] = _plain(getattr(policy, field_name))
    return nested


def capture_config_for(
    policy: CaptureQcPolicy,
    cameras: Sequence[str],
    tracking_streams: Sequence[tuple[str, str]],
    glove_streams: Sequence[tuple[str, str]] = (),
) -> CaptureQcConfig | None:
    """The checks one session runs: the policy's thresholds over the cameras and pose streams it records.

    ``tracking_streams`` are always judged; ``glove_streams`` only where the station expects gloves, because a
    station without them records no glove row. None when the policy switches capture QC off.
    """
    if not policy.enabled:
        return None
    overrides = dict(policy.camera_expected_fps)
    # A rate for a camera this session does not record is passed on, so the service refuses it by name at open
    # instead of the override silently applying to nothing.
    rates = [(name, overrides.get(name)) for name in cameras]
    rates += [(name, fps) for name, fps in overrides.items() if name not in cameras]
    streams = tuple(tracking_streams) + (tuple(glove_streams) if policy.gloves_expected else ())
    return CaptureQcConfig(
        camera_expected_fps=tuple(rates),
        camera_min_fps_enabled=policy.camera_min_fps_enabled,
        camera_min_fps_ratio=policy.camera_min_fps_ratio,
        # Parity compares cameras with each other, so it needs two.
        camera_parity=tuple(cameras) if policy.camera_frame_parity_enabled and len(cameras) >= 2 else (),
        camera_parity_max_diff=policy.camera_frame_parity_max_diff,
        pose_streams=streams,
        freeze_enabled=policy.freeze_enabled,
        freeze_seconds=policy.freeze_seconds,
        freeze_eps=policy.freeze_eps,
        tracking_gap_sources=tuple(dict.fromkeys(source for source, _ in streams)),
        tracking_gap_seconds=policy.tracking_gap_seconds,
        tracking_gap_marks_bad=policy.tracking_gap_marks_bad,
        flat_seconds=policy.flat_seconds,
        flat_eps=policy.flat_motion_eps,
        zero_pose_eps=policy.zero_pose_eps,
        dead_stream_enabled=policy.dead_stream_enabled,
        dead_std_eps=policy.dead_std_eps,
        dead_frac_identical=policy.dead_frac_identical,
        max_dropped_frames=policy.max_dropped_frames,
        drop_window_s=policy.drop_window_s,
        fps_deviation_pct=policy.fps_deviation_pct,
        duration_limits_s=(policy.min_duration_s, policy.max_duration_s),
        duration_marks_bad=policy.duration_marks_bad,
        camera_expected_size=tuple((name, None) for name in cameras) if policy.resolution_enabled else (),
        source=policy.source,
    )
