# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Time alignment of a recorded episode, producing the aligned-dataset arrays downstream consumers read.

The recorded sources are resampled onto one camera's frame times (the index source). The rules are fixed by the
aligned dataset format and are implemented exactly as stated, because consumers read the result by array name and
expect these values:

* a camera's picture can be older than its recorded time says by a measured lag; the lag comes off every
  camera's times first, so a picture is paired with the tracking of the moment it shows, and a camera's times
  in the rules below are its times with the lag taken off;
* the valid range runs from the latest first time to the earliest last time over all sources; an index frame is
  kept when it is in that range and on the downsampling stride (``valid_indices``, ``valid_timestamps``);
* a camera other than the index source contributes the position of its frame nearest each kept time
  (``aligned_frame_indices``), found by one forward walk, so the earlier frame wins a tie and a frame may serve
  two kept times;
* the index source's own fields are only filtered by ``valid_indices``; every other source's fields are
  interpolated at the kept times by their declared rule, written as ``<field>_interp``: ``pose`` (4x4
  transforms: linear position, slerp rotation), ``linear`` (element-wise, also used for a 4x4 field with extra
  leading dimensions), ``present`` (``linear``, but the nearest sample where one neighbour is all zero, the
  mark of a sample that was not reported), ``quaternion`` (``[w, x, y, z]`` quaternions: each along the shorter
  arc at unit length, and the nearest sample's where one neighbour is zero) or ``nearest`` (the value at the
  nearest sample); ``raw`` fields are not resampled.

There is no file access here. The times passed in are each source's recorded capture time; the only adjustment
made to them is the camera lag the caller passes, which is zero unless the caller knows one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy import interpolate
from scipy.spatial import transform as st

__all__ = [
    "AlignedEpisode",
    "AlignedSource",
    "AlignmentError",
    "FRAME_FIELD_RULES",
    "FieldRule",
    "InsufficientSamplesError",
    "align_episode",
    "find_nearest_timestamp_indices",
    "interpolate_field",
    "check_continuity",
    "qualified_sources",
    "source_rules",
]

#: How one field is resampled onto the kept times.
FieldRule = Literal["pose", "linear", "present", "quaternion", "nearest", "raw"]
#: The ``[w, x, y, z]`` quaternion of no rotation.
_IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


class AlignmentError(ValueError):
    """The episode cannot be aligned: bad input, or no frame of the index source in the common range."""


class InsufficientSamplesError(AlignmentError):
    """Fewer than two samples with strictly increasing times remain, so nothing can be interpolated."""


def qualified_sources(timing: Mapping[str, object] | None, sources: Sequence[str]) -> dict[str, bool]:
    """Which sources' recorded times are qualified event times, from an episode's ``timing`` attribute.

    ``timing["event_time"][source]["qualified"]`` is the recorded statement, per source, of whether its saved time
    is a qualified event time (a sensor's capture event, or a device measurement time). Only a literal True counts;
    a source the attribute does not list, an entry without it, or no attribute at all is False. A clock mapping
    says which clock a time is on, not what it measures, so it is never taken as qualification. A configured
    latency estimate is applied when the sample is recorded and marked in this attribute; it is not applied here.
    """
    event_time = (timing or {}).get("event_time")
    entries = event_time if isinstance(event_time, Mapping) else {}
    # Fail closed: anything but an explicit True is not qualified.
    return {
        name: isinstance(entries.get(name), Mapping) and entries[name].get("qualified") is True for name in sources
    }


def _complete(entry: Mapping[str, object], rows: int | None) -> bool:
    """Whether a source's evidence has its initial identity and a well-formed list of break rows."""
    identity, breaks = entry.get("identity"), entry.get("breaks")
    if not isinstance(identity, (str, int)) or isinstance(identity, bool) or not isinstance(breaks, list):
        return False
    # A break is a row index: a non-negative integer, and a row the source actually has.
    return all(
        isinstance(b, int) and not isinstance(b, bool) and b >= 0 and (rows is None or b < rows) for b in breaks
    )


#: Continuity scopes that vouch for a source being one unbroken stretch. A clock mapping's epoch covers the
#: publisher's times; ``host_clock`` is a source stamped on the recording host's own clock, covering its host
#: poll and connection but not the device behind it. A transport session alone is not accepted.
ACCEPTED_CONTINUITY_SCOPES = ("clock_mapping", "host_clock")


def check_continuity(
    continuity: Mapping[str, Mapping[str, object]] | None,
    sources: Sequence[str],
    rows: Mapping[str, int] | None = None,
) -> list[str]:
    """Why the recorded continuity evidence does not allow aligning ``sources``; empty means it does.

    ``continuity`` is the per-source evidence stored with the episode (None when the episode recorded none). A
    source is refused when there is no evidence for it, the evidence is incomplete, its scope is not one that
    vouches for the source, or it records a break: interpolating across a restart would produce values the
    sensor never reported. Nothing here defaults to clean: the initial identity and an explicit list of break rows
    must both be present and well formed, and with ``rows`` (the written row count per source) every break must be
    a row of the source.
    """
    if continuity is None:
        return ["no continuity evidence was recorded for this episode"]
    problems: list[str] = []
    for name in sources:
        entry = continuity.get(name)
        if not isinstance(entry, Mapping):
            problems.append(f"{name}: no continuity evidence")
        elif entry.get("known") is not True:
            problems.append(f"{name}: continuity is unknown")
        elif entry.get("scope") not in ACCEPTED_CONTINUITY_SCOPES:
            problems.append(
                f"{name}: its continuity evidence ({entry.get('scope')!r}) does not cover the source itself"
            )
        elif not _complete(entry, None if rows is None else rows.get(name)):
            problems.append(f"{name}: continuity evidence is incomplete or malformed")
        elif entry["breaks"]:
            problems.append(f"{name}: has a restart inside the episode (rows {list(entry['breaks'])})")
    return problems


def find_nearest_timestamp_indices(source_times: np.ndarray, target_times: np.ndarray) -> np.ndarray:
    """Position in ``source_times`` of the sample nearest each target, by one forward walk.

    Both arrays are sorted. The walk only moves forward, and advances only when the next sample is strictly closer,
    so a tie keeps the earlier sample and one sample can be nearest to several targets.
    """
    m, n = len(source_times), len(target_times)
    indices = np.empty(n, dtype=int)
    j = 0
    for i in range(n):
        # Move on only for a strictly closer sample; equal distance stays on the earlier one.
        while j < m - 1 and abs(source_times[j + 1] - target_times[i]) < abs(source_times[j] - target_times[i]):
            j += 1
        indices[i] = j
    return indices


def _clean(times: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop each sample whose time is not later than the sample before it, as recorded."""
    drop = [i for i in range(1, len(times)) if times[i] <= times[i - 1]]
    if drop:
        times, values = np.delete(times, drop), np.delete(values, drop, axis=0)
    # An interpolator needs two distinct times to span anything.
    if len(times) < 2:
        raise InsufficientSamplesError(
            f"interpolation needs at least 2 samples with strictly increasing times; {len(times)} remain"
        )
    return times, values


def _linear(times: np.ndarray, values: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Element-wise linear interpolation along the first axis; targets outside the sample range are an error."""
    times, values = _clean(times, values)
    return interpolate.interp1d(times, values, kind="linear", axis=0)(targets)


def _reported(values: np.ndarray) -> np.ndarray:
    """Which entries along the last axis hold a value: a recorder writes exact zeros for what was not reported,
    so anything else is one."""
    return values.any(axis=-1)


def _present(times: np.ndarray, values: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Element-wise linear between two samples that are both reported or both all zero (absent); where only
    one is reported, the nearest sample, since a blend of an absent sample and a reported one is neither."""
    times, values = _clean(times, values)
    out = interpolate.interp1d(times, values, kind="linear", axis=0)(targets)
    reported = _reported(values.reshape(len(values), -1))
    after = np.clip(np.searchsorted(times, targets), 1, len(times) - 1)
    mixed = reported[after - 1] != reported[after]
    out[mixed] = values[find_nearest_timestamp_indices(times, targets)][mixed]
    return out


def _slerp_unit(first: np.ndarray, second: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Unit quaternions ``weight`` of the way from ``first`` to ``second`` along the shorter arc; both are unit
    quaternions along the last axis."""
    # q and -q are one rotation, and a glove reports either: the nearer of the two is the shorter arc.
    second = np.where((first * second).sum(axis=-1, keepdims=True) < 0.0, -second, second)
    angle = np.arccos(np.clip((first * second).sum(axis=-1, keepdims=True), -1.0, 1.0))
    # Too small an angle to divide by its sine: the chord is the arc there.
    small = np.sin(angle) < 1e-9
    sine = np.where(small, 1.0, np.sin(angle))
    out = (
        np.where(small, 1.0 - weight, np.sin((1.0 - weight) * angle) / sine) * first
        + np.where(small, weight, np.sin(weight * angle) / sine) * second
    )
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def _quaternion(times: np.ndarray, values: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Rows of ``[w, x, y, z]`` quaternions, flat or stacked: each turns along the shorter arc between its two
    neighbours and has unit length. Where either neighbour is zero (not reported) it is the nearest sample's.
    Targets outside the sample range are an error."""
    times, values = _clean(times, values)
    targets = np.asarray(targets, dtype=np.float64)
    if np.any((targets < times[0]) | (targets > times[-1])):
        raise ValueError("a target time lies outside the range of the samples")
    stack = np.asarray(values, dtype=np.float64).reshape(len(values), -1, 4)
    reported = _reported(stack)[..., None]
    # Scaled by the largest element first, so that no length under- or overflows on its way to one. An
    # unreported quaternion stands in as the identity, which keeps the blend finite until it is replaced.
    unit = np.where(
        reported, stack / np.where(reported, np.abs(stack).max(axis=-1, keepdims=True), 1.0), _IDENTITY
    )
    unit /= np.linalg.norm(unit, axis=-1, keepdims=True)
    # The two samples either side of each target, and how far between them it lies.
    after = np.clip(np.searchsorted(times, targets), 1, len(times) - 1)
    weight = ((targets - times[after - 1]) / (times[after] - times[after - 1]))[:, None, None]
    out = _slerp_unit(unit[after - 1], unit[after], weight)
    # A blend of a sensor that reported and one that did not is neither: such a slot is copied, as recorded.
    mixed = ~(reported[after - 1] & reported[after])[..., 0]
    out[mixed] = stack[find_nearest_timestamp_indices(times, targets)][mixed]
    return out.reshape(len(targets), *values.shape[1:])


def _pose(times: np.ndarray, values: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Rigid transforms ``(N, 4, 4)``: linear position and slerp rotation, with a bottom row of [0, 0, 0, 1]."""
    times, values = _clean(times, values)
    positions = interpolate.interp1d(times, values[:, :3, 3], kind="linear", axis=0)(targets)
    rotations = st.Slerp(times, st.Rotation.from_matrix(values[:, :3, :3]))(targets).as_matrix()
    out = np.zeros((len(targets), 4, 4))
    out[:, :3, :3], out[:, :3, 3], out[:, 3, 3] = rotations, positions, 1.0
    return out


def interpolate_field(
    rule: FieldRule, times: np.ndarray, values: np.ndarray, targets: np.ndarray
) -> np.ndarray | None:
    """One field resampled at ``targets``; None for a ``raw`` field, which is not resampled.

    A ``pose`` field that is not a plain ``(N, 4, 4)`` array is interpolated linearly instead, element by element.
    Targets outside the range of ``times`` are an error (they cannot occur for the kept times of an alignment).
    """
    times, values = np.asarray(times, dtype=np.float64), np.asarray(values)
    if rule == "raw":
        return None
    if rule == "nearest":
        return values[find_nearest_timestamp_indices(times, targets)]
    # A pose rule only applies to a plain stack of transforms; any other shape falls back to element-wise.
    if rule == "pose" and values.ndim == 3 and values.shape[1:] == (4, 4):
        return _pose(times, values, targets)
    if rule in ("pose", "linear"):
        return _linear(times, values, targets)
    if rule == "present":
        return _present(times, values, targets)
    if rule == "quaternion":
        return _quaternion(times, values, targets)
    raise AlignmentError(f"unknown field rule {rule!r}")


@dataclass(frozen=True)
class AlignedSource:
    """What the alignment adds for one source."""

    #: For a camera: positions of the frames matched to the kept times (the index source's own kept positions).
    aligned_frame_indices: np.ndarray | None = None
    #: ``<field>`` -> values at the kept times; written as ``<field>_interp``.
    interpolated: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class AlignedEpisode:
    """The result of aligning one episode."""

    index_source: str
    #: Boolean mask over the index source's frames: in the valid range and on the downsampling stride.
    valid_indices: np.ndarray
    #: The index source's times at the kept frames, less the camera lag when the index source is a camera.
    valid_timestamps: np.ndarray
    #: The valid range that was used, as (first, last).
    valid_range: tuple[float, float]
    sources: dict[str, AlignedSource]
    #: Seconds taken off every camera's recorded times before anything was paired.
    camera_lag_s: float = 0.0
    #: Seconds taken off single cameras' recorded times beyond that, by camera; a camera not named had none.
    camera_offsets_s: dict[str, float] = field(default_factory=dict)


#: How each field of a frame type is resampled when an episode is time aligned. A session's config.yaml names the
#: frame type of each source. Head and controller poses are rigid transforms (slerp); the glove's transform stacks
#: are interpolated element-wise, so their shape never selects slerp, and neither a hand's stack nor a sensor
#: stack is ever blended with an unreported (all-zero) one, whether it is recorded as transforms, as positions
#: or as quaternions; triggers and sensor values are continuous;
#: a count is the nearest sample's; buttons and flags are not resampled, so they are absent here (raw).
FRAME_FIELD_RULES: dict[str, dict[str, FieldRule]] = {
    "RGBCameraFrame": {"pose": "pose"},
    "NumericFrame": {},
    "PicoTrackingFrame": {
        "head_pose": "pose",
        "left_pose": "pose",
        "right_pose": "pose",
        "left_trigger": "linear",
        "right_trigger": "linear",
    },
    "ManusFrame": {
        **{
            f"{side}_{kind}": "present"
            for side in ("left", "right")
            for kind in ("hand_pose", "sensor_pose", "sensor_position")
        },
        **{f"{side}_sensor_orientation": "quaternion" for side in ("left", "right")},
        **{f"{side}_sensor_rotation": "linear" for side in ("left", "right")},
        **{f"{side}_sensor_count": "nearest" for side in ("left", "right")},
    },
}


def source_rules(config: Mapping[str, object]) -> dict[str, dict[str, FieldRule]]:
    """Each declared source's field rules, from the source declarations in a session's ``config.yaml``.

    A source declares its ``frame_type``; one that declares none takes the session's default for its kind. A frame
    type with no known rules is an error, since silently resampling nothing would write an aligned episode that
    looks complete and is not.
    """
    recording = config.get("recording")
    defaults = {
        "video_sources": (recording or {}).get("video_frame_type", "RGBCameraFrame")
        if isinstance(recording, Mapping)
        else "RGBCameraFrame",
        "numeric_sources": (recording or {}).get("numeric_frame_type", "NumericFrame")
        if isinstance(recording, Mapping)
        else "NumericFrame",
    }
    rules: dict[str, dict[str, FieldRule]] = {}
    for section, default in defaults.items():
        entries = config.get(section)
        # An absent or malformed section declares no sources.
        for entry in entries if isinstance(entries, (list, tuple)) else []:
            if not isinstance(entry, Mapping) or not isinstance(entry.get("name"), str):
                raise AlignmentError(f"{section}: every source needs a name")
            frame_type = entry.get("frame_type", default)
            if frame_type not in FRAME_FIELD_RULES:
                raise AlignmentError(f"{entry['name']}: no alignment rules for frame type {frame_type!r}")
            rules[entry["name"]] = dict(FRAME_FIELD_RULES[frame_type])
    return rules


def _check_inputs(
    index_source: str,
    times: Mapping[str, np.ndarray],
    downsample: int,
    camera_lag_s: float,
    camera_offsets_s: Mapping[str, float],
) -> None:
    """Refuse input that cannot be aligned: a missing index source, a bad stride, a lag or an offset that is
    no number of seconds, or unusable times."""
    if index_source not in times:
        raise AlignmentError(f"the index source {index_source!r} has no times")
    if downsample < 1:
        raise AlignmentError("downsample must be at least 1")
    # A lag that is not finite would turn every camera time into one no range contains.
    if not np.isfinite(camera_lag_s) or not all(np.isfinite(offset) for offset in camera_offsets_s.values()):
        raise AlignmentError("the camera lag must be a finite number of seconds")
    for name, source_times in times.items():
        arr = np.asarray(source_times)
        # The forward walk and the range logic assume sorted, finite times.
        if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
            raise AlignmentError(f"{name}: needs a non-empty list of finite times")
        if np.any(np.diff(arr) < 0):
            raise AlignmentError(f"{name}: times go backwards")


def align_episode(
    index_source: str,
    times: Mapping[str, np.ndarray],
    cameras: Sequence[str],
    fields: Mapping[str, Mapping[str, np.ndarray]],
    rules: Mapping[str, Mapping[str, FieldRule]],
    *,
    downsample: int = 1,
    camera_lag_s: float = 0.0,
    camera_offsets_s: Mapping[str, float] | None = None,
) -> AlignedEpisode:
    """Align every source in ``times`` onto ``index_source``.

    ``times`` maps each source to its recorded times (sorted, finite); ``cameras`` names the sources that are
    cameras; ``fields[source][name]`` are a source's arrays and ``rules[source][name]`` how each is resampled (a
    field with no rule is not resampled). ``camera_lag_s`` is how much older every camera's picture is than
    its recorded time says, against the other sources' times: it is taken off the cameras' times before
    anything is paired, so ``valid_timestamps`` of a camera index are its recorded times less the lag.
    ``camera_offsets_s`` names cameras whose pictures are older by that many seconds more (fewer, when
    negative) than the other cameras'; it is taken off those cameras' times as well. Raises
    ``AlignmentError`` if the index source has no frame in the valid range, so an alignment is never an empty
    success.
    """
    # Only a camera of the episode has an offset; one named for anything else changes nothing.
    offsets = {name: float(offset) for name, offset in (camera_offsets_s or {}).items() if name in cameras}
    _check_inputs(index_source, times, downsample, camera_lag_s, offsets)
    # Taking off a lag of zero leaves a time as it is to the last bit, so an episode with no lag is untouched.
    times = {
        name: np.asarray(recorded, dtype=np.float64)
        - ((camera_lag_s + offsets.get(name, 0.0)) if name in cameras else 0.0)
        for name, recorded in times.items()
    }
    index_times = times[index_source]

    # The valid range: every source has data on both sides of a kept time.
    lo = max(float(np.min(t)) for t in times.values())
    hi = min(float(np.max(t)) for t in times.values())
    in_range = (index_times >= lo) & (index_times <= hi)
    # Downsampling keeps every n-th index frame, counted from the first frame (not from the first kept one).
    stride = np.zeros_like(in_range, dtype=bool)
    stride[::downsample] = True
    valid = in_range & stride
    kept = index_times[valid]
    if kept.size == 0:
        raise AlignmentError(f"no frame of {index_source!r} is in the common range [{lo}, {hi}]")

    sources: dict[str, AlignedSource] = {}
    for name, source_times in times.items():
        interpolated: dict[str, np.ndarray] = {}
        for field_name, rule in rules.get(name, {}).items():
            # A rule for a field that was not recorded, or a raw field, adds nothing.
            if field_name not in fields.get(name, {}) or rule == "raw":
                continue
            values = np.asarray(fields[name][field_name])
            if name == index_source:
                # The index source already sits on the kept times: only filter it.
                interpolated[field_name] = values[valid]
            else:
                interpolated[field_name] = interpolate_field(rule, source_times, values, kept)
        frames = None
        if name in cameras:
            frames = (
                np.flatnonzero(valid)
                if name == index_source
                else find_nearest_timestamp_indices(source_times, kept)
            )
        sources[name] = AlignedSource(frames, interpolated)
    return AlignedEpisode(index_source, valid, kept, (lo, hi), sources, float(camera_lag_s), offsets)
