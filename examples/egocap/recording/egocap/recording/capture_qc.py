# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Capture-quality checks over a sealed, recorded episode, and the keep/flag/reject decision they imply.

This is separate from ``dataset_check`` (storage integrity: is the episode structurally valid?). Here the
question is whether the capture itself was good enough, judged only from the recorded timestamps and values.
Each check is opt-in: it runs only for the streams the configuration declares, and a declaration that does not
match the recorded sources is a configuration error before recording, never a silent skip.

Gates that reject the take (a camera problem):

* ``camera_min_fps``: two questions about each camera, both asking the same share (``camera_min_fps_ratio``) of
  its expected record rate. Its average rate over its own frames, when they span ``MIN_RATE_INTERVALS`` frame
  intervals. And, in a take that lasted, how many frames it recorded against how many a take of that length
  holds: :func:`frames_needed` has the formula and its reason. A camera that covered a fraction of the take
  fails, however good its rate while it ran; a short gap at either end of a take costs the frames it is worth
  and no more. A take too short for either question is not judged: the advisory ``camera_rate_measurable`` says
  so, and the take's length is the duration check's to judge.
* ``camera_frame_parity`` (opt-in): the listed cameras' frame counts may differ by at most a configured amount.

Gates that keep the data but flag the episode bad (a tracking problem):

* ``sustained_freeze``: a pose stream whose per-frame change stays at or below ``freeze_eps`` for at least
  ``freeze_seconds``.
* ``avatar_hand_liveness``: each hand of an Avatar glove needs at least ``avatar_min_states`` rows and a stream
  that is not frozen for the whole episode (a dead or disconnected glove).
* ``pico_body_joints``: Pico full-body tracking must have the expected shape, finite values, and no more than the
  allowed invalid or all-identity frames.

* ``tracking_gap`` (when ``tracking_gap_marks_bad``): a tracking source with no row for at least
  ``tracking_gap_seconds``, or with fewer than two rows. A source that omits rows while its device is untracked
  shows a dropout this way; the freeze check cannot see it. A row kept with a judged joint stack all zero (a
  glove that still reports its sensors while a wrist is untracked) is such an omitted row: the time it covers
  is a gap of its source, and to the checks of that one stream it is no pose that held still or was zeroed.
  The source's other streams are judged on that row as on any other. A single transform that is zero is not
  such a row: it is a pose, and held still it is a freeze. A take in which a required source has no row with
  a pose at all never reaches these checks: the integrity check rejects it (``QcConfig.posed_rows``).
* ``duration`` (when ``duration_marks_bad``): the take's length outside ``duration_limits_s``.

Advisory (typed results and warnings only, never deciding): ``flat_motion``, ``dead_stream``, ``zero_pose``,
``frame_drops``, ``camera_rate_measurable``, ``camera_fps_deviation`` and ``resolution``, plus
``tracking_gap_warning`` and
``duration_warning``, which are the two checks above when they do not mark the take bad. :func:`decide` tells a
gate from an advisory by the result name alone, so the stored report says which one each was.

Nothing here imports capture, acquisition or device code.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import zarr

from .capture_measure import (
    INTERVAL_TOLERANCE,
    average_fps,
    covers_intervals,
    longest_gap_seconds,
    longest_still_seconds,
    pico_body_problem,
    rate_measurable,
    rows_without_pose,
    stream_liveness,
    total_frame_drops,
    video_frame_size,
    windowed_frame_drops,
    zeroed_pose_rows,
)
from .dataset_check import CheckResult, Outcome, QualityReport, report_to_dict
from .episode_layout import (
    FINALIZATION_KEEP,
    FINALIZATION_QUARANTINE,
    FINALIZATION_REMOVE,
    FINALIZATION_RETAIN,
)
from .episode_store import FieldSpec, NumericSourceSpec, VideoSourceSpec

__all__ = [
    "ALGORITHM_VERSION",
    "CaptureQcConfig",
    "PicoBodyConfig",
    "PolicySource",
    "QcDecision",
    "advisory_results",
    "check_capture_quality",
    "with_synthetic_gate",
    "decide",
    "deciding_results",
    "finalization_for",
    "frames_needed",
    "policy_to_dict",
    "quality_attributes",
]

#: Bump when a check's measurement or decision rule changes, so a stored decision names the rules that made it.
ALGORITHM_VERSION = 5

CAMERA_MIN_FPS = "camera_min_fps"
CAMERA_FRAME_PARITY = "camera_frame_parity"
SUSTAINED_FREEZE = "sustained_freeze"
AVATAR_HAND_LIVENESS = "avatar_hand_liveness"
PICO_BODY_JOINTS = "pico_body_joints"
TRACKING_GAP = "tracking_gap"
DURATION = "duration"
SYNTHETIC_CAPTURE = "synthetic_capture"
FLAT_MOTION = "flat_motion"
DEAD_STREAM = "dead_stream"
ZERO_POSE = "zero_pose"
FRAME_DROPS = "frame_drops"
CAMERA_FPS_DEVIATION = "camera_fps_deviation"
CAMERA_RATE_MEASURABLE = "camera_rate_measurable"
RESOLUTION = "resolution"
#: The names the two switchable checks report under while they only warn, so :func:`decide` leaves them out.
TRACKING_GAP_WARNING = "tracking_gap_warning"
DURATION_WARNING = "duration_warning"
#: Result-name prefixes that decide the outcome, by what a failure means.
CAMERA_GATES = (CAMERA_MIN_FPS, CAMERA_FRAME_PARITY)
TRACKING_GATES = (SUSTAINED_FREEZE, AVATAR_HAND_LIVENESS, PICO_BODY_JOINTS, TRACKING_GAP)
#: Every gate whose failure keeps the take and marks it bad: the tracking gates and the take's length.
BAD_GATES = (*TRACKING_GATES, DURATION, SYNTHETIC_CAPTURE)

#: The shortest camera span, in frame intervals at the expected rate, over which an average rate is judged. Over
#: ten intervals one dropped frame costs a tenth of the average, which the default minimum of 0.86 allows; over
#: seven or fewer it alone would reject the take. The edge is exact to ``capture_measure.INTERVAL_TOLERANCE``.
MIN_RATE_INTERVALS = 10
#: The frame intervals of a take that a healthy camera may not cover: its first frame comes up to one interval
#: after the take's first sample, its last up to one before the take's last, and a frame can be a little late.
#: :func:`frames_needed` takes them off the take's length before it asks for the camera's share.
CAMERA_PHASE_INTERVALS = 3


def frames_needed(take_seconds: float, expected_fps: float, ratio: float) -> tuple[float, float] | None:
    """How many frames a take of this length holds at a camera's expected rate, and how many of them the camera
    must have recorded: ``(full, needed)``. None for a take too short to ask.

    The whole of the coverage question is here::

        full   = expected_fps x take_seconds
        needed = ratio x (full - CAMERA_PHASE_INTERVALS)

    and a camera has covered the take when it recorded ``needed`` frames or more, to within
    ``capture_measure.INTERVAL_TOLERANCE`` of a frame.

    ``take_seconds`` is the longest span of any one source of the take, so ``full`` is one frame per interval
    for as long as anything was recorded. A healthy camera does not cover all of that (see
    ``CAMERA_PHASE_INTERVALS``), so those intervals come off first. ``ratio`` is the share the rate rule asks
    (``camera_min_fps_ratio``): a camera may lose to the ends of a take what it may lose inside it, and no more.
    Counting frames instead of asking where they lie has no edge to fall off: one frame fewer is one frame
    fewer, whether the camera started late, stopped early or ran for a third of the take.

    The question is asked of a take of ``MIN_RATE_INTERVALS + CAMERA_PHASE_INTERVALS`` intervals or more. Below
    that the intervals taken off are too large a part of the take for a count to tell a healthy camera from a
    starved one.
    """
    if not covers_intervals(take_seconds, expected_fps, MIN_RATE_INTERVALS + CAMERA_PHASE_INTERVALS):
        return None
    full = expected_fps * take_seconds
    return full, ratio * (full - CAMERA_PHASE_INTERVALS)


#: The native Avatar glove streams per hand; a hand is alive if any one of them is not frozen.
AVATAR_HAND_STREAMS = {
    "left": ("left_hand_keypoints", "left_hand_joints_robot"),
    "right": ("right_hand_keypoints", "right_hand_joints_robot"),
}


class QcDecision(Enum):
    """What capture quality means for the take (not storage integrity, not the service disposition)."""

    PASSED = "PASSED"  # capture checks ran and found no fatal problem (advisories may remain as warnings)
    SKIPPED = "SKIPPED"  # nothing was measured: capture QC is not configured, or the integrity check failed first
    ERROR = "ERROR"  # a gate could not run: the service retains the take for recovery, never as unflagged data
    FLAGGED_BAD = "FLAGGED_BAD"  # measured fatal tracking problem: the data is kept but marked bad
    REJECTED_CAMERA = "REJECTED_CAMERA"  # measured camera failure: the take is rejected


@dataclass(frozen=True)
class PicoBodyConfig:
    """Pico full-body tracking: where it is recorded and how much invalid or all-identity data is tolerated."""

    source: str = "pico_controller"
    field: str = "body_joints_pose"  # float (T, 24, 4, 4)
    valid_field: str | None = "body_joints_valid"  # per-frame validity, or None when the device records none
    max_invalid_frames: int = 0
    max_identity_frames: int = 0
    identity_atol: float = 1e-6


@dataclass(frozen=True)
class PolicySource:
    """Where a policy's values came from, kept with each take so it names the documented file behind them.

    The defaults file by base name and SHA-256 (never a path), and the station's overrides by dotted key. It is a
    record, not a rule: it changes no decision.
    """

    defaults_file: str = ""
    defaults_sha256: str = ""
    station_overrides: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class CaptureQcConfig:
    """Thresholds and the streams each check reads.

    The defaults are the built-in values that ``data_check_config.yaml`` documents: a camera must
    average at least 0.86 of its record rate (51.6 Hz at 60 Hz), a pose may be
    still for at most 1.0 s (``1e-6`` tolerance), and 2.0 s at ``1e-3`` is a flat-motion advisory. A failed camera
    gate deletes the take, so a different ratio is a deliberate choice, not a default.
    """

    # (video source, expected record rate in Hz); None means the source's own configured fps (see ``resolved``)
    camera_expected_fps: tuple[tuple[str, float | None], ...] = ()
    # False leaves the cameras' rates measured by the advisories only: no take is rejected for its rate.
    camera_min_fps_enabled: bool = True
    camera_min_fps_ratio: float = 0.86
    # Cameras whose frame counts must agree (opt-in; at least two). Off by default for the same reason it is off in
    # the native configuration: a camera with a hardware ceiling a little under its nominal rate (about 57-58 Hz
    # against 60) fails every take longer than about 20 s, and this gate rejects (removes) the take.
    camera_parity: tuple[str, ...] = ()
    camera_parity_max_diff: int = 50
    # (numeric source, float field) read by the freeze gate and by the flat-motion, dead-stream and zero-pose
    # advisories
    pose_streams: tuple[tuple[str, str], ...] = ()
    # False leaves the pose streams to the advisories only: no take is marked bad for a frozen stream.
    freeze_enabled: bool = True
    freeze_seconds: float = 1.0
    freeze_eps: float = 1e-6
    # Numeric sources whose longest time without a row is measured; a warning unless tracking_gap_marks_bad.
    tracking_gap_sources: tuple[str, ...] = ()
    tracking_gap_seconds: float = 1.0
    tracking_gap_marks_bad: bool = False
    flat_seconds: float = 2.0
    flat_eps: float = 1e-3
    zero_pose_eps: float = 1e-4  # advisory: a pose block whose largest absolute value is below this is zeroed
    avatar_hand_sources: tuple[str, ...] = ()  # numeric sources that record an Avatar glove's hand streams
    avatar_min_states: int = 2
    dead_stream_enabled: bool = True  # advisory, per pose stream
    dead_std_eps: float = 1e-6
    dead_frac_identical: float = 0.95
    pico_body: PicoBodyConfig | None = None
    max_dropped_frames: int = 6  # advisory: per camera in camera_expected_fps, within any drop_window_s
    drop_window_s: float = 2.0
    # Advisory: a camera whose average rate is this far, in percent, above or below its expected rate. It is what
    # catches a rate declared too low, which the one-sided minimum cannot.
    fps_deviation_pct: float = 10.0
    # (shortest, longest) take in seconds, or None for no check; a warning unless duration_marks_bad.
    duration_limits_s: tuple[float, float] | None = None
    duration_marks_bad: bool = False
    # Advisory: (video source, (width, height) its encoded file must have); None means the source's own size.
    camera_expected_size: tuple[tuple[str, tuple[int, int] | None], ...] = ()
    source: PolicySource = PolicySource()

    def resolved(self, video: tuple[VideoSourceSpec, ...]) -> CaptureQcConfig:
        """This policy with every default camera rate and size replaced by that source's own configured value.

        An unknown camera keeps its ``None`` so :meth:`problems` reports it. The service resolves once, so the
        policy stored with a take (and the configuration digest) always holds concrete values.
        """
        own = {v.name: v for v in video}
        rates = tuple(
            (name, own[name].fps if fps is None and name in own else fps) for name, fps in self.camera_expected_fps
        )
        sizes = tuple(
            (name, (own[name].width, own[name].height) if size is None and name in own else size)
            for name, size in self.camera_expected_size
        )
        return replace(self, camera_expected_fps=rates, camera_expected_size=sizes)

    def problems(self, numeric: tuple[NumericSourceSpec, ...], video: tuple[VideoSourceSpec, ...]) -> list[str]:
        """Everything wrong with this configuration against the recorded sources (empty when usable)."""
        problems: list[str] = []
        if not (
            self.camera_expected_fps
            or self.camera_parity
            or self.pose_streams
            or self.avatar_hand_sources
            or self.pico_body
            or self.tracking_gap_sources
            or self.camera_expected_size
            or self.duration_limits_s
        ):
            problems.append("capture QC names no check to run")
        video_names = {v.name for v in video}
        fields = {s.name: {f.name: f for f in s.fields} for s in numeric}
        for name, fps in self.camera_expected_fps:
            if name not in video_names:
                problems.append(f"camera_expected_fps names unknown video source {name!r}")
            if fps is not None and not 0 < fps < math.inf:
                problems.append(f"camera_expected_fps for {name!r} must be a finite number > 0")
        for name, size in self.camera_expected_size:
            if name not in video_names:
                problems.append(f"camera_expected_size names unknown video source {name!r}")
            if size is not None and not all(isinstance(side, int) and side > 0 for side in size):
                problems.append(f"camera_expected_size for {name!r} must be a positive width and height")
        for source in self.tracking_gap_sources:
            if source not in fields:
                problems.append(f"tracking_gap_sources names unknown numeric source {source!r}")
        if self.duration_limits_s is not None:
            shortest, longest = self.duration_limits_s
            if not 0 <= shortest < longest < math.inf:
                problems.append("duration_limits_s must be a finite (shortest, longest) with shortest < longest")
        if self.camera_parity:
            unknown = sorted(set(self.camera_parity) - video_names)
            if len(self.camera_parity) < 2 or len(set(self.camera_parity)) != len(self.camera_parity) or unknown:
                problems.append(f"camera_parity needs two or more distinct video sources (unknown: {unknown})")
            if not isinstance(self.camera_parity_max_diff, int) or self.camera_parity_max_diff < 0:
                problems.append("camera_parity_max_diff must be an integer >= 0")
        for source, field in self.pose_streams:
            if source not in fields:
                problems.append(f"pose_streams names unknown numeric source {source!r}")
            elif field not in fields[source] or np.dtype(fields[source][field].dtype).kind != "f":
                problems.append(f"pose_streams {source}/{field} is not a float field")
        for source in self.avatar_hand_sources:
            have = fields.get(source, {})
            present = [side for side, names in AVATAR_HAND_STREAMS.items() if any(f in have for f in names)]
            if not present:
                problems.append(f"avatar_hand_sources {source!r} is not a numeric source with Avatar hand fields")
            elif len(present) < len(AVATAR_HAND_STREAMS):  # a missing side would flag every take bad
                problems.append(f"avatar_hand_sources {source!r} records only the {present} hand; both are needed")
        if self.pico_body is not None:
            problems += self._pico_problems(fields)
        if not 0 < self.camera_min_fps_ratio <= 1:
            problems.append("camera_min_fps_ratio must be > 0 and <= 1")
        if not 0 < self.dead_frac_identical <= 1:
            problems.append("dead_frac_identical must be > 0 and <= 1")
        for label in (
            "freeze_seconds",
            "freeze_eps",
            "flat_seconds",
            "flat_eps",
            "dead_std_eps",
            "drop_window_s",
            "tracking_gap_seconds",
            "zero_pose_eps",
            "fps_deviation_pct",
        ):
            if not 0 < getattr(self, label) < math.inf:
                problems.append(f"{label} must be a finite number > 0")
        if not isinstance(self.avatar_min_states, int) or self.avatar_min_states < 1:
            problems.append("avatar_min_states must be an integer >= 1")
        if not isinstance(self.max_dropped_frames, int) or self.max_dropped_frames < 0:
            problems.append("max_dropped_frames must be an integer >= 0")
        return problems

    def _pico_problems(self, fields: dict[str, dict[str, FieldSpec]]) -> list[str]:
        """Problems with the Pico body declaration: a float (24, 4, 4) pose field, a per-frame validity field."""
        body = self.pico_body
        problems = []
        if body.source not in fields:
            return [f"pico_body names unknown numeric source {body.source!r}"]
        pose = fields[body.source].get(body.field)
        if pose is None or np.dtype(pose.dtype).kind != "f" or tuple(pose.shape) != (24, 4, 4):
            problems.append(f"pico_body {body.source}/{body.field} must be a float field of shape (24, 4, 4)")
        if body.valid_field is not None:
            valid = fields[body.source].get(body.valid_field)
            if valid is None or tuple(valid.shape) != () or np.dtype(valid.dtype).kind not in "biu":
                problems.append(f"pico_body validity {body.source}/{body.valid_field} must be a per-frame flag")
        for label in ("max_invalid_frames", "max_identity_frames"):
            if not isinstance(getattr(body, label), int) or getattr(body, label) < 0:
                problems.append(f"pico_body {label} must be an integer >= 0")
        if not 0 <= body.identity_atol < math.inf:
            problems.append("pico_body identity_atol must be a finite number >= 0")
        return problems


def policy_to_dict(config: CaptureQcConfig) -> dict:
    """The concrete, serializable policy (thresholds, mappings and algorithm version) stored with each take."""
    policy = {"algorithm_version": ALGORITHM_VERSION, **asdict(config)}
    # Overrides read better by key than as pairs; a camera-rate override is itself a name -> rate mapping.
    policy["source"]["station_overrides"] = {
        key: dict(value) if isinstance(value, tuple) else value for key, value in config.source.station_overrides
    }
    return policy


def _measure(name: str, measure: Callable[[], tuple[list[str], str, dict]]) -> CheckResult:
    """One item's result. ``measure`` returns (issues, evidence, measurements); an exception is its own ERROR.

    Every camera, stream and hand is measured separately, so a measured failure on one can never be erased by a
    read error on another.
    """
    try:
        issues, evidence, measurements = measure()
    except Exception as exc:  # noqa: BLE001 - a check that cannot run is reported, not raised
        return CheckResult(name, Outcome.ERROR, (f"{name} could not run: {type(exc).__name__}: {exc}",))
    return CheckResult(
        name, Outcome.FAILED if issues else Outcome.PASSED, tuple(issues), (evidence,), measurements
    )


def with_synthetic_gate(report: QualityReport, synthetic_capture: bool | None) -> QualityReport:
    """``report`` plus the one check on where the take came from: it fails a take recorded from a generated source.

    The take is kept and flagged bad like any measured capture failure; a take whose record does not say passes.
    """
    failed = synthetic_capture is True
    result = CheckResult(
        SYNTHETIC_CAPTURE,
        Outcome.FAILED if failed else Outcome.PASSED,
        ("the take was recorded from a generated (mock or replayed) source",) if failed else (),
    )
    outcome = Outcome.FAILED if failed and report.outcome is Outcome.PASSED else report.outcome
    issues = (*report.issues, *result.issues)
    return QualityReport(outcome, issues, report.warnings, (*report.check_results, result))


def check_capture_quality(pending_dir: Path, config: CaptureQcConfig) -> QualityReport:
    """Run the configured capture checks on a sealed episode. Never raises: each item reports its own result.

    Gating result names are ``<check>:<item>`` (see the module docstring); advisory results keep their typed
    outcome, evidence and measurements, and their findings become the report's warnings.
    """
    try:
        root = zarr.open_group(str(pending_dir), mode="r")
    except Exception as exc:  # noqa: BLE001 - every item is then unmeasured, so every gate is an ERROR
        names = [
            *[
                f"{CAMERA_MIN_FPS}:{name}"
                for name, _ in config.camera_expected_fps
                if config.camera_min_fps_enabled
            ],
            *([CAMERA_FRAME_PARITY] if config.camera_parity else []),
            *[f"{SUSTAINED_FREEZE}:{s}/{f}" for s, f in config.pose_streams if config.freeze_enabled],
            *[f"{TRACKING_GAP}:{s}" for s in config.tracking_gap_sources if config.tracking_gap_marks_bad],
            *([DURATION] if config.duration_limits_s and config.duration_marks_bad else []),
            *[
                f"{AVATAR_HAND_LIVENESS}:{s}/{side}"
                for s in config.avatar_hand_sources
                for side in AVATAR_HAND_STREAMS
            ],
            *([f"{PICO_BODY_JOINTS}:{config.pico_body.source}"] if config.pico_body else []),
        ]
        errors = tuple(
            CheckResult(n, Outcome.ERROR, (f"{n}: cannot open the sealed episode: {exc}",)) for n in names
        )
        return QualityReport(Outcome.ERROR, tuple(i for r in errors for i in r.issues), (), errors)

    def times(source: str) -> np.ndarray:
        return root[source]["capture_time"][:]

    def posed(values: np.ndarray) -> np.ndarray:
        """The rows of a pose stream that hold a pose.

        A source may keep a row for a device that was not tracked, its joint stack all zero. A single
        transform has no such row: zeroed, it is a pose that could not be tracked, and is judged as one.
        """
        if values.ndim != 4:
            return np.ones(len(values), dtype=bool)
        return ~rows_without_pose(values)

    def tracked(source: str) -> np.ndarray:
        """The rows of a source in which every judged pose stream holds a pose.

        The gap check reads the rows left without the others, which is what the source held when it omitted
        a row for an untracked device.
        """
        group = root[source]
        mask = np.ones(len(times(source)), dtype=bool)
        for name in (f for s, f in config.pose_streams if s == source and f in group):
            mask[: group[name].shape[0]] &= posed(group[name][:])[: len(mask)]
        return mask

    def poses(source: str, field: str) -> tuple[np.ndarray, np.ndarray]:
        """One pose stream's times and values over the rows it holds a pose in, whatever the source's other
        streams hold there: one hand's lost wrist says nothing of the other hand."""
        stamps, values = times(source), root[source][field][:]
        rows = min(len(stamps), len(values))
        mask = posed(values[:rows])
        return stamps[:rows][mask], values[:rows][mask]

    def camera_min_fps(name: str, expected: float | None):
        """The two questions of the camera rate rule; a take too short for both is not judged."""
        if expected is None:
            raise ValueError("the expected rate is unresolved; resolve the policy with CaptureQcConfig.resolved()")
        stamps, ratio = times(name), config.camera_min_fps_ratio
        minimum = ratio * expected
        issues, evidence = [], []
        measured: dict[str, Any] = {"minimum_fps": minimum, "expected_fps": expected}
        # The rate while the camera ran, over its own frames.
        if rate_measurable(stamps, expected, MIN_RATE_INTERVALS):
            fps = average_fps(stamps)
            measured["fps"] = fps
            evidence.append(f"{fps:.2f} fps average (minimum {minimum:.2f})")
            if fps < minimum:
                issues.append(f"{name}: {fps:.2f} fps average is below {ratio} x {expected} = {minimum:.2f}")
        # How much of the take it recorded at all: the rate above says nothing of a camera that ran for a part.
        take = take_seconds()
        asked = frames_needed(take, expected, ratio)
        if asked is not None:
            (full, needed), frames = asked, len(stamps)
            measured.update(
                frames=frames, span_s=camera_span(stamps), take_s=take, take_frames=full, needed_frames=needed
            )
            evidence.append(f"{frames} of {full:.1f} frames in a {take:.2f}s take (needs {needed:.1f})")
            if frames < needed - INTERVAL_TOLERANCE:
                issues.append(
                    f"{name}: {frames} frame(s) recorded of the {full:.1f} a {take:.2f}s take holds at "
                    f"{expected} fps (needs {needed:.1f})"
                )
        return issues, "; ".join(evidence) or "too short to measure a rate", measured

    def rate_span(name: str, expected: float | None):
        """Whether the camera rate rule could judge this take at all: only a take too short for a rate fails."""
        if expected is None:
            raise ValueError("the expected rate is unresolved; resolve the policy with CaptureQcConfig.resolved()")
        stamps = times(name)
        span = camera_span(stamps)
        needed = MIN_RATE_INTERVALS / expected
        issue = (
            f"{name}: {len(stamps)} frame(s) over {span:.2f}s is too short to measure a rate "
            f"(it takes {MIN_RATE_INTERVALS} frame intervals, {needed:.2f}s)"
        )
        measured = {"frames": len(stamps), "span_s": span, "needed_s": needed}
        judged = (
            rate_measurable(stamps, expected, MIN_RATE_INTERVALS)
            or frames_needed(take_seconds(), expected, config.camera_min_fps_ratio) is not None
        )
        return ([] if judged else [issue]), f"{len(stamps)} frames over {span:.2f}s", measured

    def camera_frame_parity():
        counts = {name: len(times(name)) for name in config.camera_parity}
        spread = max(counts.values()) - min(counts.values())
        shown = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        issue = f"camera frame-count spread {spread} exceeds {config.camera_parity_max_diff}: {shown}"
        return (
            ([issue] if spread > config.camera_parity_max_diff else []),
            f"spread {spread} ({shown})",
            dict(counts),
        )

    def still(source: str, field: str, seconds: float, eps: float):
        longest = longest_still_seconds(*poses(source, field), eps)
        issue = f"{source}/{field}: no motion for {longest:.2f}s (limit {seconds}s, eps {eps})"
        return (
            ([issue] if longest >= seconds else []),
            f"longest still window {longest:.2f}s (limit {seconds}s)",
            {"longest_still_s": longest, "limit_s": seconds},
        )

    def tracking_gap(source: str):
        """The longest time one tracking source went without a row; too few rows to measure is a finding too.

        A row kept without a pose is no row here. Where a source has such rows the finding says so, and the
        rows it recorded in all and the longest time between two of them are stored, which tells a pose that
        was missing from a source that sent nothing.
        """
        every = times(source)
        recorded = len(every)
        stamps = every[tracked(source)]
        rows, gap, limit = len(stamps), longest_gap_seconds(stamps), config.tracking_gap_seconds
        kept_unposed = rows != recorded
        issues = []
        if rows < 2:
            # Nothing to measure a gap between: the source recorded next to nothing for the whole take.
            few = f"only {rows} of {recorded} rows hold a pose" if kept_unposed else f"only {rows} row(s) recorded"
            issues.append(f"{source}: {few}")
        elif gap >= limit:
            row = "row with a pose" if kept_unposed else "row"
            issues.append(f"{source}: no {row} for {gap:.2f}s (limit {limit}s)")
        measured = {"longest_gap_s": gap, "limit_s": limit, "rows": rows}
        if kept_unposed:
            measured.update(rows_recorded=recorded, longest_row_gap_s=longest_gap_seconds(every))
        return issues, f"longest gap {gap:.2f}s over {rows} rows (limit {limit}s)", measured

    def take_seconds() -> float:
        """How long the take lasted: the longest span of any one of its sources.

        Timestamps of different sources are never subtracted from each other.
        """
        stamps = [group["capture_time"][:] for _, group in root.groups()]
        return max((float(t[-1] - t[0]) for t in stamps if len(t)), default=0.0)

    def camera_span(stamps: np.ndarray) -> float:
        """From a camera's first frame to its last, in seconds; nothing for fewer than two frames."""
        return float(stamps[-1] - stamps[0]) if len(stamps) else 0.0

    def duration():
        """The take's length against the configured limits."""
        shortest, longest = config.duration_limits_s
        seconds = take_seconds()
        issue = f"the take lasted {seconds:.2f}s, outside {shortest}s to {longest}s"
        measured = {"duration_s": seconds, "min_s": shortest, "max_s": longest}
        return ([] if shortest <= seconds <= longest else [issue]), f"{seconds:.2f}s", measured

    def zero_pose(source: str, field: str):
        """Rows of one pose stream that hold a zeroed pose, written for a joint that could not be tracked.

        A row of a joint stack with no joint in it is an untracked device, which the gap check reports, and
        is not counted. A single transform has no such row: zeroed, it is the pose that could not be tracked.
        """
        values = root[source][field][:]
        if values.ndim == 4:
            values = values[~rows_without_pose(values)]
        zeroed = zeroed_pose_rows(values, config.zero_pose_eps)
        issue = (
            f"{source}/{field}: {zeroed} of {len(values)} rows hold a zeroed pose (below {config.zero_pose_eps})"
        )
        return ([issue] if zeroed else []), f"{zeroed} zeroed rows", {"zero_rows": zeroed, "rows": len(values)}

    def fps_deviation(name: str, expected: float | None):
        """One camera's average rate against its expected rate, in either direction."""
        if expected is None:
            raise ValueError("the expected rate is unresolved; resolve the policy with CaptureQcConfig.resolved()")
        stamps = times(name)
        if not rate_measurable(stamps, expected, MIN_RATE_INTERVALS):
            # No rate, so no deviation: the minimum-rate gate or ``camera_rate_measurable`` says which case it is.
            return [], "too short to measure a rate", {"expected_fps": expected}
        fps = average_fps(stamps)
        percent = abs(fps - expected) / expected * 100.0
        side = "below" if fps < expected else "above"
        issue = (
            f"{name}: {fps:.2f} fps average is {percent:.1f}% {side} the expected {expected} "
            f"(limit {config.fps_deviation_pct}%)"
        )
        measured = {
            "fps": fps,
            "expected_fps": expected,
            "deviation_pct": percent,
            "limit_pct": config.fps_deviation_pct,
        }
        return (
            ([issue] if percent > config.fps_deviation_pct else []),
            f"{fps:.2f} fps average, {percent:.1f}% from {expected}",
            measured,
        )

    def resolution(name: str, expected: tuple[int, int] | None):
        """The frame size one camera's file was encoded at against the size declared for it."""
        if expected is None:
            raise ValueError("the expected size is unresolved; resolve the policy with CaptureQcConfig.resolved()")
        width, height = video_frame_size(pending_dir / f"{name}.mp4")
        issue = f"{name}: encoded frames are {width}x{height}, declared {expected[0]}x{expected[1]}"
        measured = {
            "width": width,
            "height": height,
            "expected_width": expected[0],
            "expected_height": expected[1],
        }
        return ([] if (width, height) == tuple(expected) else [issue]), f"{width}x{height}", measured

    def avatar_hand(source: str, side: str):
        group, streams = root[source], [s for s in AVATAR_HAND_STREAMS[side] if s in root[source]]
        rows, live = 0, False
        for name in streams:
            arr = group[name][:]
            rows = max(rows, arr.shape[0])
            live = live or (
                arr.shape[0] >= config.avatar_min_states
                and not stream_liveness(arr, config.dead_std_eps, config.dead_frac_identical)["frozen"]
            )
        issue = f"{source} {side} hand: 0 live states (dead or disconnected glove)"
        evidence = f"streams {streams or 'none recorded'}, {rows} rows, live {live}"
        return ([] if streams and rows >= config.avatar_min_states and live else [issue]), evidence, {"rows": rows}

    def pico_body():
        body = config.pico_body
        group = root[body.source]
        valid = group[body.valid_field][:] if body.valid_field else None
        problem = pico_body_problem(
            group[body.field][:], valid, body.max_invalid_frames, body.max_identity_frames, body.identity_atol
        )
        return ([f"{body.source}: {problem}"] if problem else []), problem or "body-joint tracking valid", {}

    def dead_stream(source: str, field: str):
        live = stream_liveness(poses(source, field)[1], config.dead_std_eps, config.dead_frac_identical)
        issue = f"{source}/{field}: frozen for the whole episode" + (
            " at identity (sensor dropout)" if live["at_identity"] else ""
        )
        return (
            ([issue] if live["frozen"] else []),
            f"std {live['std_mean']:.3g}, identical {live['frac_identical']}",
            {
                "std_mean": live["std_mean"],
                "frac_identical": live["frac_identical"],
            },
        )

    def drops(name: str, expected: float):
        stamps = times(name)
        window = windowed_frame_drops(stamps, expected, config.drop_window_s)
        total = total_frame_drops(stamps, expected)
        issue = f"{name}: {window} dropped frames in {config.drop_window_s:.0f}s (> {config.max_dropped_frames})"
        measured = {
            "window_max": window,
            "total": total,
            "window_s": config.drop_window_s,
            "expected_fps": expected,
        }
        return (
            ([issue] if window > config.max_dropped_frames else []),
            f"{window} in window, {total} total",
            measured,
        )

    # Gates first (they decide), then advisories. A switchable check lands in one list or the other under the name
    # that says which, so the stored report alone tells a gate from a warning.
    results, advisories = [], []
    if config.camera_min_fps_enabled:
        results += [
            _measure(f"{CAMERA_MIN_FPS}:{n}", lambda n=n, e=e: camera_min_fps(n, e))
            for n, e in config.camera_expected_fps
        ]
    if config.camera_parity:
        results.append(_measure(CAMERA_FRAME_PARITY, camera_frame_parity))
    if config.freeze_enabled:
        results += [
            _measure(
                f"{SUSTAINED_FREEZE}:{s}/{f}",
                lambda s=s, f=f: still(s, f, config.freeze_seconds, config.freeze_eps),
            )
            for s, f in config.pose_streams
        ]
    gap_name, gap_list = (
        (TRACKING_GAP, results) if config.tracking_gap_marks_bad else (TRACKING_GAP_WARNING, advisories)
    )
    gap_list += [_measure(f"{gap_name}:{s}", lambda s=s: tracking_gap(s)) for s in config.tracking_gap_sources]
    if config.duration_limits_s is not None:
        if config.duration_marks_bad:
            results.append(_measure(DURATION, duration))
        else:
            advisories.append(_measure(DURATION_WARNING, duration))
    results += [
        _measure(f"{AVATAR_HAND_LIVENESS}:{s}/{side}", lambda s=s, side=side: avatar_hand(s, side))
        for s in config.avatar_hand_sources
        for side in AVATAR_HAND_STREAMS
    ]
    if config.pico_body:
        results.append(_measure(f"{PICO_BODY_JOINTS}:{config.pico_body.source}", pico_body))
    advisories += [
        _measure(f"{FLAT_MOTION}:{s}/{f}", lambda s=s, f=f: still(s, f, config.flat_seconds, config.flat_eps))
        for s, f in config.pose_streams
    ]
    if config.dead_stream_enabled:
        advisories += [
            _measure(f"{DEAD_STREAM}:{s}/{f}", lambda s=s, f=f: dead_stream(s, f)) for s, f in config.pose_streams
        ]
    advisories += [
        _measure(f"{ZERO_POSE}:{s}/{f}", lambda s=s, f=f: zero_pose(s, f)) for s, f in config.pose_streams
    ]
    advisories += [
        _measure(f"{FRAME_DROPS}:{n}", lambda n=n, e=e: drops(n, e)) for n, e in config.camera_expected_fps
    ]
    advisories += [
        _measure(f"{CAMERA_RATE_MEASURABLE}:{n}", lambda n=n, e=e: rate_span(n, e))
        for n, e in config.camera_expected_fps
    ]
    advisories += [
        _measure(f"{CAMERA_FPS_DEVIATION}:{n}", lambda n=n, e=e: fps_deviation(n, e))
        for n, e in config.camera_expected_fps
    ]
    advisories += [
        _measure(f"{RESOLUTION}:{n}", lambda n=n, e=e: resolution(n, e)) for n, e in config.camera_expected_size
    ]
    warnings = tuple(i for r in advisories if r.outcome is not Outcome.PASSED for i in r.issues)
    failed = [r for r in results if r.outcome is Outcome.FAILED]
    overall = (
        Outcome.ERROR
        if any(r.outcome is Outcome.ERROR for r in results)
        else Outcome.FAILED
        if failed
        else Outcome.PASSED
    )
    issues = tuple(i for r in results if r.outcome is not Outcome.PASSED for i in r.issues)
    return QualityReport(overall, issues, warnings, tuple(results + advisories))


def decide(report: QualityReport | None) -> QcDecision:
    """The keep/flag/reject decision for a capture report (``None`` means capture QC was not configured).

    Only a measured camera failure outranks known bad tracking, so the order is:
    camera FAILED (reject) > tracking FAILED (keep, flag bad) > a gate that could not run (ERROR: the service
    retains the take for recovery rather than keeping it as checked, with the per-check results showing which one)
    > PASSED. A gate that could not be measured therefore never makes a measured failure of another look
    unflagged. Advisory results are ignored.
    """
    if report is None:
        return QcDecision.SKIPPED
    outcomes = {"camera": set(), "tracking": set()}
    for r in report.check_results:
        kind = r.name.split(":", 1)[0]
        if kind in CAMERA_GATES:
            outcomes["camera"].add(r.outcome)
        elif kind in BAD_GATES:
            outcomes["tracking"].add(r.outcome)
    camera, tracking = outcomes["camera"], outcomes["tracking"]
    if Outcome.FAILED in camera:
        return QcDecision.REJECTED_CAMERA
    if Outcome.FAILED in tracking:
        return QcDecision.FLAGGED_BAD
    if Outcome.ERROR in camera or Outcome.ERROR in tracking:
        return QcDecision.ERROR
    return QcDecision.PASSED


def deciding_results(report: QualityReport | None, decision: QcDecision) -> tuple[CheckResult, ...]:
    """The results that made ``decision``, so a caller can say why a take ended as it did.

    The failed camera gates of a rejection, the failed gates that mark a take bad of a flagged one, and the gates
    that could not run of an ERROR. A passed or skipped take has none: warnings never decide.
    """
    if report is None:
        return ()
    wanted = {
        QcDecision.REJECTED_CAMERA: (CAMERA_GATES, Outcome.FAILED),
        QcDecision.FLAGGED_BAD: (BAD_GATES, Outcome.FAILED),
        QcDecision.ERROR: ((*CAMERA_GATES, *BAD_GATES), Outcome.ERROR),
    }.get(decision)
    if wanted is None:
        return ()
    gates, outcome = wanted
    return tuple(r for r in report.check_results if r.name.split(":", 1)[0] in gates and r.outcome is outcome)


def advisory_results(report: QualityReport | None) -> tuple[CheckResult, ...]:
    """The advisory results that did not pass: the warnings of a report, with their measurements."""
    if report is None:
        return ()
    gates = (*CAMERA_GATES, *BAD_GATES)
    return tuple(
        r for r in report.check_results if r.name.split(":", 1)[0] not in gates and r.outcome is not Outcome.PASSED
    )


def finalization_for(integrity: Outcome, decision: QcDecision, quarantine: bool = False) -> str:
    """What finalization does with a checked take.

    Failed integrity retains it, a camera rejection removes it, and a take marked bad is quarantined where the
    station sets bad takes apart (``quarantine``); every other take is kept, a bad one flagged.
    """
    if integrity is not Outcome.PASSED:
        return FINALIZATION_RETAIN
    if decision is QcDecision.REJECTED_CAMERA:
        return FINALIZATION_REMOVE
    if decision is QcDecision.FLAGGED_BAD and quarantine:
        return FINALIZATION_QUARANTINE
    return FINALIZATION_KEEP


def quality_attributes(decision: QcDecision, report: QualityReport | None, policy: dict | None) -> dict:
    """The dataset-level metadata for a kept episode's capture quality, in the names the native readers use.

    ``domain_checks`` says whether capture QC ran; ``bad_episode`` marks kept data it flagged. The native
    ``freeze_check_passed``/``freeze_check_issues`` are the episode's overall tracking verdict, as in the native
    recorder: every tracking gate (``TRACKING_GATES``, the tracking gap that marks bad included) counts,
    ``False`` with the failed gates' issues if any failed, ``True`` only if every one that ran passed. Nothing
    is written when no tracking gate established a verdict (a camera-only policy, or tracking checks that could
    not run), so it never reads as passed. Per-camera drop figures are the native ``frame_drops`` evidence.
    """
    attributes = {
        "domain_checks": "SKIPPED" if decision is QcDecision.SKIPPED else "EXECUTED",
        "capture_qc_decision": decision.value,
        "capture_qc_issues": list(report.issues) if report else [],
        "capture_qc_warnings": list(report.warnings) if report else [],
        "capture_qc_results": report_to_dict(report)["check_results"] if report else [],
        "capture_qc_policy": policy,
        "bad_episode": decision is QcDecision.FLAGGED_BAD,
    }
    if report is None:
        return attributes
    tracking = [r for r in report.check_results if r.name.split(":", 1)[0] in TRACKING_GATES]
    failed = [r for r in tracking if r.outcome is Outcome.FAILED]
    if failed or (tracking and all(r.outcome is Outcome.PASSED for r in tracking)):
        attributes["freeze_check_passed"] = not failed
        attributes["freeze_check_issues"] = [issue for r in failed for issue in r.issues]
    attributes["quality_warnings"] = list(report.warnings)
    drops = {
        r.name.split(":", 1)[1]: r.measurements
        for r in report.check_results
        if r.name.startswith(f"{FRAME_DROPS}:") and r.measurements
    }
    if drops:
        attributes["frame_drops"] = drops
    return attributes
