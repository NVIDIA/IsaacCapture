# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Configuration and validation for optional RT-DETR hand track cleanup.

Parsed from the ``track_cleanup:`` mapping in an RT-DETR YAML config. Every
switch defaults to ``False``; when all switches are off the stock detector runs
unchanged. Times are in seconds and motion thresholds are defined at ``REF_FPS``
(30 fps) and rescaled for other frame rates. See ``hand_detector_2d/README.md``
for the switch catalog and defaults.
"""

import dataclasses
import math
from dataclasses import dataclass

REF_FPS = 30.0
# tracking.THR_RESCUE: the ONNX score threshold of the stock tracker
STOCK_SCORE_THR = 0.15

# Switches in processing order. ``any_rule`` is true when one of them is on.
RULES = (
    "sides_by_position",
    "drop_off_screen",
    "score_hysteresis",
    "constant_velocity",
    "mediapipe_check",
    "gap_bridge",
    "mediapipe_skip_reacquired",
    "mediapipe_skip_fast",
    "containment_nms",
    "sides_per_tracklet",
)
# Values in [0, 1]: scores, IoUs, presences, fractions and shares.
UNIT_INTERVAL = (
    "start_score",
    "continue_score",
    "redetect_score",
    "gate_iou",
    "seg_keep_score",
    "edge_margin",
    "min_visible",
    "mediapipe_min_presence",
    "bridge_share",
    "bridge_min_score",
    "bridge_other_iou",
    "bridge_min_presence",
    "fast_score",
)
# Values in (0, 1]: 0 would drop every box or match every zero-overlap candidate.
POSITIVE_FRACTION = ("nms_iou", "max_area_frac", "bridge_iou", "containment_frac")
# Values > 0: divisors, measurement noise, gates and matching distances.
POSITIVE = (
    "r_pos",
    "r_ls",
    "gate_chi2",
    "gate_size",
    "gate_max",
    "tracklet_band",
    "tracklet_dist",
    "tracklet_size",
)
# Switch -> switches it needs (a switch without them would silently do nothing).
REQUIRES = {
    "gap_bridge": ("drop_off_screen",),
    "mediapipe_skip_reacquired": ("mediapipe_check", "sides_by_position"),
    "mediapipe_skip_fast": (
        "mediapipe_check",
        "constant_velocity",
        "sides_by_position",
    ),
    "containment_nms": ("sides_by_position",),
    "sides_per_tracklet": ("sides_by_position",),
}


@dataclass(frozen=True)
class TrackCleanupConfig:
    sides_by_position: bool = False
    drop_off_screen: bool = False
    score_hysteresis: bool = False
    constant_velocity: bool = False
    mediapipe_check: bool = False
    gap_bridge: bool = False
    mediapipe_skip_reacquired: bool = False
    mediapipe_skip_fast: bool = False
    containment_nms: bool = False
    sides_per_tracklet: bool = False
    # handpose_estimation_mediapipe_2023feb.onnx (mediapipe_check.py)
    mediapipe_weights: str | None = None
    # thresholds
    start_score: float = 0.5
    continue_score: float = 0.15
    redetect_score: float = 0.15
    nms_iou: float = 0.5
    gate_iou: float = 0.35
    max_age_s: float = 0.2
    # score_hysteresis
    min_seg_s: float = 0.1
    seg_keep_score: float = 0.8
    max_area_frac: float = 0.5
    # drop_off_screen
    max_gap_s: float = 25 / 30
    gap_max_dist: float = 1.0
    edge_margin: float = 0.01
    exit_speed: float = 0.02
    min_visible: float = 0.1
    # constant_velocity
    q_acc: float = 0.08
    r_pos: float = 0.06
    gate_chi2: float = 9.21
    gate_size: float = 0.7
    gate_max: float = 1.0
    q_ls: float = 0.03
    r_ls: float = 0.08
    # mediapipe_check
    mediapipe_min_presence: float = 0.1
    mediapipe_check_continuations: bool = True
    # gap_bridge
    bridge_max_s: float = 2.0
    bridge_iou: float = 0.5
    bridge_share: float = 0.6
    bridge_min_score: float = 0.05
    bridge_other_iou: float = 0.2
    bridge_min_presence: float = 0.05
    # mediapipe_skip_reacquired
    reacquire_s: float = 1.0
    reacquire_dist: float = 1.0
    reacquire_min_run_s: float = 0.5
    # mediapipe_skip_fast
    fast_speed: float = 0.15
    fast_score: float = 0.15
    # containment_nms
    containment_frac: float = 0.7
    # sides_per_tracklet: tracklet linking and side-voting thresholds (see README.md).
    tracklet_gap_s: float = 0.2
    tracklet_dist: float = 0.6
    tracklet_size: float = 0.7
    tracklet_ambiguity: float = 0.1
    tracklet_band: float = 0.1
    tracklet_sep_lo: float = 0.25
    tracklet_sep_hi: float = 0.75
    tracklet_weak_only: float = 1.0

    @property
    def any_rule(self) -> bool:
        return any(getattr(self, name) for name in RULES)

    @property
    def name(self) -> str:
        """The enabled switches joined by '+', or 'off'; used in logs."""
        on = [name for name in RULES if getattr(self, name)]
        return "+".join(on) if on else "off"

    def min_score(self) -> float:
        """Lowest detector score any enabled rule uses (the ONNX score threshold)."""
        if not self.any_rule:
            return STOCK_SCORE_THR
        lo = self.select_min_score()
        if self.gap_bridge:
            lo = min(lo, self.bridge_min_score)
        return lo

    def select_min_score(self) -> float:
        """Lowest detector score the per-frame choice uses.

        The gap bridge reads its own, lower boxes (``min_score``).
        """
        lo = STOCK_SCORE_THR
        if self.sides_by_position or self.score_hysteresis:
            lo = min(lo, self.start_score)
        if self.score_hysteresis and not self.constant_velocity:
            lo = min(lo, self.continue_score)
        if self.constant_velocity:
            lo = min(lo, self.redetect_score)
            if self.mediapipe_skip_fast:
                lo = min(lo, self.fast_score)
        return lo

    @classmethod
    def from_dict(cls, data) -> "TrackCleanupConfig":
        """Build from the parsed ``track_cleanup:`` YAML mapping (``None`` or
        ``false`` = all off).

        Raises:
            ValueError: not a mapping, unknown key, wrongly typed, out-of-range
                or non-finite value, or a switch whose required switch is off.
        """
        if data is None or data is False:
            data = {}
        if not isinstance(data, dict):
            raise ValueError(
                f"track_cleanup must be a mapping, got {type(data).__name__}"
            )
        fields = {f.name: f for f in dataclasses.fields(cls)}
        unknown = set(data) - set(fields)
        if unknown:
            raise ValueError(
                f"track_cleanup has unknown key(s) {sorted(unknown)}; "
                f"valid keys: {', '.join(sorted(fields))}"
            )
        for key, value in data.items():
            default = fields[key].default
            if key == "mediapipe_weights":
                if value is not None and not isinstance(value, str):
                    raise ValueError(
                        f"track_cleanup {key} must be a path, got {value!r}"
                    )
            elif isinstance(default, bool):
                if not isinstance(value, bool):
                    raise ValueError(
                        f"track_cleanup {key} must be true or false, got {value!r}"
                    )
            elif (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"track_cleanup {key} must be a finite number, got {value!r}"
                )
        config = cls(**data)
        config.validate()
        return config

    def validate(self) -> None:
        """Value types, finiteness, ranges, relations, and switch dependencies."""
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            if f.name == "mediapipe_weights":
                if value is not None and not isinstance(value, str):
                    raise ValueError(
                        f"track_cleanup {f.name} must be a path, got {value!r}"
                    )
                continue
            if isinstance(f.default, bool):
                if not isinstance(value, bool):
                    raise ValueError(
                        f"track_cleanup {f.name} must be true or false, got {value!r}"
                    )
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"track_cleanup {f.name} must be a finite number, got {value!r}"
                )
            if value < 0:
                raise ValueError(
                    f"track_cleanup {f.name} must be nonnegative, got {value!r}"
                )
            if f.name in UNIT_INTERVAL and value > 1:
                raise ValueError(
                    f"track_cleanup {f.name} must be between 0 and 1, got {value!r}"
                )
            if f.name in POSITIVE_FRACTION and not 0 < value <= 1:
                raise ValueError(
                    f"track_cleanup {f.name} must be > 0 and <= 1, got {value!r}"
                )
            if f.name in POSITIVE and value == 0:
                raise ValueError(f"track_cleanup {f.name} must be > 0, got {value!r}")
        if self.continue_score > self.start_score:
            raise ValueError(
                f"track_cleanup continue_score ({self.continue_score}) must not "
                f"exceed start_score ({self.start_score})"
            )
        if self.tracklet_sep_lo >= self.tracklet_sep_hi:
            raise ValueError(
                f"track_cleanup tracklet_sep_lo ({self.tracklet_sep_lo}) must be "
                f"below tracklet_sep_hi ({self.tracklet_sep_hi})"
            )
        for name, needed in REQUIRES.items():
            if getattr(self, name):
                missing = [n for n in needed if not getattr(self, n)]
                if missing:
                    raise ValueError(
                        f"track_cleanup {name} requires {' and '.join(missing)}"
                    )
