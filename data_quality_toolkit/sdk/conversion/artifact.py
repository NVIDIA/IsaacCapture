# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The in-memory result of converting one episode: joint commands, the targets they chase and provenance."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import EvidenceUnavailable, ValidationError
from .episode import read_take
from .robot import RobotProfile, load_robot_profile
from .solvers import make_solver
from .targets import Targets, compute_targets

#: Converter implementation revision; part of every artifact identity.
CONVERTER_VERSION = "1"


@dataclass
class JointArtifacts:
    """Joint commands and their targets for one episode."""

    robot: RobotProfile
    targets: Targets
    angles: np.ndarray
    status: dict[str, np.ndarray]
    hold_reasons: dict[str, list[tuple[int, str]]]
    hands_solved: bool
    provenance: dict[str, Any] = field(default_factory=dict)
    #: Landmarks (N, L, 3) the solved hand reaches, per side, when the backend has a hand model; else ``None``.
    solved_landmarks: dict[str, np.ndarray] | None = None

    @property
    def times(self) -> np.ndarray:
        """Kept timestamps in seconds."""
        return self.targets.times


def build_artifacts(
    episode: str | Path, robot_profile: str | Path, solver: str = "dls", **solver_options: Any
) -> JointArtifacts:
    """Read, compute targets and solve one episode. Raises ``EvidenceUnavailable`` or ``ValidationError``."""
    robot = load_robot_profile(robot_profile)
    take = read_take(episode)
    targets = compute_targets(take, robot)
    backend = make_solver(solver, **solver_options)
    result = backend.solve(targets, robot)
    provenance = {
        "converter_version": CONVERTER_VERSION,
        "backend": result.backend,
        "backend_version": result.backend_version,
        "robot_profile": robot.profile_id,
        "robot_digest": robot.digest,
        "calibration": take.calibration_ids,
        "time_basis": "kept timestamps of the aligned episode",
        "objective": result.objective,
        "hold_counts": {s: len(v) for s, v in result.hold_reasons.items()},
    }
    return JointArtifacts(
        robot, targets, result.angles, result.status, result.hold_reasons, result.hands_solved, provenance
    )


_CACHE: OrderedDict[tuple, JointArtifacts] = OrderedDict()
_LOCK = threading.Lock()
_CACHE_SIZE = 8


def artifacts_for(ref_path: Path, revision: str, settings: dict[str, Any] | None) -> JointArtifacts:
    """The artifacts of an episode under a profile's ``joint_quality`` settings, converted once per key.

    The key covers the episode revision, the settings, and the robot profile and calibration digests, so an
    in-place change of any invalidates it. Raises ``EvidenceUnavailable`` when the profile sets none up.
    """
    if not settings or "robot_profile" not in settings:
        raise EvidenceUnavailable("the profile has no joint_quality.robot_profile")
    robot = load_robot_profile(settings["robot_profile"])
    key = (str(ref_path), revision, repr(sorted(settings.items())), robot.digest, CONVERTER_VERSION)
    with _LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
    built = build_artifacts(ref_path, settings["robot_profile"], settings.get("solver", "dls"))
    with _LOCK:
        _CACHE[key] = built
        while len(_CACHE) > _CACHE_SIZE:
            _CACHE.popitem(last=False)
    return built


def require_settings(settings: dict[str, Any] | None) -> dict[str, Any]:
    """The settings, or a validation error that names what a profile must give."""
    if not isinstance(settings, dict) or "robot_profile" not in settings:
        raise ValidationError("joint_quality needs at least robot_profile")
    return settings
