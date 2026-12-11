# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The in-memory result of converting one episode: joint commands, the targets they chase and provenance."""

from __future__ import annotations

import os
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..discovery import source_revision
from ..errors import EvidenceUnavailable
from . import cache
from .episode import read_take
from .robot import RobotProfile, load_robot_profile
from .solvers import make_solver
from .targets import Targets, compute_targets

#: Converter implementation revision; part of every artifact identity.
CONVERTER_VERSION = "5"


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
    #: Shared evaluations of this result, built on first use and reused by every criterion.
    _evaluation: Any = field(default=None, repr=False, compare=False)
    _published: Any = field(default=None, repr=False, compare=False)
    _hand_model: Any = field(default=None, repr=False, compare=False)
    #: Set by ``artifacts_for`` to the conversion-input key; names this result's published dataset.
    identity: str = field(default="", repr=False, compare=False)

    @property
    def fps(self) -> float:
        """Row rate of the converted episode in Hz."""
        return float(self.provenance.get("fps", 30.0))

    @property
    def hand_model(self) -> Any:
        """Forward kinematics of emitted finger angles when the backend has a hand model, else ``None``."""
        if self._hand_model is None and self.provenance.get("backend") == "ic":
            from .sharpa import SharpaHandModel

            self._hand_model = SharpaHandModel(self.robot)
        return self._hand_model

    @property
    def times(self) -> np.ndarray:
        """Kept timestamps in seconds."""
        return self.targets.times


def build_artifacts(
    episode: str | Path,
    robot_profile: str | Path,
    solver: str = "dls",
    fps: float | None = None,
    **solver_options: Any,
) -> JointArtifacts:
    """Read, compute targets and solve one episode. Raises ``EvidenceUnavailable`` or ``ValidationError``.

    ``fps`` is the output grid for raw episodes; for already aligned episodes the recorded rate is kept.
    """
    robot = load_robot_profile(robot_profile)
    take = read_take(episode) if fps is None else read_take(episode, fps=fps)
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
        "fps": take.fps,
        "objective": result.objective,
        "hold_counts": {s: len(v) for s, v in result.hold_reasons.items()},
    }
    return JointArtifacts(
        robot, targets, result.angles, result.status, result.hold_reasons, result.hands_solved, provenance
    )


_CACHE: OrderedDict[tuple, JointArtifacts] = OrderedDict()
_LOCK = threading.Lock()


class _BuildLock:
    """A per-key lock that can be weakly referenced, so a key's entry disappears once nobody holds it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def __enter__(self) -> None:
        self._lock.acquire()

    def __exit__(self, *exc: object) -> None:
        self._lock.release()


_BUILD_LOCKS: weakref.WeakValueDictionary[str, _BuildLock] = weakref.WeakValueDictionary()
_CACHE_SIZE = 8


def _calibration_digests(episode: Path) -> dict[str, str]:
    """Digests of the session's calibration files, so an in-place edit changes every cache key."""
    from .episode import EXTRINSICS_FILE, WRIST_OFFSETS_FILE, _digest, calibration_dir

    session = calibration_dir(Path(episode))
    return {
        name: _digest((session / name).read_bytes()) if (session / name).is_file() else "absent"
        for name in (EXTRINSICS_FILE, WRIST_OFFSETS_FILE)
    }


def _fingerprint(path: Path) -> str | None:
    """The episode's source revision, or ``None`` when it cannot be listed (the build then reports why)."""
    try:
        return source_revision(path)
    except OSError:
        return None


def artifacts_for(ref_path: Path, revision: str, settings: dict[str, Any] | None) -> JointArtifacts:
    """The artifacts of an episode under a profile's ``joint_quality`` settings, converted once per key.

    The key covers the episode revision, the settings, and the robot profile and calibration digests, so an
    in-place change of any invalidates it. With ``settings['cache_dir']`` (or ``DQT_CACHE_DIR``) the result is
    also kept on disk, shared across processes. Raises ``EvidenceUnavailable`` when the profile sets none up.
    """
    if not settings or "robot_profile" not in settings:
        raise EvidenceUnavailable("the profile has no joint_quality.robot_profile")
    robot = load_robot_profile(settings["robot_profile"])
    calibration = _calibration_digests(ref_path)
    digest = cache.cache_key(
        str(ref_path),
        revision,
        sorted(settings.items()),
        robot.digest,
        calibration,
        CONVERTER_VERSION,
    )
    with _LOCK:
        if digest in _CACHE:
            _CACHE.move_to_end(digest)
            return _CACHE[digest]
        build_lock = _BUILD_LOCKS.get(digest)
        if build_lock is None:
            build_lock = _BUILD_LOCKS[digest] = _BuildLock()
    with build_lock:  # concurrent callers of one key wait for a single conversion
        with _LOCK:
            if digest in _CACHE:
                return _CACHE[digest]
        directory = settings.get("cache_dir") or os.environ.get("DQT_CACHE_DIR")
        entry = Path(directory) / f"{digest}.npz" if directory else None
        built = None
        if entry is not None and entry.is_file():
            try:
                built = cache.load(entry, robot)
            except (OSError, ValueError, KeyError):
                built = None
        if built is None:
            # The key was hashed before the build reads the files again, so a file replaced in between would
            # file wrong commands under the old key. The build records the digests of the bytes it used and
            # the inputs are re-fingerprinted afterwards; any difference refuses to cache or return the result.
            before = _fingerprint(ref_path)
            built = build_artifacts(
                ref_path, settings["robot_profile"], settings.get("solver", "dls"), settings.get("fps")
            )
            if (
                built.provenance["robot_digest"] != robot.digest
                or built.provenance["calibration"] != calibration
                or _fingerprint(ref_path) != before
            ):
                raise EvidenceUnavailable("an input changed during conversion; nothing was cached, retry")
            if entry is not None:
                cache.save(built, entry)
        built.identity = digest
        with _LOCK:
            _CACHE[digest] = built
            while len(_CACHE) > _CACHE_SIZE:
                _CACHE.popitem(last=False)
    return built
