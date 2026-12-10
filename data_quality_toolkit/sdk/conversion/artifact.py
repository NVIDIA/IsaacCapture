# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The in-memory result of converting one episode: joint commands, the targets they chase and provenance."""

from __future__ import annotations

import os
import threading
import weakref
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import EvidenceUnavailable
from . import cache
from .episode import camera_provenance, read_take
from .robot import RobotProfile, load_robot_profile
from .solvers import make_solver
from .targets import Targets, compute_targets

#: Converter implementation revision; part of every artifact identity.
CONVERTER_VERSION = "4"


@dataclass(frozen=True)
class Recipe:
    """A named, versioned conversion convention: which target row each command row is compared with.

    ``target_offset_rows`` of 1 means command row ``i`` aims at target row ``i + 1``; ``terminal`` is what the
    last rows compare against (see ``Targets.joined``).
    """

    id: str
    revision: str
    target_offset_rows: int = 0
    terminal: str = "hold"


RECIPES: dict[str, Recipe] = {
    r.id: r for r in (Recipe("same_row", "1"), Recipe("next_row_hold", "1", target_offset_rows=1, terminal="hold"))
}
DEFAULT_RECIPE = "same_row"


def recipe_named(name: str | None) -> Recipe:
    """The registered recipe ``name`` (the default when unset); an unknown name is unavailable evidence."""
    try:
        return RECIPES[name or DEFAULT_RECIPE]
    except KeyError as exc:
        raise EvidenceUnavailable(f"unknown conversion recipe {name!r}; known: {sorted(RECIPES)}") from exc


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
    recipe: str | Recipe | None = None,
    **solver_options: Any,
) -> JointArtifacts:
    """Read, compute targets and solve one episode. Raises ``EvidenceUnavailable`` or ``ValidationError``.

    ``fps`` is the output grid for raw episodes; for already aligned episodes the recorded rate is kept.
    """
    robot = load_robot_profile(robot_profile)
    named = recipe if isinstance(recipe, Recipe) else recipe_named(recipe)
    take = read_take(episode) if fps is None else read_take(episode, fps=fps)
    targets = compute_targets(take, robot)
    backend = make_solver(solver, **solver_options)
    # Command row i is solved for the target the recipe pairs it with, so evaluation compares like with like.
    result = backend.solve(targets.joined(named.target_offset_rows, named.terminal), robot)
    provenance = {
        "converter_version": CONVERTER_VERSION,
        "backend": result.backend,
        "backend_version": result.backend_version,
        "robot_profile": robot.profile_id,
        "robot_digest": robot.digest,
        "calibration": take.calibration_ids,
        "wrist_method": take.wrist_method,
        "camera": camera_provenance(take, robot),
        "recipe": {"id": named.id, "revision": named.revision},
        "target_offset_rows": named.target_offset_rows,
        "target_terminal": named.terminal,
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
        name: _digest(session / name) if (session / name).is_file() else "absent"
        for name in (EXTRINSICS_FILE, WRIST_OFFSETS_FILE)
    }


def artifacts_for(ref_path: Path, revision: str, settings: dict[str, Any] | None) -> JointArtifacts:
    """The artifacts of an episode under a profile's ``joint_quality`` settings, converted once per key.

    The key covers the episode revision, the settings, and the robot profile and calibration digests, so an
    in-place change of any invalidates it. With ``settings['cache_dir']`` (or ``DQT_CACHE_DIR``) the result is
    also kept on disk, shared across processes. Raises ``EvidenceUnavailable`` when the profile sets none up.
    """
    if not settings or "robot_profile" not in settings:
        raise EvidenceUnavailable("the profile has no joint_quality.robot_profile")
    robot = load_robot_profile(settings["robot_profile"])
    recipe = recipe_named(settings.get("recipe"))
    digest = cache.cache_key(
        str(ref_path),
        revision,
        sorted(settings.items()),
        asdict(recipe),
        robot.digest,
        _calibration_digests(ref_path),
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
            built = build_artifacts(
                ref_path,
                settings["robot_profile"],
                settings.get("solver", "dls"),
                settings.get("fps"),
                recipe,
            )
            if entry is not None:
                cache.save(built, entry)
        built.identity = digest
        with _LOCK:
            _CACHE[digest] = built
            while len(_CACHE) > _CACHE_SIZE:
                _CACHE.popitem(last=False)
    return built
