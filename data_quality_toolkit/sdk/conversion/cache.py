# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An on-disk cache of converted joint artifacts, so one conversion serves every criterion and every process.

Entries are single ``.npz`` files named by a content key and published with an atomic rename, so a retry or a
concurrent job never reads a half-written one. The key covers the episode revision, the gate settings, the robot
profile and calibration digests and the converter version.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from .robot import SIDES, RobotProfile
from .targets import Targets


def cache_key(*parts: Any) -> str:
    """A short, stable hash of ``parts`` (anything JSON-serializable, else its repr)."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=repr).encode()).hexdigest()[:24]


def save(art, path: Path) -> None:
    """Write ``art`` (a ``JointArtifacts``) to ``path`` atomically."""
    t = art.targets
    arrays: dict[str, np.ndarray] = {
        "times": t.times,
        "head_relative": t.head_relative,
        "angles": art.angles,
        "landmark_names": np.array(t.landmark_names),
    }
    for side in SIDES:
        arrays[f"wrist_{side}"] = t.wrist[side]
        arrays[f"landmarks_{side}"] = t.landmarks[side]
        arrays[f"valid_{side}"] = t.valid[side]
        arrays[f"hand_valid_{side}"] = t.hand_valid[side]
        arrays[f"status_{side}"] = np.array([str(s) for s in art.status[side]])
        if art.solved_landmarks is not None:
            arrays[f"solved_{side}"] = art.solved_landmarks[side]
    meta = {
        "provenance": art.provenance,
        "hands_solved": art.hands_solved,
        "hold_reasons": {s: [list(r) for r in v] for s, v in art.hold_reasons.items()},
        "reasons": t.reasons,
    }
    arrays["meta"] = np.array(json.dumps(meta, default=str))
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(staging, "wb") as handle:
            np.savez(handle, **arrays)
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def load(path: Path, robot: RobotProfile):
    """Read an entry written by :func:`save`; returns a ``JointArtifacts`` bound to ``robot``."""
    from .artifact import JointArtifacts

    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        targets = Targets(
            times=z["times"],
            head_relative=z["head_relative"],
            wrist={s: z[f"wrist_{s}"] for s in SIDES},
            landmarks={s: z[f"landmarks_{s}"] for s in SIDES},
            landmark_names=tuple(str(n) for n in z["landmark_names"]),
            valid={s: z[f"valid_{s}"] for s in SIDES},
            hand_valid={s: z[f"hand_valid_{s}"] for s in SIDES},
            reasons=meta["reasons"],
        )
        solved = {s: z[f"solved_{s}"] for s in SIDES} if f"solved_{SIDES[0]}" in z else None
        status = {s: np.array(z[f"status_{s}"], dtype=object) for s in SIDES}
        angles = z["angles"]
    holds = {s: [(int(r), str(why)) for r, why in v] for s, v in meta["hold_reasons"].items()}
    return JointArtifacts(
        robot, targets, angles, status, holds, bool(meta["hands_solved"]), meta["provenance"], solved
    )
