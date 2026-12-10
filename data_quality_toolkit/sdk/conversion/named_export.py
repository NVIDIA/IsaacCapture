# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publish a conversion as a LeRobot v2.1 dataset whose state and action channels are named, and reopen it.

The derivative uses the delivered export's layout, so ``read_delivered`` reopens it by feature name and the
alignment and encoding diagnostics apply to it unchanged. State row ``i`` is the solved joint angles at row ``i``;
action row ``i`` is the angles ``action_offset_rows`` later, repeating the last row at the end (``hold``).
Neck channels are written only when the caller supplies their values: the conversion does not solve them.
Targets, validity and hold reasons go to the diagnostics sidecar, never into the scored channels.
"""

from __future__ import annotations

import json
import shutil
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import EvidenceUnavailable, ValidationError
from .artifact import JointArtifacts
from .diagnostics import TERMINAL_RULES, ExportRecipe
from .lerobot import ACTION, STATE, Delivered, Embodiment, read_delivered
from .robot import SIDES
from .targets import pose_9d
from .writer import DIAGNOSTICS_PATH, MANIFEST_PATH, _pyarrow

DATA_TEMPLATE = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
#: Layout revision, written to the manifest.
LAYOUT = "named_channels/1"


@dataclass(frozen=True)
class NamedExport:
    """What ``write_named_dataset`` published."""

    root: Path
    frames: int
    channels: int
    recipe: ExportRecipe


def _model_columns(art: JointArtifacts, embodiment: Embodiment) -> list[int]:
    """Indices into the artifacts' joint order of each scored embodiment channel; unavailable on any mismatch."""
    model = {name: i for i, name in enumerate(art.robot.joint_names())}
    wanted = embodiment.joint_names()
    missing = [n for n in wanted if n not in model]
    extra = sorted(set(model) - set(wanted))
    if missing or extra:
        raise EvidenceUnavailable(
            f"the conversion's joints do not match embodiment {embodiment.id!r} "
            f"(missing from the model: {missing[:3]}; not in the embodiment: {extra[:3]})"
        )
    return [model[n] for n in wanted]


def _shifted(angles: np.ndarray, recipe: ExportRecipe) -> np.ndarray:
    """Rows ``i + offset`` of ``angles`` with the last row repeated past the end (the ``hold`` rule)."""
    n = angles.shape[0]
    return angles[np.clip(np.arange(n) + recipe.action_offset_rows, 0, n - 1)]


def write_named_dataset(
    art: JointArtifacts,
    embodiment: Embodiment,
    output_dir: str | Path,
    recipe: ExportRecipe,
    neck: Mapping[str, np.ndarray] | None = None,
    task: str = "egocap",
) -> NamedExport:
    """Stage, validate and publish the named dataset; an existing ``output_dir`` is never replaced."""
    pa, pq = _pyarrow()
    if recipe.terminal not in TERMINAL_RULES:
        raise ValidationError(f"unsupported terminal rule {recipe.terminal!r}")
    if embodiment.angle_unit != "rad":
        raise ValidationError(
            f"the converter writes radians; embodiment {embodiment.id!r} declares a different unit"
        )
    output = Path(output_dir)
    if output.exists():
        raise ValidationError(f"{output} already exists; an existing export is preserved")
    n = art.angles.shape[0]
    columns = _model_columns(art, embodiment)
    neck = dict(neck or {})
    unknown = sorted(set(neck) - set(embodiment.neck_joints))
    if unknown:
        raise ValidationError(f"neck values for names the embodiment does not declare: {unknown}")
    for name, values in neck.items():
        if np.asarray(values).shape != (n,) or not np.all(np.isfinite(values)):
            raise ValidationError(f"neck channel {name} must be one finite value per row")
    names = [*embodiment.joint_names(), *(j for j in embodiment.neck_joints if j in neck)]
    state = np.concatenate(
        [art.angles[:, columns], *(np.asarray(neck[j], dtype=np.float64)[:, None] for j in names[len(columns) :])],
        axis=1,
    )
    action = _shifted(state, recipe)
    rounded = round(art.fps)
    fps = rounded if abs(art.fps - rounded) <= 0.01 * rounded else art.fps
    staging = output.parent / f".{output.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        (staging / "data/chunk-000").mkdir(parents=True)
        (staging / "meta").mkdir()
        table = pa.table(
            {
                STATE: pa.array(state.astype(np.float32).tolist(), pa.list_(pa.float32())),
                ACTION: pa.array(action.astype(np.float32).tolist(), pa.list_(pa.float32())),
                "timestamp": pa.array((art.times - art.times[0]).astype(np.float32), pa.float32()),
                "frame_index": pa.array(np.arange(n), pa.int64()),
                "episode_index": pa.array(np.zeros(n, dtype=np.int64)),
                "index": pa.array(np.arange(n), pa.int64()),
                "task_index": pa.array(np.zeros(n, dtype=np.int64)),
            }
        )
        pq.write_table(table, staging / "data/chunk-000/episode_000000.parquet")
        info = {
            "codebase_version": "v2.1",
            "robot_type": embodiment.id,
            "total_episodes": 1,
            "total_frames": n,
            "total_tasks": 1,
            "fps": fps,
            "splits": {"train": "0:1"},
            "data_path": DATA_TEMPLATE,
            "features": {
                STATE: {"dtype": "float32", "shape": [len(names)], "names": names},
                ACTION: {"dtype": "float32", "shape": [len(names)], "names": names},
                "timestamp": {"dtype": "float32", "shape": [1]},
                "frame_index": {"dtype": "int64", "shape": [1]},
                "episode_index": {"dtype": "int64", "shape": [1]},
                "index": {"dtype": "int64", "shape": [1]},
                "task_index": {"dtype": "int64", "shape": [1]},
            },
        }
        (staging / "meta/info.json").write_text(json.dumps(info, indent=2))
        (staging / "meta/episodes.jsonl").write_text(
            json.dumps({"episode_index": 0, "tasks": [task], "length": n}) + "\n"
        )
        (staging / "meta/tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": task}) + "\n")
        diagnostics: dict[str, Any] = {"frame_index": np.arange(n), "source_time": art.times}
        for side in SIDES:
            diagnostics[f"{side}_valid"] = art.targets.valid[side]
            diagnostics[f"{side}_hand_valid"] = art.targets.hand_valid[side]
            diagnostics[f"{side}_status"] = [str(s) for s in art.status[side]]
            diagnostics[f"{side}_wrist_target"] = pose_9d(art.targets.wrist[side]).tolist()
            diagnostics[f"{side}_landmarks"] = art.targets.landmarks[side].reshape(n, -1).tolist()
        pq.write_table(pa.table(diagnostics), staging / DIAGNOSTICS_PATH)
        manifest = {
            "layout": LAYOUT,
            "embodiment": {"id": embodiment.id, "digest": embodiment.digest},
            "export_recipe": {
                "id": recipe.id,
                "action_offset_rows": recipe.action_offset_rows,
                "terminal": recipe.terminal,
            },
            "provenance": art.provenance,
            "targets": {
                "source": "same_run_stored",
                "file": DIAGNOSTICS_PATH,
                "detail": "pre-IK wrist and palm-local targets of this conversion run, stored beside the commands",
            },
            "frames": n,
            "fps": fps,
            "units": {"position": "m", "angle": "rad", "time": "s"},
            "landmark_names": list(art.targets.landmark_names),
            "hold_reasons": {s: [list(r) for r in v] for s, v in art.hold_reasons.items()},
        }
        (staging / MANIFEST_PATH).write_text(json.dumps(manifest, indent=2, default=str, allow_nan=False))
        reopened = read_delivered(staging)
        if reopened.state.shape != state.shape or not np.allclose(reopened.action, action.astype(np.float32)):
            raise ValidationError("the written named dataset failed its own reopen check")
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return NamedExport(output, n, len(names), recipe)


def reopen_named(root: str | Path) -> tuple[Delivered, dict[str, Any]]:
    """The delivered view of a named derivative and its manifest; unavailable when either cannot be read."""
    root = Path(root)
    try:
        manifest = json.loads((root / MANIFEST_PATH).read_text())
    except (OSError, ValueError) as exc:
        raise EvidenceUnavailable(f"named derivative manifest cannot be read: {exc}") from exc
    if manifest.get("layout") != LAYOUT:
        raise EvidenceUnavailable(f"unsupported derivative layout {manifest.get('layout')!r}")
    return read_delivered(root), manifest
