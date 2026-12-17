# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write one episode as a LeRobot v2.1 dataset plus a manifest and a diagnostics sidecar.

Parquet needs ``pyarrow`` (the ``conversion`` extra); it is imported when a file is written or read, so the rest
of the SDK works without it.
"""

from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import EvidenceUnavailable, UnevenCadenceError, ValidationError
from .artifact import JointArtifacts
from .evaluation import DATA_PATH, Evaluation, artifact_identity, commands_from_rows, read_published
from .robot import ACTION_SLICES, ACTION_WIDTH, SIDES, STATE_SLICES, STATE_WIDTH
from .targets import pose_9d

#: Largest allowed deviation of a frame interval from the declared period, as a fraction of that period.
CADENCE_TOLERANCE = 0.25
DIAGNOSTICS_PATH = "meta/diagnostics.parquet"
MANIFEST_PATH = "meta/conversion_manifest.json"


@dataclass(frozen=True)
class ConversionResult:
    """What ``convert_episode_to_lerobot`` published."""

    dataset_root: Path
    manifest_path: Path
    diagnostics_path: Path
    frames: int


def _pyarrow():
    """pyarrow and its parquet module, or missing evidence that names the extra."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise EvidenceUnavailable(
            "writing or reading LeRobot parquet needs pyarrow (the conversion extra)"
        ) from exc
    return pa, pq


def pack(art: JointArtifacts) -> tuple[np.ndarray, np.ndarray]:
    """``observation.state`` (N, 85) and ``action`` (N, 76) from the artifacts, by the fixed slice tables."""
    n = art.angles.shape[0]
    names = art.robot.joint_names()
    index = {name: i for i, name in enumerate(names)}
    state, action = np.zeros((n, STATE_WIDTH)), np.zeros((n, ACTION_WIDTH))
    state[:, slice(*STATE_SLICES["head_pose"])] = art.targets.head_relative
    for side in SIDES:
        arm = art.angles[:, [index[j] for j in art.robot.arm_joints[side]]]
        hand = art.angles[:, [index[j] for j in art.robot.hand_joints[side]]]
        wrist = pose_9d(art.targets.wrist[side])
        for table, out in ((STATE_SLICES, state), (ACTION_SLICES, action)):
            out[:, slice(*table[f"{side}_arm"])] = arm
            out[:, slice(*table[f"{side}_hand"])] = hand
            out[:, slice(*table[f"{side}_wrist"])] = wrist
    return state, action


def _info(frames: int, fps: float, art: JointArtifacts) -> dict[str, Any]:
    """The v2.1 ``info.json``."""
    return {
        "codebase_version": "v2.1",
        "robot_type": art.robot.profile_id,
        "total_episodes": 1,
        "total_frames": frames,
        "total_tasks": 1,
        "fps": fps,
        "splits": {"train": "0:1"},
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [STATE_WIDTH]},
            "action": {"dtype": "float32", "shape": [ACTION_WIDTH]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
        },
    }


def _stats(state: np.ndarray, action: np.ndarray, t: np.ndarray, n: int) -> dict[str, Any]:
    """Per-feature statistics in the shape of LeRobot v2.1's ``episodes_stats.jsonl``."""
    columns = {
        "observation.state": state,
        "action": action,
        "timestamp": t.reshape(-1, 1),
        "frame_index": np.arange(n).reshape(-1, 1),
        "episode_index": np.zeros((n, 1)),
        "index": np.arange(n).reshape(-1, 1),
        "task_index": np.zeros((n, 1)),
    }
    return {
        name: {
            "min": values.min(axis=0).tolist(),
            "max": values.max(axis=0).tolist(),
            "mean": values.mean(axis=0).tolist(),
            "std": values.std(axis=0).tolist(),
            "count": [n],
        }
        for name, values in columns.items()
    }


def _modality(art: JointArtifacts) -> dict[str, Any]:
    """Where each named group lives in the state and action vectors, with the joint order."""
    return {
        "state": {k: {"start": a, "end": b} for k, (a, b) in STATE_SLICES.items()},
        "action": {k: {"start": a, "end": b} for k, (a, b) in ACTION_SLICES.items()},
        "joint_names": art.robot.joint_names(),
    }


def write_dataset(art: JointArtifacts, output_dir: str | Path, task: str = "egocap") -> ConversionResult:
    """Stage, validate and publish the dataset; an existing ``output_dir`` is never replaced."""
    pa, pq = _pyarrow()
    output = Path(output_dir)
    if output.exists():
        raise ValidationError(f"{output} already exists; an existing export is preserved")
    staging = output.parent / f".{output.name}.{uuid.uuid4().hex[:8]}.tmp"
    n = art.angles.shape[0]
    rounded = round(art.fps)
    fps = rounded if abs(art.fps - rounded) <= 0.01 * rounded else art.fps
    steps = np.diff(art.times)
    if steps.size and np.abs(steps * fps - 1.0).max() > CADENCE_TOLERANCE:
        worst = int(np.abs(steps * fps - 1.0).argmax())
        raise UnevenCadenceError(
            f"the take is not uniformly sampled at its declared {fps:g} Hz: the interval after row {worst} is "
            f"{steps[worst] * 1e3:.1f} ms against {1e3 / fps:.1f} ms; a LeRobot export cannot represent it"
        )
    state, action = pack(art)
    try:
        (staging / "data/chunk-000").mkdir(parents=True)
        (staging / "meta").mkdir()
        t = (art.times - art.times[0]).astype(np.float32)
        table = pa.table(
            {
                "observation.state": pa.array(state.astype(np.float32).tolist(), pa.list_(pa.float32())),
                "action": pa.array(action.astype(np.float32).tolist(), pa.list_(pa.float32())),
                "timestamp": pa.array(t, pa.float32()),
                "frame_index": pa.array(np.arange(n), pa.int64()),
                "episode_index": pa.array(np.zeros(n, dtype=np.int64)),
                "index": pa.array(np.arange(n), pa.int64()),
                "task_index": pa.array(np.zeros(n, dtype=np.int64)),
            }
        )
        pq.write_table(table, staging / DATA_PATH)
        diagnostics = {"frame_index": np.arange(n), "source_time": art.times}
        for side in SIDES:
            diagnostics[f"{side}_valid"] = art.targets.valid[side]
            diagnostics[f"{side}_hand_valid"] = art.targets.hand_valid[side]
            diagnostics[f"{side}_status"] = [str(s) for s in art.status[side]]
            diagnostics[f"{side}_wrist_target"] = pose_9d(art.targets.wrist[side]).tolist()
            diagnostics[f"{side}_landmarks"] = art.targets.landmarks[side].reshape(n, -1).tolist()
        pq.write_table(pa.table(diagnostics), staging / DIAGNOSTICS_PATH)
        (staging / "meta/info.json").write_text(json.dumps(_info(n, fps, art), indent=2))
        (staging / "meta/episodes_stats.jsonl").write_text(
            json.dumps({"episode_index": 0, "stats": _stats(state, action, t, n)}) + "\n"
        )
        (staging / "meta/modality.json").write_text(json.dumps(_modality(art), indent=2))
        (staging / "meta/episodes.jsonl").write_text(
            json.dumps({"episode_index": 0, "tasks": [task], "length": n}) + "\n"
        )
        (staging / "meta/tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": task}) + "\n")
        manifest = {
            "provenance": art.provenance,
            "frames": n,
            "fps": fps,
            "units": {"position": "m", "angle": "rad", "time": "s"},
            "conventions": {
                "pose_9d": "XYZ then the first two rows of the rotation matrix",
                "landmarks": list(art.targets.landmark_names),
                "frames": {
                    "wrist_target": "robot base",
                    "landmarks": "palm-local (palm frame of the source skeleton)",
                    "head_relative": "first headset frame",
                },
                "hands_solved": art.hands_solved,
            },
            "landmark_names": list(art.targets.landmark_names),
            "hold_reasons": {s: [list(r) for r in v] for s, v in art.hold_reasons.items()},
        }
        (staging / MANIFEST_PATH).write_text(json.dumps(manifest, indent=2, default=str))
        back = pq.read_table(staging / DATA_PATH)
        if back.num_rows != n or len(back.column("action")[0]) != ACTION_WIDTH:
            raise ValidationError("the written dataset failed its own validation")
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return ConversionResult(output, output / MANIFEST_PATH, output / DIAGNOSTICS_PATH, n)


def _private_default_root(path: Path) -> Path:
    """Create ``path`` owner-only, or refuse a directory another account owns or others can write."""
    import os
    import stat

    path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise ValidationError(f"default export directory {path} is not private to this user; set export_dir")
    return path


def _export_root(art: JointArtifacts, settings: dict[str, Any]) -> Path:
    """Where this result's published dataset lives: one directory per artifact identity."""
    import os
    import tempfile

    base = settings.get("export_dir") or settings.get("cache_dir") or os.environ.get("DQT_CACHE_DIR")
    if base:
        base = Path(base)
    else:
        base = _private_default_root(Path(tempfile.gettempdir()) / f"dqt-published-{os.getuid()}")
    return base / "lerobot" / artifact_identity(art)


def published_evaluation(art: JointArtifacts, settings: dict[str, Any]) -> Evaluation:
    """The ``Evaluation`` of the joint rows reopened from the published dataset of ``art`` (written once).

    Every criterion of one episode shares this result, so conversion, writing and reading happen once.
    """
    if art._published is None:
        root = _export_root(art, settings)
        if not (root / MANIFEST_PATH).is_file():
            root.parent.mkdir(parents=True, exist_ok=True)
            try:
                write_dataset(art, root)
            except UnevenCadenceError as error:  # an expected limit of the export, not a failure of scoring
                raise EvidenceUnavailable(str(error)) from error
            except (ValidationError, OSError):  # a concurrent worker's atomic rename may have won
                if not (root / MANIFEST_PATH).is_file():
                    raise
        pub = read_published(root)
        expected = art.times - art.times[0]
        # A truncated or substituted export must not be scored as complete; the file stores float32 seconds.
        if pub.action.shape[0] != len(art.times) or not np.allclose(pub.timestamp, expected, atol=1e-4):
            raise EvidenceUnavailable("the published commands do not match the episode's rows")
        evaluation = Evaluation(
            art.robot, commands_from_rows(pub, art.robot), art.targets, art.status, art.hand_model
        )
        art._published = evaluation
    return art._published
