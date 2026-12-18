# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parquet and JSON output of the writer: staged rows, final data file, episode table, dictionaries, info.json."""

from __future__ import annotations

import ctypes
import errno
import json
import math
import os
import shutil
import sys
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .. import data_sources, schema
from ..types import ShardConfig
from . import media
from .checks import Issue, is_int, is_real, is_rigid

if TYPE_CHECKING:
    from .core import EpisodeWriter, ShardWriter

#: Relative difference between a decoded and a declared frame rate that is still the same rate.
FPS_TOLERANCE = 0.01


def _publish(staging: Path, destination: Path) -> None:
    """Rename ``staging`` to ``destination`` without replacing a directory that appeared there meanwhile.

    On Linux this is one atomic ``renameat2(RENAME_NOREPLACE)``; an existing destination raises
    ``FileExistsError``. Where the call is unavailable, a plain rename replaces an empty destination directory.
    """
    if sys.platform.startswith("linux"):
        renameat2 = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
        if renameat2 is not None:
            at_fdcwd, no_replace = -100, 1
            if renameat2(at_fdcwd, os.fsencode(staging), at_fdcwd, os.fsencode(destination), no_replace) == 0:
                return
            code = ctypes.get_errno()
            if code not in (errno.ENOSYS, errno.EINVAL):
                raise OSError(code, os.strerror(code), str(destination))
    os.rename(staging, destination)


def calibration_columns(
    declared: Mapping[str, Mapping[str, Any]],
) -> tuple[tuple[schema.Column, ...], dict[str, Any]]:
    """Observation columns and descriptors for the calibration features a shard declares."""
    cols: list[schema.Column] = []
    out: dict[str, Any] = {}
    for name, descriptor in declared.items():
        descriptor = dict(descriptor)
        if name.startswith("camera_extrinsics/"):
            cols.append(schema.calibration_column(name, 16))
            descriptor["shape"] = [16]
        elif name.startswith("camera_intrinsics/"):
            cols.append(schema.calibration_column(name, int(descriptor["shape"][0])))
        else:
            continue
        out[name] = descriptor
    return tuple(cols), out


def _numbers(value: Any) -> list[float] | None:
    """``value`` as a list of finite real numbers (bools refused), or None when it is not such a sequence."""
    if isinstance(value, (str, bytes, Mapping)):
        return None
    try:
        items = list(value)
    except TypeError:
        return None
    if not all(is_real(v) and math.isfinite(v) for v in items):
        return None
    return [float(v) for v in items]


def _listed(names: Any) -> list[Any] | None:
    """``names`` as a list, or None when it is absent or not a sequence of names (a string or mapping is not)."""
    if names is None or isinstance(names, (str, bytes, Mapping)):
        return None
    try:
        return list(names)
    except TypeError:
        return None


_SUBTASK_TYPES = ("string", "int64", "float64", "bool", "list<string>")
_STANDARD_SUBTASK = frozenset(
    ("subtask_index", "episode_index", "timestamp_start", "timestamp_end", "source_id", "subtask")
)


def require_dependencies() -> None:
    """Import the optional dependencies up front, so a missing one fails before anything is created."""
    import cv2  # noqa: F401
    import pyarrow  # noqa: F401
    import pyarrow.parquet  # noqa: F401


def check_subtask_values(attributes: Mapping[str, Any], declared: Mapping[str, Any]) -> str | None:
    """A message for the first attribute whose value does not fit its declared column type, or None."""
    for name, value in attributes.items():
        kind = declared[name]["type"]
        if kind == "string":
            ok = isinstance(value, str)
        elif kind == "int64":
            ok = is_int(value) and -(2**63) <= value < 2**63
        elif kind == "float64":
            ok = is_real(value) and math.isfinite(value)
        elif kind == "bool":
            ok = isinstance(value, bool)
        else:
            ok = isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value)
        if not ok:
            return f"attribute {name} must be a {kind}"
    return None


def check_calibration_features(declared: Any, views: Collection[str]) -> str | None:
    """A message for the first malformed calibration feature declaration, or None."""
    if not isinstance(declared, Mapping):
        return "calibration_features must be a mapping"
    for name, descriptor in declared.items():
        if not isinstance(name, str) or not name.startswith(("camera_intrinsics/", "camera_extrinsics/")):
            return f"{name!r} is not a camera_intrinsics/<cam> or camera_extrinsics/T_<i>_<j> feature"
        if not name.split("/", 1)[1]:
            return f"{name!r} names no camera"
        if not isinstance(descriptor, Mapping):
            return f"{name} descriptor must be a mapping"
        if name.startswith("camera_extrinsics/"):
            if descriptor.get("per_frame") is not True:
                return f"{name} must declare per_frame: true"
            continue
        if schema.IMAGE_PREFIX + name.split("/", 1)[1] not in views:
            return f"{name} names a view that is not declared in config.views"
        shape = descriptor.get("shape")
        if (
            isinstance(shape, (str, bytes, Mapping))
            or not hasattr(shape, "__len__")
            or len(shape) != 1
            or not is_int(shape[0])
            or shape[0] <= 0
        ):
            return f"{name} needs a one-dimensional positive integer shape"
        frame = descriptor.get("frame")
        if frame is not None:
            if not isinstance(frame, Mapping):
                return f"{name} frame must be a mapping"
            for key in ("width", "height"):
                if key in frame and (not is_int(frame[key]) or frame[key] <= 0):
                    return f"{name} frame.{key} must be a positive integer"
    return None


def check_subtask_columns(declared: Any) -> str | None:
    """A message for the first malformed extra subtask column declaration, or None."""
    if not isinstance(declared, Mapping):
        return "subtask_columns must be a mapping"
    for name, descriptor in declared.items():
        if not isinstance(name, str) or not name or name in _STANDARD_SUBTASK:
            return f"{name!r} is not a usable extra subtask column name"
        if not isinstance(descriptor, Mapping) or descriptor.get("type") not in _SUBTASK_TYPES:
            return f"{name} needs a type, one of {_SUBTASK_TYPES}"
    return None


def check_calibration(
    calibration: Any, config: ShardConfig, validated: dict[str, tuple[Any, list[Any], list[float]]] | None = None
) -> tuple[list[Issue], list[str], dict[str, Any]]:
    """Backfill findings, hard errors and the first error's evidence for one episode's calibration.

    When ``validated`` is given, it receives ``(model, parameter names, intrinsics)`` for each view that passed,
    so ``check_calibration_consistency`` does not parse them again."""
    findings: list[Issue] = []
    errors: list[str] = []
    where: dict[str, Any] = {}

    def bad(message: str, **evidence: Any) -> None:
        errors.append(message)
        if not where and evidence:
            where.update(evidence)

    if not isinstance(calibration, Mapping):
        return findings, ["calibration must be a mapping"], where
    views = calibration.get("views", {})
    extrinsics = calibration.get("extrinsics", {})
    if not isinstance(views, Mapping):
        errors.append("calibration.views must be a mapping")
        views = {}
    if not isinstance(extrinsics, Mapping):
        errors.append("calibration.extrinsics must be a mapping")
        extrinsics = {}
    for video_id in config.views:
        if video_id not in views:
            errors.append(f"calibration.views lacks {video_id!r}")
            continue
        entry = views[video_id]
        if entry is None:
            findings.append(
                Issue("backfill.calibration", f"{video_id} calibration unavailable", video_id=video_id)
            )
            continue
        if not isinstance(entry, Mapping):
            errors.append(f"{video_id} calibration must be a mapping or an explicit null")
            continue
        listed, values = _listed(entry.get("parameter_names")), _numbers(entry.get("intrinsics"))
        if not isinstance(entry.get("model"), str) or not entry.get("model"):
            errors.append(f"{video_id} calibration needs a model name")
        elif not listed or not all(isinstance(n, str) and n for n in listed):
            errors.append(f"{video_id} parameter_names must be a nonempty sequence of names")
        elif not values or len(values) != len(listed):
            bad(
                f"{video_id} intrinsics must be finite numbers, as many as parameter_names",
                video_id=video_id, field=f"calibration.views.{video_id}.intrinsics",
                observed=len(values or ()), expected=len(listed), unit="parameters",
            )  # fmt: skip
        else:
            if validated is not None:
                validated[video_id] = (entry["model"], listed, values)
            declared = config.calibration_features.get(
                "camera_intrinsics/" + video_id.removeprefix(schema.IMAGE_PREFIX)
            )
            if declared is not None and len(values) != declared["shape"][0]:
                bad(
                    f"{video_id} has {len(values)} intrinsics but its declared shape is {declared['shape'][0]}",
                    video_id=video_id,
                    field=f"calibration.views.{video_id}.intrinsics",
                    observed=len(values),
                    expected=declared["shape"][0],
                    unit="parameters",
                )
    for name, matrix in extrinsics.items():
        if matrix is None:
            findings.append(Issue("backfill.extrinsics", f"{name} unavailable", field=str(name)))
            continue
        try:
            arr = np.array(matrix, dtype=np.float64)
        except (TypeError, ValueError):
            arr = None
        if arr is None or not is_rigid(arr):
            bad(
                f"extrinsic {name} is not a rigid 4x4 transform",
                field=f"calibration.extrinsics.{name}",
                observed="nonrigid",
                expected="rigid 4x4",
            )
    return findings, errors, where


#: Parameter names that carry a pinhole focal length; each must be positive.
_FOCAL_NAMES = frozenset({"fx", "fy"})


def check_calibration_consistency(
    validated: Mapping[str, tuple[Any, list[Any], list[float]]],
) -> tuple[list[str], dict[str, Any]]:
    """Messages and the first one's evidence for intrinsics that are well formed but cannot describe a camera.

    ``validated`` is what ``check_calibration`` collected. Every model is checked for repeated parameter names;
    the ``pinhole`` model also needs positive ``fx`` and ``fy``. Names are never reordered or matched against a
    canonical order, and other models receive only the model-independent check."""
    problems: list[str] = []
    where: dict[str, Any] = {}
    for video_id, (model, names, values) in validated.items():
        pinhole = str(model).lower() == "pinhole"
        seen: set[Any] = set()
        for name, value in zip(names, values, strict=True):
            if name in seen:
                found = (f"{video_id} repeats parameter name {name!r}", name, "each name once")
            elif pinhole and name in _FOCAL_NAMES and not value > 0.0:
                found = (f"{video_id} {name} must be positive, got {value:g}", value, "> 0")
            else:
                seen.add(name)
                continue
            seen.add(name)
            problems.append(found[0])
            if not where:
                where.update(
                    video_id=video_id, field=f"calibration.views.{video_id}.intrinsics",
                    observed=found[1], expected=found[2],
                )  # fmt: skip
    return problems, where


# -- staged rows ---------------------------------------------------------------------------------------------
def _pa():
    import pyarrow as pa

    return pa


def _staging_schema(shard: ShardWriter):
    if shard.staging_schema is not None:
        return shard.staging_schema
    pa = _pa()
    fields = [pa.field("frame_index", pa.int64()), pa.field("timestamp", pa.float64())]
    for col in schema.SUPPLIED_COLUMNS:
        base = pa.int64() if col.kind == "int64" else pa.float32()
        fields.append(pa.field(col.name, pa.list_(base, col.length) if col.length else base))
    for name, d in shard.declared.items():
        if d.get("per_frame"):
            fields.append(pa.field(name, pa.list_(pa.float64(), 16)))
    shard.staging_schema = pa.schema(fields)
    return shard.staging_schema


def _scalar(fields: dict[str, Any], name: str) -> float | int:
    value = float(fields[name])
    return int(value) if name.endswith("_hand_mask") else value


def _vector(values: list[np.ndarray], length: int, typ) -> Any:
    pa = _pa()
    flat = np.concatenate([np.asarray(v).reshape(-1) for v in values]) if values else np.empty(0)
    return pa.FixedSizeListArray.from_arrays(pa.array(flat, type=typ), length)


def append_rows(episode: EpisodeWriter, rows: list[dict[str, Any]]) -> Any:
    """Write ``rows`` as one row group of the episode's staging file; the file opens on first use."""
    import pyarrow.parquet as pq

    sch = _staging_schema(episode.shard)
    if episode.rows_file is None:
        path = episode.shard.staging / ".rows" / f"episode_{episode.index:03d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        episode.rows_handle = path.open("wb")
        episode.rows_file = pq.ParquetWriter(episode.rows_handle, sch)
    arrays = []
    for f in sch:
        if f.name == "frame_index":
            arrays.append(_pa().array([r["frame_index"] for r in rows], f.type))
        elif f.name == "timestamp":
            arrays.append(_pa().array([r["timestamp"] for r in rows], f.type))
        elif f.name in episode.unavailable:
            arrays.append(_pa().nulls(len(rows), f.type))
        elif _pa().types.is_fixed_size_list(f.type):
            arrays.append(_vector([r["fields"][f.name] for r in rows], f.type.list_size, f.type.value_type))
        else:
            arrays.append(_pa().array([_scalar(r["fields"], f.name) for r in rows], f.type))
    episode.rows_file.write_table(_pa().Table.from_arrays(arrays, schema=sch))
    episode.rows_handle.flush()
    return episode.rows_file


# -- episode close -------------------------------------------------------------------------------------------
def close_rows(episode: EpisodeWriter) -> None:
    """Finish the episode's staging file; runs on the row thread, after every row of the episode is written."""
    if episode.rows_file is not None:
        try:
            episode.rows_file.close()
        finally:
            episode.rows_handle.close()  # always released; the footer's error, if any, is the one raised


def finalize_episode(episode: EpisodeWriter) -> None:
    """Verify one episode's rows, videos and annotations; on success append its rows to the shard data file."""
    import pyarrow.parquet as pq

    shard = episode.shard

    def block(code: str, message: str, phase: str = "episode_close", **where: Any) -> None:
        shard.emit(code, message, phase=phase, episode=episode, effect="publication_blocked", **where)

    def fail(code: str, message: str, phase: str, **where: Any) -> None:
        """A missing, unreadable or unidentifiable video file: there is nothing to publish for it."""
        block(code, message, phase, hard=True, **where)

    path = shard.staging / ".rows" / f"episode_{episode.index:03d}.parquet"
    stamps = pq.read_table(path, columns=["timestamp"]).column(0).to_numpy() if path.exists() else np.empty(0)
    frames = len(stamps)
    stored = stamps.astype(np.float32)
    broken = ~np.isfinite(stored)
    broken[1:] |= ~(stored[1:] > stored[:-1])
    if frames and broken.any():
        at = int(np.argmax(broken))
        block(
            "episode.timestamp_integrity",
            f"stored timestamp {float(stored[at])!r} at frame {at} is not finite and greater than the one before",
            frame_index=at, field="timestamp", observed=float(stored[at]),
            expected=float(stored[at - 1]) if at else None, unit="s",
        )  # fmt: skip
    shard.validator.audit_episode(episode, path)
    if frames == 0:
        block(
            "episode.required_source", "the episode has no observations",
            field="observations", observed=0, expected=1, unit="data items",
        )  # fmt: skip
    decoded: dict[str, int] = {}
    no_data: set[str] = set()
    for video_id in shard.config.views:
        if shard._cancelled:
            return
        entry = episode.videos.get(video_id)
        if entry is not None and entry.get("failed"):
            continue
        if entry is None or entry["frames"] is None:
            no_data.add(video_id)
            block(
                "episode.required_source", f"{video_id} was not submitted",
                video_id=video_id, observed=0, expected=1, unit="data items",
            )  # fmt: skip
            continue
        shard.validator.await_video(episode, video_id)
        if not entry["path"].is_file():
            fail(
                "video.missing", f"{video_id} has no file at its reserved path", "video",
                video_id=video_id, path=str(entry["path"].relative_to(shard.staging)),
            )  # fmt: skip
            continue
        try:
            info = media.probe(entry["path"])
        except OSError as error:
            fail("video.unreadable", f"{video_id}: {error}", "video", video_id=video_id)
            continue
        entry["info"] = info
        decoded[video_id] = info.frames
        if info.start is None or info.end is None:
            block(
                "video.interval",
                f"{video_id}: the presentation interval could not be read from every packet (ffprobe is required)",
                "video", video_id=video_id,
            )  # fmt: skip
        frame = (
            shard.config.calibration_features.get(
                "camera_intrinsics/" + video_id.removeprefix(schema.IMAGE_PREFIX)
            )
            or {}
        ).get("frame")
        if frame and any(k in frame for k in ("width", "height")):
            declared = (frame.get("width", info.width), frame.get("height", info.height))
            if declared != (info.width, info.height):
                block(
                    "video.resolution",
                    f"{video_id} decodes at {info.width}x{info.height}, but its calibration frame is "
                    f"{declared[0]}x{declared[1]}",
                    "video",
                    video_id=video_id,
                    observed=[info.width, info.height],
                    expected=list(declared),
                    unit="pixels",
                )
        known = shard.geometry.get(video_id)
        if (
            known is None
            and info.codec
            and min(info.width, info.height) > 0
            and info.frames > 0
            and entry["frames"]
        ):
            # The first usable file in episode order sets this camera's size and codec for the shard.
            known = shard.geometry[video_id] = (info.width, info.height, info.codec)
        if known is not None and (info.width, info.height) != known[:2]:
            block(
                "video.resolution",
                f"{video_id} decodes at {info.width}x{info.height}, but the shard's first file is "
                f"{known[0]}x{known[1]}",
                "video",
                video_id=video_id,
                observed=[info.width, info.height],
                expected=[known[0], known[1]],
                unit="pixels",
            )
        rate, rate_problem = _rate(info, entry.get("timing"), stamps, shard.config.fps)
        if rate_problem:
            block("video.fps", f"{video_id}: {rate_problem}", "video", video_id=video_id)
        elif not (math.isfinite(rate) and rate > 0):
            shard.emit(
                "video.fps.unverified", f"{video_id} frame rate could not be read", phase="video", episode=episode,
                severity="warning", effect="continues", video_id=video_id,
            )  # fmt: skip
        elif abs(rate - shard.config.fps) > FPS_TOLERANCE * shard.config.fps:
            block(
                "video.fps", f"{video_id} decodes at {rate:g} fps", "video", video_id=video_id,
                observed=rate, expected=shard.config.fps, unit="fps",
            )  # fmt: skip
        if info.codec is None:
            fail(
                "video.codec.unrecognized",
                f"{video_id}: the codec could not be identified",
                "video",
                video_id=video_id,
            )
        elif known is not None and info.codec != known[2]:
            block(
                "video.codec", f"{video_id} is {info.codec}, but the shard's first file is {known[2]}", "video",
                video_id=video_id, observed=info.codec, expected=known[2],
            )  # fmt: skip
        if entry["frames"] == 0:
            no_data.add(video_id)
            block(
                "episode.required_source", f"{video_id} delivered no images",
                video_id=video_id, observed=0, expected=1, unit="data items",
            )  # fmt: skip
        elif info.frames != entry["frames"]:
            block(
                "video.frame_count_mismatch",
                f"{video_id}: decoded {info.frames} images, {entry['frames']} reported",
                "video", video_id=video_id, observed=info.frames, expected=entry["frames"], unit="frames",
            )  # fmt: skip
        for issue in media.encoder_findings(entry["path"], video_id, info.packets):
            shard.emit_issue(issue, episode)
    for video_id, count in decoded.items():
        if video_id not in no_data and count != frames:
            others = ", ".join(f"{v} ({n})" for v, n in decoded.items() if v != video_id)
            block(
                "video.frame_parity",
                f"{video_id} decodes {count} images for {frames} observation rows"
                + (f"; compared with {others}" if others else ""),
                video_id=video_id, observed=count, expected=frames, unit="frames",
            )  # fmt: skip
    shard.validator.episode_verified(episode, stamps, decoded)
    tier, per_frame = _annotations(episode, stamps, block)
    if not episode.blocked:
        shard.sink.add_episode(episode, stamps, tier, per_frame)


def _rate(info, timing, stamps, nominal) -> tuple[float, str | None]:
    """``(frame rate, problem)`` for ``video.fps``: the container's rate, or, when a ``capture`` timing declares
    omitted exposures, the rate with those intervals restored. The declaration counts only when the presentation
    times match ``stamps`` and the intervals themselves show that many missing frames."""
    omitted = getattr(timing, "omitted_frames", 0)
    if not omitted:
        return info.fps, None
    try:
        pts = sorted(float(line.split(",")[0]) for line in (info.packets or "").splitlines() if line.strip())
    except ValueError:
        pts = []
    if timing.basis != "capture" or len(pts) < 2 or len(pts) != len(stamps) or not np.isfinite(pts).all():
        return info.fps, "declared omitted frames need capture timing and one presentation time per row"
    steps = np.diff(pts)
    if (steps <= 0).any():
        return info.fps, "declared omitted frames need strictly increasing presentation times"
    tolerance = 1.5 / 90000 + float(np.abs(stamps).max()) * 2.0**-23
    if not np.allclose(np.asarray(pts) - pts[0], stamps - stamps[0], rtol=0, atol=tolerance):
        return info.fps, "the presentation times do not match the row timestamps"
    seen = int(np.maximum(np.rint(steps * nominal) - 1, 0).sum())
    if seen != omitted:
        return info.fps, f"{omitted} omitted frames declared, the presentation intervals show {seen}"
    return (len(pts) - 1 + omitted) / (pts[-1] - pts[0]), None


def _annotations(episode, stamps, err):
    """``(tier, subtask occurrence index per frame)``; every frame belongs to exactly one occurrence for T1_T2."""
    subs = sorted(episode.subtasks, key=lambda s: s["start"])
    if not subs:
        return "T1", np.full(len(stamps), schema.NO_SUBTASK)
    if len(stamps) == 0:
        return "T1_T2", np.empty(0, dtype=np.int64)
    for a, b in zip(subs, subs[1:], strict=False):
        if a["end"] != b["start"]:
            err(
                "subtask.coverage",
                f"intervals must meet: {a['label']!r} ends {a['end']}, {b['label']!r} starts {b['start']}",
            )
    # Cover both the supplied clock and its delivered float32 representation; label the delivered values.
    stored = stamps.astype(np.float32).astype(np.float64)
    if subs[0]["start"] > min(stamps[0], stored[0]) or subs[-1]["end"] <= max(stamps[-1], stored[-1]):
        err("subtask.coverage", "intervals must cover the episode up to and including its last observation")
    starts = np.array([s["start"] for s in subs])
    which = np.searchsorted(starts, stored, side="right") - 1
    if np.any(which < 0) or any(stored[i] >= subs[w]["end"] for i, w in enumerate(which) if w >= 0):
        err("subtask.coverage", "an observation lies outside every subtask interval")
    _empty_occurrences(episode, subs, which)
    return "T1_T2", which


#: Most ``subtask.no_observations`` findings reported for one episode.
MAX_EMPTY_REPORTS = 5


def _empty_occurrences(episode, subs, which) -> None:
    """Warn about occurrences no stored row was assigned to; ``which`` is the per-row occurrence index."""
    held = np.bincount(which[which >= 0], minlength=len(subs))
    for sub in np.flatnonzero(held == 0)[:MAX_EMPTY_REPORTS]:
        occurrence = subs[int(sub)]
        episode.shard.emit(
            "subtask.no_observations",
            f"subtask occurrence {int(sub)} ({occurrence['label']!r}, "
            f"{occurrence['start']:g}-{occurrence['end']:g} s) holds no stored observation",
            phase="episode_close", severity="warning", episode=episode, source_id=occurrence["source_id"],
            observed=0, expected=1, unit="observations",
        )  # fmt: skip


# -- shard-level tables --------------------------------------------------------------------------------------
def _dictionary(mapping: dict[str, int], value: str | None) -> int:
    if value is None:
        return -1
    return mapping.setdefault(value, len(mapping))


class ShardSink:
    """Accumulates shard-level state on the worker thread and publishes the shard."""

    def __init__(self, shard: ShardWriter) -> None:
        self.shard = shard
        self.tasks: dict[str, int] = {}
        self.environments: dict[str, int] = {}
        self.scenes: dict[str, int] = {}
        self.labels: dict[str, int] = {}
        self.records: list[dict[str, Any]] = []
        self.subtask_rows: list[dict[str, Any]] = []
        self.total_frames = 0
        self.writer: Any = None
        self.views: dict[str, tuple[int, int, str]] = {}
        self._schema = schema.arrow_schema(shard.extra)
        self.data_schema = self._schema
        self.episodes_schema: Any = None

    def add_episode(self, episode, stamps, tier, which) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        shard, m = self.shard, episode.metadata
        subs = sorted(episode.subtasks, key=lambda s: s["start"])
        for s in subs:
            self.subtask_rows.append(
                {**s, "episode_index": episode.index, "subtask_index": _dictionary(self.labels, s["label"])}
            )
        task = _dictionary(self.tasks, m.get("task"))
        env = _dictionary(self.environments, m.get("environment"))
        scene = _dictionary(self.scenes, m.get("scene"))
        if self.writer is None:
            path = shard.staging / schema.DATA_PATH.format(chunk_index=0, file_index=0)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.writer = pq.ParquetWriter(path, self._schema)
        start = self.total_frames
        offset = 0
        label_ids = np.array([self.labels[s["label"]] for s in subs], dtype=np.int64)
        source = pq.ParquetFile(shard.staging / ".rows" / f"episode_{episode.index:03d}.parquet")
        for batch in source.iter_batches(batch_size=4096):
            n = batch.num_rows
            cols = {
                "index": pa.array(np.arange(start + offset, start + offset + n), pa.int64()),
                "episode_index": pa.array(np.full(n, episode.index), pa.int64()),
                "frame_index": batch.column("frame_index"),
                "timestamp": batch.column("timestamp").cast(pa.float32()),
                "task_index": pa.array(np.full(n, task), pa.int64()),
                "subtask_index": pa.array(
                    label_ids[which[offset : offset + n]] if len(subs) else np.full(n, schema.NO_SUBTASK),
                    pa.int64(),
                ),
                "environment_index": pa.array(np.full(n, env), pa.int64()),
                "scene_index": pa.array(np.full(n, scene), pa.int64()),
                "scene_id": pa.array([m.get("scene_id")] * n, pa.large_string()),
                "collector_id": pa.array([m.get("collector_id")] * n, pa.large_string()),
            }
            for col in schema.SUPPLIED_COLUMNS:
                cols[col.name] = batch.column(col.name)
            for col in shard.extra:
                if col.name in batch.schema.names:
                    cols[col.name] = batch.column(col.name)
                else:
                    cols[col.name] = self._intrinsics(episode, col, n)
            self.writer.write_table(
                pa.Table.from_arrays([cols[f.name] for f in self._schema], schema=self._schema)
            )
            offset += n
        self.total_frames += offset
        record = {
            "index": episode.index, "length": offset, "from": start, "to": start + offset, "tier": tier,
            "metadata": m, "calibration": episode.calibration, "videos": {},
            "unavailable": sorted(episode.unavailable),
        }  # fmt: skip
        for video_id, entry in episode.videos.items():
            info = entry["info"]
            self.views.setdefault(video_id, shard.geometry.get(video_id) or (info.width, info.height, info.codec))
            record["videos"][video_id] = (info.start, info.end, episode.index)
        self.records.append(record)
        os.remove(shard.staging / ".rows" / f"episode_{episode.index:03d}.parquet")

    def _intrinsics(self, episode, col, n):
        pa = _pa()
        view = episode.calibration.get("views", {}).get(schema.IMAGE_PREFIX + col.name.split("/", 1)[1])
        values = list(view["intrinsics"]) if view else [math.nan] * col.length
        return pa.FixedSizeListArray.from_arrays(
            pa.array(np.tile(np.array(values, dtype=np.float64), n)), col.length
        )

    # -- publication ------------------------------------------------------------------------------------------
    def finish(self) -> None:
        """Publish the shard if nothing blocks it; the outcome is reported through validation findings only."""
        shard = self.shard

        def block(code: str, message: str) -> None:
            shard.emit(code, message, phase="shard_close", effect="publication_blocked", hard=True)

        if self.writer is not None:
            self.writer.close()
        if not shard.episodes:
            block("shard.empty", "a shard needs at least one episode")
        if shard.episodes and (shard.failed or len(self.records) != len(shard.episodes)):
            block("shard.incomplete", "an episode did not verify; nothing is published")
        hours = sum(r["length"] for r in self.records) / shard.config.fps / 3600
        if hours > schema.MAX_SHARD_HOURS:
            block("shard.hours", f"shard exceeds the {schema.MAX_SHARD_HOURS:g} hour limit")
        if shard.failed:
            return
        try:
            self._write_metadata()
            shard.validator.audit_shard(self)
            if shard.failed:
                return
            problem = self._self_check()
            if problem:
                block("shard.verify", problem)
                return
            shard._await_deliveries()  # a parked handler or unreadable spill settles before the final check
            if shard._findings.lost:
                shard.emit(
                    "writer.io_failed",
                    "validation findings were lost before delivery; nothing is published",
                    phase="shard_close",
                    effect="publication_blocked",
                    hard=True,
                )
                return
            shutil.rmtree(shard.staging / ".rows", ignore_errors=True)
            _publish(shard.staging, shard.destination)
        except OSError as error:
            block("shard.publish", f"{type(error).__name__}: {error}")
            return
        shard.published = True

    def _write_metadata(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        shard, root = self.shard, self.shard.staging
        d = root / schema.DICTIONARY_DIR
        d.mkdir(parents=True, exist_ok=True)
        for name, column, mapping in (
            ("tasks", "task", self.tasks),
            ("environments", "environment", self.environments),
            ("scenes", "scene", self.scenes),
        ):  # fmt: skip
            table = pa.table(
                {
                    f"{column}_index": pa.array(list(mapping.values()), pa.int64()),
                    column: pa.array(list(mapping), pa.string()),
                }
            )
            pq.write_table(
                table.replace_schema_metadata(schema.pandas_index_metadata(column, [f"{column}_index"])),
                d / f"{name}.parquet",
            )
        self._write_subtasks(d / "subtasks.parquet")
        self._write_episodes()
        info = {
            "codebase_version": schema.CODEBASE_VERSION, "data_format_version": schema.DATA_FORMAT_VERSION,
            "total_episodes": len(self.records), "total_frames": self.total_frames, "total_tasks": len(self.tasks),
            "total_videos": len(self.records) * len(self.views), "total_chunks": 1, "chunks_size": 200,
            "fps": shard.config.fps, "splits": {"train": f"0:{len(self.records)}"},
            "data_path": schema.DATA_PATH, "video_path": schema.VIDEO_PATH, "delivery_layout": shard.config.layout,
            "features": schema.features(self.views, shard.config.fps, shard.extra, shard.declared),
        }  # fmt: skip
        extensions: dict[str, Any] = {}
        if any(r["unavailable"] for r in self.records):
            extensions[schema.UNAVAILABLE_COLUMN] = schema.UNAVAILABLE_FIELDS_VERSION
        if shard.config.recorded_with_mock_data:
            extensions[schema.MOCK_DATA_KEY] = True
        if shard.data_sources is not None:
            extensions[data_sources.KEY] = shard.data_sources
        if extensions:
            info[schema.EXTENSION_KEY] = extensions
        (root / "meta").mkdir(exist_ok=True)
        (root / "meta" / "info.json").write_text(json.dumps(info, indent=2, sort_keys=True))

    def _write_subtasks(self, path: Path) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        rows = self.subtask_rows
        extra = self.shard.config.subtask_columns
        cols = {
            "subtask_index": pa.array([r["subtask_index"] for r in rows], pa.int64()),
            "episode_index": pa.array([r["episode_index"] for r in rows], pa.int64()),
            "timestamp_start": pa.array([r["start"] for r in rows], pa.float64()),
            "timestamp_end": pa.array([r["end"] for r in rows], pa.float64()),
            "source_id": pa.array([r["source_id"] for r in rows], pa.string()),
            "subtask": pa.array([r["label"] for r in rows], pa.string()),
        }
        for name, d in extra.items():
            typ = {
                "string": pa.string(),
                "int64": pa.int64(),
                "float64": pa.float64(),
                "bool": pa.bool_(),
                "list<string>": pa.list_(pa.string()),
            }[d["type"]]
            cols[name] = pa.array([r["attributes"].get(name) for r in rows], typ)
        table = pa.table(cols).replace_schema_metadata(
            schema.pandas_index_metadata("subtask", [c for c in cols if c != "subtask"])
        )
        pq.write_table(table, path)

    def _write_episodes(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        cols: dict[str, tuple[Any, list]] = {}

        def put(name, typ, value):
            cols.setdefault(name, (typ, []))[1].append(value)

        shard = self.shard
        extr = sorted(
            {k for r in self.records for k in r["calibration"].get("extrinsics", {})}
            | {n.split("/", 1)[1] for n, d in shard.declared.items() if d.get("per_frame")}
        )
        with_availability = any(rec["unavailable"] for rec in self.records)
        for r in self.records:
            m, cal = r["metadata"], r["calibration"]
            put("episode_index", pa.int64(), r["index"])
            put("length", pa.int64(), r["length"])
            put("data/chunk_index", pa.int64(), 0)
            put("data/file_index", pa.int64(), 0)
            put("dataset_from_index", pa.int64(), r["from"])
            put("dataset_to_index", pa.int64(), r["to"])
            put("meta/episodes/chunk_index", pa.int64(), 0)
            put("meta/episodes/file_index", pa.int64(), 0)
            for video_id in self.views:
                lo, hi, file_index = r["videos"][video_id]
                put(f"videos/{video_id}/chunk_index", pa.int64(), 0)
                put(f"videos/{video_id}/file_index", pa.int64(), file_index)
                put(f"videos/{video_id}/from_timestamp", pa.float64(), lo)
                put(f"videos/{video_id}/to_timestamp", pa.float64(), hi)
                suffix = video_id.removeprefix(schema.IMAGE_PREFIX)
                view = cal.get("views", {}).get(video_id)
                put(f"camera_model/{suffix}", pa.large_string(), view and view["model"])
                put(
                    f"camera_intrinsics_parameter_names/{suffix}",
                    pa.list_(pa.large_string()),
                    view and list(view["parameter_names"]),
                )
                put(
                    f"camera_intrinsics/{suffix}",
                    pa.list_(pa.float64()),
                    view and [float(v) for v in view["intrinsics"]],
                )
            for name in extr:
                matrix = cal.get("extrinsics", {}).get(name)
                put(
                    f"camera_extrinsics/{name}",
                    pa.list_(pa.float64()),
                    None if matrix is None else [float(v) for v in np.asarray(matrix).reshape(16)],
                )
            for key in ("episode_id", "rig_id", "country", "capture_privacy"):
                put(key, pa.large_string(), m.get(key))
            put("annotation_tier", pa.large_string(), r["tier"])
            if shard.config.layout == "packaging":
                put("vendor_id", pa.large_string(), shard.config.vendor_id)
            else:
                put("task_diversity_id", pa.large_string(), m.get("task_diversity_id"))
            put("tasks", pa.list_(pa.string()), [m["task"]] if m.get("task") else [])
            if with_availability:
                put(schema.UNAVAILABLE_COLUMN, pa.list_(pa.large_string()), r["unavailable"])
        table = pa.table({k: pa.array(v, t) for k, (t, v) in cols.items()})
        self.episodes_schema = table.schema
        path = self.shard.staging / schema.EPISODES_PATH.format(chunk_index=0, file_index=0)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)

    def _self_check(self) -> str | None:
        import pyarrow.parquet as pq

        root = self.shard.staging
        data = root / schema.DATA_PATH.format(chunk_index=0, file_index=0)
        if pq.ParquetFile(data).metadata.num_rows != self.total_frames:
            return "data file row count differs from the written total"
        eps_rows = pq.ParquetFile(
            root / schema.EPISODES_PATH.format(chunk_index=0, file_index=0)
        ).metadata.num_rows
        if eps_rows != len(self.records):
            return "episode table row count differs from the written episodes"
        return None
