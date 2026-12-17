# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The converter-owned ``native_glove`` shard extension: every original glove sample of an episode whose canonical
hand geometry is unavailable, so the recording is not lost with the camera-space joints it could not produce.

One row per recorded glove sample, keyed by ``(episode_index, sample_index)``. Poses are the recorded 25 x 4 x 4
matrices flattened row-major in recorded order and frame; times are the recorded seconds; per-joint validity is a
list of 25 booleans, or null as a whole when the take never recorded it. Nothing is aligned, repaired or inferred,
and no camera-space position may be derived from these rows.

``source`` names the recorded glove stream of each row. Per side, ``raw`` and ``robot`` hold the stream's 22-value
joint channels, null where the stream has none. The poses come from the stream's own keypoint array."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .metadata import AVATAR_CHANNELS, CHANNEL_JOINTS, SIDES, geometry_fields, pose_array

if TYPE_CHECKING:
    from .prepare import Prepared

KEY = "native_glove"
VERSION = 1
RELATIVE_PATH = "extensions/native_glove/v1/samples.parquet"
EXTENSION_KEY = "isaac_capture_extensions"
JOINTS = 25
_BATCH = 4096


def needed(item: Prepared) -> bool:
    """Whether the episode's canonical hand output is unavailable and the take has a glove stream to preserve."""
    return bool(item.unavailable & geometry_fields(SIDES)) and item.glove in item.take.numeric


def _schema() -> Any:
    import pyarrow as pa

    fields = [
        pa.field("episode_index", pa.int64()),
        pa.field("sample_index", pa.int64()),
        pa.field("capture_time", pa.float64()),
        pa.field("receive_time", pa.float64()),
    ]
    for side in SIDES:
        fields.append(pa.field(f"{side}_hand_pose", pa.list_(pa.float64(), JOINTS * 16)))
        fields.append(pa.field(f"{side}_hand_joint_valid", pa.list_(pa.bool_())))
    fields.append(pa.field("source", pa.string(), nullable=False))
    for side in SIDES:
        fields.extend(
            pa.field(f"{side}_hand_joints_{c}", pa.list_(pa.float64(), CHANNEL_JOINTS)) for c in AVATAR_CHANNELS
        )
    return pa.schema(fields)


def _slice(item: Prepared, name: str, start: int, stop: int) -> np.ndarray:
    """Rows ``[start, stop)`` of one recorded array, read from the file without loading the rest."""
    return np.asarray(item.take.group[item.glove][name][start:stop])


def _sample_columns(item: Prepared, start: int, stop: int, episode: int) -> dict[str, Any]:
    """The columns of samples ``[start, stop)`` of one episode as Arrow arrays, straight from the recorded arrays."""
    import pyarrow as pa

    take, glove = item.take, item.glove
    count = stop - start
    out: dict[str, Any] = {
        "episode_index": pa.array(np.full(count, episode, np.int64)),
        "sample_index": pa.array(np.arange(start, stop, dtype=np.int64)),
        "capture_time": pa.array(_slice(item, "capture_time", start, stop).astype(np.float64)),
    }
    out["receive_time"] = (
        pa.array(_slice(item, "receive_time", start, stop).astype(np.float64))
        if take.has(glove, "receive_time")
        else pa.nulls(count, pa.float64())
    )
    for side in SIDES:
        poses = _slice(item, pose_array(glove, side), start, stop).astype(np.float64).reshape(count, -1)
        out[f"{side}_hand_pose"] = pa.FixedSizeListArray.from_arrays(pa.array(poses.reshape(-1)), JOINTS * 16)
        name = f"{side}_hand_joint_valid"
        if take.has(glove, name):
            valid = _slice(item, name, start, stop).astype(bool).reshape(count, JOINTS)
            out[name] = pa.ListArray.from_arrays(
                pa.array(np.arange(0, (count + 1) * JOINTS, JOINTS, dtype=np.int32)), pa.array(valid.reshape(-1))
            )
        else:
            out[name] = pa.nulls(count, pa.list_(pa.bool_()))
    out["source"] = pa.array([glove] * count, pa.string())
    for side in SIDES:
        for channel in AVATAR_CHANNELS:
            name = f"{side}_hand_joints_{channel}"
            if take.has(glove, name):
                values = _slice(item, name, start, stop).astype(np.float64).reshape(-1)
                out[name] = pa.FixedSizeListArray.from_arrays(pa.array(values), CHANNEL_JOINTS)
            else:
                out[name] = pa.nulls(count, pa.list_(pa.float64(), CHANNEL_JOINTS))
    return out


def _same(stored: Any, source: Any) -> bool:
    """Whether two columns hold the same values; a NaN equals a NaN, which Arrow's own comparison does not."""
    import pyarrow as pa
    import pyarrow.compute as pc

    if stored.equals(source):
        return True
    if stored.type != source.type or len(stored) != len(source):
        return False
    if not stored.is_null().equals(source.is_null()):
        return False
    if pa.types.is_floating(stored.type):
        return bool(np.array_equal(stored.fill_null(0.0).to_numpy(), source.fill_null(0.0).to_numpy(), equal_nan=True))
    if pa.types.is_list(stored.type) or pa.types.is_fixed_size_list(stored.type):
        if not pa.types.is_floating(stored.type.value_type):
            return False
        keep = pc.invert(stored.is_null())
        a, b = stored.filter(keep), source.filter(keep)
        if not pc.list_value_length(a).equals(pc.list_value_length(b)):
            return False
        return bool(
            np.array_equal(
                pc.list_flatten(a).to_numpy(zero_copy_only=False),
                pc.list_flatten(b).to_numpy(zero_copy_only=False),
                equal_nan=True,
            )
        )
    return False


def write(shard_dir: Path, group: Sequence[Prepared]) -> bool:
    """Write the extension for the episodes of ``group`` that need it; returns whether anything was written."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    chosen = [(e, item) for e, item in enumerate(group) if needed(item)]
    if not chosen:
        return False
    target = shard_dir / RELATIVE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    schema = _schema()
    with pq.ParquetWriter(target, schema) as writer:
        for episode, item in chosen:
            rows = item.take.rows(item.glove)
            for start in range(0, rows, _BATCH):
                columns = _sample_columns(item, start, min(start + _BATCH, rows), episode)
                writer.write_table(pa.table(columns, schema=schema))
    info_path = shard_dir / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info.setdefault(EXTENSION_KEY, {})[KEY] = VERSION
    info_path.write_text(json.dumps(info, indent=4))
    return True


def verify(shard_dir: Path, group: Sequence[Prepared] | None, report: Any) -> None:
    """Check the extension is declared exactly when written and, given the source, equals it row for row."""
    import pyarrow.parquet as pq

    info = json.loads((shard_dir / "meta" / "info.json").read_text())
    declared = (info.get(EXTENSION_KEY) or {}).get(KEY)
    path = shard_dir / RELATIVE_PATH
    wanted = [(e, i) for e, i in enumerate(group) if needed(i)] if group is not None else None
    if declared is None and not path.exists() and not wanted:
        return
    if declared != VERSION or not path.is_file():
        report.add(
            "verify.native_glove",
            f"{KEY} must be declared as version {VERSION} exactly when {RELATIVE_PATH} exists",
            shard=shard_dir.name,
        )
        return
    try:
        file = pq.ParquetFile(path)
        keyed = None
        if file.schema_arrow == _schema():
            keyed = pq.read_table(path, columns=["episode_index", "sample_index", "source"])
    except Exception as error:  # noqa: BLE001 - an unreadable file is the finding
        report.add("verify.native_glove", f"{RELATIVE_PATH} cannot be read: {error}", shard=shard_dir.name)
        return
    if keyed is None:
        report.add(
            "verify.native_glove", f"{RELATIVE_PATH} does not have the version {VERSION} schema", shard=shard_dir.name
        )
        return
    sources = keyed["source"].to_pylist()
    if any(not isinstance(name, str) or not name for name in sources):
        report.add("verify.native_glove", "a row names no source stream", shard=shard_dir.name)
        return
    keys = list(zip(keyed["episode_index"].to_pylist(), keyed["sample_index"].to_pylist(), strict=True))
    if keys != sorted(keys) or len(set(keys)) != len(keys):
        report.add(
            "verify.native_glove",
            "rows are not ordered and unique by (episode_index, sample_index)",
            shard=shard_dir.name,
        )
        return
    if wanted is None:
        return
    expected = [(e, n) for e, item in wanted for n in range(item.take.rows(item.glove))]
    if keys != expected:
        report.add("verify.native_glove", "the rows differ from the source's glove samples", shard=shard_dir.name)
        return
    segments = []  # (first stored row, episode, item) per wanted episode
    position = 0
    for episode, item in wanted:
        segments.append((position, episode, item))
        position += item.take.rows(item.glove)
    reported: set[tuple[int, str]] = set()
    row = 0
    try:
        for batch in file.iter_batches(batch_size=_BATCH):
            stop = row + batch.num_rows
            for first, episode, item in segments:
                lo, hi = max(row, first), min(stop, first + item.take.rows(item.glove))
                if lo >= hi:
                    continue
                source = _sample_columns(item, lo - first, hi - first, episode)
                for name, column in source.items():
                    stored = batch.column(name).slice(lo - row, hi - lo)
                    if (episode, name) not in reported and not _same(stored, column):
                        reported.add((episode, name))
                        report.add(
                            "verify.native_glove",
                            f"{name} differs from the source glove stream",
                            shard=shard_dir.name,
                            episode=episode,
                        )
            row = stop
    except Exception as error:  # noqa: BLE001 - an unreadable file is the finding
        report.add("verify.native_glove", f"{RELATIVE_PATH} cannot be read: {error}", shard=shard_dir.name)
