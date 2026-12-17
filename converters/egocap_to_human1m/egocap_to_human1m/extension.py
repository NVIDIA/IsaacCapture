# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The converter-owned ``native_glove`` shard extension: every original glove sample of an episode whose canonical
hand geometry is unavailable, so the recording is not lost with the camera-space joints it could not produce.

One row per recorded glove sample, keyed by ``(episode_index, sample_index)``. Poses are the recorded 25 x 4 x 4
matrices flattened row-major in recorded order and frame; times are the recorded seconds; per-joint validity is a
list of 25 booleans, or null as a whole when the take never recorded it. Nothing is aligned, repaired or inferred,
and no camera-space position may be derived from these rows.

Version 1 holds Manus-style streams. Version 2, written when any episode's glove stream is not Manus, adds a
``source`` column naming the recorded stream and, per side, the recorded 22-value ``raw`` and ``robot`` joint
channels (null where the stream has none); its poses come from the stream's own keypoint array."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .metadata import AVATAR_CHANNELS, DEFAULT_GLOVE, SIDES, geometry_fields, pose_array

if TYPE_CHECKING:
    from .prepare import Prepared

KEY = "native_glove"
VERSION = 1
VERSION_STREAMS = 2
VERSIONS = (VERSION, VERSION_STREAMS)
RELATIVE_PATH = "extensions/native_glove/v1/samples.parquet"
RELATIVE_PATH_STREAMS = "extensions/native_glove/v2/samples.parquet"
PATHS = {VERSION: RELATIVE_PATH, VERSION_STREAMS: RELATIVE_PATH_STREAMS}
CHANNEL_JOINTS = 22
EXTENSION_KEY = "isaac_capture_extensions"
JOINTS = 25
_BATCH = 4096


def needed(item: Prepared) -> bool:
    """Whether the episode's canonical hand output is unavailable and the take has a glove stream to preserve."""
    return bool(item.unavailable & geometry_fields(SIDES)) and item.glove in item.take.numeric


def version_for(items: Sequence[Prepared]) -> int:
    """Version 1 when every episode's stream is the Manus default, else version 2."""
    return VERSION if all(item.glove == DEFAULT_GLOVE for item in items) else VERSION_STREAMS


def _schema(version: int = VERSION) -> Any:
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
    if version == VERSION_STREAMS:
        fields.append(pa.field("source", pa.string()))
        for side in SIDES:
            fields.extend(pa.field(f"{side}_hand_joints_{c}", pa.list_(pa.float64())) for c in AVATAR_CHANNELS)
    return pa.schema(fields)


def _slice(item: Prepared, glove: str, name: str, start: int, stop: int) -> np.ndarray:
    """Rows ``[start, stop)`` of one recorded array, read from the file without loading the rest."""
    return np.asarray(item.take.group[glove][name][start:stop])


def _sample_columns(
    item: Prepared, glove: str, start: int, stop: int, episode: int, version: int = VERSION
) -> dict[str, Any]:
    """The columns of samples ``[start, stop)`` of one episode as Arrow arrays, straight from the recorded arrays."""
    import pyarrow as pa

    take = item.take
    count = stop - start
    out: dict[str, Any] = {
        "episode_index": pa.array(np.full(count, episode, np.int64)),
        "sample_index": pa.array(np.arange(start, stop, dtype=np.int64)),
        "capture_time": pa.array(_slice(item, glove, "capture_time", start, stop).astype(np.float64)),
    }
    out["receive_time"] = (
        pa.array(_slice(item, glove, "receive_time", start, stop).astype(np.float64))
        if take.has(glove, "receive_time")
        else pa.nulls(count, pa.float64())
    )
    for side in SIDES:
        poses = _slice(item, glove, pose_array(glove, side), start, stop).astype(np.float64).reshape(count, -1)
        out[f"{side}_hand_pose"] = pa.FixedSizeListArray.from_arrays(pa.array(poses.reshape(-1)), JOINTS * 16)
        name = f"{side}_hand_joint_valid"
        if take.has(glove, name):
            valid = _slice(item, glove, name, start, stop).astype(bool).reshape(count, JOINTS)
            out[name] = pa.ListArray.from_arrays(
                pa.array(np.arange(0, (count + 1) * JOINTS, JOINTS, dtype=np.int32)), pa.array(valid.reshape(-1))
            )
        else:
            out[name] = pa.nulls(count, pa.list_(pa.bool_()))
    if version == VERSION_STREAMS:
        out["source"] = pa.array([glove] * count, pa.string())
        for side in SIDES:
            for channel in AVATAR_CHANNELS:
                name = f"{side}_hand_joints_{channel}"
                if take.has(glove, name):
                    values = _slice(item, glove, name, start, stop).astype(np.float64).reshape(count, -1)
                    width = values.shape[1]
                    out[name] = pa.ListArray.from_arrays(
                        pa.array(np.arange(0, (count + 1) * width, width, dtype=np.int32)),
                        pa.array(values.reshape(-1)),
                    )
                else:
                    out[name] = pa.nulls(count, pa.list_(pa.float64()))
    return out


def write(shard_dir: Path, group: Sequence[Prepared]) -> bool:
    """Write the extension for the episodes of ``group`` that need it; returns whether anything was written."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    chosen = [(e, item) for e, item in enumerate(group) if needed(item)]
    if not chosen:
        return False
    version = version_for([item for _, item in chosen])
    target = shard_dir / PATHS[version]
    target.parent.mkdir(parents=True, exist_ok=True)
    schema = _schema(version)
    with pq.ParquetWriter(target, schema) as writer:
        for episode, item in chosen:
            rows = item.take.rows(item.glove)
            for start in range(0, rows, _BATCH):
                columns = _sample_columns(item, item.glove, start, min(start + _BATCH, rows), episode, version)
                writer.write_table(pa.table(columns, schema=schema))
    info_path = shard_dir / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info.setdefault(EXTENSION_KEY, {})[KEY] = version
    info_path.write_text(json.dumps(info, indent=4))
    return True


def verify(shard_dir: Path, group: Sequence[Prepared] | None, report: Any) -> None:
    """Check the extension is declared exactly when written and, given the source, equals it row for row."""
    import pyarrow.parquet as pq

    info = json.loads((shard_dir / "meta" / "info.json").read_text())
    declared = (info.get(EXTENSION_KEY) or {}).get(KEY)
    present = [v for v, rel in PATHS.items() if (shard_dir / rel).exists()]
    wanted = [(e, i) for e, i in enumerate(group) if needed(i)] if group is not None else None
    if declared is None and not present and not wanted:
        return
    version = declared if declared in VERSIONS else None
    if version is None or present != [version]:
        report.add(
            "verify.native_glove",
            f"{KEY} must be declared as one of versions {list(VERSIONS)} exactly when its samples file exists",
            shard=shard_dir.name,
        )
        return
    path = shard_dir / PATHS[version]
    try:
        table = pq.read_table(path)
    except Exception as error:  # noqa: BLE001 - an unreadable file is the finding
        report.add("verify.native_glove", f"{PATHS[version]} cannot be read: {error}", shard=shard_dir.name)
        return
    if table.schema != _schema(version):
        report.add(
            "verify.native_glove",
            f"{PATHS[version]} does not have the version {version} schema",
            shard=shard_dir.name,
        )
        return
    keys = list(zip(table["episode_index"].to_pylist(), table["sample_index"].to_pylist(), strict=True))
    if keys != sorted(keys) or len(set(keys)) != len(keys):
        report.add(
            "verify.native_glove",
            "rows are not ordered and unique by (episode_index, sample_index)",
            shard=shard_dir.name,
        )
        return
    if wanted is None:
        return
    if version != version_for([item for _, item in wanted]):
        report.add(
            "verify.native_glove", "the declared version differs from the source's glove streams", shard=shard_dir.name
        )
        return
    expected = [(e, n) for e, item in wanted for n in range(item.take.rows(item.glove))]
    if keys != expected:
        report.add("verify.native_glove", "the rows differ from the source's glove samples", shard=shard_dir.name)
        return
    position = 0
    for episode, item in wanted:
        rows = item.take.rows(item.glove)
        stored = table.slice(position, rows)
        position += rows
        source = _sample_columns(item, item.glove, 0, rows, episode, version)
        for name, column in source.items():
            if not stored[name].combine_chunks().equals(column):
                report.add(
                    "verify.native_glove",
                    f"{name} differs from the source glove stream",
                    shard=shard_dir.name,
                    episode=episode,
                )
