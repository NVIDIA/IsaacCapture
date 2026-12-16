# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Helpers for the reader tests: real shards through the public writer, and hand-made packed shards."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import support
from data_quality_toolkit.human1m import schema

FPS = support.FPS
EXTR = support.EXTR_FRAME
LEFT_CONF, RIGHT_CONF = "left_hand_confidence", "right_hand_confidence"
LEFT_MASK, RIGHT_MASK = "left_hand_mask", "right_hand_mask"
POS = "observation.state.camera_position"
ROT = "observation.state.camera_rotation"
HAND_L = "observation.state.hand_left_cam"
HAND_L_ROT = "observation.state.hand_left_cam_rotation"
HAND_R = "observation.state.hand_right_cam"
STEREO_VIEWS = ["observation.images.main_left", "observation.images.main_right"]


@dataclass
class EpisodeSpec:
    """One episode to write: ``unavailable`` fields are omitted; ``untracked`` frames carry the zero sentinel."""

    episode_id: str
    count: int
    subtasks: list[tuple[str, float, float]] = field(default_factory=list)
    unavailable: tuple[str, ...] = ()
    untracked_right: tuple[int, ...] = ()
    extra: tuple[str, ...] = ()
    meta: dict[str, Any] | None = None
    cal: dict[str, Any] | None = None
    attributes: list[dict[str, Any] | None] | None = None


@dataclass
class Built:
    """A published shard and, per episode, the arrays that were written (float32/int64 as stored)."""

    path: Path
    specs: list[EpisodeSpec]
    written: dict[str, dict[str, np.ndarray]]
    stamps: dict[str, list[float]]


def frame_values(spec: EpisodeSpec, ordinal: int, i: int) -> dict[str, Any]:
    out = support.values(i, spec.extra, right_tracked=i not in spec.untracked_right)
    out[POS] = [100.0 * ordinal + 0.01 * i, 0.5, 1.5]
    out[LEFT_CONF] = 0.5 + 0.01 * i + 0.1 * ordinal
    for name in spec.extra:
        out[name] = support.rigid(0.1 * i + ordinal, 0.2, 0.3)
    return out


def stereo_calibration(views: list[str]) -> dict[str, Any]:
    cal = support.calibration()
    cal["views"] = {
        v: {
            "model": "pinhole",
            "parameter_names": ["fx", "fy", "cx", "cy"],
            "intrinsics": [60.0 + n, 61.0, 32.0, 24.0],
        }
        for n, v in enumerate(views)
    }
    cal["extrinsics"] = {}
    return cal


def encode_views(episode: Any, views: list[str], count: int) -> None:
    for n, view in enumerate(views):
        path = episode.reserve_video_path(view)
        frame = np.full((support.HEIGHT, support.WIDTH, 3), 40 + 20 * n, np.uint8)
        support.encode_mp4(path, [frame] * count)
        episode.submit_video_file(view, count)


def build_shard(
    tmp_path: Path,
    specs: list[EpisodeSpec],
    *,
    name: str = "shard",
    layout: str = "collection",
    views: list[str] | None = None,
    **config: Any,
) -> Built:
    """Write ``specs`` through the public writer and return the published shard with what was written."""
    views = list(views or support.VIEWS)
    if layout == "packaging":
        config.setdefault("vendor_id", "vendor-7")
    world = support.make_world(tmp_path, name=name, layout=layout, views=views, **config)
    written: dict[str, dict[str, np.ndarray]] = {}
    stamps: dict[str, list[float]] = {}
    for ordinal, spec in enumerate(specs):
        meta = spec.meta or support.metadata(spec.episode_id)
        if layout == "packaging":
            meta = {k: v for k, v in meta.items() if k != "task_diversity_id"}
        cal = spec.cal or (support.calibration() if views == support.VIEWS else stereo_calibration(views))
        episode = world.shard.begin_episode(meta, cal, unavailable_fields=spec.unavailable)
        assert episode is not None, world.rules(None)
        times = support.timestamps(spec.count)
        stamps[spec.episode_id] = times
        rows: dict[str, list[Any]] = {}
        for i in range(spec.count):
            data = frame_values(spec, ordinal, i)
            with episode.begin_frame(i, times[i]) as frame:
                for key, value in data.items():
                    if key not in spec.unavailable:
                        written_ok = frame.write(key, value)
                        assert written_ok is True
            for key, value in data.items():
                rows.setdefault(key, []).append(value)
        written[spec.episode_id] = {k: np.asarray(v) for k, v in rows.items()}
        if views == support.VIEWS:
            support.encode_episode_videos(episode, spec.count)
        else:
            encode_views(episode, views, spec.count)
        for n, (label, start, end) in enumerate(spec.subtasks):
            attributes = spec.attributes[n] if spec.attributes else None
            assert episode.write_subtask(label, start=start, end=end, source_id="annot-1", attributes=attributes)
        episode.end_episode()
    ended = world.shard.end_shard()
    assert ended is True, world.rules(None)
    assert world.published is not None
    return Built(world.published, specs, written, stamps)


# -- hand-made shards ----------------------------------------------------------------------------------------
def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def pack_info(*, video_names: tuple[str, ...] = (), unavailable: bool = False, **overrides: Any) -> dict[str, Any]:
    """``info.json`` of a hand-made shard: the standard data columns plus ``video_names`` at 64x48 h264."""
    info = {
        "codebase_version": schema.CODEBASE_VERSION,
        "data_format_version": schema.DATA_FORMAT_VERSION,
        "delivery_layout": "collection",
        "fps": FPS,
        "features": schema.features({v: (64, 48, "h264") for v in video_names}, FPS, (), {}),
    }
    if unavailable:
        info[schema.EXTENSION_KEY] = {schema.UNAVAILABLE_COLUMN: schema.UNAVAILABLE_FIELDS_VERSION}
    info.update(overrides)
    return info


@dataclass
class PackedFile:
    """One data file of a hand-made shard: global indices ``base .. base + rows - 1`` in row groups of a size."""

    chunk: int
    file: int
    base: int
    rows: int
    row_group_size: int = 4


@dataclass
class PackedEpisode:
    """One episode-table row of a hand-made shard.

    ``videos`` maps a full view key to ``(chunk, file, from_timestamp, to_timestamp)``."""

    index: int
    frames: int
    dataset_from: int
    chunk: int = 0
    file: int = 0
    episode_id: str | None = None
    unavailable: tuple[str, ...] = ()
    videos: dict[str, tuple[int, int, float, float]] = field(default_factory=dict)
    table_file: tuple[int, int] = (0, 0)


def packed_values(g: int) -> dict[str, Any]:
    """Stored row values (hands flattened, as stored) that depend on the global index ``g`` alone."""
    joints = np.arange(schema.HAND_JOINTS, dtype=np.float32)
    return {
        POS: [float(g), g + 0.5, -float(g)],
        ROT: [0.0, 0.0, 0.0, 1.0],
        HAND_L: [v for j in joints.tolist() for v in (g + j, 0.25 * j, -g)],
        HAND_L_ROT: [v for j in joints.tolist() for v in (g + j, 0.0, 0.0, 1.0)],
        "observation.state.hand_right_cam": [0.0] * (3 * schema.HAND_JOINTS),
        "observation.state.hand_right_cam_rotation": [0.0] * (4 * schema.HAND_JOINTS),
        LEFT_MASK: g % 2,
        RIGHT_MASK: 0,
        LEFT_CONF: 0.125 * (g % 8),
        RIGHT_CONF: 0.0,
    }


def make_packed(
    root: Path,
    files: list[PackedFile],
    episodes: list[PackedEpisode],
    *,
    video_names: tuple[str, ...] = ("observation.images.main", "observation.images.wrist_left"),
    drop_columns: tuple[str, ...] = (),
    nulls: dict[str, tuple[int, ...]] | None = None,
    info: dict[str, Any] | None = None,
    edit: Callable[[Any], Any] | None = None,
) -> Path:
    """Write a shard directory with pyarrow and json only; no MP4 exists. ``nulls`` maps a column to global indices
    whose value is stored as a null; ``drop_columns`` leaves columns out of every data file."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    root.mkdir(parents=True, exist_ok=True)
    unavailable = any(e.unavailable for e in episodes)
    write_json(
        root / "meta" / "info.json",
        {**pack_info(video_names=video_names, unavailable=unavailable), **(info or {})},
    )
    owner = {g: e for e in episodes for g in range(e.dataset_from, e.dataset_from + e.frames)}
    arrow = schema.arrow_schema()
    for f in files:
        columns: dict[str, list[Any]] = {name: [] for name in arrow.names}
        for g in range(f.base, f.base + f.rows):
            e = owner.get(g)
            row = {
                "index": g,
                "episode_index": e.index if e else 999,
                "frame_index": g - e.dataset_from if e else 0,
                "timestamp": (g - e.dataset_from) / FPS if e else 0.0,
                "task_index": 0,
                "subtask_index": -1,
                "environment_index": 0,
                "scene_index": 0,
                "scene_id": f"scene-{e.index}" if e else None,
                "collector_id": "collector-1",
                **packed_values(g),
            }
            for name, value in row.items():
                columns[name].append(value)
        for name, indices in (nulls or {}).items():
            for g in indices:
                columns[name][g - f.base] = None
        table = pa.table(columns, schema=arrow).drop_columns(list(drop_columns))
        if edit is not None:
            table = edit(table)
        path = root / schema.DATA_PATH.format(chunk_index=f.chunk, file_index=f.file)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path, row_group_size=f.row_group_size)
    by_file: dict[tuple[int, int], list[PackedEpisode]] = {}
    for e in episodes:
        by_file.setdefault(e.table_file, []).append(e)
    for (chunk, file), group in by_file.items():
        cols: dict[str, Any] = {
            "episode_index": [e.index for e in group],
            "length": [e.frames for e in group],
            "data/chunk_index": [e.chunk for e in group],
            "data/file_index": [e.file for e in group],
            "dataset_from_index": [e.dataset_from for e in group],
            "dataset_to_index": [e.dataset_from + e.frames for e in group],
            "episode_id": [e.episode_id for e in group],
        }
        for key in (k for k in video_names if all(k in e.videos for e in group)):
            for n, part in enumerate(("chunk_index", "file_index", "from_timestamp", "to_timestamp")):
                cols[f"videos/{key}/{part}"] = [e.videos[key][n] for e in group]
        table = pa.table(cols)
        if unavailable:
            table = table.append_column(
                schema.UNAVAILABLE_COLUMN,
                pa.array([sorted(e.unavailable) for e in group], pa.list_(pa.string())),
            )
        path = root / schema.EPISODES_PATH.format(chunk_index=chunk, file_index=file)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
    meta = root / schema.DICTIONARY_DIR
    meta.mkdir(parents=True, exist_ok=True)
    for name, cols in {
        "tasks": {"task_index": [0], "task": ["wipe"]},
        "environments": {"environment_index": [0], "environment": ["Kitchen - Household"]},
        "scenes": {"scene_index": [0], "scene": ["scene zero"]},
        "subtasks": {
            "subtask_index": pa.array([], pa.int64()),
            "episode_index": pa.array([], pa.int64()),
            "timestamp_start": pa.array([], pa.float64()),
            "timestamp_end": pa.array([], pa.float64()),
            "source_id": pa.array([], pa.string()),
            "subtask": pa.array([], pa.string()),
        },
    }.items():
        pq.write_table(pa.table(cols), meta / f"{name}.parquet")
    return root


def replace_column(table: Any, name: str, array: Any) -> Any:
    """``table`` with column ``name`` replaced by ``array`` (any Arrow type)."""
    return table.set_column(table.schema.get_field_index(name), name, array)


def edit_episode_table(path: Path, mutate: Callable[[Any], Any]) -> None:
    """Rewrite the shard's first episode-table file through ``mutate(table)``."""
    import pyarrow.parquet as pq

    file = next(Path(path).glob("meta/episodes/chunk-*/file-*.parquet"))
    pq.write_table(mutate(pq.read_table(file)), file)


# -- MP4 fixtures (PyAV) -------------------------------------------------------------------------------------
TICKS_PER_S = 90000
STEP = 3000  # 30 fps in ticks
VIDEO_W, VIDEO_H = 64, 48


def level(i: int) -> int:
    """Red level that identifies picture ``i`` of a fixture (8 apart; survives lossy coding at CRF 10)."""
    return 16 + 8 * i


def encode_pts_mp4(path: Path, ticks: list[int], *, bframes: int = 2, gop: int = 8) -> None:
    """H.264 MP4 whose picture ``i`` is solid ``(level(i), 255 - level(i), 100)`` with tick ``ticks[i]``
    on a 1/90000 time base. ``bframes`` > 0 reorders pictures; ``ticks`` may be irregular and start anywhere."""
    from fractions import Fraction

    import av

    base = Fraction(1, TICKS_PER_S)
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=30)
        stream.codec_context.width, stream.codec_context.height = VIDEO_W, VIDEO_H
        stream.codec_context.pix_fmt = "yuv420p"
        stream.codec_context.time_base = base
        stream.codec_context.options = {"bf": str(bframes), "g": str(gop), "crf": "10"}
        for i, tick in enumerate(ticks):
            image = np.full((VIDEO_H, VIDEO_W, 3), (level(i), 255 - level(i), 100), np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = tick, base
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def decode_sequentially(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """``(ticks, frames, seconds per tick)``: every picture of the file decoded once, in presentation order."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        decoded = sorted(
            ((f.pts, f.to_ndarray(format="rgb24")) for f in container.decode(stream)), key=lambda x: x[0]
        )
        base = float(stream.time_base)
    return np.array([t for t, _ in decoded], np.int64), np.stack([f for _, f in decoded]), base


def keyframe_ticks(path: Path) -> list[int]:
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        return sorted(p.pts for p in container.demux(stream) if p.size and p.is_keyframe)
