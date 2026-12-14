# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent verification of a delivery with JSON, Parquet and media tools, without the Human-1M reader."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import metadata as meta
from . import rows, video
from .native import discover
from .reports import Report, TakeReport

DATA_FORMAT_VERSION = "v1.7.1"
TOLERANCE = 1e-4
#: Fields recomputed from the source and compared with the stored Parquet column.
COMPARED = (
    "observation.state.camera_position",
    "observation.state.camera_rotation",
    "observation.state.hand_left_cam",
    "observation.state.hand_right_cam",
)


def _load_info(shard: Path, report: Report) -> dict[str, Any] | None:
    path = shard / "meta" / "info.json"
    try:
        info = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        report.add("verify.info", f"{path.name} cannot be read: {error}", shard=shard.name)
        return None
    if info.get("data_format_version") != DATA_FORMAT_VERSION:
        report.add("verify.version", f"unexpected data format {info.get('data_format_version')!r}", shard=shard.name)
    return info


def _table(files: Sequence[Path]):
    import pyarrow as pa
    import pyarrow.parquet as pq

    return pa.concat_tables([pq.read_table(f) for f in files]) if files else None


def verify_shard(shard: Path, group: Sequence[Any] | None, delivery: meta.Delivery | None, report: Report) -> None:
    """Check one shard directory structurally and, given the prepared takes, against the native evidence."""
    info = _load_info(shard, report)
    if info is None:
        return
    try:
        data = _table(sorted((shard / "data").glob("chunk-*/file-*.parquet")))
        episodes = _table(sorted((shard / "meta" / "episodes").glob("chunk-*/file-*.parquet")))
    except (ValueError, OSError) as error:  # pyarrow's ArrowInvalid is a ValueError
        report.add("verify.parquet", f"a Parquet table cannot be read: {error}", shard=shard.name)
        return
    if data is None or episodes is None:
        report.add("verify.parquet", "the data or episode tables are missing", shard=shard.name)
        return
    lengths = [int(v) for v in episodes.column("length").to_pylist()]
    ids = episodes.column("episode_id").to_pylist()
    if data.num_rows != sum(lengths) or data.num_rows != info.get("total_frames"):
        report.add(
            "verify.rows",
            f"{data.num_rows} data rows, {sum(lengths)} in episodes, {info.get('total_frames')} in info",
            shard=shard.name,
        )
    if len(lengths) != info.get("total_episodes"):
        report.add("verify.episodes", "episode count differs from info.json", shard=shard.name)
    index = np.asarray(data.column("episode_index").to_pylist())
    stamps = np.asarray(data.column("timestamp").to_pylist(), np.float64)
    fps = float(info["fps"])
    for e, length in enumerate(lengths):
        mask = index == e
        if int(mask.sum()) != length:
            report.add("verify.rows", f"episode {e} has {int(mask.sum())} rows, expected {length}", shard=shard.name)
        elif length and (not np.all(np.diff(stamps[mask]) > 0) or abs(stamps[mask][0]) > 1e-6):
            report.add("verify.timestamps", f"episode {e} timestamps do not start at 0 and increase", shard=shard.name)
    _verify_videos(shard, info, episodes, lengths, fps, report, group)
    if group is None or delivery is None:
        return
    if len(group) != len(lengths) or [g.episode_id for g in group] != ids:
        report.add("verify.identity", "delivered episode IDs differ from the source takes", shard=shard.name)
        return
    for e, item in enumerate(group):
        mask = index == e
        _compare_take(item, delivery, data, mask, stamps[mask], lengths[e], report)


def _verify_videos(
    shard: Path,
    info: dict[str, Any],
    episodes: Any,
    lengths: list[int],
    fps: float,
    report: Report,
    group: Sequence[Any] | None,
) -> None:
    keys = [
        c[len("videos/") : -len("/file_index")]
        for c in episodes.column_names
        if c.startswith("videos/") and c.endswith("/file_index")
    ]
    probed: dict[Path, dict[str, Any]] = {}
    for key in keys:
        files = episodes.column(f"videos/{key}/file_index").to_pylist()
        chunks = episodes.column(f"videos/{key}/chunk_index").to_pylist()
        starts = episodes.column(f"videos/{key}/from_timestamp").to_pylist()
        ends = episodes.column(f"videos/{key}/to_timestamp").to_pylist()
        for e, (chunk, file) in enumerate(zip(chunks, files, strict=True)):
            path = shard / info["video_path"].format(video_key=key, chunk_index=chunk, file_index=file)
            if not path.is_file():
                report.add("verify.video_missing", f"{path.name} of {key} is missing", shard=shard.name)
                continue
            facts = probed.setdefault(path, video.probe(path))
            if not facts["ok"]:
                report.add("verify.video", f"{key}: {facts['error']}", shard=shard.name)
                continue
            if facts["codec"] not in ("h264", "hevc"):
                report.add("verify.codec", f"{key} uses {facts['codec']}", shard=shard.name)
            if abs((ends[e] - starts[e]) * fps - lengths[e]) > 0.5:
                report.add(
                    "verify.video_span",
                    f"{key} episode {e} spans {ends[e] - starts[e]:.3f} s for {lengths[e]} rows",
                    shard=shard.name,
                )
            if facts["frames"] < round(ends[e] * fps):
                report.add(
                    "verify.video_frames",
                    f"{key} has {facts['frames']} frames, fewer than the span of episode {e}",
                    shard=shard.name,
                )
            if group is not None:
                camera = next((c for c, v in group[e].views.items() if v == key), None)
                if camera and (facts["width"], facts["height"]) != group[e].frame_sizes[camera]:
                    report.add(
                        "verify.video_size",
                        f"{key} is {facts['width']}x{facts['height']}, source {group[e].frame_sizes[camera]}",
                        shard=shard.name,
                    )


def _compare_take(
    item: Any, delivery: meta.Delivery, data: Any, mask: np.ndarray, stamps: np.ndarray, length: int, report: Report
) -> None:
    take_report = item.report
    if length != item.plan.frames:
        take_report.add("verify.frames", f"delivered {length} frames, source plan has {item.plan.frames}")
        return
    if not np.allclose(stamps, item.plan.times, atol=TOLERANCE):
        take_report.add("verify.timestamps", "delivered timestamps differ from the aligned source exposure times")
    for start, fields in rows.iter_fields(
        item.take, delivery, item.plan, item.head_T_camera, item.controller_T_glove, item.joint_basis
    ):
        count = next(iter(fields.values())).shape[0]
        for name in COMPARED:
            if name not in data.column_names:
                take_report.add("verify.column", f"column {name} is missing")
                return
            stored = np.asarray(data.column(name).to_pylist(), np.float64)[mask][start : start + count]
            want = fields[name].reshape(count, -1)
            if stored.reshape(count, -1).shape != want.shape or not np.allclose(
                stored.reshape(count, -1), want, atol=TOLERANCE
            ):
                take_report.add(
                    "verify.values",
                    f"{name} differs from the values recomputed from the source",
                    field=name,
                    first_row=start,
                )
                return


def validate_delivery(output: Path, source: Any) -> Report:
    """Recheck ``output``; with ``source`` also compare it with the native takes."""
    report = Report("validate", output=str(output))
    if not output.is_dir():
        raise FileNotFoundError(f"delivery {output} is not a directory")
    record_path = output / "delivery.json"
    try:
        record = json.loads(record_path.read_text())
    except (OSError, ValueError):
        record = None
        report.add(
            "verify.record", "delivery.json is missing or unreadable; source comparison is unavailable", "warning"
        )
    shards = sorted(p for p in output.glob("shard-*") if p.is_dir())
    if not shards:
        report.add("verify.shards", "the delivery has no shard directories")
        return report
    report.shards = [str(s) for s in shards]
    prepared: dict[str, Any] = {}
    delivery = None
    if source is not None:
        if record is None:
            report.add("verify.compare", "comparison with native evidence needs delivery.json", "error")
            source = None
        else:
            from .convert import _evaluate

            delivery = meta.load(record["delivery_metadata"])
            for path in discover(source):
                take_report, item = _evaluate(path, delivery, fields=False)
                report.takes.append(take_report)
                if item is not None:
                    prepared[item.episode_id] = item
    for shard in shards:
        group = None
        if delivery is not None and record is not None:
            wanted = sorted((v["index"], k) for k, v in record["episodes"].items() if v["shard"] == shard.name)
            items = [prepared.get(k) for _, k in wanted]
            if all(i is not None for i in items):
                group = items
            else:
                report.add(
                    "verify.compare", f"{shard.name}: some source takes were not found or did not qualify", "error"
                )
        verify_shard(shard, group, delivery, report)
    if source is None and record is not None:
        report.add("verify.compare", "no source supplied; comparison with native evidence was not performed", "info")
    elif record is not None:
        for take in record.get("takes", []):
            report.takes.append(
                TakeReport(source=take["source"], episode_id=take.get("episode_id"), frames=take.get("frames", 0))
            )
    return report
