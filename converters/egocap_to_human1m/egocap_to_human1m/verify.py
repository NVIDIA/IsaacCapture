# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent verification of a delivery with JSON, Parquet and media tools, without the Human-1M reader."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from data_quality_toolkit.human1m import schema

from . import extension, hands, rows, video
from . import metadata as meta
from .native import discover, sha256_file
from .prepare import Prepared, prepare_take
from .reports import Report, TakeReport

TOLERANCE = 1e-4
BATCH = 256
SAMPLES = 5
#: Mean absolute pixel difference above which a delivered frame is not the source frame it claims to be.
CONTENT_LIMIT = 30.0
#: Mean absolute difference below which two neighboring source pictures are treated as the same picture.
AMBIGUOUS_S = 1.0
DICTIONARY = "meta/chunk_000"


def _info(shard: Path, report: Report) -> dict[str, Any] | None:
    try:
        info = json.loads((shard / "meta" / "info.json").read_text())
        if not isinstance(info, dict) or not {"fps", "video_path", "total_frames"} <= set(info):
            raise ValueError("info.json lacks fps, video_path or total_frames")
    except (OSError, ValueError) as error:
        report.add("verify.info", f"meta/info.json cannot be used: {error}", shard=shard.name)
        return None
    if (problem := schema.version_problem(info)) is not None:
        report.add("verify.version", problem, shard=shard.name)
    return info


class _SourceChanged(Exception):
    """The source stopped supporting an episode that was prepared from it."""

    def __init__(self, episode: int, error: Exception) -> None:
        super().__init__(f"episode {episode}: {error}")
        self.episode = episode


class _Expected:
    """The rows the source implies, produced in order and consumed in arbitrary chunk sizes."""

    def __init__(self, group: Sequence[Prepared], delivery: meta.Delivery) -> None:
        self._it = self._rows(group, delivery)
        self._buffer: dict[str, np.ndarray] | None = None

    @staticmethod
    def _rows(group: Sequence[Prepared], delivery: meta.Delivery) -> Iterator[dict[str, np.ndarray]]:
        for e, item in enumerate(group):
            try:
                for start, fields in rows.iter_fields(item.take, delivery, item.plan, item.inputs, batch=BATCH):
                    count = next(iter(fields.values())).shape[0]
                    yield {
                        **fields,
                        "timestamp": item.plan.times[start : start + count],
                        "episode_index": np.full(count, e),
                    }
            except (rows.MissingEvidence, KeyError, IndexError, ValueError) as error:
                raise _SourceChanged(e, error) from error

    def take(self, count: int) -> dict[str, np.ndarray] | None:
        pieces: list[dict[str, np.ndarray]] = []
        need = count
        while need > 0:
            if self._buffer is None or next(iter(self._buffer.values())).shape[0] == 0:
                self._buffer = next(self._it, None)
                if self._buffer is None:
                    return None
            have = next(iter(self._buffer.values())).shape[0]
            used = min(have, need)
            pieces.append({k: v[:used] for k, v in self._buffer.items()})
            self._buffer = {k: v[used:] for k, v in self._buffer.items()}
            need -= used
        return {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}


def _timestamps_match(want: np.ndarray, stored: np.ndarray) -> bool:
    """Compare against the float32 the table stores, with an absolute bound only (no age-growing rtol)."""
    expected = np.asarray(want).astype(np.float32).astype(np.float64)
    return bool(np.allclose(expected, stored, rtol=0, atol=TOLERANCE))


def _column(batch: Any, name: str) -> np.ndarray:
    return np.asarray(batch.column(name).to_pylist(), dtype=np.float64)


class _Scan:
    """What one pass over the data table yields: counts, per-episode assignments, null counts and timestamps."""

    def __init__(self) -> None:
        self.counts: list[int] = []
        self.assigned: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        self.nulls: dict[str, dict[int, int]] = {n: {} for n in meta.OMITTABLE_FIELDS}
        self.absent: list[str] = []  # omittable columns the first deficient file lacks
        self.foreign: int | None = None  # first null-holding row's owner outside the episode table
        self.stamps: list[np.ndarray] | None = None


def _scan_data(
    shard: Path,
    group: Sequence[Prepared] | None,
    delivery: meta.Delivery | None,
    report: Report,
    episodes: int = 0,
    stamps: bool = False,
) -> _Scan | None:
    """Stream the data table once, in bounded batches: per-episode counts, ordering, null counts of the omittable
    columns, optionally the timestamps of the ``episodes`` known episodes and, given a source, every value.

    Also keeps each episode's ``(timestamp, subtask_index)`` pairs for the annotation check."""
    import pyarrow.parquet as pq

    files = sorted((shard / "data").glob("chunk-*/file-*.parquet"))
    if not files:
        report.add("verify.parquet", "the data table is missing", shard=shard.name)
        return None
    out = _Scan()
    counts: dict[int, int] = {}
    last: dict[int, float] = {}
    parts: dict[int, list[np.ndarray]] = {}
    expected = _Expected(group, delivery) if group is not None and delivery is not None else None
    omitted = frozenset(group[0].unavailable) if group else frozenset()  # one declaration per shard
    compared = [n for n in rows_fields() if n not in omitted] if expected else []
    needed = ["episode_index", "timestamp", *compared, *omitted, *(["subtask_index"] if expected else [])]
    bad: set[str] = set()
    try:
        for file in files:
            parquet = pq.ParquetFile(file)
            names = parquet.schema_arrow.names
            absent = [c for c in needed if c not in names]
            if absent:
                report.add("verify.schema", f"the data table lacks columns {absent}", shard=shard.name)
                return None
            lacking = sorted(set(meta.OMITTABLE_FIELDS) - set(names))
            if lacking and not out.absent:
                out.absent = lacking
            tracked = [n for n in meta.OMITTABLE_FIELDS if n in names]
            columns = list(dict.fromkeys([*needed, *tracked]))
            for batch in parquet.iter_batches(batch_size=BATCH, columns=columns):
                index = np.asarray(batch.column("episode_index").to_pylist(), dtype=np.int64)
                times = _column(batch, "timestamp")
                picked_all = (
                    np.asarray(batch.column("subtask_index").to_pylist(), dtype=np.int64)
                    if expected is not None
                    else None
                )
                # Group rows by owner once; the stable order keeps each episode's rows in table order.
                order = np.argsort(index, kind="stable")
                owners = index[order]
                cuts = np.flatnonzero(np.diff(owners)) + 1
                starts = np.concatenate([[0], cuts]) if owners.size else np.zeros(0, np.intp)
                bounds = np.append(starts, owners.size)
                null_runs = {}
                for name in tracked:
                    column = batch.column(name)
                    if column.null_count:
                        flags = column.is_null().to_numpy(zero_copy_only=False).astype(np.int64)[order]
                        null_runs[name] = np.add.reduceat(flags, starts)
                for g in range(starts.size):
                    e = int(owners[starts[g]])
                    rows_of = order[bounds[g] : bounds[g + 1]]
                    sel = times[rows_of]
                    if not np.isfinite(sel).all():
                        bad.add(f"episode {e} has non-finite timestamps")
                    counts[e] = counts.get(e, 0) + int(sel.size)
                    if (np.diff(sel) <= 0).any() or (e in last and sel[0] <= last[e]):
                        bad.add(f"episode {e} timestamps do not increase")
                    last[e] = float(sel[-1])
                    if picked_all is not None:
                        out.assigned.setdefault(e, []).append((sel, picked_all[rows_of]))
                    if stamps and 0 <= e < episodes:
                        parts.setdefault(e, []).append(sel)
                    for name, runs in null_runs.items():
                        if runs[g]:
                            if not 0 <= e < episodes:
                                out.foreign = e if out.foreign is None else out.foreign
                            else:
                                out.nulls[name][e] = out.nulls[name].get(e, 0) + int(runs[g])
                if expected is None:
                    continue
                try:
                    want = expected.take(index.size)
                except _SourceChanged as error:
                    report.add(
                        "verify.source_evidence",
                        f"the source no longer supports the delivered rows: {error}",
                        shard=shard.name,
                        episode=error.episode,
                    )
                    return None
                if want is None or not np.array_equal(want["episode_index"], index):
                    report.add("verify.rows", "delivered rows do not follow the source episodes", shard=shard.name)
                    return None
                if not _timestamps_match(want["timestamp"], times):
                    bad.add("delivered timestamps differ from the aligned source exposure times")
                for name in omitted:
                    if batch.column(name).null_count != index.size:
                        bad.add(f"{name} is declared unavailable but holds values")
                for name in compared:
                    if batch.column(name).null_count:
                        bad.add(f"{name} holds nulls but is not declared unavailable")
                        continue
                    stored = np.asarray(batch.column(name).to_pylist(), dtype=np.float64).reshape(index.size, -1)
                    if not np.allclose(stored, want[name].reshape(index.size, -1), atol=TOLERANCE):
                        bad.add(f"{name} differs from the values recomputed from the source")
    except (ValueError, OSError, KeyError) as error:
        report.add("verify.parquet", f"the data table cannot be read: {error}", shard=shard.name)
        return None
    for message in sorted(bad):
        report.add("verify.values", message, shard=shard.name)
    if counts and (min(counts) < 0 or max(counts) >= episodes):
        report.add("verify.rows", "the data table holds out-of-range episode indices", shard=shard.name)
        return None
    out.counts = [counts.get(i, 0) for i in range(max(counts) + 1)] if counts else []
    if stamps:
        out.stamps = [np.concatenate(parts.pop(e)) if e in parts else np.empty(0) for e in range(episodes)]
    return out


def _verify_availability(
    shard: Path,
    info: dict[str, Any],
    table: Any,
    lengths: list[int],
    group: Sequence[Prepared] | None,
    report: Report,
    scan: _Scan,
) -> None:
    """The persisted availability (extension marker and per-episode ``unavailable_fields``) against the null
    counts of the omittable columns from the data-table scan, independently of the writer."""
    extensions = info.get(schema.EXTENSION_KEY)
    if extensions is not None and not isinstance(extensions, dict):
        report.add("verify.availability", f"{schema.EXTENSION_KEY} must be an object", shard=shard.name)
        extensions = None
    try:
        schema.mock_data(info)
    except ValueError as error:
        report.add("verify.availability", str(error), shard=shard.name)
    # Only the keys this reader knows are judged; others are optional metadata and left alone.
    marker = (extensions or {}).get(schema.UNAVAILABLE_COLUMN)
    has_column = schema.UNAVAILABLE_COLUMN in table.column_names
    if (marker is not None) != has_column:
        report.add("verify.availability", "the availability marker and the episode column disagree", shard=shard.name)
    if marker is not None and (type(marker) is not int or marker != schema.UNAVAILABLE_FIELDS_VERSION):
        report.add("verify.availability", f"unsupported availability marker {marker!r}", shard=shard.name)
    declared = (
        [set(v or []) for v in table.column(schema.UNAVAILABLE_COLUMN).to_pylist()]
        if has_column
        else [set() for _ in lengths]
    )
    if any(not d <= meta.OMITTABLE_FIELDS for d in declared):
        report.add("verify.availability", "an episode declares a field that cannot be unavailable", shard=shard.name)
        return
    if group is not None and (
        len(group) != len(declared) or any(d != set(p.unavailable) for d, p in zip(declared, group, strict=True))
    ):
        report.add("verify.availability", "the declared fields differ from the prepared source takes", shard=shard.name)
    if scan.absent:
        report.add("verify.availability", f"the data table lacks columns {scan.absent}", shard=shard.name)
        return
    if scan.foreign is not None:
        report.add("verify.availability", f"a row names episode {scan.foreign}", shard=shard.name)
        return
    nulls = scan.nulls
    for e, length in enumerate(lengths):
        for name in sorted(meta.OMITTABLE_FIELDS):
            want = length if name in declared[e] else 0
            if nulls[name].get(e, 0) != want:
                report.add(
                    "verify.availability",
                    f"episode {e}: {name} has {nulls[name].get(e, 0)} nulls, expected {want}",
                    shard=shard.name,
                    episode=e,
                )


def rows_fields() -> list[str]:
    names = ["observation.state.camera_position", "observation.state.camera_rotation"]
    for side in meta.SIDES:
        names += [
            f"observation.state.hand_{side}_cam",
            f"observation.state.hand_{side}_cam_rotation",
            f"{side}_hand_mask",
            f"{side}_hand_confidence",
        ]
    return names


def verify_shard(shard: Path, group: Sequence[Prepared] | None, delivery: meta.Delivery | None, report: Report) -> None:
    """Check one shard directory structurally and, given the prepared takes, against the native evidence."""
    import pyarrow.parquet as pq

    info = _info(shard, report)
    if info is None:
        return
    try:
        episode_files = sorted((shard / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
        episodes = [pq.read_table(f) for f in episode_files]
        if not episodes:
            raise ValueError("no episode table")
        import pyarrow as pa

        table = pa.concat_tables(episodes)
        lengths = [int(v) for v in table.column("length").to_pylist()]
        ids = table.column("episode_id").to_pylist()
    except (ValueError, OSError, KeyError) as error:
        report.add("verify.parquet", f"the episode table cannot be read: {error}", shard=shard.name)
        return
    gapped = delivery is not None and delivery.missing_view == "omit"
    scanned = _scan_data(shard, group, delivery, report, len(lengths), gapped)
    if scanned is None:
        return
    counts, assigned = scanned.counts, scanned.assigned
    _verify_availability(shard, info, table, lengths, group, report, scanned)
    if counts != lengths:
        report.add(
            "verify.rows", f"data rows per episode {counts} differ from episode lengths {lengths}", shard=shard.name
        )
    if sum(lengths) != info["total_frames"] or len(lengths) != info.get("total_episodes"):
        report.add("verify.rows", "info.json totals differ from the episode table", shard=shard.name)
    _verify_videos(shard, info, table, lengths, report, group, delivery, scanned.stamps)
    extension.verify(shard, group, delivery.glove if delivery else None, report)
    if group is None or delivery is None:
        return
    if len(group) != len(lengths) or [g.episode_id for g in group] != ids:
        report.add("verify.identity", "delivered episode IDs differ from the source takes", shard=shard.name)
        return
    for e, item in enumerate(group):
        if lengths[e] != item.plan.frames:
            item.report.add("verify.frames", f"delivered {lengths[e]} frames, the source plan has {item.plan.frames}")
    _verify_subtasks(shard, table, group, assigned, report)
    _verify_content(shard, info, table, group, report)


def _verify_videos(
    shard: Path,
    info: dict[str, Any],
    table: Any,
    lengths: list[int],
    report: Report,
    group: Sequence[Prepared] | None,
    delivery: meta.Delivery | None = None,
    stamps: list[np.ndarray] | None = None,
) -> None:
    fps = float(info["fps"])
    # Omit mode delivers each frame at its row's measured timestamp, so the video's own presentation times must
    # match the rows to one 90 kHz tick plus float32 storage rounding. Only the delivery record enables this.
    ticks = 1.5 / video.TIMESCALE
    features = info.get("features")
    keys = (
        [k for k, f in features.items() if isinstance(f, dict) and f.get("dtype") == "video"]
        if isinstance(features, dict)
        else []
    )
    keys = keys or [
        c[len("videos/") : -len("/file_index")]
        for c in table.column_names
        if c.startswith("videos/") and c.endswith("/file_index")
    ]
    required = ("file_index", "chunk_index", "from_timestamp", "to_timestamp")
    for key in list(keys):
        absent = [n for n in required if f"videos/{key}/{n}" not in table.column_names]
        if absent:
            report.add("verify.video_missing", f"{key} lacks the episode columns {absent}", shard=shard.name)
            keys.remove(key)
    probed: dict[Path, dict[str, Any]] = {}
    for key in keys:
        columns = {
            n: table.column(f"videos/{key}/{n}").to_pylist()
            for n in ("file_index", "chunk_index", "from_timestamp", "to_timestamp")
        }
        for e, length in enumerate(lengths):
            path = shard / info["video_path"].format(
                video_key=key, chunk_index=columns["chunk_index"][e], file_index=columns["file_index"][e]
            )
            if not path.resolve().is_relative_to(shard.resolve()):
                report.add("verify.video_missing", f"{key} names a file outside the shard", shard=shard.name)
                continue
            if not path.is_file():
                report.add("verify.video_missing", f"{path.name} of {key} is missing", shard=shard.name)
                continue
            if path not in probed:
                probed[path] = video.probe(path)
            facts = probed[path]
            if not facts["ok"]:
                report.add("verify.video", f"{key}: {facts['error']}", shard=shard.name)
                continue
            start, end = columns["from_timestamp"][e], columns["to_timestamp"][e]
            if start is None or end is None or not np.isfinite([start, end]).all() or end < start:
                report.add(
                    "verify.video_span",
                    f"{key} episode {e} has missing, nonfinite or reversed bounds ({start}, {end})",
                    shard=shard.name,
                )
                continue
            if facts["codec"] not in ("h264", "hevc"):
                report.add("verify.codec", f"{key} uses {facts['codec']}", shard=shard.name)
            if stamps is not None and stamps[e] is not None:
                _verify_timeline(
                    report,
                    shard,
                    key,
                    e,
                    np.asarray(facts["pts"]),
                    stamps[e],
                    start,
                    end,
                    ticks,
                    facts.get("durations"),
                )
                if key == keys[-1]:
                    stamps[e] = None  # consumed; release it
            elif abs((end - start) * fps - length) > 0.5:
                report.add(
                    "verify.video_span",
                    f"{key} episode {e} spans {end - start:.3f} s for {length} rows",
                    shard=shard.name,
                )
            if facts["frames"] != length if stamps is not None else facts["frames"] < round(end * fps):
                report.add(
                    "verify.video_frames",
                    f"{key} has {facts['frames']} frames, episode {e} has {length} rows",
                    shard=shard.name,
                )
            if group is not None and e < len(group):
                camera = next((c for c, v in group[e].views.items() if v == key), None)
                if camera and (facts["width"], facts["height"]) != group[e].frame_sizes[camera]:
                    report.add(
                        "verify.video_size",
                        f"{key} is {facts['width']}x{facts['height']}, the source is {group[e].frame_sizes[camera]}",
                        shard=shard.name,
                    )


def _verify_timeline(
    report: Report,
    shard: Path,
    key: str,
    episode: int,
    pts: np.ndarray,
    stamps: np.ndarray,
    start: float,
    end: float,
    tol: float,
    durations: Sequence[float | None] | None = None,
) -> None:
    """Each decoded frame must be presented at its row's timestamp (plus the episode's start in the file)."""
    finite = np.isfinite(pts).all() and np.isfinite(stamps).all() and np.isfinite([start]).all()
    if pts.size != stamps.size or not finite or (np.diff(pts) <= 0).any():
        report.add(
            "verify.video_timing",
            f"{key} episode {episode}: {pts.size} presentation times for {stamps.size} rows, or not increasing",
            shard=shard.name,
        )
        return
    if durations is None or len(durations) != pts.size or any(d is None or not d > 0 for d in durations):
        report.add(
            "verify.video_timing",
            f"{key} episode {episode}: a frame has no positive duration, so the episode end cannot be checked",
            shard=shard.name,
        )
        return
    exclusive_end = float(np.max(pts + np.asarray(durations)))
    if abs(exclusive_end - end) > tol:
        report.add(
            "verify.video_timing",
            f"{key} episode {episode}: the last frame ends at {exclusive_end:.4f} s, the episode ends at {end:.4f} s",
            shard=shard.name,
        )
        return
    offset = float(np.abs(pts - (stamps + start)).max())
    if offset > tol + float(np.abs(stamps).max()) * 2.0**-23:
        report.add(
            "verify.video_timing",
            f"{key} episode {episode}: a frame is presented {offset:.4f} s from its row timestamp",
            shard=shard.name,
        )


def _frames(path: Path, indices: Sequence[int]) -> dict[int, np.ndarray]:
    """The pictures at ``indices`` by sequential decoding, which is exact where seeking is not (long keyframe
    intervals make a seek land on a neighboring picture)."""
    import cv2

    wanted = sorted({int(i) for i in indices if i >= 0})
    found: dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(str(path))
    try:
        at = 0
        for target in wanted:
            while at < target:
                if not cap.grab():
                    return found
                at += 1
            ok, image = cap.read()
            if not ok:
                return found
            found[target] = image
            at += 1
    finally:
        cap.release()
    return found


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


def _verify_content(shard: Path, info: dict[str, Any], table: Any, group: Sequence[Prepared], report: Report) -> None:
    """Compare sampled delivered pictures with the source pictures the plan selected for those rows.

    Equal counts and frame rates cannot prove identity: a shifted or swapped video of the same size has both. A
    sample whose neighboring source pictures look the same cannot tell a shift from a match, so it is not counted;
    a camera is reported as verified by content only when at least one distinguishing sample passed and none failed.
    Sample coverage is always reported."""
    for e, item in enumerate(group):
        for camera in item.cameras:
            key = item.views[camera]
            path = shard / info["video_path"].format(
                video_key=key,
                chunk_index=table.column(f"videos/{key}/chunk_index")[e].as_py(),
                file_index=table.column(f"videos/{key}/file_index")[e].as_py(),
            )
            selected = item.plan.index[camera]
            picks = sorted(
                {
                    0,
                    selected.size // 2,
                    selected.size - 1,
                    *np.linspace(0, selected.size - 1, SAMPLES).astype(int).tolist(),
                }
            )
            failed, distinguishing = False, 0
            near_rows = {r for row in picks for r in (row - 1, row, row + 1) if 0 <= r < selected.size}
            delivered_frames = _frames(path, picks)
            source_frames = _frames(item.take.video_path(camera), [int(selected[r]) for r in near_rows])
            for row in picks:
                delivered = delivered_frames.get(row)
                source = source_frames.get(int(selected[row]))
                if delivered is None or source is None or delivered.shape != source.shape:
                    item.report.add(
                        "verify.content", f"{camera} row {row}: a picture cannot be compared", camera=camera, row=row
                    )
                    failed = True
                    break
                same = _distance(delivered, source)
                near = []
                for r in (row - 1, row + 1):
                    neighbor = source_frames.get(int(selected[r])) if 0 <= r < selected.size else None
                    if neighbor is not None and neighbor.shape == delivered.shape:
                        near.append((_distance(delivered, neighbor), _distance(source, neighbor)))
                separable = any(apart > AMBIGUOUS_S for _, apart in near)
                if same > CONTENT_LIMIT or (
                    separable and any(d + 1.0 < same for d, apart in near if apart > AMBIGUOUS_S)
                ):
                    item.report.add(
                        "verify.content",
                        f"{camera} row {row}: the delivered picture is not the selected source exposure",
                        camera=camera,
                        row=row,
                        difference=same,
                    )
                    failed = True
                    break
                distinguishing += separable
            entry = item.report.streams["correspondence"][camera]
            entry.update(content_samples=len(picks), content_distinguishing=distinguishing, rows=int(selected.size))
            entry["verified_by_content"] = not failed and distinguishing > 0
            if not failed and distinguishing == 0:
                item.report.add(
                    "verify.content_unverified",
                    f"{camera}: neighboring source pictures are alike, so sampled pictures cannot show the delivered "
                    "video is not shifted; correspondence is unverified by content",
                    "warning",
                    camera=camera,
                )


def _verify_subtasks(
    shard: Path,
    table: Any,
    group: Sequence[Prepared],
    assigned: dict[int, list[tuple[np.ndarray, np.ndarray]]],
    report: Report,
) -> None:
    """The stored tier, intervals, source IDs and attributes, and every row's frame assignment, against the source."""
    import pyarrow.parquet as pq

    try:
        stored = pq.read_table(shard / DICTIONARY / "subtasks.parquet").to_pylist()
        tiers = table.column("annotation_tier").to_pylist()
    except (ValueError, OSError, KeyError) as error:
        report.add("verify.subtasks", f"subtasks cannot be read: {error}", shard=shard.name)
        return
    standard = {"subtask_index", "episode_index", "timestamp_start", "timestamp_end", "source_id", "subtask"}
    by_owner: dict[Any, list[dict[str, Any]]] = {}
    for r in stored:
        by_owner.setdefault(r["episode_index"], []).append(r)
    for e, item in enumerate(group):
        want = sorted(item.occurrences, key=lambda o: o.start)
        if tiers[e] != ("T1_T2" if want else "T1"):
            item.report.add("verify.subtasks", f"annotation tier {tiers[e]!r} does not match the supplied subtasks")
        have = sorted(by_owner.get(e, []), key=lambda r: r["timestamp_start"])
        if len(have) != len(want):
            item.report.add("verify.subtasks", "the number of stored subtasks differs from the supplied ones")
            continue
        for row, occurrence in zip(have, want, strict=True):
            keys = {k for k in row if k not in standard} | set(occurrence.attributes)
            extra = {k: row.get(k) for k in keys}
            wanted = {k: occurrence.attributes.get(k) for k in keys}
            if (
                row["subtask"] != occurrence.label
                or row["source_id"] != occurrence.source_id
                or abs(row["timestamp_start"] - occurrence.start) > 1e-6
                or abs(row["timestamp_end"] - occurrence.end) > 1e-6
                or extra != wanted
            ):
                item.report.add("verify.subtasks", f"stored subtask {occurrence.label!r} differs from the source")
        pairs = assigned.pop(e, [])  # consumed here
        stamps = np.concatenate([a for a, _ in pairs]) if pairs else np.zeros(0)
        picked = np.concatenate([b for _, b in pairs]) if pairs else np.zeros(0, np.int64)
        del pairs
        starts = np.asarray([o.start for o in want])
        ends = np.asarray([o.end for o in want])
        ordinal = np.searchsorted(starts, stamps, side="right") - 1 if want else np.full(stamps.size, -1)
        ordinal = np.where((ordinal >= 0) & (stamps < ends[np.clip(ordinal, 0, None)] if want else False), ordinal, -1)
        # Ordinal per stored index once; a repeated index keeps its last row, as an in-order overwrite would.
        ordinals = {r["subtask_index"]: n for n, r in enumerate(have) if isinstance(r["subtask_index"], int)}
        keys = np.asarray(sorted(ordinals), dtype=np.int64)
        slots = np.asarray([ordinals[k] for k in keys.tolist()], dtype=np.int64)
        at = np.clip(np.searchsorted(keys, picked), 0, max(keys.size - 1, 0))
        known = (keys[at] == picked) if keys.size else np.zeros(picked.size, bool)
        stored_ordinal = np.where(known, slots[at] if keys.size else -1, -1)
        unknown = (picked != -1) & ~known
        if unknown.any() or not np.array_equal(ordinal, stored_ordinal):
            item.report.add("verify.subtasks", "per-frame subtask assignments differ from the trimmed source intervals")


def _record_header_problem(record: dict[str, Any]) -> str | None:
    """Why ``delivery.json`` is not a converter delivery record this code reads; a record with neither header key
    is a legacy one and accepted."""
    from .convert import RECORD_KIND, RECORD_VERSION

    kind, version = record.get("record_kind"), record.get("schema_version")
    if kind is None and version is None:
        return None
    if kind != RECORD_KIND:
        return f"delivery.json is a {kind!r} record, not {RECORD_KIND!r}"
    if type(version) is not int or version != RECORD_VERSION:
        return f"delivery.json schema_version {version!r} is not supported (supported: {RECORD_VERSION})"
    return None


def validate_delivery(output: Path, source: Any) -> Report:
    """Recheck ``output``; with ``source`` also compare it with the native takes."""
    report = Report("validate", output=str(output))
    if not output.is_dir():
        raise FileNotFoundError(f"delivery {output} is not a directory")
    try:
        record = json.loads((output / "delivery.json").read_text())
        if not isinstance(record, dict) or "outputs" not in record:
            raise ValueError("not a delivery record")
        if problem := _record_header_problem(record):
            report.add("verify.record", problem)
            return report
        shapes = {"outputs": dict, "shards": list, "episodes": dict, "takes": list, "delivery_metadata": dict}
        wrong = [k for k, t in shapes.items() if k in record and not isinstance(record[k], t)]
        if wrong or not all(isinstance(n, str) and n == Path(n).name for n in record.get("shards", [])):
            report.add("verify.record", f"delivery.json has malformed members: {wrong or ['shards']}")
            return report
    except (OSError, ValueError):
        record = None
        report.add(
            "verify.record",
            "delivery.json is missing or unreadable; its inventory and comparisons are unavailable",
            "warning",
        )
    shards = sorted(p for p in output.glob("shard-*") if p.is_dir())
    if record is not None:
        _verify_inventory(output, record, report)
        recorded = record.get("shards", [])
        if sorted(recorded) != sorted(p.name for p in shards):
            report.add(
                "verify.shards",
                f"delivery.json lists shards {sorted(recorded)}, the delivery holds {sorted(p.name for p in shards)}",
            )
    if not shards:
        report.add("verify.shards", "the delivery has no shard directories")
        return report
    report.shards = [str(s) for s in shards]
    prepared: dict[str, Prepared] = {}
    delivery = None
    recorded_takes: dict[Any, dict[str, Any]] = {}
    for t in (record or {}).get("takes", []):
        recorded_takes.setdefault(t.get("episode_id"), t)
    if record is not None:
        delivery = meta.load(record["delivery_metadata"])
    if source is not None and record is not None:
        labels = hands.load_for(delivery, report)
        for path in discover(source):
            take_report, item = prepare_take(path, delivery, labels, fields=False)
            report.takes.append(take_report)
            _compare_source_hashes(take_report, recorded_takes)
            if item is not None:
                prepared[item.episode_id] = item
    elif source is not None:
        report.add("verify.compare", "comparison with native evidence needs delivery.json")
    elif record is not None:
        report.add("verify.compare", "no source supplied; comparison with native evidence was not performed", "info")
        report.takes = [
            TakeReport(source=t["source"], episode_id=t.get("episode_id"), frames=t.get("frames", 0))
            for t in record.get("takes", [])
        ]
    by_shard: dict[Any, list[tuple[Any, str]]] = {}
    if record is not None and source is not None:
        for k, v in record["episodes"].items():
            by_shard.setdefault(v["shard"], []).append((v["index"], k))
    for shard in shards:
        group = None
        if source is not None and delivery is not None and record is not None:
            wanted = sorted(by_shard.get(shard.name, []))
            items = [prepared.get(k) for _, k in wanted]
            if all(i is not None for i in items):
                group = items
            else:
                report.add("verify.compare", f"{shard.name}: some source takes were not found or did not qualify")
        verify_shard(shard, group, delivery, report)
    return report


def _verify_inventory(output: Path, record: dict[str, Any], report: Report) -> None:
    """The delivery holds exactly the shards, files and digests its record names."""
    present = {
        p.relative_to(output).as_posix(): p for p in output.rglob("*") if p.is_file() and p.name != "delivery.json"
    }
    for name in record.get("shards", []):
        if not (output / name).is_dir():
            report.add("verify.shard_missing", f"shard {name} named by delivery.json is missing")
    for rel, digest in record["outputs"].items():
        path = present.get(rel)
        if path is None:
            report.add("verify.file_missing", f"{rel} named by delivery.json is missing")
        elif sha256_file(path) != digest:
            report.add("verify.digest", f"{rel} differs from the digest recorded at conversion")
    for rel in sorted(set(present) - set(record["outputs"])):
        report.add("verify.file_extra", f"{rel} is not part of the recorded delivery")
    for path, digest in (record.get("external_inputs") or {}).items():
        if not Path(path).is_file() or sha256_file(Path(path)) != digest:
            report.add(
                "verify.input_changed", f"external input {path} is missing or changed since conversion", "warning"
            )


def _compare_source_hashes(take: TakeReport, recorded: dict[Any, dict[str, Any]]) -> None:
    then = recorded.get(take.episode_id)
    if then is None:
        take.add("verify.source", "the source take is not part of the recorded delivery")
        return
    for name, digest in (then.get("source_hashes") or {}).items():
        now = take.source_hashes.get(name)
        if now is None:
            take.add("verify.input_missing", f"{name} was an input at conversion and is not available now")
        elif now != digest:
            take.add("verify.source_changed", f"{name} differs from the input used at conversion")
