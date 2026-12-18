# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Episode-close and shard-close rules: capture coverage, alignment and duration, and audit readback."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ... import schema
from .policy import CapturePolicy

if TYPE_CHECKING:
    from ..core import EpisodeWriter, ShardWriter
    from ..tables import ShardSink


def _warn(shard: ShardWriter, episode: EpisodeWriter, code: str, message: str, **where: Any) -> None:
    shard.emit(
        code, message, phase=where.pop("phase", "episode_close"), severity="warning", effect="continues",
        episode=episode, **where,
    )  # fmt: skip


def _block(
    shard: ShardWriter, episode: EpisodeWriter | None, code: str, message: str, *, hard: bool = True, **where: Any
) -> None:
    """A consistency failure of the written files is hard; pass ``hard=False`` for a data-quality finding."""
    shard.emit(
        code, message, phase=where.pop("phase", "episode_close"), effect="publication_blocked",
        episode=episode, hard=hard, **where,
    )  # fmt: skip


def close_capture(shard: ShardWriter, episode: EpisodeWriter, stamps: np.ndarray, decoded: dict[str, int]) -> None:
    """Duration, capture coverage and alignment of one verified episode. ``decoded`` maps view to image count."""
    p: CapturePolicy = shard.validator.policy
    fps = shard.config.fps
    if len(stamps):
        duration = float(stamps[-1] - stamps[0])
        if not p.min_duration_s <= duration <= p.max_duration_s:
            _warn(
                shard, episode, "episode.duration",
                f"the take lasts {duration:.3g} s, outside {p.min_duration_s:g}-{p.max_duration_s:g} s",
                observed=duration, expected=[p.min_duration_s, p.max_duration_s], unit="s",
            )  # fmt: skip
    captures = {vid: entry["capture"] for vid, entry in episode.videos.items() if entry.get("capture") is not None}
    _coverage(shard, episode, stamps, decoded, captures, p, fps)
    _alignment(shard, episode, captures, p)
    _reference(shard, episode, stamps, captures, p)
    if episode.tracking is not None:
        episode.tracking.close(int(max(episode._next_frame - 1, 0)))


def _coverage(shard, episode, stamps, decoded, captures, p, fps) -> None:
    spans = [float(c.times[-1] - c.times[0]) for c in captures.values() if len(c.times) > 1]
    if not spans:
        return
    if len(stamps) > 1:
        spans.append(float(stamps[-1] - stamps[0]))
    minimum = p.coverage_ratio * (max(spans) * fps - 3)
    for video_id in captures:
        count = decoded.get(video_id)
        if count is not None and count < minimum:
            _warn(
                shard, episode, "video.capture_coverage",
                f"{video_id} delivers {count} images for a {max(spans):.3g} s source span",
                video_id=video_id, observed=count, expected=float(np.ceil(minimum)), unit="images",
            )  # fmt: skip


def _reference(shard, episode, stamps, captures, p) -> None:
    """Offset of each fully mapped video's exposure times from the stored row times, matched by position.

    Every row is judged against ``reference_offset_s`` plus the mapping's stated uncertainty; the video is
    reported when more than ``reference_offset_fraction`` of rows exceed it, so a constant shift, a drift or a
    shift confined to one stretch each show. Positional matching is only evidence when the image count equals
    the row count, and a mapping of unknown uncertainty gives no verdict: both are reported as skipped. A video
    without a capture clock (a generated playback clock) cannot establish an offset and is not judged."""
    for video_id, capture in captures.items():
        if not capture.mapped:
            continue
        reason = None
        if capture.uncertainty is None:
            reason = "its clock mapping states no uncertainty"
        elif len(capture.times) != len(stamps):
            reason = (
                f"it has {len(capture.times)} images for {len(stamps)} rows, so rows cannot be matched by position"
            )
        if reason:
            shard.emit(
                "validation.skipped",
                f"timing.reference_offset was not evaluated for {video_id}: {reason}",
                phase="episode_close", severity="info", episode=episode,
                video_id=video_id, field="reference exposures", expected="timing.reference_offset",
            )  # fmt: skip
            continue
        if len(stamps) == 0:
            continue
        offset = capture.times - np.asarray(stamps, dtype=np.float64)
        allowed = p.reference_offset_s + capture.uncertainty
        beyond = np.abs(offset) > allowed
        fraction = float(beyond.mean())
        if fraction > p.reference_offset_fraction:
            worst = int(np.argmax(np.abs(offset)))
            _warn(
                shard, episode, "timing.reference_offset",
                f"{video_id} exposures are {offset[worst]:+.3g} s from the stored row times at row {worst}; "
                f"{int(beyond.sum())} of {len(offset)} rows ({fraction:.0%}) differ by more than {allowed:.3g} s "
                f"(mapping uncertainty {capture.uncertainty:.3g} s)",
                video_id=video_id, frame_index=worst,
                observed=float(offset[worst]), expected=allowed, unit="s",
            )  # fmt: skip


def _alignment(shard, episode, captures, p) -> None:
    """Cross-camera and tracking skew, judged only where the evidence bounds it.

    A mapping whose uncertainty is unknown never produces a finding, and an interpolated sample counts as
    skewed only by its distance from the image time to the bracket, not to the bracket's midpoint.
    """
    mapped = {vid: c for vid, c in captures.items() if c.mapped}
    if not mapped:
        return
    ids = [vid for vid in shard.config.views if vid in mapped]
    reference = ids[0]
    ref = mapped[reference]
    for video_id in ids[1:]:
        other = mapped[video_id]
        if ref.uncertainty is None or other.uncertainty is None:
            continue
        m = min(len(ref.times), len(other.times))
        skew = np.abs(ref.times[:m] - other.times[:m])
        uncertainty = ref.uncertainty + other.uncertainty
        allowed = p.alignment_tolerance_s + uncertainty
        worst = int(np.argmax(skew)) if m else 0
        if m and skew[worst] > allowed:
            _warn(
                shard, episode, "timing.alignment",
                f"{video_id} differs from {reference} by {skew[worst]:.3g} s at image {worst} "
                f"(mapping uncertainty {uncertainty:.3g} s)",
                video_id=video_id, source_id=reference, frame_index=worst,
                observed=float(skew[worst]), expected=allowed, unit="s",
            )  # fmt: skip
    if episode.tracking is None:
        return
    # Taken out of the episode: they are judged here once and must not stay reachable after it closes.
    source_times, episode.tracking.source_times = episode.tracking.source_times, {}
    if ref.uncertainty is None:
        return
    allowed = p.tracking_alignment_tolerance_s + ref.uncertainty
    for key, samples in source_times.items():
        idx = np.array([i for i, _, _ in samples], dtype=np.int64)
        early = np.array([lo for _, lo, _ in samples])
        late = np.array([hi for _, _, hi in samples])
        keep = idx < len(ref.times)
        if not keep.any():
            continue
        image = ref.times[idx[keep]]
        skew = np.maximum(np.maximum(early[keep] - image, image - late[keep]), 0.0)
        worst = int(np.argmax(skew))
        if skew[worst] > allowed:
            _warn(
                shard, episode, "timing.alignment",
                f"{key} was measured {skew[worst]:.3g} s outside the {reference} image time "
                f"of frame {int(idx[keep][worst])}",
                video_id=reference, source_id=key, frame_index=int(idx[keep][worst]),
                observed=float(skew[worst]), expected=allowed, unit="s",
            )  # fmt: skip


# -- audit -------------------------------------------------------------------------------------------------------
#: Rows per Parquet batch of a readback, so memory stays bounded however long an episode or shard is.
BATCH_ROWS = 4096
_HANDS = tuple(
    (
        f"{side}_hand_confidence",
        f"observation.state.hand_{side}_cam",
        f"observation.state.hand_{side}_cam_rotation",
    )
    for side in ("left", "right")
)


def _owner_runs(owners: np.ndarray, at: np.ndarray | None = None):
    """
    Yield ``(owner, rows)`` per distinct owner in ascending order; ``rows`` are ascending row positions
    (restricted to ``at`` when given). One stable sort, however many owners and however they are ordered.
    """
    rows = np.arange(len(owners)) if at is None else at
    if not len(rows):
        return
    keys = owners[rows]
    order = np.argsort(keys, kind="stable")
    keys, rows = keys[order], rows[order]
    starts = np.flatnonzero(np.diff(keys)) + 1
    for lo, hi in zip(np.concatenate(([0], starts)), np.concatenate((starts, [len(keys)])), strict=True):
        yield int(keys[lo]), rows[lo:hi]


def _declarations(owners: np.ndarray, episode_of):
    """A function ``name -> per-row mask`` of rows whose owning episode declared ``name`` unavailable.
    Owners are grouped once, however many columns ask."""
    uniq, inverse = np.unique(owners, return_inverse=True)
    episodes = [episode_of(int(o)) for o in uniq]

    def declared(name: str) -> np.ndarray:
        per_owner = np.array([e is not None and name in e.unavailable for e in episodes], dtype=bool)
        return per_owner[inverse.reshape(-1)] if len(uniq) else np.zeros(owners.shape, dtype=bool)

    return declared


def _read_failed(shard, episode, rel, phase, error) -> None:
    _block(
        shard, episode, "audit.read_failed",
        f"{rel} could not be read back for verification: {type(error).__name__}: {error}",
        phase=phase, path=rel, observed=type(error).__name__, expected="readable Parquet",
    )  # fmt: skip


def _bad_rows(column) -> np.ndarray:
    """Per-row mask of nonfinite values in a float or fixed-size-list-of-float column."""
    import pyarrow as pa

    values = column
    if pa.types.is_fixed_size_list(values.type):
        flat = values.flatten().to_numpy(zero_copy_only=False).reshape(len(values), -1)
        return ~np.isfinite(flat).all(axis=1)
    return ~np.isfinite(values.to_numpy(zero_copy_only=False))


def _is_int(value: Any) -> bool:
    """True for an integer (not a bool or None)."""
    return isinstance(value, int) and not isinstance(value, bool)


#: Stand-in for a null in an integer index column, distinct from every valid index and sentinel.
_NULL_INDEX = -9


def _ints(batch, name: str) -> np.ndarray:
    """Integer column ``name`` as int64 with each null replaced by ``_NULL_INDEX`` (never promoted to float)."""
    return batch.column(name).fill_null(_NULL_INDEX).to_numpy(zero_copy_only=False)


def _scan(shard, pq_file, rel, phase, episode_of, counts, owner_default=0, layout=None) -> None:
    """Numeric readback of one Parquet file in bounded batches.

    Finite values everywhere, and a zero-confidence hand holds only its zero sentinel. The first problem per
    episode and field is reported. ``counts`` accumulates rows per episode index when given.
    """
    import pyarrow as pa

    reported = shard.validator.numeric_reported
    for batch in pq_file.iter_batches(batch_size=BATCH_ROWS):
        names = batch.schema.names
        frames = _ints(batch, "frame_index")
        if "episode_index" in names:
            owners = _ints(batch, "episode_index")
        else:  # the staged rows file of one episode carries no episode column
            owners = np.full(batch.num_rows, owner_default, dtype=np.int64)
        if counts is not None:
            inside = (owners >= 0) & (owners < len(counts))
            present, seen = np.unique(owners[inside], return_counts=True)
            counts[present] += seen
        if layout is not None:
            layout.update(batch, owners, frames)
        problems: list[tuple[str, np.ndarray, str]] = []
        declared_rows = _declarations(owners, episode_of)
        for name in names:
            column = batch.column(name)
            if name.startswith(("camera_intrinsics/", "camera_extrinsics/")):
                continue  # NaN when a calibration is unavailable, by convention
            kind = column.type.value_type if pa.types.is_fixed_size_list(column.type) else column.type
            if name in schema.OMITTABLE_FIELDS and pa.types.is_integer(kind):
                null = column.is_null().to_numpy(zero_copy_only=False)
                declared = declared_rows(name)
                problems.append((name, null & ~declared, "missing required"))
                problems.append((name, ~null & declared, "nonnull unavailable"))
                continue
            if not pa.types.is_floating(kind):
                continue
            bad = _bad_rows(column)
            if name in schema.OMITTABLE_FIELDS:
                # Nulls are judged against each episode's declaration below, never as nonfinite values.
                null = column.is_null().to_numpy(zero_copy_only=False)
                bad &= ~null
                declared = declared_rows(name)
                problems.append((name, null & ~declared, "missing required"))
                problems.append((name, ~null & declared, "nonnull unavailable"))
            problems.append((name, bad, "nonfinite"))
        for conf, pos, rot in _HANDS:
            if conf in names and pos in names and rot in names:
                dead = batch.column(conf).fill_null(1.0).to_numpy(zero_copy_only=False) == 0
                for name in (pos, rot):
                    if batch.column(name).null_count:
                        continue  # declared unavailable: judged against the declaration above, holds no values
                    flat = batch.column(name).flatten().to_numpy(zero_copy_only=False).reshape(len(dead), -1)
                    problems.append((name, dead & (flat != 0).any(axis=1), "nonzero under zero confidence"))
        for name, bad, what in problems:
            if not bad.any():
                continue
            row = int(np.argmax(bad))
            owner = episode_of(int(owners[row]))
            key = (int(owners[row]), name)
            if owner is None or key in reported:
                continue
            reported.add(key)
            _block(
                shard, owner, "episode.numeric_integrity",
                f"{name} holds a {what} value in frame {int(frames[row])}",
                hard=False, phase=phase, frame_index=int(frames[row]), field=name, path=rel,
                observed=what,
                expected={"nonfinite": "finite", "missing required": "a value", "nonnull unavailable": "null"}.get(
                    what, "zero"
                ),
            )  # fmt: skip


def audit_episode(shard: ShardWriter, episode: EpisodeWriter, rows_path: Path) -> None:
    """Read the episode's staged rows back: persisted count against accepted rows, and numeric values."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rel = str(rows_path.relative_to(shard.staging))
    try:
        pq_file = pq.ParquetFile(rows_path)
        persisted = pq_file.metadata.num_rows
        accepted = episode._next_frame
        if persisted != accepted:
            _block(
                shard, episode, "episode.persisted_count",
                f"{persisted} rows were persisted for {accepted} accepted",
                path=rel, observed=persisted, expected=accepted, unit="rows",
            )  # fmt: skip
        _scan(shard, pq_file, rel, "episode_close", lambda _i: episode, None, episode.index)
    except (OSError, pa.ArrowException) as error:
        _read_failed(shard, episode, rel, "episode_close", error)


def audit_shard(shard: ShardWriter, sink: ShardSink) -> None:
    """Reopen the written tables: schema, persisted rows per episode, and the delivered numeric values."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = shard.staging
    data = schema.DATA_PATH.format(chunk_index=0, file_index=0)
    episodes = schema.EPISODES_PATH.format(chunk_index=0, file_index=0)
    mismatched = False
    for rel, expected in ((data, sink.data_schema), (episodes, sink.episodes_schema)):
        try:
            found = pq.read_schema(root / rel)
        except (OSError, pa.ArrowException) as error:
            _read_failed(shard, None, rel, "shard_close", error)
            return
        have = {f.name: f.type for f in found}
        for field in expected:
            if field.name not in have:
                mismatched = True
                _block(shard, None, "shard.schema", f"{rel} lacks {field.name}", phase="shard_close",
                       path=rel, field=field.name, observed="absent", expected=str(field.type))  # fmt: skip
            elif have[field.name] != field.type:
                mismatched = True
                _block(
                    shard, None, "shard.schema", f"{rel}: {field.name} is {have[field.name]}",
                    phase="shard_close", path=rel, field=field.name,
                    observed=str(have[field.name]), expected=str(field.type),
                )  # fmt: skip
    if mismatched:
        return  # a table whose schema disagrees cannot be read by column name
    counts = np.zeros(len(sink.records), dtype=np.int64)
    by_index = shard.episodes
    layout = _Layout.open(shard, root, data)
    try:
        _scan(
            shard,
            pq.ParquetFile(root / data),
            data,
            "shard_close",
            lambda i: by_index[i] if 0 <= i < len(by_index) else None,
            counts,
            layout=layout,
        )
    except (OSError, pa.ArrowException) as error:
        _read_failed(shard, None, data, "shard_close", error)
        return
    for record in sink.records:
        persisted = int(counts[record["index"]]) if record["index"] < len(counts) else 0
        if persisted != record["length"]:
            _block(
                shard, shard.episodes[record["index"]], "episode.persisted_count",
                f"the data file holds {persisted} rows for {record['length']} accepted",
                phase="shard_close", path=data, observed=persisted, expected=record["length"], unit="rows",
            )  # fmt: skip
    if layout is not None:
        layout.finish()


#: Most structural findings reported for one shard, so a corrupt file does not flood the handler.
MAX_STRUCTURE_FINDINGS = 20
_DICTIONARIES = (
    ("tasks", "task_index"),
    ("environments", "environment_index"),
    ("scenes", "scene_index"),
)


class _Layout:
    """Structure of the serialized data table, checked against the serialized episode table and dictionaries.

    Nothing comes from the writer's in-memory records, so an error shared by the writer's state and its files
    cannot satisfy both sides. ``update`` receives the batches the numeric readback already reads, so the data
    file is scanned once; ``finish`` compares the episode table with what the batches held."""

    def __init__(self, shard, root: Path, data: str, eps: dict, allowed: dict, intervals: dict) -> None:
        self.shard, self.root, self.data = shard, root, data
        self.eps, self.allowed, self.intervals = eps, allowed, intervals
        self.episodes = len(eps["episode_index"])
        self.row = 0
        self.previous = -1
        self.first = [None] * self.episodes
        self.last = [None] * self.episodes
        self.count = [0] * self.episodes
        self.bad_dictionary: set[str] = set()
        self.reported = 0
        self.damaged: list[tuple[Any, ...]] = []
        self.annotated: set[int] = set()

    @classmethod
    def open(cls, shard, root: Path, data: str) -> _Layout | None:
        """The layout of a shard, or None (after reporting ``audit.read_failed``) when a table is unreadable."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        rel = schema.EPISODES_PATH.format(chunk_index=0, file_index=0)
        try:
            eps = pq.read_table(root / rel).to_pydict()
            allowed = {}
            for name, column in _DICTIONARIES:
                rel = f"{schema.DICTIONARY_DIR}/{name}.parquet"
                table = pq.read_table(root / rel, columns=[column])
                allowed[column] = np.array([i for i in table.column(column).to_pylist() if i is not None] + [-1])
            rel = f"{schema.DICTIONARY_DIR}/subtasks.parquet"
            stored = pq.read_table(
                root / rel, columns=["episode_index", "timestamp_start", "timestamp_end", "subtask_index"]
            ).to_pydict()
        except (OSError, pa.ArrowException, KeyError) as error:
            _read_failed(shard, None, rel, "shard_close", error)
            return None
        grouped: dict[int, list[tuple[float, float, int]]] = {}
        damaged: list[tuple[Any, ...]] = []
        known = set(eps["episode_index"])
        for row in zip(*stored.values(), strict=True):
            owner, start, end, label = row
            if None in row or not (
                owner in known
                and all(isinstance(t, (int, float)) and not isinstance(t, bool) for t in (start, end))
                and math.isfinite(start)
                and math.isfinite(end)
                and start < end
            ):
                damaged.append(row)
            else:
                grouped.setdefault(owner, []).append((start, end, label))
        intervals = {
            owner: tuple(np.array(column) for column in zip(*sorted(rows), strict=True))
            for owner, rows in grouped.items()
        }
        layout = cls(shard, root, data, eps, allowed, intervals)
        layout.damaged = damaged
        layout.annotated = {r[0] for r in damaged if r[0] is not None} | set(intervals)
        return layout

    def _block(self, code: str, owner: int | None, message: str, **where: Any) -> None:
        if self.reported < MAX_STRUCTURE_FINDINGS:
            self.reported += 1
            episode = (
                self.shard.episodes[owner] if owner is not None and 0 <= owner < len(self.shard.episodes) else None
            )
            _block(self.shard, episode, code, message, phase="shard_close", **where)

    def update(self, batch, owners: np.ndarray, frames: np.ndarray) -> None:
        n = batch.num_rows
        col = {
            name: _ints(batch, name)
            for name in ("index", "task_index", "subtask_index", "environment_index", "scene_index")
        }
        col["timestamp"] = batch.column("timestamp").to_numpy(zero_copy_only=False)
        wrong = np.flatnonzero(col["index"] != np.arange(self.row, self.row + n))
        if len(wrong):
            at = int(wrong[0])
            self._block(
                "audit.index_mismatch", None,
                f"row {self.row + at} of the data file has global index {int(col['index'][at])}",
                path=self.data, field="index", observed=int(col["index"][at]),
                expected=self.row + at, unit="index",
            )  # fmt: skip
        if n:
            steps = np.diff(np.concatenate(([self.previous], owners)))
            if (steps < 0).any():
                at = int(np.flatnonzero(steps < 0)[0])
                self._block(
                    "audit.index_mismatch", int(owners[at]),
                    f"row {self.row + at} returns to episode {int(owners[at])} after a later one",
                    path=self.data, field="episode_index", observed=int(owners[at]),
                    expected=int(owners[at - 1]) if at else self.previous,
                    unit="index",
                )  # fmt: skip
            self.previous = int(owners[-1])
        known = (owners >= 0) & (owners < self.episodes)
        if not known.all():
            at = int(np.argmin(known))
            self._block(
                "audit.reference_mismatch", None,
                f"row {self.row + at} names episode {int(owners[at])}, which the episode table lacks",
                path=self.data, field="episode_index", observed=int(owners[at]),
                expected=f"0..{self.episodes - 1}",
            )  # fmt: skip
        for name, allowed in self.allowed.items():
            outside = ~np.isin(col[name], allowed)
            if outside.any() and name not in self.bad_dictionary:
                at = int(np.argmax(outside))
                self.bad_dictionary.add(name)
                self._block(
                    "audit.reference_mismatch", int(owners[at]),
                    f"row {self.row + at} has {name} {int(col[name][at])}, which no dictionary entry defines",
                    path=self.data, field=name, observed=int(col[name][at]), expected="a dictionary index",
                )  # fmt: skip
        for owner, rows in _owner_runs(owners, np.flatnonzero(known)):
            self._episode(owner, rows, col, frames)
        self.row += n

    def _episode(self, owner: int, at: np.ndarray, col: dict, frames: np.ndarray) -> None:
        expected = self.count[owner] + np.arange(len(at))
        wrong = np.flatnonzero(frames[at] != expected)
        if len(wrong):
            w = int(wrong[0])
            self._block(
                "audit.index_mismatch", owner,
                f"episode {owner} row {int(expected[w])} stores frame_index {int(frames[at][w])}",
                path=self.data, field="frame_index", frame_index=int(expected[w]),
                observed=int(frames[at][w]), expected=int(expected[w]), unit="index",
            )  # fmt: skip
        if self.first[owner] is None:
            self.first[owner] = int(col["index"][at[0]])
        self.last[owner] = int(col["index"][at[-1]])
        self.count[owner] += len(at)
        # The stored annotation of every row: the occurrence whose [start, end) holds the stored timestamp, or
        # the sentinel for an episode with no occurrences.
        want = np.full(len(at), schema.NO_SUBTASK)
        outside = np.zeros(len(at), dtype=bool)
        if owner in self.intervals:
            starts, ends, labels = self.intervals[owner]
            stamp = col["timestamp"][at].astype(np.float64)
            which = np.searchsorted(starts, stamp, side="right") - 1
            inside = (which >= 0) & (stamp < ends[np.maximum(which, 0)])
            want = labels[np.maximum(which, 0)]
            outside = ~inside
        wrong = np.flatnonzero(outside | (col["subtask_index"][at] != want))
        if len(wrong):
            w = int(wrong[0])
            self._block(
                "audit.reference_mismatch", owner,
                f"episode {owner} frame {int(frames[at][w])} stores subtask_index "
                f"{int(col['subtask_index'][at][w])}, "
                + (
                    "but no occurrence holds its timestamp"
                    if outside[w]
                    else f"but the subtask table assigns {int(want[w])}"
                ),
                path=self.data, field="subtask_index", frame_index=int(frames[at][w]),
                observed=int(col["subtask_index"][at][w]),
                expected="an occurrence holding the timestamp" if outside[w] else int(want[w]),
            )  # fmt: skip

    def finish(self) -> None:
        """Compare each episode table row with the rows the data file held and the files it names."""
        eps, rel = self.eps, schema.EPISODES_PATH.format(chunk_index=0, file_index=0)
        views = [k.split("/")[1] for k in eps if k.startswith("videos/") and k.endswith("/file_index")]
        end = 0  # one past the last data row of the episodes seen so far
        for i in range(self.episodes):
            expected = {
                "episode_index": i,
                "data/chunk_index": 0,
                "data/file_index": 0,
                "meta/episodes/chunk_index": 0,
                "meta/episodes/file_index": 0,
                "length": self.count[i],
            }
            if self.first[i] is not None:
                expected.update(dataset_from_index=self.first[i], dataset_to_index=self.last[i] + 1)
                end = self.last[i] + 1
            else:  # a zero-row episode holds an empty range where the previous one ended
                expected.update(dataset_from_index=end, dataset_to_index=end)
            for view in views:
                expected[f"videos/{view}/chunk_index"] = 0
                expected[f"videos/{view}/file_index"] = i  # one file per episode and view
            expected["annotation_tier"] = "T1_T2" if i in self.annotated else "T1"
            problems = [(name, eps[name][i], want) for name, want in expected.items() if eps[name][i] != want]
            for view in views:
                chunk, file = eps[f"videos/{view}/chunk_index"][i], eps[f"videos/{view}/file_index"][i]
                lo, hi = eps[f"videos/{view}/from_timestamp"][i], eps[f"videos/{view}/to_timestamp"][i]
                if _is_int(chunk) and _is_int(file):  # a null or wrong key was reported above
                    path = self.root / schema.VIDEO_PATH.format(video_key=view, chunk_index=chunk, file_index=file)
                    if not path.is_file():
                        problems.append((f"videos/{view}", path.name, "an existing file"))
                if not (lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                    problems.append((f"videos/{view}/to_timestamp", [lo, hi], "finite, from < to"))
            for name, observed, want in problems:
                self._block(
                    "audit.reference_mismatch", i, f"episode table row {i}: {name} is {observed}, expected {want}",
                    path=rel, field=name, observed=observed, expected=want,
                )  # fmt: skip
        sub_rel = f"{schema.DICTIONARY_DIR}/subtasks.parquet"
        for owner, start, end, label in self.damaged:
            self._block(
                "audit.reference_mismatch", owner if isinstance(owner, int) else None,
                f"a subtask row (episode {owner}, {start} to {end}, subtask {label}) has a null or unusable value "
                "or names an episode the episode table lacks",
                path=sub_rel, field="subtasks", observed=[owner, start, end, label],
                expected="finite start < end, with an episode of the episode table and a subtask index",
            )  # fmt: skip
