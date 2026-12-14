# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Episode-close and shard-close rules: capture coverage, alignment and duration, and audit readback."""

from __future__ import annotations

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


def _block(shard: ShardWriter, episode: EpisodeWriter | None, code: str, message: str, **where: Any) -> None:
    shard.emit(
        code, message, phase=where.pop("phase", "episode_close"), effect="publication_blocked",
        episode=episode, **where,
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


def _declared(owners: np.ndarray, name: str, episode_of) -> np.ndarray:
    """Per row: whether the owning episode declared ``name`` unavailable."""
    out = np.zeros(owners.shape, dtype=bool)
    for owner in np.unique(owners):
        episode = episode_of(int(owner))
        if episode is not None and name in episode.unavailable:
            out[owners == owner] = True
    return out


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


def _scan(shard, pq_file, rel, phase, episode_of, counts, owner_default=0) -> None:
    """Numeric readback of one Parquet file in bounded batches.

    Finite values everywhere, and a zero-confidence hand holds only its zero sentinel. The first problem per
    episode and field is reported. ``counts`` accumulates rows per episode index when given.
    """
    import pyarrow as pa

    reported = shard.validator.numeric_reported
    for batch in pq_file.iter_batches(batch_size=BATCH_ROWS):
        names = batch.schema.names
        frames = batch.column("frame_index").to_numpy(zero_copy_only=False)
        if "episode_index" in names:
            owners = batch.column("episode_index").to_numpy(zero_copy_only=False)
        else:  # the staged rows file of one episode carries no episode column
            owners = np.full(batch.num_rows, owner_default, dtype=np.int64)
        if counts is not None:
            counts += np.bincount(owners, minlength=len(counts))[: len(counts)]
        problems: list[tuple[str, np.ndarray, str]] = []
        for name in names:
            column = batch.column(name)
            if name.startswith(("camera_intrinsics/", "camera_extrinsics/")):
                continue  # NaN when a calibration is unavailable, by convention
            kind = column.type.value_type if pa.types.is_fixed_size_list(column.type) else column.type
            if name in schema.OMITTABLE_FIELDS and pa.types.is_integer(kind):
                null = column.is_null().to_numpy(zero_copy_only=False)
                declared = _declared(owners, name, episode_of)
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
                declared = _declared(owners, name, episode_of)
                problems.append((name, null & ~declared, "missing required"))
                problems.append((name, ~null & declared, "nonnull unavailable"))
            problems.append((name, bad, "nonfinite"))
        for conf, pos, rot in _HANDS:
            if conf in names and pos in names and rot in names:
                dead = batch.column(conf).fill_null(1.0).to_numpy(zero_copy_only=False) == 0
                for name in (pos, rot):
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
                phase=phase, frame_index=int(frames[row]), field=name, path=rel,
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
    for rel, expected in ((data, sink.data_schema), (episodes, sink.episodes_schema)):
        try:
            found = pq.read_schema(root / rel)
        except (OSError, pa.ArrowException) as error:
            _read_failed(shard, None, rel, "shard_close", error)
            return
        have = {f.name: f.type for f in found}
        for field in expected:
            if field.name not in have:
                _block(shard, None, "shard.schema", f"{rel} lacks {field.name}", phase="shard_close",
                       path=rel, field=field.name, observed="absent", expected=str(field.type))  # fmt: skip
            elif have[field.name] != field.type:
                _block(
                    shard, None, "shard.schema", f"{rel}: {field.name} is {have[field.name]}",
                    phase="shard_close", path=rel, field=field.name,
                    observed=str(have[field.name]), expected=str(field.type),
                )  # fmt: skip
    counts = np.zeros(len(sink.records), dtype=np.int64)
    by_index = shard.episodes
    try:
        _scan(
            shard,
            pq.ParquetFile(root / data),
            data,
            "shard_close",
            lambda i: by_index[i] if 0 <= i < len(by_index) else None,
            counts,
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
    _structure(shard, root, data)


#: Most structural findings reported for one shard, so a corrupt file does not flood the handler.
MAX_STRUCTURE_FINDINGS = 20
_INDEX_COLUMNS = (
    "index",
    "episode_index",
    "frame_index",
    "task_index",
    "subtask_index",
    "environment_index",
    "scene_index",
)


def _structure(shard, root: Path, data: str) -> None:
    """Check the serialized data table against the serialized episode table and dictionaries.

    Nothing is read from the writer's in-memory records, so an error shared by the writer's own state and its
    files cannot satisfy both sides. Row positions, episode order, per-episode local indices and bounds, the
    episode table's references and every dictionary index are compared; each finding names its location."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    reported = 0

    def block(code: str, episode, message: str, **where: Any) -> None:
        nonlocal reported
        if reported < MAX_STRUCTURE_FINDINGS:
            reported += 1
            _block(shard, episode, code, message, phase="shard_close", **where)

    def owner_of(index: int):
        return shard.episodes[index] if 0 <= index < len(shard.episodes) else None

    eps_rel = schema.EPISODES_PATH.format(chunk_index=0, file_index=0)
    try:
        eps = pq.read_table(root / eps_rel).to_pydict()
        known = {}
        for name, column in (("tasks", "task"), ("environments", "environment"), ("scenes", "scene")):
            table = pq.read_table(root / schema.DICTIONARY_DIR / f"{name}.parquet")
            known[f"{column}_index"] = set(table.column(f"{column}_index").to_pylist())
        sub = pq.read_table(root / schema.DICTIONARY_DIR / "subtasks.parquet")
        known["subtask_index"] = set(sub.column("subtask_index").to_pylist())
        file = pq.ParquetFile(root / data)
    except (OSError, pa.ArrowException, KeyError) as error:
        _read_failed(shard, None, eps_rel, "shard_close", error)
        return
    episodes = len(eps["episode_index"])
    first = [None] * episodes
    last = [None] * episodes
    count = [0] * episodes
    row = 0
    previous_owner = -1
    bad_dictionary: set[str] = set()
    for batch in file.iter_batches(batch_size=BATCH_ROWS, columns=list(_INDEX_COLUMNS)):
        cols = {name: batch.column(name).to_numpy(zero_copy_only=False) for name in _INDEX_COLUMNS}
        n = batch.num_rows
        bad = np.flatnonzero(cols["index"] != np.arange(row, row + n))
        if len(bad):
            at = int(bad[0])
            block(
                "audit.index_mismatch", None,
                f"row {row + at} of the data file has global index {int(cols['index'][at])}",
                path=data, field="index", observed=int(cols["index"][at]), expected=row + at, unit="index",
            )  # fmt: skip
        owners = cols["episode_index"]
        steps = np.diff(np.concatenate(([previous_owner], owners)))
        if (steps < 0).any():
            at = int(np.flatnonzero(steps < 0)[0])
            block(
                "audit.index_mismatch", owner_of(int(owners[at])),
                f"row {row + at} returns to episode {int(owners[at])} after a later one",
                path=data, field="episode_index", observed=int(owners[at]), expected=previous_owner, unit="index",
            )  # fmt: skip
        previous_owner = int(owners[-1]) if n else previous_owner
        for owner in np.unique(owners):
            owner = int(owner)
            mask = owners == owner
            if not 0 <= owner < episodes:
                block(
                    "audit.reference_mismatch", None,
                    f"the data file names episode {owner}, which the episode table lacks",
                    path=data, field="episode_index", observed=owner, expected=f"0..{episodes - 1}",
                )  # fmt: skip
                continue
            positions = np.flatnonzero(mask)
            expected = count[owner] + np.arange(len(positions))
            wrong = np.flatnonzero(cols["frame_index"][positions] != expected)
            if len(wrong):
                at = int(wrong[0])
                block(
                    "audit.index_mismatch", owner_of(owner),
                    f"episode {owner} row {int(expected[at])} stores frame_index "
                    f"{int(cols['frame_index'][positions][at])}",
                    path=data, field="frame_index", frame_index=int(expected[at]),
                    observed=int(cols["frame_index"][positions][at]), expected=int(expected[at]), unit="index",
                )  # fmt: skip
            if first[owner] is None:
                first[owner] = int(cols["index"][positions[0]])
            last[owner] = int(cols["index"][positions[-1]])
            count[owner] += len(positions)
        for name, allowed in known.items():
            if name in bad_dictionary:
                continue
            outside = ~np.isin(cols[name], list(allowed | {schema.NO_SUBTASK}))
            if outside.any():
                at = int(np.argmax(outside))
                bad_dictionary.add(name)
                block(
                    "audit.reference_mismatch", owner_of(int(owners[at])),
                    f"row {row + at} has {name} {int(cols[name][at])}, which no dictionary entry defines",
                    path=data, field=name, observed=int(cols[name][at]), expected="a dictionary index",
                )  # fmt: skip
        row += n
    for i in range(episodes):
        problems = []
        if eps["episode_index"][i] != i:
            problems.append(("episode_index", eps["episode_index"][i], i))
        if first[i] is None:
            problems.append(("length", eps["length"][i], 0))
        else:
            for name, found in (
                ("dataset_from_index", first[i]), ("dataset_to_index", last[i] + 1), ("length", count[i])
            ):  # fmt: skip
                if eps[name][i] != found:
                    problems.append((name, eps[name][i], found))
        if (eps["data/chunk_index"][i], eps["data/file_index"][i]) != (0, 0):
            problems.append(("data/file_index", eps["data/file_index"][i], 0))
        for video_id in shard.config.views:
            rel = schema.VIDEO_PATH.format(
                video_key=video_id,
                chunk_index=eps[f"videos/{video_id}/chunk_index"][i],
                file_index=eps[f"videos/{video_id}/file_index"][i],
            )
            if not (root / rel).is_file():
                problems.append((f"videos/{video_id}", rel, "an existing file"))
            elif eps[f"videos/{video_id}/from_timestamp"][i] > eps[f"videos/{video_id}/to_timestamp"][i]:
                problems.append(
                    (
                        f"videos/{video_id}/to_timestamp",
                        eps[f"videos/{video_id}/to_timestamp"][i],
                        "at least from_timestamp",
                    )
                )
        for name, observed, expected in problems:
            block(
                "audit.reference_mismatch", owner_of(i),
                f"episode table row {i}: {name} is {observed}, expected {expected}",
                path=eps_rel, field=name, observed=observed, expected=expected,
            )  # fmt: skip
