# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``inspect`` and ``convert``: native takes in, one Human-1M delivery out. Quality is not judged here."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import camera_timing as timing
from . import extension, hands, rows, sources, video
from . import metadata as meta
from .native import discover, sha256_file
from .prepare import Prepared, prepare_take
from .reports import Report, TakeReport

DELIVERY_FILE = "delivery.json"
#: Header of the converter's delivery record. A live recorder's take ledger is a different file with its own kind.
RECORD_KIND = "converter_delivery"
RECORD_VERSION = 1
MAX_SHARD_HOURS = 50.0
_RETRY_S = 0.002
_FINDING_WAIT_S = 2.0
_IMAGE_BATCH = 16


def inspect(
    source: str | Path | Sequence[str | Path], *, metadata: str | Path | Mapping[str, Any] | None = None
) -> Report:
    """Inventory finalized takes: streams, counts, missing evidence and possible backfills. Writes nothing."""
    delivery = meta.load(metadata)
    report = Report("inspect", policy=delivery.policy())
    labels = hands.load_for(delivery, report)
    for path in discover(source):
        take_report, _ = prepare_take(path, delivery, labels)
        report.takes.append(take_report)
    if not report.takes:
        report.add("source.empty", "no finalized takes were found")
    return report


def _group(prepared: Sequence[Prepared], limit: int | None) -> list[list[Prepared]]:
    """Consecutive takes with one geometry and declaration, split by the episode and hour limits."""
    shards: list[list[Prepared]] = []
    frames = 0  # running total of the open shard
    for item in prepared:
        if shards:
            current = shards[-1]
            hours = frames / current[0].plan.fps / 3600
            fits = hours + item.plan.frames / item.plan.fps / 3600 <= MAX_SHARD_HOURS
            if current[0].geometry == item.geometry and fits and (limit is None or len(current) < limit):
                current.append(item)
                frames += item.plan.frames
                continue
        shards.append([item])
        frames = item.plan.frames
    return shards


class _Refused(RuntimeError):
    """The writer declined a call that consumed nothing; the take is blocked."""


class _Collector:
    def __init__(self) -> None:
        self.findings: list[Any] = []
        self._lock = threading.Lock()

    def __call__(self, finding: Any) -> None:
        with self._lock:
            self.findings.append(finding)

    def snapshot(self) -> list[Any]:
        with self._lock:
            return list(self.findings)

    def rejections(self, wait_s: float = _FINDING_WAIT_S) -> str:
        """The refusal findings, waiting up to ``wait_s`` for the asynchronous delivery of the first."""
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            found = [f for f in self.snapshot() if f.effect == "input_rejected"]
            if found:
                return "; ".join(f"{f.code}: {f.message}" for f in found)
            time.sleep(0.01)
        return "no finding was delivered"


def convert(
    source: str | Path | Sequence[str | Path],
    output: str | Path,
    *,
    metadata: str | Path | Mapping[str, Any],
    camera_timing: bool = False,
    data_sources: Mapping[str, Any] | None = None,
) -> Report:
    """Run inspection, alignment and writing, then publish the takes that were written.

    With ``camera_timing`` each shard also carries the optional camera timing summary of its takes.

    Each take is written on its own merits: a take that cannot be written is reported with its findings and left
    out, and the delivery holds every take that was written. Nothing is published when none was.

    ``data_sources`` (``{"hands": ...}``, see :mod:`.sources`) is declared on every shard written; every take of
    one conversion shares it, so it never splits a group. Nothing is inferred when it is omitted."""
    if metadata is None:
        raise ValueError("convert needs delivery metadata")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"output {output} already exists")
    if not output.parent.is_dir():
        raise FileNotFoundError(f"the parent of {output} is not a directory")
    video.tool("ffmpeg"), video.tool("ffprobe")
    if data_sources is not None:
        sources.check(data_sources)
    delivery = meta.load(metadata)
    if delivery.missing_view == "omit":
        video.require_timed()
    report = Report("convert", output=str(output), policy=delivery.policy())
    labels = hands.load_for(delivery, report)
    prepared: list[Prepared] = []
    for path in discover(source):
        take_report, item = prepare_take(path, delivery, labels)
        report.takes.append(take_report)
        if item is not None:
            prepared.append(item)
    if not report.takes:
        report.add("source.empty", "no finalized takes were found")
    _warn_on_shared_ids(report, prepared)
    seen: dict[str, Prepared] = {}
    for item in prepared:
        if item.episode_id in seen:
            for each in (item, seen[item.episode_id]):
                each.report.add("episode_id.duplicate", f"episode ID {item.episode_id} occurs in more than one take")
        seen.setdefault(item.episode_id, item)
    ready = [item for item in prepared if item.report.ok]
    if any(f.blocking for f in report.findings) or not ready:
        return report
    staging = output.parent / f".{output.name}.partial"
    if staging.exists():
        raise FileExistsError(f"staging directory {staging} exists; remove it to start over")
    staging.mkdir()
    published = False
    try:
        written: list[tuple[Path, list[Prepared]]] = []
        for group in _group(ready, delivery.max_episodes_per_shard):
            _publish_group(group, staging, written, delivery, report, camera_timing, data_sources)
        if not written:
            return report
        _write_delivery_record(staging, report, delivery, written)
        os.rename(staging, output)
        published = True
        report.shards = [str(output / d.name) for d, _ in written]
        return report
    finally:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)


def _publish_group(
    group: list[Prepared],
    staging: Path,
    written: list[tuple[Path, list[Prepared]]],
    delivery: meta.Delivery,
    report: Report,
    with_timing: bool = False,
    data_sources: Mapping[str, Any] | None = None,
) -> None:
    """Write ``group`` as one shard. A shard that failed to write is discarded and, if it held several takes, each
    is retried alone so one take's failure never costs another its delivery; a failed single take keeps its
    findings and publishes nothing. Warnings never cause a retry."""
    shard_dir = staging / f"shard-{len(written):04d}"
    marks = [len(item.report.findings) for item in group]
    scratch = Report("convert")
    try:
        _write_shard(group, shard_dir, delivery, scratch, data_sources)
        if scratch.ok and all(item.report.ok for item in group):
            extension.write(shard_dir, group)
            if with_timing:
                timing.write(shard_dir, group)
    except Exception as error:  # noqa: BLE001 - one take's failure must not stop the others
        scratch.add("convert.failed", f"{type(error).__name__}: {error}")
    if scratch.ok and all(item.report.ok for item in group):
        report.findings.extend(scratch.findings)
        written.append((shard_dir, group))
        return
    shutil.rmtree(shard_dir, ignore_errors=True)
    shutil.rmtree(f"{shard_dir}.partial", ignore_errors=True)
    if len(group) > 1:
        for item, mark in zip(group, marks, strict=True):
            del item.report.findings[mark:]
        for item in group:
            _publish_group([item], staging, written, delivery, report, with_timing, data_sources)
        return
    group[0].report.findings.extend(scratch.findings)


def _warn_on_shared_ids(report: Report, prepared: list[Prepared]) -> None:
    """Warn when discovered takes resolve to one episode ID. Prepared pairs are already blocked as
    ``episode_id.duplicate``; this covers pairs with a take that failed preparation."""
    ready = {id(item.report) for item in prepared}
    first: dict[str, TakeReport] = {}
    for take in report.takes:
        if not take.episode_id:
            continue
        other = first.setdefault(take.episode_id, take)
        if other is not take and not (id(take) in ready and id(other) in ready):
            report.add(
                "episode_id.collision",
                f"takes {other.source} and {take.source} share episode ID {take.episode_id}",
                "warning",
            )


def _write_delivery_record(staging: Path, report: Report, delivery: meta.Delivery, written: list) -> None:
    episodes = {}
    for shard_dir, group in written:
        for index, item in enumerate(group):
            episodes[item.episode_id] = item.report.output = {
                "source": str(item.take.path),
                "shard": shard_dir.name,
                "index": index,
            }
    report.shards = [d.name for d, _ in written]
    record = report.to_dict()
    metadata = json.loads(json.dumps(delivery.raw, default=str))
    inputs: dict[str, str] = {}
    evidence = hands.label_path(delivery)
    if evidence is not None:
        metadata.setdefault("hands", {})["evidence"] = str(evidence)
        inputs[str(evidence)] = sha256_file(evidence)
    record.update(
        record_kind=RECORD_KIND,
        schema_version=RECORD_VERSION,
        delivery_metadata=metadata,
        episodes=episodes,
        external_inputs=inputs,
    )
    path = staging / DELIVERY_FILE
    path.write_text(json.dumps(record, indent=2, sort_keys=True, default=str))
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def _write_shard(
    group: Sequence[Prepared],
    shard_dir: Path,
    delivery: meta.Delivery,
    report: Report,
    data_sources: Mapping[str, Any] | None = None,
) -> None:
    """Write ``group`` through the public writer; on any refusal discard the shard and block the take."""
    from data_quality_toolkit.human1m import schema
    from data_quality_toolkit.human1m.writer import begin_shard

    collector = _Collector()
    first = group[0]
    columns = {n: {"type": t, "description": n} for p in group for n, t in p.subtask_columns.items()}
    features = {n: f for p in group for n, f in p.features.items()}
    config = {
        "layout": "collection",
        "fps": first.plan.fps,
        "views": [first.views[c] for c in first.cameras],
        "subtask_columns": columns,
        "calibration_features": features,
        schema.MOCK_DATA_KEY: any(p.take.mock for p in group),
    }
    shard = begin_shard(shard_dir, config, validation_policy="warn", on_validation=collector)
    if shard is None:
        raise RuntimeError(f"the writer refused to open {shard_dir}: {collector.rejections()}")
    encoders: dict[str, video.Encoder] = {}
    current: Prepared | None = None
    try:
        for item in group:
            current = item
            _write_take(shard, item, delivery, encoders)
        ok = shard.end_shard(data_sources=data_sources)
        _attribute(collector.snapshot(), group, report)
        if not ok:
            report.add("writer.not_published", "the writer did not publish the shard")
    except _Refused as error:
        assert current is not None
        current.report.add("writer.refused", str(error), reasons=collector.rejections())
        _cleanup(shard, encoders, shard_dir, report)
    except rows.MissingEvidence as error:
        assert current is not None
        current.report.add("evidence.missing", str(error), evidence=error.what)
        _cleanup(shard, encoders, shard_dir, report)
    except BaseException:
        _cleanup(shard, encoders, shard_dir, report)
        raise


def _gaps(plan: Any) -> Any:
    """The writer's declaration that a video's presentation times keep the omitted exposures' gaps, or ``None``."""
    from data_quality_toolkit.human1m.types import VideoTiming

    return VideoTiming("capture", omitted_frames=plan.omitted) if plan.omitted else None


def _attribute(findings: Sequence[Any], group: Sequence[Prepared], report: Report) -> None:
    for finding in findings:
        severity = (
            "error"
            if finding.effect in ("input_rejected", "publication_blocked")
            else finding.severity
            if finding.severity in ("info", "warning")
            else "warning"
        )
        index = getattr(finding, "episode_index", None)
        target = group[index].report if isinstance(index, int) and 0 <= index < len(group) else report
        rule_version = getattr(finding, "rule_version", None)
        detail = {} if rule_version is None else {"rule_version": rule_version}
        target.add("writer." + finding.code, finding.message, severity, **detail)


def _cleanup(shard: Any, encoders: dict[str, video.Encoder], shard_dir: Path, report: Report) -> None:
    for encoder in encoders.values():
        encoder.abandon()
    encoders.clear()
    if not shard.discard():
        location = f"{shard_dir}.partial"
        report.add("cleanup.failed", f"the shard staging could not be removed: {location}", location=location)


def _write_take(shard: Any, item: Prepared, delivery: meta.Delivery, encoders: dict[str, video.Encoder]) -> None:
    plan, take = item.plan, item.take
    calibration = {"views": item.calibration, "extrinsics": item.extrinsics}
    episode = shard.begin_episode(item.metadata, calibration, unavailable_fields=item.unavailable)
    if episode is None:
        raise _Refused("the writer refused the episode")
    readers: dict[str, video.Selection] = {}
    try:
        ticks = video.timed_ticks(plan.times) if delivery.missing_view == "omit" else None
        for camera in item.cameras:
            path = Path(episode.reserve_video_path(item.views[camera]))
            width, height = item.frame_sizes[camera]
            encoders[camera] = (
                video.TimedEncoder(path, width, height, plan.fps, plan.times, ticks)
                if delivery.missing_view == "omit"
                else video.Encoder(path, width, height, plan.fps)
            )
            readers[camera] = video.Selection(take.video_path(camera), plan.index[camera])
        stats: dict[str, int] = {}
        for start, fields in rows.iter_fields(take, delivery, plan, item.inputs, batch=_IMAGE_BATCH, stats=stats):
            count = min(_IMAGE_BATCH, plan.frames - start)
            images = {camera: readers[camera].take(count) for camera in item.cameras}  # one decoded image at a time
            for n in range(count):
                _write_row(episode, start + n, float(plan.times[start + n]), {k: v[n] for k, v in fields.items()})
                for camera in item.cameras:
                    encoders[camera].write(next(images[camera]))
    finally:
        for reader in readers.values():
            reader.close()
    for key, count in stats.items():
        item.report.add(
            "hand.tracking_failed",
            f"{key}: {count} rows delivered with zero confidence",
            "warning",
            rows=count,
            side=key,
        )
    item.report.streams["row_stats"] = stats
    for occurrence in item.occurrences:
        if not episode.write_subtask(
            occurrence.label,
            start=occurrence.start,
            end=occurrence.end,
            source_id=occurrence.source_id,
            attributes=occurrence.attributes or None,
        ):
            raise _Refused(f"the writer refused the subtask {occurrence.label!r}")
    for camera in item.cameras:
        if not encoders[camera].release():
            raise _Refused(f"the encoder of {camera} did not finish: {encoders[camera].error or 'no output'}")
        if not episode.submit_video_file(item.views[camera], encoders[camera].frames, timing=_gaps(plan)):
            raise _Refused(f"the writer refused the video of {camera}")
    encoders.clear()
    if not episode.end_episode():
        raise _Refused("the writer refused to close the episode")


def _write_row(episode: Any, index: int, timestamp: float, values: Mapping[str, Any]) -> None:
    while True:
        try:
            frame = episode.begin_frame(index, timestamp)
            break
        except BlockingIOError:
            time.sleep(_RETRY_S)
    if frame is None:
        raise _Refused(f"the writer refused row {index}")
    for name, value in values.items():
        if not frame.write(name, value):
            frame.discard()
            raise _Refused(f"the writer refused {name} of row {index}")
    if not frame.end():
        frame.discard()
        raise _Refused(f"the writer refused to end row {index}")
