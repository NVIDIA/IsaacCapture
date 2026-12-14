# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``inspect``, ``convert`` and ``validate``: native takes in, one verified Human-1M delivery out."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import metadata as meta
from . import rows, video
from .native import Take, discover, fingerprint
from .reports import Report, TakeReport

DELIVERY_FILE = "delivery.json"
MAX_SHARD_HOURS = 50.0
_RETRY_S = 0.002


@dataclass
class Prepared:
    """A take that passed inventory, evidence and alignment, ready for writing."""

    take: Take
    report: TakeReport
    episode_id: str
    reference: str
    views: dict[str, str]
    plan: rows.Plan
    head_T_camera: np.ndarray
    controller_T_glove: dict[str, np.ndarray]
    joint_basis: np.ndarray
    metadata: dict[str, Any]
    calibration: dict[str, Any]
    frame_sizes: dict[str, tuple[int, int]]
    geometry: tuple[Any, ...] = field(default=())

    @property
    def video_ids(self) -> list[str]:
        return [self.views[c] for c in self.take.cameras]


def _evaluate(path: Path, delivery: meta.Delivery, *, fields: bool) -> tuple[TakeReport, Prepared | None]:
    """Inventory, evidence and alignment of one take; with ``fields`` also a full pass over the row math."""
    report = TakeReport(source=str(path))
    try:
        take = Take(path)
    except Exception as error:  # noqa: BLE001 - an unreadable take is reported, not raised
        report.add("source.unreadable", f"{type(error).__name__}: {error}")
        return report, None
    episode_id, recorded = take.episode_id()
    report.episode_id = episode_id
    report.streams = {
        "cameras": {c: take.rows(c) for c in take.cameras},
        "tracking": {n: take.rows(n) for n in take.numeric},
    }
    report.source_hashes, tree = fingerprint(path)
    report.source_hashes["tree"] = tree
    if not recorded:
        report.add("episode_id.derived", "no recorded episode ID; a stable one was derived", "warning")
    if take.aligned:
        report.add("source.aligned", "an aligned copy is not a raw take; convert the raw recording")
    if take.quarantined:
        report.add("source.quarantined", "the take was marked bad or quarantined by capture checks")
    if not take.cameras:
        report.add("source.no_video", "the take has no camera with an MP4")
    for name in (delivery.pico, delivery.glove):
        if name not in take.numeric:
            report.add("source.missing", f"the take has no {name} stream", source=name)
    reference, views, problems = meta.resolve_views(delivery, take)
    for problem in problems:
        report.add("evidence.missing", problem)
    sizes: dict[str, tuple[int, int]] = {}
    for camera in take.cameras:
        width, height, count = video.size_and_count(take.video_path(camera))
        sizes[camera] = (width, height)
        if width <= 0 or height <= 0:
            report.add("source.video", f"{camera}.mp4 cannot be read", camera=camera)
        elif count and count != take.rows(camera):
            report.add(
                "source.frame_count",
                f"{camera}.mp4 has {count} frames but {take.rows(camera)} recorded rows",
                camera=camera,
            )
    head, head_source = meta.head_T_camera(delivery, take)
    glove = meta.controller_T_glove(delivery)
    basis = meta.joint_basis(delivery)
    for value, what in (
        (head, "head_camera_extrinsics"),
        (glove, "controller_to_glove_offsets"),
        (basis, "joint_basis"),
        (delivery.confidence_when_tracked, "hand_visibility_and_confidence"),
    ):
        if value is None:
            report.add("evidence.missing", f"required evidence is missing: {what}", evidence=what)
    calibration, unavailable = meta.calibration(delivery, take, views) if take.cameras else ({}, [])
    for video_id in unavailable:
        report.add("backfill.calibration", f"{video_id} calibration unavailable; delivered as null", "warning")
    metadata = {key: None for key in meta.REQUIRED_METADATA}
    metadata.update({"task": take.attrs.get("task_description")}, **delivery.episode_metadata)
    metadata["episode_id"] = episode_id
    for key in meta.REQUIRED_METADATA:
        if metadata.get(key) is None:
            report.add("backfill.metadata", f"{key} is not supplied; delivered as null", "warning", key=key)
    if not report.ok or reference is None:
        return report, None
    plan = rows.plan_take(take, delivery, reference)
    for code, message, detail in plan.problems:
        report.add(code, message, **detail)
    report.frames, report.omissions = plan.frames, plan.omissions
    report.streams["ledger"] = plan.ledger
    if not report.ok:
        return report, None
    prepared = Prepared(
        take, report, episode_id, reference, views, plan, head, glove, basis,  # type: ignore[arg-type]
        metadata, calibration, sizes,
    )  # fmt: skip
    prepared.geometry = (plan.fps, tuple(sorted((views[c], *sizes[c]) for c in take.cameras)))
    report.streams["head_camera_extrinsics"] = head_source
    if fields:
        try:
            for _ in rows.iter_fields(take, delivery, plan, head, glove, basis):  # type: ignore[arg-type]
                pass
        except rows.MissingEvidence as error:
            report.add("evidence.missing", str(error), evidence=error.what)
            return report, None
    return report, prepared


def inspect(
    source: str | Path | Sequence[str | Path], *, metadata: str | Path | Mapping[str, Any] | None = None
) -> Report:
    """Inventory finalized takes: streams, counts, missing evidence and possible backfills. Writes nothing."""
    delivery = meta.load(metadata)
    report = Report("inspect", policy=delivery.policy())
    for path in discover(source):
        take_report, _ = _evaluate(path, delivery, fields=False)
        report.takes.append(take_report)
    if not report.takes:
        report.add("source.empty", "no finalized takes were found")
    return report


def _group(prepared: Sequence[Prepared], limit: int | None) -> list[list[Prepared]]:
    """Consecutive takes with one geometry, split by the episode limit and the format's hour limit."""
    shards: list[list[Prepared]] = []
    for item in prepared:
        if shards:
            current = shards[-1]
            hours = sum(p.plan.frames for p in current) / current[0].plan.fps / 3600
            fits = hours + item.plan.frames / item.plan.fps / 3600 <= MAX_SHARD_HOURS
            if current[0].geometry == item.geometry and fits and (limit is None or len(current) < limit):
                current.append(item)
                continue
        shards.append([item])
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


def convert(
    source: str | Path | Sequence[str | Path], output: str | Path, *, metadata: str | Path | Mapping[str, Any]
) -> Report:
    """Run inspection, alignment, writing and verification, then publish a complete verified delivery."""
    from . import verify

    if metadata is None:
        raise ValueError("convert needs delivery metadata")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"output {output} already exists")
    if not output.parent.is_dir():
        raise FileNotFoundError(f"the parent of {output} is not a directory")
    video.tool("ffmpeg"), video.tool("ffprobe")
    delivery = meta.load(metadata)
    report = Report("convert", output=str(output), policy=delivery.policy())
    prepared: list[Prepared] = []
    for path in discover(source):
        take_report, item = _evaluate(path, delivery, fields=True)
        report.takes.append(take_report)
        if item is not None:
            prepared.append(item)
    if not report.takes:
        report.add("source.empty", "no finalized takes were found")
    if not report.ok:
        return report
    staging = output.parent / f".{output.name}.partial"
    if staging.exists():
        raise FileExistsError(f"staging directory {staging} exists; remove it to start over")
    staging.mkdir()
    published = False
    try:
        expected = []
        for number, group in enumerate(_group(prepared, delivery.max_episodes_per_shard)):
            shard_dir = staging / f"shard-{number:04d}"
            _write_shard(group, shard_dir, delivery, report)
            if not report.ok:
                return report
            expected.append((shard_dir, group))
        for shard_dir, group in expected:
            verify.verify_shard(shard_dir, group, delivery, report)
        if not report.ok:
            return report
        report.shards = [f"shard-{i:04d}" for i in range(len(expected))]
        _write_delivery_record(staging, report, delivery, expected)
        os.rename(staging, output)
        published = True
        report.shards = [str(output / s) for s in report.shards]
        return report
    finally:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)


def _write_delivery_record(staging: Path, report: Report, delivery: meta.Delivery, expected: list) -> None:
    episodes = {}
    for shard_dir, group in expected:
        for index, item in enumerate(group):
            episodes[item.episode_id] = {"source": str(item.take.path), "shard": shard_dir.name, "index": index}
    for take in report.takes:
        take.output = episodes.get(take.episode_id or "", {})
    record = report.to_dict()
    record.update(delivery_metadata=delivery.raw, episodes=episodes)
    path = staging / DELIVERY_FILE
    path.write_text(json.dumps(record, indent=2, sort_keys=True, default=str))
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def _write_shard(group: Sequence[Prepared], shard_dir: Path, delivery: meta.Delivery, report: Report) -> None:
    """Write ``group`` through the public writer; on any refusal discard the shard and block the take."""
    from data_quality_toolkit.human1m.writer import begin_shard

    collector = _Collector()
    fps = group[0].plan.fps
    views = [group[0].views[c] for c in group[0].take.cameras]
    shard = begin_shard(shard_dir, {"layout": "collection", "fps": fps, "views": views}, on_validation=collector)
    if shard is None:
        raise RuntimeError(f"the writer refused to open {shard_dir}: {_reasons(collector)}")
    encoders: dict[str, video.Encoder] = {}
    current: Prepared | None = None
    try:
        for item in group:
            current = item
            _write_take(shard, item, delivery, encoders)
        ok = shard.end_shard()
        _attribute(collector.snapshot(), group, report)
        if not ok:
            report.add("writer.not_published", "the writer did not publish the shard as verified")
    except _Refused as error:
        assert current is not None
        current.report.add("writer.refused", str(error), reasons=_reasons(collector))
        _cleanup(shard, encoders, shard_dir, report)
    except BaseException:
        _cleanup(shard, encoders, shard_dir, report)
        raise


def _attribute(findings: Sequence[Any], group: Sequence[Prepared], report: Report) -> None:
    for finding in findings:
        text = f"{finding.code}: {finding.message}"
        severity = "error" if finding.effect in ("input_rejected", "publication_blocked") else "warning"
        index = getattr(finding, "episode_index", None)
        target = group[index].report if isinstance(index, int) and 0 <= index < len(group) else None
        (target or report).add("writer." + finding.code, finding.message, severity, text=text)


def _reasons(collector: _Collector) -> str:
    time.sleep(0.05)
    return "; ".join(f"{f.code}: {f.message}" for f in collector.snapshot() if f.effect == "input_rejected") or "none"


def _cleanup(shard: Any, encoders: dict[str, video.Encoder], shard_dir: Path, report: Report) -> None:
    for encoder in encoders.values():
        encoder.abandon()
    encoders.clear()
    if not shard.discard():
        report.add(
            "cleanup.failed",
            f"the shard staging could not be removed: {shard_dir}.partial",
            location=f"{shard_dir}.partial",
        )


def _write_take(shard: Any, item: Prepared, delivery: meta.Delivery, encoders: dict[str, video.Encoder]) -> None:
    plan, take = item.plan, item.take
    calibration = {
        "views": {
            v: ({k: e[k] for k in ("model", "parameter_names", "intrinsics")} if e else None)
            for v, e in item.calibration.items()
        },
        "extrinsics": {},
    }
    episode = shard.begin_episode(item.metadata, calibration)
    if episode is None:
        raise _Refused("the writer refused the episode")
    paths: dict[str, Path] = {}
    readers: dict[str, video.Selection] = {}
    try:
        for camera in take.cameras:
            video_id = item.views[camera]
            paths[camera] = Path(episode.reserve_video_path(video_id))
            width, height = item.frame_sizes[camera]
            encoders[camera] = video.Encoder(paths[camera], width, height, plan.fps)
            readers[camera] = video.Selection(take.video_path(camera), plan.index[camera])
        for start, fields in rows.iter_fields(
            take, delivery, plan, item.head_T_camera, item.controller_T_glove, item.joint_basis, batch=16
        ):
            count = next(iter(fields.values())).shape[0]
            images = {camera: list(readers[camera].take(count)) for camera in take.cameras}
            for n in range(count):
                _write_row(episode, start + n, float(plan.times[start + n]), {k: v[n] for k, v in fields.items()})
                for camera in take.cameras:
                    encoders[camera].write(images[camera][n])
    finally:
        for reader in readers.values():
            reader.close()
    for camera in take.cameras:
        if not encoders[camera].release():
            raise _Refused(f"the encoder of {camera} did not finish")
        if not episode.submit_video_file(item.views[camera], encoders[camera].frames):
            raise _Refused(f"the writer refused the video of {camera}")
    encoders.clear()
    episode.end_episode()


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


def validate(output: str | Path, *, source: str | Path | Sequence[str | Path] | None = None) -> Report:
    """Recheck an existing delivery without rewriting it; ``source`` enables comparison with native evidence."""
    from . import verify

    return verify.validate_delivery(Path(output), source)
