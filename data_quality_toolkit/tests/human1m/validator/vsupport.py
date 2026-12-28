# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Helpers for the validation-level tests: capture-timing MP4s, shard builders and the inventory tables."""

from __future__ import annotations

import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from data_quality_toolkit.human1m.types import ShardConfig
from data_quality_toolkit.human1m.writer import UsageError, begin_shard
from support import (
    ALL_WORLDS,
    FPS,
    HEIGHT,
    VIEW_IDS,
    VIEWS,
    WIDTH,
    World,
    calibration,
    hand,
    metadata,
    pattern,
    timestamps,
    values,
)

LEVELS = ("integrity", "capture", "audit")
RANK = {name: i for i, name in enumerate(LEVELS)}
UNSET = object()
CLEAN = 33  # frames of a take that is just over one second at 30 fps, so no duration or span rule fires
THREAD = "human1m-validator"
MONITOR = "human1m-validator-monitor"
TRACKING = "human1m-validator-tracking"
#: First bytes of a coded sample: a four-byte NAL length (5) then a NAL header byte with a clear forbidden bit.
FIRST_SAMPLE = b"\x00\x00\x00\x05\x65\x88\x84\x00\x10"

#: The minimum level of every code in the 25-row inventory, as the plan's table gives it.
PLAN_LEVELS: dict[str, str] = {
    **dict.fromkeys(
        (
            "episode.metadata video.capture_failed writer.io_failed "
            "frame.timestamp observation.invalid observation.missing video.resolution video.missing "
            "video.unreadable video.frame_count_mismatch video.frame_parity episode.required_source "
            "episode.timestamp_integrity"
        ).split(),
        "integrity",
    ),
    **dict.fromkeys(
        (
            "storage.free_space video.first_output_late video.output_stalled tracking.freeze tracking.stale "
            "tracking.interpolation_gap tracking.hand_liveness tracking.flat_pose timing.mapping_age "
            "timing.mapping_uncertainty timing.segment_boundary timing.alignment video.rate_span "
            "video.capture_rate video.capture_coverage video.capture_gap video.rate_deviation episode.duration"
        ).split(),
        "capture",
    ),
    **dict.fromkeys("shard.schema episode.persisted_count episode.numeric_integrity".split(), "audit"),
}

#: The 25 rows of the live-checks inventory: (row, section, check, callback codes).
INVENTORY: list[tuple[int, str, str, tuple[str, ...]]] = [
    (1, "Setup", "Recording storage below the free-space floor", ("storage.free_space",)),
    (2, "Setup", "Malformed intrinsics or nonrigid transform", ("episode.metadata",)),
    (3, "Video", "First video output misses the deadline", ("video.first_output_late",)),
    (4, "Video", "Open MP4 stops showing write progress", ("video.output_stalled",)),
    (5, "Video", "Caller ends a reserved video as failed", ("video.capture_failed",)),
    (6, "Video", "Recording or storage operation fails", ("video.capture_failed", "writer.io_failed")),
    (7, "Observation", "Invalid shape, rotation or numeric value", ("observation.invalid",)),
    (
        8,
        "Observation",
        "Frame timestamp or missing field",
        ("frame.timestamp", "observation.missing"),
    ),
    (9, "Observation", "Pose stays frozen", ("tracking.freeze",)),
    (
        10,
        "Observation",
        "Stale measurement or wide interpolation",
        ("tracking.stale", "tracking.interpolation_gap"),
    ),
    (11, "Observation", "Hand lacks valid varying state", ("tracking.hand_liveness",)),
    (12, "Observation", "Pose block near zero or flat", ("tracking.flat_pose",)),
    (
        13,
        "Video timing",
        "Clock mapping stale, uncertain or segments inconsistent",
        ("timing.mapping_age", "timing.mapping_uncertainty", "timing.segment_boundary"),
    ),
    (
        14,
        "Video timing",
        "Span too short, low rate or incomplete coverage",
        ("video.rate_span", "video.capture_rate", "video.capture_coverage"),
    ),
    (
        15,
        "Video timing",
        "Burst of drops or average rate deviation",
        ("video.capture_gap", "video.rate_deviation"),
    ),
    (16, "Video timing", "Encoded resolution differs from the camera's first file", ("video.resolution",)),
    (
        17,
        "Video timing",
        "MP4 missing, unreadable or wrong frame count",
        ("video.missing", "video.unreadable", "video.frame_count_mismatch"),
    ),
    (18, "Video timing", "Camera exposures or tracking times misaligned", ("timing.alignment",)),
    (19, "Stored", "Reopened table disagrees with the schema", ("shard.schema",)),
    (20, "Stored", "Required source has no delivered data", ("episode.required_source",)),
    (21, "Stored", "Accepted rows differ from persisted rows", ("episode.persisted_count",)),
    (22, "Stored", "Stored timestamp moves backward or is nonfinite", ("episode.timestamp_integrity",)),
    (23, "Stored", "Stored numeric field is nonfinite", ("episode.numeric_integrity",)),
    (24, "Stored", "Decoded camera counts disagree", ("video.frame_parity",)),
    (25, "Stored", "Take duration outside the range", ("episode.duration",)),
]


@cache
def _passthrough() -> list[str]:
    """ffmpeg's flag that keeps every frame's timestamp: ``-fps_mode`` from 5.1, ``-vsync`` before it."""
    help_text = subprocess.run(["ffmpeg", "-hide_banner", "-h", "full"], capture_output=True, text=True).stdout
    return ["-fps_mode", "passthrough"] if "-fps_mode" in help_text else ["-vsync", "passthrough"]


def covers(*items: str):
    """Tag a test with the finding codes (optionally ``code@phase/effect``) it proves; read statically by
    ``coverage_map`` and checked by ``test_validator_coverage``."""

    def tag(fn):
        fn.covers = items
        return fn

    return tag


# -- media ---------------------------------------------------------------------------------------------------
def _timed_mp4(path: Path, frames: list[np.ndarray], rate: float, gaps: tuple[tuple[int, int], ...]) -> None:
    """Encode ``frames`` so image ``n`` has PTS ``(n + dropped before n) / rate``: ``gaps`` is
    ``((first image after the gap, images the gap swallowed), ...)``."""
    height, width = frames[0].shape[:2]
    base = FPS if rate == FPS else 90000  # whole-frame shifts fit the 1/30 timebase; other rates need finer ticks
    extra = "".join(f"+{skip}*gte(N\\,{at})" for at, skip in gaps)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(base),
        "-i",
        "-",
        "-vf",
        f"setpts=(N{extra})/({rate}*TB)",
        *_passthrough(),
        "-video_track_timescale",
        "90000",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-g",
        "8",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), check=True)


@cache
def mp4_bytes(
    view_id: str,
    count: int,
    rate: float = FPS,
    gaps: tuple[tuple[int, int], ...] = (),
    size: tuple = (WIDTH, HEIGHT),
) -> bytes:
    """An MP4 of ``count`` images whose PTS keep ``rate`` images/s and the dropped-image ``gaps``; cached."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "v.mp4"
        _timed_mp4(path, [pattern(view_id, i % 15, *size) for i in range(count)], rate, gaps)
        return path.read_bytes()


def pts_of(data: bytes) -> list[float]:
    """Presentation times of an MP4 given as bytes, read with ffprobe."""
    from data_quality_toolkit.human1m.writer import media

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "v.mp4"
        path.write_bytes(data)
        return list(media.presentation_times(path))


def capture(segments: list | None = None, count: int = CLEAN, **segment) -> Any:
    """A ``VideoTiming`` of basis ``capture``; default is one segment over every image mapped at PTS."""
    from data_quality_toolkit.human1m.types import ClockSegment, VideoTiming

    if segments is None:
        segments = [ClockSegment(0, count, pts_anchor=0.0, episode_anchor=0.0, **segment)]
    return VideoTiming("capture", segments)


def put_video(
    episode: Any,
    video_id: str,
    count: int = CLEAN,
    *,
    submit: bool = True,
    timing: Any = None,
    reported: int | None = None,
    rate: float = FPS,
    gaps: tuple = (),
    data: bytes | None = None,
) -> Path:
    """Reserve ``video_id``, write a (cached) MP4 of ``count`` images there and submit it."""
    path = episode.reserve_video_path(video_id)
    path.write_bytes(data if data is not None else mp4_bytes(video_id, count, rate, gaps))
    if submit:
        episode.submit_video_file(video_id, count if reported is None else reported, timing=timing)
    return path


def box(kind: bytes, payload: bytes = b"") -> bytes:
    """An ISO-BMFF box: big-endian size, four-character type, payload."""
    return (8 + len(payload)).to_bytes(4, "big") + kind + payload


def header_only() -> bytes:
    """A file with only ``ftyp`` and ``moov``: metadata, no sample."""
    return box(b"ftyp", b"isom\0\0\2\0isom") + box(b"moov", b"\0" * 24)


def with_first_sample(payload: bytes = FIRST_SAMPLE + b"\0" * 32) -> bytes:
    """A progressive file whose ``mdat`` payload begins like a coded sample."""
    return header_only() + box(b"mdat", payload)


def mdat_payload_offset(data: bytes) -> int:
    """Offset of the first ``mdat`` payload in a real MP4."""
    return data.index(b"mdat") + 4


def put_videos(
    episode: Any,
    count: int = CLEAN,
    *,
    timing: dict | None = None,
    skip: tuple = (),
    per_view: dict | None = None,
    **kw,
) -> None:
    """``put_video`` for every view except ``skip``; ``timing`` maps a view to its ``VideoTiming`` and
    ``per_view`` to extra ``put_video`` arguments (``rate``, ``gaps``, ...) for that view only."""
    for video_id in VIEW_IDS:
        if video_id not in skip:
            put_video(
                episode,
                video_id,
                count,
                timing=(timing or {}).get(video_id),
                **{**kw, **(per_view or {}).get(video_id, {})},
            )


# -- rows ----------------------------------------------------------------------------------------------------
def pose(i: int, *, camera: str = "moving", right: str = "moving", left: str = "moving") -> dict[str, Any]:
    """A frame's fields. Camera position always moves unless ``camera == "const"``; rotation moves unless const.
    A hand is ``moving`` (random tracked), ``const`` (tracked, identical every frame), ``sentinel`` (confidence 0,
    zero geometry) or ``mixed`` (constant, with a sentinel frame every sixth frame)."""
    out = values(i)
    if camera == "const":
        out["observation.state.camera_position"] = [0.0, 0.5, 1.5]
    else:
        angle = 0.02 * i
        out["observation.state.camera_rotation"] = [0.0, 0.0, float(np.sin(angle / 2)), float(np.cos(angle / 2))]
    for side, mode in (("left", left), ("right", right)):
        if mode == "moving":
            continue
        base = hand(0, side, tracked=mode != "sentinel")
        if mode == "mixed" and i % 6 == 5:
            base = hand(0, side, tracked=False)
        out.update(base)
    return out


def write_rows(
    episode: Any,
    count: int = CLEAN,
    *,
    stamps: list[float] | None = None,
    fields: Callable[[int], dict] | None = None,
    timing: Callable[[int, float], Any] | None = None,
    first: int = 0,
) -> list[float]:
    """Write frames ``first .. first + count`` with ``fields(i)`` and ``timing(i, timestamp)`` as source timing."""
    stamps = stamps or timestamps(first + count)
    for i in range(first, first + count):
        source = timing(i, stamps[i]) if timing else None
        while True:  # a full row buffer is a capacity signal: nothing was consumed, retry the same frame
            try:
                opened = episode.begin_frame(i, stamps[i], source_timing=source)
                break
            except BlockingIOError:
                time.sleep(0.001)
        with opened as frame:
            for name, value in (fields or pose)(i).items():
                frame.write(name, value)
    return stamps


# -- shards --------------------------------------------------------------------------------------------------
def make_config(
    *, policy: dict | None = None, fps: Any = FPS, views: list | None = None, **extra: Any
) -> ShardConfig:
    return ShardConfig(layout="collection", fps=fps, views=list(views or VIEWS), capture_policy=policy, **extra)


def open_world(
    tmp_path: Path,
    level: Any = UNSET,
    *,
    policy: dict | None = None,
    name: str = "shard",
    handler: Any = "record",
    config: Any = None,
    validation_policy: str = "strict",
    **cfg: Any,
) -> World:
    """Begin a shard at ``tmp_path/name``; ``level`` omitted leaves the argument out (the documented default)."""
    findings: list = []
    destination = tmp_path / name
    callback = findings.append if handler == "record" else handler
    kwargs = {} if level is UNSET else {"validation_level": level}
    shard = begin_shard(
        destination,
        config or make_config(policy=policy, **cfg),
        validation_policy=validation_policy,
        on_validation=callback,
        **kwargs,
    )
    world = World(destination, shard, findings)
    ALL_WORLDS.append(world)
    return world


def try_open(tmp_path: Path, level: Any = UNSET, *, name: str = "shard", **cfg: Any):
    """``(world or None, findings, error or None)``: a refused open gives ``None`` and no error; an argument
    error (``ValueError``) or misuse (``UsageError``) is returned as ``error``."""
    findings: list = []
    kwargs = {} if level is UNSET else {"validation_level": level}
    config = cfg.pop("config", None) or make_config(**cfg)
    try:
        shard = begin_shard(tmp_path / name, config, on_validation=findings.append, **kwargs)
    except (ValueError, UsageError) as error:
        return None, findings, error
    if shard is None:
        return None, findings, None
    world = World(tmp_path / name, shard, findings)
    ALL_WORLDS.append(world)
    return world, findings, None


def begin(world: World, episode_id: str = "ep-1", *, meta: dict | None = None, cal: dict | None = None):
    return world.shard.begin_episode(meta or metadata(episode_id), cal or calibration())


def clean_episode(
    world: World,
    count: int = CLEAN,
    *,
    timing: dict | None = None,
    fields: Callable | None = None,
    source: Callable | None = None,
    videos: bool = True,
    stamps: list[float] | None = None,
    **kw: Any,
):
    """An episode with rows and one MP4 per view, up to but not including ``end_episode``."""
    episode = begin(world, kw.pop("episode_id", "ep-1"))
    write_rows(episode, count, fields=fields, timing=source, stamps=stamps)
    if videos:
        put_videos(episode, count, timing=timing, **kw)
    return episode


def finish(world: World, *episodes: Any) -> Path | None:
    """End the episodes then the shard; the published path or None."""
    for episode in episodes:
        episode.end_episode()
    world.shard.end_shard()
    return world.published


def run(
    tmp_path: Path,
    level: Any,
    build: Callable[[World], Any] | None = None,
    *,
    close: bool = True,
    **open_kw: Any,
) -> World:
    """Open a shard at ``level``, run ``build(world) -> episode(s)``, close, and return the world."""
    world = open_world(tmp_path, level, **open_kw)
    built = build(world) if build else clean_episode(world)
    if close:
        episodes = built if isinstance(built, (list, tuple)) else [] if built is None else [built]
        finish(world, *episodes)
    return world


def alter_staged_rows(monkeypatch: Any, edit: Callable, *, episode_index: int | None = None) -> None:
    """After the row thread closes an episode's staged file, rewrite it with ``edit(table) -> table``, so the
    audit (and the integrity checks) read a file the writer never wrote. ``episode_index`` limits the edit to
    one episode; the default alters every episode."""
    import pyarrow.parquet as pq
    from data_quality_toolkit.human1m.writer import tables

    real = tables.close_rows

    def closing(episode):
        real(episode)
        if episode_index is None or episode.index == episode_index:
            path = episode.shard.staging / ".rows" / f"episode_{episode.index:03d}.parquet"
            pq.write_table(edit(pq.read_table(path)), path)

    monkeypatch.setattr(tables, "close_rows", closing)


def alter_data_file(monkeypatch: Any, edit: Callable) -> None:
    """After the shard tables are written, rewrite the shard data file with ``edit(table) -> table``."""
    import pyarrow.parquet as pq
    from data_quality_toolkit.human1m.writer import tables

    real = tables.ShardSink._write_metadata

    def writing(self):
        real(self)
        path = self.shard.staging / "data" / "chunk-000" / "file-000.parquet"
        pq.write_table(edit(pq.read_table(path)), path)

    monkeypatch.setattr(tables.ShardSink, "_write_metadata", writing)


def active(level: str, minimum: str) -> bool:
    """True when ``level`` meets or exceeds ``minimum``."""
    return RANK[level] >= RANK[minimum]


def only(world: Any, code: str, **match: Any):
    """The findings of ``code`` (and attributes ``match``) of a world or a plain list of findings."""
    findings = world.settle() if hasattr(world, "settle") else world
    return [f for f in findings if f.code == code and all(getattr(f, k) == v for k, v in match.items())]


def expect(
    world: Any,
    code: str,
    level: str,
    *,
    phase: str,
    severity: str,
    effect: str,
    count: int = 1,
    where: dict | None = None,
    **attrs: Any,
):
    """One finding of ``code`` at or above its minimum level, none below; each attribute compared exactly
    (``pytest.approx`` and callables are honoured). Returns the finding or None."""
    found = only(world, code, **(where or {}))
    if not active(level, PLAN_LEVELS.get(code) or _registry_level(code)):
        assert found == [], (level, found)
        return None
    everything = world.findings if hasattr(world, "findings") else world
    assert len(found) == count, (level, [(f.code, f.phase, f.message) for f in everything])
    finding = found[0]
    assert (finding.phase, finding.severity, finding.effect) == (phase, severity, effect), finding
    for key, want in attrs.items():
        got = getattr(finding, key)
        if callable(want):
            assert want(got), (key, got, finding)
        else:
            assert got == want, (key, got, want, finding)
    return finding


def _registry_level(code: str) -> str:
    from data_quality_toolkit.human1m.writer.validator import RULES

    return RULES[code].level


def wait_for(predicate: Callable[[], bool], timeout: float = 10.0, interval: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


#: Writer threads alive when the current test started (other test modules may leave some behind).
BASELINE: set[threading.Thread] = set()


def validator_threads() -> list[threading.Thread]:
    """Validator helper threads (analysis, file monitor and tracking) this test created and still alive."""
    return [t for t in threading.enumerate() if t.name in (THREAD, MONITOR, TRACKING) and t not in BASELINE]


def writer_threads() -> list[threading.Thread]:
    """Writer, verifier and validator threads this test created and that are still alive."""
    return [t for t in threading.enumerate() if t.name.startswith("human1m-") and t not in BASELINE]


approx = pytest.approx
BLOCK = {"phase": "video", "severity": "error", "effect": "publication_blocked"}
__all__ = [name for name in dir() if not name.startswith("_")]
