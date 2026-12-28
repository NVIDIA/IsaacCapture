# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Helpers for the Human-1M writer tests: MP4 encoding, a deterministic world, and an independent shard reader."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from data_quality_toolkit.human1m.types import ShardConfig, ValidationFinding
from data_quality_toolkit.human1m.writer import begin_shard, core

FPS = 30
WIDTH, HEIGHT = 64, 48
MAIN = "observation.images.main"
WRIST_L = "observation.images.wrist_left"
WRIST_R = "observation.images.wrist_right"
VIEW_IDS = (MAIN, WRIST_L, WRIST_R)
VIEWS = list(VIEW_IDS)
SUPPLIED = (
    "observation.state.camera_position",
    "observation.state.camera_rotation",
    "observation.state.hand_left_cam",
    "observation.state.hand_left_cam_rotation",
    "left_hand_mask",
    "left_hand_confidence",
    "observation.state.hand_right_cam",
    "observation.state.hand_right_cam_rotation",
    "right_hand_mask",
    "right_hand_confidence",
)
EXTR_FRAME = "camera_extrinsics/T_main_wrist_left"
TOL = 10  # 8-bit levels tolerated after lossy H.264 at CRF 18


# -- media ---------------------------------------------------------------------------------------------------
def level(i: int) -> int:
    """Brightness that encodes frame index ``i``; 16 levels apart so lossy coding cannot blur two frames."""
    return 16 + 16 * i


def pattern(view_id: str, i: int, width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    """An RGB frame whose dominant channel names the view and whose brightness encodes ``i``."""
    frame = np.full((height, width, 3), 100, np.uint8)
    frame[:, :, VIEW_IDS.index(view_id)] = level(i)
    return frame


def encode_mp4(
    path: Path | str,
    frames: list[np.ndarray],
    fps: float = FPS,
    *,
    crf: int = 18,
    gop: int = 8,
    codec: str = "libx264",
    pts_offset: float = 0.0,
) -> None:
    """Encode ``frames`` (RGB uint8) to ``path``: CRF 18, a keyframe every 8 frames, PTS from ``pts_offset``."""
    height, width = frames[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", str(fps), "-i", "-",
    ]  # fmt: skip
    if pts_offset:
        cmd += ["-vf", f"setpts=PTS+{pts_offset}/TB", "-vsync", "passthrough", "-video_track_timescale", "90000"]
    cmd += ["-c:v", codec, "-crf", str(crf), "-g", str(gop), "-pix_fmt", "yuv420p"]
    if codec == "libx265":
        cmd += ["-tag:v", "hvc1", "-x265-params", "log-level=error"]
    subprocess.run([*cmd, str(path)], input=b"".join(f.tobytes() for f in frames), check=True)


def decode_mp4(path: Path | str) -> list[np.ndarray]:
    """Every frame of an MP4 as RGB, read with OpenCV."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, bgr = capture.read()
        if not ok:
            break
        out.append(bgr[:, :, ::-1])
    capture.release()
    return out


def assert_view_frames(path: Path | str, view_id: str, count: int) -> None:
    """The decoded video has ``count`` frames and frame ``i`` equals ``pattern(view_id, i)``."""
    frames = decode_mp4(path)
    assert len(frames) == count
    for i, frame in enumerate(frames):
        mean = frame.reshape(-1, 3).mean(axis=0)
        assert np.all(np.abs(mean - pattern(view_id, i)[0, 0]) <= TOL), (view_id, i, mean)


# -- values --------------------------------------------------------------------------------------------------
def timestamps(count: int) -> list[float]:
    """Measured-looking, strictly increasing, non-uniform capture times."""
    return [round(i / FPS + 0.002 * (i % 3), 6) for i in range(count)]


def rigid(tx: float, ty: float = 0.0, tz: float = 0.0) -> np.ndarray:
    """A 90 degree rotation about z with translation ``(tx, ty, tz)``."""
    m = np.eye(4)
    m[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    m[:3, 3] = (tx, ty, tz)
    return m


def hand(i: int, side: str, tracked: bool = True) -> dict[str, Any]:
    """One hand's values; an untracked hand is the all-zero sentinel with confidence 0."""
    rng = np.random.default_rng(1000 * i + (side == "right"))
    if not tracked:
        pos, rot, conf, mask = np.zeros((21, 3)), np.zeros((21, 4)), 0.0, 0
    else:
        pos = rng.uniform(-0.5, 0.5, (21, 3))
        rot = rng.normal(size=(21, 4))
        rot /= np.linalg.norm(rot, axis=1, keepdims=True)
        conf, mask = 0.9, 1
    return {
        f"observation.state.hand_{side}_cam": pos,
        f"observation.state.hand_{side}_cam_rotation": rot,
        f"{side}_hand_mask": mask,
        f"{side}_hand_confidence": conf,
    }


def values(i: int, extra: tuple[str, ...] = (), right_tracked: bool = True) -> dict[str, Any]:
    """A complete valid set of per-frame fields for frame ``i``; ``extra`` names declared per-frame transforms."""
    out: dict[str, Any] = {
        "observation.state.camera_position": [0.01 * i, 0.5, 1.5],
        "observation.state.camera_rotation": [0.0, 0.0, 0.0, 1.0],
        **hand(i, "left"),
        **hand(i, "right", right_tracked),
    }
    for name in extra:
        out[name] = rigid(0.1 * i, 0.2, 0.3)
    return out


def metadata(episode_id: str, **overrides: Any) -> dict[str, Any]:
    """Valid collection-layout episode metadata."""
    base = {
        "episode_id": episode_id,
        "rig_id": "rig-1",
        "collector_id": "collector-1",
        "scene_id": "scene-1",
        "task": "Wipe the table",
        "scene": "Kitchen A",
        "environment": "Apartment kitchen - Household",
        "country": "US",
        "capture_privacy": "public",
        "task_diversity_id": "td-1",
    }
    return {**base, **overrides}


def calibration(with_extrinsics: bool = True) -> dict[str, Any]:
    """Valid calibration for the three views."""
    views = {
        v: {
            "model": "pinhole",
            "parameter_names": ["fx", "fy", "cx", "cy"],
            "intrinsics": [50.0 + 10 * n, 51.0 + 10 * n, 32.0, 24.0],
        }
        for n, v in enumerate(VIEW_IDS)
    }
    return {"views": views, "extrinsics": {"T_main_wrist_right": rigid(1, 2, 3)} if with_extrinsics else {}}


# -- world ---------------------------------------------------------------------------------------------------
ALL_WORLDS: list[World] = []


@dataclass
class World:
    """A shard under construction with every finding the handler saw."""

    destination: Path
    shard: Any
    findings: list[ValidationFinding] = field(default_factory=list)

    def settle(self) -> list[ValidationFinding]:
        """Wait until every finding raised so far reached the handler (delivery is on a thread of its own)."""
        self.shard._await_deliveries()
        return self.findings

    def rules(self, severity: str | None = "error") -> list[str]:
        """Codes of the findings seen so far, optionally of one severity."""
        self.settle()
        return [f.code for f in self.findings if severity is None or f.severity == severity]

    def of(self, **match: Any) -> list[ValidationFinding]:
        """Findings whose attributes equal ``match``."""
        self.settle()
        return [f for f in self.findings if all(getattr(f, k) == v for k, v in match.items())]

    @property
    def published(self) -> Path | None:
        """The destination when it holds a published shard (``meta/info.json`` present), else None."""
        return self.destination if (self.destination / "meta" / "info.json").is_file() else None

    def blocked(self, episode_index: int | None = None) -> list[str]:
        """Codes of publication-blocking findings, optionally for one episode."""
        self.settle()
        return [
            f.code
            for f in self.findings
            if f.effect == "publication_blocked" and (episode_index is None or f.episode_index == episode_index)
        ]


def make_world(
    tmp_path: Path,
    *,
    name: str = "shard",
    layout: str = "collection",
    vendor_id: str | None = None,
    calibration_features: dict[str, Any] | None = None,
    subtask_columns: dict[str, Any] | None = None,
    max_open_rows: int | None = None,
    handler: Any = "record",
    views: list[str] | None = None,
    mock_data: bool = False,
) -> World:
    """Begin a shard at ``tmp_path/name`` whose handler records findings (``handler=None`` gives none)."""
    findings: list[ValidationFinding] = []
    config = ShardConfig(
        layout=layout,
        fps=FPS,
        views=list(views or VIEWS),
        vendor_id=vendor_id,
        subtask_columns=subtask_columns or {},
        calibration_features=calibration_features or {},
        recorded_with_mock_data=mock_data,
    )
    destination = tmp_path / name
    callback = findings.append if handler == "record" else handler
    saved = core.MAX_OPEN_ROWS
    if max_open_rows is not None:
        core.MAX_OPEN_ROWS = max_open_rows  # the buffer bound is read when the shard opens
    try:
        shard = begin_shard(destination, config, on_validation=callback)
    finally:
        core.MAX_OPEN_ROWS = saved
    world = World(destination, shard, findings)
    ALL_WORLDS.append(world)
    return world


def encode_episode_videos(
    episode: Any,
    count: int,
    *,
    submit: bool = True,
    sizes: dict[str, tuple[int, int]] | None = None,
    codec: str = "libx264",
) -> None:
    """Reserve, encode and submit one MP4 per view with ``count`` frames.

    ``sizes`` maps a view to the ``(width, height)`` it is encoded at (default: ``WIDTH`` x ``HEIGHT``) and, when
    given, names the views to encode; ``codec`` is the ffmpeg encoder."""
    for video_id, (width, height) in (sizes or {v: (WIDTH, HEIGHT) for v in VIEWS}).items():
        path = episode.reserve_video_path(video_id)
        encode_mp4(path, [pattern(video_id, i, width, height) for i in range(count)], codec=codec)
        if submit:
            episode.submit_video_file(video_id, count)


def write_frames(
    episode: Any, count: int, stamps: list[float] | None = None, extra: tuple[str, ...] = (), first: int = 0
) -> None:
    """Write ``count`` complete frames starting at index ``first``."""
    stamps = stamps or timestamps(first + count)
    for i in range(first, first + count):
        with episode.begin_frame(i, stamps[i]) as frame:
            for name, value in values(i, extra).items():
                frame.write(name, value)


def add_episode(
    world: World,
    episode_id: str,
    count: int,
    *,
    subtasks: list[tuple[str, float, float]] | None = None,
    extra: tuple[str, ...] = (),
    meta: dict[str, Any] | None = None,
    cal: dict[str, Any] | None = None,
) -> Any:
    """Run a well-formed episode (frames, videos, subtasks) up to, not including, ``end_episode``."""
    episode = world.shard.begin_episode(meta or metadata(episode_id), cal or calibration())
    write_frames(episode, count, extra=extra)
    encode_episode_videos(episode, count)
    for label, start, end in subtasks or []:
        episode.write_subtask(label, start=start, end=end, source_id="annot-1")
    return episode


# -- independent reader --------------------------------------------------------------------------------------
@dataclass
class ShardFiles:
    """A published shard read with json and pyarrow only."""

    root: Path
    info: dict[str, Any]
    data: Any
    episodes: Any
    tasks: Any
    subtasks: Any
    environments: Any
    scenes: Any

    def video(self, video_id: str, file_index: int) -> Path:
        """Path of one episode's MP4 for a view."""
        return self.root / "videos" / video_id / "chunk-000" / f"file-{file_index:03d}.mp4"


def read_shard(root: Path) -> ShardFiles:
    """Read every published table without the library under test."""
    import pyarrow.parquet as pq

    meta = root / "meta"
    return ShardFiles(
        root=root,
        info=json.loads((meta / "info.json").read_text()),
        data=pq.read_table(root / "data/chunk-000/file-000.parquet"),
        episodes=pq.read_table(meta / "episodes/chunk-000/file-000.parquet"),
        tasks=pq.read_table(meta / "chunk_000/tasks.parquet"),
        subtasks=pq.read_table(meta / "chunk_000/subtasks.parquet"),
        environments=pq.read_table(meta / "chunk_000/environments.parquet"),
        scenes=pq.read_table(meta / "chunk_000/scenes.parquet"),
    )


def close(world: World, *episodes: Any) -> Path | None:
    """End each given episode, then the shard (which blocks); return the published path or None."""
    for episode in episodes:
        episode.end_episode()
    world.shard.end_shard()
    return world.published
