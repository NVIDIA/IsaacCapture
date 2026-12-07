# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Synthetic kept takes for the tests of the take tools: videos whose frames carry their own number, in a
session marked as the recorder marks one, with the calibration a session freezes. Nothing here is a test."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import zarr

from egocap.recording.episode_layout import SESSION_CONFIG_FILE
from egocap_web.calibration_common import CalibrationRefusal
from tests.recording.unit.calibration_rectify_helpers import SIZE, smooth_image

HEAD, WRIST = "head_camera", "left_wrist_camera"
#: The first capture time of every synthetic camera, and the rate its frames follow at.
FIRST_TIME, FPS = 100.0, 30.0
#: The bars a frame's number is written in: this many, each this wide, across the top of the picture.
_BITS, _BAR = 10, 48


def numbered(index: int, size: tuple[int, int] = SIZE) -> np.ndarray:
    """A smooth picture that carries ``index`` as bright and dark bars along its top edge."""
    picture = smooth_image(size, shift=3.0 * index)
    for bit in range(_BITS):
        picture[8:56, 16 + bit * _BAR : 16 + (bit + 1) * _BAR - 8] = 235 if index >> bit & 1 else 20
    return picture


def number_of(picture: np.ndarray) -> int:
    """The number a picture made by ``numbered`` carries, read back from a decoded or resized copy of it."""
    scale = picture.shape[1] / SIZE[0]
    row = round(32 * scale)
    centres = [round((16 + bit * _BAR + (_BAR - 8) / 2) * scale) for bit in range(_BITS)]
    return sum(1 << bit for bit, column in enumerate(centres) if picture[row, column].mean() > 128)


def write_kept_take(
    episode: Path,
    cameras: dict[str, int],
    *,
    size: tuple[int, int] = SIZE,
    fps: float = FPS,
    marked: bool = True,
) -> Path:
    """A finalized take holding, for each camera, a video of that many numbered frames and their capture
    times, in a session that carries the recorder's mark unless ``marked`` is False."""
    episode.parent.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(str(episode), mode="w", zarr_format=3)
    for camera, frames in cameras.items():
        root.create_group(camera).create_array("capture_time", data=FIRST_TIME + np.arange(frames) / fps)
        writer = cv2.VideoWriter(str(episode / f"{camera}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        assert writer.isOpened()
        for index in range(frames):
            writer.write(numbered(index, size))
        writer.release()
    if marked:
        (episode.parent / SESSION_CONFIG_FILE).write_text("meta: {}\n")
    return episode


def freeze(directory: Path, name: str, record: dict | str) -> Path:
    """Write a calibration file as a session or a station holds it."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(record if isinstance(record, str) else json.dumps(record))
    return directory / name


def snapshot(root: Path) -> dict[str, tuple[str | None, int]]:
    """Every entry under a directory with its content and modification time: equal means nothing changed."""
    entries = {}
    for path in sorted(root.rglob("*")):
        content = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        entries[str(path.relative_to(root))] = (content, path.lstat().st_mtime_ns)
    return entries


def holdings(root: Path) -> dict[str, tuple[str, int] | None]:
    """Every entry under a directory, each file with its content and modification time: equal means nothing
    was added, removed or rewritten. A directory is listed by name alone: making and removing a neighbour
    of a session changes the time of the directory both lie in, and leaves nothing behind."""
    entries: dict[str, tuple[str, int] | None] = {}
    for path in sorted(root.rglob("*")):
        entries[str(path.relative_to(root))] = (
            (hashlib.sha256(path.read_bytes()).hexdigest(), path.lstat().st_mtime_ns) if path.is_file() else None
        )
    return entries


class TakeHostDouble:
    """The calibration service as the take tools ask it: where the calibration is, which camera fills a role,
    whether the recorder is writing a take, and which take a name means."""

    def __init__(self, directory: Path, output_root: Path) -> None:
        self.directory = directory
        self.output_root = output_root
        self.roles: dict[str, str | None] = {"ego": HEAD, "wrist_left": WRIST, "wrist_right": None}
        #: Why no heavy work may run, as the recorder would say while it writes a take; None when it is idle.
        self.busy: str | None = None
        self.refreshed = 0
        self.resolved: list[str] = []

    def calibration_dir(self) -> Path:
        return self.directory

    def camera_for(self, role: str) -> str | None:
        return self.roles.get(role)

    async def refresh_roles(self) -> None:
        self.refreshed += 1

    def take_in_progress(self) -> str | None:
        return self.busy

    def resolve_take(self, take: str | None, tool: str) -> Path:
        self.resolved.append(take)
        base = self.output_root.resolve()
        target = (base / take).resolve()
        if base not in target.parents:
            raise CalibrationRefusal(400, "the take is outside the recording output")
        if not (target / "zarr.json").is_file():
            raise CalibrationRefusal(404, "that is not a recorded take")
        return target

    def take_name(self, episode_dir: Path) -> str:
        base = self.output_root.resolve()
        return (
            Path(episode_dir).relative_to(base).as_posix()
            if base in Path(episode_dir).parents
            else Path(episode_dir).name
        )
