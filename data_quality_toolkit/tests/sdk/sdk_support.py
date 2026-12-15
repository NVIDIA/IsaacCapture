# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Human-1M shards and evaluation helpers shared by the SDK and batch tests.

Shards are written with ``pyarrow`` and ``json`` only (the reader tests' packed-shard builder), so a test chooses
every stored ``timestamp`` value, packs several episodes into one data file and declares unavailable fields. No
MP4 exists unless a test asks for a stub, and no helper decodes one.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pyarrow as pa
import reader_support as rs
from data_quality_toolkit import sdk
from data_quality_toolkit.human1m.acquisition import CAPTURE, CameraTiming
from data_quality_toolkit.sdk.criteria import CRITERIA
from data_quality_toolkit.sdk.dataset import evaluate_criterion
from data_quality_toolkit.sdk.errors import AcquisitionEvidenceError
from data_quality_toolkit.sdk.gates import GATES
from data_quality_toolkit.sdk.readers import human1m
from data_quality_toolkit.sdk.readers.base import ALL_EVIDENCE, EVIDENCE_CAMERA_TIMING, EpisodeData

FPS = rs.FPS
CAM = "cam-a"
CAM_L = "cam-b"
CAM_R = "cam-c"
MAIN, WRIST = "observation.images.main", "observation.images.wrist_left"
VIEWS = (MAIN, WRIST)


@dataclass
class Ep:
    """One episode of a hand-made shard: its id, stored ``timestamp`` values and declared unavailable fields.

    ``times`` defaults to ``i / FPS``; when given it fixes the frame count. ``episode_id=None`` stores no id."""

    episode_id: str | None
    frames: int = 6
    times: Sequence[float] | None = None
    unavailable: tuple[str, ...] = ()

    @property
    def count(self) -> int:
        """Rows the episode stores."""
        return len(self.times) if self.times is not None else self.frames

    def stored_times(self) -> np.ndarray:
        """The ``timestamp`` column values, as ``float32`` the way the shard stores them."""
        values = self.times if self.times is not None else [i / FPS for i in range(self.frames)]
        return np.asarray(values, dtype=np.float32)


def clean_times(hz: float = 60.0, seconds: float = 3.0, start: float = 100.0) -> np.ndarray:
    """Evenly spaced times starting at ``start``."""
    return start + np.arange(int(hz * seconds)) / hz


def write_shard(
    path: Path,
    episodes: Sequence[Ep],
    *,
    views: bool = True,
    mp4_stubs: bool = False,
    row_group_size: int = 4,
) -> Path:
    """Write a shard holding ``episodes`` packed into one data file, in the given stored order.

    ``views`` gives every episode a segment of each camera view; ``mp4_stubs`` also creates the segments' MP4
    files as unreadable placeholder bytes, so a test can show that nothing opens them."""
    packed, start, second = [], 0, 0.0
    for n, ep in enumerate(episodes):
        end = second + max(ep.count, 1) / FPS
        videos = {v: (0, 0, second, end) for v in VIEWS} if views else {}
        packed.append(
            rs.PackedEpisode(
                n + 1, ep.count, start, episode_id=ep.episode_id, unavailable=ep.unavailable, videos=videos
            )
        )
        start, second = start + ep.count, end
    stored = np.concatenate([ep.stored_times() for ep in episodes] or [np.zeros(0, np.float32)])

    def edit(table: Any) -> Any:
        """Replace the generated ``timestamp`` column with the episodes' values."""
        return rs.replace_column(table, "timestamp", pa.array(stored, pa.float32()))

    root = rs.make_packed(
        path,
        [rs.PackedFile(0, 0, 0, start, row_group_size)],
        packed,
        video_names=VIEWS if views else (),
        edit=edit,
    )
    if views and mp4_stubs:
        for view in VIEWS:
            stub = root / "videos" / view / "chunk-000" / "file-000.mp4"
            stub.parent.mkdir(parents=True, exist_ok=True)
            stub.write_bytes(b"not an mp4")
    return root


def write_delivery(root: Path, shards: Mapping[str, Sequence[Ep]], **kwargs: Any) -> Path:
    """A delivery directory holding one shard per ``shards`` entry, keyed by its relative path."""
    for name, episodes in shards.items():
        write_shard(root / name, episodes, **kwargs)
    return root


def profile(
    hz: float | None = 32.0, cameras: tuple[str, ...] = (CAM,), required: bool = True, **kwargs: Any
) -> sdk.Profile:
    """A profile naming ``cameras`` as its camera streams, each with the configured rate ``hz`` (or none)."""
    spec = {"expected_hz": hz} if hz is not None else {}
    streams = {c: sdk.StreamProfile(required=required, **spec) for c in cameras}
    kwargs.setdefault("camera_streams", tuple(cameras))
    return sdk.Profile(profile_id="t/v1", streams=streams, **kwargs)


def open_one(
    tmp_path: Path, times: Sequence[float] | None = None, prof: sdk.Profile | None = None, **ep: Any
) -> tuple[sdk.Dataset, Any]:
    """Write one single-episode shard named ``ep`` under ``tmp_path`` and return ``(dataset, ref)``."""
    shard = write_shard(tmp_path / "ep", [Ep("ep", times=times if times is not None else clean_times(), **ep)])
    dataset = sdk.open_dataset(shard, prof)
    return dataset, dataset.episodes[0]


def summary(
    count: int,
    first: float | None,
    last: float | None,
    basis: str = CAPTURE,
    reason: str | None = None,
    *,
    source: str = CAM,
    episode_id: str = "ep",
) -> CameraTiming:
    """A camera timing summary row exactly as given, with no contract check, so a test can pass a bad one."""
    return CameraTiming(episode_id, source, count, first, last, basis, reason)


def timing_over(samples: int, seconds: float, start: float = 100.0, **kwargs: Any) -> CameraTiming:
    """A qualified summary of ``samples`` samples whose first and last capture times are ``seconds`` apart."""
    return summary(samples, start, start + seconds, **kwargs)


def _as_summary(name: str, value: Any, episode_id: str) -> CameraTiming:
    """``value`` as a summary of ``name``: a ``CameraTiming``, or a sequence of capture times of which only the
    count and the two ends are kept."""
    if isinstance(value, CameraTiming):
        return dataclasses.replace(value, episode_id=episode_id, source_name=name)
    times = np.asarray(value, dtype=np.float64)
    if times.size == 0:
        return summary(0, None, None, source=name, episode_id=episode_id)
    return summary(int(times.size), float(times[0]), float(times[-1]), source=name, episode_id=episode_id)


@contextmanager
def acquisition_evidence(acquisition: Mapping[str, Any] | None, error: str | None = None):
    """Make the Human-1M adapter report camera timing summaries for every episode read inside the block.

    ``acquisition`` maps a source name to a ``CameraTiming`` (or a sequence of capture times, kept as count and
    ends); ``error`` makes a read that asks for camera timing raise the damaged-evidence error instead. The real
    read still supplies whatever else is requested, so reference, scope and validation are the real code path."""
    if acquisition is None and error is None:
        yield
        return
    real = human1m.read

    def read(ref: Any, evidence: frozenset[str] = ALL_EVIDENCE) -> EpisodeData:
        """The real read of the other evidence plus the synthetic camera timing, when it is asked for."""
        data = real(ref, evidence - {EVIDENCE_CAMERA_TIMING})
        if EVIDENCE_CAMERA_TIMING in evidence:
            if error is not None:
                raise AcquisitionEvidenceError(f"the acquisition evidence is damaged: {error}")
            data.camera_timing = {k: _as_summary(k, v, ref.episode_id) for k, v in (acquisition or {}).items()}
        return data

    with mock.patch.object(human1m, "read", read):
        yield


def evaluate(dataset: sdk.Dataset, criterion_id: str, ref: Any, acquisition: Any = None) -> dict[str, Any]:
    """One criterion's result on one episode through the single evaluation path, without the public run API."""
    descriptor, compute = CRITERIA[criterion_id]
    with acquisition_evidence(acquisition):
        return evaluate_criterion(descriptor, compute, ref, dataset.profile)


def members_of(dataset: sdk.Dataset, ref: Any, gate_id: str = "timing", acquisition: Any = None) -> dict[str, Any]:
    """Each pinned member's result of ``gate_id`` for one episode."""
    return {c: evaluate(dataset, c, ref, acquisition) for c in GATES[gate_id][0].members}


def criterion(
    tmp_path: Path,
    criterion_id: str,
    times: Sequence[float] | None = None,
    prof: sdk.Profile | None = None,
    acquisition: Any = None,
    **ep: Any,
) -> dict[str, Any]:
    """The result of one criterion on a fresh single-episode shard."""
    dataset, ref = open_one(tmp_path, times, prof, **ep)
    return evaluate(dataset, criterion_id, ref, acquisition)


def gate(
    tmp_path: Path,
    times: Sequence[float] | None = None,
    prof: sdk.Profile | None = None,
    gate_id: str = "timing",
    acquisition: Any = None,
    **ep: Any,
) -> dict[str, Any]:
    """The result of one gate on a fresh single-episode shard, through the public run API."""
    dataset, ref = open_one(tmp_path, times, prof, **ep)
    with acquisition_evidence(acquisition):
        return asyncio.run(dataset.get_gate(gate_id).run(episode_id=ref.episode_id))


def entry(result: dict[str, Any], key: str, stream: str) -> dict[str, Any]:
    """The evidence entry of ``stream`` under ``key`` (``streams`` or ``cameras``)."""
    return next(e for e in result["evidence"][key] if e["stream"] == stream)
