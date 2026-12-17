# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Synthetic native episodes and helpers for the SDK tests."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import zarr
from data_quality_toolkit import sdk
from data_quality_toolkit.sdk.criteria import CRITERIA
from data_quality_toolkit.sdk.dataset import evaluate_criterion
from data_quality_toolkit.sdk.gates import GATES

CAM = "cam-a"
CAM_L = "cam-b"
CAM_R = "cam-c"


def clean_times(hz: float = 60.0, seconds: float = 3.0, start: float = 100.0) -> np.ndarray:
    """Evenly spaced capture times starting at ``start``."""
    return start + np.arange(int(hz * seconds)) / hz


def make_episode(path: Path, streams: dict[str, Any], fields: dict[str, str] | None = None) -> Path:
    """Write a native episode: one group per stream with a float64 timestamp array.

    The array is named ``capture_time`` unless ``fields`` maps the stream to another name (for example
    ``receive_time``, or a non-time name to make a stream with no timestamps).
    """
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    for name, times in streams.items():
        group = root.create_group(name)
        group.create_array((fields or {}).get(name, "capture_time"), data=np.asarray(times, dtype=np.float64))
    return path


def profile(hz: float | None = 32.0, cameras: tuple[str, ...] = (CAM,), **kwargs: Any) -> sdk.Profile:
    """A profile naming ``cameras`` as its camera streams, each with the configured rate ``hz`` (or none)."""
    spec = {"expected_hz": hz} if hz is not None else {}
    streams = {c: sdk.StreamProfile(**spec) for c in cameras}
    kwargs.setdefault("camera_streams", tuple(cameras))
    return sdk.Profile(profile_id="t/v1", streams=streams, **kwargs)


def open_one(tmp_path: Path, streams: dict[str, Any], prof: sdk.Profile | None = None, fields=None):
    """Write one episode named ``ep`` under tmp_path and return ``(dataset, ref)``."""
    path = make_episode(tmp_path / "ep", streams, fields)
    dataset = sdk.open_dataset(path, prof)
    return dataset, dataset.episodes[0]


def evaluate(dataset, criterion_id: str, ref) -> dict[str, Any]:
    """One criterion's result on one episode through the single evaluation path, without the public run API."""
    descriptor, compute = CRITERIA[criterion_id]
    return evaluate_criterion(descriptor, compute, ref, dataset.profile)


def members_of(dataset, ref, gate_id: str = "timing") -> dict[str, dict[str, Any]]:
    """Each pinned member's result of ``gate_id`` for one episode."""
    return {c: evaluate(dataset, c, ref) for c in GATES[gate_id][0].members}


def write_config(path: Path, cameras: dict[str, float | None], default_fps: float | None = None) -> Path:
    """Write a recorded configuration sidecar declaring ``cameras`` (name -> record_fps or None) at ``path``."""
    lines = []
    if default_fps is not None:
        lines += ["recording:", f"  record_fps: {default_fps}"]
    lines.append("video_sources:")
    for name, fps in cameras.items():
        lines.append(f"  - name: {name}")
        if fps is not None:
            lines.append(f"    record_fps: {fps}")
    path.write_text("\n".join(lines) + "\n")
    return path


def criterion(tmp_path, criterion_id, streams, prof=None, fields=None) -> dict[str, Any]:
    """The result of one criterion on a fresh synthetic episode."""
    dataset, ref = open_one(tmp_path, streams, prof, fields)
    return evaluate(dataset, criterion_id, ref)


def gate(tmp_path, streams, prof=None, gate_id="timing", fields=None) -> dict[str, Any]:
    """The result of one gate on a fresh synthetic episode."""
    dataset, ref = open_one(tmp_path, streams, prof, fields)
    return asyncio.run(dataset.get_gate(gate_id).run(episode_id=ref.episode_id))


def entry(result: dict[str, Any], key: str, stream: str) -> dict[str, Any]:
    """The evidence entry of ``stream`` under ``key`` (``streams`` or ``cameras``)."""
    return next(e for e in result["evidence"][key] if e["stream"] == stream)
