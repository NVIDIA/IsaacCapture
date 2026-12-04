# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Synthetic episodes and fake processes shared by the batch-processing tests."""

from __future__ import annotations

import io
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import zarr
from data_quality_toolkit.batch_processing.progress import Progress
from data_quality_toolkit.batch_processing.registry import (
    JobContext,
    Payload,
    ProcessDefinition,
    ProcessResult,
    Registry,
)


def make_episode(
    path: Path,
    *,
    sources: dict[str, dict[str, Any]] | None = None,
    attrs: dict[str, Any] | None = None,
    video: tuple[str, ...] = (),
) -> Path:
    """Write a small Zarr episode: one group per source with capture_time and optional arrays."""
    if sources is None:
        sources = {"hand": {"times": [0.0, 0.1, 0.2]}}
    group = zarr.open_group(str(path), mode="w")
    group.attrs.update(attrs or {})
    for name, spec in sources.items():
        source = group.create_group(name)
        times = np.asarray(spec["times"], dtype=np.float64)
        source.create_array("capture_time", data=times)
        if spec.get("receive_time", True):
            source.create_array("receive_time", data=times + 0.01)
        if spec.get("sequence"):
            source.create_array("source_sequence", data=np.arange(times.size, dtype=np.int64))
        if spec.get("field"):
            source.create_array(spec["field"], data=np.zeros(times.size, dtype=np.float32))
    for name in video:
        (path / f"{name}.mp4").write_bytes(b"not decoded")
    return path


class Recorder:
    """Records which process ran on which episode, in order, and lets tests hook a process body."""

    def __init__(self) -> None:
        """Start with no calls and no hooks."""
        self.calls: list[tuple[str, str]] = []
        self.hooks: dict[str, Callable[[JobContext], None]] = {}

    def count(self, process: str) -> int:
        """How many times the process body ran."""
        return sum(1 for p, _ in self.calls if p == process)


def _body(recorder: Recorder, name: str) -> Callable[[JobContext], ProcessResult]:
    """A process body that records itself, runs its hook, reads its inputs and writes one payload."""

    def run(context: JobContext) -> ProcessResult:
        recorder.calls.append((name, context.episode.episode_id))
        hook = recorder.hooks.get(name)
        if hook is not None:
            hook(context)
        seen = {dep: handle.payload(f"{dep}.txt").read_text() for dep, handle in context.inputs.items()}
        (context.output_dir / f"{name}.txt").write_text(f"{name}:{dict(context.options)}:{sorted(seen)}")
        return ProcessResult((Payload(f"{name}.txt", "text"),), coverage={"n": 1}, metadata={"seen": seen})

    return run


def _lacks_video(episode: Any) -> str | None:
    """Unavailable reason for an episode with no video file."""
    return None if any(episode.path.glob("*.mp4")) else "no video recorded"


def make_registry(recorder: Recorder, revisions: dict[str, str] | None = None) -> Registry:
    """base <- mid <- top, plus video <- after_video (video needs an .mp4), and an unrelated solo."""
    rev = revisions or {}

    def define(name: str, **kwargs: Any) -> ProcessDefinition:
        """One fake process with a recording body."""
        return ProcessDefinition(
            name=name,
            revision=rev.get(name, f"{name}-1"),
            schema=f"{name}-v1",
            run=_body(recorder, name),
            description=f"fake {name}",
            outputs=("text",),
            **kwargs,
        )

    return Registry(
        (
            define("base", options={"scale": 1}),
            define("mid", requires=("base",), options={"mode": "a", "flag": False, "ratio": 1.0}),
            define("top", requires=("mid",)),
            define("video", criterion_inputs=_lacks_video),
            define("after_video", requires=("video",)),
            define("solo"),
        )
    )


class FakeStream(io.StringIO):
    """A text stream that reports whether it is a terminal."""

    def __init__(self, tty: bool) -> None:
        """Choose tty or not."""
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        """Whether this pretends to be a terminal."""
        return self._tty


class Clock:
    """A manually advanced clock."""

    def __init__(self) -> None:
        """Start at zero."""
        self.now = 0.0

    def __call__(self) -> float:
        """The current fake time."""
        return self.now


def quiet_progress() -> Progress:
    """A progress display that writes to a throwaway stream."""
    return Progress(FakeStream(False))
