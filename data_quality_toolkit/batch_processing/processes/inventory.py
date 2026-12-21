# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""``inventory``: what a Human-1M episode contains, read without opening any video.

Every later process starts from this record: the episode's length and delivered time span, the observation fields
and which of them it declares unavailable, and where each camera view's video segment lives.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from ...sdk.errors import EvidenceUnavailable
from ...sdk.readers.human1m import open_episode
from ..registry import JobContext, Payload, ProcessDefinition, ProcessResult, ProcessUnavailable


def _json_safe(value: Any) -> Any:
    """A JSON-serializable copy of an episode-table value."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    return value


def _run(context: JobContext) -> ProcessResult:
    """Write ``inventory.json`` for the episode."""
    try:
        with open_episode(context.episode, context.shards) as episode:
            times = np.asarray(episode.read(observations=["timestamp"])["timestamp"], dtype=np.float64)
            views = {
                name: {
                    "segment_start_s": view.start_s,
                    "segment_end_s": view.end_s,
                    "frame_count": view.frame_count,
                    "width": view.width,
                    "height": view.height,
                    "fps": view.fps,
                    "codec": view.codec,
                }
                for name, view in episode.videos.items()
            }
            finite = times[np.isfinite(times)]
            inventory = {
                "episode_id": context.episode.episode_id,
                "frame_count": episode.frame_count,
                "views": views,
                "observations": sorted(episode.observations),
                "unavailable_fields": sorted(episode.unavailable),
                "delivered_time": {
                    "first": float(finite[0]) if finite.size else None,
                    "last": float(finite[-1]) if finite.size else None,
                    "min": float(finite.min()) if finite.size else None,
                    "max": float(finite.max()) if finite.size else None,
                    "monotonic": bool(np.all(np.diff(times) >= 0)) if times.size > 1 else True,
                },
                "metadata": _json_safe(episode.metadata),
            }
    except EvidenceUnavailable as exc:
        raise ProcessUnavailable(str(exc)) from exc
    delivered = inventory["delivered_time"]
    duration = delivered["max"] - delivered["min"] if delivered["min"] is not None else 0.0
    inventory["duration_seconds"] = duration
    (context.output_dir / "inventory.json").write_text(json.dumps(inventory, indent=2, sort_keys=True))
    return ProcessResult(
        (Payload("inventory.json", "inventory"),),
        coverage={"duration_seconds": duration, "views": len(views), "frames": inventory["frame_count"]},
    )


INVENTORY = ProcessDefinition(
    name="inventory",
    revision="inventory-3",
    schema="inventory-v3",
    run=_run,
    description="Length, delivered time span, observation fields, unavailable fields and video segments of a "
    "Human-1M episode; reads no video.",
    outputs=("inventory",),
)
