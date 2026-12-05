# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""``inventory``: what an episode contains, read without decoding any video.

Every later process starts from this record: which sources exist, how many rows each has over what span, which
cameras have a video file and which optional per-row evidence (source sequences) the recorder stored.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import zarr

from ..registry import JobContext, Payload, ProcessDefinition, ProcessResult, ProcessUnavailable

#: Per-row arrays every source has; everything else is the source's own fields.
_ROW_ARRAYS = ("capture_time", "receive_time", "source_sequence")


def _source_record(group: zarr.Group, name: str, has_video: bool) -> dict[str, Any]:
    """Row count, time span and optional-evidence flags of one source group."""
    source = group[name]
    capture = np.asarray(source["capture_time"][:], dtype=np.float64)
    rows = int(capture.shape[0])
    finite = capture[np.isfinite(capture)]
    return {
        "rows": rows,
        "first_capture_time": float(finite[0]) if finite.size else None,
        "last_capture_time": float(finite[-1]) if finite.size else None,
        "earliest_capture_time": float(finite.min()) if finite.size else None,
        "latest_capture_time": float(finite.max()) if finite.size else None,
        "monotonic": bool(np.all(np.diff(capture) >= 0)) if rows > 1 else True,
        "has_receive_time": "receive_time" in source,
        # None of these means the recording does not say: it is not a statement that nothing was lost.
        "has_source_sequence": "source_sequence" in source,
        "has_video": has_video,
        "fields": sorted(n for n, _ in source.arrays() if n not in _ROW_ARRAYS),
    }


def _run(context: JobContext) -> ProcessResult:
    """Write ``inventory.json`` for the episode."""
    path = context.episode.path
    try:
        group = zarr.open_group(str(path), mode="r")
    except Exception as exc:  # noqa: BLE001 -- an unreadable group is missing evidence, not a bug in this process
        raise ProcessUnavailable(f"episode cannot be opened: {exc}") from exc
    sources = {}
    for name, _ in sorted(group.groups()):
        if "capture_time" in group[name]:
            sources[name] = _source_record(group, name, (path / f"{name}.mp4").is_file())
    spans = [
        (s["earliest_capture_time"], s["latest_capture_time"])
        for s in sources.values()
        if s["earliest_capture_time"] is not None
    ]
    duration = (max(e for _, e in spans) - min(b for b, _ in spans)) if spans else 0.0
    inventory = {
        "episode_id": context.episode.episode_id,
        "sources": sources,
        "duration_seconds": duration,
        "attributes": {k: v for k, v in dict(group.attrs).items() if isinstance(v, str | int | float | bool)},
    }
    (context.output_dir / "inventory.json").write_text(json.dumps(inventory, indent=2, sort_keys=True))
    return ProcessResult(
        (Payload("inventory.json", "inventory"),),
        coverage={"duration_seconds": duration, "sources": len(sources)},
    )


INVENTORY = ProcessDefinition(
    name="inventory",
    revision="inventory-1",
    schema="inventory-v1",
    run=_run,
    description="Sources, row counts, time spans and optional evidence an episode stores; reads no video.",
    outputs=("inventory",),
)
