# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The reader for native saved episodes: a Zarr group with one subgroup per recorded stream."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import yaml
import zarr

from ..discovery import SIDECAR_CONFIG
from ..errors import EvidenceUnavailable
from ..refs import EpisodeRef
from .base import EpisodeData, RecordedConfig

#: Stored arrays that carry a stream's timestamps, in order of preference.
_TIME_FIELDS = ("capture_time", "receive_time")


class NativeReader:
    """Reads each stream's ``capture_time`` array, or ``receive_time`` when it has none; no video is opened."""

    id = "native"
    revision = "native-3"

    def open(self, ref: EpisodeRef) -> EpisodeData:
        """The timestamps of every stream, in recorded order."""
        try:
            group = zarr.open_group(str(ref.path), mode="r")
            timestamps: dict[str, np.ndarray] = {}
            fields: dict[str, str] = {}
            for name, child in sorted(group.groups()):
                field = next((f for f in _TIME_FIELDS if f in child), None)
                if field is not None:
                    timestamps[name] = np.asarray(child[field][:], dtype=np.float64)
                    fields[name] = field
        except Exception as exc:  # noqa: BLE001 -- any storage failure is missing evidence, not a bug in a criterion
            raise EvidenceUnavailable(f"episode cannot be read: {exc}") from exc
        if not timestamps:
            raise EvidenceUnavailable("the episode has no stream with timestamps")
        return EpisodeData(ref, timestamps, fields, _recorded_config(ref.path))


def _recorded_config(episode: Path) -> RecordedConfig | None:
    """The camera declarations of the recorded configuration inside or beside the episode, if there is one.

    A sidecar that cannot be parsed, or that declares no video sources, is treated as absent: its only role is to
    supply camera names and rates the profile did not.
    """
    for directory, label in ((episode, SIDECAR_CONFIG), (episode.parent, f"../{SIDECAR_CONFIG}")):
        path = directory / SIDECAR_CONFIG
        if not path.is_file():
            continue
        try:
            raw = path.read_bytes()
            data = yaml.safe_load(raw)
            default = (data.get("recording") or {}).get("record_fps")
            sources = [s for s in data.get("video_sources") or [] if isinstance(s, dict) and s.get("name")]
        except (OSError, yaml.YAMLError, AttributeError, TypeError):
            return None
        rates = {}
        for source in sources:
            rate = source.get("record_fps", default)
            if isinstance(rate, int | float) and not isinstance(rate, bool) and rate > 0:
                rates[str(source["name"])] = float(rate)
        if sources:
            return RecordedConfig(
                label, hashlib.sha256(raw).hexdigest(), tuple(str(s["name"]) for s in sources), rates
            )
        return None
    return None
