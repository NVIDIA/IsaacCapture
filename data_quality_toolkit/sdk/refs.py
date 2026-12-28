# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The read-only reference to one logical episode that selection resolves to."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from ..human1m import reader

#: The one episode format the benchmark reads; recorded in every manifest and result as provenance.
HUMAN1M = "human1m"


@dataclass(frozen=True)
class EpisodeRef:
    """One Human-1M episode: the reader's frozen reference to it and the shard id it was discovered under.

    The locator carries the shard path, the shard revision and the episode's row bounds; a worker reopens exactly
    that locator, and a shard that no longer matches it is stale. Several references may share a shard path.

    A run manifest record needs ``reader`` (``"human1m"``), ``shard_id`` and ``locator`` (the reader reference as
    a JSON object). ``episode_id``, ``path`` and ``revision`` are derived from the locator and written for
    readers of the manifest only."""

    locator: reader.EpisodeRef
    shard_id: str

    @property
    def reader(self) -> str:
        """The format reader's id."""
        return HUMAN1M

    @property
    def path(self) -> Path:
        """The shard directory."""
        return Path(self.locator.shard)

    @property
    def episode_id(self) -> str:
        """The delivery's ``episode_id``; a shard without one falls back to its shard id and episode index."""
        return self.locator.episode_id or f"{self.shard_id}#{self.locator.episode_index}"

    @cached_property
    def revision(self) -> str:
        """A fingerprint of the shard revision (metadata, dictionaries, data and video files) and the row bounds.

        A changed file, table or locator gives a new revision, so no cached result is reused."""
        return hashlib.sha256(json.dumps(self.locator.to_dict(), sort_keys=True).encode()).hexdigest()[:16]

    def to_json(self) -> dict[str, Any]:
        """The record stored in a run manifest."""
        return {
            "episode_id": self.episode_id,
            "path": str(self.path),
            "revision": self.revision,
            "reader": HUMAN1M,
            "shard_id": self.shard_id,
            "locator": self.locator.to_dict(),
        }

    @classmethod
    def from_json(cls, record: dict[str, Any]) -> EpisodeRef:
        """Rebuild a reference from a run manifest record, or raise ``ValueError`` for an unsupported one."""
        locator, shard_id = record.get("locator"), record.get("shard_id")
        if record.get("reader") != HUMAN1M or not isinstance(locator, dict) or not isinstance(shard_id, str):
            raise ValueError(
                f"episode {record.get('episode_id')!r} is not a Human-1M reference; the benchmark reads Human-1M "
                "only, so convert native recordings with egocap-to-human1m and plan a new run"
            )
        try:
            parsed = reader.EpisodeRef.from_dict(locator)
        except reader.ReaderError as exc:
            raise ValueError(f"episode {record.get('episode_id')!r} has an unusable locator: {exc}") from exc
        texts, counts = (parsed.shard, parsed.revision), (parsed.episode_index, parsed.frame_count)
        counts += (parsed.data_chunk, parsed.data_file, parsed.dataset_from, parsed.dataset_to)
        if not (
            all(isinstance(v, str) for v in texts)
            and all(isinstance(v, int) and not isinstance(v, bool) for v in counts)
            and isinstance(parsed.episode_id, str | None)
        ):
            raise ValueError(f"episode {record.get('episode_id')!r} has a locator with wrongly typed fields")
        return cls(parsed, shard_id)
