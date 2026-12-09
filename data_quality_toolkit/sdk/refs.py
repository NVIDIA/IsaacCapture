# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The read-only reference to one logical episode that selection resolves to."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EpisodeRef:
    """One logical episode: its stable id, where its reader finds it and a fingerprint of its source files.

    The first three fields are the identity a batch run freezes. ``reader`` names the format reader that opens
    the locator (``path``) and ``shard_id`` is set only for episodes discovered inside a named shard.
    """

    episode_id: str
    path: Path
    revision: str
    reader: str = "native"
    shard_id: str | None = None

    def to_json(self) -> dict[str, Any]:
        """The record stored in a run manifest."""
        record: dict[str, Any] = {
            "episode_id": self.episode_id,
            "path": str(self.path),
            "revision": self.revision,
            "reader": self.reader,
        }
        if self.shard_id is not None:
            record["shard_id"] = self.shard_id
        return record

    @classmethod
    def from_json(cls, record: dict[str, Any]) -> EpisodeRef:
        """Rebuild a reference from a run manifest record."""
        return cls(
            record["episode_id"],
            Path(record["path"]),
            record["revision"],
            record.get("reader", "native"),
            record.get("shard_id"),
        )
