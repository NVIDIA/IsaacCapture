# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The format-neutral reader contract: what a criterion may ask of an episode, whatever its storage."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from ..refs import EpisodeRef

#: How the capture timestamps every reader returns are to be read: one verified basis shared by all streams.
CAPTURE_TIME_BASIS = {
    "field": "capture_time",
    "unit": "s",
    "clock": "recording",
    "provenance": "measured_at_capture",
}


@dataclass(frozen=True)
class RecordedConfig:
    """What a recorded configuration sidecar declares about the episode's cameras."""

    #: The sidecar's location relative to the episode directory, and the SHA-256 of the bytes that were read.
    path: str
    sha256: str
    #: Video source names in declared order, and each source's configured rate in Hz where one is declared.
    cameras: tuple[str, ...]
    rates: dict[str, float]


@dataclass
class EpisodeData:
    """The evidence of one episode a timing criterion needs, in recorded order.

    ``timestamps`` maps each stream name to its timestamps in the order the samples were recorded, and
    ``fields`` names the stored array each came from (``capture_time``, or ``receive_time`` when a stream has no
    capture time). ``time_basis`` says what the capture timestamps mean.
    """

    ref: EpisodeRef
    timestamps: dict[str, np.ndarray]
    fields: dict[str, str] = field(default_factory=dict)
    recorded_config: RecordedConfig | None = None
    time_basis: dict[str, Any] = field(default_factory=lambda: dict(CAPTURE_TIME_BASIS))


class Reader(Protocol):
    """Opens episodes of one storage format. Readers own paths, field mappings and version negotiation."""

    #: Stable id stored in every ``EpisodeRef`` and result.
    id: str
    #: Changes whenever the reader's mapping of storage to ``EpisodeData`` changes; part of every cache key.
    revision: str

    def open(self, ref: EpisodeRef) -> EpisodeData:
        """Read the episode, raising ``EvidenceUnavailable`` when it cannot be read."""
        ...
