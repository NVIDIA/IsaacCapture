# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The evidence a criterion may ask of an episode, with the basis of every time it is given."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..refs import EpisodeRef

#: What the delivered per-row ``timestamp`` means: the time the delivery assigns to each observation row, in
#: seconds. It is not evidence of when a sensor sampled, so no acquisition criterion may use it.
DELIVERED_TIME_BASIS = {
    "field": "timestamp",
    "unit": "s",
    "clock": "delivered",
    "provenance": "delivered_observation",
    "scope": "delivered",
}


#: The delivered stream every Human-1M episode has: one time per observation row.
OBSERVATION_STREAM = "observation"
#: The streams ``timestamp_integrity`` judges. Profile streams outside this set are acquisition sources, which
#: ``minimum_camera_rate`` owns; a missing one is never a gap in the delivered timestamps.
DELIVERED_STREAMS = frozenset({OBSERVATION_STREAM})


@dataclass
class EpisodeData:
    """The evidence of one episode a timing criterion needs.

    ``timestamps`` maps each delivered stream to its row times in delivered order and ``bases`` says what each
    stream's times mean. ``acquisition`` maps a source name to times measured at the source with its own
    ``acquisition_bases``; it is empty unless the delivery carries original acquisition evidence.
    """

    ref: EpisodeRef
    timestamps: dict[str, np.ndarray]
    bases: dict[str, dict[str, Any]] = field(default_factory=dict)
    acquisition: dict[str, np.ndarray] = field(default_factory=dict)
    acquisition_bases: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Whether the episode's shard records that it holds mock data; a shard without the entry holds none.
    mock_data: bool = False
