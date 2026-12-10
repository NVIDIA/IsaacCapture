# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The reader for delivered LeRobot episodes: the action row timestamps; no video is decoded."""

from __future__ import annotations

import numpy as np

from ..errors import EvidenceUnavailable
from ..refs import EpisodeRef
from .base import EpisodeData


class LeRobotReader:
    """Reads the ``timestamp`` column of a delivered dataset's rows as one ``action`` stream."""

    id = "lerobot"
    revision = "lerobot-1"

    def open(self, ref: EpisodeRef) -> EpisodeData:
        """The row timestamps of the delivered episode."""
        from ..conversion.lerobot import read_delivered

        delivered = read_delivered(ref.path)
        if not np.all(np.isfinite(delivered.times)):
            raise EvidenceUnavailable("delivered row timestamps are not finite")
        return EpisodeData(
            ref,
            {"action": delivered.times},
            {"action": "timestamp"},
            None,
            {"field": "timestamp", "unit": "s", "clock": "delivered_rows", "provenance": "delivered_export"},
        )
