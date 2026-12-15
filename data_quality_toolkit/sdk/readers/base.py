# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The evidence a criterion may ask of an episode, with the basis of every time it is given."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ...human1m.acquisition import CameraTiming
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


#: The kinds of evidence a criterion can declare it needs, as ``compute.evidence``: the delivered observation
#: timestamps, and the per-camera acquisition timing summary. A criterion that declares nothing gets the delivered
#: timestamps only, so damaged acquisition evidence cannot affect a criterion that never asked for it.
EVIDENCE_TIMESTAMPS = "timestamps"
EVIDENCE_CAMERA_TIMING = "camera_timing"
ALL_EVIDENCE = frozenset({EVIDENCE_TIMESTAMPS, EVIDENCE_CAMERA_TIMING})
DEFAULT_EVIDENCE = frozenset({EVIDENCE_TIMESTAMPS})


@dataclass
class EpisodeData:
    """The evidence of one episode a timing criterion needs.

    ``timestamps`` maps each delivered stream to its row times in delivered order and ``bases`` says what each
    stream's times mean. ``camera_timing`` maps an original camera's source name to its acquisition summary (sample
    count, first and last capture time, basis); it is empty unless the delivery carries that evidence. Only the
    evidence a criterion declares (see ``EVIDENCE_*``) is read, so the others are left empty.
    """

    ref: EpisodeRef
    timestamps: dict[str, np.ndarray]
    bases: dict[str, dict[str, Any]] = field(default_factory=dict)
    camera_timing: dict[str, CameraTiming] = field(default_factory=dict)
