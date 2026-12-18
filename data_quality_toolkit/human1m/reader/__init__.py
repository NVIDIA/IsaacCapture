# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read Human-1M v1.7.1 (LeRobot v3.0) shards on the CPU with NumPy and Arrow.

``open_shard(path)`` opens one shard, ``discover_shards(delivery)`` finds the shards of a delivery. See
``README.md`` for a runnable example. Importing this package imports neither a decoder nor any other
capture or scoring code."""

from ._columns import Field
from .discover import discover_episodes, discover_shards
from .episode import Episode, VideoRef
from .errors import (
    AcquisitionError,
    AmbiguousIdentityError,
    MediaError,
    ReaderError,
    ShardFormatError,
    StaleReferenceError,
    UnsupportedVersionError,
)
from .shard import EpisodeRef, Shard, open_shard

__all__ = [
    "AcquisitionError",
    "AmbiguousIdentityError",
    "Episode",
    "EpisodeRef",
    "Field",
    "MediaError",
    "ReaderError",
    "Shard",
    "ShardFormatError",
    "StaleReferenceError",
    "UnsupportedVersionError",
    "VideoRef",
    "discover_episodes",
    "discover_shards",
    "open_shard",
]
