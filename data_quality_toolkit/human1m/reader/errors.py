# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Errors the Human-1M reader raises. Each names the shard and, where known, the episode, view and range."""

from __future__ import annotations


class ReaderError(Exception):
    """Base of the reader's errors; ``location`` names where the problem is."""

    def __init__(self, message: str, **location: object) -> None:
        self.location = {k: v for k, v in location.items() if v is not None}
        where = ", ".join(f"{k}={v}" for k, v in self.location.items())
        super().__init__(f"{message} ({where})" if where else message)


class UnsupportedVersionError(ReaderError):
    """The shard declares a codebase, data format or extension version this reader does not support."""


class ShardFormatError(ReaderError):
    """A shard file is missing, unreadable or disagrees with its own metadata."""


class AmbiguousIdentityError(ReaderError):
    """Two episodes of the selected shard or delivery claim the same identity."""


class StaleReferenceError(ReaderError):
    """An episode reference no longer matches the shard it was taken from."""


class MediaError(ReaderError):
    """A video file is missing, damaged or ambiguous in its timing, or the optional decoder is not installed."""


class AcquisitionError(ReaderError):
    """The optional acquisition evidence of a shard is damaged or names an episode the shard does not have."""
