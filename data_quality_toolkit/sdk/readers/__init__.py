# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Format readers, by the id an episode reference carries."""

from __future__ import annotations

from ..errors import ValidationError
from ..refs import EpisodeRef
from .base import EpisodeData, Reader
from .native import NativeReader

#: The readers this release ships, keyed by id.
READERS: dict[str, Reader] = {NativeReader.id: NativeReader()}


def reader_for(ref: EpisodeRef) -> Reader:
    """The reader a reference names, or a validation error for a format this SDK does not ship."""
    try:
        return READERS[ref.reader]
    except KeyError:
        raise ValidationError(
            f"episode {ref.episode_id!r} needs reader {ref.reader!r}, which is not available"
        ) from None


__all__ = ["EpisodeData", "NativeReader", "READERS", "Reader", "reader_for"]
