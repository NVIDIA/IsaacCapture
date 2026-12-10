# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Format readers, by the id an episode reference carries."""

from __future__ import annotations

from .base import EpisodeData, Reader
from .lerobot import LeRobotReader
from .native import NativeReader

#: The readers this release ships, keyed by id.
READERS: dict[str, Reader] = {NativeReader.id: NativeReader(), LeRobotReader.id: LeRobotReader()}

__all__ = ["EpisodeData", "LeRobotReader", "NativeReader", "READERS", "Reader"]
