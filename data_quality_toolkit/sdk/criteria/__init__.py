# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The criteria this release ships, by id."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..descriptors import CriterionDescriptor
from ..profile import Profile
from ..readers.base import EpisodeData
from . import joint_quality, minimum_camera_rate, no_mock_data, timestamp_integrity

#: id -> (descriptor, compute). ``compute`` is a pure function of the episode's data and the profile.
CRITERIA: dict[str, tuple[CriterionDescriptor, Callable[[EpisodeData, Profile], dict[str, Any]]]] = {
    timestamp_integrity.DESCRIPTOR.id: (timestamp_integrity.DESCRIPTOR, timestamp_integrity.compute),
    minimum_camera_rate.DESCRIPTOR.id: (minimum_camera_rate.DESCRIPTOR, minimum_camera_rate.compute),
    no_mock_data.DESCRIPTOR.id: (no_mock_data.DESCRIPTOR, no_mock_data.compute),
    **joint_quality.MEMBERS,
}


def register_criterion(
    descriptor: CriterionDescriptor, compute: Callable[[EpisodeData, Profile], dict[str, Any]]
) -> None:
    """Add a criterion to the catalog; ``compute`` returns a result's outcome fields. Duplicate ids are refused."""
    if descriptor.id in CRITERIA:
        raise ValueError(f"criterion {descriptor.id!r} is already registered")
    CRITERIA[descriptor.id] = (descriptor, compute)
