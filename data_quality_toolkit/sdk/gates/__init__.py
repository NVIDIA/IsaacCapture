# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The gates this release ships, by id."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from ..criteria import CRITERIA
from ..descriptors import GateDescriptor
from ..profile import Profile
from . import joint_quality, timing

#: id -> (descriptor, gate rule). A gate rule is a pure function of the member results and the profile.
GATES: dict[str, tuple[GateDescriptor, Callable[[Mapping[str, dict[str, Any]], Profile], dict[str, Any]]]] = {
    timing.DESCRIPTOR.id: (timing.DESCRIPTOR, timing.score),
    joint_quality.DESCRIPTOR.id: (joint_quality.DESCRIPTOR, joint_quality.score),
}


def register_gate(
    descriptor: GateDescriptor, gate_rule: Callable[[Mapping[str, dict[str, Any]], Profile], dict[str, Any]]
) -> None:
    """Add a gate whose members are registered criteria at the pinned versions. Duplicate ids are refused."""
    if descriptor.id in GATES:
        raise ValueError(f"gate {descriptor.id!r} is already registered")
    for criterion_id, version in descriptor.members.items():
        if criterion_id not in CRITERIA or CRITERIA[criterion_id][0].version != version:
            raise ValueError(f"gate {descriptor.id!r} pins {criterion_id} {version}, which is not registered")
    GATES[descriptor.id] = (descriptor, gate_rule)
