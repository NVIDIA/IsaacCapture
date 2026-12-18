# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The gates this release ships, by id."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from ..config import GATE_SETTINGS, GateSettings, register_gate_settings
from ..criteria import CRITERIA
from ..descriptors import GateDescriptor
from ..profile import Profile
from . import joint_quality, real_data, timing

#: id -> (descriptor, gate rule). A gate rule is a pure function of the member results and the profile.
GATES: dict[str, tuple[GateDescriptor, Callable[[Mapping[str, dict[str, Any]], Profile], dict[str, Any]]]] = {
    timing.DESCRIPTOR.id: (timing.DESCRIPTOR, timing.score),
    real_data.DESCRIPTOR.id: (real_data.DESCRIPTOR, real_data.score),
    joint_quality.DESCRIPTOR.id: (joint_quality.DESCRIPTOR, joint_quality.score),
}


register_gate_settings(timing.DESCRIPTOR.id, timing.SETTINGS)
register_gate_settings(joint_quality.DESCRIPTOR.id, joint_quality.SETTINGS)


def register_gate(
    descriptor: GateDescriptor,
    gate_rule: Callable[[Mapping[str, dict[str, Any]], Profile], dict[str, Any]],
    settings: GateSettings | None = None,
) -> None:
    """Add a gate whose members are registered criteria at the pinned versions. Duplicate ids are refused.

    ``settings`` says how the gate's configuration file is validated; without it the gate has no settings and
    its file may only hold the common keys.
    """
    if descriptor.id in GATES:
        raise ValueError(f"gate {descriptor.id!r} is already registered")
    for criterion_id, version in descriptor.members.items():
        if criterion_id not in CRITERIA or CRITERIA[criterion_id][0].version != version:
            raise ValueError(f"gate {descriptor.id!r} pins {criterion_id} {version}, which is not registered")
    GATES[descriptor.id] = (descriptor, gate_rule)
    GATE_SETTINGS[descriptor.id] = settings or GateSettings()
