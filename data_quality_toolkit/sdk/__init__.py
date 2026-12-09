# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Isaac Capture Data Quality SDK: evaluate saved episodes with criteria and gates.

Open a dataset with ``open_dataset``, pick a criterion or gate with ``get_criterion`` or ``get_gate``,
and ``await`` its ``run`` for an episode id or a shard id. See the package README for a runnable quick
start and each entry
point's inputs, results and errors.
"""

from __future__ import annotations

from typing import Any

from .conversion import convert_episode_to_lerobot
from .criteria import CRITERIA, register_criterion
from .dataset import Criterion, Dataset, Gate, open_dataset
from .descriptors import CriterionDescriptor, GateDescriptor, MetricSpec
from .errors import EvidenceUnavailable, SdkError, ValidationError
from .gates import GATES, register_gate
from .profile import Profile, StreamProfile
from .results import gate_result


def list_criteria() -> list[dict[str, Any]]:
    """Every installed criterion's descriptor, including its result schema, without opening any episode."""
    return [descriptor.to_json() for _, (descriptor, _) in sorted(CRITERIA.items())]


def list_gates() -> list[dict[str, Any]]:
    """Every installed gate's descriptor, without opening any episode."""
    return [descriptor.to_json() for _, (descriptor, _) in sorted(GATES.items())]


__all__ = [
    "convert_episode_to_lerobot",
    "Criterion",
    "CriterionDescriptor",
    "Dataset",
    "EvidenceUnavailable",
    "MetricSpec",
    "Profile",
    "SdkError",
    "StreamProfile",
    "Gate",
    "GateDescriptor",
    "ValidationError",
    "list_criteria",
    "list_gates",
    "open_dataset",
    "register_criterion",
    "register_gate",
    "gate_result",
]
