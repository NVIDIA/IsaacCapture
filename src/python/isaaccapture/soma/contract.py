# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared SOMA transport conventions and reference-relative evaluation."""

from typing import Any

import numpy as np

from isaaccapture.schema import SomaBodyJoint, SomaHandJoint


SOMA_REFERENCE_VERSION = "v0.3.1"

# Wrist is self-parented. Each finger starts at the wrist and forms a chain.
_HAND_PARENT_IDS = tuple(
    0 if i in (0, 1, 5, 10, 15, 20) else i - 1
    for i in range(int(SomaHandJoint.NUM_JOINTS))
)


def _normalized(name: Any) -> str:
    return str(name).replace("_", "").upper()


def _joint_names(joint_type) -> tuple[str, ...]:
    return tuple(
        _normalized(joint_type(i).name) for i in range(int(joint_type.NUM_JOINTS))
    )


def to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _resolve_reference(layer: Any, joint_count: int, label: str) -> Any:
    output_unit = getattr(layer, "output_unit", None)
    if getattr(output_unit, "meters_per_unit", None) != 1.0:
        raise ValueError(f"{label} must use meters")
    resolver = getattr(layer, "get_reference_pose", None)
    if not callable(resolver):
        raise ValueError(f"{label} does not expose reference-pose selection")
    try:
        reference = resolver(version=SOMA_REFERENCE_VERSION)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"{label} is incompatible with the SOMA {SOMA_REFERENCE_VERSION} reference"
        ) from error
    if tuple(reference.shape) not in ((joint_count, 3, 3), (joint_count, 4, 4)):
        raise ValueError(f"{label} returned an incompatible reference pose")
    return reference


def resolve_soma_body_contract(layer: Any) -> Any:
    """Validate body semantics and return the explicit transport reference."""

    actual_names = tuple(_normalized(name) for name in layer.public_joint_names)
    expected_names = ("ROOT", *_joint_names(SomaBodyJoint))
    if actual_names != expected_names:
        raise ValueError("SOMA body joint order differs from the transport contract")

    parent_ids = to_numpy(layer.output_joint_parent_ids).astype(np.int64)
    if parent_ids.shape != (78,) or any(
        parent < 0 or parent >= child for child, parent in enumerate(parent_ids[1:], 1)
    ):
        raise ValueError("SOMA body hierarchy is incompatible with the transport")

    # The public resolver also rejects an incompatible public name or hierarchy
    # mapping before returning the selected reference.
    return _resolve_reference(layer, 78, "SOMA body layer")


def resolve_soma_hand_contract(layer: Any, expected_hand_type: str) -> Any:
    """Validate hand semantics and return the explicit transport reference."""

    hand_type = getattr(layer, "hand_type", None)
    if hand_type != expected_hand_type:
        raise ValueError(
            f"SOMA hand layer side {hand_type!r} does not match {expected_hand_type!r}"
        )

    prefix = _normalized(f"{hand_type}Hand")
    actual_names = []
    for index, name in enumerate(layer.rig_data["joint_names"]):
        normalized = _normalized(name).removeprefix(prefix)
        actual_names.append("WRIST" if index == 0 and not normalized else normalized)
    if tuple(actual_names) != _joint_names(SomaHandJoint):
        raise ValueError("SOMA hand joint order differs from the transport contract")

    parents = to_numpy(layer.joint_parent_ids)
    if parents.dtype.kind not in "iu" or not np.array_equal(parents, _HAND_PARENT_IDS):
        raise ValueError("SOMA hand hierarchy differs from the transport contract")

    return _resolve_reference(layer, 25, "SOMA hand layer")


def pose_hand(layer, rotations, translation_m, reference_pose, *, fk_only: bool):
    """Evaluate batched reference-relative rotations in meters on a prepared hand."""
    return layer.pose(
        rotations,
        global_translation=translation_m,
        pose2rot=False,
        fk_only=fk_only,
        apply_correctives=False,
        reference_pose=reference_pose,
    )
