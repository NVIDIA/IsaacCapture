# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Value checks: what a field, a frame and an episode's descriptive values must satisfy."""

from __future__ import annotations

import copy
import math
import numbers
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .. import data_sources, schema


@dataclass(frozen=True)
class Issue:
    """A finding before it is located: the writer adds destination, episode and frame."""

    code: str
    message: str
    severity: str = "warning"
    effect: str = "continues"
    phase: str = "declaration"
    field: str | None = None
    video_id: str | None = None
    observed: Any = None
    expected: Any = None
    unit: str | None = None


def is_int(value: Any) -> bool:
    """An integer that is not a bool (NumPy integers included)."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def is_real(value: Any) -> bool:
    """A real number that is not a bool."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


class WriterError(ValueError):
    """Base of the errors the writer raises. Validation outcomes are never raised: they are findings."""


class UsageError(WriterError):
    """Misuse of the API: an invalid configuration or argument, a call in the wrong order or on a
    closed or finished handle, or a call from a thread that may not make it."""


class Refused(Exception):
    """Internal: unwinds a public call after its ``input_rejected`` finding was raised; never escapes the API."""


def is_rigid(matrix: np.ndarray) -> bool:
    """A finite 4x4 with an orthonormal, right-handed rotation block and bottom row [0, 0, 0, 1]."""
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        return False
    rot = matrix[:3, :3]
    return bool(
        np.allclose(rot @ rot.T, np.eye(3), atol=1e-4)
        and np.isclose(np.linalg.det(rot), 1.0, atol=1e-4)
        and np.allclose(matrix[3], [0, 0, 0, 1])
    )


def field_spec(name: str, declared: Mapping[str, Any]) -> tuple[tuple[int, ...], str] | None:
    """``(value shape, kind)`` of an accepted observation field, or None when the name is unknown."""
    for col in schema.SUPPLIED_COLUMNS:
        if col.name == name:
            shape = _shape_of(name)
            return shape, "mask" if name.endswith("_hand_mask") else "plain"
    if name in declared and declared[name].get("per_frame"):
        return (4, 4), "rigid"
    return None


def _shape_of(name: str) -> tuple[int, ...]:
    if name.endswith("_cam_rotation"):
        return (schema.HAND_JOINTS, 4)
    if name.endswith("_cam"):
        return (schema.HAND_JOINTS, 3)
    if name == "observation.state.camera_position":
        return (3,)
    if name == "observation.state.camera_rotation":
        return (4,)
    return ()


def shape_evidence(name: Any, value: Any, declared: Mapping[str, Any]) -> dict[str, Any]:
    """``observed``/``expected`` shape and ``unit`` for a value of the wrong shape, else no evidence."""
    spec = field_spec(name, declared) if isinstance(name, str) else None
    if spec is None:
        return {}
    try:
        shape = np.shape(value)
    except Exception:  # noqa: BLE001 - ragged or opaque values have no shape
        return {}
    if tuple(shape) == spec[0]:
        return {}
    return {"observed": list(shape), "expected": list(spec[0]), "unit": "shape"}


def check_value(name: str, value: Any, declared: Mapping[str, Any], *, semantic: bool = True) -> np.ndarray | str:
    """The accepted copy of ``value`` as float64/int64, or a message saying why it is refused.

    ``semantic=False`` refuses only what cannot be stored: an unknown field, a non-number or a wrong shape."""
    spec = field_spec(name, declared)
    if spec is None:
        return f"unknown observation field {name!r}"
    shape, _ = spec
    try:
        arr = np.array(value, dtype=np.float64, copy=True)
    except (TypeError, ValueError):
        return f"{name} is not numeric"
    if arr.shape != shape:
        return f"{name} must have shape {shape}, got {arr.shape}"
    problem = semantic_problem(name, arr, declared) if semantic else None
    return problem or arr


def semantic_problem(name: str, arr: np.ndarray, declared: Mapping[str, Any]) -> str | None:
    """Why the stored-shape ``arr`` is not a valid ``name`` value, or ``None``."""
    _, kind = field_spec(name, declared)  # type: ignore[misc]
    if not np.all(np.isfinite(arr)):
        return f"{name} holds a non-finite value"
    if kind == "mask" and arr not in (0, 1):
        return f"{name} must be 0 or 1"
    if name.endswith("_hand_confidence") and not 0.0 <= float(arr) <= 1.0:
        return f"{name} must be in [0, 1]"
    if name == "observation.state.camera_rotation" and not math.isclose(
        float(np.linalg.norm(arr)), 1.0, abs_tol=1e-3
    ):
        return "observation.state.camera_rotation must be a unit quaternion"
    if kind == "rigid" and not is_rigid(arr):
        return f"{name} is not a rigid 4x4 transform"
    return None


def normalize_unavailable(names: Any) -> frozenset[str]:
    """The declared unavailable fields as a set; ``UsageError`` for a non-collection or an unusable name."""
    if isinstance(names, (str, bytes)) or not hasattr(names, "__iter__"):
        raise UsageError("unavailable_fields must be a collection of field names")
    try:
        declared = list(names)
    except Exception as error:  # noqa: BLE001 - a broken iterable is a malformed argument
        raise UsageError(f"unavailable_fields cannot be read: {error}") from error
    bad = sorted({repr(n) for n in declared if not isinstance(n, str) or n not in schema.OMITTABLE_FIELDS})
    if bad:
        raise UsageError(
            f"cannot declare {', '.join(bad)} unavailable; omittable fields: {sorted(schema.OMITTABLE_FIELDS)}"
        )
    return frozenset(declared)


#: Checks that need an observation field: ``(rule code, required field kind, what is not checked)``.
_FIELD_CHECKS = (
    ("observation.invalid", "confidence", "the zero-confidence hand sentinel check"),
    ("hand.geometry_missing", "confidence", "the missing hand geometry check"),
    ("observation.invalid", "mask", "the hand mask range check"),
)
#: Checks that need a hand's geometry: ``(rule code, what is not checked, applies)``, where ``applies`` takes
#: ``(position unavailable, rotation unavailable)`` and says whether the check is lost. The field named in the
#: notice is the rotation only when it alone is unavailable.
_GEOMETRY_CHECKS = (
    ("observation.invalid", "the hand rotation and zero-confidence sentinel check", lambda p, r: p and r),
    ("observation.invalid", "the hand rotation check", lambda p, r: r and not p),
    ("observation.invalid", "the zero-confidence sentinel check on joint positions", lambda p, r: p and not r),
    ("observation.invalid", "the zero-confidence sentinel check on joint rotations", lambda p, r: r and not p),
    ("hand.geometry_missing", "the missing hand geometry check", lambda p, r: p),
    ("hand.joint_far", "the hand joint range check", lambda p, r: p),
    ("tracking.hand_liveness", "the hand liveness check", lambda p, r: p),
    ("tracking.flat_pose", "the flat hand pose check", lambda p, r: p and r),
)


#: Checks that need the camera pose: ``(rule code, what is not checked)``.
_CAMERA_CHECKS = (
    ("tracking.freeze", "the camera freeze check"),
    ("tracking.flat_pose", "the flat camera pose check"),
)
CAMERA_FIELDS = ("observation.state.camera_position", "observation.state.camera_rotation")


def skipped_checks(unavailable: frozenset[str]) -> list[tuple[str, str, str, str, str]]:
    """``(subject, source id, rule code, what is not checked, missing field)`` per check lacking an input."""
    return (
        [
            (f"the {side} hand", f"{side}_hand", code, what, f"{side}_hand_{kind}")
            for side in schema.SIDES
            for code, kind, what in _FIELD_CHECKS
            if f"{side}_hand_{kind}" in unavailable
        ]
        + [
            (
                f"the {side} hand",
                f"{side}_hand",
                code,
                what,
                f"observation.state.hand_{side}_cam_rotation"
                if rot_only
                else f"observation.state.hand_{side}_cam",
            )
            for side in schema.SIDES
            for pos, rot in [
                (
                    f"observation.state.hand_{side}_cam" in unavailable,
                    f"observation.state.hand_{side}_cam_rotation" in unavailable,
                )
            ]
            for code, what, applies in _GEOMETRY_CHECKS
            for rot_only in [rot and not pos]
            if applies(pos, rot)
        ]
        + [
            ("the camera", "camera", code, what, missing)
            for missing in [next((n for n in CAMERA_FIELDS if n in unavailable), None)]
            if missing is not None
            for code, what in _CAMERA_CHECKS
        ]
    )


def check_hand(side: str, row: Mapping[str, np.ndarray]) -> tuple[str | None, bool]:
    """``(error, far_joint)`` for one hand of a complete row: the zero-confidence sentinel and unit rotations.

    A hand whose confidence is unavailable keeps its real geometry: only a measured zero confidence implies the
    zero sentinel. Each check runs on the geometry the episode supplies: a hand with only one of position and
    rotation declared unavailable still has the other checked."""
    pos = row.get(f"observation.state.hand_{side}_cam")
    rot = row.get(f"observation.state.hand_{side}_cam_rotation")
    if pos is None and rot is None:
        return None, False  # the episode declares the hand geometry unavailable: nothing to check
    conf = float(row[f"{side}_hand_confidence"]) if f"{side}_hand_confidence" in row else None
    if conf == 0.0:
        if (pos is not None and np.any(pos != 0)) or (rot is not None and np.any(rot != 0)):
            return f"{side} hand has confidence 0 but nonzero positions or rotations", False
        return None, False
    if rot is not None and not np.allclose(np.linalg.norm(rot, axis=-1), 1.0, atol=1e-3):
        return f"{side} hand has a tracked joint with a non-unit quaternion", False
    return None, pos is not None and bool(np.any(np.linalg.norm(pos, axis=-1) > schema.MAX_JOINT_RANGE_M))


def check_metadata(metadata: Mapping[str, Any], collection: bool) -> tuple[list[Issue], list[str]]:
    """``(backfill findings, hard errors)`` for the episode metadata mapping."""
    findings: list[Issue] = []
    errors: list[str] = []
    eid = metadata.get("episode_id")
    if not isinstance(eid, str) or not eid:
        return findings, ["episode_id must be a nonempty string"]
    required = ["rig_id", "collector_id", "scene_id", "task", "scene", "environment", "country", "capture_privacy"]
    if collection:
        required.append("task_diversity_id")
    for key in required:
        if key not in metadata:
            errors.append(f"metadata lacks {key!r} (pass an explicit null when it is unavailable)")
        elif metadata[key] is None:
            findings.append(Issue(f"backfill.{key}", f"{key} is unavailable", field=key))
        elif not isinstance(metadata[key], str) or not metadata[key]:
            errors.append(f"{key} must be a nonempty string or an explicit null")
    country = metadata.get("country")
    if isinstance(country, str) and not (len(country) == 2 and country.isalpha() and country.isupper()):
        errors.append(f"country {country!r} is not an uppercase ISO 3166-1 alpha-2 code")
    privacy = metadata.get("capture_privacy")
    if isinstance(privacy, str) and privacy not in schema.CAPTURE_PRIVACY:
        errors.append(f"capture_privacy {privacy!r} is not public or private")
    env = metadata.get("environment")
    if isinstance(env, str) and not any(env.endswith(f" - {c}") for c in schema.ENVIRONMENT_CATEGORIES):
        errors.append("environment must read '<description> - <category>' with a documented category")
    return findings, errors


def _plain(value: Any) -> Any:
    """``value`` with every mapping a ``dict`` and every sequence a ``list``, so it serializes to JSON."""
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return copy.deepcopy(value)


def take_data_sources(
    value: Mapping[str, Any] | None, views: Iterable[str] | None = None
) -> dict[str, Any] | None:
    """A validated private copy of the shard's ``data_sources`` (``hands`` and ``cameras``, the cameras naming only
    ``views`` when given); ``UsageError`` if invalid."""
    if value is None:
        return None
    try:
        declared = {"version": data_sources.VERSION, **_plain(value)}
        data_sources.check(declared, writing=True, views=views)
    except (data_sources.DataSourcesError, TypeError, ValueError, copy.Error) as error:
        raise UsageError(f"data_sources: {error}") from None
    return declared
