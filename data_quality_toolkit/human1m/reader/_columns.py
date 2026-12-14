# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conversion of Arrow columns to NumPy arrays with the shapes and dtypes the reader declares."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .. import schema

_DTYPES = {"int64": np.dtype("int64"), "float32": np.dtype("float32"), "float64": np.dtype("float64")}
_STRING = np.dtype(object)
#: Fields whose value is a string, or null when the delivery has no value for it.
_NULLABLE_STRINGS = frozenset({"scene_id", "collector_id"})


@dataclass(frozen=True)
class Field:
    """One readable observation: its per-frame NumPy ``dtype`` and ``shape`` and whether it may be missing."""

    name: str
    dtype: np.dtype
    shape: tuple[int, ...]
    nullable: bool = False
    #: The feature declaration exactly as stored in ``info.json``.
    declaration: Any = None


def per_frame_shape(name: str, declared_shape: list[int]) -> tuple[int, ...]:
    """Per-frame shape of a stored feature: known flattened fields are reshaped, others keep their shape."""
    count = math.prod(declared_shape)
    if name.endswith("_cam_rotation") and count == schema.HAND_JOINTS * 4:
        return (schema.HAND_JOINTS, 4)
    if name.endswith("_cam") and count == schema.HAND_JOINTS * 3:
        return (schema.HAND_JOINTS, 3)
    if name.startswith("camera_extrinsics/") and count == 16:
        return (4, 4)
    if len(declared_shape) > 1:
        return tuple(declared_shape)
    return () if count == 1 else (count,)


def field_from_feature(name: str, feature: dict[str, Any], unavailable: frozenset[str]) -> Field | None:
    """The ``Field`` of a non-video feature declaration, or None for a video."""
    kind = feature.get("dtype")
    if kind == "video":
        return None
    dtype = _STRING if kind == "string" else _DTYPES.get(kind)
    if dtype is None:
        dtype = np.dtype(kind) if isinstance(kind, str) else _STRING
    return Field(
        name,
        dtype,
        per_frame_shape(name, list(feature.get("shape") or [1])),
        nullable=name in unavailable or name in _NULLABLE_STRINGS,
        declaration=feature,
    )


def to_numpy(column: Any, field: Field, *, location: dict[str, Any]):
    """The array of ``column`` (a ``pyarrow.ChunkedArray``) for ``field``: ndarray, or masked when nullable.

    A null in a field that is not declared nullable is a ``ShardFormatError`` naming ``location``."""
    import pyarrow as pa

    from .errors import ShardFormatError

    column = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    count = len(column)
    nulls = column.null_count
    if nulls and not field.nullable:
        raise ShardFormatError(
            f"{field.name} holds {nulls} null values but is not declared unavailable", **location
        )
    mask = column.is_null().to_numpy(zero_copy_only=False) if field.nullable else None
    if pa.types.is_fixed_size_list(column.type):
        width = column.type.list_size
        values = column.values.slice(column.offset * width, count * width).fill_null(0)
        data = values.to_numpy(zero_copy_only=False).reshape(count, width)
        if width != math.prod(field.shape or (1,)):
            raise ShardFormatError(
                f"{field.name} stores {width} values per row but declares shape {field.shape}", **location
            )
        data = data.reshape((count, *field.shape))
        if mask is not None:
            mask = np.broadcast_to(mask.reshape((count,) + (1,) * len(field.shape)), data.shape).copy()
    elif pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
        data = np.array(column.to_pylist(), dtype=object)
    else:
        data = (
            column.fill_null(0).to_numpy(zero_copy_only=False) if nulls else column.to_numpy(zero_copy_only=False)
        )
    if field.dtype != _STRING and data.dtype != field.dtype:
        data = data.astype(field.dtype)
    if not field.nullable:
        return data
    if mask is None:
        mask = np.zeros(data.shape, dtype=bool)
    return np.ma.MaskedArray(data, mask=mask)


def empty(field: Field):
    """A typed array with no frames for ``field`` (masked when nullable)."""
    data = np.empty((0, *field.shape), dtype=field.dtype)
    return np.ma.MaskedArray(data, mask=np.zeros(data.shape, dtype=bool)) if field.nullable else data
