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

    A null in a field that is not declared nullable, a list of the wrong length and a null component inside a
    vector are located ``ShardFormatError`` s; a nullable field keeps them as masked entries."""
    import pyarrow as pa
    import pyarrow.compute as pc

    from .errors import ShardFormatError

    column = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    count = len(column)
    nulls = column.null_count
    if nulls and not field.nullable:
        raise ShardFormatError(
            f"{field.name} holds {nulls} null values but is not declared unavailable", **location
        )
    width = math.prod(field.shape)
    mask = column.is_null().to_numpy(zero_copy_only=False) if nulls else np.zeros(count, dtype=bool)
    kind = column.type
    if pa.types.is_fixed_size_list(kind) or pa.types.is_list(kind) or pa.types.is_large_list(kind):
        if not field.shape:
            raise ShardFormatError(f"{field.name} is stored as {kind} but declares a scalar", **location)
        if pa.types.is_fixed_size_list(kind):
            lengths_ok = kind.list_size == width
            child = column.values.slice(column.offset * kind.list_size, count * kind.list_size)
            flat = child.to_numpy(zero_copy_only=False) if not child.null_count else None
            child_null = (
                child.is_null().to_numpy(zero_copy_only=False).reshape(count, width) if child.null_count else None
            )
            if not lengths_ok:
                raise ShardFormatError(
                    f"{field.name} stores {kind.list_size} values per row, expected {width}", **location
                )
            data = (flat if flat is not None else child.fill_null(0).to_numpy(zero_copy_only=False)).reshape(
                count, width
            )
        else:
            lengths = pc.list_value_length(column)
            valid = ~mask
            wrong = np.flatnonzero(valid & (lengths.fill_null(width).to_numpy(zero_copy_only=False) != width))
            if len(wrong):
                raise ShardFormatError(
                    f"{field.name} has {int(lengths[int(wrong[0])].as_py())} values in row {int(wrong[0])}, "
                    f"expected {width}",
                    **location,
                )
            inner = column.flatten()
            child_null_flat = inner.is_null().to_numpy(zero_copy_only=False) if inner.null_count else None
            values = inner.fill_null(0).to_numpy(zero_copy_only=False).reshape(-1, width)
            data = np.zeros((count, width), dtype=values.dtype)
            data[valid] = values
            child_null = None
            if child_null_flat is not None:
                child_null = np.zeros((count, width), dtype=bool)
                child_null[valid] = child_null_flat.reshape(-1, width)
        if child_null is not None:
            if not field.nullable:
                raise ShardFormatError(
                    f"{field.name} has {int(child_null.sum())} null components in valid rows, which cannot be "
                    "filled in",
                    **location,
                )
        data = data.reshape((count, *field.shape))
        mask = np.broadcast_to(mask.reshape((count,) + (1,) * len(field.shape)), data.shape).copy()
        if child_null is not None:
            mask |= child_null.reshape(data.shape)
    else:
        if width != 1:
            raise ShardFormatError(
                f"{field.name} is stored as {kind} but declares shape {field.shape}", **location
            )
        if pa.types.is_string(kind) or pa.types.is_large_string(kind):
            data = np.array(column.to_pylist(), dtype=object)
        else:
            data = (
                column.fill_null(0).to_numpy(zero_copy_only=False)
                if nulls
                else column.to_numpy(zero_copy_only=False)
            )
    if field.dtype != _STRING and data.dtype != field.dtype:
        data = data.astype(field.dtype)
    if not field.nullable:
        return data
    return np.ma.MaskedArray(data, mask=np.broadcast_to(mask, data.shape).copy())


def empty(field: Field):
    """A typed array with no frames for ``field`` (masked when nullable)."""
    data = np.empty((0, *field.shape), dtype=field.dtype)
    return np.ma.MaskedArray(data, mask=np.zeros(data.shape, dtype=bool)) if field.nullable else data
