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
    """The ``Field`` of a non-video feature declaration, or None for a video.

    Raises ``ValueError`` naming the feature when its shape is not a list of non-negative integers or its dtype
    string is unknown."""
    kind = feature.get("dtype")
    if kind == "video":
        return None
    dtype = _STRING if kind == "string" else _DTYPES.get(kind)
    if dtype is None and isinstance(kind, str):
        try:
            dtype = np.dtype(kind)
        except TypeError as error:
            raise ValueError(f"feature {name!r} declares the unknown dtype {kind!r}") from error
    declared = feature.get("shape") or [1]
    if not isinstance(declared, list) or not all(
        isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in declared
    ):
        raise ValueError(f"feature {name!r} declares the shape {declared!r}, not a list of non-negative integers")
    return Field(
        name,
        _STRING if dtype is None else dtype,
        per_frame_shape(name, declared),
        nullable=name in unavailable or name in _NULLABLE_STRINGS,
        declaration=feature,
    )


def to_numpy(column: Any, field: Field, *, location: dict[str, Any]):
    """The array of ``column`` (a ``pyarrow.ChunkedArray``) for ``field``: ndarray, or masked when nullable.

    A null in a field that is not declared nullable, a list of the wrong length and a null component inside a
    vector are located ``ShardFormatError`` s in every field; a nullable field keeps only whole-value nulls
    as masked entries. Masked entries hold 0 underneath, so a dropped mask (``.data``, ``.filled(0)``) reads 0,
    such as a hand confidence of 0.0. Arrays come from ``to_numpy(zero_copy_only=False)`` and may be read-only
    views of Arrow buffers; copy before writing in place."""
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
    row_null = column.is_null().to_numpy(zero_copy_only=False) if nulls else None
    component_null = None
    kind = column.type
    if pa.types.is_fixed_size_list(kind) or pa.types.is_list(kind) or pa.types.is_large_list(kind):
        if not field.shape:
            raise ShardFormatError(f"{field.name} is stored as {kind} but declares a scalar", **location)
        if pa.types.is_fixed_size_list(kind):
            if kind.list_size != width:
                raise ShardFormatError(
                    f"{field.name} stores {kind.list_size} values per row, expected {width}", **location
                )
            values = column.values.slice(column.offset * kind.list_size, count * kind.list_size)
            valid_rows = None
        else:
            lengths = pc.list_value_length(column).fill_null(width).to_numpy(zero_copy_only=False)
            off = lengths != width
            wrong = np.flatnonzero(off if row_null is None else off & ~row_null)
            if len(wrong):
                raise ShardFormatError(
                    f"{field.name} has {int(lengths[int(wrong[0])])} values in row {int(wrong[0])}, "
                    f"expected {width}",
                    **location,
                )
            values = column.flatten()
            valid_rows = None if row_null is None else ~row_null
        if values.null_count:
            if not field.nullable:
                raise ShardFormatError(
                    f"{field.name} has {values.null_count} null components in valid rows, which cannot be "
                    "filled in",
                    **location,
                )
            component_null = values.is_null().to_numpy(zero_copy_only=False).reshape(-1, width)
            values = values.fill_null(0)
        values = values.to_numpy(zero_copy_only=False).reshape(-1, width)
        if valid_rows is None:
            data = values
        else:
            data = np.zeros((count, width), dtype=values.dtype)
            data[valid_rows] = values
            if component_null is not None:
                spread = np.zeros((count, width), dtype=bool)
                spread[valid_rows] = component_null
                component_null = spread
        data = data.reshape((count, *field.shape))
        if component_null is not None:
            component_null = component_null.reshape(data.shape)
    else:
        if width != 1 or field.shape:
            raise ShardFormatError(
                f"{field.name} is stored as {kind} but declares shape {field.shape}", **location
            )
        if pa.types.is_string(kind) or pa.types.is_large_string(kind):
            data = np.array(column.to_pylist(), dtype=object)
        else:
            data = (column.fill_null(0) if nulls else column).to_numpy(zero_copy_only=False)
    if field.dtype != _STRING and data.dtype != field.dtype:
        try:
            data = data.astype(field.dtype)
        except (TypeError, ValueError) as error:
            raise ShardFormatError(
                f"{field.name} holds values that are not {field.dtype}: {error}", **location
            ) from error
    if not field.nullable:
        return data
    if row_null is None and component_null is None:
        return np.ma.MaskedArray(data, mask=np.ma.nomask)
    mask = np.zeros(data.shape, dtype=bool)
    if row_null is not None:
        mask |= row_null.reshape((count,) + (1,) * (data.ndim - 1))
    if component_null is not None:
        mask |= component_null
    return np.ma.MaskedArray(data, mask=mask)


def empty(field: Field):
    """A typed array with no frames for ``field`` (masked when nullable)."""
    data = np.empty((0, *field.shape), dtype=field.dtype)
    return np.ma.MaskedArray(data, mask=np.zeros(data.shape, dtype=bool)) if field.nullable else data
