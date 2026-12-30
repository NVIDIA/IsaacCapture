# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Feature declarations in ``info.json`` and the storage of their columns: malformed ones are located errors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from data_quality_toolkit.human1m import reader
from data_quality_toolkit.human1m.reader import _columns


def open_with_features(copy: Path, features):
    info_path = copy / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["features"] = features
    info_path.write_text(json.dumps(info))
    return reader.open_shard(copy)


def test_features_that_are_not_an_object_are_a_format_error(rich, copy_of):
    copy = copy_of(rich.path)
    with pytest.raises(reader.ShardFormatError, match="features") as caught:
        open_with_features(copy, [1])
    assert caught.value.location["shard"] == copy.resolve()


@pytest.mark.parametrize(
    ("feature", "match"),
    [
        ({"dtype": "float32", "shape": 3}, "shape"),
        ({"dtype": "float32", "shape": [3, "x"]}, "shape"),
        ({"dtype": "float32", "shape": [-1]}, "shape"),
        ({"dtype": "no_such_dtype", "shape": [3]}, "no_such_dtype"),
    ],
)
def test_a_malformed_feature_declaration_names_the_field(rich, copy_of, feature, match):
    copy = copy_of(rich.path)
    with pytest.raises(reader.ShardFormatError, match=match) as caught:
        open_with_features(copy, {"observation.bad": feature})
    assert "observation.bad" in str(caught.value)
    assert caught.value.location["shard"] == copy.resolve()


def column(values, type_=None):
    return pa.chunked_array([pa.array(values, type_)])


def test_a_scalar_stored_for_a_one_by_one_shape_is_a_format_error():
    field = _columns.Field("x", np.dtype("float32"), (1, 1))
    with pytest.raises(reader.ShardFormatError, match="x"):
        _columns.to_numpy(column([1.0, 2.0]), field, location={})


def test_a_scalar_field_and_a_one_element_list_stay_valid():
    scalar = _columns.field_from_feature("s", {"dtype": "float32", "shape": [1]}, frozenset())
    assert scalar is not None
    assert _columns.to_numpy(column([1.0, 2.0]), scalar, location={}).tolist() == [1.0, 2.0]
    one_by_one = _columns.Field("m", np.dtype("float32"), (1, 1))
    listed = column([[1.0], [2.0]], pa.list_(pa.float32()))
    assert _columns.to_numpy(listed, one_by_one, location={}).shape == (2, 1, 1)


def test_a_value_that_cannot_be_cast_is_a_located_format_error():
    field = _columns.Field("x", np.dtype("float32"), ())
    with pytest.raises(reader.ShardFormatError, match="x") as caught:
        _columns.to_numpy(column(["1.5", "invalid"]), field, location={"episode": 4})
    assert caught.value.location["episode"] == 4
    assert "episode=4" in str(caught.value)
