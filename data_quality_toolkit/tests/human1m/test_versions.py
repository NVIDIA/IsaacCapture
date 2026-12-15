# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The accepted-version check and the mock-data entry of ``info.json``."""

from __future__ import annotations

import pytest
from data_quality_toolkit.human1m import schema

# Literals, not schema constants, so the writer and the check cannot drift together unnoticed.
CURRENT = {"codebase_version": "v3.0", "data_format_version": "v1.7.1"}


def test_the_writers_own_version_pair_is_supported():
    pair = {"codebase_version": schema.CODEBASE_VERSION, "data_format_version": schema.DATA_FORMAT_VERSION}
    assert pair == CURRENT
    assert schema.version_problem(pair) is None


@pytest.mark.parametrize("data", ["v1.7.0", "v1.7.2", "v1.8.0", "v2.0.0", "v1.7", "v1.7.1.1"])
def test_data_format_outside_the_range_is_refused(data):
    assert "supported range" in schema.version_problem({**CURRENT, "data_format_version": data})


def test_versions_compare_as_integers_not_text(monkeypatch):
    monkeypatch.setitem(schema.SUPPORTED_DATA_FORMATS, "v3.0", ("v1.9.0", "v1.10.0"))
    assert schema.version_problem({**CURRENT, "data_format_version": "v1.10.0"}) is None
    assert schema.version_problem({**CURRENT, "data_format_version": "v1.9.5"}) is None
    assert schema.version_problem({**CURRENT, "data_format_version": "v1.11.0"}) is not None


@pytest.mark.parametrize("bad", [None, 1.7, "1.7.1", "v01.7.1", "v1..1", "vx", ""])
def test_malformed_or_missing_versions_are_refused(bad):
    assert "not of the form" in schema.version_problem({**CURRENT, "data_format_version": bad})
    info = {"data_format_version": "v1.7.1"}
    if bad is None:
        assert "codebase_version" in schema.version_problem(info)


def test_unknown_codebase_version_is_refused():
    assert "not supported" in schema.version_problem({**CURRENT, "codebase_version": "v4.0"})


@pytest.mark.parametrize(
    ("info", "expected"),
    [
        ({}, False),
        ({schema.EXTENSION_KEY: {}}, False),
        ({schema.EXTENSION_KEY: {schema.MOCK_DATA_KEY: False}}, False),
        ({schema.EXTENSION_KEY: {schema.MOCK_DATA_KEY: True}}, True),
        ({schema.EXTENSION_KEY: {"unrelated": 3}}, False),
    ],
)
def test_mock_data_is_true_only_when_the_entry_is_true(info, expected):
    assert schema.mock_data(info) is expected


@pytest.mark.parametrize("bad", [1, "true", None, [True]])
def test_a_malformed_mock_entry_is_an_error_not_coerced(bad):
    with pytest.raises(ValueError, match="boolean"):
        schema.mock_data({schema.EXTENSION_KEY: {schema.MOCK_DATA_KEY: bad}})
