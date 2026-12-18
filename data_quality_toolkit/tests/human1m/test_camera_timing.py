# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The camera timing summary: validation, the atomic Parquet write and the checked read."""

from __future__ import annotations

import dataclasses
import math
import os

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from data_quality_toolkit.human1m import acquisition
from data_quality_toolkit.human1m.acquisition import (
    CAMERA_TIMING_PATH,
    AcquisitionFormatError,
    CameraTiming,
    check_rows,
    read_camera_timing,
    write_camera_timing,
)

TAKE = "take-17"


def row(source="cam0", count=301, first=100.0, last=105.0, basis="capture", reason=None, episode=TAKE):
    return CameraTiming(episode, source, count, first, last, basis, reason)


DOC_TABLE = [
    CameraTiming(TAKE, "cam0", 301, 100.0, 105.0, "capture"),
    CameraTiming(TAKE, "wrist_left", 259, 450.0, 455.0, "mapped_capture"),
    CameraTiming(TAKE, "wrist_right", 300, None, None, "unavailable", "receive_only"),
]


def rejects(bad, match):
    with pytest.raises(AcquisitionFormatError, match=match):
        bad.validate()


# -- round trip ----------------------------------------------------------------------------------------------
def test_the_example_table_round_trips(tmp_path):
    path = write_camera_timing(tmp_path, DOC_TABLE)
    assert path == tmp_path / CAMERA_TIMING_PATH and path.is_file()
    assert read_camera_timing(path) == sorted(DOC_TABLE, key=lambda r: r.key)


def test_rows_are_sorted_by_episode_then_source(tmp_path):
    rows = [row("b", episode="e2"), row("z", episode="e1"), row("a", episode="e2"), row("a", episode="e1")]
    assert [r.key for r in check_rows(rows)] == [("e1", "a"), ("e1", "z"), ("e2", "a"), ("e2", "b")]
    path = write_camera_timing(tmp_path, rows)
    assert [r.key for r in read_camera_timing(path)] == [("e1", "a"), ("e1", "z"), ("e2", "a"), ("e2", "b")]


def test_integer_endpoints_are_stored_as_floats(tmp_path):
    path = write_camera_timing(tmp_path, [row(first=1, last=2)])
    (back,) = read_camera_timing(path)
    assert back.first_capture_s == 1.0 and isinstance(back.first_capture_s, float)


def test_the_stored_schema_is_the_contract(tmp_path):
    schema = pq.read_schema(write_camera_timing(tmp_path, DOC_TABLE))
    assert schema.names == [
        "episode_id",
        "source_name",
        "sample_count",
        "first_capture_s",
        "last_capture_s",
        "basis",
        "reason",
    ]
    assert schema.field("sample_count").type == pa.int64()
    assert schema.field("first_capture_s").type == pa.float64()


def test_no_rows_writes_no_file(tmp_path):
    assert write_camera_timing(tmp_path, []) is None
    assert not (tmp_path / "extensions").exists()


def test_no_rows_remove_an_existing_file(tmp_path):
    path = write_camera_timing(tmp_path, DOC_TABLE)
    assert write_camera_timing(tmp_path, []) is None
    assert not path.exists() and staging_files(tmp_path) == []


def test_no_rows_leave_sibling_files_untouched(tmp_path):
    path = write_camera_timing(tmp_path, DOC_TABLE)
    other = tmp_path / "extensions" / "other" / "data.bin"
    other.parent.mkdir()
    other.write_bytes(b"x")
    sibling = path.parent / "other.parquet"
    sibling.write_bytes(b"y")
    assert write_camera_timing(tmp_path, []) is None
    assert not path.exists()
    assert other.read_bytes() == b"x" and sibling.read_bytes() == b"y"


def test_the_module_imports_without_pyarrow():
    import subprocess
    import sys

    code = (
        "import sys; sys.modules['pyarrow'] = None; "
        "import data_quality_toolkit.human1m.acquisition as a; print(a.CAMERA_TIMING_PATH)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=os.environ)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == CAMERA_TIMING_PATH


# -- atomic write --------------------------------------------------------------------------------------------
def staging_files(root):
    return [p for p in root.rglob("*.part")]


def test_a_successful_write_leaves_no_staging_file(tmp_path):
    write_camera_timing(tmp_path, DOC_TABLE)
    assert staging_files(tmp_path) == []


def test_a_validation_failure_writes_nothing(tmp_path):
    with pytest.raises(AcquisitionFormatError):
        write_camera_timing(tmp_path, [row(), row("cam1", count=-1)])
    assert not (tmp_path / "extensions").exists()


def test_a_validation_failure_keeps_an_existing_file(tmp_path):
    path = write_camera_timing(tmp_path, DOC_TABLE)
    before = path.read_bytes()
    with pytest.raises(AcquisitionFormatError):
        write_camera_timing(tmp_path, [row(basis="bogus")])
    assert path.read_bytes() == before and staging_files(tmp_path) == []


def test_an_existing_file_is_replaced(tmp_path):
    write_camera_timing(tmp_path, DOC_TABLE)
    path = write_camera_timing(tmp_path, [row("only")])
    assert [r.source_name for r in read_camera_timing(path)] == ["only"]


def test_a_failed_write_leaves_no_staging_file_and_keeps_the_old_file(tmp_path, monkeypatch):
    path = write_camera_timing(tmp_path, DOC_TABLE)
    before = path.read_bytes()

    def broken(table, where, *args, **kwargs):
        open(where, "wb").write(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(pq, "write_table", broken)
    with pytest.raises(OSError, match="disk full"):
        write_camera_timing(tmp_path, [row("new")])
    assert staging_files(tmp_path) == [] and path.read_bytes() == before


def test_a_failed_rename_removes_the_staging_file(tmp_path, monkeypatch):
    def refuse(src, dst):
        raise PermissionError("no")

    monkeypatch.setattr(acquisition.os, "replace", refuse)
    with pytest.raises(PermissionError):
        write_camera_timing(tmp_path, DOC_TABLE)
    assert staging_files(tmp_path) == [] and not (tmp_path / CAMERA_TIMING_PATH).exists()


# -- validation ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["episode_id", "source_name"])
@pytest.mark.parametrize("value", ["", "  ", None, 7])
def test_identity_must_be_a_non_empty_string(name, value):
    rejects(dataclasses.replace(row(), **{name: value}), f"{name} must be a non-empty string")


def test_the_error_names_the_row():
    with pytest.raises(AcquisitionFormatError, match="episode_id='take-17', source_name='cam0'") as caught:
        row(count=-1).validate()
    assert (caught.value.episode_id, caught.value.source_name) == (TAKE, "cam0")


def test_an_error_without_identity_names_no_row():
    with pytest.raises(AcquisitionFormatError) as caught:
        dataclasses.replace(row(), episode_id="").validate()
    assert caught.value.episode_id is None and "episode_id=" not in str(caught.value)


@pytest.mark.parametrize("count", [-1, True, False, 1.0, "3", None])
def test_the_count_is_a_non_negative_integer(count):
    rejects(row(count=count), "sample_count must be a non-negative integer")


def test_an_unknown_basis_is_rejected():
    rejects(row(basis="receive"), "basis 'receive' is not one of")


@pytest.mark.parametrize("name", ["first_capture_s", "last_capture_s"])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, True, "1.0"])
def test_endpoints_are_finite_numbers(name, value):
    rejects(dataclasses.replace(row(), **{name: value}), f"{name} must be a finite number or null")


@pytest.mark.parametrize("reason", [None, "", "  ", 3])
def test_unavailable_needs_a_reason(reason):
    rejects(row(count=5, first=None, last=None, basis="unavailable", reason=reason), "needs a reason")


@pytest.mark.parametrize("ends", [(1.0, None), (None, 1.0), (1.0, 2.0)])
def test_unavailable_has_null_endpoints(ends):
    rejects(row(first=ends[0], last=ends[1], basis="unavailable", reason="x"), "null endpoints")


def test_unavailable_accepts_any_reason_and_any_count():
    for count in (0, 1, 300):
        row(count=count, first=None, last=None, basis="unavailable", reason="clock_wobble").validate()


@pytest.mark.parametrize("basis", ["capture", "mapped_capture"])
def test_a_qualified_basis_has_no_reason(basis):
    rejects(row(basis=basis, reason="receive_only"), "qualified basis has no reason")


@pytest.mark.parametrize("basis", ["capture", "mapped_capture"])
class TestQualifiedCounts:
    def test_zero_samples_have_null_endpoints(self, basis):
        row(count=0, first=None, last=None, basis=basis).validate()
        rejects(row(count=0, first=1.0, last=None, basis=basis), "empty stream has null endpoints")
        rejects(row(count=0, first=None, last=2.0, basis=basis), "empty stream has null endpoints")

    def test_one_sample_has_identical_endpoints(self, basis):
        row(count=1, first=3.0, last=3.0, basis=basis).validate()
        rejects(row(count=1, first=3.0, last=4.0, basis=basis), "identical endpoints")

    @pytest.mark.parametrize("ends", [(None, None), (1.0, None), (None, 1.0)])
    def test_samples_need_both_endpoints(self, basis, ends):
        for count in (1, 2, 300):
            rejects(row(count=count, first=ends[0], last=ends[1], basis=basis), "needs both endpoints")

    @pytest.mark.parametrize("ends", [(5.0, 5.0), (7.0, 5.0), (-3.0, -9.5)])
    def test_repeated_or_reversed_endpoints_are_kept_as_measured(self, basis, ends, tmp_path):
        bad = row(count=4, first=ends[0], last=ends[1], basis=basis)
        bad.validate()
        (back,) = read_camera_timing(write_camera_timing(tmp_path, [bad]))
        assert (back.first_capture_s, back.last_capture_s) == ends


def test_a_duplicate_camera_in_an_episode_is_rejected(tmp_path):
    with pytest.raises(AcquisitionFormatError, match="appears twice") as caught:
        check_rows([row(), row(count=5)])
    assert caught.value.source_name == "cam0"
    with pytest.raises(AcquisitionFormatError, match="appears twice"):
        write_camera_timing(tmp_path, [row(), row()])


def test_the_same_camera_in_two_episodes_is_fine():
    assert len(check_rows([row(episode="e1"), row(episode="e2")])) == 2


def test_only_camera_timing_rows_are_accepted():
    with pytest.raises(AcquisitionFormatError, match="expected a CameraTiming row, got dict"):
        check_rows([{"episode_id": "e"}])


# -- reading -------------------------------------------------------------------------------------------------
GOOD = {
    "episode_id": pa.array([TAKE]),
    "source_name": pa.array(["cam0"]),
    "sample_count": pa.array([301], pa.int64()),
    "first_capture_s": pa.array([100.0], pa.float64()),
    "last_capture_s": pa.array([105.0], pa.float64()),
    "basis": pa.array(["capture"]),
    "reason": pa.array([None], pa.string()),
}


def stored(tmp_path, **changes):
    """A hand-made table: the good one with columns replaced (``None`` drops a column)."""
    columns = {**GOOD, **changes}
    table = pa.table({k: v for k, v in columns.items() if v is not None})
    path = tmp_path / "t.parquet"
    pq.write_table(table, path)
    return path


def test_a_hand_made_good_table_reads(tmp_path):
    assert read_camera_timing(stored(tmp_path)) == [row()]


def test_a_missing_file_is_a_format_error(tmp_path):
    with pytest.raises(AcquisitionFormatError, match="cannot be read"):
        read_camera_timing(tmp_path / "absent.parquet")


def test_a_file_that_is_not_parquet_is_a_format_error(tmp_path):
    path = tmp_path / "t.parquet"
    path.write_bytes(b"this is not parquet at all")
    with pytest.raises(AcquisitionFormatError, match="cannot be read"):
        read_camera_timing(path)


@pytest.mark.parametrize("name", list(GOOD))
def test_a_missing_column_is_reported_by_name(tmp_path, name):
    with pytest.raises(AcquisitionFormatError, match=f"lacks {name}"):
        read_camera_timing(stored(tmp_path, **{name: None}))


@pytest.mark.parametrize(
    "name,array",
    [
        ("sample_count", pa.array([301], pa.int32())),
        ("sample_count", pa.array([301.0], pa.float64())),
        ("first_capture_s", pa.array([100.0], pa.float32())),
        ("last_capture_s", pa.array(["105"], pa.string())),
        ("episode_id", pa.array([1], pa.int64())),
        ("reason", pa.array([None], pa.null())),
    ],
)
def test_a_wrong_column_type_is_reported(tmp_path, name, array):
    with pytest.raises(AcquisitionFormatError, match=f"column {name} is"):
        read_camera_timing(stored(tmp_path, **{name: array}))


@pytest.mark.parametrize(
    "name,array",
    [
        ("episode_id", pa.array([None], pa.string())),
        ("source_name", pa.array([None], pa.string())),
        ("sample_count", pa.array([None], pa.int64())),
        ("basis", pa.array([None], pa.string())),
    ],
)
def test_a_null_in_a_required_column_is_reported(tmp_path, name, array):
    with pytest.raises(AcquisitionFormatError, match=f"column {name} holds a null"):
        read_camera_timing(stored(tmp_path, **{name: array}))


def test_extra_columns_are_ignored(tmp_path):
    path = stored(tmp_path, producer=pa.array(["x"]), another=pa.array([1.5]))
    assert read_camera_timing(path) == [row()]


def test_an_invalid_stored_row_is_rejected(tmp_path):
    with pytest.raises(AcquisitionFormatError, match="basis 'bogus'"):
        read_camera_timing(stored(tmp_path, basis=pa.array(["bogus"])))
    with pytest.raises(AcquisitionFormatError, match="needs both endpoints"):
        read_camera_timing(stored(tmp_path, last_capture_s=pa.array([None], pa.float64())))


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_a_stored_non_finite_endpoint_is_rejected(tmp_path, bad):
    with pytest.raises(AcquisitionFormatError, match="finite number"):
        read_camera_timing(stored(tmp_path, first_capture_s=pa.array([bad], pa.float64())))


def test_a_stored_duplicate_is_rejected(tmp_path):
    two = {k: pa.concat_arrays([v, v]) for k, v in GOOD.items()}
    with pytest.raises(AcquisitionFormatError, match="appears twice"):
        read_camera_timing(stored(tmp_path, **two))


def test_stored_order_is_kept_on_read(tmp_path):
    path = stored(
        tmp_path,
        episode_id=pa.array([TAKE, TAKE]),
        source_name=pa.array(["zz", "aa"]),
        sample_count=pa.array([301, 301], pa.int64()),
        first_capture_s=pa.array([1.0, 1.0]),
        last_capture_s=pa.array([2.0, 2.0]),
        basis=pa.array(["capture", "capture"]),
        reason=pa.array([None, None], pa.string()),
    )
    assert [r.source_name for r in read_camera_timing(path)] == ["zz", "aa"]


# -- what the stored summary means to a rate check -----------------------------------------------------------
@pytest.mark.parametrize("count,rate", [(258, 51.4), (259, 51.6), (260, 51.8)])
def test_the_rate_follows_from_intervals_over_span(tmp_path, count, rate):
    (back,) = read_camera_timing(write_camera_timing(tmp_path, [row(count=count, first=100.0, last=105.0)]))
    span = back.last_capture_s - back.first_capture_s
    assert span == 5.0
    assert round((back.sample_count - 1) / span, 1) == rate
