# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Which rows of a required source are its data, where the source says a row must hold a pose.

A source may keep a row for a device that was not tracked, its joint stack all zero. Named in ``posed_rows``, a
required source needs a row with a pose in every named field; one with rows of the other kind alone fails the
integrity check like one with no row. A source not named counts every row.
"""

import numpy as np
import pytest
import zarr

from egocap.recording.dataset_check import Outcome, check_episode, no_posed_row_issue
from egocap.recording.episode_store import EpisodeStore, FieldSpec, NumericSourceSpec

ROWS = 6
HANDS = NumericSourceSpec(
    "hands",
    (
        FieldSpec("left", "float64", (3, 4, 4)),
        FieldSpec("right", "float64", (3, 4, 4)),
        FieldSpec("count", "int64"),
    ),
)
BOTH = {"hands": ("left", "right")}
POSE = np.tile(np.eye(4), (3, 1, 1))
NONE = np.zeros((3, 4, 4))


def _take(path, rows):
    """An episode whose rows hold, per row, the given (left, right) stacks."""
    store = EpisodeStore(path, (HANDS,), ())
    store.start_encoders()
    for i, (left, right) in enumerate(rows):
        store.append_numeric("hands", float(i), float(i) + 0.01, {"left": left, "right": right, "count": 5})
    return store.seal()


def _nonempty(path, counts, posed_rows):
    report = check_episode(path, (HANDS,), (), ("hands",), counts, None, posed_rows)
    (result,) = [r for r in report.check_results if r.name == "required_sources_nonempty"]
    return report, result


@pytest.mark.parametrize(
    "rows",
    [
        [(POSE, NONE)] * ROWS,
        [(NONE, NONE)] * ROWS,
        [(POSE, NONE)] * 3 + [(NONE, POSE)] * 3,
        [(POSE, NONE), (NONE, POSE)] * 3,
    ],
    ids=["one-never", "both-never", "one-then-the-other", "alternating"],
)
def test_a_required_source_with_no_row_holding_every_pose_fails_like_one_with_no_row(tmp_path, rows):
    counts = _take(tmp_path / "ep", rows)
    report, result = _nonempty(tmp_path / "ep", counts, BOTH)
    assert report.outcome is Outcome.FAILED and result.outcome is Outcome.FAILED
    assert report.issues == ("hands: required source has no row in which left and right both hold a pose",)
    # Every other check passes: the rows are there and sound, they are just not the hands.
    assert [r.name for r in report.check_results if r.outcome is not Outcome.PASSED] == [
        "required_sources_nonempty"
    ]


def test_one_row_holding_every_pose_is_data(tmp_path):
    counts = _take(tmp_path / "ep", [(NONE, NONE)] * 3 + [(POSE, POSE)] + [(POSE, NONE)] * 2)
    report, result = _nonempty(tmp_path / "ep", counts, BOTH)
    assert report.outcome is Outcome.PASSED and result.outcome is Outcome.PASSED


@pytest.mark.parametrize("posed_rows", [None, {}, {"other": ("left",)}])
def test_a_source_that_asks_for_no_pose_counts_every_row(tmp_path, posed_rows):
    counts = _take(tmp_path / "ep", [(NONE, NONE)] * ROWS)
    report, _result = _nonempty(tmp_path / "ep", counts, posed_rows)
    assert report.outcome is Outcome.PASSED


def test_a_source_with_no_row_at_all_is_said_to_have_none(tmp_path):
    counts = _take(tmp_path / "ep", [])
    report, _result = _nonempty(tmp_path / "ep", counts, BOTH)
    assert report.issues == ("hands: required source has no rows",)


def test_a_field_the_take_was_not_written_with_asks_nothing_of_its_rows(tmp_path):
    # A take of an earlier layout can lack a field named later; its rows are judged by the fields it has.
    counts = _take(tmp_path / "ep", [(POSE, POSE)] * ROWS)
    report, _result = _nonempty(tmp_path / "ep", counts, {"hands": ("left", "added_later")})
    assert report.outcome is Outcome.PASSED


@pytest.mark.parametrize("field", ["left", "capture_time"])
def test_a_source_whose_arrays_differ_in_length_is_reported_for_that_and_not_counted(tmp_path, field):
    counts = _take(tmp_path / "ep", [(POSE, NONE)] * ROWS)
    array = zarr.open_group(str(tmp_path / "ep"), mode="r+")["hands"][field]
    array.resize((ROWS - 2, *array.shape[1:]))
    report, result = _nonempty(tmp_path / "ep", counts, BOTH)
    # Rows cannot be told apart where the arrays do not line up; the length finding rejects the take.
    assert report.outcome is Outcome.FAILED and result.outcome is Outcome.PASSED
    assert any("hands: array lengths differ" in issue for issue in report.issues)


def test_the_finding_names_the_fields_however_many_there_are():
    assert no_posed_row_issue("s", ("a",)) == "s: required source has no row in which a holds a pose"
    assert no_posed_row_issue("s", ("a", "b")) == "s: required source has no row in which a and b both hold a pose"
    assert no_posed_row_issue("s", ("a", "b", "c")) == (
        "s: required source has no row in which a, b and c all hold a pose"
    )
