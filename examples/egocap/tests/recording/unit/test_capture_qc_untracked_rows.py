# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""How the capture checks read a row kept for a device that was not tracked.

A glove source that records its raw sensors keeps a row while a wrist is untracked, with that hand's pose all
zero. To the source's gap check it is a row that was not recorded, and the finding says a pose is what was
missing. To the checks of that hand it is no pose that held still or was zeroed. The other hand is judged on
the row as on any other, and a single transform that is zero is a pose, not such a row. A take with no row
holding a pose never reaches these checks: the integrity check rejects it.
"""

import numpy as np
import pytest
import zarr

from egocap.recording.capture_measure import rows_without_pose
from egocap.recording.capture_qc import CaptureQcConfig, QcDecision, check_capture_quality, decide
from egocap.recording.dataset_check import Outcome

HZ = 60.0
ROWS = 241
LEFT, RIGHT = "left_hand_pose", "right_hand_pose"


def _hand(rows=ROWS):
    """A hand's transform stack that moves on every row."""
    pose = np.broadcast_to(np.eye(4), (rows, 25, 4, 4)).copy()
    pose[:, :, 0, 3] = np.arange(rows, dtype=np.float64)[:, None] * 0.01
    return pose


def _episode(tmp_path, left, right):
    root = zarr.open_group(str(tmp_path / "ep"), mode="w")
    glove = root.create_group("glove")
    glove.create_array("capture_time", data=np.arange(len(left)) / HZ)
    glove.create_array(LEFT, data=left)
    glove.create_array(RIGHT, data=right)
    # What a glove reports on every row, tracked wrist or not; it is no pose stream and is not judged.
    glove.create_array("right_sensor_pose", data=_hand()[:, :5])
    return tmp_path / "ep"


def _config(**overrides):
    base = dict(pose_streams=(("glove", LEFT), ("glove", RIGHT)), tracking_gap_sources=("glove",))
    return CaptureQcConfig(**{**base, **overrides})


def _by_name(report):
    return {r.name: r for r in report.check_results}


def _untracked(seconds):
    """Both hands moving, with the right wrist untracked for ``seconds`` in the middle of the take."""
    right = _hand()
    rows = int(round(seconds * HZ))
    right[60 : 60 + rows - 1] = 0.0
    return _hand(), right


def test_an_untracked_wrist_is_a_tracking_gap_and_not_a_frozen_hand(tmp_path):
    report = check_capture_quality(_episode(tmp_path, *_untracked(1.2)), _config())
    results = _by_name(report)

    assert decide(report) is QcDecision.PASSED and report.outcome is Outcome.PASSED
    for field in (LEFT, RIGHT):
        freeze = results[f"sustained_freeze:glove/{field}"]
        assert freeze.outcome is Outcome.PASSED and freeze.measurements["longest_still_s"] == 0.0
        assert results[f"flat_motion:glove/{field}"].outcome is Outcome.PASSED
    gap = results["tracking_gap_warning:glove"]
    assert gap.outcome is Outcome.FAILED and gap.issues == ("glove: no row with a pose for 1.20s (limit 1.0s)",)
    assert gap.measurements == {
        "longest_gap_s": pytest.approx(1.2),
        "limit_s": 1.0,
        "rows": ROWS - 71,
        "rows_recorded": ROWS,
        "longest_row_gap_s": pytest.approx(1 / HZ),
    }
    assert report.warnings[0] == "glove: no row with a pose for 1.20s (limit 1.0s)"
    # The rows without a pose are the gap already reported, not zeroed joints of a tracked hand.
    zeroed = results[f"zero_pose:glove/{RIGHT}"]
    assert zeroed.outcome is Outcome.PASSED and zeroed.measurements == {"zero_rows": 0, "rows": ROWS - 71}
    assert report.warnings == ("glove: no row with a pose for 1.20s (limit 1.0s)",)


def test_a_joint_zeroed_in_a_tracked_hand_is_still_reported_beside_an_untracked_stretch(tmp_path):
    left, right = _untracked(1.2)
    right[10:13, 4] = 0.0
    results = _by_name(check_capture_quality(_episode(tmp_path, left, right), _config()))
    zeroed = results[f"zero_pose:glove/{RIGHT}"]
    assert zeroed.outcome is Outcome.FAILED and zeroed.measurements == {"zero_rows": 3, "rows": ROWS - 71}
    assert zeroed.issues == (f"glove/{RIGHT}: 3 of {ROWS - 71} rows hold a zeroed pose (below 0.0001)",)


def test_an_untracked_wrist_marks_the_take_bad_only_where_a_tracking_gap_does(tmp_path):
    report = check_capture_quality(_episode(tmp_path, *_untracked(1.2)), _config(tracking_gap_marks_bad=True))
    assert decide(report) is QcDecision.FLAGGED_BAD
    assert report.issues == ("glove: no row with a pose for 1.20s (limit 1.0s)",)


def test_a_short_untracked_stretch_is_neither(tmp_path):
    report = check_capture_quality(_episode(tmp_path, *_untracked(0.5)), _config())
    assert decide(report) is QcDecision.PASSED and not any("no row" in w for w in report.warnings)
    assert _by_name(report)["tracking_gap_warning:glove"].outcome is Outcome.PASSED


def test_a_tracked_hand_that_holds_still_still_trips_the_freeze_gate(tmp_path):
    right = _hand()
    right[60:133] = right[60]
    report = check_capture_quality(_episode(tmp_path, _hand(), right), _config())
    freeze = _by_name(report)[f"sustained_freeze:glove/{RIGHT}"]

    assert decide(report) is QcDecision.FLAGGED_BAD
    assert freeze.outcome is Outcome.FAILED and freeze.measurements["longest_still_s"] == pytest.approx(1.2)
    assert _by_name(report)[f"sustained_freeze:glove/{LEFT}"].outcome is Outcome.PASSED
    assert _by_name(report)["tracking_gap_warning:glove"].outcome is Outcome.PASSED


def test_a_hand_untracked_for_most_of_a_take_is_not_a_stream_dead_at_one_value(tmp_path):
    right = _hand()
    right[10:-10] = 0.0
    report = check_capture_quality(_episode(tmp_path, _hand(), right), _config())
    assert _by_name(report)[f"dead_stream:glove/{RIGHT}"].outcome is Outcome.PASSED
    assert _by_name(report)["tracking_gap_warning:glove"].outcome is Outcome.FAILED


@pytest.mark.parametrize("posed", [0, 1])
def test_a_source_with_next_to_no_row_holding_a_pose_says_how_many_of_its_rows_do(tmp_path, posed):
    # The integrity check rejects a required source with no such row; what is left to these checks is to
    # say truly what the rows hold, and to leave a hand with nothing to compare unjudged for stillness.
    right = np.zeros((ROWS, 25, 4, 4))
    right[:posed] = _hand()[:posed]
    report = check_capture_quality(_episode(tmp_path, _hand(), right), _config())
    results = _by_name(report)

    gap = results["tracking_gap_warning:glove"]
    assert gap.issues == (f"glove: only {posed} of {ROWS} rows hold a pose",)
    assert gap.measurements == {
        "longest_gap_s": 0.0,
        "limit_s": 1.0,
        "rows": posed,
        "rows_recorded": ROWS,
        "longest_row_gap_s": pytest.approx(1 / HZ),
    }
    freeze = results[f"sustained_freeze:glove/{RIGHT}"]
    assert freeze.outcome is Outcome.PASSED and freeze.measurements["longest_still_s"] == 0.0
    assert decide(report) is QcDecision.PASSED
    flagged = check_capture_quality(_episode(tmp_path, _hand(), right), _config(tracking_gap_marks_bad=True))
    assert decide(flagged) is QcDecision.FLAGGED_BAD
    assert flagged.issues == (f"glove: only {posed} of {ROWS} rows hold a pose",)


def test_a_source_that_recorded_one_row_in_all_says_that_and_nothing_of_poses(tmp_path):
    report = check_capture_quality(_episode(tmp_path, _hand(1), _hand(1)), _config())
    gap = _by_name(report)["tracking_gap_warning:glove"]
    assert gap.issues == ("glove: only 1 row(s) recorded",)
    assert gap.measurements == {"longest_gap_s": 0.0, "limit_s": 1.0, "rows": 1}


def test_one_hands_lost_wrist_does_not_hide_the_other_hand_holding_still(tmp_path):
    left, right = _hand(), _hand()
    # Two seconds: the right wrist untracked, the left hand tracked and frozen over the same rows.
    left[60:181] = left[60]
    right[60:181] = 0.0
    report = check_capture_quality(_episode(tmp_path, left, right), _config())
    results = _by_name(report)

    assert decide(report) is QcDecision.FLAGGED_BAD
    freeze = results[f"sustained_freeze:glove/{LEFT}"]
    assert freeze.outcome is Outcome.FAILED and freeze.measurements["longest_still_s"] == pytest.approx(2.0)
    assert report.issues == (f"glove/{LEFT}: no motion for 2.00s (limit 1.0s, eps 1e-06)",)
    assert results[f"sustained_freeze:glove/{RIGHT}"].outcome is Outcome.PASSED


def test_one_hands_lost_wrist_does_not_hide_the_other_hand_dead_at_one_value(tmp_path):
    right = _hand()
    right[10:-10] = 0.0
    still = np.broadcast_to(np.eye(4), (ROWS, 25, 4, 4)).copy()
    results = _by_name(check_capture_quality(_episode(tmp_path, still, right), _config(freeze_enabled=False)))
    assert results[f"dead_stream:glove/{LEFT}"].outcome is Outcome.FAILED
    assert results[f"dead_stream:glove/{RIGHT}"].outcome is Outcome.PASSED


def _single(tmp_path, zeroed):
    """A source with one transform per row, moving, zeroed over the rows of ``zeroed``."""
    pose = np.broadcast_to(np.eye(4), (ROWS, 4, 4)).copy()
    pose[:, 0, 3] = np.arange(ROWS) * 0.01
    pose[zeroed] = 0.0
    root = zarr.open_group(str(tmp_path / "ep"), mode="w")
    tracker = root.create_group("tracker")
    tracker.create_array("capture_time", data=np.arange(ROWS) / HZ)
    tracker.create_array("pose", data=pose)
    return tmp_path / "ep"


@pytest.mark.parametrize("zeroed, still_s", [(slice(60, 181), 2.0), (slice(None), 4.0)], ids=["stretch", "whole"])
def test_a_single_pose_zeroed_is_a_pose_that_held_still_and_no_gap(tmp_path, zeroed, still_s):
    config = CaptureQcConfig(pose_streams=(("tracker", "pose"),), tracking_gap_sources=("tracker",))
    report = check_capture_quality(_single(tmp_path, zeroed), config)
    results = _by_name(report)

    assert decide(report) is QcDecision.FLAGGED_BAD
    freeze = results["sustained_freeze:tracker/pose"]
    assert freeze.outcome is Outcome.FAILED and freeze.measurements["longest_still_s"] == pytest.approx(still_s)
    # Every row is there, so it is reported once, as the freeze, and not again as rows that were not recorded.
    gap = results["tracking_gap_warning:tracker"]
    assert gap.outcome is Outcome.PASSED and gap.measurements["rows"] == ROWS


def test_only_a_row_of_transforms_that_is_zero_throughout_holds_no_pose():
    stack = _hand(4)
    stack[1] = 0.0
    stack[2, 3] = 0.0  # one joint zeroed in a tracked hand: the row still holds a pose
    assert rows_without_pose(stack).tolist() == [False, True, False, False]
    assert rows_without_pose(np.zeros((3, 4, 4))).tolist() == [True] * 3
    assert rows_without_pose(np.zeros(3)).tolist() == [False] * 3, "a value that is no transform may be zero"
    assert rows_without_pose(np.zeros((0, 4, 4))).tolist() == []
