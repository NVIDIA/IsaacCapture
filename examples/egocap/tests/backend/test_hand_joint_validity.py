# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Hand conversion: stored per-joint validity, and the log of ticks on which a hand produced no row."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from capture_server import protocol as capture_protocol
from capture_server.client import CaptureFrame
from egocap.recording.dataset_reader import EpisodeReader
from egocap_web.recording_adapter import (
    MANUS_GLOVE_SPEC,
    PICO_CONTROLLER_SPEC,
    SKIP_MALFORMED,
    SKIP_NON_FINITE,
    SKIP_NONE,
    SKIP_WRIST_INVALID,
    TrackingSkipLog,
    _hand_skip_reason,
    build_manus_glove_fields,
    build_manus_glove_row,
    convert_capture_frame,
    convert_hand,
    convert_hand_pose,
    convert_raw_item,
)
from egocap_web.recording_session import RecordingSessionCoordinator
from recording_service import Disposition

from .test_recording_adapter import IDENTITY_QUAT, _tracking_frame, default_tracking_values, tracking_dict
from .test_recording_session import ALWAYS_READY, _fake_tracking_frame, make_config_factory

#: Index of the wrist in the 26-joint native arrays (0 is the palm, which the conversion drops).
WRIST = 1


def _valid_mask(*invalid: int) -> np.ndarray:
    """A 26-joint native validity mask with the given joints marked invalid."""
    valid = np.ones(26, dtype=np.uint8)
    valid[list(invalid)] = 0
    return valid


def _frame_with(sequence: int | None, **overrides) -> CaptureFrame:
    """A real tracking frame (all valid unless overridden) carrying ``sequence``."""
    values = default_tracking_values()
    values.update(overrides)
    base = _fake_tracking_frame()
    payload = capture_protocol.encode_tracking_frame(values)
    return dataclasses.replace(base, payload=payload, sequence=sequence)


# --- stored per-joint validity -------------------------------------------------


def test_the_manus_spec_declares_a_25_slot_validity_mask_per_hand():
    fields = {f.name: f for f in MANUS_GLOVE_SPEC.fields}
    for side in ("left", "right"):
        mask = fields[f"{side}_hand_joint_valid"]
        assert (mask.dtype, tuple(mask.shape)) == ("bool", (25,))
        assert tuple(fields[f"{side}_hand_pose"].shape) == (25, 4, 4)


def test_mixed_per_joint_validity_is_stored_and_the_invalid_slots_are_zeroed():
    # Native joints 6 and 10 are invalid; native joint k lands in slot k - 1.
    left = _valid_mask(6, 10)
    row = build_manus_glove_fields(tracking_dict(**{"hand_left.joint_valid": left}))
    assert row is not None
    expected = left[1:].astype(bool)
    assert np.array_equal(row["left_hand_joint_valid"], expected)
    assert row["left_hand_joint_valid"].dtype == bool and row["left_hand_joint_valid"].shape == (25,)
    assert not expected[5] and not expected[9]
    # An invalid slot is exactly zero; every valid slot is a real transform with its homogeneous 1.
    assert np.all(row["left_hand_pose"][~expected] == 0.0)
    assert np.all(row["left_hand_pose"][expected][:, 3, 3] == 1.0)
    # The other hand was fully valid and says so.
    assert row["right_hand_joint_valid"].all()


def test_each_hand_keeps_its_own_validity_mask():
    row = build_manus_glove_fields(
        tracking_dict(**{"hand_left.joint_valid": _valid_mask(3), "hand_right.joint_valid": _valid_mask(20, 21)})
    )
    assert row is not None
    assert row["left_hand_joint_valid"].tolist() == (_valid_mask(3)[1:] != 0).tolist()
    assert row["right_hand_joint_valid"].tolist() == (_valid_mask(20, 21)[1:] != 0).tolist()


def test_a_genuinely_valid_identity_joint_is_stored_valid_not_zeroed_or_masked():
    # Every joint at the origin with identity orientation: a pose that looks like a sentinel but is marked valid.
    row = build_manus_glove_fields(
        tracking_dict(
            **{
                "hand_left.joint_positions": np.zeros((26, 3), dtype=np.float32),
                "hand_left.joint_orientations": np.tile(np.array(IDENTITY_QUAT, dtype=np.float32), (26, 1)),
            }
        )
    )
    assert row is not None
    assert row["left_hand_joint_valid"].all()
    # Valid data is a real transform (homogeneous 1), never the all-zero marker of an invalid slot.
    assert np.all(row["left_hand_pose"][:, 3, 3] == 1.0)


def test_a_valid_zero_position_joint_among_others_is_stored_valid():
    positions = (np.arange(26 * 3, dtype=np.float32).reshape(26, 3) + 1.0) * 0.01
    positions[8] = 0.0  # a valid joint that happens to be at the origin
    row = build_manus_glove_fields(tracking_dict(**{"hand_left.joint_positions": positions}))
    assert row is not None and row["left_hand_joint_valid"][7]
    assert row["left_hand_pose"][7, 3, 3] == 1.0


def test_pose_shapes_ordering_and_wrist_gating_are_unchanged():
    tracking = tracking_dict()
    row = build_manus_glove_fields(tracking)
    assert row is not None
    assert list(row) == ["left_hand_pose", "right_hand_pose", "left_hand_joint_valid", "right_hand_joint_valid"]
    assert row["left_hand_pose"].shape == row["right_hand_pose"].shape == (25, 4, 4)
    assert row["left_hand_pose"].dtype == np.float64
    # The wrapper and the original single-hand entry point agree with the new tuple-returning one.
    assert np.array_equal(convert_hand_pose(tracking, "left"), row["left_hand_pose"])
    assert np.array_equal(convert_hand(tracking, "right")[0], row["right_hand_pose"])
    assert build_manus_glove_fields(tracking_dict(**{"hand_right.joint_valid": _valid_mask(WRIST)})) is None


# --- skip reasons --------------------------------------------------------------


def test_a_hand_with_a_pose_has_no_skip_reason():
    pose, valid, reason = convert_hand(tracking_dict(), "left")
    assert pose is not None and valid.shape == (25,) and reason == SKIP_NONE


def test_an_invalid_wrist_gives_no_pose_but_still_reports_the_native_mask():
    pose, valid, reason = convert_hand(tracking_dict(**{"hand_left.joint_valid": _valid_mask(WRIST)}), "left")
    assert pose is None and reason == SKIP_WRIST_INVALID
    assert not valid[0] and valid[1:].all()


def test_a_non_finite_valid_joint_gives_non_finite_pose():
    positions = (np.arange(26 * 3, dtype=np.float32).reshape(26, 3) + 1.0) * 0.01
    positions[10, 0] = np.nan
    pose, _valid, reason = convert_hand(tracking_dict(**{"hand_right.joint_positions": positions}), "right")
    assert pose is None and reason == SKIP_NON_FINITE


def test_a_non_finite_value_on_an_invalid_joint_is_not_a_skip():
    positions = (np.arange(26 * 3, dtype=np.float32).reshape(26, 3) + 1.0) * 0.01
    positions[10, 0] = np.nan  # never converted, because the joint is invalid
    pose, _valid, reason = convert_hand(
        tracking_dict(**{"hand_right.joint_positions": positions, "hand_right.joint_valid": _valid_mask(10)}),
        "right",
    )
    assert pose is not None and reason == SKIP_NONE


def test_wrongly_shaped_hand_fields_give_malformed_hand_fields():
    tracking = dict(tracking_dict())
    tracking["hand_left.joint_valid"] = np.zeros(10, dtype=np.uint8)  # none valid, so it is never indexed
    pose, valid, reason = convert_hand(tracking, "left")
    assert pose is None and reason == SKIP_MALFORMED and valid.shape == (9,)
    assert _hand_skip_reason(np.zeros((25, 4, 4)), np.ones(24, dtype=bool)) == SKIP_MALFORMED
    assert _hand_skip_reason(np.zeros((24, 4, 4)), np.ones(25, dtype=bool)) == SKIP_MALFORMED


def test_a_one_sided_skip_reports_none_for_the_side_that_has_a_pose():
    row, reasons = build_manus_glove_row(tracking_dict(**{"hand_right.joint_valid": _valid_mask(WRIST)}))
    assert row is None and reasons == (SKIP_NONE, SKIP_WRIST_INVALID)
    row, reasons = build_manus_glove_row(tracking_dict(**{"hand_left.joint_valid": _valid_mask(WRIST)}))
    assert row is None and reasons == (SKIP_WRIST_INVALID, SKIP_NONE)


def test_both_sides_skipped_reports_each_reason():
    positions = (np.arange(26 * 3, dtype=np.float32).reshape(26, 3) + 1.0) * 0.01
    positions[10, 0] = np.nan
    row, reasons = build_manus_glove_row(
        tracking_dict(**{"hand_left.joint_valid": _valid_mask(WRIST), "hand_right.joint_positions": positions})
    )
    assert row is None and reasons == (SKIP_WRIST_INVALID, SKIP_NON_FINITE)


def test_a_row_with_both_hands_reports_no_skip():
    row, reasons = build_manus_glove_row(tracking_dict())
    assert row is not None and reasons == (SKIP_NONE, SKIP_NONE)


# --- TrackingSkipLog -----------------------------------------------------------


def test_an_empty_log_says_nothing_was_omitted():
    summary = TrackingSkipLog().summary()
    assert summary["ticks"] == 0 and summary["runs"] == []
    assert summary["itemised_runs_dropped"] == 0 and summary["ticks_without_sequence"] == 0
    assert summary["by_side_and_reason"] == {"left": {}, "right": {}}
    assert summary["unit"] == "tracking_frames"
    assert summary["reasons"] == {"1": "wrist_invalid", "2": "non_finite_pose", "3": "malformed_hand_fields"}


def test_consecutive_sequences_with_the_same_reasons_merge_into_one_run():
    log = TrackingSkipLog()
    for sequence in (10, 11, 12):
        log.record(sequence, SKIP_WRIST_INVALID, SKIP_NONE)
    summary = log.summary()
    assert summary["runs"] == [[10, 12, SKIP_WRIST_INVALID, SKIP_NONE, 3]] and summary["ticks"] == 3
    assert summary["by_side_and_reason"] == {"left": {"wrist_invalid": 3}, "right": {}}


def test_a_gap_in_the_sequence_or_a_change_of_reason_starts_a_new_run():
    log = TrackingSkipLog()
    log.record(1, SKIP_WRIST_INVALID, SKIP_NONE)
    log.record(3, SKIP_WRIST_INVALID, SKIP_NONE)  # tick 2 produced a row: not one run
    log.record(4, SKIP_NONE, SKIP_NON_FINITE)  # contiguous, but another side and reason
    summary = log.summary()
    assert summary["runs"] == [[1, 1, 1, 0, 1], [3, 3, 1, 0, 1], [4, 4, 0, 2, 1]]
    assert summary["by_side_and_reason"] == {"left": {"wrist_invalid": 2}, "right": {"non_finite_pose": 1}}


def test_totals_add_up_per_side_and_reason_across_runs():
    log = TrackingSkipLog()
    for sequence in (1, 2):
        log.record(sequence, SKIP_WRIST_INVALID, SKIP_WRIST_INVALID)
    log.record(9, SKIP_MALFORMED, SKIP_NONE)
    totals = log.summary()["by_side_and_reason"]
    assert totals == {"left": {"wrist_invalid": 2, "malformed_hand_fields": 1}, "right": {"wrist_invalid": 2}}


def test_a_tick_without_a_sequence_is_counted_but_starts_no_run_and_breaks_none():
    log = TrackingSkipLog()
    log.record(5, SKIP_WRIST_INVALID, SKIP_NONE)
    log.record(None, SKIP_WRIST_INVALID, SKIP_NONE)
    log.record(6, SKIP_WRIST_INVALID, SKIP_NONE)
    summary = log.summary()
    assert summary["ticks"] == 3 and summary["ticks_without_sequence"] == 1
    assert summary["runs"] == [[5, 6, 1, 0, 2]]
    assert summary["by_side_and_reason"] == {"left": {"wrist_invalid": 3}, "right": {}}


def test_runs_beyond_the_cap_are_counted_not_itemised(monkeypatch):
    monkeypatch.setattr(TrackingSkipLog, "MAX_RUNS", 2)
    log = TrackingSkipLog()
    for sequence in (1, 3, 5, 7):  # four separate runs
        log.record(sequence, SKIP_WRIST_INVALID, SKIP_NONE)
    summary = log.summary()
    assert len(summary["runs"]) == 2 and summary["itemised_runs_dropped"] == 2 and summary["ticks"] == 4
    assert summary["by_side_and_reason"]["left"] == {"wrist_invalid": 4}  # dropped runs still count
    log.record(8, SKIP_WRIST_INVALID, SKIP_NONE)  # the last itemised run ends at 3, so this is another new run
    summary = log.summary()
    assert summary["itemised_runs_dropped"] == 3
    assert summary["by_side_and_reason"]["left"] == {"wrist_invalid": 5}


def test_a_run_that_is_already_itemised_keeps_growing_after_the_cap_is_reached(monkeypatch):
    monkeypatch.setattr(TrackingSkipLog, "MAX_RUNS", 1)
    log = TrackingSkipLog()
    log.record(1, SKIP_WRIST_INVALID, SKIP_NONE)
    log.record(2, SKIP_WRIST_INVALID, SKIP_NONE)
    summary = log.summary()
    assert summary["runs"] == [[1, 2, 1, 0, 2]] and summary["itemised_runs_dropped"] == 0


def test_the_summary_is_json_serialisable_and_a_snapshot():
    log = TrackingSkipLog()
    log.record(1, SKIP_WRIST_INVALID, SKIP_NONE)
    summary = log.summary()
    json.dumps(summary)
    summary["runs"][0][4] = 99  # mutating the summary must not alter the log
    assert log.summary()["runs"] == [[1, 1, 1, 0, 1]]


# --- through the capture-frame conversion --------------------------------------


@pytest.mark.parametrize(
    ("overrides", "samples"),
    [
        ({}, 2),  # both hands tracked: head/controllers row and hand row
        ({"hand_left.joint_valid": _valid_mask(WRIST)}, 1),  # a hand omitted: only the controller row
    ],
)
def test_one_tracking_frame_yields_one_or_two_rows(overrides, samples):
    sources = [s.source for s in convert_capture_frame(_frame_with(1, **overrides))]
    assert len(sources) == samples and sources[0] == "pico_controller"


def test_one_tracking_frame_can_yield_no_rows():
    values = {
        "head.is_valid": 0,
        "hand_left.joint_valid": _valid_mask(WRIST),
    }
    log = TrackingSkipLog()
    assert convert_capture_frame(_frame_with(4, **values), skips=log) == []
    assert log.summary()["runs"] == [[4, 4, SKIP_WRIST_INVALID, SKIP_NONE, 1]]


def test_conversion_records_an_omitted_hand_with_sequence_side_and_reason():
    log = TrackingSkipLog()
    convert_capture_frame(_frame_with(7, **{"hand_right.joint_valid": _valid_mask(WRIST)}), skips=log)
    convert_capture_frame(_frame_with(8, **{"hand_right.joint_valid": _valid_mask(WRIST)}), skips=log)
    assert log.summary()["runs"] == [[7, 8, SKIP_NONE, SKIP_WRIST_INVALID, 2]]


def test_conversion_does_not_record_a_frame_that_produced_a_hand_row():
    log = TrackingSkipLog()
    convert_capture_frame(_frame_with(1), skips=log)
    assert log.summary()["ticks"] == 0


def test_conversion_counts_an_unsequenced_omitted_hand_separately():
    log = TrackingSkipLog()
    convert_capture_frame(_frame_with(None, **{"hand_left.joint_valid": _valid_mask(WRIST)}), skips=log)
    summary = log.summary()
    assert summary["ticks"] == 1 and summary["ticks_without_sequence"] == 1 and summary["runs"] == []


def test_conversion_without_a_log_still_omits_the_row():
    samples = convert_capture_frame(_frame_with(1, **{"hand_left.joint_valid": _valid_mask(WRIST)}))
    assert [s.source for s in samples] == ["pico_controller"]


def test_the_default_dispatch_hands_the_log_to_the_frame_conversion():
    log = TrackingSkipLog()
    convert_raw_item(_frame_with(3, **{"hand_left.joint_valid": _valid_mask(WRIST)}), skips=log)
    assert log.summary()["runs"] == [[3, 3, SKIP_WRIST_INVALID, SKIP_NONE, 1]]


def test_a_converted_hand_sample_carries_the_validity_fields_and_the_frame_sequence():
    (pico, manus) = convert_capture_frame(_tracking_frame(1_000_000_000, 1_000_000_000))
    assert pico.source_sequence == manus.source_sequence
    assert set(manus.fields) == {f.name for f in MANUS_GLOVE_SPEC.fields}


# --- a recorded take, read back -------------------------------------------------


async def test_a_recorded_take_stores_masks_and_sequences_and_itemises_the_omitted_hand_ticks(tmp_path):
    coordinator = RecordingSessionCoordinator(
        make_config_factory(tmp_path, numeric_sources=(PICO_CONTROLLER_SPEC, MANUS_GLOVE_SPEC)),
        queue_capacity=64,
        readiness_check=ALWAYS_READY,
    )
    await coordinator.open()
    coordinator.set_task("t")
    episode = await coordinator.start_episode()
    for sequence in range(10):
        overrides = {}
        if sequence in (3, 4):
            overrides["hand_left.joint_valid"] = _valid_mask(WRIST)  # left hand lost for two ticks
        elif sequence == 6:
            overrides["hand_right.joint_valid"] = _valid_mask(8)  # one right joint invalid: still a row
        coordinator.on_capture_frame(_frame_with(100 + sequence, **overrides))
    result = await coordinator.stop_episode(episode.episode_id)
    await coordinator.close()
    assert result.disposition is Disposition.KEPT

    reader = EpisodeReader(result.final_path)
    assert reader.has_joint_validity("manus_glove", "left") and reader.has_joint_validity("manus_glove", "right")
    rows = list(reader.numeric_rows("manus_glove"))
    assert [r.source_sequence for r in rows] == [100, 101, 102, 105, 106, 107, 108, 109]
    stored_right = rows[4].fields["right_hand_joint_valid"]
    assert stored_right.tolist() == (_valid_mask(8)[1:] != 0).tolist()
    assert np.all(rows[4].fields["right_hand_pose"][~stored_right] == 0.0)
    # The pico rows of the omitted ticks are still there: only the glove row is omitted.
    assert reader.row_count("pico_controller") == 10
    skips = reader.tracking_skips()
    assert skips["runs"] == [[103, 104, SKIP_WRIST_INVALID, SKIP_NONE, 2]] and skips["ticks"] == 2
