# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Reading back per-joint validity masks and the recorded hand-skip log, and what an older episode says instead."""

import numpy as np
import pytest
import zarr

from egocap.recording.dataset_reader import EpisodeReader
from egocap.recording.episode_layout import write_episode_attributes
from egocap.recording.episode_store import EpisodeStore, FieldSpec, NumericSourceSpec

ROWS = 4
SEQUENCES = [10, 11, None, 14]
SPEC = NumericSourceSpec(
    "glove",
    (
        FieldSpec("left_hand_pose", "float64", (25, 4, 4)),
        FieldSpec("left_hand_joint_valid", "bool", (25,)),
        FieldSpec("right_hand_joint_valid", "bool", (25,)),
    ),
)
SKIPS = {"unit": "tracking_frames", "ticks": 2, "runs": [[12, 13, 1, 0, 2]], "itemised_runs_dropped": 0}


def _mask(row: int, side_offset: int = 0) -> np.ndarray:
    """A distinct mask per row: joint ``row + side_offset`` is invalid, the rest valid."""
    mask = np.ones(25, dtype=bool)
    mask[row + side_offset] = False
    return mask


def _episode(path, *, skips=SKIPS):
    """A glove episode with per-row masks and sequences, plus a capture session when ``skips`` is not None."""
    store = EpisodeStore(path, (SPEC,), ())
    for i in range(ROWS):
        fields = {
            "left_hand_pose": np.eye(4) * i + np.zeros((25, 4, 4)),
            "left_hand_joint_valid": _mask(i),
            "right_hand_joint_valid": _mask(i, 5),
        }
        store.append_numeric("glove", float(i), float(i) + 0.01, fields, source_sequence=SEQUENCES[i])
    store.seal()
    if skips is not None:
        write_episode_attributes(
            path, {"capture_session": {"pipeline": {"status": "complete", "tracking_skips": skips}}}
        )
    return path


def test_the_masks_are_returned_as_row_fields_with_their_dtype_and_shape(tmp_path):
    rows = list(EpisodeReader(_episode(tmp_path / "ep")).numeric_rows("glove"))
    for i, row in enumerate(rows):
        assert row.fields["left_hand_joint_valid"].dtype == bool and row.fields["left_hand_joint_valid"].shape == (
            25,
        )
        assert np.array_equal(row.fields["left_hand_joint_valid"], _mask(i))
        assert np.array_equal(row.fields["right_hand_joint_valid"], _mask(i, 5))


def test_the_source_sequence_comes_back_with_the_masks(tmp_path):
    rows = list(EpisodeReader(_episode(tmp_path / "ep")).numeric_rows("glove"))
    assert [r.source_sequence for r in rows] == SEQUENCES


def test_the_spec_read_back_declares_the_masks(tmp_path):
    spec = EpisodeReader(_episode(tmp_path / "ep")).numeric_spec("glove")
    masks = {f.name: (f.dtype, tuple(f.shape)) for f in spec.fields if f.name.endswith("joint_valid")}
    assert masks == {"left_hand_joint_valid": ("bool", (25,)), "right_hand_joint_valid": ("bool", (25,))}


def test_the_recorded_skip_log_is_returned_whole(tmp_path):
    assert EpisodeReader(_episode(tmp_path / "ep")).tracking_skips() == SKIPS


def test_an_empty_skip_log_is_a_recorded_statement_that_nothing_was_omitted(tmp_path):
    empty = {"unit": "tracking_frames", "ticks": 0, "runs": []}
    skips = EpisodeReader(_episode(tmp_path / "ep", skips=empty)).tracking_skips()
    assert skips == empty and skips is not None


def test_has_joint_validity_is_per_side_and_false_for_an_absent_mask(tmp_path):
    reader = EpisodeReader(_episode(tmp_path / "ep"))
    assert reader.has_joint_validity("glove", "right") and reader.has_joint_validity("glove", "left")
    assert not reader.has_joint_validity("glove", "middle")


def test_has_joint_validity_is_false_for_a_source_absent_from_the_episode(tmp_path):
    assert not EpisodeReader(_episode(tmp_path / "ep")).has_joint_validity("no_such_source", "left")


def test_an_episode_from_before_these_fields_says_unknown_not_none_omitted(tmp_path):
    path = _episode(tmp_path / "ep", skips=None)
    group = zarr.open_group(str(path), mode="r+")
    for name in ("left_hand_joint_valid", "right_hand_joint_valid"):
        del group["glove"][name]
    del group["glove"]["source_sequence"]
    reader = EpisodeReader(path)
    assert not reader.has_joint_validity("glove", "left") and not reader.has_joint_validity("glove", "right")
    assert reader.tracking_skips() is None  # unknown: never an empty record that reads as "none omitted"
    assert "capture_session" not in reader.attributes()
    assert [r.source_sequence for r in reader.numeric_rows("glove")] == [None] * ROWS
    assert set(next(iter(reader.numeric_rows("glove"))).fields) == {"left_hand_pose"}


@pytest.mark.parametrize(
    "session",
    [
        None,
        {},
        {"pipeline": None},
        {"pipeline": {}},
        {"pipeline": {"tracking_skips": None}},
        {"pipeline": {"tracking_skips": []}},
    ],
)
def test_a_capture_session_that_does_not_carry_a_skip_log_gives_none(tmp_path, session):
    path = _episode(tmp_path / "ep", skips=None)
    write_episode_attributes(path, {"capture_session": session})
    assert EpisodeReader(path).tracking_skips() is None


def test_attributes_are_a_plain_copy_of_the_episode_metadata(tmp_path):
    reader = EpisodeReader(_episode(tmp_path / "ep"))
    attrs = reader.attributes()
    assert attrs["capture_session"]["pipeline"]["tracking_skips"] == SKIPS
    attrs.clear()
    assert reader.attributes()  # changing the copy changes nothing
