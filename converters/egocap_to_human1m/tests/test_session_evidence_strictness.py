# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Session and delivery evidence that exists but is unusable blocks the take; evidence never supplied does not."""

import json

import pytest
import synth

import egocap_to_human1m as converter
from egocap_to_human1m.native import Take

meta = converter.metadata

EXTRINSICS = "head_camera_extrinsics.json"


def _convert(take, out, delivery):
    return converter.convert(take, out, metadata=delivery)


def _head_reason(delivery, take):
    return meta.head_T_camera(meta.load(delivery), Take(take))[2]


def _write_extrinsics(take, content):
    synth.set_writable(take.parent)
    (take.parent / EXTRINSICS).write_text(content)


@pytest.mark.parametrize("folder", ["session", "parent"])
def test_extrinsics_found_in_the_session_or_its_parent_are_not_absent(make_take, delivery, folder):
    take = make_take(synth.Spec(extrinsics=False))
    target = take.parent if folder == "session" else take.parent.parent
    synth.set_writable(take.parent)
    (target / EXTRINSICS).write_text("{not json")
    reason = _head_reason(delivery, take)
    assert reason and not isinstance(reason, meta.Absent)


def test_no_extrinsics_file_anywhere_is_absent(make_take, delivery):
    take = make_take(synth.Spec(extrinsics=False))
    assert isinstance(_head_reason(delivery, take), meta.Absent)


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[1, 2, 3]",
        "17",
        json.dumps({"unrelated": 1}),
        json.dumps({"T_headset_camera": synth.HEAD_T_CAMERA.tolist()}),
    ],
    ids=["invalid_json", "list", "scalar", "missing_key", "only_legacy_key"],
)
def test_an_existing_extrinsics_file_that_is_unusable_blocks(make_take, delivery, out_dir, content):
    take = make_take()
    _write_extrinsics(take, content)
    assert not isinstance(_head_reason(delivery, take), meta.Absent)
    report = _convert(take, out_dir, delivery)
    assert not report.ok
    assert "evidence.missing" in synth.blocking_codes(report)
    assert not out_dir.exists()


def test_the_legacy_convention_requires_the_legacy_key(make_take, delivery, out_dir):
    delivery["transforms"]["convention"] = meta.LEGACY_CONVENTION
    delivery["transforms"]["controller_T_glove"] = None
    take = make_take()
    _write_extrinsics(take, json.dumps({"T_headset_camera_openxr": synth.HEAD_T_CAMERA.tolist()}))
    reason = _head_reason(delivery, take)
    assert reason and not isinstance(reason, meta.Absent)
    assert "T_headset_camera" in reason


@pytest.mark.parametrize("supplied", [17, [1, 2], "left"], ids=["scalar", "list", "string"])
def test_a_controller_offset_that_is_not_a_mapping_blocks(make_take, delivery, out_dir, supplied):
    delivery["transforms"]["controller_T_glove"] = supplied
    reason = meta.controller_T_glove(meta.load(delivery))[1]
    assert reason and not isinstance(reason, meta.Absent)
    report = _convert(make_take(synth.Spec(legacy_glove=True)), out_dir, delivery)
    assert not report.ok
    assert "evidence.missing" in synth.blocking_codes(report)


def test_a_missing_controller_offset_stays_unavailable(make_take, delivery, out_dir):
    delivery["transforms"].pop("controller_T_glove")
    assert isinstance(meta.controller_T_glove(meta.load(delivery))[1], meta.Absent)
    report = _convert(make_take(synth.Spec(legacy_glove=True)), out_dir, delivery)
    assert report.ok, synth.blocking_codes(report)
    assert "evidence.missing" not in synth.codes(report)


@pytest.mark.parametrize("content", ["{not json", "[1, 2]"], ids=["invalid_json", "list"])
def test_a_present_wrist_offsets_file_that_is_unusable_blocks(make_take, delivery, out_dir, content):
    delivery["transforms"].update(
        convention=meta.LEGACY_CONVENTION,
        controller_T_glove="from_session",
        legacy_joint_frame={"z_deg": {"left": 90, "right": -90}, "flip_deg": [0, 180, 0]},
    )
    take = make_take(synth.Spec(legacy_extrinsics=True))
    synth.set_writable(take.parent)
    (take.parent / "wrist_calibration_offsets.json").write_text(content)
    reason = meta.controller_T_glove(meta.load(delivery), Take(take))[1]
    assert reason and not isinstance(reason, meta.Absent)
    report = _convert(take, out_dir, delivery)
    assert not report.ok
    assert "evidence.missing" in synth.blocking_codes(report)


def test_empty_wrist_offsets_block_even_when_the_joint_frame_is_omitted(make_take, delivery):
    delivery["transforms"].update(convention=meta.LEGACY_CONVENTION, controller_T_glove="from_session")
    delivery["transforms"].pop("legacy_joint_frame", None)
    take = make_take(synth.Spec(legacy_extrinsics=True))
    synth.set_writable(take.parent)
    (take.parent / "wrist_calibration_offsets.json").write_text("{}")
    reason = meta.controller_T_glove(meta.load(delivery), Take(take))[1]
    assert reason and not isinstance(reason, meta.Absent)


def test_valid_wrist_offsets_with_an_omitted_joint_frame_stay_unavailable(make_take, delivery):
    delivery["transforms"].update(convention=meta.LEGACY_CONVENTION, controller_T_glove="from_session")
    delivery["transforms"].pop("legacy_joint_frame", None)
    take = make_take(synth.Spec(legacy_extrinsics=True, legacy_wrist_offsets=True))
    assert isinstance(meta.controller_T_glove(meta.load(delivery), Take(take))[1], meta.Absent)


def test_a_controller_offset_mapping_without_left_and_right_blocks(make_take, delivery, out_dir):
    delivery["transforms"]["controller_T_glove"] = {"Left": [[1.0]], "Right": [[1.0]]}
    reason = meta.controller_T_glove(meta.load(delivery))[1]
    assert reason and not isinstance(reason, meta.Absent)
    assert not _convert(make_take(synth.Spec(legacy_glove=True)), out_dir, delivery).ok


def test_an_empty_controller_offset_mapping_stays_unavailable(delivery):
    delivery["transforms"]["controller_T_glove"] = {}
    assert isinstance(meta.controller_T_glove(meta.load(delivery))[1], meta.Absent)


def test_a_head_transform_string_other_than_from_session_blocks(make_take, delivery):
    delivery["transforms"]["head_T_camera"] = "identity"
    reason = _head_reason(delivery, make_take())
    assert reason and not isinstance(reason, meta.Absent)
    assert "identity" in reason
