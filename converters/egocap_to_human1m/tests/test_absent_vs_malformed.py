# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evidence never supplied leaves the hand geometry unavailable; the same input supplied unusable blocks the take."""

import numpy as np
import pytest
import synth

import egocap_to_human1m as converter
from egocap_to_human1m import metadata as meta

NOT_RIGID = np.diag([2.0, 1.0, 1.0, 1.0]).tolist()
SHORT_BASIS = np.broadcast_to(np.eye(4), (20, 4, 4)).tolist()  # 20 joints, 21 required
INPUTS = ["controller_to_glove_offsets", "joint_basis"]


def _convert(take, out, delivery):
    return converter.convert(take, out, metadata=delivery)


def _findings(report, code):
    return sorted(f.detail.get("evidence") for f in report.takes[0].findings if f.code == code)


def _omit(delivery, what):
    delivery["transforms"].pop("controller_T_glove" if what == "controller_to_glove_offsets" else "joint_basis")


def _spoil(delivery, what):
    if what == "controller_to_glove_offsets":
        delivery["transforms"]["controller_T_glove"]["right"] = NOT_RIGID
    else:
        delivery["transforms"]["joint_basis"] = SHORT_BASIS


def _reason(delivery, what):
    loaded = meta.load(delivery)
    return meta.controller_T_glove(loaded)[1] if what == "controller_to_glove_offsets" else meta.joint_basis(loaded)[1]


@pytest.mark.parametrize("what", INPUTS)
def test_an_absent_input_leaves_the_geometry_unavailable(make_take, out_dir, delivery, what):
    _omit(delivery, what)
    report = _convert(make_take(synth.Spec(legacy_glove=True)), out_dir, delivery)
    assert report.ok, synth.blocking_codes(report)
    assert what in _findings(report, "evidence.unavailable")
    assert "evidence.missing" not in synth.codes(report)


@pytest.mark.parametrize("what", INPUTS)
def test_the_same_input_supplied_unusable_blocks(make_take, out_dir, delivery, what):
    _spoil(delivery, what)
    report = _convert(make_take(synth.Spec(legacy_glove=True)), out_dir, delivery)
    assert not report.ok
    assert what in _findings(report, "evidence.missing")
    assert what not in _findings(report, "evidence.unavailable")
    assert not out_dir.exists()


@pytest.mark.parametrize("what", INPUTS)
def test_absent_and_unusable_reasons_are_different_types(delivery, what):
    _omit(delivery, what)
    assert isinstance(_reason(delivery, what), meta.Absent)
    fresh = synth.delivery_dict()
    _spoil(fresh, what)
    reason = _reason(fresh, what)
    assert reason and not isinstance(reason, meta.Absent)


def test_an_unusable_input_blocks_even_when_the_other_is_absent(make_take, out_dir, delivery):
    _omit(delivery, "joint_basis")
    _spoil(delivery, "controller_to_glove_offsets")
    report = _convert(make_take(synth.Spec(legacy_glove=True)), out_dir, delivery)
    assert not report.ok
    assert _findings(report, "evidence.missing") == ["controller_to_glove_offsets"]


def test_a_missing_convention_blocks_only_while_transforms_are_supplied(make_take, out_dir, delivery):
    delivery["transforms"].pop("convention")
    blocked = _convert(make_take(synth.Spec(legacy_glove=True)), out_dir, delivery)
    assert not blocked.ok and "controller_to_glove_offsets" in _findings(blocked, "evidence.missing")
    _omit(delivery, "controller_to_glove_offsets")
    _omit(delivery, "joint_basis")
    report = _convert(make_take(synth.Spec(legacy_glove=True)), out_dir, delivery)
    assert report.ok, synth.blocking_codes(report)
    assert "evidence.missing" not in synth.codes(report)
