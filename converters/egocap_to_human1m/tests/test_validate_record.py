# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``validate`` reports a malformed or incomplete delivery record instead of raising or passing."""

import json
import shutil

import pytest
import synth

import egocap_to_human1m as converter


def _codes(report):
    return {f.code for f in report.findings}


@pytest.fixture
def delivered(make_take, out_dir, delivery):
    assert converter.convert(make_take(synth.Spec(frames=12)), out_dir, metadata=delivery).ok
    return out_dir


def _edit(out, change):
    path = out / "delivery.json"
    record = json.loads(path.read_text())
    change(record)
    path.write_text(json.dumps(record))


def test_a_record_member_of_the_wrong_type_is_a_finding_not_a_traceback(delivered):
    _edit(delivered, lambda r: r.update(outputs=[]))
    assert "verify.record" in _codes(converter.validate(delivered))


def test_a_shard_missing_from_the_record_is_reported(delivered):
    shutil.copytree(delivered / "shard-0000", delivered / "shard-0001")
    report = converter.validate(delivered)
    assert "verify.shards" in _codes(report)


def test_a_shard_name_that_escapes_the_delivery_is_refused(delivered):
    _edit(delivered, lambda r: r.update(shards=["../elsewhere"]))
    assert "verify.record" in _codes(converter.validate(delivered))
