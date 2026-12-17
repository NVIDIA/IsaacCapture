# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``shard.validation`` selects the writer's level; the converter passes it through; nothing else changes it."""

import importlib

import pytest
import synth

import egocap_to_human1m as converter
from egocap_to_human1m import metadata as meta

convert_module = importlib.import_module("egocap_to_human1m.convert")

LEVELS = ["none", "integrity", "capture", "audit"]


def _delivery(**shard):
    data = synth.delivery_dict()
    data["shard"] = {"max_episodes": 100, **shard}
    return data


@pytest.mark.parametrize("level", LEVELS)
def test_each_level_is_accepted_and_shows_in_the_policy(level):
    loaded = meta.load(_delivery(validation=level))
    assert loaded.validation_level == level
    assert loaded.policy()["writer_validation"] == level


def test_the_default_is_audit():
    loaded = meta.load(synth.delivery_dict())
    assert loaded.validation_level == "audit"
    assert loaded.policy()["writer_validation"] == "audit"


@pytest.mark.parametrize("bad", ["off", "NONE", "Audit", "", None, 0, ["audit"]])
def test_any_other_value_is_rejected(bad):
    with pytest.raises(ValueError, match="shard.validation"):
        meta.load(_delivery(validation=bad))


@pytest.mark.parametrize("level", LEVELS)
def test_convert_passes_the_level_to_the_writer(make_take, out_dir, delivery, monkeypatch, level):
    from data_quality_toolkit.human1m import writer

    seen = []
    real = writer.begin_shard

    def spy(*args, **kwargs):
        seen.append(kwargs.get("validation_level"))
        return real(*args, **kwargs)

    monkeypatch.setattr(writer, "begin_shard", spy)
    delivery["shard"]["validation"] = level
    report = converter.convert(make_take(), out_dir, metadata=delivery)
    assert seen == [level]
    assert report.policy["writer_validation"] == level


def test_convert_defaults_the_writer_to_audit(make_take, out_dir, delivery, monkeypatch):
    from data_quality_toolkit.human1m import writer

    seen = []
    real = writer.begin_shard
    monkeypatch.setattr(writer, "begin_shard", lambda *a, **k: seen.append(k.get("validation_level")) or real(*a, **k))
    converter.convert(make_take(), out_dir, metadata=delivery)
    assert seen == ["audit"]


def test_policy_says_whether_the_writer_verified_the_shard():
    assert meta.load(_delivery(validation="none")).policy()["writer_verified_shard"] is False
    assert meta.load(_delivery(validation="integrity")).policy()["writer_verified_shard"] is True


def test_gaps_declare_only_the_omitted_exposures():
    from types import SimpleNamespace

    assert convert_module._gaps(SimpleNamespace(omitted=0)) is None
    timing = convert_module._gaps(SimpleNamespace(omitted=3))
    assert timing.omitted_frames == 3


def test_a_rate_off_the_nominal_is_a_warning_not_a_block(make_take, out_dir, delivery):
    delivery["overrides"] = {"fps": 24}  # the take's 30 fps exposures against a nominal 24
    report = converter.inspect(make_take(), metadata=delivery)
    (finding,) = [f for f in report.takes[0].findings if f.code == "capture.irregular_rate"]
    assert finding.severity == "warning" and not finding.blocking
    assert finding.detail["nominal_fps"] == 24
    assert finding.detail["measured_fps"] == pytest.approx(30.0, rel=0.02)


def test_a_rate_at_the_nominal_raises_no_warning(make_take, delivery):
    report = converter.inspect(make_take(), metadata=delivery)
    assert "capture.irregular_rate" not in synth.codes(report)
