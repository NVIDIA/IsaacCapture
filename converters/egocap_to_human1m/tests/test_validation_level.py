# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``shard.validation`` selects the writer's level and ``shard.validation_policy`` its strictness; the converter
passes both through; nothing else changes them."""

import importlib

import pytest
import synth

import egocap_to_human1m as converter

meta = converter.metadata

convert_module = importlib.import_module("egocap_to_human1m.convert")

LEVELS = ["integrity", "capture", "audit"]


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


def test_the_removed_none_level_is_rejected_naming_the_replacement():
    with pytest.raises(ValueError, match="validation_policy: warn"):
        meta.load(_delivery(validation="none"))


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


@pytest.mark.parametrize("policy", ["strict", "warn"])
def test_each_policy_is_accepted_and_passed_to_the_writer(make_take, out_dir, delivery, monkeypatch, policy):
    from data_quality_toolkit.human1m import writer

    seen = []
    real = writer.begin_shard
    monkeypatch.setattr(writer, "begin_shard", lambda *a, **k: seen.append(k["validation_policy"]) or real(*a, **k))
    delivery["shard"]["validation_policy"] = policy
    report = converter.convert(make_take(), out_dir, metadata=delivery)
    assert seen == [policy] and report.policy["writer_validation_policy"] == policy


def test_the_default_policy_is_strict():
    assert meta.load(synth.delivery_dict()).policy()["writer_validation_policy"] == "strict"


@pytest.mark.parametrize("bad", ["off", "none", "Warn", "", None])
def test_any_other_policy_is_rejected(bad):
    with pytest.raises(ValueError, match="validation_policy"):
        meta.load(_delivery(validation_policy=bad))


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


def _group_with_a_wrong_omitted_count(make_take, delivery, monkeypatch, policy):
    """Two takes in one shard; the second declares one more omitted exposure than its timeline shows."""
    from types import SimpleNamespace

    make_take(synth.Spec(episode_id="a", frames=30), session="s1")
    make_take(synth.Spec(episode_id="b", frames=30, drop_wrist_frame=(5, 6, 15)), session="s2")
    real = convert_module._gaps
    monkeypatch.setattr(
        convert_module, "_gaps", lambda plan: real(SimpleNamespace(omitted=plan.omitted + 1)) if plan.omitted else None
    )
    delivery["alignment"] = {"missing_view": "omit"}
    delivery["overrides"] = {"fps": 30}
    delivery["shard"] = {"max_episodes": 2, "validation_policy": policy}


def test_warn_writes_a_group_once_keeps_every_take_and_records_the_warning(make_take, out_dir, delivery, monkeypatch):
    from data_quality_toolkit.human1m import writer

    _group_with_a_wrong_omitted_count(make_take, delivery, monkeypatch, "warn")
    opened = []
    real = writer.begin_shard
    monkeypatch.setattr(writer, "begin_shard", lambda *a, **k: opened.append(a[0]) or real(*a, **k))
    report = converter.convert(make_take.archive, out_dir, metadata=delivery)
    assert report.ok, synth.blocking_codes(report)
    assert len(opened) == 1  # no retry per take
    assert sorted(t.episode_id for t in report.takes if t.output) == ["a", "b"]
    (b,) = [t for t in report.takes if t.episode_id == "b"]
    warned = [f for f in b.findings if f.code == "writer.video.fps"]
    assert warned and all(f.severity == "warning" and not f.blocking for f in warned)
    assert converter.validate(out_dir).ok


def test_strict_blocks_the_take_with_the_wrong_omitted_count(make_take, out_dir, delivery, monkeypatch):
    _group_with_a_wrong_omitted_count(make_take, delivery, monkeypatch, "strict")
    report = converter.convert(make_take.archive, out_dir, metadata=delivery)
    (b,) = [t for t in report.takes if t.episode_id == "b"]
    assert any(f.code == "writer.video.fps" and f.blocking for f in b.findings)
    assert [t.episode_id for t in report.takes if t.output] == ["a"]
