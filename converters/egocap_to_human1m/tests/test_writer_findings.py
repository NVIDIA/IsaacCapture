# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Writer findings: warnings are recorded and never block or retry; a genuine write failure is isolated to its take."""

import importlib

import pytest
import synth

import egocap_to_human1m as converter

convert_module = importlib.import_module("egocap_to_human1m.convert")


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


def _group_with_a_wrong_omitted_count(make_take, delivery, monkeypatch):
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
    delivery["shard"] = {"max_episodes": 2}


def test_a_writer_warning_keeps_every_take_and_is_reported_once_written(make_take, out_dir, delivery, monkeypatch):
    from data_quality_toolkit.human1m import writer

    _group_with_a_wrong_omitted_count(make_take, delivery, monkeypatch)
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
    assert report.ok and any(f.severity == "warning" for t in report.takes for f in t.findings)
    assert [p.name for p in out_dir.glob("shard-*")] == ["shard-0000"]
    owner = synth.read_data(out_dir / "shard-0000").column("episode_index").to_pylist()
    assert {0: owner.count(0), 1: owner.count(1)} == {0: 30, 1: 27}  # b omitted three exposures, all kept as rows


def _fail_take(monkeypatch, episode_id):
    """Make the writer refuse one take; return how often each take was written."""
    calls = {}
    real = convert_module._write_take

    def write(shard, item, delivery, encoders):
        calls[item.episode_id] = calls.get(item.episode_id, 0) + 1
        if item.episode_id == episode_id:
            raise convert_module._Refused("the writer refused the episode")
        return real(shard, item, delivery, encoders)

    monkeypatch.setattr(convert_module, "_write_take", write)
    return calls


def test_a_write_failure_in_a_group_is_isolated_and_the_failed_take_is_not_retried_again(
    make_take, out_dir, delivery, monkeypatch
):
    make_take(synth.Spec(episode_id="a"), session="s1")
    make_take(synth.Spec(episode_id="b"), session="s2")
    make_take(synth.Spec(episode_id="c"), session="s3")
    delivery["shard"] = {"max_episodes": 3}
    calls = _fail_take(monkeypatch, "b")
    report = converter.convert(make_take.archive, out_dir, metadata=delivery)
    assert calls == {"a": 2, "b": 2, "c": 1}  # c was never reached in the group; the failed b is not repeated
    published = sorted(t.episode_id for t in report.takes if t.output)
    assert published == ["a", "c"]
    (b,) = [t for t in report.takes if t.episode_id == "b"]
    assert any(f.code == "writer.refused" and f.blocking for f in b.findings)
    assert not any(f.blocking for t in report.takes if t.episode_id != "b" for f in t.findings)
    ids = [i for s in sorted(out_dir.glob("shard-*")) for i in synth.read_episodes(s).column("episode_id").to_pylist()]
    assert sorted(ids) == ["a", "c"]


def test_a_failed_singleton_is_written_once_and_publishes_nothing(make_take, out_dir, delivery, monkeypatch):
    make_take(synth.Spec(episode_id="a"), session="s1")
    delivery["shard"] = {"max_episodes": 1}
    calls = _fail_take(monkeypatch, "a")
    report = converter.convert(make_take.archive, out_dir, metadata=delivery)
    assert calls == {"a": 1}
    assert not report.ok and not out_dir.exists()
