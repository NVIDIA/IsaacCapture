# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import synth

import egocap_to_human1m as converter


def test_inspect_reports_counts_hashes_and_missing_evidence(make_take):
    spec = synth.Spec(frames=12)
    take = make_take(spec)
    before = synth.sha_tree(make_take.archive)
    listing = sorted(p.name for p in make_take.archive.rglob("*"))
    meta = {"version": 1}  # no controller_T_glove, no confidence, no episode metadata
    report = converter.inspect(take, metadata=meta)
    assert len(report.takes) == 1
    t = report.takes[0]
    assert t.streams["cameras"] == {"head_camera": 12, "left_cam": 12}
    assert set(t.streams["tracking"]) == {"pico_controller", "manus_glove"}
    assert all(n > 12 for n in t.streams["tracking"].values())
    assert t.source_hashes["tree"]
    assert any(k.endswith("head_camera.mp4") for k in t.source_hashes)
    evidence = {f.detail.get("evidence") for f in t.findings if f.code == "evidence.missing"}
    assert "head_pose" not in evidence
    unavailable = {f.detail.get("evidence") for f in t.findings if f.code == "evidence.unavailable"}
    assert {"controller_to_glove_offsets", "joint_basis"} <= unavailable
    assert all(f.severity == "warning" for f in t.findings if f.code == "evidence.unavailable")
    assert not report.ok
    assert synth.sha_tree(make_take.archive) == before
    assert sorted(p.name for p in make_take.archive.rglob("*")) == listing


def test_inspect_without_metadata_writes_nothing(make_take, tmp_path):
    take = make_take()
    before = sorted(tmp_path.rglob("*"))
    report = converter.inspect(take)
    assert report.takes
    assert sorted(tmp_path.rglob("*")) == before


def test_inspect_complete_delivery_has_no_blocking_findings(make_take, delivery):
    report = converter.inspect(make_take(), metadata=delivery)
    assert report.ok, synth.blocking_codes(report)
    assert report.takes[0].frames > 0


def test_inspect_backfills_missing_episode_metadata_keys(make_take, delivery):
    delivery["episode_metadata"].pop("country")
    delivery["episode_metadata"].pop("scene")
    report = converter.inspect(make_take(), metadata=delivery)
    warns = {f.detail["key"] for f in report.takes[0].findings if f.code == "backfill.metadata"}
    assert warns == {"country", "scene"}
    assert all(f.severity == "warning" for f in report.takes[0].findings if f.code == "backfill.metadata")
    assert report.ok


def test_inspect_derives_an_id_for_a_take_without_a_recorded_episode_id(make_take, delivery):
    make_take(synth.Spec(episode_id="kept"), session="s1")
    make_take(synth.Spec(episode_id=None, frames=14), session="s2")
    report = converter.inspect(make_take.archive, metadata=delivery)
    by_origin = {t.episode_id_origin: t for t in report.takes}
    assert set(by_origin) == {"recorded", "derived"}
    assert by_origin["recorded"].episode_id == "kept"
    assert by_origin["derived"].episode_id
    assert "episode_id.derived" in {f.code for f in by_origin["derived"].findings}


def test_inspect_flags_aligned_copy(make_take, delivery):
    take = make_take(synth.Spec(attrs={"index_source": "raw"}))
    report = converter.inspect(take, metadata=delivery)
    assert "source.aligned" in synth.blocking_codes(report)


def test_discovery_skips_quarantined_and_pending(make_take, delivery):
    make_take(synth.Spec(episode_id="good"), session="s", episode="episode_0")
    make_take(synth.Spec(episode_id="bad"), session="s/_quarantine/x", episode="episode_1")
    pending = make_take(synth.Spec(episode_id="pend"), session="s", episode="episode_2")
    renamed = pending.with_name("episode_2.pending")
    pending.rename(renamed)
    make_take(synth.Spec(episode_id="second"), session="s", episode="episode_3")
    report = converter.inspect(make_take.archive / "s", metadata=delivery)
    ids = [t.episode_id for t in report.takes]
    assert ids == ["good", "second"]


def test_inspect_flags_quarantined_attr(make_take, delivery):
    take = make_take(synth.Spec(attrs={"quarantined": True}))
    assert "source.quarantined" in synth.blocking_codes(converter.inspect(take, metadata=delivery))


def test_inspect_missing_glove_stream_is_reported_as_unavailable_not_blocking(make_take, delivery):
    take = make_take(synth.Spec(streams=("pico_controller",)))
    report = converter.inspect(take, metadata=delivery)
    assert not synth.blocking_codes(report)
    assert "source.missing" not in synth.codes(report)
    assert "evidence.unavailable" in synth.codes(report)


def test_inspect_empty_directory(tmp_path):
    (tmp_path / "empty").mkdir()
    report = converter.inspect(tmp_path / "empty")
    assert "source.empty" in synth.blocking_codes(report)


def test_inspect_missing_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        converter.inspect(tmp_path / "nope")


def test_inspect_requires_hand_evidence(make_take, delivery):
    delivery["hands"] = {}
    report = converter.inspect(make_take(), metadata=delivery)
    evidence = {f.detail.get("evidence") for f in report.takes[0].findings if f.code == "evidence.missing"}
    assert "hand_visibility_and_confidence" in evidence
    assert not report.ok


def test_inspect_reports_correspondence_and_ledger(take, delivery):
    t = converter.inspect(take, metadata=delivery).takes[0]
    assert t.streams["correspondence"]["head_camera"]["timing"] == "qualified"
    assert t.streams["correspondence"]["head_camera"]["verified_by_content"] is False
    assert t.streams["ledger"]["head_camera"] == {"recorded": 12, "selected": 12}
