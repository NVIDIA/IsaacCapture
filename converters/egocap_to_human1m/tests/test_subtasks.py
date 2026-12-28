# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""T2 subtasks on the corrected reference clock, adjusted to the delivered rows."""

import pyarrow.parquet as pq
import pytest
import synth

import egocap_to_human1m as converter

T0 = synth.T0


def _convert(take, out, delivery):
    return converter.convert(take, out, metadata=delivery)


def _supply(delivery, items, episode="ep-0001"):
    delivery["subtasks"] = {episode: items}


def _item(label, start, end, **attributes):
    out = {"label": label, "source_id": "annotator", "start": T0 + start, "end": T0 + end}
    if attributes:
        out["attributes"] = attributes
    return out


def _stored(out_dir):
    rows = pq.read_table(out_dir / "shard-0000" / "meta" / "chunk_000" / "subtasks.parquet").to_pylist()
    return sorted((r["subtask"], r["timestamp_start"], r["timestamp_end"]) for r in rows)


def _tiers(out_dir):
    return synth.read_episodes(out_dir / "shard-0000").column("annotation_tier").to_pylist()


def test_tier_t1_without_subtasks(take, out_dir, delivery):
    report = _convert(take, out_dir, delivery)
    assert report.ok
    assert _tiers(out_dir) == ["T1"]
    assert report.takes[0].streams["subtasks"] == {"tier": "T1", "occurrences": 0}


def test_subtasks_for_another_episode_leave_this_one_t1(take, out_dir, delivery):
    _supply(delivery, [_item("a", 0, 100)], episode="someone-else")
    assert _convert(take, out_dir, delivery).ok
    assert _tiers(out_dir) == ["T1"]


def test_complete_cover_is_tier_t2_and_the_last_end_is_clipped_to_the_last_row(take, out_dir, delivery):
    _supply(delivery, [_item("wipe", 0, 0.2, n=3), _item("rest", 0.2, 100)])
    report = _convert(take, out_dir, delivery)
    assert report.ok, [(f.code, f.message) for f in report.takes[0].findings]
    assert _tiers(out_dir) == ["T1_T2"]
    stored = _stored(out_dir)
    assert [s[0] for s in stored] == ["rest", "wipe"]
    assert stored[1][1:] == pytest.approx((0.0, 0.2), abs=1e-6)
    assert stored[0][1:] == pytest.approx((0.2, 12 / 30), abs=1e-6)
    assert report.takes[0].streams["subtasks"] == {"tier": "T1_T2", "occurrences": 2}
    attr = pq.read_table(out_dir / "shard-0000" / "meta" / "chunk_000" / "subtasks.parquet").to_pylist()
    assert {r["subtask"]: r["n"] for r in attr} == {"wipe": 3, "rest": None}


def test_trimmed_ends_shift_and_clip_subtasks(make_take, out_dir, delivery):
    # Exposures 2..10 are delivered, so the episode clock starts at source time T0 + 2/30.
    take = make_take(synth.Spec(frames=14, track_start_frame=2, track_stop_frames=3, margin_s=0.0))
    _supply(delivery, [_item("gone", 0, 0.05), _item("a", 0.05, 0.2), _item("b", 0.2, 100)])
    report = _convert(take, out_dir, delivery)
    assert report.ok, [(f.code, f.message) for f in report.takes[0].findings]
    stored = _stored(out_dir)
    assert [s[0] for s in stored] == ["a", "b"]  # "gone" ends before the first delivered row
    assert stored[0][1:] == pytest.approx((0.0, 0.2 - 2 / 30), abs=1e-6)
    assert stored[1][1:] == pytest.approx((0.2 - 2 / 30, 9 / 30), abs=1e-6)
    assert report.takes[0].omissions[0]["frames"] == 5


@pytest.mark.parametrize(
    ("items", "why"),
    [
        pytest.param([_item("a", 0, 0.1), _item("b", 0.2, 100)], "gap", id="gap"),
        pytest.param([_item("a", 0, 0.25), _item("b", 0.2, 100)], "overlap", id="overlap"),
        pytest.param([_item("a", 0.1, 100)], "first", id="starts_after_first_row"),
        pytest.param([_item("a", 0, 0.2)], "last", id="ends_before_last_row"),
        pytest.param([_item("", 0, 100)], "label", id="empty_label"),
        pytest.param([{"label": "a", "start": "x", "end": 1.0}], "numeric", id="not_numeric"),
        pytest.param([_item("a", 0.3, 0.2)], "interval", id="end_before_start"),
        pytest.param([_item("a", 50, 60)], "outside", id="wholly_outside"),
        pytest.param([_item("a", 0, 100, x=[1, 2])], "type", id="attribute_type"),
        pytest.param([_item("a", 0, 0.2, x=1), _item("b", 0.2, 100, x="s")], "type", id="inconsistent_attribute"),
    ],
)
def test_bad_subtasks_block_before_anything_is_written(take, out_dir, delivery, items, why):
    _supply(delivery, items)
    report = _convert(take, out_dir, delivery)
    assert not report.ok
    assert "subtask.invalid" in synth.blocking_codes(report)
    assert not out_dir.exists() and synth.leftovers(out_dir.parent) == []


def test_subtasks_must_be_a_list(take, out_dir, delivery):
    delivery["subtasks"] = {"ep-0001": {"label": "a"}}
    assert "subtask.invalid" in synth.blocking_codes(_convert(take, out_dir, delivery))


def test_annotation_columns_split_shards(make_take, out_dir, delivery):
    make_take(synth.Spec(episode_id="plain"), session="s1")
    make_take(synth.Spec(episode_id="noted"), session="s2")
    _supply(delivery, [_item("a", 0, 100, kind="x")], episode="noted")
    report = _convert(make_take.archive, out_dir, delivery)
    assert report.ok
    assert sorted(p.name for p in out_dir.glob("shard-*")) == ["shard-0000", "shard-0001"]
