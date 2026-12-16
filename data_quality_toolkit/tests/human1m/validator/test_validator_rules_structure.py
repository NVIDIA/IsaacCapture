# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The structural audit of the serialized tables: clean shards stay silent, each damaged reference is located."""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from data_quality_toolkit.human1m.types import ShardConfig
from data_quality_toolkit.human1m.writer import tables
from data_quality_toolkit.human1m.writer.validator import closing
from support import FPS, MAIN, VIEWS, calibration, metadata
from vsupport import CLEAN, begin, clean_episode, covers, only, open_world, put_videos, write_rows

DATA = "data/chunk-000/file-000.parquet"
EPISODES = "meta/episodes/chunk-000/file-000.parquet"
SUBTASKS = "meta/chunk_000/subtasks.parquet"
TASKS = "meta/chunk_000/tasks.parquet"
BLOCKED = {"severity": "error", "effect": "publication_blocked"}
AUDIT_CODES = ("audit.index_mismatch", "audit.reference_mismatch")
EPISODE_ROWS = CLEAN  # rows per episode; episode ``n`` starts at global row ``n * CLEAN``
SPECS = {"ep-1": ("a", "b", "a"), "ep-2": (), "ep-3": ("a", "b")}  # repeated labels, a T1 episode, T1_T2 again


# -- builders ---------------------------------------------------------------------------------------------------
def _fill(world, episode_id, labels, *, wait=False):
    episode = (
        begin(world, episode_id)
        if world.shard.config.layout == "collection"
        else world.shard.begin_episode(_packaging_metadata(episode_id), calibration())
    )
    write_rows(episode)
    put_videos(episode)
    cuts = [n / len(labels) for n in range(len(labels))] + [5.0] if labels else []  # rows span about 1 s
    for label, start, end in zip(labels, cuts, cuts[1:], strict=False):
        assert episode.write_subtask(label, start=float(start), end=float(end), source_id="annot-1")
    episode.end_episode(wait_for_validation=wait)


def _packaging_metadata(episode_id):
    meta = metadata(episode_id)
    del meta["task_diversity_id"]
    return meta


def build(tmp_path, *, layout="collection", wait=False, specs=SPECS, name="shard"):
    """A shard at the audit level with one episode per entry of ``specs``; returns ``(world, published?)``."""
    if layout == "collection":
        world = open_world(tmp_path, "audit", name=name)
    else:
        config = ShardConfig("packaging", FPS, list(VIEWS), vendor_id="vendor-7")
        world = open_world(tmp_path, "audit", name=name, config=config)
    for episode_id, labels in specs.items():
        _fill(world, episode_id, labels, wait=wait)
    ok = world.shard.end_shard(wait_for_validation=True)
    return world, ok


def damage(monkeypatch, edits):
    """After the shard tables are written, rewrite each ``{relative path: edit(table) -> table}`` file."""
    real = tables.ShardSink._write_metadata

    def writing(self):
        real(self)
        for rel, edit in edits.items():
            path = self.shard.staging / rel
            pq.write_table(edit(pq.read_table(path)), path)

    monkeypatch.setattr(tables.ShardSink, "_write_metadata", writing)


def setting(column, changes):
    """Edit replacing ``column[row] = value`` for each ``{row: value}`` (``None`` is a null), type kept."""

    def edit(table):
        index = table.schema.get_field_index(column)
        field = table.schema.field(index)
        values = table.column(column).to_pylist()
        for row, value in (changes(values) if callable(changes) else changes).items():
            values[row] = value
        return table.set_column(index, field, pa.array(values, type=field.type))

    return edit


def as_text(column, changes):
    """Edit rewriting ``column`` as a string column holding ``{row: text}`` over its other values."""

    def edit(table):
        index = table.schema.get_field_index(column)
        values = [str(v) for v in table.column(column).to_pylist()]
        for row, value in changes.items():
            values[row] = value
        return table.set_column(index, column, pa.array(values, type=pa.string()))

    return edit


def _end_at_start(table):
    return setting("timestamp_end", {0: table.column("timestamp_start")[0].as_py()})(table)


def chain(*edits):
    def edit(table):
        for each in edits:
            table = each(table)
        return table

    return edit


def blocked(world, ok, code, **expect):
    """The shard was not published and exactly the findings of ``code`` named by ``expect`` are among them."""
    assert ok is False and world.published is None
    found = [f for f in only(world, code) if all(getattr(f, k) == v for k, v in expect.items())]
    assert found, (code, expect, [(f.code, f.field, f.path, f.observed, f.expected) for f in world.findings])
    assert {f.effect for f in found} == {"publication_blocked"} and {f.severity for f in found} == {"error"}
    assert {f.phase for f in found} == {"shard_close"}
    assert "writer.io_failed" not in world.rules(None)
    return found[0]


# -- clean shards -----------------------------------------------------------------------------------------------
def _silent(world, ok):
    assert ok is True and world.published is not None, world.rules(None)
    assert world.rules(None) == []


@pytest.mark.parametrize("wait", [False, True])
@pytest.mark.parametrize("layout", ["collection", "packaging"])
def test_audit_valid_multi_episode_multi_view_shard_has_no_findings(tmp_path, layout, wait):
    _silent(*build(tmp_path, layout=layout, wait=wait))


@pytest.mark.parametrize("layout", ["collection", "packaging"])
def test_audit_valid_shard_across_several_parquet_batches(tmp_path, monkeypatch, layout):
    monkeypatch.setattr(closing, "BATCH_ROWS", 7)  # every episode spans several batches, and batches span episodes
    _silent(*build(tmp_path, layout=layout))


def test_audit_valid_single_t1_episode_and_only_t1_t2_episodes(tmp_path):
    _silent(*build(tmp_path, specs={"ep-1": ()}, name="t1"))
    _silent(*build(tmp_path, specs={"ep-1": ("x", "y", "x"), "ep-2": ("x", "x")}, name="t12"))


def test_audit_valid_rows_across_many_episodes_with_the_same_labels(tmp_path):
    _silent(*build(tmp_path, specs={f"ep-{n}": ("a", "b", "a") for n in range(5)}))


# -- the index columns ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("wait", [False, True])
@covers("audit.index_mismatch@shard_close/publication_blocked")
def test_audit_global_index_value_is_located(tmp_path, monkeypatch, wait):
    damage(monkeypatch, {DATA: setting("index", {5: 99})})
    world, ok = build(tmp_path, wait=wait)
    f = blocked(world, ok, "audit.index_mismatch", field="index")
    assert (f.path, f.observed, f.expected) == (DATA, 99, 5)


@covers("audit.index_mismatch@shard_close/publication_blocked")
def test_audit_local_frame_index_is_located_in_its_episode(tmp_path, monkeypatch):
    damage(monkeypatch, {DATA: setting("frame_index", {EPISODE_ROWS + 5: 40})})
    world, ok = build(tmp_path)
    f = blocked(world, ok, "audit.index_mismatch", field="frame_index")
    assert (f.path, f.observed, f.expected, f.episode_index, f.frame_index) == (DATA, 40, 5, 1, 5)


@covers("audit.index_mismatch@shard_close/publication_blocked")
def test_audit_episode_owner_returning_to_an_earlier_episode(tmp_path, monkeypatch):
    damage(monkeypatch, {DATA: setting("episode_index", {EPISODE_ROWS + 7: 0})})
    world, ok = build(tmp_path)
    f = blocked(world, ok, "audit.index_mismatch", field="episode_index")
    assert (f.path, f.observed) == (DATA, 0)


@pytest.mark.parametrize("bad", [-3, 99])
@covers("audit.reference_mismatch@shard_close/publication_blocked")
def test_audit_owner_outside_the_episode_table_is_located(tmp_path, monkeypatch, bad):
    damage(monkeypatch, {DATA: setting("episode_index", {5: bad})})
    world, ok = build(tmp_path)
    f = blocked(world, ok, "audit.reference_mismatch", field="episode_index")
    assert (f.path, f.observed, f.expected) == (DATA, bad, "0..2")


@pytest.mark.parametrize("column", ["index", "episode_index", "frame_index", "subtask_index", "task_index"])
def test_audit_null_integer_in_an_index_column_is_located(tmp_path, monkeypatch, column):
    damage(monkeypatch, {DATA: setting(column, {5: None})})
    world, ok = build(tmp_path)
    assert ok is False and world.published is None
    found = [f for f in world.findings if f.code in AUDIT_CODES and f.path == DATA]
    assert found and all(f.effect == "publication_blocked" for f in found)
    assert column in {f.field for f in found} or column == "episode_index"
    assert all(f.observed is not None and f.expected is not None for f in found)


# -- the episode table ------------------------------------------------------------------------------------------
@pytest.mark.parametrize(("column", "delta"), [("dataset_from_index", 1), ("dataset_to_index", -1)])
@covers("audit.reference_mismatch@shard_close/publication_blocked")
def test_audit_episode_bounds_are_located(tmp_path, monkeypatch, column, delta):
    damage(monkeypatch, {EPISODES: setting(column, lambda v: {1: v[1] + delta})})
    world, ok = build(tmp_path)
    f = blocked(world, ok, "audit.reference_mismatch", field=column, path=EPISODES)
    assert f.episode_index == 1 and f.observed == f.expected + delta


@covers("audit.reference_mismatch@shard_close/publication_blocked")
def test_audit_swapped_video_file_references_with_unchanged_counts(tmp_path, monkeypatch):
    field = f"videos/{MAIN}/file_index"
    damage(monkeypatch, {EPISODES: setting(field, {0: 1, 1: 0})})
    world, ok = build(tmp_path)
    blocked(
        world, ok, "audit.reference_mismatch", field=field, path=EPISODES, episode_index=0, observed=1, expected=0
    )
    blocked(
        world, ok, "audit.reference_mismatch", field=field, path=EPISODES, episode_index=1, observed=0, expected=1
    )


@covers("audit.reference_mismatch@shard_close/publication_blocked")
def test_audit_video_file_that_does_not_exist(tmp_path, monkeypatch):
    damage(monkeypatch, {EPISODES: setting(f"videos/{MAIN}/file_index", {0: 9})})
    world, ok = build(tmp_path)
    blocked(
        world, ok, "audit.reference_mismatch", field=f"videos/{MAIN}", path=EPISODES, expected="an existing file"
    )
    blocked(world, ok, "audit.reference_mismatch", field=f"videos/{MAIN}/file_index", observed=9, expected=0)


@pytest.mark.parametrize(
    "interval",
    [
        pytest.param({"from": float("nan")}, id="nan_from"),
        pytest.param({"to": float("nan")}, id="nan_to"),
        pytest.param({"to": "from"}, id="empty"),
        pytest.param({"from": 9.0}, id="reversed"),
    ],
)
@covers("audit.reference_mismatch@shard_close/publication_blocked")
def test_audit_video_interval_must_be_finite_and_increasing(tmp_path, monkeypatch, interval):
    lo, hi = f"videos/{MAIN}/from_timestamp", f"videos/{MAIN}/to_timestamp"

    def edit(table):
        values = {"from": table.column(lo).to_pylist()[0], "to": table.column(hi).to_pylist()[0]}
        new = {**values, **{k: values["from"] if v == "from" else v for k, v in interval.items()}}
        return setting(hi, {0: new["to"]})(setting(lo, {0: new["from"]})(table))

    damage(monkeypatch, {EPISODES: edit})
    world, ok = build(tmp_path)
    f = blocked(world, ok, "audit.reference_mismatch", field=hi, path=EPISODES, expected="finite, from < to")
    assert f.episode_index == 0 and isinstance(f.observed, list) and len(f.observed) == 2


@pytest.mark.parametrize(
    "key",
    [
        f"videos/{MAIN}/chunk_index",
        f"videos/{MAIN}/file_index",
        "data/chunk_index",
        "data/file_index",
        "meta/episodes/chunk_index",
        "meta/episodes/file_index",
    ],
)
@covers("audit.reference_mismatch@shard_close/publication_blocked")
def test_audit_null_chunk_or_file_key_is_located(tmp_path, monkeypatch, key):
    damage(monkeypatch, {EPISODES: setting(key, {1: None})})
    world, ok = build(tmp_path)
    f = blocked(world, ok, "audit.reference_mismatch", field=key, path=EPISODES, episode_index=1, observed=None)
    assert f.expected in (0, 1)


@covers("audit.reference_mismatch@shard_close/publication_blocked")
def test_audit_changed_annotation_tier_with_unchanged_counts(tmp_path, monkeypatch):
    damage(monkeypatch, {EPISODES: setting("annotation_tier", {0: "T1", 1: "T1_T2"})})
    world, ok = build(tmp_path)
    blocked(
        world,
        ok,
        "audit.reference_mismatch",
        field="annotation_tier",
        path=EPISODES,
        episode_index=0,
        observed="T1",
        expected="T1_T2",
    )
    blocked(
        world,
        ok,
        "audit.reference_mismatch",
        field="annotation_tier",
        path=EPISODES,
        episode_index=1,
        observed="T1_T2",
        expected="T1",
    )


# -- dictionaries and subtasks ----------------------------------------------------------------------------------
@covers("audit.reference_mismatch@shard_close/publication_blocked")
def test_audit_task_index_outside_the_dictionary(tmp_path, monkeypatch):
    damage(monkeypatch, {DATA: setting("task_index", {3: 77})})
    world, ok = build(tmp_path)
    f = blocked(world, ok, "audit.reference_mismatch", field="task_index")
    assert (f.path, f.observed, f.expected) == (DATA, 77, "a dictionary index")


def _unrelated_label(values):
    """Row 1 of episode 0 takes another valid subtask index that exists elsewhere in the column."""
    other = sorted({v for v in values if v >= 0} - {values[1]})
    return {1: other[0]}


@covers("audit.reference_mismatch@shard_close/publication_blocked")
def test_audit_subtask_replaced_by_a_valid_unrelated_label(tmp_path, monkeypatch):
    damage(monkeypatch, {DATA: setting("subtask_index", _unrelated_label)})
    world, ok = build(tmp_path)
    f = blocked(world, ok, "audit.reference_mismatch", field="subtask_index", path=DATA)
    assert f.episode_index == 0 and f.frame_index == 1 and f.observed != f.expected and isinstance(f.expected, int)


@covers("audit.reference_mismatch@shard_close/publication_blocked")
def test_audit_t1_episode_row_must_hold_the_sentinel(tmp_path, monkeypatch):
    damage(monkeypatch, {DATA: setting("subtask_index", {EPISODE_ROWS + 2: 0})})
    world, ok = build(tmp_path)
    f = blocked(world, ok, "audit.reference_mismatch", field="subtask_index", episode_index=1)
    assert (f.observed, f.expected, f.frame_index) == (0, -1, 2)


@pytest.mark.parametrize("stored", [None, -2, 0])
@covers("audit.reference_mismatch@shard_close/publication_blocked")
def test_audit_row_outside_every_occurrence_is_not_hidden_by_its_stored_index(tmp_path, monkeypatch, stored):
    damage(monkeypatch, {DATA: chain(setting("timestamp", {5: 100.0}), setting("subtask_index", {5: stored}))})
    world, ok = build(tmp_path)
    f = blocked(world, ok, "audit.reference_mismatch", field="subtask_index", path=DATA, frame_index=5)
    assert f.expected == "an occurrence holding the timestamp" and f.episode_index == 0


@pytest.mark.parametrize(
    "damaged",
    [
        pytest.param(setting("timestamp_start", {0: None}), id="null_start"),
        pytest.param(setting("timestamp_end", {0: None}), id="null_end"),
        pytest.param(setting("subtask_index", {0: None}), id="null_label"),
        pytest.param(setting("episode_index", {0: None}), id="null_episode"),
        pytest.param(setting("timestamp_start", {0: float("nan")}), id="nan_start"),
        pytest.param(setting("timestamp_end", {0: float("inf")}), id="infinite_end"),
        pytest.param(setting("timestamp_start", lambda v: {0: v[0] + 100.0}), id="start_after_end"),
        pytest.param(_end_at_start, id="start_equals_end"),
        pytest.param(as_text("timestamp_start", {0: "0.0"}), id="text_start"),
        pytest.param(as_text("timestamp_end", {0: "1.0"}), id="text_end"),
        pytest.param(setting("episode_index", {0: 999}), id="unknown_episode"),
    ],
)
@covers("audit.reference_mismatch@shard_close/publication_blocked")
def test_audit_damaged_subtask_table_is_located(tmp_path, monkeypatch, damaged):
    damage(monkeypatch, {SUBTASKS: damaged})
    world, ok = build(tmp_path)
    f = blocked(world, ok, "audit.reference_mismatch", field="subtasks", path=SUBTASKS)
    assert isinstance(f.observed, list) and len(f.observed) == 4
    assert f.expected == "finite start < end, with an episode of the episode table and a subtask index"


@covers("audit.read_failed@shard_close/publication_blocked")
def test_audit_unreadable_dictionary_names_its_file(tmp_path, monkeypatch):
    real = tables.ShardSink._write_metadata

    def writing(self):
        real(self)
        (self.shard.staging / TASKS).write_bytes(b"not parquet")

    monkeypatch.setattr(tables.ShardSink, "_write_metadata", writing)
    world, ok = build(tmp_path)
    f = blocked(world, ok, "audit.read_failed", path=TASKS)
    assert f.expected == "readable Parquet"


@covers("shard.schema@shard_close/publication_blocked")
def test_audit_schema_mismatch_returns_before_the_structure_checks(tmp_path, monkeypatch):
    damage(monkeypatch, {DATA: lambda table: table.drop_columns(["frame_index"])})
    world, ok = build(tmp_path)
    f = blocked(world, ok, "shard.schema", field="frame_index", path=DATA)
    assert f.observed == "absent"
    assert [c for c in world.rules(None) if c in AUDIT_CODES] == []


# -- level boundaries -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("level", ["integrity", "capture"])
def test_audit_rules_do_not_exist_below_the_audit_level(tmp_path, monkeypatch, level):
    damage(monkeypatch, {DATA: setting("index", {5: 99})})
    world = open_world(tmp_path, level)
    episode = clean_episode(world)
    episode.end_episode()
    world.shard.end_shard(wait_for_validation=True)
    assert [c for c in world.rules(None) if c.startswith("audit.")] == []
