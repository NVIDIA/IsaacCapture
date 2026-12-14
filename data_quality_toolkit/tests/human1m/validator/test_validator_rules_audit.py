# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Audit rules read the staged and published tables back; the files here are altered after the writer ran."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest
import support
from vsupport import (
    CLEAN,
    LEVELS,
    active,
    alter_data_file,
    alter_staged_rows,
    begin,
    clean_episode,
    covers,
    expect,
    finish,
    only,
    open_world,
    pose,
    put_videos,
    write_rows,
)

BLOCKED = {"severity": "error", "effect": "publication_blocked"}
DATA = "data/chunk-000/file-000.parquet"
ROWS = ".rows/episode_000.parquet"


def published_matches_level(world, level):
    """Without the audit, an altered file is published unnoticed; with it the shard is held back."""
    assert (world.published is not None) == (level != "audit")
    assert (tmp_partial_exists(world)) == (level == "audit")


def tmp_partial_exists(world):
    return world.destination.with_name(world.destination.name + ".partial").is_dir()


def nan_in_column(name, row, width):
    def edit(table):
        index = table.schema.get_field_index(name)
        flat = np.asarray(table.column(name).combine_chunks().flatten().to_numpy(zero_copy_only=False), np.float32)
        flat = flat.copy()
        flat[row * width] = np.nan
        array = pa.FixedSizeListArray.from_arrays(pa.array(flat, pa.float32()), width)
        return table.set_column(index, table.schema.field(name), array)

    return edit


@pytest.mark.parametrize("level", LEVELS)
@covers("episode.numeric_integrity@episode_close/publication_blocked")
def test_stored_numeric_field_is_nonfinite(tmp_path, level, monkeypatch):
    alter_staged_rows(monkeypatch, nan_in_column("observation.state.camera_position", 2, 3))
    world = open_world(tmp_path, level)
    finish(world, clean_episode(world))
    f = expect(
        world,
        "episode.numeric_integrity",
        level,
        phase="episode_close",
        episode_index=0,
        episode_id="ep-1",
        frame_index=2,
        field="observation.state.camera_position",
        path=ROWS,
        expected="finite",
        observed=lambda v: str(v).lower() in ("nan", "nonfinite"),
        **BLOCKED,
    )
    assert f is None or "camera_position" in f.message
    published_matches_level(world, level)


@pytest.mark.parametrize("level", LEVELS)
@covers("episode.numeric_integrity@episode_close/publication_blocked")
def test_stored_numeric_integrity_names_the_first_bad_frame_per_field(tmp_path, level, monkeypatch):
    def edit(table):
        table = nan_in_column("observation.state.camera_position", 7, 3)(table)
        return nan_in_column("observation.state.camera_position", 4, 3)(table)  # an earlier frame too

    alter_staged_rows(monkeypatch, edit)
    world = open_world(tmp_path, level)
    finish(world, clean_episode(world))
    expect(
        world,
        "episode.numeric_integrity",
        level,
        phase="episode_close",
        frame_index=4,
        episode_index=0,
        field="observation.state.camera_position",
        **BLOCKED,
    )


def set_confidence(row, value=0.0):
    def edit(table):
        index = table.schema.get_field_index("right_hand_confidence")
        column = np.array(table.column("right_hand_confidence").to_numpy(), copy=True)
        column[row] = value
        return table.set_column(index, table.schema.field(index), pa.array(column, table.schema.field(index).type))

    return edit


@pytest.mark.parametrize("level", LEVELS)
@covers("episode.numeric_integrity@shard_close/publication_blocked")
def test_nonfinite_value_introduced_after_staging_is_found_in_the_data_file(tmp_path, level, monkeypatch):
    alter_data_file(monkeypatch, nan_in_column("observation.state.camera_position", 5, 3))
    world = open_world(tmp_path, level)
    finish(world, clean_episode(world))
    expect(
        world,
        "episode.numeric_integrity",
        level,
        phase="shard_close",
        episode_index=0,
        episode_id="ep-1",
        frame_index=5,
        field="observation.state.camera_position",
        path=DATA,
        expected="finite",
        **BLOCKED,
    )
    published_matches_level(world, level)


@pytest.mark.parametrize("level", LEVELS)
@covers("episode.numeric_integrity@shard_close/publication_blocked")
def test_nonzero_geometry_under_zero_confidence_is_found_in_the_data_file(tmp_path, level, monkeypatch):
    alter_data_file(monkeypatch, set_confidence(3))  # the right hand keeps its tracked geometry at confidence 0
    world = open_world(tmp_path, level)
    finish(world, clean_episode(world))
    expect(
        world,
        "episode.numeric_integrity",
        level,
        phase="shard_close",
        episode_index=0,
        frame_index=3,
        field="observation.state.hand_right_cam",
        where={"field": "observation.state.hand_right_cam"},
        path=DATA,
        expected="zero",
        observed="nonzero under zero confidence",
        **BLOCKED,
    )
    published_matches_level(world, level)


@pytest.mark.parametrize("level", LEVELS)
@covers("episode.numeric_integrity@episode_close/publication_blocked")
def test_nonzero_geometry_under_zero_confidence_is_found_in_the_staged_rows_once(tmp_path, level, monkeypatch):
    alter_staged_rows(monkeypatch, set_confidence(2))
    world = open_world(tmp_path, level)
    finish(world, clean_episode(world))
    expect(
        world,
        "episode.numeric_integrity",
        level,
        phase="episode_close",
        episode_index=0,
        frame_index=2,
        where={"field": "observation.state.hand_right_cam"},
        field="observation.state.hand_right_cam",
        path=ROWS,
        **BLOCKED,
    )
    # the data file holds the same bad rows, but one (episode, field) is reported once: at episode close
    assert {f.phase for f in only(world, "episode.numeric_integrity")} <= {"episode_close"}


@pytest.mark.parametrize("level", LEVELS)
def test_a_zero_confidence_sentinel_hand_is_clean_in_both_readbacks(tmp_path, level):
    world = open_world(tmp_path, level)
    assert finish(world, clean_episode(world, fields=lambda i: pose(i, right="sentinel"))) is not None
    assert world.findings == []


def _garble(path):
    path.write_bytes(b"this is not a parquet file")


def corrupt_staged_rows(monkeypatch):
    """The first batch read of the run, which is the episode audit's, fails as a disk fault would after the
    writer's own timestamp read of the same file succeeded."""
    import pyarrow.parquet as pq

    real = pq.ParquetFile.iter_batches
    calls: list[int] = []

    def failing(self, *args, **kwargs):
        if not calls:
            calls.append(1)
            raise OSError("injected read error")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", failing)


def corrupt_data_file(monkeypatch):
    from data_quality_toolkit.human1m.writer import tables

    real = tables.ShardSink._write_metadata

    def writing(self):
        real(self)
        _garble(self.shard.staging / "data" / "chunk-000" / "file-000.parquet")

    monkeypatch.setattr(tables.ShardSink, "_write_metadata", writing)


@pytest.mark.parametrize("level", LEVELS)
@covers("audit.read_failed@episode_close/publication_blocked")
def test_unreadable_staged_rows_fail_the_readback_with_the_path_and_episode(tmp_path, level, monkeypatch):
    corrupt_staged_rows(monkeypatch)
    world = open_world(tmp_path, level)
    finish(world, clean_episode(world))
    f = expect(
        world,
        "audit.read_failed",
        level,
        phase="episode_close",
        episode_index=0,
        episode_id="ep-1",
        path=ROWS,
        expected="readable Parquet",
        **BLOCKED,
    )
    assert f is None or (f.observed == "OSError" and ROWS in f.message)
    assert world.published is None


@pytest.mark.parametrize("level", LEVELS)
@covers("audit.read_failed@shard_close/publication_blocked")
def test_unreadable_data_file_fails_the_readback_with_the_path(tmp_path, level, monkeypatch):
    corrupt_data_file(monkeypatch)
    world = open_world(tmp_path, level)
    finish(world, clean_episode(world))
    expect(
        world,
        "audit.read_failed",
        level,
        phase="shard_close",
        episode_index=None,
        path=DATA,
        expected="readable Parquet",
        **BLOCKED,
    )
    assert world.published is None


@pytest.mark.parametrize("level", LEVELS)
def test_a_readable_shard_raises_no_read_failure(tmp_path, level):
    world = open_world(tmp_path, level)
    assert finish(world, clean_episode(world)) is not None
    assert only(world, "audit.read_failed") == []


def only_nth_call(edit, nth):
    """``edit`` applied to the ``nth`` file it is offered and left off the others."""
    seen: list[int] = []

    def wrapped(table):
        seen.append(1)
        return edit(table) if len(seen) == nth else table

    return wrapped


@pytest.mark.parametrize("level", ["audit"])
@covers("episode.numeric_integrity@episode_close/publication_blocked")
def test_a_later_episodes_staged_nonfinite_value_is_reported_once_under_its_own_index(
    tmp_path, level, monkeypatch
):
    alter_staged_rows(monkeypatch, only_nth_call(nan_in_column("observation.state.camera_position", 4, 3), 2))
    world = open_world(tmp_path, level)
    first = clean_episode(world)
    first.end_episode()
    second = clean_episode(world, episode_id="ep-2")
    finish(world, second)
    # the staged pass reports it; the shard-close pass reads the same bad row and must not report it again
    found = only(world, "episode.numeric_integrity")
    assert [(f.phase, f.episode_index, f.episode_id, f.frame_index, f.field) for f in found] == [
        ("episode_close", 1, "ep-2", 4, "observation.state.camera_position")
    ]
    assert world.published is None


@pytest.mark.parametrize("level", ["audit"])
@covers("episode.numeric_integrity@shard_close/publication_blocked")
def test_a_later_episodes_data_file_nonfinite_value_is_attributed_to_that_episode(tmp_path, level, monkeypatch):
    alter_data_file(monkeypatch, nan_in_column("observation.state.camera_position", CLEAN + 6, 3))
    world = open_world(tmp_path, level)
    first = clean_episode(world)
    first.end_episode()
    second = clean_episode(world, episode_id="ep-2")
    finish(world, second)
    found = only(world, "episode.numeric_integrity")
    assert [(f.phase, f.episode_index, f.episode_id, f.frame_index) for f in found] == [
        ("shard_close", 1, "ep-2", 6)
    ]


def corrupt_episodes_table(monkeypatch):
    from data_quality_toolkit.human1m.writer import tables

    real = tables.ShardSink._write_metadata

    def writing(self):
        real(self)
        _garble(self.shard.staging / "meta" / "episodes" / "chunk-000" / "file-000.parquet")

    monkeypatch.setattr(tables.ShardSink, "_write_metadata", writing)


@pytest.mark.parametrize("level", LEVELS)
@covers("audit.read_failed@shard_close/publication_blocked")
def test_unreadable_episodes_table_fails_the_readback_with_the_path(tmp_path, level, monkeypatch):
    corrupt_episodes_table(monkeypatch)
    world = open_world(tmp_path, level)
    finish(world, clean_episode(world))
    expect(
        world,
        "audit.read_failed",
        level,
        phase="shard_close",
        episode_index=None,
        path="meta/episodes/chunk-000/file-000.parquet",
        expected="readable Parquet",
        **BLOCKED,
    )
    assert world.published is None


@pytest.mark.parametrize("level", ["audit"])
@covers("episode.numeric_integrity@episode_close/publication_blocked")
def test_corruption_in_a_late_batch_is_found(tmp_path, level, monkeypatch):
    from data_quality_toolkit.human1m.writer.validator import closing

    monkeypatch.setattr(closing, "BATCH_ROWS", 8)  # the corrupt frame is in the fourth batch of five
    alter_staged_rows(monkeypatch, nan_in_column("observation.state.camera_position", 27, 3))
    world = open_world(tmp_path, level)
    finish(world, clean_episode(world))
    expect(
        world,
        "episode.numeric_integrity",
        level,
        phase="episode_close",
        frame_index=27,
        field="observation.state.camera_position",
        **BLOCKED,
    )


@pytest.mark.parametrize("level", ["audit"])
def test_corruption_beyond_the_default_batch_size_is_found(tmp_path, level, monkeypatch):
    from data_quality_toolkit.human1m.writer.validator import closing

    rows = closing.BATCH_ROWS + 200
    late = closing.BATCH_ROWS + 100  # in the second batch
    alter_staged_rows(monkeypatch, nan_in_column("observation.state.camera_position", late, 3))
    world = open_world(tmp_path, level)
    finish(world, clean_episode(world, rows))
    found = only(world, "episode.numeric_integrity")
    assert [(f.phase, f.frame_index, f.field) for f in found] == [
        ("episode_close", late, "observation.state.camera_position")
    ]
    assert world.published is None


@pytest.mark.parametrize("level", LEVELS)
@covers("shard.schema@shard_close/publication_blocked")
def test_reopened_table_disagrees_with_the_schema(tmp_path, level, monkeypatch):
    def edit(table):
        index = table.schema.get_field_index("index")
        return table.set_column(index, pa.field("index", pa.string()), table.column("index").cast(pa.string()))

    alter_data_file(monkeypatch, edit)
    world = open_world(tmp_path, level)
    finish(world, clean_episode(world))
    expect(
        world,
        "shard.schema",
        level,
        phase="shard_close",
        episode_index=None,
        frame_index=None,
        path=DATA,
        field="index",
        observed="string",
        expected="int64",
        **BLOCKED,
    )
    published_matches_level(world, level)


@pytest.mark.parametrize("level", LEVELS)
@covers("shard.schema@shard_close/publication_blocked")
def test_reopened_table_lacks_a_declared_column(tmp_path, level, monkeypatch):
    alter_data_file(monkeypatch, lambda table: table.drop(["scene_id"]))
    world = open_world(tmp_path, level)
    finish(world, clean_episode(world))
    expect(
        world,
        "shard.schema",
        level,
        phase="shard_close",
        path=DATA,
        field="scene_id",
        observed="absent",
        **BLOCKED,
    )
    published_matches_level(world, level)


@pytest.mark.parametrize("level", LEVELS)
@covers("episode.persisted_count@episode_close/publication_blocked")
def test_persisted_rows_differ_from_accepted_rows_at_episode_close(tmp_path, level, monkeypatch):
    alter_staged_rows(monkeypatch, lambda table: table.slice(0, table.num_rows - 1))  # one row never persisted
    world = open_world(tmp_path, level)
    finish(world, clean_episode(world))
    expect(
        world,
        "episode.persisted_count",
        level,
        phase="episode_close",
        episode_index=0,
        frame_index=None,
        path=ROWS,
        observed=CLEAN - 1,
        expected=CLEAN,
        unit="rows",
        **BLOCKED,
    )
    # the camera counts also disagree with the shortened file, so the shard never publishes at any level
    assert world.published is None and "video.frame_parity" in world.blocked()


@pytest.mark.parametrize("level", LEVELS)
@covers("episode.persisted_count@shard_close/publication_blocked")
def test_persisted_rows_differ_from_accepted_rows_in_the_data_file(tmp_path, level, monkeypatch):
    alter_data_file(monkeypatch, lambda table: table.slice(0, table.num_rows - 1))
    world = open_world(tmp_path, level)
    finish(world, clean_episode(world))
    expect(
        world,
        "episode.persisted_count",
        level,
        phase="shard_close",
        episode_index=0,
        frame_index=None,
        path=DATA,
        observed=CLEAN - 1,
        expected=CLEAN,
        unit="rows",
        **BLOCKED,
    )
    assert world.published is None
    if active(level, "audit"):
        assert "shard.verify" not in world.blocked()  # the audit saw it first and stopped
    else:
        assert "shard.verify" in world.blocked()  # the integrity self-check still holds the shard back


@pytest.mark.parametrize("level", LEVELS)
def test_unaltered_files_raise_no_audit_finding(tmp_path, level):
    world = open_world(tmp_path, level)
    assert finish(world, clean_episode(world)) is not None
    for code in ("shard.schema", "episode.persisted_count", "episode.numeric_integrity"):
        assert only(world, code) == []
    assert world.findings == []


@pytest.mark.parametrize("level", LEVELS)
def test_missing_intrinsics_are_nan_by_convention_and_not_an_audit_finding(tmp_path, level):
    cal = support.calibration()
    cal["views"][support.MAIN] = None  # intrinsics unavailable: stored as NaN
    world = open_world(tmp_path, level, calibration_features={"camera_intrinsics/main": {"shape": [4]}})
    finish(world, clean_episode_with(world, cal))
    assert world.published is not None
    assert [f.code for f in world.findings] == ["backfill.calibration"]
    shard = support.read_shard(world.destination)
    column = shard.data.column("camera_intrinsics/main").combine_chunks().flatten().to_numpy(zero_copy_only=False)
    assert np.isnan(column).all()


def clean_episode_with(world, cal):
    from vsupport import put_videos, write_rows

    episode = begin(world, cal=cal)
    write_rows(episode)
    put_videos(episode)
    return episode


def null_calibration(kind):
    """A calibration whose view entries (all of them, or only the main camera's) and extrinsics are explicit
    nulls."""
    cal = support.calibration()
    if kind == "mixed":
        cal["views"][support.MAIN] = None
    else:
        cal["views"] = dict.fromkeys(cal["views"])
    cal["extrinsics"] = dict.fromkeys(cal["extrinsics"])
    return cal


@pytest.mark.parametrize("kind", ["mixed", "all"])
@pytest.mark.parametrize("level", LEVELS)
def test_an_episode_whose_calibration_has_nulls_publishes_with_no_false_audit_finding(tmp_path, level, kind):
    world = open_world(tmp_path, level)
    episode = begin(world, cal=null_calibration(kind))
    write_rows(episode)
    put_videos(episode)
    assert finish(world, episode) is not None
    assert world.blocked() == []
    assert {f.code for f in world.settle()} <= {"backfill.calibration", "backfill.extrinsics"}
    for code in ("shard.schema", "episode.persisted_count", "episode.numeric_integrity", "audit.read_failed"):
        assert only(world, code) == [], code


@pytest.mark.parametrize("level", LEVELS)
@covers("episode.numeric_integrity@episode_close/publication_blocked")
def test_a_nonfinite_value_in_a_third_episode_is_reported_against_that_episode(tmp_path, level, monkeypatch):
    alter_staged_rows(monkeypatch, nan_in_column("observation.state.camera_position", 2, 3), episode_index=2)
    world = open_world(tmp_path, level)
    episodes = [clean_episode(world, episode_id=f"ep-{k}") for k in (1,)]
    episodes[0].end_episode()
    for k in (2, 3):
        episode = clean_episode(world, episode_id=f"ep-{k}")
        if k == 2:
            episode.end_episode()
        episodes.append(episode)
    finish(world, episodes[-1])
    expect(
        world,
        "episode.numeric_integrity",
        level,
        phase="episode_close",
        episode_index=2,
        episode_id="ep-3",
        frame_index=2,
        field="observation.state.camera_position",
        path=".rows/episode_002.parquet",
        expected="finite",
        **BLOCKED,
    )
    if level == "audit":
        assert {f.episode_index for f in only(world, "episode.numeric_integrity")} == {2}
    published_matches_level(world, level)
