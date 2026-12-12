# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Outcome of each integrity-level inventory rule at every level: one finding, exact location and evidence."""

from __future__ import annotations

import math
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import support
from data_quality_toolkit.human1m.writer import WriterError, tables
from support import HEIGHT, MAIN, WIDTH, WRIST_L, calibration, timestamps
from vsupport import (
    CLEAN,
    LEVELS,
    alter_staged_rows,
    approx,
    begin,
    clean_episode,
    covers,
    expect,
    finish,
    mp4_bytes,
    open_world,
    pose,
    put_video,
    put_videos,
    try_open,
    write_rows,
)

REJECT = {"severity": "error", "effect": "input_rejected"}
BLOCKED = {"severity": "error", "effect": "publication_blocked"}
DATA = "data/chunk-000/file-000.parquet"
ROWS = ".rows/episode_000.parquet"


def names(root: Path) -> list[str]:
    return sorted(p.name for p in root.iterdir())


# -- declaration ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("level", LEVELS)
@covers("shard.destination@declaration/input_rejected")
def test_shard_destination_exists(tmp_path, level):
    (tmp_path / "shard").mkdir()
    (tmp_path / "shard" / "keep.txt").write_text("mine")
    world, findings, error = try_open(tmp_path, level)
    assert world is None and isinstance(error, WriterError)
    f = expect(
        findings, "shard.destination", level, phase="declaration", episode_index=None, frame_index=None, **REJECT
    )
    assert f.destination == tmp_path / "shard" and "already exists" in f.message
    assert (tmp_path / "shard" / "keep.txt").read_text() == "mine"
    assert names(tmp_path) == ["shard"]  # no staging directory, nothing touched


@pytest.mark.parametrize("level", LEVELS)
@covers("shard.destination@declaration/input_rejected")
def test_shard_destination_parent_is_not_a_directory(tmp_path, level):
    (tmp_path / "file").write_text("x")
    world, findings, error = try_open(tmp_path, level, name="file/shard")
    assert world is None and isinstance(error, WriterError)
    f = expect(findings, "shard.destination", level, phase="declaration", episode_index=None, **REJECT)
    assert "not a directory" in f.message
    assert names(tmp_path) == ["file"]


@pytest.mark.parametrize("level", LEVELS)
@covers("shard.staging@declaration/input_rejected")
def test_shard_staging_directory_exists(tmp_path, level):
    (tmp_path / "shard.partial").mkdir()
    (tmp_path / "shard.partial" / "theirs.txt").write_text("someone else's recovery")
    world, findings, error = try_open(tmp_path, level)
    assert world is None and isinstance(error, WriterError)
    f = expect(
        findings, "shard.staging", level, phase="declaration", episode_index=None, frame_index=None, **REJECT
    )
    assert "shard.partial" in f.message and "exists" in f.message  # names the .partial path
    assert (tmp_path / "shard.partial" / "theirs.txt").read_text() == "someone else's recovery"
    assert not (tmp_path / "shard").exists()


@pytest.mark.parametrize("level", LEVELS)
@covers("shard.staging@declaration/input_rejected")
def test_shard_staging_cannot_be_created(tmp_path, level, monkeypatch):
    real = Path.mkdir

    def failing(self, *args, **kwargs):
        if self.name == "shard.partial":
            raise PermissionError(13, "Permission denied", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", failing)
    world, findings, error = try_open(tmp_path, level)
    assert world is None and isinstance(error, WriterError)
    f = expect(findings, "shard.staging", level, phase="declaration", episode_index=None, **REJECT)
    assert "shard.partial" in f.message and "PermissionError" in f.message
    assert names(tmp_path) == []


@pytest.mark.parametrize("fps", [0, -30, 29.97, "30", None, True])
@pytest.mark.parametrize("level", LEVELS)
@covers("config.fps@declaration/input_rejected")
def test_config_fps_invalid(tmp_path, level, fps):
    world, findings, error = try_open(tmp_path, level, fps=fps)
    assert world is None and isinstance(error, WriterError)
    f = expect(findings, "config.fps", level, phase="declaration", episode_index=None, frame_index=None, **REJECT)
    assert f.destination == tmp_path / "shard" and names(tmp_path) == []


@pytest.mark.parametrize("fps", [0, -30])
@pytest.mark.parametrize("level", LEVELS)
@covers("config.fps@declaration/input_rejected")
def test_config_fps_evidence(tmp_path, level, fps):
    world, findings, error = try_open(tmp_path, level, fps=fps)
    expect(
        findings,
        "config.fps",
        level,
        phase="declaration",
        field="config.fps",
        observed=fps,
        unit="frames/s",
        **REJECT,
    )


def _bad_intrinsics(tmp_path, level):
    world = open_world(tmp_path, level)
    cal = calibration()
    cal["views"][MAIN]["intrinsics"] = [50.0, 51.0, 32.0]  # three values for four declared parameters
    with pytest.raises(WriterError):
        world.shard.begin_episode(support.metadata("ep-1"), cal)
    return world


def _bad_transform(tmp_path, level):
    world = open_world(tmp_path, level)
    cal = calibration()
    cal["extrinsics"]["T_main_wrist_right"] = [[2.0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    with pytest.raises(WriterError):
        world.shard.begin_episode(support.metadata("ep-1"), cal)
    return world


@pytest.mark.parametrize("level", LEVELS)
@covers("episode.metadata@declaration/input_rejected")
def test_episode_metadata_malformed_intrinsics(tmp_path, level):
    world = _bad_intrinsics(tmp_path, level)
    f = expect(
        world, "episode.metadata", level, phase="declaration", episode_index=None, frame_index=None, **REJECT
    )
    assert "intrinsics" in f.message and MAIN in f.message
    episode = world.shard.begin_episode(support.metadata("ep-1"), calibration())  # a corrected retry opens
    write_rows(episode)
    put_videos(episode)
    assert finish(world, episode) is not None


@pytest.mark.parametrize("level", LEVELS)
@covers("episode.metadata@declaration/input_rejected")
def test_episode_metadata_malformed_intrinsics_evidence(tmp_path, level):
    world = _bad_intrinsics(tmp_path, level)
    f = expect(
        world,
        "episode.metadata",
        level,
        phase="declaration",
        video_id=MAIN,
        observed=3,
        expected=4,
        unit="parameters",
        **REJECT,
    )
    assert f.field is not None and "intrinsics" in f.field


@pytest.mark.parametrize("level", LEVELS)
@covers("episode.metadata@declaration/input_rejected")
def test_episode_metadata_nonrigid_transform(tmp_path, level):
    world = _bad_transform(tmp_path, level)
    f = expect(world, "episode.metadata", level, phase="declaration", episode_index=None, **REJECT)
    assert "T_main_wrist_right" in f.message and "rigid" in f.message
    world.shard.discard()


@pytest.mark.parametrize("level", LEVELS)
@covers("episode.metadata@declaration/input_rejected")
def test_episode_metadata_nonrigid_transform_evidence(tmp_path, level):
    world = _bad_transform(tmp_path, level)
    expect(
        world,
        "episode.metadata",
        level,
        phase="declaration",
        field="calibration.extrinsics.T_main_wrist_right",
        observed="nonrigid",
        expected="rigid 4x4",
        **REJECT,
    )


# -- capture and storage failure ---------------------------------------------------------------------------------
@pytest.mark.parametrize("level", LEVELS)
@covers("video.capture_failed@video/publication_blocked")
def test_video_capture_failed_message_is_the_reason_verbatim(tmp_path, level):
    reason = "Recorder queue retry deadline exceeded"
    world2 = open_world(tmp_path, level)
    episode = begin(world2)
    write_rows(episode)
    put_videos(episode, skip=(MAIN,))
    episode.reserve_video_path(MAIN, (WIDTH, HEIGHT), "h264")
    episode.submit_video_file(MAIN, failure_reason=reason)
    f = expect(
        world2,
        "video.capture_failed",
        level,
        phase="video",
        video_id=MAIN,
        episode_index=0,
        episode_id="ep-1",
        frame_index=None,
        message=reason,
        **BLOCKED,
    )
    assert f.observed is None and f.field is None
    assert finish(world2, episode) is None
    assert "episode.required_source" not in world2.rules()  # a failed video is accounted for, not "missing"
    assert world2.of(code="shard.incomplete")


@pytest.mark.parametrize("level", LEVELS)
@covers("writer.io_failed@observation/publication_blocked")
def test_writer_io_failed_on_a_row_write(tmp_path, level, monkeypatch):
    def broken(episode, rows):
        raise OSError(28, "No space left on device", str(episode.shard.staging / ".rows" / "episode_000.parquet"))

    monkeypatch.setattr(tables, "append_rows", broken)
    world = open_world(tmp_path, level)
    episode = begin(world)
    write_rows(episode, 1)
    assert finish(world, episode) is None
    f = expect(
        world,
        "writer.io_failed",
        level,
        phase="observation",
        episode_index=0,
        episode_id="ep-1",
        frame_index=0,
        path=ROWS,
        **BLOCKED,
    )
    assert "OSError" in f.message and "No space left on device" in f.message
    assert not (tmp_path / "shard").exists() and (tmp_path / "shard.partial").is_dir()


@pytest.mark.parametrize("level", LEVELS)
@covers("writer.io_failed@episode_close/publication_blocked")
def test_writer_io_failed_on_episode_close(tmp_path, level, monkeypatch):
    def broken(episode):
        raise OSError(5, "Input/output error", str(episode.shard.staging / ".rows" / "episode_000.parquet"))

    monkeypatch.setattr(tables, "close_rows", broken)
    world = open_world(tmp_path, level)
    episode = clean_episode(world)
    assert finish(world, episode) is None
    f = expect(
        world,
        "writer.io_failed",
        level,
        phase="episode_close",
        episode_index=0,
        frame_index=None,
        path=ROWS,
        **BLOCKED,
    )
    assert "Input/output error" in f.message
    assert world.of(code="shard.incomplete") and world.published is None


@pytest.mark.parametrize("level", LEVELS)
@covers("writer.io_failed@shard_close/publication_blocked")
def test_writer_io_failed_on_the_shard_data_file(tmp_path, level, monkeypatch):
    real = pq.ParquetWriter.close
    failed = []

    def closing(self):
        if isinstance(self.where, (str, Path)) and not failed:  # the shard data file; row files are handles
            failed.append(self)
            real(self)  # release the file, then report the failure once
            raise OSError(28, "No space left on device", str(self.where))
        real(self)

    monkeypatch.setattr(pq.ParquetWriter, "close", closing)
    world = open_world(tmp_path, level)
    episode = clean_episode(world)
    assert finish(world, episode) is None
    f = expect(
        world,
        "writer.io_failed",
        level,
        phase="shard_close",
        episode_index=None,
        frame_index=None,
        path=DATA,
        **BLOCKED,
    )
    assert "No space left on device" in f.message


@pytest.mark.parametrize("level", LEVELS)
@covers("shard.publish@shard_close/publication_blocked")
def test_shard_publish_rename_failure(tmp_path, level, monkeypatch):
    real = os.rename

    def renaming(src, dst, *args, **kwargs):
        if Path(dst).name == "shard":  # the publication rename only
            raise OSError(18, "Invalid cross-device link", str(dst))
        return real(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "rename", renaming)
    world = open_world(tmp_path, level)
    episode = clean_episode(world)
    assert finish(world, episode) is None
    f = expect(world, "shard.publish", level, phase="shard_close", episode_index=None, frame_index=None, **BLOCKED)
    assert "OSError" in f.message and "Invalid cross-device link" in f.message
    assert "writer.io_failed" not in world.rules() and not (tmp_path / "shard").exists()


@pytest.mark.parametrize("level", LEVELS)
@covers("shard.publish@shard_close/publication_blocked")
def test_shard_publish_metadata_write_failure(tmp_path, level, monkeypatch):
    def failing(self):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(tables.ShardSink, "_write_metadata", failing)
    world = open_world(tmp_path, level)
    episode = clean_episode(world)
    assert finish(world, episode) is None
    f = expect(world, "shard.publish", level, phase="shard_close", episode_index=None, frame_index=None, **BLOCKED)
    assert "No space left on device" in f.message
    assert "writer.io_failed" not in world.rules() and not (tmp_path / "shard").exists()
    assert not (tmp_path / "shard").exists()


# -- observation ------------------------------------------------------------------------------------------------
def _invalid_shape(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = begin(world)
    stamps = write_rows(episode, CLEAN - 1, stamps=timestamps(CLEAN))
    frame = episode.begin_frame(CLEAN - 1, stamps[CLEAN - 1])
    with pytest.raises(WriterError):
        frame.write("observation.state.camera_position", [0.0, 0.0])
    for name, value in pose(CLEAN - 1).items():  # the corrected value is accepted: nothing was consumed
        frame.write(name, value)
    frame.end()
    put_videos(episode)
    return world, episode


@pytest.mark.parametrize("level", LEVELS)
@covers("observation.invalid@observation/input_rejected")
def test_observation_invalid_shape(tmp_path, level):
    world, episode = _invalid_shape(tmp_path, level)
    f = expect(
        world,
        "observation.invalid",
        level,
        phase="observation",
        episode_index=0,
        frame_index=CLEAN - 1,
        field="observation.state.camera_position",
        **REJECT,
    )
    assert "shape" in f.message
    assert finish(world, episode) is not None


@pytest.mark.parametrize("level", LEVELS)
@covers("observation.invalid@observation/input_rejected")
def test_observation_invalid_shape_evidence(tmp_path, level):
    world, episode = _invalid_shape(tmp_path, level)
    expect(world, "observation.invalid", level, phase="observation", observed=[2], expected=[3], **REJECT)
    finish(world, episode)


@pytest.mark.parametrize("level", LEVELS)
@covers("frame.index@observation/input_rejected")
def test_frame_index_skipped(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = begin(world)
    stamps = write_rows(episode, 3, stamps=timestamps(CLEAN))
    with pytest.raises(WriterError):
        episode.begin_frame(5, stamps[5])
    write_rows(episode, CLEAN - 3, stamps=stamps, first=3)  # index 3 is still the next one
    expect(
        world,
        "frame.index",
        level,
        phase="observation",
        episode_index=0,
        frame_index=5,
        observed=5,
        expected=3,
        **REJECT,
    )
    put_videos(episode)
    assert finish(world, episode) is not None


@pytest.mark.parametrize("level", LEVELS)
@covers("frame.timestamp@observation/input_rejected")
def test_frame_timestamp_repeated(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = begin(world)
    stamps = write_rows(episode, 4, stamps=timestamps(CLEAN))
    with pytest.raises(WriterError):
        episode.begin_frame(4, stamps[3])  # the previous timestamp again
    write_rows(episode, CLEAN - 4, stamps=stamps, first=4)
    expect(
        world,
        "frame.timestamp",
        level,
        phase="observation",
        episode_index=0,
        frame_index=4,
        observed=stamps[3],
        expected=stamps[3],
        unit="s",
        **REJECT,
    )
    put_videos(episode)
    assert finish(world, episode) is not None


def _missing_field(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = begin(world)
    stamps = write_rows(episode, CLEAN - 1, stamps=timestamps(CLEAN))
    frame = episode.begin_frame(CLEAN - 1, stamps[CLEAN - 1])
    written = {"observation.state.camera_position", "observation.state.camera_rotation"}
    fields = pose(CLEAN - 1)
    for name in written:
        frame.write(name, fields[name])
    with pytest.raises(WriterError):
        frame.end()
    for name in set(fields) - written:  # the frame stays open and can be completed
        frame.write(name, fields[name])
    frame.end()
    put_videos(episode)
    return world, episode, sorted(set(support.SUPPLIED) - written)[0]


@pytest.mark.parametrize("level", LEVELS)
@covers("observation.missing@observation/input_rejected")
def test_observation_missing_field(tmp_path, level):
    world, episode, first_missing = _missing_field(tmp_path, level)
    expect(
        world,
        "observation.missing",
        level,
        phase="observation",
        episode_index=0,
        frame_index=CLEAN - 1,
        field=first_missing,
        **REJECT,
    )
    assert finish(world, episode) is not None


@pytest.mark.parametrize("level", LEVELS)
@covers("observation.missing@observation/input_rejected")
def test_observation_missing_field_evidence(tmp_path, level):
    world, episode, _ = _missing_field(tmp_path, level)
    expect(
        world, "observation.missing", level, phase="observation", observed="absent", expected="required", **REJECT
    )
    finish(world, episode)


# -- submitted video --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("level", LEVELS)
@covers("video.resolution@video/input_rejected")
def test_video_resolution_rejected_at_reservation(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = begin(world)
    write_rows(episode)
    with pytest.raises(WriterError):
        episode.reserve_video_path(MAIN, (1280, 720), "h264")
    expect(
        world,
        "video.resolution",
        level,
        phase="video",
        video_id=MAIN,
        episode_index=0,
        expected=[64, 48],
        unit="pixels",
        observed=lambda v: list(v) == [1280, 720],
        **REJECT,
    )
    put_videos(episode)
    assert finish(world, episode) is not None


@pytest.mark.parametrize("level", LEVELS)
@covers("video.resolution@video/publication_blocked")
def test_video_resolution_differs_when_decoded(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = begin(world)
    write_rows(episode)
    put_videos(episode, skip=(MAIN,))
    put_video(episode, MAIN, data=mp4_bytes(MAIN, CLEAN, size=(32, 24)))  # reserved at 64x48, encoded at 32x24
    assert finish(world, episode) is None
    expect(
        world,
        "video.resolution",
        level,
        phase="video",
        video_id=MAIN,
        episode_index=0,
        observed=[32, 24],
        expected=[64, 48],
        unit="pixels",
        frame_index=None,
        **BLOCKED,
    )
    assert world.published is None and (tmp_path / "shard.partial").is_dir()


@pytest.mark.parametrize("level", LEVELS)
@covers("video.missing@video/input_rejected")
def test_video_missing_at_submission(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = begin(world)
    write_rows(episode)
    put_videos(episode, skip=(MAIN,))
    path = episode.reserve_video_path(MAIN, (WIDTH, HEIGHT), "h264")
    with pytest.raises(WriterError):
        episode.submit_video_file(MAIN, CLEAN)  # nothing was written at the reserved path
    expect(
        world,
        "video.missing",
        level,
        phase="video",
        video_id=MAIN,
        episode_index=0,
        path="videos/observation.images.main/chunk-000/file-000.mp4",
        **REJECT,
    )
    path.write_bytes(mp4_bytes(MAIN, CLEAN))
    episode.submit_video_file(MAIN, CLEAN)  # the file appeared late: the same video is accepted
    assert finish(world, episode) is not None


@pytest.mark.parametrize("level", LEVELS)
@covers("video.missing@video/publication_blocked")
def test_video_missing_at_close(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = begin(world)
    write_rows(episode)
    put_videos(episode, skip=(MAIN,))
    path = put_video(episode, MAIN)
    path.unlink()  # the file vanishes after it was accepted
    assert finish(world, episode) is None
    expect(
        world,
        "video.missing",
        level,
        phase="video",
        video_id=MAIN,
        episode_index=0,
        path="videos/observation.images.main/chunk-000/file-000.mp4",
        **BLOCKED,
    )


@pytest.mark.parametrize("level", LEVELS)
@covers("video.unreadable@video/publication_blocked")
def test_video_unreadable(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = begin(world)
    write_rows(episode)
    put_videos(episode, skip=(MAIN,))
    put_video(episode, MAIN, data=b"not an mp4 at all" * 50)
    assert finish(world, episode) is None
    expect(world, "video.unreadable", level, phase="video", video_id=MAIN, episode_index=0, **BLOCKED)
    assert "episode.required_source" not in world.rules()


@pytest.mark.parametrize("level", LEVELS)
@covers("video.frame_count_mismatch@video/publication_blocked")
def test_video_frame_count_mismatch_decoded_versus_reported(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = begin(world)
    write_rows(episode)
    put_videos(episode, skip=(MAIN,))
    put_video(episode, MAIN, reported=CLEAN + 1)  # the caller says 34 images; the file holds 33
    assert finish(world, episode) is None
    expect(
        world,
        "video.frame_count_mismatch",
        level,
        phase="video",
        video_id=MAIN,
        episode_index=0,
        frame_index=None,
        observed=CLEAN,
        expected=CLEAN + 1,
        unit="frames",
        **BLOCKED,
    )
    assert world.of(code="video.frame_parity") == []  # the decoded count equals the observation rows


@pytest.mark.parametrize("level", LEVELS)
@covers("video.frame_parity@episode_close/publication_blocked")
def test_video_frame_parity_decoded_versus_rows(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = begin(world)
    write_rows(episode)
    put_videos(episode, skip=(MAIN,))
    put_video(episode, MAIN, CLEAN - 1)  # honestly reports and delivers 32 images for 33 rows
    assert finish(world, episode) is None
    f = expect(
        world,
        "video.frame_parity",
        level,
        phase="episode_close",
        video_id=MAIN,
        episode_index=0,
        observed=CLEAN - 1,
        expected=CLEAN,
        unit="frames",
        frame_index=None,
        **BLOCKED,
    )
    assert WRIST_L in f.message  # names the comparison views
    assert world.of(code="video.frame_count_mismatch") == []


# -- episode.required_source -------------------------------------------------------------------------------------
@pytest.mark.parametrize("level", LEVELS)
@covers("episode.required_source@episode_close/publication_blocked")
def test_required_source_video_never_submitted(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = begin(world)
    write_rows(episode)
    put_videos(episode, skip=(WRIST_L,))
    assert finish(world, episode) is None
    expect(
        world,
        "episode.required_source",
        level,
        phase="episode_close",
        video_id=WRIST_L,
        episode_index=0,
        field=None,
        observed=0,
        expected=1,
        unit="data items",
        where={"video_id": WRIST_L},
        **BLOCKED,
    )
    assert world.of(code="video.missing") == []  # absent data is not an absent file


@pytest.mark.parametrize("level", LEVELS)
@covers("episode.required_source@episode_close/publication_blocked")
def test_required_source_episode_without_rows(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = begin(world)
    assert finish(world, episode) is None
    expect(
        world,
        "episode.required_source",
        level,
        phase="episode_close",
        field="observations",
        video_id=None,
        episode_index=0,
        observed=0,
        expected=1,
        unit="data items",
        where={"field": "observations"},
        **BLOCKED,
    )


@pytest.mark.parametrize("level", LEVELS)
@covers("episode.required_source@episode_close/publication_blocked")
def test_required_source_video_with_zero_images(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = begin(world)
    write_rows(episode)
    put_videos(episode, skip=(MAIN,))
    put_video(episode, MAIN, reported=0)
    assert finish(world, episode) is None
    expect(
        world,
        "episode.required_source",
        level,
        phase="episode_close",
        video_id=MAIN,
        episode_index=0,
        observed=0,
        expected=1,
        unit="data items",
        where={"video_id": MAIN},
        **BLOCKED,
    )


# -- stored timestamps --------------------------------------------------------------------------------------------
def with_timestamps(table, values):
    index = table.schema.get_field_index("timestamp")
    return table.set_column(index, table.schema.field("timestamp"), pa.array(values, pa.float64()))


@pytest.mark.parametrize("level", LEVELS)
@covers("episode.timestamp_integrity@episode_close/publication_blocked")
def test_stored_timestamp_moves_backward(tmp_path, level, monkeypatch):
    def edit(table):
        stamps = table.column("timestamp").to_pylist()
        stamps[5] = stamps[4] - 0.01  # the stored file now disagrees with what the writer accepted
        return with_timestamps(table, stamps)

    alter_staged_rows(monkeypatch, edit)
    world = open_world(tmp_path, level)
    episode = clean_episode(world)
    stamps = timestamps(CLEAN)
    assert finish(world, episode) is None
    expect(
        world,
        "episode.timestamp_integrity",
        level,
        phase="episode_close",
        episode_index=0,
        frame_index=5,
        field="timestamp",
        observed=approx(stamps[4] - 0.01, abs=1e-6),
        expected=approx(stamps[4], abs=1e-6),
        unit="s",
        **BLOCKED,
    )
    assert world.published is None


@pytest.mark.parametrize("level", LEVELS)
@covers("episode.timestamp_integrity@episode_close/publication_blocked")
def test_stored_timestamp_repeats_or_is_nonfinite(tmp_path, level, monkeypatch):
    def edit(table):
        stamps = table.column("timestamp").to_pylist()
        stamps[3] = float("nan")
        stamps[7] = stamps[6]
        return with_timestamps(table, stamps)

    alter_staged_rows(monkeypatch, edit)
    world = open_world(tmp_path, level)
    episode = clean_episode(world)
    assert finish(world, episode) is None
    f = expect(
        world,
        "episode.timestamp_integrity",
        level,
        phase="episode_close",
        episode_index=0,
        frame_index=3,
        field="timestamp",
        unit="s",
        **BLOCKED,
    )
    assert math.isnan(f.observed)  # only the first offending frame is named
    assert world.published is None
