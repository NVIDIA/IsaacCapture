# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Video presentation intervals, per-view consistency across episodes, and caller-input isolation."""

from __future__ import annotations

import subprocess
import threading
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from data_quality_toolkit.human1m.writer import WriterError, media
from support import (
    FPS,
    HEIGHT,
    MAIN,
    VIEW_IDS,
    WIDTH,
    WRIST_L,
    calibration,
    close,
    encode_mp4,
    make_world,
    metadata,
    pattern,
    read_shard,
    timestamps,
    values,
)

N = 6
STAMPS = timestamps(N)


def write_rows(episode):
    for i in range(N):
        with episode.begin_frame(i, STAMPS[i]) as f:
            for field, value in values(i).items():
                f.write(field, value)


def add_videos(episode, *, per_view=None):
    """Encode and submit every view; ``per_view[video_id]`` holds encode_mp4 keyword overrides."""
    for video_id in VIEW_IDS:
        kwargs = (per_view or {}).get(video_id, {})
        path = episode.reserve_video_path(video_id, (WIDTH, HEIGHT), kwargs.get("declared_codec", "h264"))
        encode_mp4(
            path,
            [pattern(video_id, i) for i in range(N)],
            **{k: v for k, v in kwargs.items() if k != "declared_codec"},
        )
        episode.submit_video_file(video_id, N)


def publish_one(tmp_path, per_view=None, name="shard"):
    world = make_world(tmp_path, name=name)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    write_rows(episode)
    add_videos(episode, per_view=per_view)
    return world, close(world, episode)


# -- presentation interval ------------------------------------------------------------------------------------
def test_interval_follows_the_files_presentation_times(tmp_path):
    world, path = publish_one(tmp_path, {MAIN: {"pts_offset": 1.0}})
    assert path is not None and world.findings == []
    eps = read_shard(path).episodes
    assert eps.column(f"videos/{MAIN}/from_timestamp").to_pylist() == pytest.approx([1.0], abs=1e-4)
    assert eps.column(f"videos/{MAIN}/to_timestamp").to_pylist() == pytest.approx([1.0 + N / FPS], abs=1e-4)
    for view in (WRIST_L, "observation.images.wrist_right"):
        assert eps.column(f"videos/{view}/from_timestamp").to_pylist() == pytest.approx([0.0], abs=1e-4)
        assert eps.column(f"videos/{view}/to_timestamp").to_pylist() == pytest.approx([N / FPS], abs=1e-4)


def assert_interval_blocked(world, path):
    assert path is None and not world.destination.exists()
    assert world.destination.with_name("shard.partial").is_dir()
    blocked = world.of(code="video.interval")
    assert {f.video_id for f in blocked} == set(VIEW_IDS)
    assert all(
        (f.severity, f.effect, f.phase, f.episode_index) == ("error", "publication_blocked", "video", 0)
        for f in blocked
    )
    assert world.of(code="video.interval.unverified") == []  # there is no warning-and-fallback path any more


def test_unreadable_interval_blocks_publication(tmp_path, monkeypatch):
    monkeypatch.setattr(media, "_interval", lambda packets, frames: (None, None))
    world, path = publish_one(tmp_path, {MAIN: {"pts_offset": 1.0}})
    assert_interval_blocked(world, path)


def test_missing_ffprobe_blocks_publication(tmp_path, monkeypatch):
    monkeypatch.setattr(media, "shutil", SimpleNamespace(which=lambda name: None))
    world, path = publish_one(tmp_path)
    assert_interval_blocked(world, path)
    assert {f.video_id for f in world.of(code="video.gop.unverified")} == set(VIEW_IDS)  # still a warning


@pytest.mark.parametrize("damage", ["na_duration", "dropped_terminal_packet", "na_pts"])
def test_incomplete_packet_times_block_publication(tmp_path, monkeypatch, damage):
    real_run = subprocess.run

    def run(cmd, *args, **kwargs):
        done = real_run(cmd, *args, **kwargs)
        if "packet=pts_time,duration_time" not in " ".join(map(str, cmd)):
            return done
        lines = done.stdout.splitlines()
        if damage == "na_duration":
            lines[-1] = lines[-1].split(",")[0] + ",N/A"
        elif damage == "na_pts":
            lines[0] = "N/A," + lines[0].split(",")[1]
        else:
            lines = lines[:-1]
        done.stdout = "\n".join(lines) + "\n"
        return done

    monkeypatch.setattr(media, "subprocess", SimpleNamespace(run=run))
    world, path = publish_one(tmp_path)
    assert_interval_blocked(world, path)


# -- per-view consistency across episodes ----------------------------------------------------------------------
def test_later_episode_with_a_different_codec_is_inconsistent(tmp_path):
    world = make_world(tmp_path)
    first = world.shard.begin_episode(metadata("ep-1"), calibration())
    write_rows(first)
    add_videos(first)
    first.end_episode()
    second = world.shard.begin_episode(metadata("ep-2"), calibration())
    write_rows(second)
    add_videos(second, per_view={MAIN: {"codec": "libx265", "declared_codec": "h265"}})
    published = close(world, second)
    assert published is None
    (finding,) = world.of(code="video.inconsistent")
    assert (finding.video_id, finding.severity, finding.effect, finding.phase) == (
        MAIN,
        "error",
        "publication_blocked",
        "video",
    )
    assert (finding.episode_index, finding.episode_id) == (1, "ep-2")
    assert not world.destination.exists() and world.destination.with_name("shard.partial").is_dir()
    assert not any(f.code == "video.codec" for f in world.findings)  # each file matches its own declaration


def test_matching_episodes_are_consistent(tmp_path):
    world = make_world(tmp_path)
    episodes = []
    for eid in ("ep-1", "ep-2"):
        episode = world.shard.begin_episode(metadata(eid), calibration())
        write_rows(episode)
        add_videos(episode)
        episodes.append(episode)
        episode.end_episode()
    world.shard.end_shard()
    assert world.of(code="video.inconsistent") == [] and world.published is not None


def test_unrecognized_codec_blocks_publication(tmp_path, monkeypatch):
    real = media.probe
    monkeypatch.setattr(media, "probe", lambda path: replace(real(path), codec=None))
    world, path = publish_one(tmp_path)
    assert path is None
    unrecognized = world.of(code="video.codec.unrecognized")
    assert {f.video_id for f in unrecognized} == set(VIEW_IDS)
    assert all(f.effect == "publication_blocked" and f.episode_index == 0 for f in unrecognized)


# -- end_shard / discard wait for producer-thread handler calls --------------------------------------------------
def parked_handler():
    entered, gate = threading.Event(), threading.Event()

    def handler(finding):
        if finding.code == "video.unknown" and threading.current_thread().name == "producer" and not gate.is_set():
            entered.set()
            assert gate.wait(30)

    return handler, entered, gate


def start_refused_call_parked_in_handler(world, episode, entered):
    def refused():
        with pytest.raises(Exception, match="not a declared view"):
            episode.reserve_video_path("observation.images.nope", (WIDTH, HEIGHT), "h264")

    thread = threading.Thread(target=refused, name="producer")
    thread.start()
    assert entered.wait(30)  # the refusal is queued and its handler call is held on the producer thread
    return thread


@pytest.mark.parametrize("closer", ["end_shard", "discard"])
def test_close_waits_for_a_deferred_handler_call(tmp_path, closer):
    handler, entered, gate = parked_handler()
    world = make_world(tmp_path, handler=handler)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    write_rows(episode)
    add_videos(episode)
    producer = start_refused_call_parked_in_handler(world, episode, entered)
    episode.end_episode() if closer == "end_shard" else None
    finished = threading.Event()
    errors = []

    def run():
        try:
            getattr(world.shard, closer)()
        except BaseException as error:  # noqa: BLE001
            errors.append(error)
        finally:
            finished.set()

    thread = threading.Thread(target=run)
    thread.start()
    assert not finished.wait(0.5)  # still waiting for the in-flight handler call
    gate.set()
    producer.join(30)
    thread.join(30)
    assert finished.is_set() and errors == []
    if closer == "end_shard":
        assert (world.destination / "meta" / "info.json").is_file()
    else:
        assert not world.destination.exists() and not world.destination.with_name("shard.partial").exists()


# -- begin_episode copies the calibration ---------------------------------------------------------------------
def test_caller_can_reuse_calibration_after_begin_episode(tmp_path):
    def run(name, mutate):
        world = make_world(tmp_path, name=name)
        cal = calibration()
        cal["views"][MAIN]["intrinsics"] = np.array([50.0, 51.0, 32.0, 24.0])
        cal["views"][MAIN]["parameter_names"] = np.array(["fx", "fy", "cx", "cy"])
        cal["extrinsics"]["T_main_wrist_right"] = np.array(cal["extrinsics"]["T_main_wrist_right"])
        episode = world.shard.begin_episode(metadata("ep-1"), cal)
        if mutate:
            cal["views"][MAIN]["intrinsics"][:] = -1.0
            cal["views"][MAIN]["parameter_names"][:] = "zz"
            cal["views"][MAIN]["model"] = "changed"
            cal["extrinsics"]["T_main_wrist_right"][:] = 0.0
            cal["extrinsics"].clear()
            cal["views"].pop(WRIST_L)
        write_rows(episode)
        add_videos(episode)
        path = close(world, episode)
        assert path is not None, world.findings
        return read_shard(path).episodes

    untouched, reused = run("untouched", False), run("reused", True)
    assert reused.equals(untouched)
    assert reused.column("camera_intrinsics/main").to_pylist() == [[50.0, 51.0, 32.0, 24.0]]
    assert reused.column("camera_model/main").to_pylist() == ["pinhole"]
    assert reused.column("camera_extrinsics/T_main_wrist_right").to_pylist()[0][3::4][:3] == [1.0, 2.0, 3.0]


# -- the shard configuration is copied at begin_shard ------------------------------------------------------------
def declarations(mapping_form: bool):
    """A fresh config with subtask and calibration declarations, in the mapping or the ShardConfig form."""
    from data_quality_toolkit.human1m.types import ShardConfig, ViewGeometry

    extras = {
        "subtask_columns": {"note": {"type": "string"}},
        "calibration_features": {"camera_intrinsics/main": {"shape": [4], "dtype": "float64"}},
    }
    if mapping_form:
        views = {v: {"width": WIDTH, "height": HEIGHT} for v in VIEW_IDS}
        return {"layout": "collection", "fps": FPS, "views": views, **extras}, views
    views = {v: ViewGeometry(WIDTH, HEIGHT) for v in VIEW_IDS}
    return ShardConfig("collection", FPS, views, **extras), views


@pytest.mark.parametrize("mapping_form", [True, False], ids=["mapping", "ShardConfig"])
def test_caller_can_mutate_the_config_after_begin_shard(tmp_path, mapping_form):
    from data_quality_toolkit.human1m.types import ViewGeometry
    from data_quality_toolkit.human1m.writer import begin_shard

    def run(name, mutate):
        config, views = declarations(mapping_form)
        shard = begin_shard(tmp_path / name, config)
        if mutate:
            if mapping_form:
                views[MAIN]["width"] = 999
                views["observation.images.extra"] = {"width": 8, "height": 8}
                config["subtask_columns"]["note"]["type"] = "int64"
                config["calibration_features"]["camera_intrinsics/main"]["shape"] = [9]
                config["calibration_features"].clear()
            else:
                views[MAIN] = ViewGeometry(1, 1)
                views.pop(WRIST_L)
                config.subtask_columns["note"]["type"] = "int64"
                config.calibration_features["camera_intrinsics/main"]["shape"] = [9]
                config.calibration_features.clear()
        episode = shard.begin_episode(metadata("ep-1"), calibration())
        write_rows(episode)
        add_videos(episode)
        episode.write_subtask("only", start=0.0, end=1.0, source_id="s", attributes={"note": "x"})
        episode.end_episode()
        shard.end_shard()
        assert (tmp_path / name / "meta" / "info.json").is_file()
        return read_shard(tmp_path / name)

    untouched, reused = run("untouched", False), run("reused", True)
    assert reused.info == untouched.info
    assert reused.info["features"][MAIN]["shape"] == [HEIGHT, WIDTH, 3]
    assert reused.info["features"]["camera_intrinsics/main"]["shape"] == [4]
    assert reused.data.equals(untouched.data) and reused.episodes.equals(untouched.episodes)
    assert reused.subtasks.equals(untouched.subtasks)
    assert reused.subtasks.column("note").to_pylist() == ["x"]


# -- timestamps are judged at float32 precision ------------------------------------------------------------------
def write_frame_at(episode, i, stamp):
    with episode.begin_frame(i, stamp) as f:
        for field, value in values(i).items():
            f.write(field, value)


@pytest.mark.parametrize(
    "stamp", [1.00000001, 1.0, 1e39, float("inf")], ids=["float32_equal", "equal", "overflow", "inf"]
)
def test_timestamp_not_strictly_increasing_at_float32_is_refused(tmp_path, stamp):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    write_frame_at(episode, 0, 1.0)
    with pytest.raises(WriterError):
        episode.begin_frame(1, stamp)
    (finding,) = world.findings
    assert (finding.code, finding.severity, finding.effect, finding.phase) == (
        "frame.timestamp",
        "error",
        "input_rejected",
        "observation",
    )
    assert (finding.episode_index, finding.frame_index) == (0, 1)
    write_frame_at(episode, 1, 1.001)  # nothing was consumed: the same index continues
    for video_id in VIEW_IDS:
        path = episode.reserve_video_path(video_id, (WIDTH, HEIGHT), "h264")
        encode_mp4(path, [pattern(video_id, i) for i in range(2)])
        episode.submit_video_file(video_id, 2)
    published = close(world, episode)
    assert published is not None
    data = read_shard(world.destination).data
    assert data.column("timestamp").to_pylist() == [np.float32(1.0), np.float32(1.001)]
    assert len(world.findings) == 1


def test_overflowing_first_timestamp_is_refused(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    with pytest.raises(WriterError):
        episode.begin_frame(0, 1e39)
    assert [(f.code, f.effect, f.frame_index) for f in world.findings] == [
        ("frame.timestamp", "input_rejected", 0)
    ]
    write_frame_at(episode, 0, 0.0)  # a valid timestamp is still accepted at the same index


def test_valid_timestamp_pair_at_float32_resolution_works(tmp_path):
    world = make_world(tmp_path)
    episode = world.shard.begin_episode(metadata("ep-1"), calibration())
    write_frame_at(episode, 0, 1.0)
    write_frame_at(episode, 1, 1.0000002)  # one float32 step above 1.0
    assert world.findings == []
