# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Listing and describing a shard reads metadata only: no MP4 is opened and no data array is read."""

from __future__ import annotations

import builtins
import dataclasses
import io
import json
import os
import shutil
from pathlib import Path

import pytest
import reader_support as rs
import support
from data_quality_toolkit.human1m import reader


class Spy:
    """Records every MP4 open and every read of a ``data/`` Parquet file while installed."""

    def __init__(self, monkeypatch, root: Path):
        import pyarrow.parquet as pq

        self.root = Path(root).resolve()
        self.mp4: list[str] = []
        self.data: list[str] = []
        spy = self

        def note(file):
            if str(file).endswith(".mp4"):
                spy.mp4.append(str(file))

        def wrap_open(real):
            def opened(file, *args, **kwargs):
                note(file)
                return real(file, *args, **kwargs)

            return opened

        monkeypatch.setattr(builtins, "open", wrap_open(builtins.open))
        monkeypatch.setattr(io, "open", wrap_open(io.open))
        monkeypatch.setattr(os, "open", wrap_open(os.open))
        real_path_open = Path.open
        monkeypatch.setattr(Path, "open", lambda self, *a, **k: (note(self), real_path_open(self, *a, **k))[1])
        for name in ("read_bytes", "read_text"):
            real = getattr(Path, name)
            monkeypatch.setattr(
                Path, name, lambda self, *a, _real=real, **k: (note(self), _real(self, *a, **k))[1]
            )

        def record(source):
            if "/data/chunk-" in str(source).replace(os.sep, "/"):
                spy.data.append(str(source))

        real_file = pq.ParquetFile.__init__

        def file_init(self, source, *args, **kwargs):
            record(source)
            real_file(self, source, *args, **kwargs)

        monkeypatch.setattr(pq.ParquetFile, "__init__", file_init)
        real_table = pq.read_table

        def read_table(source, *args, **kwargs):
            record(source)
            return real_table(source, *args, **kwargs)

        monkeypatch.setattr(pq, "read_table", read_table)
        for name in ("read", "read_row_group", "read_row_groups", "iter_batches"):
            real = getattr(pq.ParquetFile, name)
            monkeypatch.setattr(
                pq.ParquetFile,
                name,
                lambda self, *a, _real=real, _name=name, **k: (spy.data.append(_name), _real(self, *a, **k))[1],
            )


@pytest.fixture
def no_mp4_rich(rich, tmp_path):
    """A copy of the rich shard with every MP4 removed, so an attempt to open one fails."""
    target = tmp_path / "no-mp4"
    shutil.copytree(rich.path, target)
    shutil.rmtree(target / "videos")
    return target


def test_the_spy_sees_a_data_read(rich, monkeypatch):
    spy = Spy(monkeypatch, rich.path)
    with reader.open_shard(rich.path) as shard, shard.open_episode(next(shard.episodes())) as episode:
        episode.read(observations=["timestamp"])
    assert spy.data


def test_metadata_calls_open_no_mp4_and_read_no_data(no_mp4_rich, monkeypatch):
    spy = Spy(monkeypatch, no_mp4_rich)
    paths = list(reader.discover_shards(no_mp4_rich))
    assert paths == [no_mp4_rich]
    with reader.open_shard(paths[0]) as shard:
        assert shard.frame_count == 18
        assert len(shard.observations) > 10 and shard.info["fps"] == support.FPS
        assert dict(shard.features) and shard.video_names
        for ref in shard.episodes():
            with shard.open_episode(ref) as episode:
                assert episode.frame_count == ref.frame_count
                assert episode.observations and episode.unavailable is not None
                videos = episode.videos
                assert set(videos) == set(shard.video_names)
                assert episode.reference_view == support.MAIN
                assert episode.calibration and episode.capabilities and episode.annotations
                assert episode.raw["episode_index"] == ref.episode_index
    assert spy.mp4 == [] and spy.data == []


def test_video_refs_of_missing_mp4s_are_still_described(no_mp4_rich):
    with reader.open_shard(no_mp4_rich) as shard, shard.open_episode(next(shard.episodes())) as episode:
        for ref in episode.videos.values():
            assert not ref.filename.exists() and ref.filename.suffix == ".mp4"


def test_a_data_read_still_opens_no_mp4(no_mp4_rich, monkeypatch):
    spy = Spy(monkeypatch, no_mp4_rich)
    with reader.open_shard(no_mp4_rich) as shard:
        for ref in shard.episodes():
            with shard.open_episode(ref) as episode:
                episode.read()
                episode.metadata  # noqa: B018
    assert spy.mp4 == [] and spy.data


def test_the_spy_would_catch_an_mp4_open(rich, monkeypatch):
    spy = Spy(monkeypatch, rich.path)
    with reader.open_shard(rich.path) as shard, shard.open_episode(next(shard.episodes())) as episode:
        video = next(iter(episode.videos.values()))
        with open(video.filename, "rb"):
            pass
    assert spy.mp4 == [str(video.filename)]


# -- VideoRef -------------------------------------------------------------------------------------------------
def test_video_ref_values_for_a_writer_shard(rich):
    root = Path(rich.path).resolve()
    with reader.open_shard(rich.path) as shard:
        for ordinal, ref in enumerate(shard.episodes()):
            with shard.open_episode(ref) as episode:
                assert list(episode.videos) == support.VIEWS
                for key, video in episode.videos.items():
                    assert isinstance(video.filename, Path)
                    assert video.filename == root / "videos" / key / "chunk-000" / f"file-{ordinal:03d}.mp4"
                    assert video.name == key
                    assert video.frame_count == ref.frame_count
                    assert (video.width, video.height, video.fps, video.codec) == (
                        support.WIDTH,
                        support.HEIGHT,
                        support.FPS,
                        "h264",
                    )
                    assert video.start_s == 0.0 and video.end_s > video.start_s
                    assert video.end_s == pytest.approx(ref.frame_count / support.FPS, abs=1e-6)


def test_video_refs_are_immutable(rich):
    with reader.open_shard(rich.path) as shard, shard.open_episode(next(shard.episodes())) as episode:
        video = episode.videos[support.MAIN]
        with pytest.raises(dataclasses.FrozenInstanceError):
            video.start_s = 1.0
        with pytest.raises(TypeError):
            episode.videos[support.MAIN] = video
        with pytest.raises(TypeError):
            del episode.videos[support.MAIN]
        assert episode.videos[support.MAIN] is video  # cached, not rebuilt per access


def test_undeclared_video_properties_are_none(tmp_path):
    files = [rs.PackedFile(0, 0, 0, 3, 3)]
    key = "observation.images.main"
    episodes = [rs.PackedEpisode(0, 3, 0, videos={key: (0, 0, 0.0, 0.1)})]
    path = rs.make_packed(tmp_path / "s", files, episodes, video_names=(key,))
    info_path = path / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["features"][key] = {"dtype": "video", "shape": None, "names": None}
    info_path.write_text(json.dumps(info))
    with reader.open_shard(path) as shard, shard.open_episode(next(shard.episodes())) as episode:
        video = episode.videos[key]
        assert (video.width, video.height, video.fps, video.codec) == (None, None, None, None)
        assert video.frame_count == 3


def test_a_shard_with_no_video_metadata_has_no_videos_and_no_reference_view(tmp_path):
    files = [rs.PackedFile(0, 0, 0, 3, 3)]
    path = rs.make_packed(tmp_path / "s", files, [rs.PackedEpisode(0, 3, 0)], video_names=())
    with reader.open_shard(path) as shard, shard.open_episode(next(shard.episodes())) as episode:
        assert dict(episode.videos) == {} and episode.reference_view is None


# -- reference view ---------------------------------------------------------------------------------------
def test_reference_view_is_main_for_mono_main_left_for_stereo_and_none_otherwise(rich, stereo, wrist_only):
    expected = {
        rich.path: "observation.images.main",
        stereo.path: "observation.images.main_left",
        wrist_only.path: None,
    }
    for path, view in expected.items():
        with reader.open_shard(path) as shard, shard.open_episode(next(shard.episodes())) as episode:
            assert episode.reference_view == view
            assert episode.capabilities["reference_view"] == view
            if view is not None:
                assert view in episode.videos


def test_main_wins_when_both_main_and_main_left_exist(tmp_path):
    views = ["observation.images.main_left", "observation.images.main"]
    built = rs.build_shard(tmp_path, [rs.EpisodeSpec("x", 2)], views=views)
    with reader.open_shard(built.path) as shard, shard.open_episode(next(shard.episodes())) as episode:
        assert episode.reference_view == "observation.images.main"
