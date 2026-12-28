# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Video access through the optional PyAV module, checked against an independent sequential decode."""

from __future__ import annotations

import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import reader_support as rs
from data_quality_toolkit.human1m import reader
from data_quality_toolkit.human1m.reader import video as video_module

pytest.importorskip("av")

MAIN, WRIST = "observation.images.main", "observation.images.wrist_left"
N = 24
REGULAR = [i * rs.STEP for i in range(N)]
ORIGIN = 3 * rs.TICKS_PER_S  # the wrist file's presentation clock starts three seconds in
OFFSET = [ORIGIN + i * rs.STEP for i in range(N)]
IRREGULAR_MS = [0, 20, 50, 100, 130, 190, 200, 260, 300, 330, 400, 420, 480, 500, 560, 600]
IRREGULAR = [t * 90 for t in IRREGULAR_MS]
SPLIT = 10  # episode A holds pictures 0..9 of each file, episode B the rest


def seconds(ticks):
    return ticks / rs.TICKS_PER_S


class Truth:
    """An MP4 decoded once, independently of the reader."""

    def __init__(self, path):
        self.path = path
        self.ticks, self.frames, self.base = rs.decode_sequentially(path)

    def segment(self, start, end):
        t = self.ticks * self.base
        keep = (t >= start - 1e-6) & (t < end - 1e-6)
        return self.ticks[keep], self.frames[keep]


def locator(ticks, first, last):
    """``[start_s, end_s)`` covering pictures ``first .. last`` (inclusive) of a file with these ticks."""
    return seconds(ticks[first]), seconds(ticks[last + 1]) if last + 1 < len(ticks) else seconds(
        ticks[last] + rs.STEP
    )


def place(root, key, ticks, **kwargs):
    path = root / "videos" / key / "chunk-000" / "file-000.mp4"
    rs.encode_pts_mp4(path, ticks, **kwargs)
    return path


@pytest.fixture(scope="module")
def two_episode_shard(tmp_path_factory):
    """One MP4 per view holding two episodes' segments; the views have different PTS origins; B-frames, GOP 8."""
    root = tmp_path_factory.mktemp("video") / "s"
    a = {MAIN: locator(REGULAR, 0, SPLIT - 1), WRIST: locator(OFFSET, 0, SPLIT - 1)}
    b = {MAIN: locator(REGULAR, SPLIT, N - 1), WRIST: locator(OFFSET, SPLIT, N - 1)}
    episodes = [
        rs.PackedEpisode(0, SPLIT, 0, episode_id="a", videos={k: (0, 0, *v) for k, v in a.items()}),
        rs.PackedEpisode(1, N - SPLIT, SPLIT, episode_id="b", videos={k: (0, 0, *v) for k, v in b.items()}),
    ]
    rs.make_packed(root, [rs.PackedFile(0, 0, 0, N, 8)], episodes)
    place(root, MAIN, REGULAR)
    place(root, WRIST, OFFSET)
    return root


@pytest.fixture(scope="module")
def truth(two_episode_shard):
    return {key: Truth(two_episode_shard / "videos" / key / "chunk-000" / "file-000.mp4") for key in (MAIN, WRIST)}


def episode_videos(shard, index):
    ref = list(shard.episodes())[index]
    return shard.open_episode(ref)


# -- the fixtures are what the tests claim ----------------------------------------------------------------
def test_fixtures_reorder_pictures_and_start_off_the_zero_origin(two_episode_shard, truth):
    path = two_episode_shard / "videos" / MAIN / "chunk-000" / "file-000.mp4"
    import av

    with av.open(str(path)) as container:
        packets = [p for p in container.demux(container.streams.video[0]) if p.size]
    assert any(p.dts < p.pts for p in packets), "no B-frame reordering in the fixture"
    assert len(rs.keyframe_ticks(path)) > 1
    assert truth[WRIST].ticks[0] == ORIGIN and truth[MAIN].ticks[0] == 0
    assert [len(t.ticks) for t in truth.values()] == [N, N]
    for expected in truth.values():
        assert [int(f[0, 0, 0]) for f in expected.frames[:4]] == pytest.approx(
            [rs.level(i) for i in range(4)], abs=6
        )


# -- agreement with the sequential decode ------------------------------------------------------------------------
@pytest.mark.parametrize("view", [MAIN, WRIST])
@pytest.mark.parametrize("index", [0, 1])
def test_timestamps_are_float64_on_the_mp4_timeline(two_episode_shard, truth, view, index):
    with reader.open_shard(two_episode_shard) as shard, episode_videos(shard, index) as episode:
        video = episode.videos[view]
        stamps = video.timestamps()
        ticks, _ = truth[view].segment(video.start_s, video.end_s)
        assert stamps.dtype == np.float64 and stamps.shape == (video.frame_count,)
        assert np.array_equal(stamps, ticks * truth[view].base)
        assert np.all(np.diff(stamps) > 0)
        assert video.start_s <= stamps[0] and stamps[-1] < video.end_s
        if view == WRIST:
            assert stamps[0] >= 3.0  # the file's own origin, not the episode's


@pytest.mark.parametrize("view", [MAIN, WRIST])
@pytest.mark.parametrize("index", [0, 1])
def test_random_access_scan_and_read_equal_the_sequential_decode(two_episode_shard, truth, view, index):
    with reader.open_shard(two_episode_shard) as shard, episode_videos(shard, index) as episode:
        video = episode.videos[view]
        _, expected = truth[view].segment(video.start_s, video.end_s)
        n = video.frame_count
        assert expected.shape == (n, rs.VIDEO_H, rs.VIDEO_W, 3)
        whole = video.read()
        assert whole.dtype == np.uint8 and np.array_equal(whole, expected)
        for size in (1, 3, 4, n, 100):
            batches = list(video.scan(batch_size=size))
            assert [len(b) for b in batches] == [min(size, n - k) for k in range(0, n, size)]
            assert np.array_equal(np.concatenate(batches), expected), size
        order = np.random.default_rng(index).permutation(n).tolist()
        for k in order:
            assert np.array_equal(video.read_frame(k), expected[k]), k
        base = 0 if index == 0 else SPLIT
        for k in range(n):  # the picture is the one the episode ordinal names
            assert abs(int(expected[k][0, 0, 0]) - rs.level(base + k)) <= 6


@pytest.mark.parametrize("first,count", [(0, 1), (1, 3), (2, 5), (5, 4), (9, 1), (3, None), (0, None)])
@pytest.mark.parametrize("size", [1, 2, 4, 100])
def test_sub_ranges_including_those_starting_off_a_keyframe(two_episode_shard, truth, first, count, size):
    with reader.open_shard(two_episode_shard) as shard, episode_videos(shard, 0) as episode:
        video = episode.videos[MAIN]
        _, expected = truth[MAIN].segment(video.start_s, video.end_s)
        stop = len(expected) if count is None else first + count
        part = video.read(first, count)
        assert np.array_equal(part, expected[first:stop])
        batches = list(video.scan(first, count, batch_size=size))
        assert np.array_equal(np.concatenate(batches), expected[first:stop])
        assert max(len(b) for b in batches) <= size


def test_the_segment_can_start_on_a_non_keyframe(tmp_path):
    ticks = REGULAR
    path = place(tmp_path / "s", MAIN, ticks)
    keys = rs.keyframe_ticks(path)
    start = next(i for i in range(1, N - 8) if ticks[i] not in keys and ticks[i + 7] not in keys)
    first, last = start, start + 7
    lo, hi = locator(ticks, first, last)
    rs.make_packed(
        tmp_path / "s",
        [rs.PackedFile(0, 0, 0, 8, 8)],
        [rs.PackedEpisode(0, 8, 0, videos={MAIN: (0, 0, lo, hi), WRIST: (0, 0, lo, hi)})],
    )
    expected = Truth(path)
    with reader.open_shard(tmp_path / "s") as shard, episode_videos(shard, 0) as episode:
        video = episode.videos[MAIN]
        want = expected.frames[first : last + 1]
        assert np.array_equal(video.read(), want)
        assert np.array_equal(np.concatenate(list(video.scan(batch_size=3))), want)
        assert np.array_equal(video.read_frame(0), want[0]) and np.array_equal(video.read_frame(7), want[7])
        assert np.array_equal(video.timestamps(), expected.ticks[first : last + 1] * expected.base)
        assert abs(int(video.read_frame(0)[0, 0, 0]) - rs.level(first)) <= 6


def test_variable_frame_rate_uses_the_stored_times_not_a_rate(tmp_path):
    path = place(tmp_path / "s", MAIN, IRREGULAR)
    lo, hi = locator(IRREGULAR, 0, len(IRREGULAR) - 1)
    rs.make_packed(
        tmp_path / "s",
        [rs.PackedFile(0, 0, 0, len(IRREGULAR), 8)],
        [rs.PackedEpisode(0, len(IRREGULAR), 0, videos={MAIN: (0, 0, lo, hi), WRIST: (0, 0, lo, hi)})],
    )
    truth = Truth(path)
    with reader.open_shard(tmp_path / "s") as shard, episode_videos(shard, 0) as episode:
        video = episode.videos[MAIN]
        stamps = video.timestamps()
        assert np.array_equal(stamps, truth.ticks * truth.base)
        assert len(set(np.round(np.diff(stamps), 6))) > 3  # genuinely irregular
        assert np.array_equal(video.read(), truth.frames)
        for k in (0, 5, 9, 15, 3):
            assert np.array_equal(video.read_frame(k), truth.frames[k])
        assert np.array_equal(np.concatenate(list(video.scan(4, 9, batch_size=4))), truth.frames[4:13])


def test_scan_batches_are_independent_and_survive_closing_the_shard(two_episode_shard, truth):
    with reader.open_shard(two_episode_shard) as shard, episode_videos(shard, 1) as episode:
        video = episode.videos[MAIN]
        batches = list(video.scan(batch_size=4))
        shard.close()
        assert not np.shares_memory(batches[0], batches[1])
        _, expected = truth[MAIN].segment(video.start_s, video.end_s)
        assert np.array_equal(np.concatenate(batches), expected)
        assert np.array_equal(video.read(2, 3), expected[2:5])  # the shard reopens what it needs


# -- empty and end ranges, invalid arguments ----------------------------------------------------------------
@pytest.mark.parametrize("first,count", [(10, None), (10, 0), (0, 0), (4, 0)])
def test_empty_and_end_reads_have_the_picture_shape(two_episode_shard, first, count):
    with reader.open_shard(two_episode_shard) as shard, episode_videos(shard, 0) as episode:
        video = episode.videos[MAIN]
        out = video.read(first, count)
        assert out.shape == (0, rs.VIDEO_H, rs.VIDEO_W, 3) and out.dtype == np.uint8
        assert list(video.scan(first, count)) == []


@pytest.mark.parametrize(
    "args,kwargs",
    [
        ((-1,), {}),
        ((11,), {}),
        ((0, 11), {}),
        ((6, 5), {}),
        ((0, -1), {}),
        ((True,), {}),
        ((1.0,), {}),
        ((0, 2.0), {}),
        ((None, 1), {}),
        ((0, 2), {"batch_size": 0}),
        ((0, 2), {"batch_size": -3}),
        ((0, 2), {"batch_size": True}),
        ((0, 2), {"batch_size": 2.0}),
    ],
)
def test_invalid_ranges_and_batch_sizes_raise_at_the_call(two_episode_shard, args, kwargs):
    with reader.open_shard(two_episode_shard) as shard, episode_videos(shard, 0) as episode:
        video = episode.videos[MAIN]
        with pytest.raises(ValueError, match="frames|first_frame|integer|positive|num_frames"):
            video.scan(*args, **kwargs)
        if not kwargs:
            with pytest.raises(ValueError):
                video.read(*args)


@pytest.mark.parametrize("frame", [-1, 10, 99, True, 1.0, None, "0"])
def test_invalid_frame_ordinals(two_episode_shard, frame):
    with reader.open_shard(two_episode_shard) as shard, episode_videos(shard, 0) as episode:
        with pytest.raises(ValueError):
            episode.videos[MAIN].read_frame(frame)


def test_numpy_integers_are_accepted(two_episode_shard, truth):
    with reader.open_shard(two_episode_shard) as shard, episode_videos(shard, 0) as episode:
        video = episode.videos[MAIN]
        assert np.array_equal(video.read_frame(np.int64(3)), video.read(3, 1)[0])
        assert len(list(video.scan(np.int32(1), np.int64(4), batch_size=np.int64(2)))) == 2


# -- media errors --------------------------------------------------------------------------------------------
def media_copy(two_episode_shard, tmp_path):
    target = tmp_path / "s"
    shutil.copytree(two_episode_shard, target)
    return target, target / "videos" / MAIN / "chunk-000" / "file-000.mp4"


def assert_media_located(error, root, *, view=MAIN, episode=0, frames=None):
    assert error.location["shard"] == root.resolve() and error.location["view"] == view
    assert error.location["episode"] == episode and error.location["file"] == "file-000.mp4"
    assert str(root.resolve()) in str(error) and f"view={view}" in str(error)
    if frames is not None:
        assert error.location["frames"] == frames


ACCESS = {
    "timestamps": lambda v: v.timestamps(),
    "read_frame": lambda v: v.read_frame(2),
    "read": lambda v: v.read(1, 3),
    "scan": lambda v: list(v.scan(batch_size=2)),
}


@pytest.mark.parametrize("access", ACCESS)
def test_a_missing_file_is_a_located_media_error(two_episode_shard, tmp_path, access):
    root, mp4 = media_copy(two_episode_shard, tmp_path)
    mp4.unlink()
    with reader.open_shard(root) as shard, episode_videos(shard, 0) as episode:
        with pytest.raises(reader.MediaError, match="missing") as caught:
            ACCESS[access](episode.videos[MAIN])
        assert_media_located(caught.value, root)
        assert isinstance(caught.value, reader.ReaderError)
        assert episode.read(observations=["timestamp"])["timestamp"].shape == (SPLIT,)  # numbers are unaffected
        assert episode.videos[WRIST].read_frame(0).shape == (rs.VIDEO_H, rs.VIDEO_W, 3)  # other views too


@pytest.mark.parametrize("access", ACCESS)
@pytest.mark.parametrize("damage", ["garbage", "truncated", "empty"])
def test_unopenable_media_is_a_located_media_error(two_episode_shard, tmp_path, access, damage):
    root, mp4 = media_copy(two_episode_shard, tmp_path)
    data = mp4.read_bytes()
    mp4.write_bytes(
        {"garbage": b"not an mp4 at all" * 50, "truncated": data[: len(data) // 3], "empty": b""}[damage]
    )
    with reader.open_shard(root) as shard, episode_videos(shard, 0) as episode:
        with pytest.raises(reader.MediaError) as caught:
            ACCESS[access](episode.videos[MAIN])
        assert_media_located(caught.value, root)


def test_a_damaged_middle_never_raises_anything_but_media_error(two_episode_shard, tmp_path):
    root, mp4 = media_copy(two_episode_shard, tmp_path)
    data = bytearray(mp4.read_bytes())
    mid = len(data) // 3
    data[mid : mid + 200] = bytes(200)
    mp4.write_bytes(bytes(data))
    with reader.open_shard(root) as shard, episode_videos(shard, 0) as episode:
        video = episode.videos[MAIN]
        for access in ACCESS.values():
            try:
                access(video)
            except reader.MediaError as error:
                assert_media_located(error, root)


@pytest.mark.parametrize("delta", [-3, -1, 1, 4])
@pytest.mark.parametrize("access", ACCESS)
def test_a_segment_whose_picture_count_differs_from_the_frame_count(tmp_path, access, delta):
    path = place(tmp_path / "s", MAIN, REGULAR)
    lo, hi = locator(REGULAR, 0, 9)  # ten pictures
    count = 10 + delta
    rs.make_packed(
        tmp_path / "s",
        [rs.PackedFile(0, 0, 0, count, 8)],
        [rs.PackedEpisode(0, count, 0, episode_id="c", videos={MAIN: (0, 0, lo, hi), WRIST: (0, 0, lo, hi)})],
    )
    assert path.is_file()
    with reader.open_shard(tmp_path / "s") as shard, episode_videos(shard, 0) as episode:
        with pytest.raises(reader.MediaError, match=f"holds 10 pictures, expected {count}") as caught:
            ACCESS[access](episode.videos[MAIN])
        assert_media_located(caught.value, tmp_path / "s")
        assert caught.value.location["episode_id"] == "c"


def test_a_segment_outside_the_file_has_no_pictures(tmp_path):
    place(tmp_path / "s", MAIN, REGULAR)
    rs.make_packed(
        tmp_path / "s",
        [rs.PackedFile(0, 0, 0, 3, 3)],
        [rs.PackedEpisode(0, 3, 0, videos={MAIN: (0, 0, 50.0, 51.0), WRIST: (0, 0, 50.0, 51.0)})],
    )
    with reader.open_shard(tmp_path / "s") as shard, episode_videos(shard, 0) as episode:
        with pytest.raises(reader.MediaError, match="holds 0 pictures, expected 3"):
            episode.videos[MAIN].timestamps()


def test_a_file_with_no_video_stream(two_episode_shard, tmp_path):
    root, mp4 = media_copy(two_episode_shard, tmp_path)
    import av

    with av.open(str(mp4), "w") as out:
        stream = out.add_stream("aac", rate=8000)
        stream.codec_context.layout = "mono"
        frame = av.AudioFrame.from_ndarray(np.zeros((1, 1024), np.float32), format="fltp", layout="mono")
        frame.sample_rate = 8000
        frame.pts = 0
        for packet in stream.encode(frame):
            out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    with reader.open_shard(root) as shard, episode_videos(shard, 0) as episode:
        with pytest.raises(reader.MediaError, match="no video stream") as caught:
            episode.videos[MAIN].timestamps()
        assert_media_located(caught.value, root)


def test_decode_errors_name_the_requested_frames(two_episode_shard, tmp_path):
    root, mp4 = media_copy(two_episode_shard, tmp_path)
    mp4.unlink()
    with reader.open_shard(root) as shard, episode_videos(shard, 0) as episode:
        with pytest.raises(reader.MediaError) as caught:
            episode.videos[MAIN].read(2, 4)
        assert_media_located(caught.value, root)


@pytest.mark.parametrize("bframes,gop", [(0, 5), (1, 6), (3, 12)])
def test_random_ranges_of_a_longer_stream_match_the_sequential_decode(tmp_path, bframes, gop):
    count = 60
    ticks = [ORIGIN + i * rs.STEP for i in range(count)]
    path = place(tmp_path / "s", MAIN, ticks, bframes=bframes, gop=gop)
    lo, hi = locator(ticks, 7, 52)
    n = 46
    rs.make_packed(
        tmp_path / "s",
        [rs.PackedFile(0, 0, 0, n, 16)],
        [rs.PackedEpisode(0, n, 0, videos={MAIN: (0, 0, lo, hi), WRIST: (0, 0, lo, hi)})],
    )
    expected = Truth(path).frames[7:53]
    rng = np.random.default_rng(bframes)
    with reader.open_shard(tmp_path / "s") as shard, episode_videos(shard, 0) as episode:
        video = episode.videos[MAIN]
        for _ in range(12):
            first = int(rng.integers(0, n))
            take = int(rng.integers(0, n - first + 1))
            size = int(rng.integers(1, 9))
            assert np.array_equal(video.read(first, take), expected[first : first + take]), (first, take)
            got = list(video.scan(first, take, batch_size=size))
            assert (np.concatenate(got) if got else expected[:0]).shape == expected[first : first + take].shape
            if got:
                assert np.array_equal(np.concatenate(got), expected[first : first + take])
        for k in rng.permutation(n)[:15].tolist():
            assert np.array_equal(video.read_frame(k), expected[k]), k


# -- cached presentation times ----------------------------------------------------------------------------
TIMING_N = 12
TIMING_TICKS = [i * rs.STEP for i in range(TIMING_N)]


def timing_shard(tmp_path, lo_tick, hi_tick, frames):
    root = tmp_path / "s"
    rs.encode_pts_mp4(root / "videos" / MAIN / "chunk-000" / "file-000.mp4", TIMING_TICKS)
    videos = {MAIN: (0, 0, lo_tick / rs.TICKS_PER_S, hi_tick / rs.TICKS_PER_S)}
    rs.make_packed(
        root,
        [rs.PackedFile(0, 0, 0, frames, 8)],
        [rs.PackedEpisode(0, frames, 0, videos=videos)],
        video_names=(MAIN,),
    )
    return root


def test_repeated_frame_reads_open_the_timing_once(tmp_path, monkeypatch):
    root = timing_shard(tmp_path, TIMING_TICKS[2], TIMING_TICKS[8], 6)
    calls = []
    real = video_module._open
    monkeypatch.setattr(video_module, "_open", lambda ref, **extra: (calls.append(extra), real(ref, **extra))[1])
    with reader.open_shard(root) as shard, shard.open_episode(next(shard.episodes())) as episode:
        video = episode.videos[MAIN]
        for k in (0, 3, 5, 1, 0):
            video.read_frame(k)
        video.timestamps()
        video.read()
    timing_opens = [e for e in calls if not e]
    assert len(timing_opens) == 1
    assert len(calls) - 1 == 6  # a decode open per read_frame and for read(); timestamps() decodes nothing
    (ticks, base, seconds) = next(iter(shard._media.values())) if shard._media else (None, None, None)
    assert shard._media == {} or len(ticks) == TIMING_N  # closed shard may drop the cache


def test_the_cache_holds_ticks_time_base_and_seconds(tmp_path):
    root = timing_shard(tmp_path, TIMING_TICKS[2], TIMING_TICKS[8], 6)
    with reader.open_shard(root) as shard, shard.open_episode(next(shard.episodes())) as episode:
        episode.videos[MAIN].timestamps()
        ((ticks, base, seconds),) = shard._media.values()
        assert ticks.tolist() == TIMING_TICKS and np.array_equal(seconds, ticks * float(base))


def test_a_picture_exactly_at_the_start_is_included_and_at_the_end_excluded(tmp_path):
    root = timing_shard(tmp_path, TIMING_TICKS[3], TIMING_TICKS[7], 4)
    with reader.open_shard(root) as shard, shard.open_episode(next(shard.episodes())) as episode:
        stamps = episode.videos[MAIN].timestamps()
    assert stamps == pytest.approx([t / rs.TICKS_PER_S for t in TIMING_TICKS[3:7]], abs=1e-12) and len(stamps) == 4


def test_a_bound_one_microsecond_inside_either_edge_keeps_the_same_pictures(tmp_path):
    # start_s a hair late would drop picture 3; the 1e-6 s tolerance keeps it, and a hair-early end keeps 7 out
    root = timing_shard(tmp_path, TIMING_TICKS[3], TIMING_TICKS[7], 4)
    file = next((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    original = pq.read_table(file)
    for low, high in ((-5e-7, -5e-7), (5e-7, 5e-7)):
        table = original
        for name, delta in ((f"videos/{MAIN}/from_timestamp", low), (f"videos/{MAIN}/to_timestamp", high)):
            values = [v + delta for v in table.column(name).to_pylist()]
            table = rs.replace_column(table, name, pa.array(values, pa.float64()))
        pq.write_table(table, file)
        with reader.open_shard(root) as shard, shard.open_episode(next(shard.episodes())) as episode:
            assert len(episode.videos[MAIN].timestamps()) == 4
