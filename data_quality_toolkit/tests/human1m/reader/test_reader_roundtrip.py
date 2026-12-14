# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Round trip: shards written by the public writer read back as written, with the declared dtypes and shapes."""

from __future__ import annotations

import numpy as np
import pytest
import reader_support as rs
import support
from data_quality_toolkit.human1m import reader

SCALARS = {
    "index": np.int64,
    "episode_index": np.int64,
    "frame_index": np.int64,
    "timestamp": np.float32,
    "task_index": np.int64,
    "subtask_index": np.int64,
    "environment_index": np.int64,
    "scene_index": np.int64,
    rs.LEFT_MASK: np.int64,
    rs.RIGHT_MASK: np.int64,
    rs.LEFT_CONF: np.float32,
    rs.RIGHT_CONF: np.float32,
}
SHAPES = {
    rs.POS: ((3,), np.float32),
    rs.ROT: ((4,), np.float32),
    rs.HAND_L: ((21, 3), np.float32),
    rs.HAND_L_ROT: ((21, 4), np.float32),
    "observation.state.hand_right_cam": ((21, 3), np.float32),
    "observation.state.hand_right_cam_rotation": ((21, 4), np.float32),
    rs.EXTR: ((4, 4), np.float64),
}
STRINGS = ("scene_id", "collector_id")
EPISODES = ["ep-a", "ep-b", "ep-c"]


def open_ref(shard, episode_id):
    return next(r for r in shard.episodes() if r.episode_id == episode_id)


def assert_same(a, b):
    """Two read results agree in keys, dtype, shape, values and mask."""
    assert list(a) == list(b)
    for name in a:
        x, y = a[name], b[name]
        assert x.dtype == y.dtype and x.shape == y.shape, name
        assert np.array_equal(np.ma.getmaskarray(x), np.ma.getmaskarray(y)), name
        assert np.array_equal(np.ma.getdata(x), np.ma.getdata(y)), name


def concat(batches):
    names = list(batches[0])
    return {n: np.ma.concatenate([b[n] for b in batches]) for n in names}


def raw_rows(built, episode_id):
    """The episode's rows of the data file, read with pyarrow only."""
    files = support.read_shard(built.path)
    start = 0
    for spec in built.specs:
        if spec.episode_id == episode_id:
            return files.data.slice(start, spec.count)
        start += spec.count
    raise KeyError(episode_id)


# -- declarations ---------------------------------------------------------------------------------------------
def test_declared_dtypes_shapes_and_nullability(rich):
    with reader.open_shard(rich.path) as shard:
        assert not any(name.startswith("observation.images.") for name in shard.observations)
        for name, field in shard.observations.items():
            if name in SHAPES:
                shape, dtype = SHAPES[name]
                assert (field.shape, field.dtype) == (shape, np.dtype(dtype)), name
            elif name in STRINGS:
                assert (field.shape, field.dtype) == ((), np.dtype(object)), name
            else:
                assert (field.shape, field.dtype) == ((), np.dtype(SCALARS[name])), name
        nullable = {n for n, f in shard.observations.items() if f.nullable}
        assert nullable == {rs.LEFT_CONF, rs.LEFT_MASK, *STRINGS}
        assert set(shard.observations) == set(SCALARS) | set(SHAPES) | set(STRINGS)
        assert shard.observations[rs.POS].declaration == shard.features[rs.POS]


def test_episode_observations_follow_that_episodes_availability(rich):
    with reader.open_shard(rich.path) as shard:
        for episode_id, nullable in (("ep-a", set()), ("ep-b", {rs.LEFT_CONF, rs.LEFT_MASK})):
            with shard.open_episode(open_ref(shard, episode_id)) as episode:
                found = {n for n, f in episode.observations.items() if f.nullable} - set(STRINGS)
                assert found == nullable


# -- values ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("episode_id", EPISODES)
def test_read_returns_what_was_written(rich, episode_id):
    spec = next(s for s in rich.specs if s.episode_id == episode_id)
    written = rich.written[episode_id]
    with reader.open_shard(rich.path) as shard, shard.open_episode(open_ref(shard, episode_id)) as episode:
        rows = episode.read()
    for name, array in rows.items():
        assert array.shape[0] == spec.count, name
    for name, shape_dtype in SHAPES.items():
        shape, dtype = shape_dtype
        assert rows[name].shape == (spec.count, *shape) and rows[name].dtype == np.dtype(dtype), name
        assert not isinstance(rows[name], np.ma.MaskedArray), name
        assert np.array_equal(rows[name], written[name].astype(dtype)), name
    for name in (rs.RIGHT_MASK, rs.RIGHT_CONF, *(() if spec.unavailable else (rs.LEFT_MASK, rs.LEFT_CONF))):
        assert np.array_equal(rows[name], written[name].astype(SCALARS[name])), name
    assert np.array_equal(rows["timestamp"], np.array(rich.stamps[episode_id], np.float32))
    assert rows["frame_index"].tolist() == list(range(spec.count))


@pytest.mark.parametrize("episode_id", EPISODES)
def test_context_columns_match_an_independent_read(rich, episode_id):
    raw = raw_rows(rich, episode_id)
    with reader.open_shard(rich.path) as shard, shard.open_episode(open_ref(shard, episode_id)) as episode:
        rows = episode.read()
    for name in ("index", "episode_index", "task_index", "subtask_index", "environment_index", "scene_index"):
        assert rows[name].tolist() == raw.column(name).to_pylist(), name
    for name in STRINGS:
        assert rows[name].dtype == object and rows[name].tolist() == raw.column(name).to_pylist(), name
        assert not np.ma.getmaskarray(rows[name]).any()


def test_global_index_continues_across_episodes_and_follows_stored_order(rich):
    with reader.open_shard(rich.path) as shard:
        refs = list(shard.episodes())
        assert [r.episode_id for r in refs] == EPISODES
        assert [r.episode_index for r in refs] == [0, 1, 2]
        assert [(r.dataset_from, r.dataset_to) for r in refs] == [(0, 7), (7, 12), (12, 18)]
        for ref in refs:
            with shard.open_episode(ref) as episode:
                index = episode.read(observations=["index", "episode_index"])
                assert index["index"].tolist() == list(range(ref.dataset_from, ref.dataset_to))
                assert set(index["episode_index"].tolist()) == {ref.episode_index}
        assert shard.frame_count == 18


def test_unavailable_fields_are_all_masked_and_keep_their_dtype(rich):
    with reader.open_shard(rich.path) as shard, shard.open_episode(open_ref(shard, "ep-b")) as episode:
        rows = episode.read()
        assert episode.unavailable == {rs.LEFT_CONF, rs.LEFT_MASK}
    for name, dtype in ((rs.LEFT_CONF, np.float32), (rs.LEFT_MASK, np.int64)):
        column = rows[name]
        assert isinstance(column, np.ma.MaskedArray) and column.dtype == np.dtype(dtype)
        assert column.shape == (5,) and np.ma.getmaskarray(column).all()
        assert column.count() == 0


def test_an_episode_that_has_the_fields_reads_them_unmasked(rich):
    with reader.open_shard(rich.path) as shard, shard.open_episode(open_ref(shard, "ep-a")) as episode:
        rows = episode.read(observations=[rs.LEFT_CONF, rs.LEFT_MASK])
    for column in rows.values():
        assert not np.ma.getmaskarray(column).any()
    assert np.array_equal(rows[rs.LEFT_CONF], rich.written["ep-a"][rs.LEFT_CONF].astype(np.float32))


def test_measured_zero_confidence_and_zero_sentinels_are_data_not_missing(rich):
    with reader.open_shard(rich.path) as shard, shard.open_episode(open_ref(shard, "ep-b")) as episode:
        rows = episode.read()
    right = rows[rs.RIGHT_CONF]
    assert right.tolist() == [pytest.approx(0.9), 0.0, pytest.approx(0.9), 0.0, pytest.approx(0.9)]
    assert not np.ma.getmaskarray(right).any()
    assert rows[rs.RIGHT_MASK].tolist() == [1, 0, 1, 0, 1]
    for name in ("observation.state.hand_right_cam", "observation.state.hand_right_cam_rotation"):
        assert not rows[name][1].any() and not rows[name][3].any() and rows[name][0].any()
        assert not np.ma.getmaskarray(rows[name]).any()
    with reader.open_shard(rich.path) as shard, shard.open_episode(open_ref(shard, "ep-c")) as episode:
        first = episode.read(0, 1)
    assert first[rs.RIGHT_CONF].tolist() == [0.0] and not np.ma.getmaskarray(first[rs.RIGHT_CONF]).any()
    assert not first["observation.state.hand_right_cam"].any()


def test_hand_and_transform_values_keep_their_layout(rich):
    with reader.open_shard(rich.path) as shard, shard.open_episode(open_ref(shard, "ep-a")) as episode:
        rows = episode.read(2, 3, observations=[rs.HAND_L, rs.HAND_L_ROT, rs.EXTR])
    written = rich.written["ep-a"]
    assert np.array_equal(rows[rs.HAND_L][1, 4], written[rs.HAND_L][3, 4].astype(np.float32))
    assert np.array_equal(rows[rs.HAND_L_ROT][2, 20], written[rs.HAND_L_ROT][4, 20].astype(np.float32))
    assert np.array_equal(rows[rs.EXTR][0], written[rs.EXTR][2]) and rows[rs.EXTR].dtype == np.float64


def test_stereo_packaging_shard_round_trips(stereo):
    with reader.open_shard(stereo.path) as shard:
        for ref in shard.episodes():
            with shard.open_episode(ref) as episode:
                rows = episode.read()
                for name in (rs.POS, rs.HAND_L, rs.HAND_L_ROT):
                    dtype = SHAPES[name][1]
                    assert np.array_equal(rows[name], stereo.written[ref.episode_id][name].astype(dtype))
                assert episode.reference_view == "observation.images.main_left"
                assert list(episode.videos) == rs.STEREO_VIEWS
                assert episode.capabilities["layout"] == "packaging"
    with reader.open_shard(stereo.path) as shard, shard.open_episode(list(shard.episodes())[1]) as episode:
        assert episode.read()["right_hand_confidence"].tolist() == [pytest.approx(0.9)] * 2 + [0.0]


# -- subsets, read vs scan ---------------------------------------------------------------------------------
def test_observation_subset_keeps_request_order_and_collapses_repeats(rich):
    names = [rs.HAND_L, "timestamp", rs.HAND_L, rs.POS]
    with reader.open_shard(rich.path) as shard, shard.open_episode(open_ref(shard, "ep-a")) as episode:
        assert list(episode.read(observations=names)) == [rs.HAND_L, "timestamp", rs.POS]
        assert episode.read(observations=[]) == {}
        assert episode.read(observations=("timestamp",))["timestamp"].shape == (7,)


@pytest.mark.xfail(
    strict=True,
    reason="Episode._names iterates `observations` twice, so a one-shot iterator silently selects no fields",
)
def test_a_one_shot_iterator_of_names_selects_those_names(rich):
    with reader.open_shard(rich.path) as shard, shard.open_episode(open_ref(shard, "ep-a")) as episode:
        assert list(episode.read(observations=iter(["timestamp"]))) == ["timestamp"]


@pytest.mark.parametrize("episode_id", EPISODES)
@pytest.mark.parametrize("batch_size", [1, 2, 3, 4, 5, 7, 100])
def test_scan_concatenates_to_read(rich, episode_id, batch_size):
    with reader.open_shard(rich.path) as shard, shard.open_episode(open_ref(shard, episode_id)) as episode:
        whole = episode.read()
        batches = list(episode.scan(batch_size=batch_size))
        assert [len(b["timestamp"]) for b in batches] == [
            min(batch_size, episode.frame_count - k) for k in range(0, episode.frame_count, batch_size)
        ]
        assert_same(concat(batches), whole)


@pytest.mark.parametrize("first,count", [(0, 1), (1, 3), (2, None), (4, 1), (4, None), (3, 0)])
def test_ranges_agree_between_read_and_scan(rich, first, count):
    with reader.open_shard(rich.path) as shard, shard.open_episode(open_ref(shard, "ep-b")) as episode:
        part = episode.read(first, count)
        want = (episode.frame_count - first) if count is None else count
        assert part["timestamp"].shape == (want,)
        assert np.array_equal(part["timestamp"], episode.read()["timestamp"][first : first + want])
        batches = list(episode.scan(first, count, batch_size=2))
        if want:
            assert_same(concat(batches), part)
        else:
            assert batches == []


def test_scan_batches_stay_valid_and_are_independent(rich):
    with reader.open_shard(rich.path) as shard, shard.open_episode(open_ref(shard, "ep-a")) as episode:
        whole = episode.read()
        batches = list(episode.scan(batch_size=2))
        again = list(episode.scan(batch_size=2))
    assert len(batches) == 4
    for k, batch in enumerate(batches):
        assert_same(batch, {n: v[2 * k : 2 * k + 2] for n, v in whole.items()})
    for name in (rs.HAND_L, "timestamp"):
        for other in batches[1:]:
            assert not np.shares_memory(np.ma.getdata(batches[0][name]), np.ma.getdata(other[name]))
        assert not np.shares_memory(np.ma.getdata(batches[0][name]), np.ma.getdata(again[0][name]))
    assert_same(concat(batches), concat(again))


def test_scan_yields_lazily(rich):
    with reader.open_shard(rich.path) as shard, shard.open_episode(open_ref(shard, "ep-a")) as episode:
        stream = episode.scan(batch_size=3)
        assert next(stream)["timestamp"].shape == (3,)
        assert next(stream)["timestamp"].shape == (3,)
        assert next(stream)["timestamp"].shape == (1,)
        assert next(stream, None) is None


# -- empty and invalid requests -----------------------------------------------------------------------------
@pytest.mark.parametrize("first,count", [(5, None), (5, 0), (3, 0), (0, 0)])
def test_empty_reads_are_typed(rich, first, count):
    with reader.open_shard(rich.path) as shard, shard.open_episode(open_ref(shard, "ep-b")) as episode:
        rows = episode.read(first, count)
        assert list(rows) == list(episode.observations)
        for name, array in rows.items():
            field = episode.observations[name]
            assert array.shape == (0, *field.shape) and array.dtype == field.dtype, name
            assert isinstance(array, np.ma.MaskedArray) == field.nullable, name
        assert list(episode.scan(episode.frame_count)) == []
        assert list(episode.scan(2, 0)) == []


@pytest.mark.parametrize(
    "args",
    [
        {"first_frame": -1},
        {"first_frame": 6},
        {"first_frame": 5, "num_frames": 1},
        {"first_frame": 0, "num_frames": 6},
        {"first_frame": 2, "num_frames": 4},
        {"num_frames": -1},
        {"first_frame": True},
        {"num_frames": True},
        {"first_frame": 1.0},
        {"num_frames": 2.0},
        {"first_frame": "1"},
        {"first_frame": None},
        {"observations": ["nope"]},
        {"observations": ["timestamp", "nope"]},
        {"observations": "timestamp"},
        {"observations": [support.MAIN]},
    ],
)
def test_invalid_read_arguments_raise_value_error(rich, args):
    with reader.open_shard(rich.path) as shard, shard.open_episode(open_ref(shard, "ep-b")) as episode:
        with pytest.raises(ValueError):
            episode.read(**args)
        with pytest.raises(ValueError):
            next(episode.scan(**args))


@pytest.mark.parametrize("batch_size", [0, -1, True, 2.0, 1.5, None, "2"])
def test_invalid_batch_size_raises_value_error(rich, batch_size):
    with reader.open_shard(rich.path) as shard, shard.open_episode(open_ref(shard, "ep-b")) as episode:
        with pytest.raises(ValueError):
            next(episode.scan(batch_size=batch_size))


def test_numpy_integers_are_accepted_and_the_video_key_hint_is_given(rich):
    with reader.open_shard(rich.path) as shard, shard.open_episode(open_ref(shard, "ep-a")) as episode:
        rows = episode.read(np.int64(1), np.int32(2), observations=["timestamp"])
        assert rows["timestamp"].shape == (2,)
        assert len(list(episode.scan(np.int64(0), np.int64(3), batch_size=np.int64(2)))) == 2
        with pytest.raises(ValueError, match="episode.videos"):
            episode.read(observations=[support.MAIN])
        with pytest.raises(ValueError, match="ep-a"):
            episode.read(first_frame=99)
