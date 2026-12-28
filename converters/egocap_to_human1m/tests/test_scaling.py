# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Operation counts and old-behaviour equivalence of the converter's scan, grouping, matching and image paths."""

import importlib
from types import SimpleNamespace

import numpy as np
import pytest
import synth

import egocap_to_human1m as converter

convert = importlib.import_module("egocap_to_human1m.convert")
rows = importlib.import_module("egocap_to_human1m.rows")
video = importlib.import_module("egocap_to_human1m.video")


def _group_reference(prepared, limit):
    """The earlier grouping: it re-summed the open shard's frames for every take."""
    shards = []
    for item in prepared:
        if shards:
            current = shards[-1]
            hours = sum(p.plan.frames for p in current) / current[0].plan.fps / 3600
            fits = hours + item.plan.frames / item.plan.fps / 3600 <= convert.MAX_SHARD_HOURS
            if current[0].geometry == item.geometry and fits and (limit is None or len(current) < limit):
                current.append(item)
                continue
        shards.append([item])
    return shards


@pytest.mark.parametrize("seed", range(5))
def test_group_matches_the_resumming_reference(seed):
    rng = np.random.default_rng(seed)
    takes = [
        SimpleNamespace(
            geometry=int(rng.integers(0, 2)),
            plan=SimpleNamespace(fps=30, frames=int(rng.integers(1, 3) * 100_000 * int(rng.integers(1, 4)))),
        )
        for _ in range(40)
    ]
    for limit in (None, 1, 3):
        assert convert._group(takes, limit) == _group_reference(takes, limit)


def _match_reference(wanted, cam_t, tolerance):
    """Brute force: the nearest sample after the last match, over every such sample (ties to the earlier)."""
    matched, last = [], -1
    for t in wanted:
        later = range(last + 1, cam_t.size)
        best = min(later, key=lambda i: (abs(cam_t[i] - t), i), default=None)
        if best is not None and abs(cam_t[best] - t) <= tolerance:
            matched.append(best)
            last = best
        else:
            matched.append(-1)
    return np.asarray(matched)


def test_match_nearest_takes_the_first_unused_sample_when_the_neighbour_is_used():
    wanted = np.array([0.0, 0.01, 0.1, 0.2])
    cam_t = np.array([0.02, 0.04, 0.1, 0.2])
    assert rows._match_nearest(wanted, cam_t, 0.045).tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize("seed", range(20))
def test_match_nearest_keeps_indices_ties_and_rejections(seed):
    rng = np.random.default_rng(seed)
    cam_t = np.unique(np.round(rng.uniform(0, 5, 60), int(rng.integers(1, 4))))
    wanted = np.sort(np.round(rng.uniform(-0.5, 5.5, 80), int(rng.integers(1, 3))))  # coarse rounding makes ties
    for tolerance in (0.0, 0.01, 0.05, 1.0):
        got = rows._match_nearest(wanted, cam_t, tolerance)
        want = _match_reference(wanted, cam_t, tolerance)
        assert got.tolist() == want.tolist()
        assert int((got < 0).sum()) == int((want < 0).sum())


@pytest.mark.parametrize("seed", range(20))
def test_crossings_match_the_per_break_bracket_mask(seed):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 10, 50))
    sel = np.sort(rng.uniform(t[0], t[-1], 200))
    j = np.clip(np.searchsorted(t, sel), 1, t.size - 1)
    exact = rng.random(sel.size) < 0.2
    i0, i1 = np.where(exact, j, j - 1), j
    low, high = i0[~exact], i1[~exact]
    for b in rng.permutation(np.arange(0, t.size + 2)):  # unordered breaks, including both ends
        assert rows._crossings(low, high, int(b)) == int((~exact & (i0 < b) & (i1 >= b)).sum())


def test_images_are_decoded_one_at_a_time(make_take, out_dir, delivery, monkeypatch):
    take = make_take(synth.Spec(frames=40))
    decoded, written, lag = [0], [0], [0]
    real_take, real_write = video.Selection.take, video.Encoder.write

    def take_counting(self, count):
        for image in real_take(self, count):
            decoded[0] += 1
            lag[0] = max(lag[0], decoded[0] - written[0])
            yield image

    def write_counting(self, image):
        written[0] += 1
        return real_write(self, image)

    monkeypatch.setattr(video.Selection, "take", take_counting)
    monkeypatch.setattr(video.Encoder, "write", write_counting)
    assert converter.convert(take, out_dir, metadata=delivery).ok
    assert written[0] == decoded[0] == 40 * 2
    assert lag[0] == 1


def test_encoder_writes_a_contiguous_view_of_the_frame_bytes():
    sink = []
    encoder = video.Encoder.__new__(video.Encoder)
    encoder.height, encoder.width, encoder.frames = 4, 6, 0
    encoder._proc = SimpleNamespace(stdin=SimpleNamespace(write=sink.append))
    image = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    encoder.write(image)
    encoder.write(np.asfortranarray(image))
    assert all(isinstance(b, memoryview) for b in sink)
    assert [bytes(b) for b in sink] == [image.tobytes()] * 2


def test_timed_ticks_are_computed_once_per_take(make_take, out_dir, delivery, monkeypatch):
    take = make_take(synth.Spec(frames=30, drop_wrist_frame=(5, 6, 15)))
    delivery["alignment"] = {"missing_view": "omit"}
    delivery["overrides"] = {"fps": 30}
    calls = []
    real = video.timed_ticks
    monkeypatch.setattr(video, "timed_ticks", lambda times: (calls.append(1), real(times))[1])
    assert converter.convert(take, out_dir, metadata=delivery).ok
    assert len(calls) == 1  # two views share one computation
