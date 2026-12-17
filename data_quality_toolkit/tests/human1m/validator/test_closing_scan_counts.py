# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Closing-audit scan cost over many short episodes, with the same counts and findings as per-owner masks."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pytest
from data_quality_toolkit.human1m.writer.validator import closing

EPISODES = 1000


def old_declared(owners, name, episode_of):
    out = np.zeros(owners.shape, dtype=bool)
    for owner in np.unique(owners):
        episode = episode_of(int(owner))
        if episode is not None and name in episode.unavailable:
            out[owners == owner] = True
    return out


class FakeFile:
    def __init__(self, owners, extra=None):
        self.table = pa.table(
            {"frame_index": np.arange(len(owners), dtype=np.int64), "episode_index": owners, **(extra or {})}
        )

    def iter_batches(self, batch_size):
        yield from self.table.to_batches(max_chunksize=batch_size)


def owners_many_short():
    return np.repeat(np.arange(EPISODES, dtype=np.int64), 3)


def damaged_owners():
    owners = owners_many_short()
    owners[5], owners[400], owners[401], owners[900] = (
        -3,
        EPISODES + 50,
        7,
        2,
    )  # negative, past the end, regressions
    return owners


@pytest.mark.parametrize("make", [owners_many_short, damaged_owners])
def test_counts_match_bincount_and_never_allocate_episode_sized_arrays_per_batch(make, monkeypatch):
    owners = make()
    inside = owners[(owners >= 0) & (owners < EPISODES)]
    expected = np.bincount(inside, minlength=EPISODES)
    sizes = []
    monkeypatch.setattr(np, "bincount", lambda *a, **k: sizes.append(k.get("minlength", 0)))
    counts = np.zeros(EPISODES, dtype=np.int64)
    shard = SimpleNamespace(validator=SimpleNamespace(numeric_reported=set()))
    closing._scan(shard, FakeFile(owners), "rel", "p", lambda i: None, counts)
    assert sizes == []  # no E-sized bincount per batch
    assert (counts == expected).all()


@pytest.mark.parametrize("make", [owners_many_short, damaged_owners])
def test_declared_matches_the_per_owner_mask_result(make):
    owners = make()
    flagged = {i: SimpleNamespace(unavailable={"left_hand_mask"}) for i in range(0, EPISODES, 3)}
    new_calls, old_calls = [], []
    got = closing._declarations(owners, lambda i: new_calls.append(i) or flagged.get(i))("left_hand_mask")
    want = old_declared(owners, "left_hand_mask", lambda i: old_calls.append(i) or flagged.get(i))
    assert (got == want).all()
    assert new_calls == old_calls  # one lookup per distinct owner, in the same order


def test_owner_runs_group_every_owner_once_in_ascending_order():
    owners = damaged_owners()
    known = (owners >= 0) & (owners < EPISODES)
    at = np.flatnonzero(known)
    got = list(closing._owner_runs(owners, at))
    want = [(int(o), np.flatnonzero(owners == o)) for o in np.unique(owners[known])]
    assert [o for o, _ in got] == [o for o, _ in want]
    assert all((a == b).all() for (_, a), (_, b) in zip(got, want, strict=True))
