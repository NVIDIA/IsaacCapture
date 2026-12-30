# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sessions, archives of sessions and takes: what ``discover`` returns for each kind of input."""

import json

import pytest
import synth
import zarr

import egocap_to_human1m as converter


def _ids(report):
    return [t.episode_id for t in report.takes]


def test_session_root_group_is_written_by_the_fixture(take):
    attrs = json.loads((take.parent / "zarr.json").read_text())["attributes"]
    assert attrs["num_episodes"] == 1 and attrs["recording_route_id"]


def test_a_session_directory_yields_its_takes_not_itself(make_take, delivery):
    make_take(synth.Spec(episode_id="a"), session="s", episode="episode_0")
    make_take(synth.Spec(episode_id="b"), session="s", episode="episode_1")
    report = converter.inspect(make_take.archive / "s", metadata=delivery)
    assert _ids(report) == ["a", "b"]
    assert all(t.source.endswith(("episode_0", "episode_1")) for t in report.takes)


def test_takes_are_ordered_by_episode_number_not_by_name(make_take, delivery):
    for n in (10, 2, 1):
        make_take(synth.Spec(episode_id=f"e{n}"), session="s", episode=f"episode_{n}")
    assert _ids(converter.inspect(make_take.archive / "s", metadata=delivery)) == ["e1", "e2", "e10"]


def test_session_without_root_attributes_is_told_by_its_episode_children(make_take, delivery):
    make_take(synth.Spec(episode_id="a", session_root=False), session="bare")
    report = converter.inspect(make_take.archive / "bare", metadata=delivery)
    assert _ids(report) == ["a"]


def test_an_explicit_episode_converts_only_that_take(make_take, out_dir, delivery):
    make_take(synth.Spec(episode_id="a"), session="s", episode="episode_0")
    second = make_take(synth.Spec(episode_id="b"), session="s", episode="episode_1")
    report = converter.convert(second, out_dir, metadata=delivery)
    assert report.ok
    assert synth.read_episodes(out_dir / "shard-0000").column("episode_id").to_pylist() == ["b"]


def test_an_archive_of_sessions_yields_every_take(make_take, out_dir, delivery):
    make_take(synth.Spec(episode_id="a"), session="day1/s1")
    make_take(synth.Spec(episode_id="b"), session="day1/s2")
    make_take(synth.Spec(episode_id="c"), session="day2/s3", episode="episode_3")
    report = converter.convert(make_take.archive, out_dir, metadata=delivery)
    assert report.ok
    assert sorted(synth.read_episodes(out_dir / "shard-0000").column("episode_id").to_pylist()) == ["a", "b", "c"]


def test_a_list_of_takes_from_different_sessions(make_take, delivery):
    a = make_take(synth.Spec(episode_id="a"), session="s1")
    b = make_take(synth.Spec(episode_id="b"), session="s2")
    assert _ids(converter.inspect([b, a], metadata=delivery)) == ["b", "a"]


def _empty_session(root, name="empty"):
    path = root / name
    path.mkdir(parents=True)
    group = zarr.open_group(str(path), mode="w", zarr_format=3)
    group.attrs.update({"num_episodes": 0, "episode_lengths": [], "recording_route_id": "r"})
    return path


def test_an_empty_session_is_a_source_empty_finding_not_a_take(make_take, delivery):
    session = _empty_session(make_take.archive)
    report = converter.inspect(session, metadata=delivery)
    assert report.takes == []
    assert "source.empty" in synth.blocking_codes(report) and not report.ok


def test_converting_an_empty_session_writes_nothing(make_take, out_dir, delivery):
    session = _empty_session(make_take.archive)
    report = converter.convert(session, out_dir, metadata=delivery)
    assert not report.ok and "source.empty" in synth.blocking_codes(report)
    assert not out_dir.exists() and synth.leftovers(out_dir.parent) == []


def test_a_session_holding_only_pending_or_quarantined_takes_is_empty(make_take, delivery):
    pending = make_take(synth.Spec(episode_id="p"), session="s", episode="episode_0")
    pending.rename(pending.with_name("episode_0.pending"))
    make_take(synth.Spec(episode_id="q"), session="s/_quarantine/x", episode="episode_1")
    report = converter.inspect(make_take.archive / "s", metadata=delivery)
    assert "source.empty" in synth.blocking_codes(report)
    assert report.takes == []


@pytest.mark.parametrize("name", ["my_take", "take-7", "2026-01-02_run", "episode"])
def test_a_take_may_have_any_name_when_named_explicitly(make_take, out_dir, delivery, name):
    take = make_take(synth.Spec(episode_id="odd"), session="s", episode=name)
    assert take.name == name
    assert _ids(converter.inspect(take, metadata=delivery)) == ["odd"]
    assert _ids(converter.inspect([take], metadata=delivery)) == ["odd"]
    assert converter.convert(take, out_dir, metadata=delivery).ok


def test_a_directory_that_is_not_a_session_or_take_is_not_one(make_take, delivery, tmp_path):
    (tmp_path / "plain").mkdir()
    assert "source.empty" in synth.blocking_codes(converter.inspect(tmp_path / "plain", metadata=delivery))


def test_a_session_path_in_a_list_is_rejected(make_take, delivery):
    make_take(synth.Spec(episode_id="a"), session="s")
    with pytest.raises(FileNotFoundError):
        converter.inspect([make_take.archive / "s"], metadata=delivery)
