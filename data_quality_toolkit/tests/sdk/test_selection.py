# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Episode and shard selection, revisions, profiles and unreadable episodes."""

from __future__ import annotations

import asyncio
import json

import pytest
from data_quality_toolkit import sdk
from data_quality_toolkit.sdk.readers import READERS
from data_quality_toolkit.sdk.refs import EpisodeRef
from sdk_support import clean_times


def run(criterion, **kw):
    """Run a criterion coroutine to completion."""
    return asyncio.run(criterion.run(**kw))


def test_no_id_raises(root, episode_factory):
    """No identifier is a ValidationError."""
    episode_factory("a", {"cam": clean_times()})
    with pytest.raises(sdk.ValidationError):
        run(sdk.open_dataset(root).get_criterion("timestamp_integrity"))


def test_unknown_ids(root, episode_factory):
    """Unknown episode, criterion and gate ids raise ValidationError."""
    episode_factory("a", {"cam": clean_times()})
    ds = sdk.open_dataset(root)
    with pytest.raises(sdk.ValidationError):
        run(ds.get_criterion("timestamp_integrity"), episode_id="nope")
    with pytest.raises(sdk.ValidationError):
        ds.get_criterion("nope")
    with pytest.raises(sdk.ValidationError):
        ds.get_gate("nope")


def test_ambiguous_episode(root, episode_factory):
    """Two episodes with one id are ambiguous, not silently picked."""
    episode_factory("a", {"cam": clean_times()})
    ds = sdk.open_dataset(root)
    ds.episodes.append(EpisodeRef("a", ds.episodes[0].path, "other"))
    with pytest.raises(sdk.ValidationError, match="ambiguous"):
        ds.select("a")


def test_shard_without_shards(root, episode_factory):
    """shard_id on a plain tree is a ValidationError."""
    episode_factory("a", {"cam": clean_times()})
    with pytest.raises(sdk.ValidationError, match="no shards"):
        sdk.open_dataset(root).select(shard_id="s")


@pytest.fixture
def sharded(root, episode_factory, write_manifest):
    """Dataset with shard_00 = [ep_b, ep_a] (manifest order) and an empty shard."""
    for n in ("ep_a", "ep_b", "ep_c"):
        episode_factory(n, {"cam": clean_times()})
    write_manifest({"shard_00": ["ep_b", "ep_a"], "shard_empty": [], "shard_c": ["ep_c"]})
    return sdk.open_dataset(root)


def test_unknown_shard_and_wrong_shard(sharded):
    """An unknown shard, or an episode outside the named shard, raises."""
    with pytest.raises(sdk.ValidationError, match="unknown shard"):
        sharded.select(shard_id="zzz")
    with pytest.raises(sdk.ValidationError, match="not in shard"):
        sharded.select("ep_c", shard_id="shard_00")


def test_shard_run_order_and_revision(sharded):
    """A shard run returns episodes in manifest order, with the dataset revision."""
    out = run(sharded.get_criterion("timestamp_integrity"), shard_id="shard_00")
    assert [e["episode_id"] for e in out["episodes"]] == ["ep_b", "ep_a"]
    assert out["dataset_revision"] == sharded.revision and out["shard_id"] == "shard_00"
    assert all(e["result"]["status"] == "completed" for e in out["episodes"])


def test_empty_shard(sharded):
    """An empty shard returns an empty list."""
    out = run(sharded.get_criterion("timestamp_integrity"), shard_id="shard_empty")
    assert out["episodes"] == []


def test_dataset_revision_changes_with_content(root, episode_factory):
    """Rewriting an episode's data changes the dataset revision."""
    path = episode_factory("a", {"cam": clean_times()})
    before = sdk.open_dataset(root).revision
    for f in path.rglob("*"):
        if f.is_file() and f.name != "zarr.json":
            f.write_bytes(f.read_bytes()[:-1])
    assert sdk.open_dataset(root).revision != before


def test_profile_digest_changes_with_the_floor():
    """The digest follows the camera-rate floor, and the JSON form round-trips."""
    assert sdk.Profile().digest != sdk.Profile(minimum_rate_threshold=0.5).digest
    assert sdk.Profile.from_json(sdk.Profile().to_json()) == sdk.Profile()


def test_profile_rejects_unknown_fields():
    """Unknown profile or stream fields are ValidationErrors, not silently ignored."""
    with pytest.raises(sdk.ValidationError, match="unknown profile fields"):
        sdk.Profile.from_json({"bogus": 1})
    with pytest.raises(sdk.ValidationError):
        sdk.Profile.from_json({"streams": {"cam": {"bogus": 1}}})


@pytest.mark.parametrize("streams", [["cam"], "cam", 5])
def test_profile_rejects_non_dict_streams(streams):
    """A streams value that is not an object is a ValidationError."""
    with pytest.raises(sdk.ValidationError):
        sdk.Profile.from_json({"streams": streams})


@pytest.mark.parametrize("hz", [0, -1, -0.5, "fast", True])
def test_profile_rejects_non_positive_expected_hz(hz):
    """expected_hz must be a positive number."""
    with pytest.raises(sdk.ValidationError):
        sdk.Profile.from_json({"streams": {"cam": {"expected_hz": hz}}})


@pytest.mark.parametrize("floor", [0, -0.1, 1.5, "x", None])
def test_profile_rejects_floor_outside_unit_interval(floor):
    """minimum_rate_threshold must lie in (0, 1]; 1 itself is allowed."""
    with pytest.raises(sdk.ValidationError):
        sdk.Profile.from_json({"minimum_rate_threshold": floor})
    assert sdk.Profile.from_json({"minimum_rate_threshold": 1}).minimum_rate_threshold == 1


def test_profile_from_file_and_dict(root, episode_factory, tmp_path):
    """open_dataset accepts a profile as a dict or a JSON file path."""
    episode_factory("a", {"cam": clean_times()})
    spec = {"profile_id": "x/v1", "streams": {"cam": {"expected_hz": 60.0}}}
    f = tmp_path / "p.json"
    f.write_text(json.dumps(spec))
    assert sdk.open_dataset(root, spec).profile.profile_id == "x/v1"
    assert sdk.open_dataset(root, f).profile == sdk.open_dataset(root, spec).profile


def test_unreadable_episode_not_raised(root, episode_factory):
    """An episode corrupted before the scan yields a non-completed result, not an exception."""
    path = episode_factory("a", {"cam": clean_times()})
    for f in (path / "cam" / "capture_time").rglob("*"):
        if f.is_file():
            f.write_text("{broken")
    ds = sdk.open_dataset(root)
    r = run(ds.get_criterion("timestamp_integrity"), episode_id="a")
    assert r["status"] in ("unavailable", "error") and r["diagnostic"]["reason"]


def test_reader_not_available(root, episode_factory):
    """A reference naming an unknown reader is a ValidationError."""
    episode_factory("a", {"cam": clean_times()})
    ds = sdk.open_dataset(root)
    ds.episodes[0] = EpisodeRef("a", ds.episodes[0].path, ds.episodes[0].revision, reader="nope")
    assert "nope" not in READERS
    with pytest.raises(sdk.ValidationError, match="not available"):
        run(ds.get_criterion("timestamp_integrity"), episode_id="a")


def test_a_reference_whose_source_changed_is_rejected(root, episode_factory):
    """A dataset opened before an edit refuses to evaluate the edited episode; reopening works."""
    path = episode_factory("a", {"cam": clean_times()})
    ds = sdk.open_dataset(root)
    (path / "extra.bin").write_bytes(b"changed")
    with pytest.raises(sdk.ValidationError, match="changed since the dataset was opened"):
        run(ds.get_criterion("timestamp_integrity"), episode_id="a")
    assert run(sdk.open_dataset(root).get_criterion("timestamp_integrity"), episode_id="a")["status"]


def test_calibration_beside_an_episode_is_part_of_its_revision(tmp_path):
    """Editing a session calibration file changes the revision of every episode in that session."""
    from data_quality_toolkit.sdk.discovery import source_revision

    episode = tmp_path / "ep"
    episode.mkdir()
    (episode / "f").write_bytes(b"x")
    before = source_revision(episode)
    (tmp_path / "head_camera_extrinsics.json").write_text("{}")
    assert source_revision(episode) != before
