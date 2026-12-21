# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""``discover_shards``: direct shards, nested deliveries, version directories and staging directories."""

from __future__ import annotations

from pathlib import Path

import pytest
from data_quality_toolkit.human1m import reader
from data_quality_toolkit.human1m.reader import discover


def stub(path: Path) -> Path:
    """A directory that discovery takes for a shard (it checks only for ``meta/info.json``)."""
    (path / "meta").mkdir(parents=True)
    (path / "meta" / "info.json").write_text("{}")
    return path


def found(*args, **kwargs):
    return list(reader.discover_shards(*args, **kwargs))


def test_a_shard_given_directly_is_its_own_delivery(tmp_path):
    shard = stub(tmp_path / "shard")
    assert found(shard) == [shard]
    assert found(str(shard)) == [shard]


def test_a_real_shard_is_found_and_opens(rich):
    (path,) = found(rich.path)
    with reader.open_shard(path) as shard:
        assert shard.frame_count == 18
    (parent_hit,) = found(Path(rich.path).parent)
    assert parent_hit == Path(rich.path)


def test_a_nested_delivery_lists_shards_sorted(tmp_path):
    for name in ("vendor-b/shard-2", "vendor-b/shard-1", "vendor-a/shard-9", "vendor-c"):
        stub(tmp_path / name)
    assert found(tmp_path) == [
        tmp_path / "vendor-a" / "shard-9",
        tmp_path / "vendor-b" / "shard-1",
        tmp_path / "vendor-b" / "shard-2",
        tmp_path / "vendor-c",
    ]


def test_discovery_does_not_descend_into_a_shard(tmp_path):
    outer = stub(tmp_path / "outer")
    stub(outer / "inner")
    assert found(tmp_path) == [outer]


def test_files_and_unrelated_directories_are_ignored(tmp_path):
    stub(tmp_path / "shard")
    (tmp_path / "notes.txt").write_text("x")
    (tmp_path / "empty").mkdir()
    (tmp_path / "meta-only" / "meta").mkdir(parents=True)
    assert found(tmp_path) == [tmp_path / "shard"]


def test_search_depth_is_bounded(tmp_path):
    levels = discover.MAX_DEPTH
    near = stub(tmp_path.joinpath(*[f"d{i}" for i in range(levels)]))
    stub(tmp_path.joinpath(*[f"e{i}" for i in range(levels + 1)]))
    assert found(tmp_path) == [near]


def test_partial_staging_directories_are_skipped(tmp_path):
    good = stub(tmp_path / "shard-a")
    stub(tmp_path / "shard-b.partial")
    stub(tmp_path / "group.partial" / "shard-c")
    assert found(tmp_path) == [good]


def test_a_version_directory_selects_that_version(tmp_path):
    v1 = stub(tmp_path / "v1" / "vendor" / "shard")
    v2 = stub(tmp_path / "v2" / "vendor" / "shard")
    assert found(tmp_path, version="v1") == [v1]
    assert found(tmp_path, version="v2") == [v2]
    assert found(tmp_path) == [v1, v2]


def test_a_version_that_is_a_shard_itself(tmp_path):
    shard = stub(tmp_path / "v3")
    assert found(tmp_path, version="v3") == [shard]


def test_latest_complete_picks_the_last_complete_version(tmp_path):
    stub(tmp_path / "v1" / "shard")
    v2 = stub(tmp_path / "v2" / "shard")
    stub(tmp_path / "v3.partial" / "shard")
    (tmp_path / "v4").mkdir()  # no shard yet
    (tmp_path / "v5" / "scratch").mkdir(parents=True)
    assert found(tmp_path, version="latest_complete") == [v2]


def test_latest_complete_ignores_partial_shards_inside_a_version(tmp_path):
    v1 = stub(tmp_path / "v1" / "shard")
    stub(tmp_path / "v2" / "shard.partial")
    assert found(tmp_path, version="latest_complete") == [v1]


def test_latest_complete_lists_every_shard_of_that_version(tmp_path):
    stub(tmp_path / "v1" / "old")
    a, b = stub(tmp_path / "v2" / "a"), stub(tmp_path / "v2" / "b")
    assert found(tmp_path, version="latest_complete") == [a, b]


def test_a_missing_version_is_an_error_naming_it(tmp_path):
    stub(tmp_path / "v1" / "shard")
    with pytest.raises(reader.ReaderError, match="v9") as caught:
        reader.discover_shards(tmp_path, version="v9")  # raised at the call, not on iteration
    assert str(tmp_path) in str(caught.value)


def test_a_version_that_is_a_file_is_an_error(tmp_path):
    (tmp_path / "v1").write_text("x")
    with pytest.raises(reader.ReaderError, match="v1"):
        reader.discover_shards(tmp_path, version="v1")  # raised at the call, not on iteration


def test_latest_complete_without_a_complete_version_is_an_error(tmp_path):
    stub(tmp_path / "v1.partial" / "shard")
    (tmp_path / "v2").mkdir()
    with pytest.raises(reader.ReaderError, match="no complete version") as caught:
        reader.discover_shards(tmp_path, version="latest_complete")  # raised at the call, not on iteration
    assert str(tmp_path) in str(caught.value)


@pytest.mark.parametrize("kind", ["missing", "file"])
def test_a_delivery_path_that_is_not_a_directory_is_an_error(tmp_path, kind):
    target = tmp_path / "nothing"
    if kind == "file":
        target.write_text("x")
    with pytest.raises(reader.ReaderError, match="not a directory") as caught:
        reader.discover_shards(target)  # raised at the call, not on iteration
    assert str(target) in str(caught.value)


def test_an_empty_delivery_has_no_shards(tmp_path):
    assert found(tmp_path) == []
    assert found(tmp_path / ".") == []


def test_latest_complete_uses_natural_version_order(tmp_path):
    stub(tmp_path / "v2" / "shard")
    v10 = stub(tmp_path / "v10" / "shard")
    stub(tmp_path / "v9" / "shard")
    assert found(tmp_path, version="latest_complete") == [v10]


def test_discovery_returns_without_searching_until_iterated(tmp_path):
    stub(tmp_path / "shard")
    assert iter(reader.discover_shards(tmp_path)) is not None


def skip_unless_enforced(directory):
    """Skip where chmod(0) leaves ``directory`` listable (root or a DAC override)."""
    try:
        next(iter(directory.iterdir()), None)
    except OSError:
        return
    pytest.skip("directory permissions are not enforced here")


def test_an_unlistable_subtree_is_reported_and_the_other_shards_are_still_found(tmp_path):
    good = stub(tmp_path / "a" / "good")
    blocked = tmp_path / "b" / "blocked"
    blocked.mkdir(parents=True)
    (tmp_path / "b").chmod(0o000)
    try:
        skip_unless_enforced(tmp_path / "b")
        with pytest.raises(OSError):
            found(tmp_path)  # the default is unchanged: the failure propagates
        problems = []
        shards = found(tmp_path, on_error=lambda path, exc: problems.append(path))
        assert shards == [good]
        assert problems == [tmp_path / "b"]
    finally:
        (tmp_path / "b").chmod(0o755)


def test_latest_complete_probes_candidate_versions_silently(tmp_path):
    stub(tmp_path / "v1" / "shard")
    old_blocked = tmp_path / "v1" / "blocked"
    old_blocked.mkdir()
    v2 = stub(tmp_path / "v2" / "shard")
    old_blocked.chmod(0o000)
    try:
        skip_unless_enforced(old_blocked)
        problems = []
        shards = found(tmp_path, version="latest_complete", on_error=lambda path, exc: problems.append(path))
        assert shards == [v2]
        assert problems == []
    finally:
        old_blocked.chmod(0o755)


def test_an_unlistable_directory_in_the_selected_version_is_reported_once(tmp_path):
    stub(tmp_path / "v1" / "shard")
    v2 = stub(tmp_path / "v2" / "shard")
    blocked = tmp_path / "v2" / "blocked"
    blocked.mkdir()
    blocked.chmod(0o000)
    try:
        skip_unless_enforced(blocked)
        problems = []
        shards = found(tmp_path, version="latest_complete", on_error=lambda path, exc: problems.append(path))
        assert shards == [v2]
        assert problems == [blocked]
    finally:
        blocked.chmod(0o755)


def test_a_partial_delivery_path_is_refused(tmp_path):
    staging = stub(tmp_path / "delivery.partial")
    with pytest.raises(reader.ReaderError, match="partial") as caught:
        reader.discover_shards(staging)
    assert str(staging) in str(caught.value)


def test_a_partial_version_is_refused(tmp_path):
    stub(tmp_path / "v3.partial" / "shard")
    with pytest.raises(reader.ReaderError, match="v3.partial") as caught:
        reader.discover_shards(tmp_path, version="v3.partial")
    assert str(tmp_path) in str(caught.value)


def test_a_shard_given_directly_is_still_discovered_beside_a_partial_one(tmp_path):
    shard = stub(tmp_path / "shard")
    stub(tmp_path / "other.partial")
    assert found(shard) == [shard]
    assert found(tmp_path) == [shard]
