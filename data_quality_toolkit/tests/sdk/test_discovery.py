# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Discovery: deliveries, versions and single shards; packed episodes; conflicts; unreadable shards."""

from __future__ import annotations

import json

import pytest
from data_quality_toolkit import sdk
from data_quality_toolkit.human1m import reader
from data_quality_toolkit.sdk import discovery
from data_quality_toolkit.sdk.discovery import ScanResult, safe_name, scan
from sdk_support import Ep, write_delivery, write_shard


def ids(result):
    return [e.episode_id for e in result.episodes]


def test_a_delivery_lists_shards_in_path_order_and_episodes_in_stored_order(tmp_path):
    write_delivery(
        tmp_path, {"vendor-b/s2": [Ep("b2"), Ep("b1")], "vendor-a/s1": [Ep("a1")], "vendor-b/s1": [Ep("c1")]}
    )
    progress = []
    result = scan(tmp_path, None, lambda shards, found: progress.append((shards, found)))
    assert ids(result) == ["a1", "c1", "b2", "b1"] and result.complete
    assert result.shards == {"vendor-a/s1": ["a1"], "vendor-b/s1": ["c1"], "vendor-b/s2": ["b2", "b1"]}
    assert [e.shard_id for e in result.episodes] == ["vendor-a/s1", "vendor-b/s1", "vendor-b/s2", "vendor-b/s2"]
    assert result.folders_visited == 3 and progress[-1] == (3, 4)


def test_a_single_shard_given_directly_uses_its_directory_name_as_shard_id(tmp_path):
    shard = write_shard(tmp_path / "only", [Ep("x"), Ep("y")])
    result = scan(shard)
    assert ids(result) == ["x", "y"] and result.shards == {"only": ["x", "y"]}


def test_several_episodes_in_one_shard_path_stay_distinct(tmp_path):
    shard = write_shard(tmp_path / "s", [Ep("e1", 4), Ep("e2", 5), Ep("e3", 6)])
    refs = scan(shard).episodes
    assert {r.path for r in refs} == {shard.resolve()} and len({r.revision for r in refs}) == 3
    assert [r.locator.frame_count for r in refs] == [4, 5, 6]
    assert [(r.locator.dataset_from, r.locator.dataset_to) for r in refs] == [(0, 4), (4, 9), (9, 15)]


def test_versions_select_a_version_directory_or_the_latest_complete_one(tmp_path):
    write_delivery(tmp_path / "v1", {"s": [Ep("old")]})
    write_delivery(tmp_path / "v2", {"s": [Ep("new-a")], "t": [Ep("new-b")]})
    (tmp_path / "v3.partial").mkdir()
    assert ids(scan(tmp_path, version="v1")) == ["old"]
    assert ids(scan(tmp_path, version="v2")) == ["new-a", "new-b"]
    latest = scan(tmp_path, version="latest_complete")
    assert ids(latest) == ["new-a", "new-b"]


def test_a_missing_version_is_reported_unreadable_not_raised(tmp_path):
    write_delivery(tmp_path / "v1", {"s": [Ep("e")]})
    result = scan(tmp_path, version="v9")
    assert result.episodes == [] and not result.complete and "v9" in result.unreadable[0]["reason"]


def test_an_episode_id_claimed_by_two_shards_is_reported_as_a_conflict(tmp_path):
    write_delivery(tmp_path, {"a": [Ep("same"), Ep("only-a")], "b": [Ep("same")]})
    result = scan(tmp_path)
    assert result.conflicts == [{"episode_id": "same", "paths": [str(tmp_path / "a"), str(tmp_path / "b")]}]
    assert len(result.episodes) == 3


def test_an_unreadable_shard_is_recorded_and_the_scan_carries_on(tmp_path):
    write_delivery(tmp_path, {"a-good": [Ep("g")], "c-good": [Ep("h")], "b-bad": [Ep("x")]})
    (tmp_path / "b-bad" / "meta" / "info.json").write_text("{not json")
    result = scan(tmp_path)
    assert ids(result) == ["g", "h"] and not result.complete
    assert [u["path"] for u in result.unreadable] == [str(tmp_path / "b-bad")]
    assert "b-bad" not in result.shards


def test_a_traversal_error_is_reported_unreadable_not_raised(tmp_path, monkeypatch):
    write_delivery(tmp_path, {"a": [Ep("ok")], "b": [Ep("blocked")]})
    real = reader.open_shard

    def deny(path):
        if str(path).endswith("b"):
            raise PermissionError("denied")
        return real(path)

    monkeypatch.setattr(reader, "open_shard", deny)
    result = scan(tmp_path)
    assert ids(result) == ["ok"] and result.unreadable[0]["reason"] == "denied"

    def fail(*args, **kwargs):
        raise OSError("listing failed")

    monkeypatch.setattr(reader, "discover_shards", fail)
    listing = scan(tmp_path)
    assert listing.episodes == [] and listing.unreadable == [{"path": str(tmp_path), "reason": "listing failed"}]


def test_a_shard_directory_the_listing_cannot_enter_is_reported_unreadable(tmp_path):
    import os

    if os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    write_delivery(tmp_path, {"a": [Ep("ok")], "b": [Ep("locked")]})
    (tmp_path / "b" / "meta").chmod(0)
    try:
        result = scan(tmp_path)
    finally:
        (tmp_path / "b" / "meta").chmod(0o700)
    assert not result.complete and "Permission denied" in result.unreadable[0]["reason"]
    assert ids(result) == ["ok"]


def test_an_unreadable_older_version_does_not_mark_the_selected_delivery_incomplete(tmp_path):
    import os

    if os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    write_delivery(tmp_path / "v1", {"s": [Ep("old")]})
    write_delivery(tmp_path / "v2", {"s": [Ep("new")]})
    locked = tmp_path / "v1" / "s" / "meta"
    locked.chmod(0)
    try:
        result = scan(tmp_path, version="latest_complete")
    finally:
        locked.chmod(0o700)
    assert ids(result) == ["new"] and result.complete and result.unreadable == []


def test_an_unreadable_directory_in_the_selected_version_is_reported_once(tmp_path):
    import os

    if os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    write_delivery(tmp_path / "v1", {"s": [Ep("old")]})
    write_delivery(tmp_path / "v2", {"a": [Ep("ok")], "b": [Ep("locked")]})
    locked = tmp_path / "v2" / "b" / "meta"
    locked.chmod(0)
    try:
        result = scan(tmp_path, version="latest_complete")
    finally:
        locked.chmod(0o700)
    assert ids(result) == ["ok"] and not result.complete
    assert len(result.unreadable) == 1 and "Permission denied" in result.unreadable[0]["reason"]


def test_the_work_directory_is_skipped_wherever_it_appears(tmp_path):
    write_delivery(tmp_path, {"good": [Ep("g")], "work/copy": [Ep("inside")]})
    result = scan(tmp_path, tmp_path / "work")
    assert ids(result) == ["g"] and result.folders_visited == 1


def test_an_unlistable_directory_inside_the_work_directory_does_not_make_the_scan_incomplete(tmp_path):
    import os

    write_delivery(tmp_path, {"good": [Ep("g")]})
    private = tmp_path / "work" / "private"
    private.mkdir(parents=True)
    private.chmod(0)
    try:
        if os.access(private, os.R_OK):
            pytest.skip("directory permissions are not enforced here")
        result = scan(tmp_path, tmp_path / "work")
    finally:
        private.chmod(0o700)
    assert ids(result) == ["g"] and result.complete


def test_a_symlink_to_a_sibling_shard_is_not_a_second_copy(tmp_path):
    write_delivery(tmp_path, {"a": [Ep("one")], "b": [Ep("two")]})
    (tmp_path / "link").symlink_to(tmp_path / "a", target_is_directory=True)
    result = scan(tmp_path)
    assert ids(result) == ["one", "two"] and result.conflicts == []


def test_an_empty_tree_and_a_missing_path_have_no_episodes_and_say_why(tmp_path):
    assert scan(tmp_path).unreadable[0]["reason"] == "no Human-1M shard found"
    missing = scan(tmp_path / "nope")
    assert missing.episodes == [] and "not a directory" in missing.unreadable[0]["reason"]


def test_scan_result_and_safe_name():
    assert ScanResult().complete and discovery.Episode is sdk.open_dataset.__globals__["EpisodeRef"]
    assert safe_name("a/b") != safe_name("a_b") and safe_name("///").startswith("episode-")


# ---- native recordings are refused with conversion guidance -------------------------------------------------


def native_recording(path):
    path.mkdir()
    (path / "zarr.json").write_text(json.dumps({"zarr_format": 3, "node_type": "group"}))
    (path / "hand").mkdir()
    return path


def test_a_native_recording_path_is_a_clear_conversion_error_from_open_dataset(tmp_path):
    with pytest.raises(sdk.ValidationError, match="egocap-to-human1m"):
        sdk.open_dataset(native_recording(tmp_path / "native"))


def test_open_dataset_names_the_path_and_reason_when_nothing_is_found(tmp_path):
    with pytest.raises(sdk.ValidationError, match="no Human-1M episodes found") as caught:
        sdk.open_dataset(tmp_path / "missing")
    assert str(tmp_path / "missing") in str(caught.value)


def test_open_dataset_refuses_conflicting_episode_ids_naming_both_shards(tmp_path):
    write_delivery(tmp_path, {"a": [Ep("dup")], "b": [Ep("dup")]})
    with pytest.raises(sdk.ValidationError, match="ambiguous episode ids: dup") as caught:
        sdk.open_dataset(tmp_path)
    assert "a" in str(caught.value) and str(tmp_path / "b") in str(caught.value)


def test_open_dataset_with_a_version_and_one_bad_shard_still_opens_the_readable_ones(tmp_path):
    write_delivery(tmp_path / "v1", {"a": [Ep("g")], "b": [Ep("x")]})
    (tmp_path / "v1" / "b" / "meta" / "info.json").write_text("[")
    dataset = sdk.open_dataset(tmp_path, version="v1")
    assert [r.episode_id for r in dataset.episodes] == ["g"] and len(dataset.unreadable) == 1
