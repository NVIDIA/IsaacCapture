# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path

import pytest
from batch_support import make_episode
from data_quality_toolkit.batch_processing.episodes import (
    Episode,
    ScanResult,
    is_episode,
    safe_name,
    scan,
    source_revision,
)
from data_quality_toolkit.sdk import discovery as episodes_module


def test_scan_finds_nested_episodes_sorted_and_prunes_chunk_directories(tmp_path):
    make_episode(tmp_path / "b" / "ep2")
    make_episode(tmp_path / "a" / "deep" / "ep1")
    progress = []
    result = scan(tmp_path, None, lambda folders, found: progress.append((folders, found)))
    assert [e.episode_id for e in result.episodes] == ["a/deep/ep1", "b/ep2"]
    assert result.complete
    # Visited: root, a, deep, ep1, b, ep2 -- never the source or chunk directories inside an episode.
    assert result.folders_visited == 6
    assert progress[-1][1] == 2


def test_scan_accepts_an_episode_root_given_directly(tmp_path):
    episode = make_episode(tmp_path / "only")
    result = scan(episode)
    assert [e.episode_id for e in result.episodes] == ["only"]


def test_scan_skips_pending_recording_and_the_work_directory(tmp_path):
    make_episode(tmp_path / "good")
    make_episode(tmp_path / "take.pending")
    make_episode(tmp_path / ".recording")
    make_episode(tmp_path / "work" / "inside")
    result = scan(tmp_path, tmp_path / "work")
    assert [e.episode_id for e in result.episodes] == ["good"]


def test_scan_reports_a_symlinked_duplicate_once(tmp_path):
    real = make_episode(tmp_path / "a_real")
    (tmp_path / "b_link").symlink_to(real, target_is_directory=True)
    result = scan(tmp_path)
    assert [e.episode_id for e in result.episodes] == ["a_real"]
    assert result.duplicates == [{"path": str(tmp_path / "b_link"), "same_as": "a_real"}]


def test_scan_flags_two_paths_claiming_one_recorder_identity(tmp_path):
    make_episode(tmp_path / "x", attrs={"recording_episode_id": "same"})
    make_episode(tmp_path / "y", attrs={"recording_episode_id": "same"})
    make_episode(tmp_path / "z", attrs={"recording_episode_id": 7})
    result = scan(tmp_path)
    assert result.conflicts == [
        {"identity": "same", "episodes": ["x", "y"], "paths": [str(tmp_path / "x"), str(tmp_path / "y")]}
    ]
    assert len(result.episodes) == 3


def test_scan_flags_duplicate_episode_ids_from_a_manifest(tmp_path):
    first = make_episode(tmp_path / "one")
    second = make_episode(tmp_path / "two")
    manifest = tmp_path / "list.json"
    manifest.write_text(json.dumps([{"source": str(first), "id": "dup"}, {"source": str(second), "id": "dup"}]))
    result = scan(manifest)
    assert result.conflicts == [{"episode_id": "dup", "paths": [str(first), str(second)]}]


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_scan_records_an_unreadable_subtree_and_carries_on(tmp_path):
    make_episode(tmp_path / "a_ok")
    locked = tmp_path / "b_locked"
    locked.mkdir()
    locked.chmod(0)
    try:
        result = scan(tmp_path)
    finally:
        locked.chmod(0o700)
    assert [e.episode_id for e in result.episodes] == ["a_ok"]
    assert [u["path"] for u in result.unreadable] == [str(locked)]
    assert not result.complete


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_scan_records_a_folder_that_can_be_entered_but_not_listed(tmp_path):
    unlistable = tmp_path / "unlistable"
    unlistable.mkdir()
    unlistable.chmod(0o100)
    try:
        result = scan(tmp_path)
    finally:
        unlistable.chmod(0o700)
    assert [u["path"] for u in result.unreadable] == [str(unlistable)]


def test_scan_searches_below_a_readable_group_that_is_not_an_episode(tmp_path):
    (tmp_path / "plain_group").mkdir()
    (tmp_path / "plain_group" / "zarr.json").write_text(json.dumps({"zarr_format": 3}))
    make_episode(tmp_path / "plain_group" / "ep")
    assert [e.episode_id for e in scan(tmp_path).episodes] == ["plain_group/ep"]


def test_scan_of_an_empty_tree_and_a_missing_path(tmp_path):
    assert scan(tmp_path).episodes == []
    missing = scan(tmp_path / "nope")
    assert missing.unreadable[0]["reason"] == "path does not exist"


def test_scan_manifest_list_form_with_ids_and_bad_entries(tmp_path):
    good = make_episode(tmp_path / "good")
    plain = make_episode(tmp_path / "plain")
    notep = tmp_path / "notep"
    notep.mkdir()
    manifest = tmp_path / "list.json"
    manifest.write_text(
        json.dumps([str(plain), {"source": str(good), "id": "named"}, {"source": str(notep)}, 5, {"id": "x"}])
    )
    result = scan(manifest)
    assert [e.episode_id for e in result.episodes] == ["named", "plain"]
    reasons = [u["reason"] for u in result.unreadable]
    assert "not a supported episode layout" in reasons
    assert sum(r.startswith("entry without a source path") for r in reasons) == 2


def test_scan_manifest_object_form_and_non_string_id(tmp_path):
    ep = make_episode(tmp_path / "ep")
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"episodes": [{"source": str(ep), "id": 3}]}))
    assert [e.episode_id for e in scan(manifest).episodes] == ["ep"]


@pytest.mark.parametrize("text, reason", [("{not json", "unreadable"), ('{"episodes": 3}', "no episode list")])
def test_scan_manifest_that_cannot_be_used(tmp_path, text, reason):
    manifest = tmp_path / "m.json"
    manifest.write_text(text)
    result = scan(manifest)
    assert result.episodes == []
    assert reason in result.unreadable[0]["reason"]


def test_scan_dataset_manifest_shard_that_is_not_a_list_is_unreadable_and_empty_list_is_valid(tmp_path):
    make_episode(tmp_path / "ep")
    manifest = tmp_path / "dataset.json"
    manifest.write_text(json.dumps({"shards": {"bad": "ep", "empty": [], "ok": ["ep"]}}))
    result = scan(manifest)
    assert [u["path"] for u in result.unreadable] == [f"{manifest}#shards/bad"]
    assert "bad" not in result.shards and result.shards["empty"] == []
    assert len(result.episodes) == 1


def test_scan_duplicate_manifest_entries_register_once(tmp_path):
    ep = make_episode(tmp_path / "ep")
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps([str(ep), str(ep)]))
    result = scan(manifest)
    assert len(result.episodes) == 1 and len(result.duplicates) == 1


def test_scan_records_an_episode_whose_revision_cannot_be_computed(tmp_path, monkeypatch):
    make_episode(tmp_path / "ep")

    def broken(path):
        raise OSError("gone")

    monkeypatch.setattr(episodes_module, "source_revision", broken)
    result = scan(tmp_path)
    assert result.episodes == [] and result.unreadable[0]["reason"] == "gone"


def test_is_episode_rejects_non_groups_and_groups_without_sources(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    assert not is_episode(plain)
    # An empty group has metadata but no source with capture_time.
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "zarr.json").write_text(json.dumps({"zarr_format": 3}))
    assert not is_episode(empty)
    # Legacy v2 marker is recognised too.
    legacy = tmp_path / "legacy"
    (legacy / "src" / "capture_time").mkdir(parents=True)
    (legacy / ".zgroup").write_text('{"zarr_format": 2}')
    assert is_episode(legacy)


def test_is_episode_tolerates_bad_metadata_and_unlistable_directories(tmp_path, monkeypatch):
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "zarr.json").write_text("{oops")
    assert not is_episode(bad)
    listy = tmp_path / "listy"
    listy.mkdir()
    (listy / "zarr.json").write_text("[1]")
    assert not is_episode(listy)
    good = make_episode(tmp_path / "good")
    real_iterdir = Path.iterdir

    def deny(self):
        if self == good:
            raise PermissionError("denied")
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", deny)
    assert not is_episode(good)


def test_source_revision_tracks_file_and_chunk_changes(tmp_path):
    ep = make_episode(tmp_path / "ep")
    before = source_revision(ep)
    assert source_revision(ep) == before
    chunk = ep / "hand" / "capture_time" / "c" / "0"
    original = chunk.read_bytes()
    chunk.write_bytes(b"rewritten chunk contents")
    edited = source_revision(ep)
    assert edited != before
    # Same size, later modification time: still a change.
    chunk.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    os.utime(chunk, ns=(0, chunk.stat().st_mtime_ns + 10_000_000_000))
    assert source_revision(ep) != edited
    (ep / "cam.mp4").write_bytes(b"x")
    assert source_revision(ep) not in (before, edited)


def test_source_revision_ignores_links_that_are_not_files(tmp_path):
    ep = make_episode(tmp_path / "ep")
    before = source_revision(ep)
    (ep / "dangling").symlink_to(tmp_path / "nowhere")
    (ep / "loop").symlink_to(ep, target_is_directory=True)
    assert source_revision(ep) == before


def test_episode_json_scan_result_and_safe_name(tmp_path):
    episode = Episode("a/b", tmp_path, "rev")
    assert episode.to_json() == {"episode_id": "a/b", "path": str(tmp_path), "revision": "rev", "reader": "native"}
    assert ScanResult().complete
    assert safe_name("a/b") != safe_name("a_b")
    assert safe_name("///").startswith("episode-")


def test_scan_skips_aligned_copies_and_dot_prefixed_staging_beside_a_raw_episode(tmp_path):
    attrs = {"recording_episode_id": "same"}
    make_episode(tmp_path / "group" / "episode_0", attrs=attrs)
    make_episode(tmp_path / "group_aligned" / "episode_0", attrs=attrs)
    make_episode(tmp_path / ".staging" / "episode_0", attrs=attrs)
    result = scan(tmp_path)
    assert [e.episode_id for e in result.episodes] == ["group/episode_0"]
    assert result.conflicts == [] and result.complete


def test_a_non_utf8_file_name_neither_aborts_the_scan_nor_breaks_safe_name(tmp_path):
    ep = make_episode(tmp_path / "ep")
    odd = os.fsdecode(bytes(ep) + b"/odd-\xff.bin")
    with open(os.fsencode(odd), "wb") as handle:
        handle.write(b"x")
    assert len(source_revision(ep)) == 16
    assert [e.episode_id for e in scan(tmp_path).episodes] == ["ep"]
    assert safe_name(os.fsdecode(b"odd-\xff")).startswith("odd-")


def test_unreadable_group_metadata_makes_the_scan_incomplete(tmp_path):
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "zarr.json").write_text("{oops")
    result = scan(tmp_path)
    assert result.episodes == [] and not result.complete
    assert [u["path"] for u in result.unreadable] == [str(broken)]
    assert result.unreadable[0]["reason"].startswith("zarr.json unreadable")


def test_a_relative_manifest_entry_resolves_against_the_manifest_directory(tmp_path, monkeypatch):
    make_episode(tmp_path / "lists" / "ep")
    (tmp_path / "lists" / "m.json").write_text(json.dumps(["ep"]))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    result = scan(tmp_path / "lists" / "m.json")
    assert [e.path for e in result.episodes] == [tmp_path / "lists" / "ep"]
    assert result.complete
