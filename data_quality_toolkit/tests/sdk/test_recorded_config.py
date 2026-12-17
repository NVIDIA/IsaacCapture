# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Camera discovery from a recorded configuration sidecar, and its effect on revisions."""

from __future__ import annotations

import os
import re

from data_quality_toolkit import sdk
from sdk_support import CAM, CAM_L, clean_times, criterion, entry, evaluate, make_episode, write_config

RATE = "minimum_camera_rate"
IN_DIR = r"recorded_config:config\.yaml@[0-9a-f]{12}"
BESIDE = r"recorded_config:\.\./config\.yaml@[0-9a-f]{12}"


def streams(*cameras, hz=60.0):
    """Clean timestamps at ``hz`` for each camera."""
    return {c: clean_times(hz) for c in cameras}


def run_rate(tmp_path, cams, prof=None, config=None, beside=None):
    """The camera-rate result of an episode at ``tmp_path/ep`` with an optional sidecar in or beside it."""
    ep = make_episode(tmp_path / "ep", cams)
    if config is not None:
        write_config(ep / "config.yaml", **config)
    if beside is not None:
        write_config(tmp_path / "config.yaml", **beside)
    dataset = sdk.open_dataset(ep, prof)

    return evaluate(dataset, RATE, dataset.episodes[0])


# ---- discovery -------------------------------------------------------------------------------------------


def test_sidecar_in_episode_directory_supplies_cameras_and_rates(tmp_path):
    """A config.yaml inside the episode names the cameras and their rates when the profile names none."""
    r = run_rate(tmp_path, streams(CAM, CAM_L, "pose"), config={"cameras": {CAM: 60.0, CAM_L: 30.0}})
    assert r["status"] == "completed"
    assert [c["stream"] for c in r["evidence"]["cameras"]] == [CAM, CAM_L]
    assert entry(r, "cameras", CAM)["configured_hz"] == 60.0
    assert entry(r, "cameras", CAM_L)["configured_hz"] == 30.0


def test_sidecar_in_parent_directory_is_used(tmp_path):
    """A config.yaml beside the episode directory is found when the episode has none of its own."""
    r = run_rate(tmp_path, streams(CAM), beside={"cameras": {CAM: 60.0}})
    assert r["status"] == "completed" and entry(r, "cameras", CAM)["configured_hz"] == 60.0


def test_sidecar_inside_the_episode_wins_over_the_parent(tmp_path):
    """When both exist, the sidecar inside the episode is the one read."""
    r = run_rate(tmp_path, streams(CAM), config={"cameras": {CAM: 60.0}}, beside={"cameras": {CAM: 30.0}})
    c = entry(r, "cameras", CAM)
    assert c["configured_hz"] == 60.0 and re.fullmatch(IN_DIR, c["camera_source"])


def test_provenance_strings_name_the_sidecar_location_and_digest(tmp_path):
    """Sources read recorded_config:<relpath>@<12 hex>; the parent-directory sidecar is ../config.yaml."""
    inside = run_rate(tmp_path / "a", streams(CAM), config={"cameras": {CAM: 60.0}})
    c = entry(inside, "cameras", CAM)
    assert re.fullmatch(IN_DIR, c["camera_source"]) and c["target_source"] == c["camera_source"]
    beside = run_rate(tmp_path / "b", streams(CAM), beside={"cameras": {CAM: 60.0}})
    c = entry(beside, "cameras", CAM)
    assert re.fullmatch(BESIDE, c["camera_source"]) and c["target_source"] == c["camera_source"]


def test_default_record_fps_applies_to_sources_without_their_own(tmp_path):
    """recording.record_fps is the rate of every video source that declares none."""
    r = run_rate(tmp_path, streams(CAM, CAM_L), config={"cameras": {CAM: None, CAM_L: None}, "default_fps": 60})
    assert [entry(r, "cameras", c)["configured_hz"] for c in (CAM, CAM_L)] == [60.0, 60.0]


def test_per_source_record_fps_overrides_the_default(tmp_path):
    """A source's own record_fps beats recording.record_fps."""
    r = run_rate(tmp_path, streams(CAM, CAM_L), config={"cameras": {CAM: 60.0, CAM_L: None}, "default_fps": 30})
    assert entry(r, "cameras", CAM)["configured_hz"] == 60.0
    assert entry(r, "cameras", CAM_L)["configured_hz"] == 30.0


def test_profile_camera_streams_take_precedence_over_the_sidecar_list(tmp_path):
    """With camera_streams in the profile, the sidecar's cameras are not measured; its rate still applies."""
    prof = sdk.Profile(profile_id="t/v1", camera_streams=(CAM,))
    r = run_rate(tmp_path, streams(CAM, CAM_L), prof, config={"cameras": {CAM: 60.0, CAM_L: 60.0}})
    assert [c["stream"] for c in r["evidence"]["cameras"]] == [CAM]
    c = entry(r, "cameras", CAM)
    assert c["camera_source"] == "profile:t/v1" and re.fullmatch(IN_DIR, c["target_source"])


def test_profile_expected_hz_overrides_the_sidecar_rate(tmp_path):
    """streams[name].expected_hz beats the sidecar's rate and is attributed to the profile."""
    prof = sdk.Profile(profile_id="t/v1", streams={CAM: sdk.StreamProfile(expected_hz=120.0)})
    r = run_rate(tmp_path, streams(CAM), prof, config={"cameras": {CAM: 60.0}})
    c = entry(r, "cameras", CAM)
    assert c["configured_hz"] == 120.0 and c["target_source"] == "profile:t/v1"
    assert re.fullmatch(IN_DIR, c["camera_source"]) and r["level"] == 0


def test_unparsable_sidecar_is_ignored(tmp_path):
    """A sidecar that is not valid YAML supplies nothing: no cameras, so the criterion is unavailable."""
    ep = make_episode(tmp_path / "ep", streams(CAM))
    (ep / "config.yaml").write_text("video_sources: [unclosed\n  - : :\n")
    dataset = sdk.open_dataset(ep)

    r = evaluate(dataset, RATE, dataset.episodes[0])
    assert r["status"] == "unavailable" and r["evidence"]["cameras"] == []


def test_sidecar_that_is_not_a_mapping_is_ignored(tmp_path):
    """A YAML list at the top level is ignored rather than raising."""
    ep = make_episode(tmp_path / "ep", streams(CAM))
    (ep / "config.yaml").write_text("- a\n- b\n")
    dataset = sdk.open_dataset(ep)

    assert evaluate(dataset, RATE, dataset.episodes[0])["status"] == "unavailable"


def test_sidecar_without_video_sources_is_ignored(tmp_path):
    """A sidecar that declares no video sources supplies no cameras."""
    ep = make_episode(tmp_path / "ep", streams(CAM))
    (ep / "config.yaml").write_text("recording:\n  record_fps: 60\n")
    dataset = sdk.open_dataset(ep)

    r = evaluate(dataset, RATE, dataset.episodes[0])
    assert r["status"] == "unavailable" and "no camera streams" in r["diagnostic"]["reason"]


def test_no_sidecar_and_no_profile_cameras_is_unavailable(tmp_path):
    """With neither a profile camera list nor a sidecar there is nothing to measure."""
    r = criterion(tmp_path, RATE, streams(CAM), sdk.Profile())
    assert r["status"] == "unavailable" and r["evidence"]["cameras"] == []


def test_sidecar_camera_missing_from_the_episode_is_listed_unassessed(tmp_path):
    """A source the sidecar declares but the episode did not record is reported, not dropped."""
    r = run_rate(tmp_path, streams(CAM), config={"cameras": {CAM: 60.0, CAM_L: 60.0}})
    absent = entry(r, "cameras", CAM_L)
    assert absent["assessed"] is False and "not present" in absent["reason"]


def test_sidecar_source_without_any_rate_is_unassessed(tmp_path):
    """A source with no record_fps and no default has no configured rate."""
    r = run_rate(tmp_path, streams(CAM, CAM_L), config={"cameras": {CAM: 60.0, CAM_L: None}})
    assert entry(r, "cameras", CAM_L)["reason"] == "no configured rate"
    assert r["status"] == "completed" and r["metrics"]["cameras_assessed"] == 1


# ---- invalidation ----------------------------------------------------------------------------------------


def _rewrite_same_size(path, old, new):
    """Replace ``old`` by ``new`` (same length) in the file and move its mtime forward."""
    before = path.stat()
    path.write_text(path.read_text().replace(old, new))
    assert path.stat().st_size == before.st_size
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 5_000_000_000))


def test_editing_the_sidecar_inside_the_episode_changes_revisions(tmp_path):
    """A same-size edit of the in-episode sidecar still changes the episode and dataset revisions."""
    ep = make_episode(tmp_path / "ep", streams(CAM))
    sidecar = write_config(ep / "config.yaml", {CAM: 60.0})
    before = sdk.open_dataset(ep)
    _rewrite_same_size(sidecar, "60.0", "30.0")
    after = sdk.open_dataset(ep)
    assert before.episodes[0].revision != after.episodes[0].revision
    assert before.revision != after.revision


def test_editing_the_sidecar_beside_the_episode_changes_revisions(tmp_path):
    """A same-size edit of the parent-directory sidecar changes the episode and dataset revisions."""
    ep = make_episode(tmp_path / "ep", streams(CAM))
    sidecar = write_config(tmp_path / "config.yaml", {CAM: 60.0})
    before = sdk.open_dataset(ep)
    _rewrite_same_size(sidecar, "60.0", "30.0")
    after = sdk.open_dataset(ep)
    assert before.episodes[0].revision != after.episodes[0].revision
    assert before.revision != after.revision


def test_untouched_sidecar_keeps_the_revision(tmp_path):
    """Without an edit, two scans agree."""
    ep = make_episode(tmp_path / "ep", streams(CAM))
    write_config(tmp_path / "config.yaml", {CAM: 60.0})
    assert sdk.open_dataset(ep).revision == sdk.open_dataset(ep).revision
