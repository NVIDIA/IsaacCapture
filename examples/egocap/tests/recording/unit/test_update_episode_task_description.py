# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import json
import os
import stat
from pathlib import Path

import pytest
import yaml
import zarr

import egocap.data_processing.update_episode_task_description as relabel
from egocap.data_processing.update_episode_task_description import (
    MAX_EPISODE_SPAN,
    EpisodeRangeError,
    RelabelError,
    SessionConfigError,
    _parse_episode_arg,
    _update_session_config_yaml,
    plan_session_studio,
    remove_interrupted_writes,
    stored_studio_name,
    update_episode_task_description,
    update_session_studio,
)


def test_parse_episode_arg_single():
    assert list(_parse_episode_arg("5")) == [5]


def test_parse_episode_arg_range():
    assert list(_parse_episode_arg("2-7")) == [2, 3, 4, 5, 6, 7]


def test_parse_episode_arg_reversed_range_normalizes():
    assert list(_parse_episode_arg("7-2")) == [2, 3, 4, 5, 6, 7]


def test_parse_episode_arg_strips_whitespace():
    assert list(_parse_episode_arg(" 2 - 4 ")) == [2, 3, 4]


def test_parse_episode_arg_invalid_raises():
    with pytest.raises(EpisodeRangeError):
        _parse_episode_arg("not-a-range")
    with pytest.raises(EpisodeRangeError):
        _parse_episode_arg("")


def test_parse_episode_arg_refuses_a_range_no_session_could_hold_without_walking_it():
    assert _parse_episode_arg(f"5-{5 + MAX_EPISODE_SPAN - 1}") == range(5, 5 + MAX_EPISODE_SPAN)
    for spec in (f"5-{5 + MAX_EPISODE_SPAN}", "0-3000000000", "3000000000-0"):
        with pytest.raises(EpisodeRangeError, match=f"at most {MAX_EPISODE_SPAN} episodes"):
            _parse_episode_arg(spec)
    # More digits than Python converts at all is refused the same way, not as a different error.
    with pytest.raises(EpisodeRangeError, match="too long"):
        _parse_episode_arg("9" * 5000)


def test_update_session_config_yaml_missing_file_is_noop(tmp_path):
    _update_session_config_yaml(tmp_path, task_description="x", task_name="", studio="")
    assert not (tmp_path / "config.yaml").exists()


def test_update_session_config_yaml_updates_meta(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("meta:\n  operator_name: Alice\n", encoding="utf-8")
    _update_session_config_yaml(
        tmp_path, task_description="pour cereal", task_name="pour_cereal", studio="Kitchen"
    )
    data = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    assert data["meta"]["task_description"] == "pour cereal"
    assert data["meta"]["task_name"] == "pour_cereal"
    assert data["meta"]["studio"] == "Kitchen"
    assert data["meta"]["operator_name"] == "Alice"  # preserved


def test_update_session_config_yaml_no_meta_section_creates_one(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("recording:\n  record_fps: 60\n", encoding="utf-8")
    _update_session_config_yaml(tmp_path, task_description="x", task_name="", studio="")
    data = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    assert data["meta"]["task_description"] == "x"


@pytest.mark.parametrize(
    ("content", "refusal"),
    [
        # Rewriting any of these would replace whatever the file holds with the label alone.
        (b"- just\n- a\n- list\n", "config.yaml does not hold the session's settings"),
        (b"just text\n", "config.yaml does not hold the session's settings"),
        (b"meta: [a, list]\n", "config.yaml does not hold the session's settings"),
        (b"meta: [unbalanced\n", "config.yaml cannot be read"),
        (b"meta:\n  egocap_station_name: Caf\xe9\n", "config.yaml cannot be read"),
    ],
)
def test_a_config_that_is_not_the_sessions_settings_is_refused_and_left_as_it_is(tmp_path, content, refusal):
    cfg = tmp_path / "config.yaml"
    cfg.write_bytes(content)
    with pytest.raises(SessionConfigError) as refused:
        _update_session_config_yaml(tmp_path, task_description="x", task_name="", studio="Kitchen")
    assert str(refused.value) == refusal
    assert cfg.read_bytes() == content and sorted(path.name for path in tmp_path.iterdir()) == ["config.yaml"]


def test_an_empty_config_is_given_a_meta_of_its_own(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("", encoding="utf-8")
    assert _update_session_config_yaml(tmp_path, task_description="x", task_name="", studio="") is True
    assert yaml.safe_load(cfg.read_text(encoding="utf-8")) == {"meta": {"task_description": "x"}}


def test_a_config_that_cannot_be_read_is_a_failure_and_never_passed_over(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("meta: {}\n", encoding="utf-8")

    def boom(self):
        raise OSError("permission denied")

    monkeypatch.setattr(Path, "read_bytes", boom)
    with pytest.raises(SessionConfigError, match="^config.yaml cannot be read$"):
        _update_session_config_yaml(tmp_path, task_description="x", task_name="", studio="")


def _make_session(tmp_path: Path, n_episodes: int = 3) -> Path:
    store = zarr.open(str(tmp_path), mode="a")
    for i in range(n_episodes):
        g = store.create_group(f"episode_{i}")
        g.attrs["episode_length"] = 10
        g.attrs["episode_duration"] = 1.0
    return tmp_path


def test_update_episode_task_description_updates_requested_episodes(tmp_path):
    _make_session(tmp_path, 3)
    result = update_episode_task_description(
        tmp_path, "0-1", task_description="pour cereal", task_name="pour", studio="Kitchen"
    )
    assert result.updated_episodes == ["episode_0", "episode_1"]
    assert result.missing_episodes == []
    assert result.studio_stored == "Kitchen"
    assert result.aggregates_refreshed is True

    store = zarr.open(str(tmp_path), mode="r")
    assert store["episode_0"].attrs["task_description"] == "pour cereal"
    assert store["episode_0"].attrs["task_name"] == "pour"
    assert store["episode_0"].attrs["studio"] == "Kitchen"
    assert "task_description" not in store["episode_2"].attrs
    # Two of three takes were corrected, so the session's own task is left alone; the studio is the session's.
    assert "task_description" not in store.attrs and "task_name" not in store.attrs
    assert store.attrs["studio"] == "Kitchen"


def test_correcting_every_take_also_relabels_the_session(tmp_path):
    _make_session(tmp_path, 3)
    (tmp_path / "config.yaml").write_text("meta: {}\n", encoding="utf-8")
    result = update_episode_task_description(tmp_path, "0-5", task_description="pour cereal", task_name="pour")
    assert result.updated_episodes == ["episode_0", "episode_1", "episode_2"] and result.config_yaml_updated
    store = zarr.open(str(tmp_path), mode="r")
    assert (store.attrs["task_description"], store.attrs["task_name"]) == ("pour cereal", "pour")
    assert yaml.safe_load((tmp_path / "config.yaml").read_text())["meta"] == {
        "task_description": "pour cereal",
        "task_name": "pour",
    }


def test_correcting_some_takes_leaves_the_sessions_config_task_alone(tmp_path):
    _make_session(tmp_path, 2)
    (tmp_path / "config.yaml").write_text("meta:\n  task_description: before\n", encoding="utf-8")
    update_episode_task_description(tmp_path, "1", task_description="after", task_name="t", studio="Kitchen")
    assert yaml.safe_load((tmp_path / "config.yaml").read_text())["meta"] == {
        "task_description": "before",
        "studio": "Kitchen",
    }


def test_a_corrected_take_carries_the_new_task_under_both_of_its_names(tmp_path):
    _make_session(tmp_path, 2)
    store = zarr.open(str(tmp_path), mode="a")
    store["episode_0"].attrs["instruction_language"] = "pour water"
    update_episode_task_description(tmp_path, "0-1", task_description="wipe the table")
    store = zarr.open(str(tmp_path), mode="r")
    assert store["episode_0"].attrs["instruction_language"] == "wipe the table"
    # An episode that never carried the second name does not gain it.
    assert "instruction_language" not in store["episode_1"].attrs


def test_update_episode_task_description_missing_episode_recorded(tmp_path):
    _make_session(tmp_path, 1)
    result = update_episode_task_description(tmp_path, "0-2", task_description="x")
    assert result.updated_episodes == ["episode_0"]
    assert result.missing_episodes == ["episode_1", "episode_2"]


def test_update_episode_task_description_no_studio_no_task_name(tmp_path):
    _make_session(tmp_path, 1)
    result = update_episode_task_description(tmp_path, "0", task_description="x")
    assert result.studio_stored == ""
    store = zarr.open(str(tmp_path), mode="r")
    assert "task_name" not in store["episode_0"].attrs
    assert "studio" not in store["episode_0"].attrs


def test_update_episode_task_description_relocate_requires_studio(tmp_path):
    _make_session(tmp_path, 1)
    with pytest.raises(ValueError, match="non-empty studio"):
        update_episode_task_description(tmp_path, "0", task_description="x", relocate=True)


def test_update_episode_task_description_relocate_moves_session(tmp_path):
    eod_root = tmp_path / "EOD"
    session = eod_root / "_unmatched" / "2026-01-01-10-00-00"
    _make_session(session, 1)
    result = update_episode_task_description(session, "0", task_description="x", studio="Kitchen", relocate=True)
    assert result.zarr_root == eod_root / "Kitchen" / "2026-01-01-10-00-00"
    assert result.zarr_root.is_dir()


def test_update_episode_task_description_missing_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        update_episode_task_description(tmp_path / "missing", "0", task_description="x")


def test_update_episode_task_description_updates_config_yaml_sidecar(tmp_path):
    _make_session(tmp_path, 1)
    (tmp_path / "config.yaml").write_text("meta: {}\n", encoding="utf-8")
    result = update_episode_task_description(
        tmp_path, "0", task_description="pour cereal", task_name="pour", studio="Kitchen"
    )
    assert result.config_yaml_updated is True
    data = yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8"))
    assert data["meta"]["task_description"] == "pour cereal"


def test_a_partial_correction_relabels_only_the_named_take_of_the_aligned_copy(tmp_path):
    session = tmp_path / "session"
    _make_session(session, 2)
    aligned = _make_aligned_copy(session)
    update_episode_task_description(session, "0", task_description="pour cereal")
    store = zarr.open(str(aligned), mode="r")
    assert store["episode_0"].attrs["task_description"] == "pour cereal"
    assert "task_description" not in store.attrs and "studio" not in store.attrs
    assert yaml.safe_load((aligned / "config.yaml").read_text(encoding="utf-8"))["meta"] == {}


def test_a_partial_correction_that_names_a_studio_gives_the_copy_the_studio_and_not_the_task(tmp_path):
    session = tmp_path / "session"
    _make_session(session, 2)
    aligned = _make_aligned_copy(session)
    update_episode_task_description(session, "0", task_description="pour cereal", studio="Kitchen")
    store = zarr.open(str(aligned), mode="r")
    # The studio is the whole session's; the task is the one take's, so the copy's own task stays unsaid.
    assert store.attrs["studio"] == "Kitchen" and "task_description" not in store.attrs
    take = store["episode_0"].attrs
    assert (take["task_description"], take["studio"]) == ("pour cereal", "Kitchen")


def _make_aligned_copy(session: Path) -> Path:
    aligned = session.with_name(f"{session.name}_aligned")
    store = zarr.open(str(aligned), mode="a")
    store.attrs["index_source"] = "head"
    store.create_group("episode_0").attrs["episode_length"] = 5
    (aligned / "config.yaml").write_text("meta: {}\n", encoding="utf-8")
    return aligned


def test_update_episode_task_description_updates_the_aligned_copy_beside_the_session(tmp_path):
    session = tmp_path / "session"
    _make_session(session, 2)
    aligned = _make_aligned_copy(session)
    update_episode_task_description(
        session, "0-1", task_description="pour cereal", task_name="pour", studio="Kitchen"
    )
    store = zarr.open(str(aligned), mode="r")
    for attrs in (store.attrs, store["episode_0"].attrs):
        assert attrs["task_description"] == "pour cereal"
        assert attrs["task_name"] == "pour" and attrs["studio"] == "Kitchen"
    assert "episode_1" not in store and store.attrs["index_source"] == "head"
    meta = yaml.safe_load((aligned / "config.yaml").read_text(encoding="utf-8"))["meta"]
    assert meta["task_description"] == "pour cereal"


def test_update_episode_task_description_leaves_the_aligned_name_and_studio_when_not_given(tmp_path):
    session = tmp_path / "session"
    _make_session(session, 1)
    aligned = _make_aligned_copy(session)
    update_episode_task_description(session, "0", task_description="x")
    attrs = zarr.open(str(aligned), mode="r").attrs
    assert attrs["task_description"] == "x" and "task_name" not in attrs and "studio" not in attrs


def test_update_episode_task_description_bad_range_with_relocate_raises_without_moving(tmp_path):
    # Regression: episodes must be parsed before relocating, so a malformed
    # range raises and leaves the session at its original location rather
    # than relocated with no episode updates applied.
    eod_root = tmp_path / "EOD"
    session = eod_root / "_unmatched" / "2026-01-01-10-00-00"
    _make_session(session, 1)
    with pytest.raises(EpisodeRangeError):
        update_episode_task_description(
            session, "not-a-range", task_description="x", studio="Kitchen", relocate=True
        )
    assert session.is_dir()
    assert not (eod_root / "Kitchen").exists()


def test_update_episode_task_description_aggregates_refresh_failure_recorded(tmp_path, monkeypatch, caplog):
    _make_session(tmp_path, 1)
    import egocap.data_processing.update_episode_task_description as mod

    def boom(*a, **k):
        raise RuntimeError("zarr aggregate refresh failed")

    monkeypatch.setattr(mod, "refresh_session_egocap_zarr_aggregates", boom)
    with caplog.at_level("WARNING", logger=mod.logger.name):
        result = update_episode_task_description(tmp_path, "0", task_description="x")
    assert result.aggregates_refreshed is False
    # The labels were written all the same; the failure is in the log, not only in a flag nobody returns.
    assert [r.getMessage() for r in caplog.records] == [
        "The session's totals were not refreshed after a task correction: zarr aggregate refresh failed"
    ]


def test_update_episode_task_description_relocating_a_managed_session_raises_and_changes_nothing(tmp_path):
    session = tmp_path / "EOD" / "_unmatched" / "2026-01-01-10-00-00"
    _make_session(session, 1)
    (session / ".recording").mkdir()
    (session / ".recording" / "episode_0.json").write_text("{}", encoding="utf-8")
    (session / "config.yaml").write_text("meta: {}\n", encoding="utf-8")
    _make_aligned_copy(session)
    before = {str(f.relative_to(tmp_path)): f.read_bytes() for f in sorted(tmp_path.rglob("*")) if f.is_file()}
    with pytest.raises(OSError, match="fixed by its episode manifests"):
        update_episode_task_description(session, "0", task_description="x", studio="Kitchen", relocate=True)
    after = {str(f.relative_to(tmp_path)): f.read_bytes() for f in sorted(tmp_path.rglob("*")) if f.is_file()}
    assert after == before and not (tmp_path / "EOD" / "Kitchen").exists()


def test_a_failed_config_write_leaves_the_file_as_it_was_and_no_temporary_file(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("meta:\n  task_description: before\n", encoding="utf-8")

    def refuse(*_args, **_kwargs):
        raise yaml.YAMLError("cannot represent")

    monkeypatch.setattr(yaml, "safe_dump", refuse)
    # A file that is there and was not rewritten is a failure, never "not updated" on a success.
    with pytest.raises(yaml.YAMLError, match="cannot represent"):
        _update_session_config_yaml(tmp_path, task_description="after", task_name="", studio="")
    assert cfg.read_text(encoding="utf-8") == "meta:\n  task_description: before\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["config.yaml"]


def test_a_config_write_that_fails_on_the_disk_raises_and_leaves_the_file_and_no_temporary_file(
    tmp_path, monkeypatch
):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("meta:\n  task_description: before\n", encoding="utf-8")

    def full(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "replace", full)
    with pytest.raises(OSError, match="No space left"):
        _update_session_config_yaml(tmp_path, task_description="after", task_name="", studio="")
    assert cfg.read_text(encoding="utf-8") == "meta:\n  task_description: before\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["config.yaml"]


def test_the_config_is_replaced_whole_and_non_ascii_text_reads_back_as_it_was_given(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("meta: {}\n", encoding="utf-8")
    assert _update_session_config_yaml(tmp_path, task_description="Café table", task_name="", studio="") is True
    # Escaped in the file, as the recorder escapes it, and the same text once read.
    assert cfg.read_bytes().isascii()
    assert yaml.safe_load(cfg.read_bytes())["meta"]["task_description"] == "Café table"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["config.yaml"]


def _make_rootless_session(tmp_path: Path, n_episodes: int = 2) -> Path:
    """A session as the recording service leaves it: each episode a group of its own, none at the root."""
    session = tmp_path / "session"
    for i in range(n_episodes):
        zarr.open_group(str(session / f"episode_{i}"), mode="w").attrs["episode_length"] = 10
    return session


def test_a_session_without_a_root_group_is_corrected_without_gaining_one(tmp_path):
    session = _make_rootless_session(tmp_path)
    (session / "config.yaml").write_text("meta:\n  task_description: before\n")
    result = update_episode_task_description(session, "0-2", task_description="pour cereal", studio="Kitchen")
    assert (result.updated_episodes, result.missing_episodes) == (["episode_0", "episode_1"], ["episode_2"])
    assert result.aggregates_refreshed is False and result.config_yaml_updated is True
    assert zarr.open_group(str(session / "episode_1"), mode="r").attrs["task_description"] == "pour cereal"
    assert zarr.open_group(str(session / "episode_1"), mode="r").attrs["studio"] == "Kitchen"
    assert not (session / "zarr.json").exists()


def test_a_correction_that_reaches_no_episode_writes_nothing(tmp_path):
    _make_session(tmp_path, 1)
    (tmp_path / "config.yaml").write_text("meta:\n  task_description: before\n")
    before = (tmp_path / "zarr.json").read_bytes()
    result = update_episode_task_description(tmp_path, "4", task_description="x", studio="Kitchen")
    assert (result.updated_episodes, result.missing_episodes) == ([], ["episode_4"])
    assert result.config_yaml_updated is False and result.aggregates_refreshed is False
    assert (tmp_path / "zarr.json").read_bytes() == before
    assert yaml.safe_load((tmp_path / "config.yaml").read_text())["meta"]["task_description"] == "before"


def test_a_linked_episode_is_not_followed_and_a_plain_directory_is_not_made_an_aligned_copy(tmp_path):
    session = _make_rootless_session(tmp_path, 1)
    outside = tmp_path / "elsewhere"
    zarr.open_group(str(outside), mode="w").attrs["task_description"] = "untouched"
    (session / "episode_1").symlink_to(outside, target_is_directory=True)
    aligned = tmp_path / "session_aligned"
    aligned.mkdir()
    result = update_episode_task_description(session, "0-1", task_description="x")
    assert (result.updated_episodes, result.missing_episodes) == (["episode_0"], ["episode_1"])
    assert zarr.open_group(str(outside), mode="r").attrs["task_description"] == "untouched"
    assert list(aligned.iterdir()) == []


# --- a studio correction in place --------------------------------------------------------------------------------


def _tree(root: Path) -> dict[str, bytes]:
    """Every file under ``root`` with its bytes, by path relative to it."""
    return {str(path.relative_to(root)): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def _recorded_session(root: Path, name: str = "session_a", takes: int = 2, aligned: bool = True) -> Path:
    """A session as the recording service leaves it, with a pending take, recorded data and manifests, and
    the time-aligned copy beside it."""
    session = root / name
    for index in range(takes):
        group = zarr.open_group(str(session / f"episode_{index}"), mode="w")
        group.attrs.update({"task_description": "pour water", "episode_length": 10})
        group.create_array("pose", shape=(4,), dtype="f4")[:] = index
        (session / f"episode_{index}" / "head.mp4").write_bytes(b"video bytes")
    zarr.open_group(str(session / f"episode_{takes}.pending"), mode="w").attrs["task_description"] = "pour water"
    (session / ".recording").mkdir()
    (session / ".recording" / "episode_0.json").write_text('{"studio": "Kitchen", "task": "pour water"}')
    (session / "config.yaml").write_text("meta:\n  egocap_station_name: Bench A\n  task_description: pour water\n")
    if aligned:
        copy = zarr.open_group(str(root / f"{name}_aligned"), mode="w")
        copy.attrs["studio"] = "Kitchen"
        copy.create_group("episode_0").attrs["studio"] = "Kitchen"
        (root / f"{name}_aligned" / "config.yaml").write_text("meta:\n  studio: Kitchen\n")
    return session


def test_a_studio_name_is_stored_as_one_plain_segment(monkeypatch):
    assert stored_studio_name("  Living room / annex ") == "Living_room_annex"
    assert stored_studio_name("   ") == ""
    # A studio the task library knows is stored in the library's own spelling.
    monkeypatch.setattr("egocap.data_processing.update_episode_task_description.TASK_LIBRARY", {"Dining_Room": []})
    assert stored_studio_name("dining room") == "Dining_Room"


def test_a_studio_correction_relabels_the_whole_session_where_it_lies_and_touches_nothing_else(tmp_path):
    session = _recorded_session(tmp_path)
    before = _tree(tmp_path)
    result = update_session_studio(session, " Living room ")
    assert (result.zarr_root, result.studio_stored) == (session.resolve(), "Living_room")
    assert (result.updated_episodes, result.config_yaml_updated) == (["episode_0", "episode_1"], True)
    after = _tree(tmp_path)
    # No file appeared, vanished or moved, and only label files differ: the two episodes' own metadata, the
    # session's config, and the same three kinds of file in the aligned copy.
    assert sorted(after) == sorted(before)
    assert sorted(name for name in after if after[name] != before[name]) == [
        "session_a/config.yaml",
        "session_a/episode_0/zarr.json",
        "session_a/episode_1/zarr.json",
        "session_a_aligned/config.yaml",
        "session_a_aligned/episode_0/zarr.json",
        "session_a_aligned/zarr.json",
    ]
    for index in (0, 1):
        attrs = zarr.open_group(str(session / f"episode_{index}"), mode="r").attrs
        assert (attrs["studio"], attrs["task_description"]) == ("Living_room", "pour water")
    meta = yaml.safe_load((session / "config.yaml").read_text())["meta"]
    assert meta == {"egocap_station_name": "Bench A", "task_description": "pour water", "studio": "Living_room"}
    aligned = zarr.open_group(str(tmp_path / "session_a_aligned"), mode="r")
    assert (aligned.attrs["studio"], aligned["episode_0"].attrs["studio"]) == ("Living_room", "Living_room")
    assert yaml.safe_load((tmp_path / "session_a_aligned" / "config.yaml").read_text())["meta"]["studio"] == (
        "Living_room"
    )
    # The session gained no root group, the pending take and the manifest keep what they were recorded with.
    assert not (session / "zarr.json").exists()
    assert "studio" not in zarr.open_group(str(session / "episode_2.pending"), mode="r").attrs
    assert '"studio": "Kitchen"' in (session / ".recording" / "episode_0.json").read_text()
    # Said again, it changes nothing.
    update_session_studio(session, "Living room")
    assert _tree(tmp_path) == after


def test_a_studio_correction_of_a_group_with_a_root_relabels_the_root_too(tmp_path):
    group_dir = tmp_path / "Kitchen" / "2026-01-02-09-00-00"
    store = zarr.open_group(str(group_dir), mode="w")
    store.attrs.update({"studio": "Kitchen", "task_description": "pour water", "recording_route_id": "s|g"})
    for index in (0, 1):
        store.create_group(f"episode_{index}").attrs["studio"] = "Kitchen"
    store.create_group("notes")
    result = update_session_studio(group_dir, "Pantry")
    assert (result.updated_episodes, result.config_yaml_updated) == (["episode_0", "episode_1"], False)
    relabelled = zarr.open_group(str(group_dir), mode="r")
    assert relabelled.attrs["studio"] == "Pantry" and relabelled.attrs["task_description"] == "pour water"
    assert relabelled.attrs["recording_route_id"] == "s|g"
    assert [relabelled[f"episode_{index}"].attrs["studio"] for index in (0, 1)] == ["Pantry", "Pantry"]
    # What is not an episode is not labelled, and the group stays where it was recorded.
    assert "studio" not in relabelled["notes"].attrs
    assert group_dir.is_dir() and not (tmp_path / "Pantry").exists()
    assert not (tmp_path / "Kitchen" / "2026-01-02-09-00-00_aligned").exists()


def test_a_studio_correction_leaves_a_session_with_no_recorded_take_exactly_as_it_was(tmp_path):
    session = _recorded_session(tmp_path, takes=0, aligned=False)
    before = _tree(tmp_path)
    result = update_session_studio(session, "Pantry")
    assert (result.updated_episodes, result.config_yaml_updated) == ([], False)
    assert _tree(tmp_path) == before


def test_a_studio_correction_labels_only_the_takes_the_aligned_copy_holds(tmp_path):
    session = _recorded_session(tmp_path)
    update_session_studio(session, "Pantry")
    aligned = zarr.open_group(str(tmp_path / "session_a_aligned"), mode="r")
    # Take 1 was never aligned: the copy is not given an episode it does not have.
    assert sorted(aligned.group_keys()) == ["episode_0"]


@pytest.mark.parametrize("studio", ["", "   "])
def test_a_studio_correction_without_a_studio_is_refused_before_anything_is_read(tmp_path, studio):
    with pytest.raises(ValueError, match="non-empty studio"):
        update_session_studio(tmp_path / "missing", studio)


def test_a_studio_correction_of_a_missing_session_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        update_session_studio(tmp_path / "missing", "Pantry")


def _labels(root: Path, name: str = "session_a") -> dict[str, object]:
    """The studio each label file under ``root`` carries, by file, with "-" for a file that carries none."""
    said: dict[str, object] = {}
    for path in sorted(root.rglob("zarr.json")):
        if ".pending" not in str(path) and "/pose/" not in str(path):
            said[str(path.relative_to(root))] = (
                json.loads(path.read_bytes()).get("attributes", {}).get("studio", "-")
            )
    for path in sorted(root.rglob("config.yaml")):
        said[str(path.relative_to(root))] = (yaml.safe_load(path.read_bytes()).get("meta") or {}).get(
            "studio", "-"
        )
    return said


def _three_takes(root: Path) -> Path:
    return _recorded_session(root, takes=3)


def test_one_episode_whose_folder_is_read_only_refuses_the_relabel_before_anything_is_written(tmp_path):
    session = _three_takes(tmp_path)
    before = _tree(tmp_path)
    os.chmod(session / "episode_1", 0o555)
    try:
        if os.access(session / "episode_1", os.W_OK):
            pytest.skip("this account writes into a folder whatever its mode")
        for _again in range(2):
            with pytest.raises(RelabelError) as refused:
                update_session_studio(session, "Pantry")
            # It names the take, not a directory, and says what became of the session: nothing.
            assert str(refused.value) == (
                "episode_1 cannot be rewritten (its folder is read-only), so nothing was changed"
            )
            assert refused.value.left_changed == ()
            assert _tree(tmp_path) == before
    finally:
        os.chmod(session / "episode_1", 0o755)
    # Once the folder can be written the same correction goes through, whole.
    assert update_session_studio(session, "Pantry").updated_episodes == ["episode_0", "episode_1", "episode_2"]
    assert set(_labels(tmp_path).values()) == {"Pantry"}


@pytest.mark.parametrize(
    ("damage", "refusal"),
    [
        (lambda path: path.write_text('{"attributes": {"recording_epi'), "episode_1 cannot be read"),
        (lambda path: path.unlink(), "episode_1 is not a recorded take's metadata"),
        (lambda path: path.write_text(""), "episode_1 cannot be read"),
        (
            lambda path: path.write_text(json.dumps({"zarr_format": 3, "node_type": "array"})),
            "episode_1 is not a recorded take's metadata",
        ),
        (lambda path: path.write_text("[1, 2]"), "episode_1 is not a recorded take's metadata"),
        (
            lambda path: path.write_text(json.dumps({"node_type": "group", "attributes": [1]})),
            "episode_1 is not a recorded take's metadata",
        ),
    ],
    ids=["truncated", "missing", "empty", "an array", "a list", "attributes that are no mapping"],
)
def test_one_episode_whose_metadata_cannot_be_rewritten_refuses_the_relabel_with_nothing_changed(
    tmp_path, damage, refusal
):
    session = _three_takes(tmp_path)
    damage(session / "episode_1" / "zarr.json")
    before = _tree(tmp_path)
    with pytest.raises(RelabelError, match=f"^{refusal}, so nothing was changed$"):
        update_session_studio(session, "Pantry")
    # The takes before it carry what they carried: the session is not left with two studios.
    assert _tree(tmp_path) == before


@pytest.mark.parametrize(
    ("holder", "content", "refusal"),
    [
        ("session_a", b"meta: [unclosed\n", "config.yaml cannot be read"),
        ("session_a", b"- numeric_sources\n", "config.yaml does not hold the session's settings"),
        (
            "session_a_aligned",
            b"meta:\n  station: Caf\xe9\n",
            "the time-aligned copy's config.yaml cannot be read",
        ),
    ],
)
def test_a_config_that_will_not_be_rewritten_refuses_the_relabel_with_nothing_changed(
    tmp_path, holder, content, refusal
):
    session = _three_takes(tmp_path)
    (tmp_path / holder / "config.yaml").write_bytes(content)
    before = _tree(tmp_path)
    with pytest.raises(RelabelError, match=f"^{refusal}, so nothing was changed$"):
        update_session_studio(session, "Pantry")
    assert _tree(tmp_path) == before


def test_the_session_and_the_copy_are_checked_for_a_read_only_folder_and_an_unreadable_config(
    tmp_path, monkeypatch
):
    session = _three_takes(tmp_path)
    before = _tree(tmp_path)
    monkeypatch.setattr(relabel, "_unwritable", lambda directory: directory.name == "session_a")
    with pytest.raises(RelabelError, match=r"^config.yaml cannot be rewritten \(its folder is read-only\)"):
        update_session_studio(session, "Pantry")
    monkeypatch.undo()
    real = Path.read_bytes

    def unreadable(self):
        # Read once to be parsed, and gone when its bytes are taken to be put back later.
        if self.name == "config.yaml" and unreadable.reads.setdefault(self, 0) == 1:
            raise OSError("vanished")
        if self.name == "config.yaml":
            unreadable.reads[self] += 1
        return real(self)

    unreadable.reads = {}
    monkeypatch.setattr(Path, "read_bytes", unreadable)
    with pytest.raises(RelabelError, match="^config.yaml cannot be read, so nothing was changed$"):
        update_session_studio(session, "Pantry")
    monkeypatch.undo()
    assert _tree(tmp_path) == before


#: The files a relabel of the three-take session rewrites, in the order it writes them: the session's episodes,
#: its config, then the copy's episode, own label and config.
WRITTEN = [
    "session_a/episode_0/zarr.json",
    "session_a/episode_1/zarr.json",
    "session_a/episode_2/zarr.json",
    "session_a/config.yaml",
    "session_a_aligned/episode_0/zarr.json",
    "session_a_aligned/zarr.json",
    "session_a_aligned/config.yaml",
]


@pytest.mark.parametrize("failing", range(len(WRITTEN)))
def test_a_write_that_fails_part_way_puts_back_every_label_already_written(tmp_path, monkeypatch, failing):
    session = _three_takes(tmp_path)
    before = _tree(tmp_path)
    writes: list[str] = []
    real = relabel._replace_file

    def fails_once(path: Path, content: bytes) -> None:
        writes.append(str(path.relative_to(tmp_path)))
        if len(writes) == failing + 1:
            raise OSError(28, "No space left on device")
        real(path, content)

    monkeypatch.setattr(relabel, "_replace_file", fails_once)
    with pytest.raises(RelabelError) as failed:
        update_session_studio(session, "Pantry")
    assert str(failed.value) == (
        "the labels could not all be written; those already written were put back, so nothing was changed"
    )
    assert failed.value.left_changed == ()
    # Every file is what it was, byte for byte: the answer was a failure, and the session has one studio.
    assert _tree(tmp_path) == before
    # Written in one order up to the file that failed, then put back from the last written to the first.
    assert writes == [*WRITTEN[: failing + 1], *reversed(WRITTEN[:failing])]
    monkeypatch.undo()
    # The fault gone, the same correction ends as an uninterrupted one does.
    update_session_studio(session, "Pantry")
    assert set(_labels(tmp_path).values()) == {"Pantry"}


def test_a_label_that_cannot_be_put_back_is_named_in_the_failure_and_the_rest_is_put_back(tmp_path, monkeypatch):
    session = _three_takes(tmp_path)
    before = _labels(tmp_path)
    real = relabel._replace_file
    seen: list[Path] = []

    def disk(path: Path, content: bytes) -> None:
        seen.append(path)
        # The third take cannot be written, and after that neither can the first: it is not put back.
        if path == session / "episode_2" / "zarr.json" or (
            path == session / "episode_0" / "zarr.json" and len(seen) > 3
        ):
            raise OSError(5, "Input/output error")
        real(path, content)

    monkeypatch.setattr(relabel, "_replace_file", disk)
    with pytest.raises(RelabelError) as failed:
        update_session_studio(session, "Pantry")
    assert str(failed.value) == (
        "the labels could not all be written, and episode_0 could not be put back: it says Pantry now, and "
        "the rest what they said before"
    )
    assert failed.value.left_changed == ("episode_0",)
    assert _labels(tmp_path) == {**before, "session_a/episode_0/zarr.json": "Pantry"}


def test_two_labels_that_cannot_be_put_back_are_both_named(tmp_path, monkeypatch):
    session = _three_takes(tmp_path)
    real = relabel._replace_file
    wrote: list[Path] = []

    def disk(path: Path, content: bytes) -> None:
        wrote.append(path)
        # Three takes are written, the session's config cannot be, and then nothing can.
        if len(wrote) > 3:
            raise OSError(5, "Input/output error")
        real(path, content)

    monkeypatch.setattr(relabel, "_replace_file", disk)
    with pytest.raises(RelabelError) as failed:
        update_session_studio(session, "Pantry")
    assert failed.value.left_changed == ("episode_2", "episode_1", "episode_0")
    assert "episode_2, episode_1, episode_0 could not be put back: they say Pantry now" in str(failed.value)


def test_a_plan_is_checked_without_writing_and_writes_when_applied(tmp_path):
    session = _three_takes(tmp_path)
    before = _tree(tmp_path)
    plan = plan_session_studio(session, " pantry north ")
    assert (plan.studio_stored, plan.episodes) == ("pantry_north", ["episode_0", "episode_1", "episode_2"])
    assert _tree(tmp_path) == before
    result = plan.apply()
    assert (result.studio_stored, result.config_yaml_updated) == ("pantry_north", True)
    assert set(_labels(tmp_path).values()) == {"pantry_north"}
    # A session with no recorded take gives a plan that changes nothing.
    empty = tmp_path / "session_b"
    (empty / "episode_0.pending").mkdir(parents=True)
    (empty / "config.yaml").write_text("meta: {}\n")
    nothing = plan_session_studio(empty, "Pantry")
    assert (nothing.episodes, nothing.apply().updated_episodes) == ([], [])
    assert (empty / "config.yaml").read_text() == "meta: {}\n"


def test_a_rewritten_file_keeps_the_permissions_of_the_file_it_replaces(tmp_path):
    session = _three_takes(tmp_path)
    modes = {
        # As the recorder leaves a routed group's stamp, as somebody made a take read-only, and a config
        # opened to a second account.
        session / "episode_0" / "zarr.json": 0o600,
        session / "episode_1" / "zarr.json": 0o440,
        session / "config.yaml": 0o664,
        tmp_path / "session_a_aligned" / "zarr.json": 0o640,
    }
    for path, mode in modes.items():
        os.chmod(path, mode)
    previous = os.umask(0o022)
    try:
        update_session_studio(session, "Pantry")
        # The task correction writes group metadata through the Zarr library, and keeps them the same.
        update_episode_task_description(session, "0-2", task_description="wipe the table")
    finally:
        os.umask(previous)
    assert {path: stat.S_IMODE(path.stat().st_mode) for path in modes} == modes
    assert set(_labels(tmp_path).values()) == {"Pantry"}


def test_each_rewritten_file_and_its_folder_are_synced_as_the_recorder_syncs_them(tmp_path, monkeypatch):
    session = _three_takes(tmp_path)
    synced: list[str] = []
    real = os.fsync

    def recorded(fd: int) -> None:
        synced.append("folder" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
        real(fd)

    monkeypatch.setattr(os, "fsync", recorded)
    update_session_studio(session, "Pantry")
    # Each file is synced before it takes its name, and its folder after.
    assert synced == ["file", "folder"] * len(WRITTEN)
    synced.clear()
    update_episode_task_description(session, "0", task_description="wipe the table")
    # The task correction writes the take's metadata through Zarr and syncs it and its folder afterwards, then
    # config.yaml as above, and the same two in the copy.
    assert synced == ["file", "folder"] * 4


def test_stray_files_of_an_interrupted_correction_are_removed_and_nothing_else_is(tmp_path):
    session = _three_takes(tmp_path)
    kept = _tree(tmp_path)
    strays = [
        session / "episode_0" / "zarr.3c9fa0c9aabb.partial",
        session / "episode_1" / ".zarr.json.s2sswa6m.tmp",
        session / ".config.yaml.s2sswa6m.tmp",
        session / "episode_2" / "..zattrs.abcd1234.tmp",
        tmp_path / "session_a_aligned" / ".config.yaml.x1.tmp",
        tmp_path / "session_a_aligned" / "episode_0" / "zarr.0123.partial",
    ]
    for stray in strays:
        stray.write_text("half a file")
        # Left long ago: a staging file made within the last minute may still be a writer's.
        os.utime(stray, (0, 0))
    # Named like a stray and not one: a folder, a link, a file somewhere a correction never writes, and a file
    # whose name only resembles the pattern.
    (session / "zarr.folder.partial").mkdir()
    (session / "episode_0" / ".config.yaml.link.tmp").symlink_to(session / "config.yaml")
    (session / "episode_3.pending" / "zarr.aa.partial").write_text("a take being written")
    (session / ".recording" / ".config.yaml.kept.tmp").write_text("the recorder's own")
    (session / "episode_0" / "pose" / "zarr.bb.partial").write_text("inside an array")
    (session / "episode_0" / "notes.partial").write_text("an operator's file")
    untouched = _tree(tmp_path)
    removed = remove_interrupted_writes(session)
    assert sorted(removed) == sorted(str(stray.relative_to(tmp_path)) for stray in strays)
    left = _tree(tmp_path)
    assert left == {name: data for name, data in untouched.items() if name not in removed}
    assert all(left[name] == data for name, data in kept.items())
    assert (session / "zarr.folder.partial").is_dir() and (
        session / "episode_0" / ".config.yaml.link.tmp"
    ).is_symlink()
    # Nothing left to remove; a session with no aligned copy, and one whose copy is a link, are handled alike.
    assert remove_interrupted_writes(session) == []
    alone = _recorded_session(tmp_path, "session_b", aligned=False)
    (tmp_path / "session_b_aligned").symlink_to(tmp_path / "session_a_aligned")
    (tmp_path / "session_a_aligned" / ".config.yaml.y2.tmp").write_text("not session_b's")
    os.utime(tmp_path / "session_a_aligned" / ".config.yaml.y2.tmp", (0, 0))
    assert remove_interrupted_writes(alone) == []
    assert (tmp_path / "session_a_aligned" / ".config.yaml.y2.tmp").exists()


def _older_layout(root: Path) -> Path:
    """A session in Zarr's format 2, one of whose takes has no attribute file, as a group with no attribute
    of its own has none."""
    session = root / "session_v2"
    group = zarr.open_group(str(session), mode="w", zarr_format=2)
    group.attrs["studio"] = "Kitchen"
    group.create_group("episode_0").attrs["task_description"] = "pour water"
    group.create_group("episode_1")
    (session / "episode_1" / ".zattrs").unlink(missing_ok=True)
    return session


def test_a_session_in_the_older_zarr_layout_is_relabelled_in_its_own_attribute_files(tmp_path):
    session = _older_layout(tmp_path)
    result = update_session_studio(session, "Pantry")
    assert result.updated_episodes == ["episode_0", "episode_1"] and result.config_yaml_updated is False
    again = zarr.open_group(str(session), mode="r")
    assert [again.attrs["studio"], again["episode_0"].attrs["studio"], again["episode_1"].attrs["studio"]] == [
        "Pantry"
    ] * 3
    assert again["episode_0"].attrs["task_description"] == "pour water"
    # A directory that is no group in either layout is not given attributes of one.
    (session / "episode_0" / ".zgroup").unlink()
    with pytest.raises(
        RelabelError, match="^episode_0 is not a recorded take's metadata, so nothing was changed$"
    ):
        update_session_studio(session, "Kitchen")


def test_a_failed_relabel_of_the_older_layout_removes_the_attribute_file_it_created(tmp_path, monkeypatch):
    session = _older_layout(tmp_path)
    before = _tree(tmp_path)
    assert "session_v2/episode_1/.zattrs" not in before
    real = relabel._replace_file

    def the_sessions_own_fails(path: Path, content: bytes) -> None:
        if path.parent == session:
            raise OSError(28, "No space left on device")
        real(path, content)

    monkeypatch.setattr(relabel, "_replace_file", the_sessions_own_fails)
    with pytest.raises(RelabelError, match="so nothing was changed$"):
        update_session_studio(session, "Pantry")
    assert _tree(tmp_path) == before
    monkeypatch.undo()
    # The task correction writes through Zarr, and keeps the permissions of a file only where there was one.
    update_episode_task_description(session, "1", task_description="wipe the table")
    assert zarr.open_group(str(session), mode="r")["episode_1"].attrs["task_description"] == "wipe the table"


def test_a_studio_typed_with_a_combining_accent_is_the_studio_typed_precomposed():
    assert stored_studio_name("Cafe\u0301") == stored_studio_name("Caf\u00e9") == "Caf\u00e9"


def test_a_task_correction_refuses_a_config_it_will_not_rewrite_before_it_writes_anything(tmp_path):
    session = _three_takes(tmp_path)
    (tmp_path / "session_a_aligned" / "config.yaml").write_text("- a list\n")
    before = _tree(tmp_path)
    # The file is named as the copy's, so the sentence says which of the two it is.
    with pytest.raises(
        SessionConfigError, match="^the time-aligned copy's config.yaml does not hold the session's settings$"
    ):
        update_episode_task_description(session, "0-2", task_description="wipe the table")
    assert _tree(tmp_path) == before
    (session / "config.yaml").write_text("meta: [unclosed\n")
    with pytest.raises(SessionConfigError, match="^config.yaml cannot be read$"):
        update_episode_task_description(session, "0", task_description="wipe the table")


def test_a_task_correction_says_when_it_changes_the_sessions_own_task_before_it_writes(tmp_path):
    session = _three_takes(tmp_path)
    before = _tree(tmp_path)
    seen: list[dict] = []
    # Some of the takes: the session's own task stays, and nobody is told.
    part = update_episode_task_description(
        session, "0-1", task_description="wipe the table", on_session_task_change=lambda: seen.append({})
    )
    assert (part.session_task_updated, seen) == (False, [])
    # Every take: told once, before the first write, when nothing has changed yet.
    session_b = _recorded_session(tmp_path, "session_b", takes=2, aligned=False)
    untouched = _tree(session_b)
    whole = update_episode_task_description(
        session_b,
        "0-9",
        task_description="wipe the table",
        on_session_task_change=lambda: seen.append(_tree(session_b)),
    )
    assert whole.session_task_updated is True and seen == [untouched]
    assert before != _tree(tmp_path)


# --- the task correction is checked whole, and put back, as the studio relabel is --------------------------------


def _tasks(root: Path) -> dict[str, object]:
    """The task each label file under ``root`` carries, by file, with "-" for a file that carries none."""
    said: dict[str, object] = {}
    for path in sorted(root.rglob("zarr.json")):
        if ".pending" not in str(path) and "/pose/" not in str(path):
            attributes = json.loads(path.read_bytes()).get("attributes", {})
            said[str(path.relative_to(root))] = attributes.get("task_description", "-")
    for path in sorted(root.rglob("config.yaml")):
        meta = yaml.safe_load(path.read_bytes()).get("meta") or {}
        said[str(path.relative_to(root))] = meta.get("task_description", "-")
    return said


def test_a_take_the_task_correction_cannot_rewrite_refuses_it_whole_before_anything_is_written(tmp_path):
    session = _three_takes(tmp_path)
    before = _tree(tmp_path)
    told: list[int] = []
    os.chmod(session / "episode_1", 0o555)
    try:
        if os.access(session / "episode_1", os.W_OK):
            pytest.skip("this account writes into a folder whatever its mode")
        # The same on every repeat: the takes before the one that cannot be rewritten are never written first.
        for _again in range(2):
            with pytest.raises(RelabelError) as refused:
                update_episode_task_description(
                    session,
                    "0-2",
                    task_description="wipe the table",
                    on_session_task_change=lambda: told.append(1),
                )
            assert str(refused.value) == (
                "episode_1 cannot be rewritten (its folder is read-only), so nothing was changed"
            )
            assert refused.value.left_changed == ()
            assert _tree(tmp_path) == before
    finally:
        os.chmod(session / "episode_1", 0o755)
    # Refused before the first write, so nobody was told the session's own task would change.
    assert told == []
    update_episode_task_description(session, "0-2", task_description="wipe the table")
    assert set(_tasks(tmp_path).values()) == {"wipe the table"}


@pytest.mark.parametrize(
    ("damaged", "refusal"),
    [
        ("session_a/episode_2/zarr.json", "episode_2 cannot be read"),
        ("session_a_aligned/episode_0/zarr.json", "the time-aligned copy's episode_0 cannot be read"),
        ("session_a_aligned/zarr.json", "the time-aligned copy's own label cannot be read"),
    ],
)
def test_a_take_whose_metadata_cannot_be_read_refuses_the_task_correction_with_nothing_changed(
    tmp_path, damaged, refusal
):
    session = _three_takes(tmp_path)
    (tmp_path / damaged).write_text('{"attributes": {"task_descr')
    before = _tree(tmp_path)
    with pytest.raises(RelabelError, match=f"^{refusal}, so nothing was changed$"):
        update_episode_task_description(session, "0-2", task_description="wipe the table")
    assert _tree(tmp_path) == before


#: How many files a task correction of every take of the three-take session writes: three takes, the
#: session's config, then the copy's own label, its take and its config.
TASK_WRITES = 7


@pytest.mark.parametrize("failing", range(TASK_WRITES))
def test_a_task_correction_whose_write_fails_part_way_puts_back_what_it_wrote(tmp_path, monkeypatch, failing):
    import zarr.storage._local as zarr_files

    session = _three_takes(tmp_path)
    before = _tree(tmp_path)
    writes: list[str] = []
    through_zarr, whole_file = zarr_files._put, relabel._replace_file
    stopped = OSError(28, "No space left on device")

    def put(path, value, *args, **kwargs):
        # A take's metadata goes through the Zarr library.
        writes.append(str(Path(path).relative_to(tmp_path)))
        if len(writes) == failing + 1:
            raise stopped
        return through_zarr(path, value, *args, **kwargs)

    def replace(path: Path, content: bytes) -> None:
        # config.yaml is replaced whole, and so is every file that is put back.
        writes.append(str(path.relative_to(tmp_path)))
        if len(writes) == failing + 1:
            raise stopped
        whole_file(path, content)

    monkeypatch.setattr(zarr_files, "_put", put)
    monkeypatch.setattr(relabel, "_replace_file", replace)
    with pytest.raises(RelabelError) as failed:
        update_episode_task_description(session, "0-2", task_description="wipe the table")
    assert str(failed.value) == (
        "the labels could not all be written; those already written were put back, so nothing was changed"
    )
    assert failed.value.left_changed == ()
    # The answer was a failure, and every take says the task it said: byte for byte.
    assert _tree(tmp_path) == before
    assert len(writes) >= failing + 1
    monkeypatch.undo()
    update_episode_task_description(session, "0-2", task_description="wipe the table")
    assert set(_tasks(tmp_path).values()) == {"wipe the table"}


def test_a_take_the_task_correction_could_not_put_back_is_named_and_the_rest_is_put_back(tmp_path, monkeypatch):
    session = _three_takes(tmp_path)
    before = _tasks(tmp_path)
    real = relabel._replace_file

    def disk(path: Path, content: bytes) -> None:
        # The session's config cannot be written, and after that neither can the first take: it is not put back.
        if path.name == "config.yaml" or path.parent.name == "episode_0":
            raise OSError(5, "Input/output error")
        real(path, content)

    monkeypatch.setattr(relabel, "_replace_file", disk)
    with pytest.raises(RelabelError) as failed:
        update_episode_task_description(session, "0-2", task_description="wipe the table")
    assert str(failed.value) == (
        "the labels could not all be written, and episode_0 could not be put back: it carries the new task now, "
        "and the rest what they said before"
    )
    assert failed.value.left_changed == ("episode_0",)
    assert _tasks(tmp_path) == {**before, "session_a/episode_0/zarr.json": "wipe the table"}


# --- the answer of a failed relabel is read from the disk --------------------------------------------------------


@pytest.mark.parametrize("failing", range(len(WRITTEN)))
def test_a_write_that_fails_after_its_file_was_replaced_is_put_back_like_one_that_was_written(
    tmp_path, monkeypatch, failing
):
    session = _three_takes(tmp_path)
    before = _tree(tmp_path)
    real = relabel._sync_directory
    synced: list[Path] = []

    def sync(directory: Path) -> None:
        # The file has its new name by now: the write raises, and the label on the disk is the new one.
        synced.append(directory)
        if len(synced) == failing + 1:
            raise OSError(5, "Input/output error")
        real(directory)

    monkeypatch.setattr(relabel, "_sync_directory", sync)
    with pytest.raises(RelabelError) as failed:
        update_session_studio(session, "Pantry")
    assert str(failed.value) == (
        "the labels could not all be written; those already written were put back, so nothing was changed"
    )
    assert failed.value.left_changed == ()
    # "Nothing was changed" is what the disk says too, the file whose write raised included.
    assert _tree(tmp_path) == before
    assert set(_labels(tmp_path).values()) <= {"Kitchen", "-"}


def test_a_put_back_is_judged_by_what_the_file_holds_and_not_by_whether_it_raised(tmp_path, monkeypatch):
    session = _three_takes(tmp_path)
    before = _tree(tmp_path)
    real_replace, real_sync = relabel._replace_file, relabel._sync_directory
    replaced: list[Path] = []
    synced: list[Path] = []

    def replace(path: Path, content: bytes) -> None:
        replaced.append(path)
        # The fifth file cannot be written at all.
        if len(replaced) == 5:
            raise OSError(28, "No space left on device")
        real_replace(path, content)

    def sync(directory: Path) -> None:
        synced.append(directory)
        # Four writes were synced; the sync of the second file put back raises, after the file is back.
        if len(synced) == 6:
            raise OSError(5, "Input/output error")
        real_sync(directory)

    monkeypatch.setattr(relabel, "_replace_file", replace)
    monkeypatch.setattr(relabel, "_sync_directory", sync)
    with pytest.raises(RelabelError) as failed:
        update_session_studio(session, "Pantry")
    # Every file holds what it held, so nothing is named as left changed.
    assert _tree(tmp_path) == before
    assert failed.value.left_changed == ()
    assert str(failed.value) == (
        "the labels could not all be written; those already written were put back, so nothing was changed"
    )


def test_a_label_that_cannot_be_read_after_a_failure_is_named_since_nothing_shows_it_was_put_back(
    tmp_path, monkeypatch
):
    session = _three_takes(tmp_path)
    real_replace, real_read = relabel._replace_file, Path.read_bytes
    failed_once: list[Path] = []

    def replace(path: Path, content: bytes) -> None:
        if path.name == "config.yaml" and not failed_once:
            failed_once.append(path)
            raise OSError(28, "No space left on device")
        real_replace(path, content)

    def read(self: Path) -> bytes:
        # Once the relabel has failed, the second take's metadata cannot be read any more.
        if failed_once and self == session / "episode_1" / "zarr.json":
            raise OSError(5, "Input/output error")
        return real_read(self)

    monkeypatch.setattr(relabel, "_replace_file", replace)
    monkeypatch.setattr(Path, "read_bytes", read)
    with pytest.raises(RelabelError) as failed:
        update_session_studio(session, "Pantry")
    assert failed.value.left_changed == ("episode_1",)


def test_the_copys_own_label_is_called_that_when_it_cannot_be_put_back(tmp_path, monkeypatch):
    session = _three_takes(tmp_path)
    copy = tmp_path / "session_a_aligned"
    real = relabel._replace_file
    wrote: list[Path] = []

    def disk(path: Path, content: bytes) -> None:
        wrote.append(path)
        # The copy's config cannot be written, and after that neither can the copy's own label.
        if path == copy / "config.yaml" or (path == copy / "zarr.json" and len(wrote) > 6):
            raise OSError(5, "Input/output error")
        real(path, content)

    monkeypatch.setattr(relabel, "_replace_file", disk)
    with pytest.raises(RelabelError) as failed:
        update_session_studio(session, "Pantry")
    assert failed.value.left_changed == ("the time-aligned copy's own label",)
    assert str(failed.value) == (
        "the labels could not all be written, and the time-aligned copy's own label could not be put back: "
        "it says Pantry now, and the rest what they said before"
    )


# --- staging files, and config.yaml as the recorder writes it ----------------------------------------------------


def test_a_staging_file_younger_than_a_minute_is_left_for_the_writer_it_may_belong_to(tmp_path):
    session = _three_takes(tmp_path)
    copy = tmp_path / "session_a_aligned"
    young = [copy / "zarr.0a1b2c3d.partial", session / "episode_0" / ".zarr.json.live.tmp"]
    old = [copy / "episode_0" / "zarr.4e5f.partial", session / ".config.yaml.dead.tmp"]
    for stray in (*young, *old):
        stray.write_text("half a file")
    now = 1_800_000_000.0
    for stray in young:
        os.utime(stray, (now - 59, now - 59))
    for stray in old:
        os.utime(stray, (now - 61, now - 61))
    # A writer outside this process's locks (an aligner run by hand) may be about to rename a young one.
    removed = remove_interrupted_writes(session, now=now)
    assert sorted(removed) == sorted(str(stray.relative_to(tmp_path)) for stray in old)
    assert all(stray.exists() for stray in young) and not any(stray.exists() for stray in old)
    # Asked again a minute later, they are strays like any other.
    assert sorted(remove_interrupted_writes(session, now=now + 60)) == sorted(
        str(stray.relative_to(tmp_path)) for stray in young
    )


def test_a_stray_that_cannot_be_removed_is_left_for_the_check_that_names_its_folder(tmp_path):
    session = _three_takes(tmp_path)
    stuck = session / "episode_1" / ".zarr.json.dead.tmp"
    gone = session / "episode_0" / ".zarr.json.dead.tmp"
    for stray in (stuck, gone):
        stray.write_text("half a file")
        os.utime(stray, (0, 0))
    os.chmod(session / "episode_1", 0o555)
    try:
        if os.access(session / "episode_1", os.W_OK):
            pytest.skip("this account writes into a folder whatever its mode")
        # Not raised: the relabel's own check says the folder is read-only, in a sentence.
        assert remove_interrupted_writes(session) == ["session_a/episode_0/.zarr.json.dead.tmp"]
        assert stuck.exists()
        with pytest.raises(RelabelError, match="^episode_1 cannot be rewritten"):
            update_session_studio(session, "Pantry")
    finally:
        os.chmod(session / "episode_1", 0o755)


def test_config_is_rewritten_as_the_recorder_writes_it_so_a_reader_of_any_locale_still_reads_it(tmp_path):
    from egocap.recording.episode_layout import write_yaml_atomic

    session = _recorded_session(tmp_path, takes=1, aligned=False)
    config = session / "config.yaml"
    write_yaml_atomic(config, {"meta": {"egocap_station_name": "B\u00e4nk A", "task_description": "pour water"}})
    recorded = config.read_bytes()
    assert recorded.isascii() and b"B\\xE4nk A" in recorded
    update_session_studio(session, "Pantry")
    update_episode_task_description(session, "0", task_description="Caf\u00e9 table")
    written = config.read_bytes()
    # Escaped as the recorder escapes it: the station's line is the line it was, in any locale's reading.
    assert written.isascii()
    assert written.splitlines()[:2] == recorded.splitlines()[:2]
    meta = yaml.safe_load(written)["meta"]
    assert meta == {
        "egocap_station_name": "B\u00e4nk A",
        "task_description": "Caf\u00e9 table",
        "studio": "Pantry",
    }
    assert yaml.safe_load(config.read_text(encoding="latin-1"))["meta"]["egocap_station_name"] == "B\u00e4nk A"


def test_a_group_file_rewritten_by_the_relabel_has_the_bytes_zarr_itself_writes(tmp_path):
    # A float no JSON number holds is among the attributes: Zarr writes it as a bare NaN, and so must this.
    attributes = {"task_description": "pour", "studio": "Kitchen", "scale": float("nan"), "counts": [1, 2]}
    zarr.open_group(str(tmp_path / "by_zarr"), mode="w", attributes=attributes)
    written = (tmp_path / "by_zarr" / "zarr.json").read_bytes()
    (tmp_path / "by_module").mkdir()
    relabel._replace_json(tmp_path / "by_module" / "zarr.json", json.loads(written))
    assert (tmp_path / "by_module" / "zarr.json").read_bytes() == written


def test_a_format_2_attributes_file_rewritten_by_the_relabel_has_the_bytes_zarr_itself_writes(tmp_path):
    # The older layout keeps a group's attributes in a file of their own, which the relabel rewrites the same way.
    attributes = {"task_description": "pour", "studio": "Kitchen", "scale": float("nan"), "counts": [1, 2]}
    zarr.open_group(str(tmp_path / "by_zarr"), mode="w", zarr_format=2, attributes=attributes)
    written = (tmp_path / "by_zarr" / ".zattrs").read_bytes()
    assert not (tmp_path / "by_zarr" / "zarr.json").exists()
    (tmp_path / "by_module").mkdir()
    relabel._replace_json(tmp_path / "by_module" / ".zattrs", json.loads(written))
    assert (tmp_path / "by_module" / ".zattrs").read_bytes() == written
