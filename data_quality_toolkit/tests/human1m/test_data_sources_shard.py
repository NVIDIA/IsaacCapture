# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``data_sources`` through the writer and the reader: declared in ``end_shard``, stored in ``info.json``."""

from __future__ import annotations

import collections
import copy
import json
import threading

import pytest
from data_quality_toolkit.human1m import data_sources as ds
from data_quality_toolkit.human1m import reader, schema
from data_quality_toolkit.human1m.writer import UsageError, tables
from support import MAIN, WRIST_L, add_episode, make_world, metadata

COUNT = 3
TIMEOUT = 30
MODEL = {"type": "model", "name": "recon", "version": "2.1", "checkpoint_sha256": "b" * 64}
DECLARED = {"hands": MODEL}
STORED = {"version": 1, "hands": MODEL}


def build(tmp_path, *, sources=None, mock_data=False):
    """Publish two episodes, declaring ``sources`` (when given) at ``end_shard``."""
    world = make_world(tmp_path, mock_data=mock_data)
    for episode_id in ("ep-a", "ep-b"):
        add_episode(world, episode_id, COUNT, meta=metadata(episode_id)).end_episode()
    world.shard.end_shard(data_sources=sources)
    assert world.published is not None, world.rules(None)
    return world.published


def info_path(path):
    return path / "meta" / "info.json"


def edit_info(path, mutate):
    info = json.loads(info_path(path).read_text())
    mutate(info)
    info_path(path).write_text(json.dumps(info))


def set_stored(value):
    def mutate(info):
        info.setdefault(schema.EXTENSION_KEY, {})[ds.KEY] = value

    return mutate


@pytest.fixture
def published(tmp_path):
    return build(tmp_path, sources=DECLARED)


def test_the_declaration_is_stored_once_and_read_back(published):
    assert json.loads(info_path(published).read_text())[schema.EXTENSION_KEY][ds.KEY] == STORED
    with reader.open_shard(published) as shard:
        assert shard.data_sources == DECLARED


def test_a_shard_with_no_declaration_has_no_marker(tmp_path):
    path = build(tmp_path)
    assert schema.EXTENSION_KEY not in json.loads(info_path(path).read_text())
    with reader.open_shard(path) as shard:
        assert shard.data_sources is None


def test_a_second_end_shard_cannot_replace_the_declaration_of_the_pending_close(tmp_path, monkeypatch):
    declared = copy.deepcopy(DECLARED)
    world = make_world(tmp_path)
    add_episode(world, "ep-a", COUNT, meta=metadata("ep-a")).end_episode()
    entered, release, completed = threading.Event(), threading.Event(), threading.Event()
    real = tables.ShardSink._write_metadata

    def held(self):
        entered.set()
        release.wait(TIMEOUT)
        return real(self)

    monkeypatch.setattr(tables.ShardSink, "_write_metadata", held)
    try:
        world.shard.end_shard(data_sources=declared, on_complete=completed.set)
        assert entered.wait(TIMEOUT)  # publication is parked with the first declaration pending
        declared["hands"]["name"] = "mutated"
        with pytest.raises(UsageError, match="already closing"):
            world.shard.end_shard()
    finally:
        release.set()
    assert completed.wait(TIMEOUT)
    assert world.published is not None, world.rules(None)
    with reader.open_shard(world.published) as shard:
        assert shard.data_sources == DECLARED


def test_episode_metadata_is_unchanged_and_other_extensions_are_kept(tmp_path):
    path = build(tmp_path, sources=DECLARED, mock_data=True)
    extensions = json.loads(info_path(path).read_text())[schema.EXTENSION_KEY]
    assert extensions[schema.MOCK_DATA_KEY] is True and extensions[ds.KEY] == STORED
    with reader.open_shard(path) as shard:
        for ref in shard.episodes():
            with shard.open_episode(ref) as episode:
                assert ds.KEY not in episode.metadata
                assert episode.capabilities["extensions"] == {schema.MOCK_DATA_KEY: True}


def test_an_unknown_sibling_category_is_kept_on_read(published):
    edit_info(published, lambda i: i[schema.EXTENSION_KEY][ds.KEY].update(body={"source": "x"}))
    with reader.open_shard(published) as shard:
        assert shard.data_sources == {**DECLARED, "body": {"source": "x"}}


@pytest.mark.parametrize(
    "bad",
    [
        {"hands": {"type": "sensor"}},
        {"hands": {"type": "model", "name": "m"}},
        {},
        "hands",
        {"hands": {"type": "unknown", 1: 2}},
        {"body": {"x": 1}},
        {"hands": {"type": "unknown", "x": object()}},
        {"version": 2, "hands": {"type": "unknown"}},
    ],
)
def test_an_invalid_declaration_is_refused_before_the_shard_closes(tmp_path, bad):
    world = make_world(tmp_path)
    add_episode(world, "ep-a", COUNT, meta=metadata("ep-a")).end_episode()
    with pytest.raises(UsageError, match="data_sources"):
        world.shard.end_shard(data_sources=bad)
    assert world.published is None
    world.shard.end_shard(data_sources=DECLARED)
    assert world.published is not None, world.rules(None)
    with reader.open_shard(world.published) as shard:
        assert shard.data_sources == DECLARED


@pytest.mark.parametrize(
    ("stored", "error", "fragment"),
    [
        ({"version": 2, "hands": {"type": "unknown"}}, reader.UnsupportedVersionError, "not supported"),
        ({"version": 1.0, "hands": {"type": "unknown"}}, reader.UnsupportedVersionError, "not supported"),
        ({"version": 1, "hands": {"type": "model"}}, reader.ShardFormatError, "model name"),
        ([], reader.ShardFormatError, "object with a version"),
        (None, reader.ShardFormatError, "object with a version"),
    ],
)
def test_a_damaged_value_raises_only_when_data_sources_is_read(published, stored, error, fragment):
    edit_info(published, set_stored(stored))
    with reader.open_shard(published) as shard:
        assert len(list(shard.episodes())) == 2
        with pytest.raises(error, match=fragment):
            _ = shard.data_sources


def test_a_declaration_built_from_other_mappings_and_sequences_is_stored_as_plain_json(tmp_path):
    device = collections.UserDict({"type": "glove", "side": "left"})
    hands = collections.UserDict({"type": "hardware", "devices": (device,)})
    published = build(tmp_path, sources=collections.UserDict({"hands": hands}))
    plain = {"hands": {"type": "hardware", "devices": [{"type": "glove", "side": "left"}]}}
    assert json.loads(info_path(published).read_text())[schema.EXTENSION_KEY][ds.KEY] == {"version": 1, **plain}
    with reader.open_shard(published) as shard:
        assert shard.data_sources == plain


def test_a_mock_device_is_stored_and_read_back(tmp_path):
    hands = {"type": "hardware", "devices": [{"type": "glove", "side": "left", "mock": True}]}
    published = build(tmp_path, sources={"hands": hands})
    assert json.loads(info_path(published).read_text())[schema.EXTENSION_KEY][ds.KEY] == {
        "version": 1,
        "hands": hands,
    }
    with reader.open_shard(published) as shard:
        assert shard.data_sources == {"hands": hands}


CAMERAS = {
    MAIN: {"manufacturer": "m", "model": "x", "firmware_version": "1", "backend": "sipl", "mock": False},
    WRIST_L: {"mock": True},
}


def test_cameras_without_hands_are_stored_and_read_back(tmp_path):
    published = build(tmp_path, sources={"cameras": CAMERAS})
    assert json.loads(info_path(published).read_text())[schema.EXTENSION_KEY][ds.KEY] == {
        "version": 1,
        "cameras": CAMERAS,
    }
    with reader.open_shard(published) as shard:
        assert shard.data_sources == {"cameras": CAMERAS}


def test_hands_and_cameras_are_stored_together_and_read_back(tmp_path):
    published = build(tmp_path, sources={**DECLARED, "cameras": CAMERAS})
    with reader.open_shard(published) as shard:
        assert shard.data_sources == {**DECLARED, "cameras": CAMERAS}


def test_a_device_sdk_version_is_stored_and_read_back(tmp_path):
    hands = {"type": "hardware", "devices": [{"type": "glove", "side": "left", "sdk_version": "3.1"}]}
    published = build(tmp_path, sources={"hands": hands})
    with reader.open_shard(published) as shard:
        assert shard.data_sources == {"hands": hands}


def test_the_reader_keeps_cameras_beside_an_unknown_sibling_category(tmp_path):
    published = build(tmp_path, sources={"cameras": CAMERAS})
    edit_info(published, lambda i: i[schema.EXTENSION_KEY][ds.KEY].update(body={"source": "x"}))
    with reader.open_shard(published) as shard:
        assert shard.data_sources == {"cameras": CAMERAS, "body": {"source": "x"}}


@pytest.mark.parametrize(
    "bad",
    [
        {"cameras": {"observation.images.nowhere": {"mock": True}}},
        {"cameras": {MAIN: {"mock": True}, "nowhere": {}}},
        {"cameras": {}},
        {"cameras": []},
        {"cameras": {MAIN: {"backend": "v4l2"}}},
        {"cameras": {MAIN: {"mock": "yes"}}},
        {"cameras": {MAIN: {"extra": 1}}},
        {"cameras": {MAIN: {"model": ""}}},
        {"version": 1},
    ],
)
def test_invalid_cameras_are_refused_before_anything_closes(tmp_path, bad):
    world = make_world(tmp_path)
    add_episode(world, "ep-a", COUNT, meta=metadata("ep-a")).end_episode()
    with pytest.raises(UsageError, match="data_sources"):
        world.shard.end_shard(data_sources=bad)
    assert world.published is None
    world.shard.end_shard(data_sources={"cameras": CAMERAS})
    assert world.published is not None, world.rules(None)
    with reader.open_shard(world.published) as shard:
        assert shard.data_sources == {"cameras": CAMERAS}


def test_an_unknown_camera_view_is_named_in_the_usage_error(tmp_path):
    world = make_world(tmp_path)
    add_episode(world, "ep-a", COUNT, meta=metadata("ep-a")).end_episode()
    with pytest.raises(UsageError, match="nowhere.*not a view of the shard"):
        world.shard.end_shard(data_sources={"cameras": {"nowhere": {}}})


def test_an_empty_declaration_is_refused(tmp_path):
    world = make_world(tmp_path)
    add_episode(world, "ep-a", COUNT, meta=metadata("ep-a")).end_episode()
    with pytest.raises(UsageError, match="hands or the cameras"):
        world.shard.end_shard(data_sources={})
    assert world.published is None
