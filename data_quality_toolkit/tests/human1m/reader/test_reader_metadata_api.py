# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Shard and episode metadata: info, tables, descriptive fields, calibration, annotations and capabilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import reader_support as rs
import support
from data_quality_toolkit.human1m import reader, schema

STRUCTURAL = ("data/", "meta/", "videos/", "camera_model/", "camera_intrinsics", "camera_extrinsics/", "dataset_")


def episode_of(shard, episode_id):
    return shard.open_episode(next(r for r in shard.episodes() if r.episode_id == episode_id))


# -- shard ------------------------------------------------------------------------------------------------------
def test_shard_info_features_and_identity(rich):
    with reader.open_shard(rich.path) as shard:
        assert shard.path == Path(rich.path).resolve()
        assert shard.info["codebase_version"] == schema.CODEBASE_VERSION
        assert shard.info["data_format_version"] == schema.DATA_FORMAT_VERSION
        assert (shard.info["total_episodes"], shard.info["total_frames"]) == (3, 18)
        assert shard.info["fps"] == support.FPS and shard.info["delivery_layout"] == "collection"
        assert set(shard.video_names) == set(support.VIEWS)
        assert all(shard.features[v]["dtype"] == "video" for v in support.VIEWS)
        assert shard.features[rs.EXTR]["shape"] == [16]
        assert len(shard.revision) == 64 and int(shard.revision, 16) >= 0
        with pytest.raises(TypeError):
            shard.features["x"] = {}
        with pytest.raises(TypeError):
            shard.observations["x"] = None


def test_shard_tables(rich):
    with reader.open_shard(rich.path) as shard:
        tables = shard.tables
        assert set(tables) == {"episodes", "tasks", "environments", "scenes", "subtasks"}
        assert all(isinstance(t, pa.Table) for t in tables.values())
        assert tables["episodes"].column("episode_id").to_pylist() == ["ep-a", "ep-b", "ep-c"]
        assert tables["tasks"].to_pydict() == {"task_index": [0], "task": ["Wipe the table"]}
        assert tables["environments"].column("environment").to_pylist() == ["Apartment kitchen - Household"]
        assert tables["scenes"].column("scene").to_pylist() == ["Kitchen A"]
        subtasks = tables["subtasks"]
        assert subtasks.num_rows == 6 and {"quality", "tags"} <= set(subtasks.column_names)
        with pytest.raises(TypeError):
            tables["x"] = None


def test_a_closed_shard_reopens_what_it_needs(rich):
    with reader.open_shard(rich.path) as shard:
        ref = next(shard.episodes())
        before = shard.open_episode(ref).read(observations=["timestamp"])
        shard.close()
        assert shard.tables["tasks"].num_rows == 1
        assert np.array_equal(
            shard.open_episode(ref).read(observations=["timestamp"])["timestamp"], before["timestamp"]
        )


# -- descriptive metadata --------------------------------------------------------------------------------------
def test_episode_metadata_of_a_collection_shard(rich):
    with reader.open_shard(rich.path) as shard:
        with episode_of(shard, "ep-a") as episode:
            meta = episode.metadata
            assert meta == {
                "episode_index": 0,
                "episode_id": "ep-a",
                "rig_id": "rig-1",
                "country": "US",
                "capture_privacy": "public",
                "annotation_tier": "T1_T2",
                "task_diversity_id": "td-1",
                "tasks": ["Wipe the table"],
                "unavailable_fields": [],
                "task": "Wipe the table",
                "environment": "Apartment kitchen - Household",
                "scene": "Kitchen A",
                "scene_id": "scene-1",
                "collector_id": "collector-1",
            }
            assert not [k for k in meta if k.startswith(STRUCTURAL) or k == "length"]
            assert episode.raw["length"] == 7 and episode.raw["dataset_from_index"] == 0
        with episode_of(shard, "ep-b") as episode:
            assert episode.metadata["unavailable_fields"] == [rs.LEFT_CONF, rs.LEFT_MASK]
            assert episode.metadata["episode_index"] == 1


def test_packaging_metadata_names_the_vendor(stereo):
    with reader.open_shard(stereo.path) as shard, episode_of(shard, "s-1") as episode:
        assert episode.metadata["vendor_id"] == "vendor-7" and "task_diversity_id" not in episode.metadata
        assert episode.capabilities["layout"] == "packaging" and shard.info["delivery_layout"] == "packaging"


def test_explicit_null_metadata_stays_none(tmp_path):
    meta = support.metadata("n-1", rig_id=None, country=None, task=None, environment=None, scene=None)
    built = rs.build_shard(tmp_path, [rs.EpisodeSpec("n-1", 3, meta=meta)])
    with reader.open_shard(built.path) as shard, episode_of(shard, "n-1") as episode:
        out = episode.metadata
        for key in ("rig_id", "country", "task", "environment", "scene"):
            assert out[key] is None, key
        assert out["tasks"] == [] and out["scene_id"] == "scene-1"
        assert episode.read(observations=["task_index"])["task_index"].tolist() == [-1] * 3


# -- calibration -----------------------------------------------------------------------------------------------
def test_calibration_values(rich):
    with reader.open_shard(rich.path) as shard, episode_of(shard, "ep-a") as episode:
        cal = episode.calibration
    assert set(cal) == {"views", "extrinsics"} and list(cal["views"]) == support.VIEWS
    for n, view in enumerate(support.VIEWS):
        entry = cal["views"][view]
        assert entry["model"] == "pinhole" and list(entry["parameter_names"]) == ["fx", "fy", "cx", "cy"]
        assert entry["intrinsics"].dtype == np.float64
        assert entry["intrinsics"].tolist() == [50.0 + 10 * n, 51.0 + 10 * n, 32.0, 24.0]
    right = cal["extrinsics"]["T_main_wrist_right"]
    assert right.shape == (4, 4) and right.dtype == np.float64 and np.array_equal(right, support.rigid(1, 2, 3))
    assert cal["extrinsics"]["T_main_wrist_left"] is None  # declared per frame, no fixed transform


def test_null_calibration_stays_none(rich):
    with reader.open_shard(rich.path) as shard, episode_of(shard, "ep-c") as episode:
        cal = episode.calibration
    assert cal["views"][support.MAIN] == {"model": None, "parameter_names": None, "intrinsics": None}
    assert cal["views"][support.WRIST_L]["intrinsics"] is not None
    assert cal["extrinsics"]["T_main_wrist_right"] is None


def test_stereo_calibration_follows_the_declared_views(stereo):
    with reader.open_shard(stereo.path) as shard, episode_of(shard, "s-1") as episode:
        cal = episode.calibration
        assert list(cal["views"]) == rs.STEREO_VIEWS and cal["extrinsics"] == {}
        assert cal["views"][rs.STEREO_VIEWS[1]]["intrinsics"].tolist() == [61.0, 61.0, 32.0, 24.0]


# -- annotations -----------------------------------------------------------------------------------------------
def test_annotation_occurrences_keep_repeated_labels_and_custom_columns(rich):
    with reader.open_shard(rich.path) as shard:
        table = shard.tables["subtasks"].to_pylist()
        with episode_of(shard, "ep-a") as episode:
            ann = episode.annotations
    assert ann["tier"] == "T1_T2" and ann["tasks"] == ["Wipe the table"]
    occurrences = ann["occurrences"]
    assert [o["occurrence"] for o in occurrences] == [0, 1, 2]
    assert [o["subtask"] for o in occurrences] == ["wipe", "place", "wipe"]
    assert occurrences[0]["subtask_index"] == occurrences[2]["subtask_index"] != occurrences[1]["subtask_index"]
    assert [(o["timestamp_start"], o["timestamp_end"]) for o in occurrences] == [
        (0.0, 0.1),
        (0.1, 0.2),
        (0.2, 0.5),
    ]
    assert [o["source_id"] for o in occurrences] == ["annot-1"] * 3
    assert [o["quality"] for o in occurrences] == [1.5, None, 2.5]
    assert [o["tags"] for o in occurrences] == [["a", "b"], None, []]
    assert all("episode_index" not in o for o in occurrences)
    stored = [r for r in table if r["episode_index"] == 0]
    assert [{k: v for k, v in o.items() if k != "occurrence"} for o in occurrences] == [
        {k: v for k, v in r.items() if k != "episode_index"} for r in stored
    ]


def test_annotations_of_each_tier_and_per_frame_subtask_index(rich):
    with reader.open_shard(rich.path) as shard:
        with episode_of(shard, "ep-b") as episode:
            assert episode.annotations["tier"] == "T1" and episode.annotations["occurrences"] == []
            assert set(episode.read(observations=["subtask_index"])["subtask_index"].tolist()) == {
                schema.NO_SUBTASK
            }
        with episode_of(shard, "ep-c") as episode:
            ann = episode.annotations
            assert [o["subtask"] for o in ann["occurrences"]] == ["place", "wipe", "place"]
            assert ann["occurrences"][0]["subtask_index"] == ann["occurrences"][2]["subtask_index"]
            assert [o["quality"] for o in ann["occurrences"]] == [0.5, None, None]
            assert [o["tags"] for o in ann["occurrences"]] == [None, ["z"], None]
            per_frame = episode.read(observations=["subtask_index"])["subtask_index"]
            by_label = {o["subtask"]: o["subtask_index"] for o in ann["occurrences"]}
            assert set(per_frame.tolist()) == set(by_label.values())
            assert per_frame.tolist()[0] == by_label["place"] and per_frame.tolist()[-1] == by_label["place"]


def test_annotations_are_a_copy(rich):
    with reader.open_shard(rich.path) as shard, episode_of(shard, "ep-a") as episode:
        first = episode.annotations
        first["occurrences"][0]["subtask"] = "changed"
        first["occurrences"].pop()
        again = episode.annotations
    assert [o["subtask"] for o in again["occurrences"]] == ["wipe", "place", "wipe"]


# -- capabilities ----------------------------------------------------------------------------------------------
def test_capabilities(rich, stereo):
    with reader.open_shard(rich.path) as shard:
        with episode_of(shard, "ep-b") as episode:
            assert episode.capabilities == {
                "layout": "collection",
                "views": support.VIEWS,
                "reference_view": support.MAIN,
                "annotation_tier": "T1",
                "unavailable_fields": [rs.LEFT_CONF, rs.LEFT_MASK],
                "extensions": {schema.UNAVAILABLE_COLUMN: schema.UNAVAILABLE_FIELDS_VERSION},
            }
        with episode_of(shard, "ep-a") as episode:
            assert episode.capabilities["unavailable_fields"] == []
            assert episode.capabilities["annotation_tier"] == "T1_T2"
    with reader.open_shard(stereo.path) as shard, episode_of(shard, "s-2") as episode:
        assert episode.capabilities == {
            "layout": "packaging",
            "views": rs.STEREO_VIEWS,
            "reference_view": rs.STEREO_VIEWS[0],
            "annotation_tier": "T1",
            "unavailable_fields": [],
            "extensions": {},
        }


# -- cached dictionary labels -----------------------------------------------------------------------------------
DICTIONARIES = {
    "tasks": ("task", {0: "wipe", 5: "place", 7: "stack"}),
    "environments": ("environment", {0: "Kitchen", 3: "Garage", 9: "Office"}),
    "scenes": ("scene", {2: "scene two", 4: "scene four", 6: "scene six"}),
}
# Each episode takes one of the keys of each dictionary, in order.
CHOSEN = {"tasks": [5, 7, 0], "environments": [9, 0, 3], "scenes": [6, 2, 4]}


@pytest.fixture
def labelled(tmp_path):
    """Three four-row episodes in one data file whose rows point at non-contiguous dictionary indices."""

    def edit(table):
        for name, keys in CHOSEN.items():
            column = f"{DICTIONARIES[name][0]}_index"
            values = [keys[row // 4] for row in range(12)]
            table = rs.replace_column(table, column, pa.array(values, table.schema.field(column).type))
        return table

    files = [rs.PackedFile(0, 0, 0, 12, 3)]
    episodes = [rs.PackedEpisode(n, 4, 4 * n, episode_id=f"e{n}") for n in range(3)]
    root = rs.make_packed(tmp_path / "s", files, episodes, edit=edit)
    for name, (column, labels) in DICTIONARIES.items():
        table = pa.table({f"{column}_index": list(labels), column: list(labels.values())})
        pq.write_table(table, root / schema.DICTIONARY_DIR / f"{name}.parquet")
    return root


@pytest.fixture
def table_reads(monkeypatch):
    """The dictionary tables looked up through ``Shard.tables`` while a test runs."""
    reads = []
    real = reader.Shard.tables

    def recording(self):
        tables = real.fget(self)

        class Spy:
            def __getitem__(self, name):
                reads.append(name)
                return tables[name]

        return Spy()

    monkeypatch.setattr(reader.Shard, "tables", property(recording))
    return reads


def test_labels_map_each_dictionary_index_to_its_label(labelled):
    with reader.open_shard(labelled) as shard:
        for name, (column, labels) in DICTIONARIES.items():
            assert shard.labels(name, column) == labels


def test_each_packed_episodes_metadata_uses_its_own_labels(labelled):
    with reader.open_shard(labelled) as shard:
        found = []
        for ref in shard.episodes():
            with shard.open_episode(ref) as episode:
                found.append({k: episode.metadata[k] for k in ("task", "environment", "scene")})
    assert found == [
        {
            "task": DICTIONARIES["tasks"][1][CHOSEN["tasks"][n]],
            "environment": DICTIONARIES["environments"][1][CHOSEN["environments"][n]],
            "scene": DICTIONARIES["scenes"][1][CHOSEN["scenes"][n]],
        }
        for n in range(3)
    ]


def test_repeated_metadata_builds_each_dictionary_once(labelled, table_reads):
    with reader.open_shard(labelled) as shard:
        for _ in range(3):
            for ref in shard.episodes():
                with shard.open_episode(ref) as episode:
                    _ = episode.metadata
        assert sorted(n for n in table_reads if n != "episodes") == ["environments", "scenes", "tasks"]


def test_close_clears_the_labels_and_a_later_call_rebuilds_them(labelled, table_reads):
    with reader.open_shard(labelled) as shard:
        before = {n: shard.labels(n, c) for n, (c, _) in DICTIONARIES.items()}
        assert shard.labels("tasks", "task") is before["tasks"]
        assert table_reads.count("tasks") == 1
        shard.close()
        after = {n: shard.labels(n, c) for n, (c, _) in DICTIONARIES.items()}
        assert table_reads.count("tasks") == 2
        assert after == before and all(after[n] is not before[n] for n in before)
        with shard.open_episode(next(shard.episodes())) as episode:
            assert episode.metadata["task"] == "place"


def test_mock_data_flag_is_read_and_its_absence_means_no_mock_data(rich, tmp_path):
    import json
    import shutil

    with reader.open_shard(rich.path) as shard:
        assert shard.recorded_with_mock_data is False
    marked = tmp_path / "marked"
    shutil.copytree(rich.path, marked)
    info_path = marked / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info.setdefault(schema.EXTENSION_KEY, {})[schema.MOCK_DATA_KEY] = True
    info_path.write_text(json.dumps(info))
    with reader.open_shard(marked) as shard:
        assert shard.recorded_with_mock_data is True
