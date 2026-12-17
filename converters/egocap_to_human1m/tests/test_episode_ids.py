# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Episode ID resolution: the recorded ID, one the delivery supplies, or one derived from the take's content."""

import dataclasses
import json
import shutil
import uuid

import pytest
import synth
import yaml

import egocap_to_human1m as converter
from egocap_to_human1m import metadata as meta
from egocap_to_human1m.prepare import EPISODE_ID_NAMESPACE


@pytest.fixture
def delivery(labels_path):
    """A take without a recorded ID has no continuity manifest in the synthetic archive, so accept that."""
    data = synth.delivery_dict(labels_path)
    data["clock"]["accept_missing_continuity"] = ["pico_controller", "manus_glove"]
    return data


def _label(labels_path, delivery, make_take, *specs):
    """Write hand labels under each take's resolved ID (a derived ID is known only after resolving it)."""
    records: dict[str, list] = {}
    for spec, session in specs:
        take = make_take.archive / session / "episode_0"
        resolved = converter.inspect(take, metadata=delivery).takes[0].episode_id
        records.setdefault(resolved, synth.label_records(dataclasses.replace(spec, episode_id=resolved)))
    synth.write_labels(labels_path, [row for rows in records.values() for row in rows])


def _finding(take_report, code):
    return [f for f in take_report.findings if f.code == code]


def _by_origin(report):
    return {t.episode_id_origin: t for t in report.takes}


def _inspect_one(take, delivery):
    return converter.inspect(take, metadata=delivery).takes[0]


def test_recorded_id_is_used_and_labelled_recorded(make_take, delivery):
    t = _inspect_one(make_take(synth.Spec(episode_id="kept")), delivery)
    assert (t.episode_id, t.episode_id_origin) == ("kept", "recorded")
    assert not {"episode_id.derived", "episode_id.supplied", "episode_id.conflict"} & {f.code for f in t.findings}


def test_derived_id_is_a_uuid5_of_the_content_digest_under_the_fixed_namespace(make_take, delivery, labels_path):
    take = make_take(synth.Spec(episode_id=None))
    _label(labels_path, delivery, make_take, (synth.Spec(episode_id=None), "session"))
    t = _inspect_one(take, delivery)
    assert t.episode_id_origin == "derived"
    assert t.episode_id == str(uuid.uuid5(EPISODE_ID_NAMESPACE, t.source_hashes["tree"]))
    (finding,) = _finding(t, "episode_id.derived")
    assert finding.severity == "info"
    assert finding.detail["basis"] == "tree_sha256"
    assert t.ok


def test_supplied_id_by_trailing_path(make_take, delivery, labels_path):
    delivery["episode_ids"] = {"s2/episode_0": "from-the-delivery"}
    specs = [(synth.Spec(episode_id="kept"), "s1"), (synth.Spec(episode_id=None, frames=14), "s2")]
    for spec, session in specs:
        make_take(spec, session=session)
    _label(labels_path, delivery, make_take, *specs)
    report = converter.inspect(make_take.archive, metadata=delivery)
    by_origin = _by_origin(report)
    assert by_origin["supplied"].episode_id == "from-the-delivery"
    assert by_origin["recorded"].episode_id == "kept"
    assert _finding(by_origin["supplied"], "episode_id.supplied")[0].severity == "info"
    assert report.ok, synth.blocking_codes(report)


def test_supplied_id_by_path_relative_to_the_delivery_file(make_take, labels_path, tmp_path):
    make_take(synth.Spec(episode_id=None), session="s1")
    spec = synth.delivery_dict(labels_path, episode_ids={"archive/s1/episode_0": "relative-key"})
    path = tmp_path / "delivery.yaml"
    path.write_text(yaml.safe_dump(spec))
    t = converter.inspect(make_take.archive, metadata=path).takes[0]
    assert (t.episode_id, t.episode_id_origin) == ("relative-key", "supplied")


def test_unrelated_key_supplies_nothing(make_take, delivery):
    delivery["episode_ids"] = {"elsewhere/episode_0": "unused"}
    t = _inspect_one(make_take(synth.Spec(episode_id=None)), delivery)
    assert t.episode_id_origin == "derived"


def test_recorded_id_wins_over_a_supplied_one_with_a_conflict_warning(make_take, delivery):
    delivery["episode_ids"] = {"session/episode_0": "other"}
    t = _inspect_one(make_take(synth.Spec(episode_id="kept")), delivery)
    assert (t.episode_id, t.episode_id_origin) == ("kept", "recorded")
    (conflict,) = _finding(t, "episode_id.conflict")
    assert conflict.severity == "warning"
    assert t.ok


def test_supplied_id_equal_to_the_recorded_one_is_not_a_conflict(make_take, delivery):
    delivery["episode_ids"] = {"session/episode_0": "kept"}
    t = _inspect_one(make_take(synth.Spec(episode_id="kept")), delivery)
    assert t.episode_id_origin == "recorded"
    assert not _finding(t, "episode_id.conflict")


def test_ambiguous_keys_block_the_take(make_take, delivery):
    delivery["episode_ids"] = {"s1/episode_0": "a", "episode_0": "b"}
    t = _inspect_one(make_take(synth.Spec(episode_id=None), session="s1"), delivery)
    assert not t.ok
    assert "episode_id.ambiguous" in {f.code for f in t.findings}


def test_ambiguous_keys_block_even_a_recorded_take(make_take, delivery):
    delivery["episode_ids"] = {"s1/episode_0": "a", "episode_0": "b"}
    make_take(synth.Spec(episode_id="kept"), session="s1")
    report = converter.inspect(make_take.archive, metadata=delivery)
    assert "episode_id.ambiguous" in synth.blocking_codes(report)
    assert report.takes[0].episode_id == "kept"


def test_one_key_naming_two_takes_is_not_an_ambiguous_key(make_take, delivery):
    # One key matching two takes gives both the same ID; the duplicate check reports that, not the resolver.
    delivery["episode_ids"] = {"episode_0": "shared"}
    make_take(synth.Spec(episode_id=None), session="s1")
    make_take(synth.Spec(episode_id="other"), session="s2")
    report = converter.inspect(make_take.archive, metadata=delivery)
    assert "episode_id.ambiguous" not in synth.codes(report)


def test_derived_id_is_stable_across_reruns(make_take, delivery):
    take = make_take(synth.Spec(episode_id=None))
    assert _inspect_one(take, delivery).episode_id == _inspect_one(take, delivery).episode_id


def test_derived_id_survives_moving_the_take(make_take, delivery, tmp_path):
    take = make_take(synth.Spec(episode_id=None), session="s1")
    before = _inspect_one(take, delivery).episode_id
    moved = tmp_path / "somewhere" / "else" / "renamed_take"
    moved.parent.mkdir(parents=True)
    shutil.copytree(take, moved)
    after = _inspect_one(moved, delivery)
    assert after.episode_id == before
    assert after.episode_id_origin == "derived"


def test_derived_id_differs_when_content_differs(make_take, delivery):
    a = _inspect_one(make_take(synth.Spec(episode_id=None, frames=12), session="s1"), delivery)
    b = _inspect_one(make_take(synth.Spec(episode_id=None, frames=14), session="s2"), delivery)
    assert a.source_hashes["tree"] != b.source_hashes["tree"]
    assert a.episode_id != b.episode_id


def test_two_different_takes_without_ids_in_one_batch_get_different_ids(make_take, out_dir, delivery, labels_path):
    specs = [(synth.Spec(episode_id=None, frames=12), "s1"), (synth.Spec(episode_id=None, frames=14), "s2")]
    for spec, session in specs:
        make_take(spec, session=session)
    _label(labels_path, delivery, make_take, *specs)
    report = converter.convert(make_take.archive, out_dir, metadata=delivery)
    assert report.ok, synth.blocking_codes(report)
    ids = sorted(t.episode_id for t in report.takes)
    assert len(set(ids)) == 2
    assert sorted(synth.read_episodes(out_dir / "shard-0000").column("episode_id").to_pylist()) == ids


def _identical_takes(make_take, delivery, labels_path):
    first = make_take(synth.Spec(episode_id=None), session="s1")
    second = make_take(synth.Spec(episode_id=None), session="s2")
    _label(labels_path, delivery, make_take, (synth.Spec(episode_id=None), "s1"))
    assert _inspect_one(first, delivery).episode_id == _inspect_one(second, delivery).episode_id


def test_identical_takes_without_ids_get_one_derived_id_in_inspect(make_take, delivery, labels_path):
    _identical_takes(make_take, delivery, labels_path)
    report = converter.inspect(make_take.archive, metadata=delivery)
    assert len({t.episode_id for t in report.takes}) == 1
    assert {t.episode_id_origin for t in report.takes} == {"derived"}


def test_identical_takes_without_ids_are_duplicates_in_convert_and_nothing_is_written(
    make_take, out_dir, delivery, labels_path
):
    _identical_takes(make_take, delivery, labels_path)
    report = converter.convert(make_take.archive, out_dir, metadata=delivery)
    assert not report.ok
    assert "episode_id.duplicate" in synth.blocking_codes(report)
    assert [t.ok for t in report.takes] == [False, False]
    assert not out_dir.exists()
    assert synth.leftovers(out_dir.parent) == []


def test_origin_is_in_the_report_json(make_take, delivery, labels_path):
    specs = [(synth.Spec(episode_id="kept"), "s1"), (synth.Spec(episode_id=None, frames=14), "s2")]
    for spec, session in specs:
        make_take(spec, session=session)
    _label(labels_path, delivery, make_take, *specs)
    report = converter.inspect(make_take.archive, metadata=delivery)
    origins = {t["episode_id_origin"] for t in json.loads(report.to_json())["takes"]}
    assert origins == {"recorded", "derived"}
    assert report.ok


def test_convert_records_origins_in_delivery_json_and_verify_accepts_them(make_take, out_dir, delivery, labels_path):
    delivery["episode_ids"] = {"s3/episode_0": "supplied-id"}
    specs = [
        (synth.Spec(episode_id="kept", frames=12), "s1"),
        (synth.Spec(episode_id=None, frames=14), "s2"),
        (synth.Spec(episode_id=None, frames=16), "s3"),
    ]
    for spec, session in specs:
        make_take(spec, session=session)
    _label(labels_path, delivery, make_take, *specs)
    report = converter.convert(make_take.archive, out_dir, metadata=delivery)
    assert report.ok, synth.blocking_codes(report)
    record = json.loads((out_dir / "delivery.json").read_text())
    origins = {t["episode_id"]: t["episode_id_origin"] for t in record["takes"]}
    assert sorted(origins.values()) == ["derived", "recorded", "supplied"]
    assert origins["kept"] == "recorded"
    assert origins["supplied-id"] == "supplied"
    assert record["policy"]["supplied_episode_ids"] == 1
    assert sorted(synth.read_episodes(out_dir / "shard-0000").column("episode_id").to_pylist()) == sorted(origins)
    verified = converter.validate(out_dir, source=make_take.archive)
    assert verified.ok, synth.codes(verified)


def test_verify_reproduces_a_derived_id_after_the_source_moves(make_take, out_dir, delivery, labels_path, tmp_path):
    take = make_take(synth.Spec(episode_id=None))
    _label(labels_path, delivery, make_take, (synth.Spec(episode_id=None), "session"))
    assert converter.convert(take, out_dir, metadata=delivery).ok
    moved = tmp_path / "moved" / "renamed_session"  # the session files are inputs too, so move the whole session
    moved.parent.mkdir(parents=True)
    shutil.copytree(take.parent, moved)
    verified = converter.validate(out_dir, source=moved / take.name)
    assert verified.ok, synth.codes(verified)


@pytest.mark.parametrize(
    "bad",
    [["a"], "a", {"": "x"}, {"a": ""}, {"a": 3}, {"a": None}, {3: "x"}],
    ids=["list", "string", "empty_key", "empty_value", "int_value", "null_value", "int_key"],
)
def test_invalid_episode_ids_are_rejected(delivery, bad):
    delivery["episode_ids"] = bad
    with pytest.raises(ValueError, match="episode_ids"):
        meta.load(delivery)


def test_invalid_episode_ids_in_a_delivery_yaml_are_rejected(labels_path, tmp_path):
    path = tmp_path / "delivery.yaml"
    path.write_text(yaml.safe_dump(synth.delivery_dict(labels_path, episode_ids={"a/episode_0": ""})))
    with pytest.raises(ValueError, match="episode_ids"):
        meta.load(path)


def test_episode_ids_are_optional_and_counted_in_the_policy(delivery):
    assert meta.load(delivery).episode_ids == {}
    assert meta.load(delivery).policy()["supplied_episode_ids"] == 0
    delivery["episode_ids"] = {"a": "x", "b": "y"}
    assert meta.load(delivery).policy()["supplied_episode_ids"] == 2
