# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Missing hand evidence delivers the geometry as unavailable and keeps the glove stream; takes publish one by one."""

import json
import shutil
import sys
import warnings

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import synth
import zarr

import egocap_to_human1m as converter

LEFT = ("observation.state.hand_left_cam", "observation.state.hand_left_cam_rotation")
RIGHT = ("observation.state.hand_right_cam", "observation.state.hand_right_cam_rotation")
EXTENSION = "extensions/native_glove/v1/samples.parquet"
GLOVE = "manus_glove"


def _convert(take, out, delivery):
    return converter.convert(take, out, metadata=delivery)


@pytest.fixture
def bare(delivery):
    """A delivery that supplies neither controller_T_glove nor joint_basis."""
    delivery["transforms"].pop("controller_T_glove")
    delivery["transforms"].pop("joint_basis")
    return delivery


def _unavailable(report):
    return sorted(f.detail["evidence"] for f in report.takes[0].findings if f.code == "evidence.unavailable")


def _source(take, name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(zarr.open_group(str(take), mode="r")[GLOVE][name][:])


def _drop_validity(take, *sides):
    synth.set_writable(take.parent)
    for side in sides:
        shutil.rmtree(take / GLOVE / f"{side}_hand_joint_valid")


# --- a take with no controller_T_glove, joint_basis or joint validity ----------------------------------------------


@pytest.fixture
def bare_take(make_take, bare):
    return make_take(synth.Spec(legacy_glove=True))


@pytest.fixture
def converted(bare_take, bare, out_dir):
    report = _convert(bare_take, out_dir, bare)
    assert report.ok, synth.blocking_codes(report)
    return report


def test_a_take_with_no_hand_evidence_converts_with_a_warning_per_missing_input(converted):
    assert _unavailable(converted) == [
        "controller_to_glove_offsets",
        "joint_basis",
        "left_hand_joint_valid",
        "right_hand_joint_valid",
    ]
    assert {f.severity for f in converted.takes[0].findings if f.code == "evidence.unavailable"} == {"warning"}
    assert not {"evidence.missing", "source.legacy_glove"} & synth.codes(converted)


def test_the_geometry_is_unavailable_and_nothing_stands_in_for_it(converted, out_dir):
    shard = out_dir / "shard-0000"
    assert synth.read_episodes(shard).column("unavailable_fields").to_pylist() == [sorted((*LEFT, *RIGHT))]
    data = synth.read_data(shard)
    for name in (*LEFT, *RIGHT):
        assert data.column(name).null_count == data.num_rows, name


def test_the_label_fields_follow_the_delivery_not_the_missing_geometry(converted, out_dir):
    data = synth.read_data(out_dir / "shard-0000")
    for name in ("left_hand_mask", "right_hand_mask", "left_hand_confidence", "right_hand_confidence"):
        assert data.column(name).null_count == 0, name
    assert set(data.column("left_hand_mask").to_pylist()) == {1}
    assert data.column("left_hand_confidence").to_pylist() == [pytest.approx(0.9)] * data.num_rows


def test_declaring_the_hand_labels_unavailable_adds_them_to_the_declaration(make_take, bare, out_dir):
    take = make_take(synth.Spec(legacy_glove=True))
    bare["hands"] = {"evidence": "unavailable"}
    assert _convert(take, out_dir, bare).ok
    declared = synth.read_episodes(out_dir / "shard-0000").column("unavailable_fields").to_pylist()[0]
    assert set(declared) == {
        *LEFT,
        *RIGHT,
        "left_hand_mask",
        "right_hand_mask",
        "left_hand_confidence",
        "right_hand_confidence",
    }


def test_the_native_glove_extension_equals_the_source_row_for_row(bare_take, converted, out_dir):
    table = pq.read_table(out_dir / "shard-0000" / EXTENSION)
    rows = len(_source(bare_take, "capture_time"))
    assert table.num_rows == rows
    assert table["episode_index"].to_pylist() == [0] * rows
    assert table["sample_index"].to_pylist() == list(range(rows))
    assert np.array_equal(table["capture_time"].to_numpy(), _source(bare_take, "capture_time"))
    for side in ("left", "right"):
        poses = np.asarray(table[f"{side}_hand_pose"].to_pylist(), dtype=np.float64)
        assert np.array_equal(poses, _source(bare_take, f"{side}_hand_pose").reshape(rows, -1))
        assert table[f"{side}_hand_joint_valid"].null_count == rows  # never recorded: null, not invented


def test_info_declares_the_extension(converted, out_dir):
    info = json.loads((out_dir / "shard-0000" / "meta" / "info.json").read_text())
    assert info["isaac_capture_extensions"]["native_glove"] == 1  # next to the writer's availability extension
    record = json.loads((out_dir / "delivery.json").read_text())
    assert f"shard-0000/{EXTENSION}" in record["outputs"]


def test_validate_accepts_the_delivery_with_and_without_the_source(bare_take, converted, out_dir):
    assert converter.validate(out_dir).ok
    report = converter.validate(out_dir, source=bare_take)
    assert report.ok, synth.codes(report)


def test_validate_rejects_a_tampered_extension(bare_take, converted, out_dir, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(out_dir, copy)
    path = copy / "shard-0000" / EXTENSION
    table = pq.read_table(path)
    times = table["capture_time"].to_numpy().copy()
    times[0] += 1.0
    table = table.set_column(table.schema.get_field_index("capture_time"), "capture_time", pa.array(times))
    pq.write_table(table, path)
    report = converter.validate(copy, source=bare_take)
    assert not report.ok
    assert "verify.native_glove" in synth.blocking_codes(report)


def test_validate_rejects_a_missing_extension_and_an_undeclared_one(bare_take, converted, out_dir, tmp_path):
    missing = tmp_path / "missing"
    shutil.copytree(out_dir, missing)
    (missing / "shard-0000" / EXTENSION).unlink()
    assert "verify.native_glove" in synth.blocking_codes(converter.validate(missing, source=bare_take))
    undeclared = tmp_path / "undeclared"
    shutil.copytree(out_dir, undeclared)
    info_path = undeclared / "shard-0000" / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info.pop("isaac_capture_extensions")
    info_path.write_text(json.dumps(info))
    assert "verify.native_glove" in synth.blocking_codes(converter.validate(undeclared))


# --- partial evidence -----------------------------------------------------------------------------------------------


def test_a_complete_take_has_no_extension_and_no_declaration(make_take, delivery, out_dir):
    assert _convert(make_take(), out_dir, delivery).ok
    shard = out_dir / "shard-0000"
    assert not (shard / EXTENSION).exists()
    assert "isaac_capture_extensions" not in json.loads((shard / "meta" / "info.json").read_text())
    assert "unavailable_fields" not in synth.read_episodes(shard).column_names


def test_one_hand_without_recorded_validity_loses_only_its_own_geometry(make_take, delivery, out_dir):
    take = make_take()
    _drop_validity(take, "left")
    report = _convert(take, out_dir, delivery)
    assert report.ok, synth.blocking_codes(report)
    assert _unavailable(report) == ["left_hand_joint_valid"]
    shard = out_dir / "shard-0000"
    assert synth.read_episodes(shard).column("unavailable_fields").to_pylist() == [sorted(LEFT)]
    data = synth.read_data(shard)
    assert all(data.column(n).null_count == data.num_rows for n in LEFT)
    assert all(data.column(n).null_count == 0 for n in RIGHT)
    table = pq.read_table(shard / EXTENSION)  # the raw stream of both hands is kept
    assert table["left_hand_joint_valid"].null_count == table.num_rows
    assert table["right_hand_joint_valid"].null_count == 0


def test_missing_controller_offsets_alone_make_both_hands_unavailable(make_take, delivery, out_dir):
    delivery["transforms"].pop("controller_T_glove")
    report = _convert(make_take(), out_dir, delivery)
    assert report.ok, synth.blocking_codes(report)
    assert _unavailable(report) == ["controller_to_glove_offsets"]
    declared = synth.read_episodes(out_dir / "shard-0000").column("unavailable_fields").to_pylist()
    assert declared == [sorted((*LEFT, *RIGHT))]


def test_missing_joint_basis_alone_makes_both_hands_unavailable(make_take, delivery, out_dir):
    delivery["transforms"].pop("joint_basis")
    report = _convert(make_take(), out_dir, delivery)
    assert report.ok, synth.blocking_codes(report)
    assert _unavailable(report) == ["joint_basis"]


def test_a_missing_head_pose_still_blocks(make_take, bare, out_dir):
    report = _convert(make_take(synth.Spec(legacy_glove=True, identity_head_row=4)), out_dir, bare)
    assert not report.ok
    assert "evidence.missing" in synth.blocking_codes(report)
    assert not out_dir.exists()


# --- takes publish independently ------------------------------------------------------------------------------------


def _batch(make_take, **extra):
    """A complete take, one with no hand evidence, and (by ``extra``) corrupt siblings."""
    make_take(synth.Spec(episode_id="complete"), session="s1")
    make_take(synth.Spec(episode_id="incomplete", legacy_glove=True, frames=14), session="s2")
    for index, (name, spec) in enumerate(extra.items(), start=3):
        make_take(spec, session=f"s{index}")
        extra[name] = f"s{index}"
    return extra


def _published_ids(out_dir):
    ids = []
    for shard in sorted(out_dir.glob("shard-*")):
        ids += synth.read_episodes(shard).column("episode_id").to_pylist()
    return sorted(ids)


def test_the_complete_and_incomplete_takes_publish_and_the_corrupt_sibling_reports(make_take, out_dir, delivery):
    _batch(make_take, corrupt=synth.Spec(episode_id="corrupt", identity_head_row=4))
    report = _convert(make_take.archive, out_dir, delivery)
    assert _published_ids(out_dir) == ["complete", "incomplete"]
    by_id = {t.episode_id: t for t in report.takes}
    assert by_id["complete"].ok and by_id["incomplete"].ok and not by_id["corrupt"].ok
    assert "evidence.missing" in {f.code for f in by_id["corrupt"].findings if f.blocking}
    for good in ("complete", "incomplete"):
        assert not [f for f in by_id[good].findings if f.blocking], good
        assert "evidence.missing" not in {f.code for f in by_id[good].findings}
    assert "evidence.unavailable" in {f.code for f in by_id["incomplete"].findings}
    assert "evidence.unavailable" not in {f.code for f in by_id["complete"].findings}
    assert not [f for f in report.findings if f.blocking]
    assert synth.leftovers(out_dir.parent) == []


def test_different_declarations_do_not_share_a_shard(make_take, out_dir, delivery):
    _batch(make_take)
    assert _convert(make_take.archive, out_dir, delivery).ok
    declared = [
        d for shard in sorted(out_dir.glob("shard-*")) for d in _declared(shard)
    ]  # one shard declares the geometry unavailable, the other nothing
    assert sorted(len(d) for d in declared) == [0, 4]


def _declared(shard):
    table = synth.read_episodes(shard)
    return table.column("unavailable_fields").to_pylist() if "unavailable_fields" in table.column_names else [[]]


def test_the_published_takes_of_a_mixed_batch_validate(make_take, out_dir, delivery):
    _batch(make_take, corrupt=synth.Spec(episode_id="corrupt", identity_head_row=4))
    _convert(make_take.archive, out_dir, delivery)
    good = [make_take.archive / "s1" / "episode_0", make_take.archive / "s2" / "episode_0"]
    report = converter.validate(out_dir, source=good)
    assert report.ok, synth.codes(report)


def test_several_corrupt_siblings_each_report_their_own_findings(make_take, out_dir, delivery):
    _batch(
        make_take,
        head=synth.Spec(episode_id="bad-head", identity_head_row=4),
        frames=synth.Spec(episode_id="bad-frames", video_extra_frames=2),
    )
    report = _convert(make_take.archive, out_dir, delivery)
    assert _published_ids(out_dir) == ["complete", "incomplete"]
    by_id = {t.episode_id: {f.code for f in t.findings if f.blocking} for t in report.takes}
    assert "evidence.missing" in by_id["bad-head"] and "source.frame_count" not in by_id["bad-head"]
    assert "source.frame_count" in by_id["bad-frames"] and "evidence.missing" not in by_id["bad-frames"]
    assert by_id["complete"] == set() and by_id["incomplete"] == set()


def test_nothing_is_published_when_every_take_fails(make_take, out_dir, delivery):
    make_take(synth.Spec(episode_id="a", identity_head_row=4), session="s1")
    make_take(synth.Spec(episode_id="b", video_extra_frames=2), session="s2")
    before = synth.sha_tree(make_take.archive)
    report = _convert(make_take.archive, out_dir, delivery)
    assert not report.ok and all(not t.ok for t in report.takes)
    assert not out_dir.exists() and synth.leftovers(out_dir.parent) == []
    assert synth.sha_tree(make_take.archive) == before


def _convert_module():
    return sys.modules["egocap_to_human1m.convert"]  # the package attribute of that name is the function


def test_a_take_that_fails_while_writing_costs_its_shard_mates_nothing(make_take, out_dir, delivery, monkeypatch):
    make_take(synth.Spec(episode_id="fine"), session="s1")
    make_take(synth.Spec(episode_id="doomed", frames=12), session="s2")
    module = _convert_module()
    real = module._write_take

    def write(shard, item, *args):
        if item.episode_id == "doomed":
            raise RuntimeError("injected write failure")
        return real(shard, item, *args)

    monkeypatch.setattr(module, "_write_take", write)
    report = _convert(make_take.archive, out_dir, delivery)
    assert _published_ids(out_dir) == ["fine"]
    by_id = {t.episode_id: t for t in report.takes}
    assert by_id["fine"].ok and not by_id["doomed"].ok
    failed = [f for f in by_id["doomed"].findings if f.code == "convert.failed"]
    assert failed and "injected write failure" in failed[0].message
    assert not [f for f in by_id["fine"].findings if f.code == "convert.failed"]
    assert synth.leftovers(out_dir.parent) == []


def test_nothing_is_published_when_every_write_fails(make_take, out_dir, delivery, monkeypatch):
    make_take(synth.Spec(episode_id="a"), session="s1")
    make_take(synth.Spec(episode_id="b"), session="s2")

    def write(*_args):
        raise RuntimeError("injected write failure")

    monkeypatch.setattr(_convert_module(), "_write_take", write)
    report = _convert(make_take.archive, out_dir, delivery)
    assert not report.ok
    assert not out_dir.exists() and synth.leftovers(out_dir.parent) == []
    assert all(any(f.code == "convert.failed" for f in t.findings) for t in report.takes)
