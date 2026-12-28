# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest
import synth
from scipy.spatial.transform import Rotation

import egocap_to_human1m as converter


def _convert(take, out, delivery):
    return converter.convert(take, out, metadata=delivery)


def test_convert_end_to_end_read_only_source(make_take, out_dir, delivery):
    take = make_take(synth.Spec(frames=12))
    before = synth.sha_tree(make_take.archive)
    synth.set_read_only(make_take.archive)
    report = _convert(take, out_dir, delivery)
    assert report.ok, [(f.code, f.message) for t in report.takes for f in t.findings] + [
        (f.code, f.message) for f in report.findings
    ]
    assert synth.sha_tree(make_take.archive) == before
    assert synth.leftovers(out_dir.parent) == []
    assert out_dir.is_dir()
    shard = out_dir / "shard-0000"
    assert shard.is_dir() and (out_dir / "delivery.json").is_file()

    info = synth.read_info(shard)
    assert info["data_format_version"] == "v1.7.1"
    assert info["total_episodes"] == 1 and info["total_frames"] == 12
    data = synth.read_data(shard)
    assert data.num_rows == 12
    stamps = synth.column(data, "timestamp")
    assert stamps[0] == pytest.approx(0.0, abs=1e-6)
    assert np.all(np.diff(stamps) > 0)
    episodes = synth.read_episodes(shard)
    assert episodes.column("episode_id").to_pylist() == ["ep-0001"]
    assert episodes.column("length").to_pylist() == [12]

    vids = synth.videos(shard)
    assert set(vids) == {"observation.images.main", "observation.images.wrist_left"}
    sizes = {}
    for key, files in vids.items():
        facts = synth.ffprobe(files[0])
        assert facts["codec_name"] == "h264"
        assert int(facts["nb_read_frames"]) == 12
        sizes[key] = (facts["width"], facts["height"])
    assert sizes["observation.images.main"] == (64, 48)
    assert sizes["observation.images.wrist_left"] == (80, 60)

    record = json.loads((out_dir / "delivery.json").read_text())
    assert record["ok"] is True
    assert record["episodes"]["ep-0001"]["shard"] == "shard-0000"
    assert record["takes"][0]["source_hashes"]["tree"]
    assert record["delivery_metadata"]["delivery"]["id"] == "batch-test"
    assert report.shards == [str(shard)]


def test_convert_delivers_ten_observation_fields(take, out_dir, delivery):
    assert _convert(take, out_dir, delivery).ok
    data = synth.read_data(out_dir / "shard-0000")
    names = set(data.column_names)
    for side in ("left", "right"):
        assert {f"observation.state.hand_{side}_cam", f"observation.state.hand_{side}_cam_rotation"} <= names
    assert {"observation.state.camera_position", "observation.state.camera_rotation"} <= names
    left = synth.column(data, "observation.state.hand_left_cam").reshape(12, -1)
    assert np.isfinite(left).all() and np.abs(left).sum() > 0


def test_convert_exact_samples_match_analytic_camera_pose(make_take, out_dir, delivery):
    take = make_take(synth.Spec(frames=12))  # tracking grid contains every exposure
    assert _convert(take, out_dir, delivery).ok
    data = synth.read_data(out_dir / "shard-0000")
    pos = synth.column(data, "observation.state.camera_position")
    quat = synth.column(data, "observation.state.camera_rotation")
    for i in (0, 5, 11):
        world = synth.head_pose(i / 30.0) @ synth.HEAD_T_CAMERA
        assert pos[i] == pytest.approx(world[:3, 3], abs=1e-5)
        got = Rotation.from_quat(quat[i]).as_matrix()
        assert got == pytest.approx(world[:3, :3], abs=1e-5)


def test_convert_refuses_existing_output(take, out_dir, delivery):
    out_dir.mkdir()
    with pytest.raises(FileExistsError):
        _convert(take, out_dir, delivery)


def test_convert_refuses_existing_staging(take, out_dir, delivery):
    (out_dir.parent / ".batch.partial").mkdir()
    with pytest.raises(FileExistsError):
        _convert(take, out_dir, delivery)
    assert not out_dir.exists()


def test_convert_rejects_wrong_metadata_version(take, out_dir, delivery):
    delivery["version"] = 2
    with pytest.raises(ValueError):
        _convert(take, out_dir, delivery)
    assert not out_dir.exists()


def test_convert_rejects_wrong_metadata_version_file(take, out_dir, tmp_path):
    path = tmp_path / "delivery.yaml"
    path.write_text("version: 7\n")
    with pytest.raises(ValueError):
        _convert(take, out_dir, path)


def test_convert_from_yaml_file(take, out_dir, tmp_path, delivery):
    import yaml

    path = tmp_path / "delivery.yaml"
    path.write_text(yaml.safe_dump(delivery))
    assert _convert(take, out_dir, path).ok
    assert out_dir.is_dir()


def test_convert_missing_metadata_none_raises(take, out_dir):
    with pytest.raises(ValueError):
        converter.convert(take, out_dir, metadata=None)  # type: ignore[arg-type]


def test_convert_parent_missing_raises(take, tmp_path, delivery):
    with pytest.raises(FileNotFoundError):
        _convert(take, tmp_path / "no" / "such" / "batch", delivery)


def test_all_invalid_hand_delivers_zero_sentinel(make_take, out_dir, delivery):
    take = make_take(synth.Spec(invalid_hand_side="right"))
    report = _convert(take, out_dir, delivery)
    assert report.ok
    data = synth.read_data(out_dir / "shard-0000")
    assert synth.column(data, "observation.state.hand_right_cam").sum() == 0
    assert np.abs(synth.column(data, "observation.state.hand_right_cam_rotation")).sum() == 0
    assert np.all(synth.column(data, "right_hand_mask") == 1.0)  # the label says visible; the glove failed
    assert np.all(synth.column(data, "right_hand_confidence") == 0.0)
    assert np.abs(synth.column(data, "observation.state.hand_left_cam")).sum() > 0
    warnings = [f for f in report.takes[0].findings if f.code == "hand.tracking_failed"]
    assert len(warnings) == 1 and warnings[0].severity == "warning" and warnings[0].detail["rows"] == 12


def test_tracked_hand_has_labelled_mask_and_confidence(make_take, out_dir, delivery):
    assert _convert(make_take(synth.Spec(left_confidence=0.75)), out_dir, delivery).ok
    data = synth.read_data(out_dir / "shard-0000")
    masks = [n for n in data.column_names if "left" in n and "mask" in n]
    confs = [n for n in data.column_names if "left" in n and "confidence" in n]
    assert masks and confs
    assert np.all(synth.column(data, masks[0]) == 1.0)
    assert np.allclose(synth.column(data, confs[0]), 0.75)


def test_trimmed_ends_reported_as_omissions(make_take, out_dir, delivery):
    take = make_take(synth.Spec(frames=14, track_start_frame=2, track_stop_frames=3, margin_s=0.0))
    report = _convert(take, out_dir, delivery)
    assert report.ok
    t = report.takes[0]
    assert t.frames == 9
    assert t.omissions and t.omissions[0]["frames"] == 5
    data = synth.read_data(out_dir / "shard-0000")
    assert data.num_rows == 9
    for files in synth.videos(out_dir / "shard-0000").values():
        assert int(synth.ffprobe(files[0])["nb_read_frames"]) == 9
    record = json.loads((out_dir / "delivery.json").read_text())
    assert record["takes"][0]["omissions"][0]["frames"] == 5
    # the first delivered row is source exposure 2: its camera pose is that of s = 2/30
    pos = synth.column(data, "observation.state.camera_position")
    expected = (synth.head_pose(2 / 30.0) @ synth.HEAD_T_CAMERA)[:3, 3]
    assert pos[0] == pytest.approx(expected, abs=1e-5)


def test_trimming_without_margin_also_trims_wrist_view_coverage(make_take, out_dir, delivery):
    take = make_take(synth.Spec(frames=12, wrist_frames=10))  # wrist camera stops early
    report = _convert(take, out_dir, delivery)
    assert report.ok
    assert report.takes[0].frames == 10
    assert report.takes[0].omissions[0]["frames"] == 2


@pytest.mark.parametrize(
    ("spec", "mutate", "code", "needle"),
    [
        pytest.param(
            synth.Spec(), "no_evidence", "evidence.missing", "hand_visibility_and_confidence", id="no_hand_evidence"
        ),
        pytest.param(synth.Spec(identity_head_row=5), None, "evidence.missing", "head_pose", id="identity_head_pose"),
        pytest.param(synth.Spec(partial_hand_row=5), None, "evidence.missing", "left_hand_joints", id="partial_hand"),
        pytest.param(synth.Spec(frames=24, gap=(0.2, 0.5)), None, "align.tracking", None, id="tracking_gap"),
        pytest.param(synth.Spec(drop_wrist_frame=5), None, "align.view", None, id="wrist_unmatched"),
        pytest.param(synth.Spec(duplicate_ref_time=4), None, "align.duplicate", None, id="duplicate_times"),
        pytest.param(synth.Spec(backward_ref_time=4), None, "align.order", None, id="backward_times"),
        pytest.param(synth.Spec(video_extra_frames=2), None, "source.frame_count", None, id="mp4_frame_count"),
        pytest.param(synth.Spec(attrs={"index_source": "x"}), None, "source.aligned", None, id="aligned_copy"),
    ],
)
def test_blocking_cases_leave_nothing_behind(make_take, out_dir, delivery, spec, mutate, code, needle):
    take = make_take(spec)
    if mutate == "no_evidence":
        delivery["hands"] = {}
    before = synth.sha_tree(make_take.archive)
    report = _convert(take, out_dir, delivery)
    assert not report.ok
    assert not out_dir.exists()
    assert synth.leftovers(out_dir.parent) == []
    assert code in synth.blocking_codes(report), synth.codes(report)
    if needle:
        messages = [f.message + str(f.detail) for t in report.takes for f in t.findings if f.code == code]
        assert any(needle in m for m in messages), messages
    assert synth.sha_tree(make_take.archive) == before


def test_one_blocked_take_is_left_out_and_the_others_publish(make_take, out_dir, delivery):
    make_take(synth.Spec(episode_id="good"), session="s", episode="episode_0")
    make_take(synth.Spec(episode_id="bad", identity_head_row=4), session="s", episode="episode_1")
    report = _convert(make_take.archive / "s", out_dir, delivery)
    assert not report.ok  # the report still says a take was blocked
    assert report.takes[0].ok and not report.takes[1].ok
    assert synth.read_episodes(out_dir / "shard-0000").column("episode_id").to_pylist() == ["good"]
    assert synth.leftovers(out_dir.parent) == []


def test_takes_with_different_camera_size_use_separate_shards(make_take, out_dir, delivery):
    make_take(synth.Spec(episode_id="a"), session="s1")
    make_take(synth.Spec(episode_id="b"), session="s2")
    make_take(synth.Spec(episode_id="c", head_size=(96, 72)), session="s3")
    report = _convert(make_take.archive, out_dir, delivery)
    assert report.ok
    shards = sorted(p.name for p in out_dir.glob("shard-*"))
    assert shards == ["shard-0000", "shard-0001"]
    assert synth.read_info(out_dir / "shard-0000")["total_episodes"] == 2
    assert synth.read_info(out_dir / "shard-0001")["total_episodes"] == 1
    record = json.loads((out_dir / "delivery.json").read_text())
    assert record["episodes"]["a"]["shard"] == record["episodes"]["b"]["shard"] == "shard-0000"
    assert record["episodes"]["c"]["shard"] == "shard-0001"
    key = "observation.images.main"
    assert synth.ffprobe(synth.videos(out_dir / "shard-0001")[key][0])["width"] == 96


def test_shard_max_episodes_splits(make_take, out_dir, delivery):
    delivery["shard"] = {"max_episodes": 1}
    make_take(synth.Spec(episode_id="a"), session="s", episode="episode_0")
    make_take(synth.Spec(episode_id="b"), session="s", episode="episode_1")
    assert _convert(make_take.archive / "s", out_dir, delivery).ok
    assert len(list(out_dir.glob("shard-*"))) == 2


def test_missing_calibration_is_null_with_backfill_warning(make_take, out_dir, delivery):
    take = make_take(synth.Spec(intrinsics=False))
    report = _convert(take, out_dir, delivery)
    assert report.ok
    assert "backfill.calibration" in synth.codes(report)


def test_published_only_by_rename(take, out_dir, delivery, monkeypatch):
    import os

    seen = {}
    real = os.rename

    def spy(src, dst, *a, **k):
        seen["src"], seen["dst"] = str(src), str(dst)
        seen["out_existed"] = out_dir.exists()
        seen["staged"] = (
            os.path.join(str(src), "delivery.json"),
            os.path.isfile(os.path.join(str(src), "delivery.json")),
        )
        return real(src, dst, *a, **k)

    monkeypatch.setattr(os, "rename", spy)
    assert _convert(take, out_dir, delivery).ok
    assert seen["out_existed"] is False
    assert seen["src"].endswith(".batch.partial") and seen["dst"] == str(out_dir)
    assert seen["staged"][1]
    assert not (out_dir.parent / ".batch.partial").exists()


def test_blocked_take_sharing_an_id_with_a_delivered_one_has_no_output_and_a_warning_is_recorded(
    make_take, out_dir, delivery
):
    make_take(synth.Spec(episode_id="same"), session="s", episode="episode_0")
    make_take(synth.Spec(episode_id="same", video_extra_frames=2), session="s", episode="episode_1")
    report = _convert(make_take.archive / "s", out_dir, delivery)
    good, bad = report.takes
    assert good.ok and not bad.ok
    assert good.output["shard"] == "shard-0000" and bad.output == {}
    (warning,) = [f for f in report.findings if f.code == "episode_id.collision"]
    assert warning.severity == "warning" and good.source in warning.message and bad.source in warning.message


def test_distinct_episode_ids_record_no_collision_warning(make_take, out_dir, delivery):
    make_take(synth.Spec(episode_id="a"), session="s", episode="episode_0")
    make_take(synth.Spec(episode_id="b"), session="s", episode="episode_1")
    report = _convert(make_take.archive / "s", out_dir, delivery)
    assert report.ok and not [f for f in report.findings if f.code == "episode_id.collision"]
