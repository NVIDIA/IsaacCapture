# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualified timing, continuity, ordering, cameras and format: what a take must carry before conversion."""

import pytest
import synth

import egocap_to_human1m as converter


def _blocked(report, out_dir, *codes):
    assert not report.ok
    assert set(codes) <= synth.blocking_codes(report), synth.codes(report)
    assert not out_dir.exists() and synth.leftovers(out_dir.parent) == []


def _convert(take, out, delivery):
    return converter.convert(take, out, metadata=delivery)


@pytest.mark.parametrize("source", ["manus_glove", "pico_controller", "left_cam", "head_camera"])
def test_unqualified_timing_blocks_unless_accepted(make_take, out_dir, delivery, source):
    take = make_take(synth.Spec(unqualified=(source,)))
    report = _convert(take, out_dir, delivery)
    _blocked(report, out_dir, "timing.unqualified")
    assert report.takes[0].findings[-1].detail["source"] == source
    delivery["clock"]["accept_unqualified"] = [source]
    accepted = _convert(take, out_dir, delivery)
    assert accepted.ok
    assert accepted.policy["accepted_unqualified_timing"] == [source]


def test_timing_attribute_must_be_literally_true(make_take, out_dir, delivery):
    take = make_take(synth.Spec(attrs={"timing": {"event_time": {"manus_glove": {"qualified": "yes"}}}}))
    _blocked(_convert(take, out_dir, delivery), out_dir, "timing.unqualified")


def test_accepted_unqualified_camera_is_reported_as_such(make_take, out_dir, delivery):
    delivery["clock"]["accept_unqualified"] = ["left_cam"]
    report = _convert(make_take(synth.Spec(unqualified=("left_cam",))), out_dir, delivery)
    assert report.ok
    corr = report.takes[0].streams["correspondence"]
    assert corr["left_cam"]["timing"] == "accepted_unqualified"
    assert corr["head_camera"]["timing"] == "qualified"


def _continuity_missing(report):
    return [f for f in report.takes[0].findings if f.code == "continuity.missing"]


@pytest.mark.parametrize("mode", ["missing", "unknown"])
def test_missing_continuity_is_a_warning_and_assumes_no_restart(make_take, out_dir, delivery, mode):
    report = _convert(make_take(synth.Spec(continuity=mode)), out_dir, delivery)
    assert report.ok and "continuity.missing" not in synth.blocking_codes(report)
    found = _continuity_missing(report)
    assert {f.detail["source"] for f in found} == {"pico_controller", "manus_glove"}
    assert all(f.severity == "warning" and not f.blocking for f in found)
    assert "continuity.accepted" not in synth.codes(report)


def test_explicitly_accepted_continuity_is_still_reported_as_accepted(make_take, out_dir, delivery):
    delivery["clock"]["accept_missing_continuity"] = ["pico_controller", "manus_glove"]
    report = _convert(make_take(synth.Spec(continuity="missing")), out_dir, delivery)
    assert report.ok
    assert {f.code for f in report.takes[0].findings} >= {"continuity.accepted"}


def test_missing_continuity_does_not_hide_a_source_sequence_restart(make_take, out_dir, delivery):
    spec = synth.Spec(continuity="missing", sequence_reset=("manus_glove", 13))
    report = _convert(make_take(spec), out_dir, delivery)
    assert not report.ok and "align.sequence" in synth.blocking_codes(report), synth.codes(report)
    assert _continuity_missing(report)


def test_manifest_is_matched_by_episode_id_not_by_slot(make_take, out_dir, delivery):
    take = make_take(synth.Spec(episode_id="ep-A"), episode="episode_0")
    other = take.parent / ".recording" / "episode_0.json"
    other.write_text(other.read_text().replace("ep-A", "someone-else"))
    report = _convert(take, out_dir, delivery)
    assert report.ok and len(_continuity_missing(report)) == 2


def test_break_crossed_by_a_bracket_blocks_even_when_short(make_take, out_dir, delivery):
    # With a quarter-period phase every exposure sits between two samples; exposure 4 is bracketed by samples 19 and 20.
    spec = synth.Spec(track_phase=1 / 240, breaks={"pico_controller": [20]})
    take = make_take(spec)
    report = _convert(take, out_dir, delivery)
    _blocked(report, out_dir, "align.reset")
    finding = next(f for f in report.takes[0].findings if f.code == "align.reset")
    assert finding.detail == {"source": "pico_controller", "row": 20}


def test_break_not_inside_any_bracket_is_accepted_and_sequence_may_restart_there(make_take, out_dir, delivery):
    # Exposures coincide with the even samples, so a restart at sample 14 sits between no pair of bracketing samples.
    spec = synth.Spec(breaks={"manus_glove": [14]}, sequence_reset=("manus_glove", 14))
    assert _convert(make_take(spec), out_dir, delivery).ok


def test_break_right_after_an_exactly_coincident_sample_is_not_crossed(make_take, out_dir, delivery):
    spec = synth.Spec(breaks={"manus_glove": [13]}, sequence_reset=("manus_glove", 13))
    assert _convert(make_take(spec), out_dir, delivery).ok


def test_sequence_restart_without_a_break_blocks(make_take, out_dir, delivery):
    take = make_take(synth.Spec(sequence_reset=("manus_glove", 13)))
    _blocked(_convert(take, out_dir, delivery), out_dir, "align.sequence")


def test_decreasing_sequence_blocks_even_with_a_break_elsewhere(make_take, out_dir, delivery):
    take = make_take(synth.Spec(sequence_decrease=("pico_controller", 13), breaks={"pico_controller": [30]}))
    _blocked(_convert(take, out_dir, delivery), out_dir, "align.sequence")


def test_negative_sequence_values_are_unknown_not_decreasing(make_take, out_dir, delivery):
    take = make_take(synth.Spec(attrs={}))
    import zarr

    group = zarr.open_group(str(take), mode="r+")
    seq = group["manus_glove"]["source_sequence"]
    values = seq[...]
    values[10:12] = -1
    seq[...] = values
    assert _convert(take, out_dir, delivery).ok


def test_duplicate_reference_times_block(make_take, out_dir, delivery):
    _blocked(_convert(make_take(synth.Spec(duplicate_ref_time=4)), out_dir, delivery), out_dir, "align.duplicate")


def test_reversed_secondary_camera_times_block(make_take, out_dir, delivery):
    report = _convert(make_take(synth.Spec(reverse_wrist_at=4)), out_dir, delivery)
    _blocked(report, out_dir, "align.order")
    assert any(f.detail.get("source") == "left_cam" for f in report.takes[0].findings if f.code == "align.order")


def test_tracking_times_must_increase_strictly(make_take, out_dir, delivery):
    import zarr

    take = make_take()
    arr = zarr.open_group(str(take), mode="r+")["pico_controller"]["capture_time"]
    values = arr[...]
    values[7] = values[6]
    arr[...] = values
    _blocked(_convert(take, out_dir, delivery), out_dir, "align.duplicate")


def test_zarr_v2_take_is_unsupported(make_take, out_dir, delivery):
    take = make_take(synth.Spec(zarr_format=2))
    assert (take / ".zgroup").exists()
    for report in (converter.inspect(take, metadata=delivery), _convert(take, out_dir, delivery)):
        assert "source.unsupported_format" in synth.blocking_codes(report)
    assert not out_dir.exists()


def test_expected_camera_without_mp4_blocks(make_take, out_dir, delivery):
    take = make_take(synth.Spec(no_mp4=("left_cam",)))
    report = _convert(take, out_dir, delivery)
    _blocked(report, out_dir, "source.camera_missing")
    assert "MP4" in next(f.message for f in report.takes[0].findings if f.code == "source.camera_missing")


@pytest.mark.parametrize("declared", [True, False])
def test_expected_camera_without_stream_blocks(make_take, out_dir, delivery, declared):
    take = make_take(synth.Spec(cameras=("head_camera",)))
    if not declared:
        delivery["cameras"].pop("views")  # the session's camera_roles.json still names the wrist camera
    report = _convert(take, out_dir, delivery)
    _blocked(report, out_dir, "source.camera_missing")
    assert "no recorded stream" in next(
        f.message for f in report.takes[0].findings if f.code == "source.camera_missing"
    )


def test_roles_define_expected_cameras_without_views(make_take, out_dir, delivery):
    delivery["cameras"].pop("views")
    report = _convert(make_take(), out_dir, delivery)
    assert report.ok
    assert set(synth.videos(out_dir / "shard-0000")) == {"observation.images.main", "observation.images.wrist_left"}


def test_wrong_binding_blocks(make_take, out_dir, delivery):
    delivery["cameras"]["views"] = {"head_camera": "wrist_left", "left_cam": "main"}
    report = _convert(make_take(), out_dir, delivery)
    _blocked(report, out_dir, "evidence.missing")
    assert any("binding" in f.message for f in report.takes[0].findings)


def test_two_cameras_with_one_video_id_block(make_take, out_dir, delivery):
    delivery["cameras"]["views"] = {"head_camera": "main", "left_cam": "main"}
    _blocked(_convert(make_take(), out_dir, delivery), out_dir, "evidence.missing")


def test_unexpected_recorded_camera_is_a_warning_and_not_delivered(make_take, out_dir, delivery):
    delivery["cameras"]["views"] = {"head_camera": "main"}
    report = _convert(make_take(), out_dir, delivery)
    assert report.ok
    assert "source.camera_unexpected" in synth.codes(report)
    assert set(synth.videos(out_dir / "shard-0000")) == {"observation.images.main"}


def test_duplicate_episode_ids_block_the_batch(make_take, out_dir, delivery):
    make_take(synth.Spec(episode_id="same"), session="s1")
    make_take(synth.Spec(episode_id="same"), session="s2")
    report = _convert(make_take.archive, out_dir, delivery)
    _blocked(report, out_dir, "episode_id.duplicate")
    assert [t.ok for t in report.takes] == [False, False]


def test_take_without_recorded_episode_id_no_longer_stops_at_the_id(make_take, out_dir, delivery):
    make_take(synth.Spec(episode_id="kept"), session="s1")
    make_take(synth.Spec(episode_id=None, frames=14), session="s2")
    report = _convert(make_take.archive, out_dir, delivery)
    assert "episode_id.missing" not in synth.codes(report)
    assert sorted(t.episode_id_origin for t in report.takes) == ["derived", "recorded"]


def test_continuity_manifest_is_listed_as_an_input_hash(take, delivery):
    t = converter.inspect(take, metadata=delivery).takes[0]
    assert any(k.startswith("session:") and k.endswith("episode_0.json") for k in t.source_hashes)
