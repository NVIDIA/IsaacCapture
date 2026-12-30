# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# The late take of test_aligned_camera_lag.py with a wrist camera that stamps its pictures one frame later
# still than the head camera does: which wrist picture the aligner pairs with each head picture, with the
# session's camera latency measurement and without.

import json
import logging

import numpy as np
import pytest
import test_aligned_camera_lag as late
import zarr

from egocap.calibration.files import CAMERA_LATENCY, HEAD_EXTRINSICS, SESSION_CAMERA_ROLES
from egocap.recording.aligned_writer import LATENCY_ATTR, AlignedWriteError, NewerLayoutError
from egocap.recording.alignment import AlignmentError, align_episode

HEAD, WRIST, TRACKING = late.HEAD, late.WRIST, late.TRACKING
LAG_S, FRAMES, EXPOSED = late.LAG_S, late.FRAMES, late.EXPOSED
#: How much later than the head camera the wrist camera stamps a picture: one frame, so that paired on the
#: recorded times every head picture gets the wrist picture exposed a frame before the right one.
EXTRA_S = late.FRAME_S
#: The wrist picture exposed nearest a head picture is the one after it in number; the one the wrist camera's
#: late stamps make look nearest is the one of the same number, exposed a frame too early.
RIGHT, ONE_EARLY = 1, 0
#: What the measurement measured: figures that hold the display's lag, 20 ms here, which their difference loses.
MEASURED = {"head": LAG_S + 0.02, "wrist": LAG_S + EXTRA_S + 0.02}


def measurement(head=HEAD, wrist=WRIST, *, wrist_run="r1", wrist_uncertainty_s=0.001, **stated):
    return {
        "roles": {
            "ego": {"camera": head, "measured_s": MEASURED["head"], "uncertainty_s": 0.001, "run": "r1"},
            "wrist_left": {
                "camera": wrist,
                "measured_s": MEASURED["wrist"],
                "uncertainty_s": wrist_uncertainty_s,
                "run": wrist_run,
            },
        },
        **stated,
    }


def late_wrist_take():
    times, fields = late.late_take()
    times[WRIST] = times[WRIST] + EXTRA_S
    return times, fields


#: The camera in each role when the session was opened, as the session's own record states it.
ROLES = {"ego": HEAD, "wrist_left": WRIST, "wrist_right": None}


def write_session(root, *, latency=None, roles=ROLES, **kwargs):
    raw = late.write_session(root, **kwargs)
    if roles is not None:
        record = {"version": 1, "camera_roles": roles}
        (raw / SESSION_CAMERA_ROLES).write_text(json.dumps(record), encoding="utf-8")
    wrist = zarr.open_group(str(raw / "episode_0"), mode="r+")[WRIST]["capture_time"]
    wrist[:] = wrist[:] + EXTRA_S
    if isinstance(latency, bytes):
        (raw / CAMERA_LATENCY).write_bytes(latency)
    elif latency is not None:
        (raw / CAMERA_LATENCY).write_text(json.dumps(latency), encoding="utf-8")
    return raw


def wrist_pictures(aligned):
    """Which wrist picture each kept head picture was paired with, as how many frames on from its own number."""
    episode = late.aligned_episode(aligned)
    ahead = episode[WRIST]["aligned_frame_indices"][:] - np.flatnonzero(episode["valid_indices"][:])
    assert len(set(ahead.tolist())) == 1
    return int(ahead[0])


def latencies(aligned):
    return dict(late.aligned_episode(aligned).attrs).get(LATENCY_ATTR)


# --- the aligner itself ------------------------------------------------------------------------------------------


def test_a_camera_that_stamps_later_than_the_rest_is_paired_right_once_its_offset_is_taken_off():
    times, fields = late_wrist_take()
    without = align_episode(HEAD, times, late.CAMERAS, fields, late.RULES, camera_lag_s=LAG_S)
    offset = align_episode(
        HEAD, times, late.CAMERAS, fields, late.RULES, camera_lag_s=LAG_S, camera_offsets_s={WRIST: EXTRA_S}
    )
    kept = np.flatnonzero(without.valid_indices)
    assert np.array_equal(without.sources[WRIST].aligned_frame_indices, kept + ONE_EARLY)
    assert offset.valid_indices.all()
    assert np.array_equal(offset.sources[WRIST].aligned_frame_indices, np.arange(FRAMES) + RIGHT)
    assert offset.camera_offsets_s == {WRIST: EXTRA_S} and without.camera_offsets_s == {}
    # The index camera and the tracking are paired as before: the offset is the wrist camera's alone.
    assert np.array_equal(offset.valid_timestamps, EXPOSED)
    assert np.allclose(late.paired_with(offset)[0], EXPOSED - late.START, rtol=0, atol=1e-12)


def test_an_offset_of_the_index_camera_moves_the_kept_times_with_it():
    times, fields = late.late_take()
    result = align_episode(HEAD, times, late.CAMERAS, fields, late.RULES, camera_offsets_s={HEAD: LAG_S})
    assert result.valid_indices.any()
    assert np.array_equal(result.valid_timestamps, EXPOSED[result.valid_indices])


def test_an_offset_named_for_what_is_no_camera_of_the_episode_changes_nothing():
    times, fields = late.late_take()
    plain = align_episode(HEAD, times, late.CAMERAS, fields, late.RULES)
    named = align_episode(
        HEAD, times, late.CAMERAS, fields, late.RULES, camera_offsets_s={TRACKING: 0.5, "absent": float("nan")}
    )
    assert named.camera_offsets_s == {} and np.array_equal(named.valid_timestamps, plain.valid_timestamps)
    assert np.array_equal(late.paired_with(named)[0], late.paired_with(plain)[0])


@pytest.mark.parametrize("offset", [float("nan"), float("inf")])
def test_an_offset_that_is_not_a_finite_number_of_seconds_is_refused(offset):
    times, fields = late.late_take()
    with pytest.raises(AlignmentError, match="finite number of seconds"):
        align_episode(HEAD, times, late.CAMERAS, fields, late.RULES, camera_offsets_s={WRIST: offset})


# --- a recorded session ------------------------------------------------------------------------------------------


def test_a_session_with_the_headset_lag_and_the_measurement_pairs_each_camera_by_its_own_lag(tmp_path, caplog):
    record = late.extrinsics(camera_latency_s=LAG_S, tracking_latency_s=0.0, camera=HEAD)
    raw = write_session(tmp_path / "raw", head_extrinsics=record, latency=measurement())
    with caplog.at_level(logging.INFO, logger="isaaccapture.egocap"):
        result = late.align(raw, tmp_path / "aligned")
    assert result.camera_lag_s == LAG_S and result.camera_offsets_s == pytest.approx({WRIST: EXTRA_S})
    assert wrist_pictures(tmp_path / "aligned") == RIGHT
    # The head camera's lag is the headset calibration's: its own measured figure, 20 ms larger, is not used.
    assert np.array_equal(late.aligned_episode(tmp_path / "aligned")["valid_timestamps"][:], EXPOSED)
    assert latencies(tmp_path / "aligned") == pytest.approx(
        {"camera_lag": LAG_S, "camera_lag/wrist": LAG_S + EXTRA_S}
    )
    assert any(
        "taken off single cameras' times from camera_latency.json" in line for line in late.lag_lines(caplog)
    )
    assert (tmp_path / "aligned" / CAMERA_LATENCY).read_bytes() == (raw / CAMERA_LATENCY).read_bytes()


def test_the_same_session_without_the_measurement_pairs_the_wrist_camera_a_frame_off_as_before(tmp_path):
    record = late.extrinsics(camera_latency_s=LAG_S, tracking_latency_s=0.0)
    late.align(write_session(tmp_path / "raw", head_extrinsics=record), tmp_path / "aligned")
    assert wrist_pictures(tmp_path / "aligned") == ONE_EARLY
    assert latencies(tmp_path / "aligned") == {"camera_lag": LAG_S}


def test_a_session_with_the_measurement_and_no_headset_lag_offsets_the_wrist_camera_alone(tmp_path):
    raw = write_session(tmp_path / "raw", latency=measurement())
    result = late.align(raw, tmp_path / "aligned")
    assert result.camera_lag_s == 0.0
    assert wrist_pictures(tmp_path / "aligned") == RIGHT
    # Nothing came off the head camera, and the episode says so beside what came off the wrist camera.
    assert np.array_equal(late.aligned_episode(tmp_path / "aligned")["valid_timestamps"][:], EXPOSED + LAG_S)
    assert latencies(tmp_path / "aligned") == pytest.approx({"camera_lag": 0.0, "camera_lag/wrist": EXTRA_S})


@pytest.mark.parametrize(
    "latency",
    [
        b"{not json",
        measurement(head="another"),
        measurement(wrist_run="r2"),
        # Edited by hand past what a measurement installs: an uncertainty over the limit, and none stated.
        measurement(wrist_uncertainty_s=0.05),
        measurement(wrist_uncertainty_s=None),
        {"roles": {"wrist_left": {"camera": WRIST, "measured_s": 0.1, "run": "r1"}}},
    ],
)
def test_a_measurement_that_places_no_camera_against_this_takes_head_camera_changes_nothing(tmp_path, latency):
    late.align(write_session(tmp_path / "plain"), tmp_path / "plain_aligned")
    late.align(write_session(tmp_path / "raw", latency=latency), tmp_path / "aligned")
    assert latencies(tmp_path / "aligned") is None
    assert late.tree(tmp_path / "aligned", without=(CAMERA_LATENCY,)) == late.tree(tmp_path / "plain_aligned")


def test_a_measurement_from_before_the_roles_were_swapped_takes_nothing_off_the_head_camera_of_today(
    tmp_path, caplog
):
    # Measured while ``wrist`` was the head camera and ``head`` the left wrist: the file still says so, and
    # no stamped file made anybody measure again. Its difference must not come off this session's head camera.
    stale = measurement(head=WRIST, wrist=HEAD)
    raw = write_session(tmp_path / "raw", latency=stale)
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap"):
        assert late.align(raw, tmp_path / "aligned").camera_offsets_s == {}
    assert "this session recorded 'head' in that role" in caplog.text
    assert latencies(tmp_path / "aligned") is None
    late.align(write_session(tmp_path / "plain"), tmp_path / "plain_aligned")
    assert late.tree(tmp_path / "aligned", without=(CAMERA_LATENCY,)) == late.tree(tmp_path / "plain_aligned")


@pytest.mark.parametrize("roles", [None, {"ego": None, "wrist_left": WRIST}, {"ego": HEAD, "wrist_left": None}])
def test_a_session_whose_own_record_does_not_show_the_roles_as_measured_is_aligned_without_offsets(
    tmp_path, roles
):
    raw = write_session(tmp_path / "raw", latency=measurement(), roles=roles)
    assert late.align(raw, tmp_path / "aligned").camera_offsets_s == {}
    assert wrist_pictures(tmp_path / "aligned") == ONE_EARLY


def test_a_measurement_made_with_another_head_camera_than_the_headset_calibration_is_not_used(tmp_path):
    record = late.extrinsics(camera_latency_s=LAG_S, tracking_latency_s=0.0, camera="other_head")
    raw = write_session(tmp_path / "raw", head_extrinsics=record, latency=measurement())
    assert late.align(raw, tmp_path / "aligned").camera_offsets_s == {}
    assert latencies(tmp_path / "aligned") == {"camera_lag": LAG_S}


def test_a_measurement_beside_extrinsics_that_cannot_be_read_is_held_against_no_camera(tmp_path):
    raw = write_session(tmp_path / "raw", head_extrinsics=b"{not json", latency=measurement())
    assert late.align(raw, tmp_path / "aligned").camera_offsets_s == pytest.approx({WRIST: EXTRA_S})


def test_a_measurement_of_a_newer_layout_is_not_aligned_past_and_the_refusal_says_why(tmp_path):
    raw = write_session(tmp_path / "raw", latency=measurement(schema_version=2))
    with pytest.raises(NewerLayoutError) as refused:
        late.align(raw, tmp_path / "aligned")
    assert str(refused.value) == (
        "this session's camera_latency.json is written in layout 2, and this software reads up to layout 1: "
        "the take is not aligned, since the cameras' latencies are stated in that file; update the software to "
        "align it"
    )
    assert not (tmp_path / "aligned").exists()


@pytest.mark.parametrize("taken", ["camera_lag", "camera_lag/wrist"])
def test_a_take_whose_latencies_already_have_an_entry_of_the_aligners_is_refused(tmp_path, taken):
    raw = write_session(tmp_path / "raw", latency=measurement())
    zarr.open_group(str(raw / "episode_0"), mode="r+").attrs[LATENCY_ATTR] = {taken: 0.5}
    with pytest.raises(AlignedWriteError, match="already has a camera_lag entry"):
        late.align(raw, tmp_path / "aligned")
    assert not (tmp_path / "aligned").exists()


def test_the_extrinsics_file_is_still_the_only_thing_that_states_the_head_cameras_lag(tmp_path):
    # A file that names the head camera and states no lag: the measurement offsets the wrist from zero.
    record = late.extrinsics(camera=HEAD)
    raw = write_session(tmp_path / "raw", head_extrinsics=record, latency=measurement())
    assert late.align(raw, tmp_path / "aligned").camera_lag_s == 0.0
    assert (raw / HEAD_EXTRINSICS).is_file()
    assert latencies(tmp_path / "aligned") == pytest.approx({"camera_lag": 0.0, "camera_lag/wrist": EXTRA_S})
