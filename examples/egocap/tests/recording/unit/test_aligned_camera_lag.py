# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# A take whose cameras stamp every picture a known time after it was exposed, with a head that turns and
# moves at a steady rate, so the pose at any moment is known exactly: what the aligner pairs each picture
# with is read off the aligned poses, with the camera lag taken off and without.

import hashlib
import json
import logging

import numpy as np
import pytest
import yaml
import zarr
from scipy.spatial.transform import Rotation

from egocap.calibration.camera_lag import LATENCY_UNKNOWN
from egocap.calibration.files import HEAD_EXTRINSICS, OPENXR_POSES, POSE_SOURCE_KEY
from egocap.calibration.take import TakeError
from egocap.recording import aligned_writer
from egocap.recording.aligned_writer import (
    CAMERA_LAG_ENTRY,
    LATENCY_ATTR,
    AlignedWriteError,
    publish_aligned_episode,
    write_aligned_episode,
)
from egocap.recording.alignment import FRAME_FIELD_RULES, AlignmentError, align_episode

HEAD, WRIST, TRACKING = "head", "wrist", "pico_controller"
CAMERAS = [HEAD, WRIST]
RULES = {HEAD: {}, WRIST: {}, TRACKING: FRAME_FIELD_RULES["PicoTrackingFrame"]}
QUALIFIED = dict.fromkeys((HEAD, WRIST, TRACKING), True)
CONTINUITY = {name: {"scope": "clock_mapping", "identity": 0, "breaks": [], "known": True} for name in QUALIFIED}

#: Every time here is a whole number of 256ths of a second, so a lag or a latency goes onto a time and comes
#: off it again without rounding.
LAG_S = 0.0625
LATENCY_S = 0.03125
FRAME_S, TRACK_S = 1 / 32, 1 / 64
START = 1000.0
FRAMES = 48
TURN_DEG_S = 60.0
VELOCITY_M_S = np.array([0.4, -0.2, 0.1])
#: When each head-camera picture was exposed: between two tracking rows, so its pose has to be interpolated.
EXPOSED = START + 1 / 256 + np.arange(FRAMES) * FRAME_S
#: The wrist camera runs from before the head camera's first picture to after its last, out of step with it.
WRIST_EXPOSED = START - 5 / 256 + np.arange(FRAMES + 2) * FRAME_S
#: When each tracking row was true, from well before the first picture to well after the last.
TRACKED = START - 0.5 + np.arange(160) * TRACK_S


def head_pose_at(times):
    """Where the head was at ``times``: a steady turn about one axis and a straight line, which the aligner's
    slerp and linear interpolation reproduce exactly between rows."""
    elapsed = np.asarray(times) - START
    poses = np.tile(np.eye(4), (len(elapsed), 1, 1))
    turned = np.radians(elapsed * TURN_DEG_S)
    poses[:, :3, :3] = Rotation.from_rotvec(np.outer(turned, [0.0, 0.0, 1.0])).as_matrix()
    poses[:, :3, 3] = np.outer(elapsed, VELOCITY_M_S)
    return poses


def turned_deg(poses, others):
    """The angle between the rotations of two stacks of poses, row by row."""
    relative = Rotation.from_matrix(np.swapaxes(poses[:, :3, :3], 1, 2) @ others[:, :3, :3])
    return np.degrees(relative.magnitude())


def late_take(camera_lag_s=LAG_S, tracking_latency_s=0.0, tracked=TRACKED):
    """The take as recorded: both cameras stamp a picture ``camera_lag_s`` after its exposure, and the
    recorder takes ``tracking_latency_s`` off the tracking's times. The trigger holds the seconds since the
    start at the moment its row was true, so an aligned trigger says which moment a picture was paired with."""
    times = {
        HEAD: EXPOSED + camera_lag_s,
        WRIST: WRIST_EXPOSED + camera_lag_s,
        TRACKING: tracked - tracking_latency_s,
    }
    fields = {TRACKING: {"head_pose": head_pose_at(tracked), "left_trigger": tracked - START}}
    return times, fields


def paired_with(result):
    """The moment each kept picture was paired with, as seconds since the start, and the head pose there
    (None for a take that recorded no head pose)."""
    aligned = result.sources[TRACKING].interpolated
    return aligned["left_trigger"], aligned.get("head_pose")


# --- the aligner itself ------------------------------------------------------------------------------------------


def test_with_the_lag_taken_off_every_picture_is_paired_with_the_tracking_of_its_exposure():
    times, fields = late_take()
    result = align_episode(HEAD, times, CAMERAS, fields, RULES, camera_lag_s=LAG_S)
    assert result.valid_indices.all() and result.camera_lag_s == LAG_S
    # The kept times are the pictures' exposures: their recorded times less the lag, to the last bit.
    assert np.array_equal(result.valid_timestamps, EXPOSED)
    moment, pose = paired_with(result)
    assert np.allclose(moment, EXPOSED - START, rtol=0, atol=1e-12)
    assert np.allclose(pose, head_pose_at(EXPOSED), rtol=0, atol=1e-9)


def test_without_the_lag_the_same_take_is_paired_with_poses_from_exactly_the_lag_later():
    times, fields = late_take()
    result = align_episode(HEAD, times, CAMERAS, fields, RULES)
    assert result.valid_indices.all() and result.camera_lag_s == 0.0
    assert np.array_equal(result.valid_timestamps, EXPOSED + LAG_S)
    moment, pose = paired_with(result)
    # Each picture gets the head of a sixteenth of a second later: at 60 degrees a second, 3.75 degrees on.
    assert np.allclose(moment - (EXPOSED - START), LAG_S, rtol=0, atol=1e-12)
    assert np.allclose(turned_deg(head_pose_at(EXPOSED), pose), TURN_DEG_S * LAG_S, rtol=0, atol=1e-6)
    assert TURN_DEG_S * LAG_S == 3.75
    moved = pose[:, :3, 3] - head_pose_at(EXPOSED)[:, :3, 3]
    assert np.allclose(moved, VELOCITY_M_S * LAG_S, rtol=0, atol=1e-9)
    assert np.allclose(np.linalg.norm(moved, axis=1), 0.0286, rtol=0, atol=1e-4)


def test_pictures_stamped_early_are_paired_right_under_a_negative_lag():
    times, fields = late_take(camera_lag_s=-LAG_S)
    result = align_episode(HEAD, times, CAMERAS, fields, RULES, camera_lag_s=-LAG_S)
    assert np.array_equal(result.valid_timestamps, EXPOSED)
    assert np.allclose(paired_with(result)[1], head_pose_at(EXPOSED), rtol=0, atol=1e-9)


def test_one_lag_comes_off_every_camera_so_the_cameras_stay_paired_with_each_other_as_they_were():
    times, fields = late_take()
    with_lag = align_episode(HEAD, times, CAMERAS, fields, RULES, camera_lag_s=LAG_S)
    without = align_episode(HEAD, times, CAMERAS, fields, RULES)
    # The wrist picture exposed 2/256 s after a head picture is nearer than the one 6/256 s before it.
    expected = np.arange(FRAMES) + 1
    assert np.array_equal(with_lag.sources[WRIST].aligned_frame_indices, expected)
    assert np.array_equal(without.sources[WRIST].aligned_frame_indices, expected)
    assert np.array_equal(with_lag.sources[HEAD].aligned_frame_indices, np.arange(FRAMES))


def test_the_lag_decides_which_pictures_have_tracking_on_both_sides():
    # The tracking stops just after the last picture was exposed, which is before the last two were stamped.
    times, fields = late_take(tracked=TRACKED[TRACKED <= EXPOSED[-1] + TRACK_S])
    with_lag = align_episode(HEAD, times, CAMERAS, fields, RULES, camera_lag_s=LAG_S)
    without = align_episode(HEAD, times, CAMERAS, fields, RULES)
    assert with_lag.valid_indices.all()
    assert with_lag.valid_range == (EXPOSED[0], EXPOSED[-1])
    assert without.valid_indices.tolist() == [True] * (FRAMES - 2) + [False] * 2
    assert without.valid_range == (EXPOSED[0] + LAG_S, EXPOSED[-1] + 3 / 256)


def test_the_lag_comes_off_no_source_that_is_not_named_a_camera():
    times, fields = late_take()
    result = align_episode(HEAD, times, [], fields, RULES, camera_lag_s=LAG_S)
    assert result.camera_lag_s == LAG_S
    # With no camera named, every source keeps its recorded times and the pairing is the late one.
    assert np.array_equal(result.valid_timestamps, EXPOSED + LAG_S)
    assert np.allclose(paired_with(result)[0] - (EXPOSED - START), LAG_S, rtol=0, atol=1e-12)
    assert result.sources[HEAD].aligned_frame_indices is None


def test_the_stride_counts_frames_as_before_under_a_lag():
    times, fields = late_take()
    result = align_episode(HEAD, times, CAMERAS, fields, RULES, downsample=3, camera_lag_s=LAG_S)
    assert np.array_equal(result.valid_timestamps, EXPOSED[::3])
    assert np.allclose(paired_with(result)[1], head_pose_at(EXPOSED[::3]), rtol=0, atol=1e-9)


@pytest.mark.parametrize("lag", [float("nan"), float("inf"), -float("inf")])
def test_a_lag_that_is_not_a_finite_number_of_seconds_is_refused(lag):
    times, fields = late_take()
    with pytest.raises(AlignmentError, match="camera lag must be a finite number of seconds"):
        align_episode(HEAD, times, CAMERAS, fields, RULES, camera_lag_s=lag)


def test_a_lag_of_zero_leaves_every_time_as_recorded_to_the_last_bit():
    # Times of the size a recorder's clock gives, with their binary tails.
    rng = np.random.default_rng(7)
    head = 1.7e9 + np.cumsum(rng.uniform(0.01, 0.05, 40))
    times = {HEAD: head, TRACKING: 1.7e9 - 1.0 + np.cumsum(rng.uniform(0.005, 0.02, 400))}
    fields = {TRACKING: {"left_trigger": rng.uniform(0.0, 1.0, 400)}}
    given = align_episode(HEAD, times, [HEAD], fields, RULES, camera_lag_s=0.0)
    default = align_episode(HEAD, times, [HEAD], fields, RULES)
    assert given.valid_indices.all() and given.valid_range == default.valid_range == (head[0], head[-1])
    assert given.valid_timestamps.tobytes() == default.valid_timestamps.tobytes() == head.tobytes()
    assert paired_with(given)[0].tobytes() == paired_with(default)[0].tobytes()


# --- a recorded session ------------------------------------------------------------------------------------------


def timing_of(tracking_latency_s):
    """The timing evidence the recorder writes into a take: cameras stamped at the sensor, and the tracking
    at the host's poll time less the station's latency, or as polled when the station configures none."""
    tracking = (
        {"meaning": "host_poll_time", "qualified": False}
        if tracking_latency_s is None
        else {
            "meaning": "host_poll_minus_latency",
            "estimated": True,
            "latency_s": tracking_latency_s,
            "qualified": True,
        }
    )
    return {"event_time": {HEAD: {"meaning": "sensor_capture", "qualified": True}, TRACKING: tracking}}


def extrinsics(**stated):
    """A head-camera extrinsics record as the headset calibration writes one: the camera's pose, the stamp
    saying it was solved against the OpenXR poses, and whatever else the file states."""
    return {"T_headset_camera": np.eye(4).tolist(), POSE_SOURCE_KEY: OPENXR_POSES, **stated}


def foreign_extrinsics(**stated):
    """A record of the same shape that another tool wrote, or that was solved against other poses: it states
    another tracking source, or none."""
    record = extrinsics(**stated)
    if POSE_SOURCE_KEY not in stated:
        del record[POSE_SOURCE_KEY]
    return record


MADE_ELSEWHERE = "head_camera_extrinsics.json was made with another tracking source or another tool"
STATES_NO_SOURCE = "head_camera_extrinsics.json does not state its pose source"


def write_session(root, *, tracking_latency_s=None, timing="recorder", head_extrinsics=None):
    """A raw session holding the late take as episode 0, in the layout the recording service writes.

    ``tracking_latency_s`` is the latency the station configures, taken off the tracking's times and stated
    in the take's timing evidence; ``timing`` replaces that evidence (None: the take carries none).
    ``head_extrinsics`` is the session's head-camera extrinsics file: a record, raw bytes, or None for none.
    """
    times, fields = late_take(tracking_latency_s=tracking_latency_s or 0.0)
    root.mkdir(parents=True)
    episode = zarr.open_group(str(root), mode="w").require_group("episode_0")
    episode.attrs["task_description"] = "turn the head"
    if timing is not None:
        episode.attrs["timing"] = timing_of(tracking_latency_s) if timing == "recorder" else timing
    for name, recorded in times.items():
        group = episode.require_group(name)
        group["capture_time"] = recorded
        for field, values in fields.get(name, {}).items():
            group[field] = values
    for camera in CAMERAS:
        (root / "episode_0" / f"{camera}.mp4").write_bytes(f"video of {camera} ".encode() * 16)
    config = {
        "video_sources": [{"name": camera} for camera in CAMERAS],
        "numeric_sources": [{"name": TRACKING, "frame_type": "PicoTrackingFrame"}],
    }
    (root / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    if isinstance(head_extrinsics, bytes):
        (root / HEAD_EXTRINSICS).write_bytes(head_extrinsics)
    elif head_extrinsics is not None:
        (root / HEAD_EXTRINSICS).write_text(json.dumps(head_extrinsics), encoding="utf-8")
    return root


def align(raw, aligned, **kwargs):
    return write_aligned_episode(raw, aligned, 0, HEAD, qualified=QUALIFIED, continuity=CONTINUITY, **kwargs)


def aligned_episode(aligned):
    return zarr.open_group(str(aligned), mode="r")["episode_0"]


def taken_off(episode):
    """The seconds the aligned episode says came off its cameras' times; None when it says none did."""
    return dict(episode.attrs).get(LATENCY_ATTR, {}).get(CAMERA_LAG_ENTRY)


def lag_lines(caplog):
    """The aligner's own INFO lines about a lag it took off."""
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == "isaaccapture.egocap.aligned_writer" and r.levelno == logging.INFO
    ]


def listing(root):
    """Every path under a directory with its size and content hash, to compare before and after."""
    return {
        path.relative_to(root).as_posix(): (path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())
        if path.is_file()
        else None
        for path in sorted(root.rglob("*"))
    }


def tree(root, *, without=()):
    """Everything a reader of an aligned session sees: its files by content, every zarr group's attributes
    and every array's type, shape and bytes. ``without`` names session files left out of the comparison."""
    entries = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        # Chunk files and node metadata belong to the zarr nodes, which are compared through zarr below.
        of_zarr = path.name == "zarr.json" or "c" in rel.parts[:-1]
        if path.is_file() and not of_zarr and rel.as_posix() not in without:
            entries[rel.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()

    def walk(group, prefix):
        entries[f"{prefix}attributes"] = dict(group.attrs)
        for name in sorted(group.group_keys()):
            walk(group[name], f"{prefix}{name}/")
        for name in sorted(group.array_keys()):
            array = group[name]
            entries[f"{prefix}{name}"] = (str(array.dtype), tuple(array.shape), array[:].tobytes())

    walk(zarr.open_group(str(root), mode="r"), "")
    return entries


@pytest.fixture(scope="module")
def aligned_as_recorded(tmp_path_factory):
    """The aligned copy of the late take in a session that carries no head-camera extrinsics file."""
    base = tmp_path_factory.mktemp("as_recorded")
    align(write_session(base / "raw"), base / "aligned")
    return base / "aligned"


def test_a_session_whose_extrinsics_state_the_lag_is_aligned_with_it_taken_off_and_says_so(tmp_path, caplog):
    record = extrinsics(camera_latency_s=LAG_S, tracking_latency_s=0.0)
    raw = write_session(tmp_path / "raw", head_extrinsics=record)
    before = listing(raw)
    with caplog.at_level(logging.INFO, logger="isaaccapture.egocap"):
        result = align(raw, tmp_path / "aligned")
    assert result.camera_lag_s == LAG_S
    episode = aligned_episode(tmp_path / "aligned")
    assert episode["valid_indices"][:].all()
    assert np.array_equal(episode["valid_timestamps"][:], EXPOSED)
    assert np.allclose(episode[TRACKING]["left_trigger_interp"][:], EXPOSED - START, rtol=0, atol=1e-12)
    assert np.allclose(episode[TRACKING]["head_pose_interp"][:], head_pose_at(EXPOSED), rtol=0, atol=1e-9)
    assert np.array_equal(episode[WRIST]["aligned_frame_indices"][:], np.arange(FRAMES) + 1)
    # The episode gains one number, in the attribute that holds seconds per name, and no attribute of its own.
    assert dict(episode.attrs)[LATENCY_ATTR] == {"camera_lag": LAG_S}
    assert set(dict(episode.attrs)) == {"task_description", "timing", LATENCY_ATTR}
    # The cameras it came off, where it was read and the values it was made from are in the log alone.
    assert lag_lines(caplog) == [
        f"episode_0: {LAG_S:.6f} s taken off the times of ['head', 'wrist'] before pairing, from "
        f"head_camera_extrinsics.json (camera_latency_s {LAG_S}, tracking_latency_s 0.0, take recorded under 0.0)"
    ]
    assert str(tmp_path) not in caplog.text
    assert episode.attrs["task_description"] == "turn the head"
    # The cameras' own times are carried as recorded: a kept time plus what was taken off is a recorded time.
    recorded = episode[HEAD]["capture_time"][:]
    assert np.array_equal(recorded, EXPOSED + LAG_S)
    assert np.array_equal(episode["valid_timestamps"][:] + taken_off(episode), recorded)
    # The session's file is carried beside the episode it was applied to, and the raw session is only read.
    assert (tmp_path / "aligned" / HEAD_EXTRINSICS).read_bytes() == (raw / HEAD_EXTRINSICS).read_bytes()
    assert listing(raw) == before


def test_the_same_take_in_a_session_without_the_extrinsics_file_is_aligned_on_its_recorded_times(
    aligned_as_recorded,
):
    episode = aligned_episode(aligned_as_recorded)
    assert taken_off(episode) is None
    assert np.array_equal(episode["valid_timestamps"][:], episode[HEAD]["capture_time"][:])
    assert np.array_equal(episode["valid_timestamps"][:], EXPOSED + LAG_S)
    # Every picture has the head of the lag later: 3.75 degrees further round and 2.9 cm further along.
    late = episode[TRACKING]["head_pose_interp"][:]
    assert np.allclose(episode[TRACKING]["left_trigger_interp"][:] - (EXPOSED - START), LAG_S, rtol=0, atol=1e-12)
    assert np.allclose(turned_deg(head_pose_at(EXPOSED), late), 3.75, rtol=0, atol=1e-6)
    assert np.allclose(late[:, :3, 3] - head_pose_at(EXPOSED)[:, :3, 3], VELOCITY_M_S * LAG_S, rtol=0, atol=1e-9)
    # And it is what the aligner makes of the recorded times with nothing taken off.
    times, fields = late_take()
    expected = align_episode(HEAD, times, CAMERAS, fields, RULES)
    assert episode["valid_timestamps"][:].tobytes() == expected.valid_timestamps.tobytes()
    assert late.tobytes() == expected.sources[TRACKING].interpolated["head_pose"].tobytes()


@pytest.mark.parametrize(
    ("head_extrinsics", "warned"),
    [
        (extrinsics(), None),
        (extrinsics(camera_latency_s=None), None),
        (extrinsics(tracking_latency_s=0.0), None),
        (extrinsics(camera_latency_s="0.0625", tracking_latency_s=0.0), "states no usable camera_latency_s"),
        (extrinsics(camera_latency_s=1.5), "states no usable camera_latency_s"),
        (extrinsics(camera_latency_s=True), "states no usable camera_latency_s"),
        # A lag found against another tracking source's times, however well formed, is not this take's.
        (foreign_extrinsics(camera_latency_s=LAG_S, tracking_latency_s=0.0), STATES_NO_SOURCE),
        (foreign_extrinsics(camera_latency_s=LAG_S, pose_source="another"), MADE_ELSEWHERE),
        (foreign_extrinsics(camera_latency_s=LAG_S, pose_source=None), STATES_NO_SOURCE),
        (foreign_extrinsics(), STATES_NO_SOURCE),
        (b"{not json", "head_camera_extrinsics.json is not valid JSON"),
        (b"[0.0625]", "head_camera_extrinsics.json does not hold a JSON object"),
        (b"\xff\xfe", "head_camera_extrinsics.json is not valid JSON"),
    ],
)
def test_a_session_whose_extrinsics_file_states_no_lag_is_aligned_exactly_as_one_without_the_file(
    tmp_path, aligned_as_recorded, head_extrinsics, warned, caplog
):
    raw = write_session(tmp_path / "raw", head_extrinsics=head_extrinsics)
    before = listing(raw)
    with caplog.at_level(logging.INFO, logger="isaaccapture.egocap"):
        result = align(raw, tmp_path / "aligned")
    assert result.camera_lag_s == 0.0
    # The file is carried like any other; nothing else tells the two aligned sessions apart.
    assert (tmp_path / "aligned" / HEAD_EXTRINSICS).read_bytes() == (raw / HEAD_EXTRINSICS).read_bytes()
    assert tree(tmp_path / "aligned", without=(HEAD_EXTRINSICS,)) == tree(aligned_as_recorded)
    assert taken_off(aligned_episode(tmp_path / "aligned")) is None
    assert listing(raw) == before
    # A file that states none has nothing wrong with it; one whose lag cannot be read is said in the log.
    if warned is None:
        assert caplog.text == ""
    else:
        (record,) = caplog.records
        assert record.levelno == logging.WARNING and warned in record.getMessage()
        assert "paired with tracking unshifted" in record.getMessage()
        assert str(tmp_path) not in record.getMessage()


def test_an_extrinsics_file_that_is_a_directory_states_no_lag_and_the_log_names_it(tmp_path, caplog):
    raw = write_session(tmp_path / "raw")
    (raw / HEAD_EXTRINSICS).mkdir()
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap"):
        assert align(raw, tmp_path / "aligned").camera_lag_s == 0.0
    assert (
        "head_camera_extrinsics.json could not be read; pictures are paired with tracking unshifted" in caplog.text
    )
    assert taken_off(aligned_episode(tmp_path / "aligned")) is None


@pytest.mark.parametrize(
    ("solved_under_s", "recorded_under_s"),
    [
        # A latency given to the station after its headset was calibrated, taken out again, and changed.
        (0.0, LATENCY_S),
        (LATENCY_S, None),
        (LATENCY_S / 2, LATENCY_S),
        (LATENCY_S, LATENCY_S),
    ],
)
def test_a_stored_lag_is_moved_by_what_the_tracking_latency_has_changed_by_since_the_headset_was_calibrated(
    tmp_path, caplog, solved_under_s, recorded_under_s
):
    recorded = recorded_under_s or 0.0
    # The calibration's take had its tracking times moved earlier by the latency of that day, so the lag it
    # found against them is the camera's own plus that latency, and it was stored with that latency.
    record = extrinsics(camera_latency_s=LAG_S + solved_under_s, tracking_latency_s=solved_under_s)
    raw = write_session(tmp_path / "raw", tracking_latency_s=recorded_under_s, head_extrinsics=record)
    with caplog.at_level(logging.INFO, logger="isaaccapture.egocap"):
        result = align(raw, tmp_path / "aligned")
    assert result.camera_lag_s == LAG_S + recorded
    episode = aligned_episode(tmp_path / "aligned")
    # The kept times are on the take's tracking times, which the recorder moved earlier by its latency.
    assert episode["valid_indices"][:].all()
    assert np.array_equal(episode["valid_timestamps"][:], EXPOSED - recorded)
    assert np.allclose(episode[TRACKING]["left_trigger_interp"][:], EXPOSED - START, rtol=0, atol=1e-12)
    assert np.allclose(episode[TRACKING]["head_pose_interp"][:], head_pose_at(EXPOSED), rtol=0, atol=1e-9)
    assert taken_off(episode) == LAG_S + recorded
    (line,) = lag_lines(caplog)
    assert line.endswith(
        f"(camera_latency_s {LAG_S + solved_under_s}, tracking_latency_s {solved_under_s}, "
        f"take recorded under {recorded})"
    )


def test_a_stored_lag_left_unmoved_under_a_changed_latency_would_pair_every_picture_that_much_off(tmp_path):
    # The file does not say which latency its lag was measured under, so the lag is used as stored, and the
    # take was recorded under a latency the calibration's take was not: the pairing is off by that latency.
    record = extrinsics(camera_latency_s=LAG_S)
    raw = write_session(tmp_path / "raw", tracking_latency_s=LATENCY_S, head_extrinsics=record)
    align(raw, tmp_path / "aligned")
    episode = aligned_episode(tmp_path / "aligned")
    assert np.allclose(
        episode[TRACKING]["left_trigger_interp"][:] - (EXPOSED - START), LATENCY_S, rtol=0, atol=1e-12
    )
    assert taken_off(episode) == LAG_S


def test_a_lag_stored_without_its_tracking_latency_is_used_as_stored_even_for_a_take_that_says_nothing(
    tmp_path, caplog
):
    raw = write_session(tmp_path / "raw", timing=None, head_extrinsics=extrinsics(camera_latency_s=LAG_S))
    with caplog.at_level(logging.INFO, logger="isaaccapture.egocap"):
        align(raw, tmp_path / "aligned")
    episode = aligned_episode(tmp_path / "aligned")
    assert np.array_equal(episode["valid_timestamps"][:], EXPOSED)
    assert np.allclose(episode[TRACKING]["head_pose_interp"][:], head_pose_at(EXPOSED), rtol=0, atol=1e-9)
    assert taken_off(episode) == LAG_S
    assert lag_lines(caplog)[-1].endswith(
        f"(camera_latency_s {LAG_S}, tracking_latency_s None, take recorded under None)"
    )
    assert "does not state the tracking_latency_s its camera lag was measured under" in caplog.text


@pytest.mark.parametrize(
    "timing",
    [
        None,
        "host_poll_time",
        {"event_time": {HEAD: {"qualified": True}}},
        {"event_time": {TRACKING: {"latency_s": "0.03125", "qualified": True}}},
        {"event_time": {TRACKING: {"latency_s": -0.01, "qualified": True}}},
    ],
)
@pytest.mark.parametrize("publish", [False, True])
def test_a_take_that_does_not_say_its_tracking_latency_is_refused_a_lag_stored_for_a_stated_one(
    tmp_path, timing, publish
):
    record = extrinsics(camera_latency_s=LAG_S, tracking_latency_s=0.0)
    raw = write_session(tmp_path / "raw", timing=timing, head_extrinsics=record)
    before = listing(raw)
    write = publish_aligned_episode if publish else write_aligned_episode
    with pytest.raises(AlignedWriteError) as refusal:
        write(raw, tmp_path / "aligned", 0, HEAD, qualified=QUALIFIED, continuity=CONTINUITY)
    assert str(refusal.value) == LATENCY_UNKNOWN
    # A refusal of the take itself, the same under any build.
    assert not isinstance(refusal.value, aligned_writer.NewerLayoutError)
    # Refused before anything is written: no aligned session, no staging left behind, the raw one untouched.
    assert sorted(path.name for path in tmp_path.iterdir()) == ["raw"]
    assert listing(raw) == before


@pytest.mark.parametrize(
    "written", [2, "2", 2.0, 7, "2.0", "9" * 5000], ids=["2", "text", "2.0", "7", "text 2.0", "5000 digits"]
)
def test_a_session_whose_extrinsics_file_is_of_a_newer_layout_is_not_aligned_and_the_refusal_says_why(
    tmp_path, written
):
    # A station rolled back to this build, or data aligned by an older build than the one that recorded it: the
    # keys of a newer layout may not mean what they mean here, the camera's lag among them.
    raw = tmp_path / "raw"
    write_session(raw, head_extrinsics={**extrinsics(camera_latency_s=LAG_S), "schema_version": written})
    before = tree(raw)
    with pytest.raises(AlignedWriteError) as refusal:
        align(raw, tmp_path / "aligned")
    # A number of any length is named without being printed.
    endless = len(str(written)) > 9
    layout = "a layout far newer than any this software knows" if endless else f"layout {int(float(written))}"
    assert str(refusal.value) == (
        f"this session's head_camera_extrinsics.json is written in {layout}, and this software reads up "
        "to layout 1: the take is not aligned, since the camera's lag is stated in that file; update the "
        "software to align it"
    )
    # A refusal of its own kind: the take is not at fault, and a build that reads the layout aligns it.
    assert type(refusal.value) is aligned_writer.NewerLayoutError
    # Not aligned without the lag either: nothing was written, and the recording is as it was.
    assert not (tmp_path / "aligned").exists() and tree(raw) == before
    # The layout this build writes, stated or not, is aligned with the lag taken off.
    for stated in ({"schema_version": 1}, {}):
        readable = tmp_path / f"raw{len(stated)}"
        write_session(readable, head_extrinsics={**extrinsics(camera_latency_s=LAG_S), **stated})
        align(readable, tmp_path / f"aligned{len(stated)}")
        latency = dict(aligned_episode(tmp_path / f"aligned{len(stated)}").attrs)[LATENCY_ATTR]
        assert latency[CAMERA_LAG_ENTRY] == LAG_S


def test_a_take_that_cannot_be_read_for_its_tracking_latency_is_refused_in_the_takes_own_words(
    tmp_path, monkeypatch
):
    def unreadable(episode_dir):
        raise TakeError("the take could not be read")

    record = extrinsics(camera_latency_s=LAG_S, tracking_latency_s=0.0)
    raw = write_session(tmp_path / "raw", head_extrinsics=record)
    monkeypatch.setattr(aligned_writer, "CalibrationTake", unreadable)
    with pytest.raises(AlignedWriteError, match="^the take could not be read$"):
        align(raw, tmp_path / "aligned")
    assert not (tmp_path / "aligned").exists()


def test_a_session_without_the_extrinsics_file_is_aligned_without_the_take_being_asked_its_latency(
    tmp_path, monkeypatch, aligned_as_recorded
):
    def never(episode_dir):
        raise AssertionError("the take is not opened when there is no lag to move")

    monkeypatch.setattr(aligned_writer, "CalibrationTake", never)
    align(write_session(tmp_path / "raw", timing=None), tmp_path / "aligned")
    expected = tree(aligned_as_recorded)
    # The two takes differ in their timing evidence alone, which is carried and plays no part.
    del expected["episode_0/attributes"]["timing"]
    assert tree(tmp_path / "aligned") == expected


def test_a_foreign_extrinsics_file_refuses_no_take_because_its_lag_is_never_looked_at(
    tmp_path, aligned_as_recorded
):
    # Stored for a stated tracking latency, and the take says nothing of its own: refused, were it trusted.
    record = foreign_extrinsics(camera_latency_s=LAG_S, tracking_latency_s=0.0)
    align(write_session(tmp_path / "raw", timing=None, head_extrinsics=record), tmp_path / "aligned")
    expected = tree(aligned_as_recorded)
    del expected["episode_0/attributes"]["timing"]
    assert tree(tmp_path / "aligned", without=(HEAD_EXTRINSICS,)) == expected


def test_an_aligned_episode_made_without_the_lag_is_never_replaced_by_one_made_with_it(tmp_path):
    raw = write_session(tmp_path / "raw")
    publish_aligned_episode(raw, tmp_path / "aligned", 0, HEAD, qualified=QUALIFIED, continuity=CONTINUITY)
    before = tree(tmp_path / "aligned")
    # The session gains the lag only in this test: a recorded session's files do not change.
    (raw / HEAD_EXTRINSICS).write_text(json.dumps(extrinsics(camera_latency_s=LAG_S, tracking_latency_s=0.0)))
    for write in (publish_aligned_episode, write_aligned_episode):
        with pytest.raises(AlignedWriteError, match="episode_0"):
            write(raw, tmp_path / "aligned", 0, HEAD, qualified=QUALIFIED, continuity=CONTINUITY)
    assert tree(tmp_path / "aligned", without=(HEAD_EXTRINSICS,)) == before
    assert taken_off(aligned_episode(tmp_path / "aligned")) is None


def test_a_published_episode_carries_the_lag_and_a_downsampled_one_keeps_the_pairing(tmp_path):
    record = extrinsics(camera_latency_s=LAG_S, tracking_latency_s=0.0)
    raw = write_session(tmp_path / "raw", head_extrinsics=record)
    result = publish_aligned_episode(
        raw, tmp_path / "aligned", 0, HEAD, downsample=2, qualified=QUALIFIED, continuity=CONTINUITY
    )
    assert result.camera_lag_s == LAG_S
    episode = aligned_episode(tmp_path / "aligned")
    assert np.array_equal(episode["valid_timestamps"][:], EXPOSED[::2])
    assert np.allclose(episode[TRACKING]["head_pose_interp"][:], head_pose_at(EXPOSED[::2]), rtol=0, atol=1e-9)
    assert taken_off(episode) == LAG_S


@pytest.mark.parametrize(
    ("recorded", "expected"),
    [
        # The recorder's own entries, one per source it took a latency off, are kept beside the aligner's.
        ({TRACKING: LATENCY_S, HEAD: 0.0}, {TRACKING: LATENCY_S, HEAD: 0.0, "camera_lag": LAG_S}),
        # An attribute a hand has made something else holds no entry to keep.
        ("0.03", {"camera_lag": LAG_S}),
    ],
)
def test_the_lag_taken_off_joins_the_latencies_the_take_recorded(tmp_path, recorded, expected):
    record = extrinsics(camera_latency_s=LAG_S, tracking_latency_s=0.0)
    raw = write_session(tmp_path / "raw", head_extrinsics=record)
    zarr.open_group(str(raw / "episode_0"), mode="r+").attrs[LATENCY_ATTR] = recorded
    align(raw, tmp_path / "aligned")
    latency = dict(aligned_episode(tmp_path / "aligned").attrs)[LATENCY_ATTR]
    assert latency == expected
    # Every entry is a number of seconds, the aligner's like the recorder's.
    assert all(type(seconds) is float for seconds in latency.values())


def test_a_take_without_a_lag_carries_its_latencies_as_recorded(tmp_path):
    raw = write_session(tmp_path / "raw")
    zarr.open_group(str(raw / "episode_0"), mode="r+").attrs[LATENCY_ATTR] = {TRACKING: LATENCY_S}
    align(raw, tmp_path / "aligned")
    assert dict(aligned_episode(tmp_path / "aligned").attrs)[LATENCY_ATTR] == {TRACKING: LATENCY_S}


def test_a_take_whose_latencies_already_have_the_aligners_entry_is_refused_before_anything_is_written(tmp_path):
    record = extrinsics(camera_latency_s=LAG_S, tracking_latency_s=0.0)
    raw = write_session(tmp_path / "raw", head_extrinsics=record)
    zarr.open_group(str(raw / "episode_0"), mode="r+").attrs[LATENCY_ATTR] = {CAMERA_LAG_ENTRY: 0.5}
    with pytest.raises(AlignedWriteError, match="already has a camera_lag entry"):
        align(raw, tmp_path / "aligned")
    assert not (tmp_path / "aligned").exists()
