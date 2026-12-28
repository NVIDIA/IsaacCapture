# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import shutil

import cv2
import numpy as np
import pytest
import zarr
from calibration_synthetic import (
    CAMERA,
    FPS,
    SIZE,
    START_TIME,
    head_pose_for,
    sweep_pose,
    tree_snapshot,
    write_bare_episode,
    write_episode,
)
from scipy.spatial.transform import Rotation, Slerp

from egocap.calibration import take as take_module
from egocap.calibration.board import CalibrationError
from egocap.calibration.frames import homogeneous
from egocap.calibration.take import MAX_TRACKING_LATENCY_S, CalibrationTake, TakeError
from egocap.recording.episode_store import EpisodeStore, VideoSourceSpec

FRAMES = 60


@pytest.fixture(scope="module")
def episode(tmp_path_factory):
    path = tmp_path_factory.mktemp("take") / "episode"
    write_episode(path, frames=FRAMES, gloves=True)
    return path


@pytest.fixture(scope="module")
def decoded(episode):
    """Every frame of the episode's video, decoded front to back by OpenCV directly."""
    capture = cv2.VideoCapture(str(episode / f"{CAMERA}.mp4"))
    frames = [capture.read()[1] for _ in range(FRAMES)]
    capture.release()
    return frames


def _poses_along_x(xs):
    return np.stack([homogeneous(np.eye(3), [x, 0.0, 0.0]) for x in xs])


def _tracking(times, xs):
    poses = _poses_along_x(xs)
    return {
        "capture_time": times,
        "receive_time": times,
        "head_pose": poses,
        "left_pose": poses,
        "right_pose": poses,
    }


def test_a_take_lists_the_cameras_that_have_both_a_video_and_frame_times(episode, tmp_path):
    take = CalibrationTake(episode)
    # The tracking and glove groups have no video, so they are not cameras.
    assert take.cameras() == [CAMERA]
    bare = write_bare_episode(tmp_path / "bare", sources={"timeless": {"receive_time": [0.0]}})
    (bare / "stray.mp4").write_bytes(b"not a group")
    (bare / "timeless.mp4").write_bytes(b"no capture times")
    (bare / "folder.mp4").mkdir()
    assert CalibrationTake(bare).cameras() == ["cam"]


def test_a_video_that_is_a_link_is_no_camera_of_the_take_wherever_it_leads(tmp_path):
    bare = write_bare_episode(
        tmp_path / "session" / "episode_0",
        sources={name: {"capture_time": [0.0, 1.0]} for name in ("inside", "outside", "nowhere")},
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    shutil.copy(bare / "cam.mp4", elsewhere / "kept_apart.mp4")
    # Each has its rows of frame times, as a camera's video has: only the link tells them apart.
    (bare / "inside.mp4").symlink_to(bare / "cam.mp4")
    (bare / "outside.mp4").symlink_to(elsewhere / "kept_apart.mp4")
    (bare / "nowhere.mp4").symlink_to(elsewhere / "gone.mp4")
    take = CalibrationTake(bare)
    assert take.cameras() == ["cam"]
    with pytest.raises(TakeError, match="camera 'outside' is not in this take"):
        take.frame_count("outside")


def test_the_first_and_last_frame_time_are_read_without_the_rows_between(tmp_path):
    bare = write_bare_episode(tmp_path / "episode", video_frames=1, sources={"empty": {"capture_time": []}})
    times = START_TIME + np.arange(40) / FPS
    group = zarr.open_group(str(bare), mode="a")
    group.create_group("long").create_array("capture_time", data=times, chunks=(4,))
    for name in ("long", "empty"):
        shutil.copy(bare / "cam.mp4", bare / f"{name}.mp4")
    # A piece in the middle that cannot be decoded: whoever reads every row trips over it.
    pieces = sorted((bare / "long" / "capture_time" / "c").iterdir(), key=lambda piece: int(piece.name))
    assert len(pieces) == 10
    pieces[5].write_bytes(b"not a stored piece")
    take = CalibrationTake(bare)
    assert take.camera_time_span("long") == (times[0], times[-1])
    assert all(type(value) is float for value in take.camera_time_span("long"))
    with pytest.raises(Exception):  # noqa: B017, PT011 -- whatever the store raises for a piece it cannot decode
        take.camera_times("long")
    assert take.camera_time_span("cam") == (START_TIME, START_TIME)
    # No frame, no time.
    assert take.frame_count("empty") == 0 and take.camera_time_span("empty") is None
    with pytest.raises(TakeError, match="camera 'absent' is not in this take"):
        take.camera_time_span("absent")


def test_a_camera_reports_its_frame_count_image_size_and_frame_times(episode):
    take = CalibrationTake(episode)
    assert take.frame_count(CAMERA) == FRAMES and take.image_size(CAMERA) == SIZE
    times = take.camera_times(CAMERA)
    assert times.dtype == np.float64 and np.allclose(times, START_TIME + np.arange(FRAMES) / FPS)
    # A camera's latency moves every frame's time earlier.
    assert np.allclose(take.camera_times(CAMERA, latency_s=0.05), times - 0.05)


@pytest.mark.parametrize(
    "indices",
    [
        [0, 1, 2, 3],
        # Short gaps are walked over, a long one is sought across.
        [2, 5, 6, 20],
        [0, 55, 59],
        [58],
        [],
    ],
)
def test_frames_come_back_as_the_videos_own_frames_for_any_ascending_indices(episode, decoded, indices):
    got = list(CalibrationTake(episode).frames(CAMERA, np.asarray(indices, dtype=np.int64)))
    assert [index for index, _ in got] == indices
    for index, frame in got:
        assert frame.shape == (SIZE[1], SIZE[0], 3) and np.array_equal(frame, decoded[index])


def test_seeking_lands_on_the_exact_frame_of_video_written_by_the_recorders_default_encoder(tmp_path):
    # H.264 with frames predicted from their neighbours: the codec a real take is written in.
    store = EpisodeStore(tmp_path / "ep", (), (VideoSourceSpec("cam", 160, 120, FPS, intrinsics=False),))
    store.start_encoders()
    count = 130
    for i in range(count):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        frame[20:100, i : i + 24] = 255
        store.append_video("cam", frame, float(i), float(i))
    store.seal()
    capture = cv2.VideoCapture(str(tmp_path / "ep" / "cam.mp4"))
    decoded = [capture.read()[1] for _ in range(count)]
    capture.release()
    # Each index is far enough past the last to be sought, not walked to.
    got = dict(CalibrationTake(tmp_path / "ep").frames("cam", [1, 60, 61, count - 1]))
    assert list(got) == [1, 60, 61, count - 1]
    for index, frame in got.items():
        assert np.array_equal(frame, decoded[index])
        # The bar moves every frame, so a seek landing one frame off would not pass for the right one.
        assert not np.array_equal(frame, decoded[index - 1])


@pytest.mark.parametrize("indices", [[3, 2], [4, 4], [-1], [FRAMES]])
def test_frame_indices_that_go_backwards_or_leave_the_video_are_refused(episode, indices):
    with pytest.raises(ValueError, match="frame indices must ascend within 0..59"):
        list(CalibrationTake(episode).frames(CAMERA, indices))


def test_a_camera_the_take_did_not_record_is_refused_by_name(episode):
    take = CalibrationTake(episode)
    for call in (
        lambda: take.frame_count("wrist"),
        lambda: take.image_size("wrist"),
        lambda: take.camera_times("wrist"),
        lambda: list(take.frames("wrist", [0])),
        lambda: take.frame_count("pico_controller"),
    ):
        with pytest.raises(TakeError) as refused:
            call()
        assert "is not in this take" in str(refused.value) and isinstance(refused.value, CalibrationError)


def test_a_directory_that_is_not_an_episode_is_refused_without_naming_where_it_is(tmp_path):
    (tmp_path / "empty").mkdir()
    for path in (tmp_path / "absent", tmp_path / "empty"):
        with pytest.raises(TakeError) as refused:
            CalibrationTake(path)
        assert str(refused.value) == "the take could not be opened: it is not a recorded episode"


def test_cameras_are_listed_in_the_order_of_their_names_whatever_the_directory_gives_first(episode, tmp_path):
    copy = tmp_path / "episode"
    shutil.copytree(episode, copy)
    group = zarr.open_group(str(copy), mode="a")
    # "a-b.mp4" sorts before "a.mp4" as a file name and after it as a camera name.
    for name in ("a-b", "a"):
        shutil.copyfile(copy / f"{CAMERA}.mp4", copy / f"{name}.mp4")
        group.create_group(name).create_array("capture_time", data=np.arange(3, dtype=np.float64))
    # A directory named like a video, though the store holds frame times under its name, and a video without
    # frame times, are not cameras.
    (copy / "folder.mp4").mkdir()
    group.create_group("folder").create_array("capture_time", data=np.arange(3, dtype=np.float64))
    shutil.copyfile(copy / f"{CAMERA}.mp4", copy / "untimed.mp4")
    assert CalibrationTake(copy).cameras() == sorted(["a", "a-b", CAMERA])


def test_an_episode_that_may_be_entered_and_not_listed_could_not_be_read(episode, monkeypatch):
    # What the operating system answers for a directory with search and no read permission: its store opens,
    # since every file of it can be reached by name, and its videos cannot be found.
    def listing_denied(path):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(take_module.os, "listdir", listing_denied)
    with pytest.raises(TakeError) as refused:
        CalibrationTake(episode)
    # Not a take that recorded no camera, which is what an empty listing would have had every caller say.
    assert str(refused.value) == "the take could not be read" and isinstance(refused.value, CalibrationError)


@pytest.mark.skipif(os.geteuid() == 0, reason="the superuser lists a directory whatever its permissions say")
@pytest.mark.parametrize("mode", [0o100, 0o300, 0o000, 0o400])
def test_an_episode_whose_permissions_keep_it_from_being_read_is_said_to_be_unreadable(episode, tmp_path, mode):
    copy = tmp_path / "episode"
    shutil.copytree(episode, copy)
    copy.chmod(mode)
    try:
        with pytest.raises(TakeError) as refused:
            CalibrationTake(copy)
    finally:
        copy.chmod(0o700)
    assert str(refused.value) == "the take could not be read"
    assert CalibrationTake(copy).cameras() == [CAMERA]


def test_a_store_that_may_not_be_opened_could_not_be_read(episode, monkeypatch):
    def opening_denied(*args, **options):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(take_module.zarr, "open_group", opening_denied)
    with pytest.raises(TakeError, match="^the take could not be read$"):
        CalibrationTake(episode)


def test_a_video_that_cannot_be_decoded_is_refused_by_file_name_only(tmp_path):
    take = CalibrationTake(write_bare_episode(tmp_path / "ep", video_bytes=b"this is not a video"))
    assert take.cameras() == ["cam"] and take.frame_count("cam") == 5
    for call in (lambda: take.image_size("cam"), lambda: list(take.frames("cam", [0]))):
        with pytest.raises(TakeError) as refused:
            call()
        assert str(refused.value) == "cam.mp4 could not be opened"


def test_a_video_shorter_than_its_frame_times_fails_at_the_first_missing_frame(tmp_path):
    take = CalibrationTake(write_bare_episode(tmp_path / "ep", video_frames=5, camera_rows=12))
    # Frame i was written filled with the value 10 i, which the codec keeps to within a level or two.
    assert [round(int(frame[0, 0, 0]) / 10) for _, frame in take.frames("cam", range(5))] == [0, 1, 2, 3, 4]
    # Reached by reading the frame itself, and by walking over the frames before it.
    for index in (5, 9):
        with pytest.raises(TakeError) as refused:
            list(take.frames("cam", [index]))
        assert str(refused.value) == f"cam.mp4 ends before frame {index}; the take is damaged"
        assert str(tmp_path) not in str(refused.value)


def test_head_poses_are_the_recorded_ones_at_sample_times_and_interpolated_between(episode):
    take = CalibrationTake(episode)
    # Every frame's time is a tracking sample's time, so the pose there is the recorded one.
    poses, valid = take.head_poses_at(take.camera_times(CAMERA))
    assert poses.shape == (FRAMES, 4, 4) and valid.all()
    for i in (0, 17, FRAMES - 1):
        assert np.allclose(poses[i], head_pose_for(sweep_pose(i / FRAMES)), atol=1e-9)
    # Between two samples: position on the straight line, rotation on the slerp.
    before, after = head_pose_for(sweep_pose(10 / (2 * FRAMES))), head_pose_for(sweep_pose(11 / (2 * FRAMES)))
    time = START_TIME + 10.25 / (2 * FPS)
    between, valid = take.head_poses_at([time])
    assert valid.all() and np.allclose(between[0, :3, 3], 0.75 * before[:3, 3] + 0.25 * after[:3, 3])
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix([before[:3, :3], after[:3, :3]]))
    assert np.allclose(between[0, :3, :3], slerp(0.25).as_matrix()) and np.allclose(between[0, 3], [0, 0, 0, 1])


def test_times_outside_the_tracking_are_marked_invalid_instead_of_raising(episode):
    take = CalibrationTake(episode)
    first, last = START_TIME - 2 / (2 * FPS), START_TIME + (2 * FRAMES + 1) / (2 * FPS)
    poses, valid = take.head_poses_at([first - 0.001, first, START_TIME, last, last + 0.001, np.nan])
    assert valid.tolist() == [False, True, True, True, False, False]
    assert np.array_equal(poses[0], np.eye(4)) and np.array_equal(poses[5], np.eye(4))
    assert not np.array_equal(poses[2], np.eye(4))
    # No time at all inside the tracking: nothing is interpolated, nothing raises.
    poses, valid = take.head_poses_at([first - 5.0, last + 5.0])
    assert not valid.any() and np.array_equal(poses, np.stack([np.eye(4)] * 2))
    poses, valid = take.head_poses_at([])
    assert poses.shape == (0, 4, 4) and valid.shape == (0,)


def test_controller_poses_are_interpolated_for_both_hands_with_one_validity_mask(episode):
    take = CalibrationTake(episode)
    # Sample k sits at START_TIME + k / (2 * FPS); the left controller is at x = 0.1 k.
    poses, valid = take.controller_poses_at([START_TIME + 4.5 / (2 * FPS), START_TIME - 1.0])
    assert set(poses) == {"left", "right"} and valid.tolist() == [True, False]
    assert poses["left"].shape == poses["right"].shape == (2, 4, 4)
    assert np.allclose(poses["left"][0, :3, 3], [0.45, 0.0, 0.0]) and np.allclose(
        poses["left"][0, :3, :3], np.eye(3)
    )
    # The right controller turns 2 degrees about Z per sample, so halfway it has turned 9.
    assert np.allclose(poses["right"][0, :3, :3], Rotation.from_euler("z", 9, degrees=True).as_matrix())
    assert np.allclose(poses["right"][0, :3, 3], [0.0, 0.45, 0.0])
    assert np.array_equal(poses["left"][1], np.eye(4))


def test_glove_joints_are_interpolated_element_by_element(episode):
    take = CalibrationTake(episode)
    poses, valid = take.hand_poses_at([START_TIME + 4.5 / (2 * FPS), START_TIME - 1.0])
    assert set(poses) == {"left", "right"} and valid.tolist() == [True, False]
    assert poses["left"].shape == poses["right"].shape == (2, 25, 4, 4)
    # Joint x is 0.01 k on the left hand; the right hand was written as twice the left, element by element.
    assert np.allclose(poses["left"][0, :, 0, 3], 0.045) and np.allclose(poses["left"][0, :, :3, :3], np.eye(3))
    assert np.allclose(poses["right"][0], 2 * poses["left"][0])
    assert np.array_equal(poses["left"][1], np.stack([np.eye(4)] * 25))


def test_an_episode_without_glove_or_tracking_rows_gives_all_invalid_poses(tmp_path):
    write_episode(tmp_path / "no_gloves", frames=4)
    take = CalibrationTake(tmp_path / "no_gloves")
    times = take.camera_times(CAMERA)
    hands, valid = take.hand_poses_at(times)
    assert not valid.any() and hands["left"].shape == hands["right"].shape == (4, 25, 4, 4)
    assert np.array_equal(hands["right"][3, 24], np.eye(4))
    assert take.head_poses_at(times)[1].all()

    write_episode(tmp_path / "no_tracking", frames=4, tracking=False)
    take = CalibrationTake(tmp_path / "no_tracking")
    head, valid = take.head_poses_at(times)
    assert not valid.any() and np.array_equal(head, np.stack([np.eye(4)] * 4))
    controllers, valid = take.controller_poses_at(times)
    assert not valid.any() and controllers["left"].shape == (4, 4, 4)


def test_an_episode_with_no_tracking_group_or_a_single_tracking_row_gives_all_invalid_poses(tmp_path):
    groupless = CalibrationTake(write_bare_episode(tmp_path / "groupless"))
    assert not groupless.head_poses_at([START_TIME])[1].any()
    assert not groupless.hand_poses_at([START_TIME])[1].any()
    # A group missing one of the fields asked for cannot be interpolated either.
    partial = {
        "capture_time": [0.0, 1.0],
        "left_pose": _poses_along_x([0, 1]),
        "head_pose": _poses_along_x([0, 1]),
    }
    take = CalibrationTake(write_bare_episode(tmp_path / "partial", sources={"pico_controller": partial}))
    assert take.head_poses_at([0.5])[1].all() and not take.controller_poses_at([0.5])[1].any()
    single = CalibrationTake(
        write_bare_episode(tmp_path / "single", sources={"pico_controller": _tracking([START_TIME], [1.0])})
    )
    poses, valid = single.head_poses_at([START_TIME])
    assert not valid.any() and np.array_equal(poses[0], np.eye(4))


def test_repeated_backward_and_broken_tracking_rows_do_not_break_interpolation(tmp_path):
    # Out of order, one time twice, one time missing, and one row whose pose has a hole in it.
    times = [0.0, 0.2, 0.1, 0.1, np.nan, 0.3, 0.25]
    tracking = _tracking(times, [0.0, 0.2, 0.1, 9.0, 0.5, 0.3, 0.25])
    tracking["head_pose"][6, 0, 3] = np.nan
    take = CalibrationTake(write_bare_episode(tmp_path / "ep", sources={"pico_controller": tracking}))
    poses, valid = take.head_poses_at([0.05, 0.1, 0.15, 0.275])
    assert valid.all()
    # The first row of a repeated time is the one kept, and the broken row is skipped over.
    assert np.allclose(poses[:, 0, 3], [0.05, 0.1, 0.15, 0.275])
    # Rows that leave fewer than two distinct times cannot be interpolated at all.
    stuck = _tracking([1.0, 1.0, np.nan], [0.0, 1.0, 2.0])
    take = CalibrationTake(write_bare_episode(tmp_path / "stuck", sources={"pico_controller": stuck}))
    assert not take.head_poses_at([1.0])[1].any()


def test_a_time_inside_a_long_tracking_gap_is_invalid_only_when_a_gap_limit_is_given(tmp_path):
    tracking = _tracking([0.0, 0.1, 0.2, 1.0, 1.1], [0.0, 0.1, 0.2, 1.0, 1.1])
    take = CalibrationTake(write_bare_episode(tmp_path / "ep", sources={"pico_controller": tracking}))
    times = [0.15, 0.6, 0.2, 1.0, 1.05, 2.0]
    poses, valid = take.head_poses_at(times)
    assert valid.tolist() == [True, True, True, True, True, False] and np.allclose(poses[:5, 0, 3], times[:5])
    # The samples either side of the gap are still exact; only the times between them are guesses.
    poses, valid = take.head_poses_at(times, max_gap_s=0.25)
    assert valid.tolist() == [True, False, True, True, True, False]
    assert np.array_equal(poses[1], np.eye(4)) and np.allclose(poses[[0, 2, 3, 4], 0, 3], [0.15, 0.2, 1.0, 1.05])
    assert take.controller_poses_at(times, max_gap_s=0.25)[1].tolist() == valid.tolist()


def test_a_glove_row_without_a_pose_for_a_hand_is_a_hole_in_that_hand_alone(tmp_path):
    times = np.arange(8) * 0.1
    hands = np.tile(np.eye(4), (8, 25, 1, 1))
    hands[:, :, 0, 3] = times[:, None]
    # Rows 2 to 5 were kept while the right wrist was untracked: no pose for that hand, one for the left.
    right = hands.copy()
    right[2:6] = 0.0
    gloves = {"capture_time": times, "left_hand_pose": hands, "right_hand_pose": right}
    take = CalibrationTake(write_bare_episode(tmp_path / "ep", sources={"manus_glove": gloves}))
    asked = [0.05, 0.1, 0.25, 0.4, 0.62, 0.65]
    poses, known = take.each_hand_poses_at(asked, max_gap_s=0.25)
    assert known["left"].tolist() == [True] * 6 and np.allclose(poses["left"][:, 0, 0, 3], asked)
    # Between the last row before the hole and the first after it the hand is not known, and reads as identity.
    assert known["right"].tolist() == [True, True, False, False, True, True]
    assert np.allclose(poses["right"][[0, 1, 4, 5], 0, 0, 3], [0.05, 0.1, 0.62, 0.65])
    assert np.array_equal(poses["right"][2], np.stack([np.eye(4)] * 25))
    # With no bound on the hole, the tracked rows either side are joined; the empty rows are never blended in.
    poses, known = take.each_hand_poses_at(asked)
    assert known["right"].all() and np.allclose(poses["right"][:, 0, 0, 3], asked)
    # The one mask of both hands holds where both are known.
    both, valid = take.hand_poses_at(asked, max_gap_s=0.25)
    assert valid.tolist() == [True, True, False, False, True, True]
    assert np.array_equal(both["left"], take.each_hand_poses_at(asked, max_gap_s=0.25)[0]["left"])


def test_a_hand_with_no_pose_in_any_row_is_never_known_and_the_other_still_is(tmp_path):
    hands = np.tile(np.eye(4), (3, 25, 1, 1))
    gloves = {"capture_time": [0.0, 1.0, 2.0], "left_hand_pose": np.zeros_like(hands), "right_hand_pose": hands}
    take = CalibrationTake(write_bare_episode(tmp_path / "ep", sources={"manus_glove": gloves}))
    poses, known = take.each_hand_poses_at([0.5, 1.5])
    assert not known["left"].any() and known["right"].all()
    assert poses["left"].shape == (2, 25, 4, 4) and np.array_equal(poses["left"][0, 3], np.eye(4))
    assert not take.hand_poses_at([0.5, 1.5])[1].any()


def test_glove_rows_with_another_joint_count_keep_their_stored_shape(tmp_path):
    # Whole transforms: a row of zeros alone would be a row without a pose.
    hands = np.tile(np.eye(4), (3, 21, 1, 1))
    hands[:, :, 0, 3] = np.arange(3)[:, None]
    gloves = {"capture_time": [0.0, 1.0, 2.0], "left_hand_pose": hands, "right_hand_pose": hands}
    take = CalibrationTake(write_bare_episode(tmp_path / "ep", sources={"manus_glove": gloves}))
    poses, valid = take.hand_poses_at([0.5, 5.0], max_gap_s=2.0)
    assert valid.tolist() == [True, False] and poses["left"].shape == (2, 21, 4, 4)
    assert np.allclose(poses["left"][0, :, 0, 3], 0.5)


def _take_stating(tmp_path, attributes):
    """A take whose episode carries ``attributes``, as the recorder's timing evidence or a hand edit of it."""
    path = write_bare_episode(tmp_path / "ep")
    zarr.open_group(str(path), mode="r+").attrs.update(attributes)
    return CalibrationTake(path)


def _tracking_timing(entry):
    return {"timing": {"event_time": {"pico_controller": entry}}}


@pytest.mark.parametrize(
    ("entry", "latency_s"),
    [
        ({"latency_s": 0.0625, "qualified": True}, 0.0625),
        ({"latency_s": 0, "qualified": True}, 0.0),
        ({"latency_s": MAX_TRACKING_LATENCY_S}, MAX_TRACKING_LATENCY_S),
        # A source with no latency configured states none: nothing was taken off its times.
        ({"qualified": False}, 0.0),
    ],
)
def test_a_take_says_the_latency_the_recorder_took_off_its_tracking_times(tmp_path, entry, latency_s):
    assert _take_stating(tmp_path, _tracking_timing(entry)).tracking_latency_s() == latency_s


@pytest.mark.parametrize(
    "attributes",
    [
        {},
        {"timing": "by hand"},
        {"timing": {"event_time": ["pico_controller"]}},
        {"timing": {"event_time": {"manus_glove": {"latency_s": 0.02}}}},
        _tracking_timing("0.02"),
        _tracking_timing({"latency_s": "0.02"}),
        _tracking_timing({"latency_s": True}),
        _tracking_timing({"latency_s": None}),
        _tracking_timing({"latency_s": -0.01}),
        _tracking_timing({"latency_s": MAX_TRACKING_LATENCY_S + 0.5}),
        _tracking_timing({"latency_s": 10**400}),
    ],
)
def test_a_take_that_does_not_say_what_its_tracking_times_are_gives_no_latency(tmp_path, attributes):
    assert _take_stating(tmp_path, attributes).tracking_latency_s() is None


def test_reading_a_take_every_way_leaves_every_file_of_it_untouched(episode):
    before = tree_snapshot(episode)
    take = CalibrationTake(episode)
    times = take.camera_times(CAMERA)
    take.tracking_latency_s()
    take.cameras(), take.frame_count(CAMERA), take.image_size(CAMERA)
    list(take.frames(CAMERA, [0, 30, 59]))
    take.head_poses_at(times, max_gap_s=0.1), take.controller_poses_at(times), take.hand_poses_at(times)
    assert tree_snapshot(episode) == before and len(before) > 5
