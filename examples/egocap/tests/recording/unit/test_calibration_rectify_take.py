# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
from datetime import datetime
from pathlib import Path
from typing import get_args

import cv2
import numpy as np
import pytest
from calibration_rectify_helpers import (
    SIZE,
    camera_matrix,
    fisheye_record,
    good_intrinsics,
    good_record,
    smooth_image,
)
from calibration_synthetic import write_bare_episode

from egocap.calibration import rectify_take
from egocap.calibration.files import (
    HEAD_INTRINSICS,
    HEAD_LENS_INTRINSICS,
    LEFT_WRIST_INTRINSICS,
    LEFT_WRIST_LENS_INTRINSICS,
    RIGHT_WRIST_INTRINSICS,
    intrinsics_from_record,
    load_intrinsics,
)
from egocap.calibration.rectification_files import RECORD_MISSING, RECORD_UNREADABLE, TAKE_OUTSIDE_SESSION
from egocap.calibration.rectify import ALIASING_RATIO, OutputGeometry, plan_rectification
from egocap.calibration.rectify_take import (
    DEFAULT_ENCODER,
    RECORD_NAME,
    CameraRectification,
    RectifyTakeError,
    default_rectified_dir,
    rectify_episode,
)
from egocap.recording.video_writer_backends import VideoEncoderKind, VideoEncodingFailed

#: The writer the tests encode with: it needs no ffmpeg on the machine.
ENCODER = "opencv_mp4v"
OUTSIDE = "must be written outside the recorded session"
SAME_SIZE = OutputGeometry(SIZE)
#: The head camera as the station's first role, the wrist camera as its left wrist.
CAMERAS = {
    "head": CameraRectification("ego", SAME_SIZE),
    "wrist": CameraRectification("wrist_left", OutputGeometry((320, 240))),
}
HEAD = {"head": CAMERAS["head"]}


def write_video(path, frames, fps=30.0, size=SIZE):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    for index in range(frames):
        writer.write(smooth_image(size, shift=5.0 * index))
    writer.release()


def read_video(path):
    """Every frame of a video, with its frame rate."""
    capture = cv2.VideoCapture(str(path))
    fps, frames = capture.get(cv2.CAP_PROP_FPS), []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    return frames, fps


def snapshot(root):
    """Every entry under a directory with its content and modification time: equal means nothing changed."""
    entries = {}
    for path in sorted(root.rglob("*")):
        content = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        entries[str(path.relative_to(root))] = (content, path.lstat().st_mtime_ns)
    return entries


def install(directory, name, record):
    """Write a calibration file as a station or a session holds it."""
    (directory / name).write_text(json.dumps(record))
    return directory / name


@pytest.fixture(scope="module")
def camera_videos(tmp_path_factory):
    """A head and a wrist camera video, encoded once; every test works on its own copies."""
    directory = tmp_path_factory.mktemp("camera_videos")
    write_video(directory / "head.mp4", frames=4, fps=30.0)
    write_video(directory / "wrist.mp4", frames=3, fps=15.0)
    return directory


@pytest.fixture
def episode(tmp_path, camera_videos):
    """A recorded episode with a head and a wrist camera, in a session that froze both cameras' calibration."""
    directory = tmp_path / "data" / "studio" / "session" / "episode_3"
    directory.mkdir(parents=True)
    for video in camera_videos.iterdir():
        shutil.copy(video, directory / video.name)
    (directory / "zarr.json").write_text("{}")
    (directory.parent / "config.yaml").write_text("video_sources: []\n")
    install(directory.parent, HEAD_INTRINSICS, good_record())
    install(directory.parent, LEFT_WRIST_INTRINSICS, good_record(calibrated_at="2026-03-05T08:00:00+00:00"))
    return directory


@pytest.fixture
def station(tmp_path):
    """The station's calibration directory as it is now: the head camera solved again since the take."""
    directory = tmp_path / "calibration"
    directory.mkdir()
    install(directory, HEAD_INTRINSICS, good_record(K=camera_matrix(505.0, 318.0, 242.0).tolist()))
    install(directory, RIGHT_WRIST_INTRINSICS, good_record())
    return directory


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- what is written -------------------------------------------------------------------------------------------


def test_every_named_camera_is_written_rectified_with_its_frames_frame_rate_and_the_size_asked_for(
    episode, tmp_path
):
    out = tmp_path / "derived" / "episode_3"
    record = rectify_episode(episode, out, CAMERAS, encoder=ENCODER)

    assert sorted(p.name for p in out.iterdir()) == ["head.mp4", RECORD_NAME, "wrist.mp4"]
    for name, count, fps, shape in (("head", 4, 30.0, (480, 640, 3)), ("wrist", 3, 15.0, (240, 320, 3))):
        frames, written_fps = read_video(out / f"{name}.mp4")
        assert len(frames) == count and written_fps == pytest.approx(fps)
        assert all(frame.shape == shape for frame in frames)
        assert record["cameras"][name]["frames"] == count
        assert record["cameras"][name]["source_video"] == f"{name}.mp4"


def test_each_written_frame_is_the_source_frame_corrected_by_the_plan_of_the_sessions_calibration(
    episode, tmp_path
):
    out = tmp_path / "derived" / "episode_3"
    rectify_episode(episode, out, HEAD, encoder=ENCODER)
    plan = plan_rectification(good_intrinsics(), SIZE, SAME_SIZE)
    source, _fps = read_video(episode / "head.mp4")
    written, _fps = read_video(out / "head.mp4")
    for before, after in zip(source, written, strict=True):
        # Only the second encode separates them.
        assert np.abs(plan.remap(before).astype(int) - after.astype(int)).mean() < 6.0


def test_the_record_holds_each_cameras_plan_and_what_the_copy_adds_and_is_what_the_file_holds(episode, tmp_path):
    out = tmp_path / "derived" / "episode_3"
    record = rectify_episode(episode, out, CAMERAS, encoder=ENCODER)

    assert json.loads((out / RECORD_NAME).read_text()) == record
    assert sorted(record) == ["cameras", "version", "written_at"] and record["version"] == 1
    assert datetime.fromisoformat(record["written_at"]).tzinfo is not None
    frozen = episode.parent / HEAD_INTRINSICS
    plan = plan_rectification(load_intrinsics(frozen), SIZE, SAME_SIZE)
    assert record["cameras"]["head"] == {
        **plan.metadata(calibration_file=HEAD_INTRINSICS, calibration_sha256=sha256(frozen)),
        "calibration_source": "session",
        "source_video": "head.mp4",
        "frames": 4,
    }
    # What the plan's own record says of the correction is all there is to say of how it was applied.
    assert record["cameras"]["head"]["oversample"] == 1 and "samples_per_side" not in record["cameras"]["head"]
    wrist = record["cameras"]["wrist"]
    assert wrist["calibration"]["file"] == LEFT_WRIST_INTRINSICS and wrist["image_size_wh"] == [320, 240]
    assert wrist["calibration"]["calibrated_at"] == "2026-03-05T08:00:00+00:00"
    # A rectified camera's entry reads as the intrinsics of the corrected video.
    corrected = intrinsics_from_record(wrist, RECORD_NAME)
    assert corrected.image_size_wh == (320, 240) and not corrected.dist.any()


def test_the_geometry_asked_for_is_the_one_planned(episode, tmp_path):
    wide = OutputGeometry((480, 360), balance=1.0, fov_scale=1.1, allow_border=True)
    record = rectify_episode(
        episode, tmp_path / "derived" / "episode_3", {"head": CameraRectification("ego", wide)}, encoder=ENCODER
    )
    head = record["cameras"]["head"]
    assert (head["image_size_wh"], head["balance"], head["fov_scale"], head["allow_border"]) == (
        [480, 360],
        1.0,
        1.1,
        True,
    )
    assert (
        head["outside_share"] > 0.1
        and head["plan_id"] == plan_rectification(good_intrinsics(), SIZE, wide).plan_id
    )


def test_progress_is_reported_after_each_frame_with_the_frames_the_video_declares(episode, tmp_path):
    seen = []
    rectify_episode(
        episode,
        tmp_path / "derived" / "episode_3",
        CAMERAS,
        encoder=ENCODER,
        progress=lambda *report: seen.append(report),
    )
    assert seen == [("head", 1, 4), ("head", 2, 4), ("head", 3, 4), ("head", 4, 4)] + [
        ("wrist", 1, 3),
        ("wrist", 2, 3),
        ("wrist", 3, 3),
    ]


def test_the_recorded_session_is_left_exactly_as_it_was(episode, tmp_path, station):
    before = snapshot(episode.parent), snapshot(station)
    rectify_episode(
        episode, tmp_path / "derived" / "episode_3", CAMERAS, station_calibration_dir=station, encoder=ENCODER
    )
    assert (snapshot(episode.parent), snapshot(station)) == before


def test_the_published_episode_is_an_ordinary_directory_with_no_staging_left_beside_it(episode, tmp_path):
    out = tmp_path / "derived" / "episode_3"
    rectify_episode(episode, out, HEAD, encoder=ENCODER)
    assert [p.name for p in out.parent.iterdir()] == ["episode_3"]
    # A temporary directory is owner-only; the published one has whatever a plain mkdir would give it.
    umask = os.umask(0)
    os.umask(umask)
    assert stat.S_IMODE(out.stat().st_mode) == 0o777 & ~umask


def test_the_default_encoder_is_the_software_encoder_the_recorder_defaults_to():
    assert DEFAULT_ENCODER == "ffmpeg_h264" and DEFAULT_ENCODER in get_args(VideoEncoderKind)


def test_paths_may_be_given_as_strings(episode, tmp_path, station):
    out = tmp_path / "derived" / "episode_3"
    rectify_episode(str(episode), str(out), HEAD, station_calibration_dir=str(station), encoder=ENCODER)
    assert Path(out, "head.mp4").is_file()


# --- which calibration corrects a camera -----------------------------------------------------------------------


def test_the_calibration_frozen_in_the_takes_session_is_used_and_not_the_stations_current_one(
    episode, tmp_path, station
):
    record = rectify_episode(
        episode, tmp_path / "derived" / "episode_3", HEAD, station_calibration_dir=station, encoder=ENCODER
    )
    head = record["cameras"]["head"]
    assert head["calibration_source"] == "session" and head["source_K"] == camera_matrix().tolist()
    assert (
        head["calibration"]["sha256"]
        == sha256(episode.parent / HEAD_INTRINSICS)
        != sha256(station / HEAD_INTRINSICS)
    )


def test_a_camera_whose_session_holds_no_calibration_falls_back_to_the_stations_and_the_record_says_so(
    episode, tmp_path, station, caplog
):
    (episode.parent / HEAD_INTRINSICS).unlink()
    caplog.set_level("INFO", logger="isaaccapture.egocap.rectify_take")
    record = rectify_episode(
        episode, tmp_path / "derived" / "episode_3", CAMERAS, station_calibration_dir=station, encoder=ENCODER
    )
    head, wrist = record["cameras"]["head"], record["cameras"]["wrist"]
    assert (
        head["calibration_source"] == "station" and head["source_K"] == camera_matrix(505.0, 318.0, 242.0).tolist()
    )
    assert head["calibration"]["sha256"] == sha256(station / HEAD_INTRINSICS)
    assert wrist["calibration_source"] == "session"
    assert (
        f"rectified head.mp4: 4 frames with the station's {HEAD_INTRINSICS}, at an oversample of 1" in caplog.text
    )
    assert f"rectified wrist.mp4: 3 frames with the session's {LEFT_WRIST_INTRINSICS}" in caplog.text


@pytest.mark.parametrize("with_station", [False, True])
def test_a_camera_with_no_calibration_in_the_session_or_the_station_is_left_out_by_the_files_name(
    episode, tmp_path, station, with_station
):
    cameras = {**HEAD, "wrist": CameraRectification("wrist_left", SAME_SIZE)}
    (episode.parent / LEFT_WRIST_INTRINSICS).unlink()
    record = rectify_episode(
        episode,
        tmp_path / "derived" / "episode_3",
        cameras,
        station_calibration_dir=station if with_station else None,
        encoder=ENCODER,
    )
    assert record["cameras"]["wrist"] == {
        "rectified": False,
        "reason": f"neither the take's session nor the station holds {LEFT_WRIST_INTRINSICS}",
    }
    assert record["cameras"]["head"]["rectified"] is True


def test_a_session_calibration_that_cannot_be_read_leaves_the_camera_out_and_the_stations_is_not_taken_for_it(
    episode, tmp_path, station
):
    (episode.parent / HEAD_INTRINSICS).write_text("{ not json")
    record = rectify_episode(
        episode, tmp_path / "derived" / "episode_3", CAMERAS, station_calibration_dir=station, encoder=ENCODER
    )
    assert record["cameras"]["head"] == {"rectified": False, "reason": f"{HEAD_INTRINSICS} is not valid JSON"}
    assert record["cameras"]["wrist"]["rectified"] is True


def test_a_session_calibration_that_is_out_of_reach_is_not_passed_over_for_the_stations(
    episode, tmp_path, station
):
    # A link that leads back to itself: the file stands there and reading it fails, which is not "there is none".
    (episode.parent / HEAD_INTRINSICS).unlink()
    (episode.parent / HEAD_INTRINSICS).symlink_to(episode.parent / HEAD_INTRINSICS)
    record = rectify_episode(
        episode, tmp_path / "derived" / "episode_3", CAMERAS, station_calibration_dir=station, encoder=ENCODER
    )
    assert record["cameras"]["head"] == {"rectified": False, "reason": f"{HEAD_INTRINSICS} could not be read"}
    assert record["cameras"]["wrist"]["rectified"] is True


def test_a_station_whose_calibration_directory_is_out_of_reach_is_said_to_be_unreadable_not_to_hold_none(
    episode, tmp_path
):
    (episode.parent / HEAD_INTRINSICS).unlink()
    # Nothing can be looked up under a link that leads back to itself, and that is not the file being absent.
    locked = tmp_path / "locked"
    locked.symlink_to(locked)
    record = rectify_episode(
        episode, tmp_path / "derived" / "episode_3", CAMERAS, station_calibration_dir=locked, encoder=ENCODER
    )
    assert record["cameras"]["head"] == {"rectified": False, "reason": f"{HEAD_INTRINSICS} could not be read"}
    assert record["cameras"]["wrist"]["rectified"] is True


def test_a_fisheye_calibration_is_planned_with_its_own_model(episode, tmp_path):
    install(episode.parent, HEAD_INTRINSICS, fisheye_record(image_size_wh=list(SIZE)))
    record = rectify_episode(episode, tmp_path / "derived" / "episode_3", HEAD, encoder=ENCODER)
    head = record["cameras"]["head"]
    assert (head["source_model"], head["model"]) == ("fisheye", "pinhole") and len(head["source_dist_coeffs"]) == 4


def test_a_calibration_solved_on_the_stream_at_a_declared_divisor_corrects_the_full_size_video(episode, tmp_path):
    small = good_record(K=camera_matrix(250.0, 159.75, 119.75).tolist(), image_size_wh=[320, 240])
    install(episode.parent, HEAD_INTRINSICS, {**small, "stream": {"divisor": 2, "source_size_wh": [640, 480]}})
    record = rectify_episode(episode, tmp_path / "derived" / "episode_3", HEAD, encoder=ENCODER)
    head = record["cameras"]["head"]
    assert head["calibration_divisor"] == 2 and head["source_image_size_wh"] == [640, 480]
    assert head["source_K"] == [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]


@pytest.mark.parametrize("stamp", [None, "2", {"divisor": 3}, {"divisor": 2.0}, {"divisor": True}, {}])
def test_a_calibration_of_another_size_with_no_divisor_that_explains_it_is_a_refusal_for_that_camera_alone(
    episode, tmp_path, stamp
):
    small = good_record(K=camera_matrix(250.0, 159.75, 119.75).tolist(), image_size_wh=[320, 240], stream=stamp)
    install(episode.parent, HEAD_INTRINSICS, small)
    record = rectify_episode(episode, tmp_path / "derived" / "episode_3", CAMERAS, encoder=ENCODER)
    assert record["cameras"]["head"] == {
        "rectified": False,
        "reason": "the calibration was solved at 320x240, which is not the 640x480 picture",
    }
    assert record["cameras"]["wrist"]["rectified"] is True


# --- cameras that are left out ---------------------------------------------------------------------------------


def test_a_video_no_role_was_given_for_is_left_out_and_the_record_says_why(episode, tmp_path):
    out = tmp_path / "derived" / "episode_3"
    record = rectify_episode(episode, out, HEAD, encoder=ENCODER)
    assert record["cameras"]["wrist"] == {"rectified": False, "reason": "no camera role was given for this video"}
    assert not (out / "wrist.mp4").exists() and (out / "head.mp4").is_file()


def test_a_camera_whose_calibration_the_gates_refuse_is_left_out_with_the_gates_reasons(episode, tmp_path):
    out = tmp_path / "derived" / "episode_3"
    install(episode.parent, LEFT_WRIST_INTRINSICS, good_record(rms_calibrate_camera=0.9, charuco_squares=None))
    record = rectify_episode(episode, out, CAMERAS, encoder=ENCODER)
    wrist = record["cameras"]["wrist"]
    assert wrist["rectified"] is False and not (out / "wrist.mp4").exists()
    assert "the solve error is 0.90 px" in wrist["reason"] and "ChArUco board" in wrist["reason"]


def test_a_geometry_the_planner_refuses_for_one_lens_leaves_that_camera_out(episode, tmp_path):
    cameras = {**HEAD, "wrist": CameraRectification("wrist_left", OutputGeometry(SIZE, balance=1.0))}
    record = rectify_episode(episode, tmp_path / "derived" / "episode_3", cameras, encoder=ENCODER)
    wrist = record["cameras"]["wrist"]
    assert wrist["rectified"] is False and "of the corrected picture has no source pixel" in wrist["reason"]


def test_a_video_that_cannot_be_read_is_left_out_by_name(episode, tmp_path):
    (episode / "wrist.mp4").write_bytes(b"this is not a video" * 8)
    record = rectify_episode(episode, tmp_path / "derived" / "episode_3", CAMERAS, encoder=ENCODER)
    assert record["cameras"]["wrist"] == {"rectified": False, "reason": "wrist.mp4 could not be read"}


@pytest.mark.parametrize("declared_fps", [0.0, float("nan")])
def test_a_video_whose_container_declares_no_frame_rate_is_left_out_by_name(
    episode, tmp_path, monkeypatch, declared_fps
):
    open_video = cv2.VideoCapture

    class WristWithoutFrameRate:
        def __init__(self, video):
            self.name, self.capture = Path(video).name, open_video(video)

        def get(self, prop):
            silent = self.name == "wrist.mp4" and prop == cv2.CAP_PROP_FPS
            return declared_fps if silent else self.capture.get(prop)

        def read(self):
            return self.capture.read()

        def release(self):
            self.capture.release()

    monkeypatch.setattr(cv2, "VideoCapture", WristWithoutFrameRate)
    record = rectify_episode(episode, tmp_path / "derived" / "episode_3", CAMERAS, encoder=ENCODER)
    assert record["cameras"]["wrist"] == {"rectified": False, "reason": "wrist.mp4 could not be read"}
    assert record["cameras"]["head"]["frames"] == 4


def test_a_role_given_for_a_camera_the_episode_did_not_record_is_ignored(episode, tmp_path):
    cameras = {**CAMERAS, "absent": CameraRectification("wrist_right", SAME_SIZE)}
    record = rectify_episode(episode, tmp_path / "derived" / "episode_3", cameras, encoder=ENCODER)
    assert sorted(record["cameras"]) == ["head", "wrist"]


def test_dot_files_and_directories_named_like_videos_are_not_cameras(episode, tmp_path):
    (episode / "._head.mp4").write_bytes(b"resource fork")
    (episode / "folder.mp4").mkdir()
    record = rectify_episode(episode, tmp_path / "derived" / "episode_3", CAMERAS, encoder=ENCODER)
    assert sorted(record["cameras"]) == ["head", "wrist"]


def test_an_episode_none_of_whose_cameras_can_be_rectified_is_refused_and_nothing_is_created(episode, tmp_path):
    install(episode.parent, HEAD_INTRINSICS, good_record(rms_calibrate_camera=0.9))
    before = snapshot(tmp_path)
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(episode, default_rectified_dir(episode), HEAD, encoder=ENCODER)
    message = str(refused.value)
    assert message.startswith("no camera video could be rectified (")
    assert "head: the solve error is 0.90 px" in message and "wrist: no camera role was given" in message
    assert str(tmp_path) not in message and snapshot(tmp_path) == before


def test_an_episode_with_no_camera_video_is_refused(tmp_path):
    empty = tmp_path / "session" / "episode_0"
    empty.mkdir(parents=True)
    (empty.parent / "config.yaml").write_text("video_sources: []\n")
    with pytest.raises(RectifyTakeError, match=r"no camera video could be rectified \(the episode holds none\)"):
        rectify_episode(empty, tmp_path / "derived" / "episode_0", {}, encoder=ENCODER)


def test_an_episode_that_cannot_be_listed_is_said_to_be_unreadable_and_not_to_hold_no_video(
    episode, tmp_path, monkeypatch
):
    def not_permitted(directory):
        raise PermissionError(13, "Permission denied", str(directory))

    monkeypatch.setattr(rectify_take.os, "listdir", not_permitted)
    before = snapshot(tmp_path)
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(episode, tmp_path / "derived" / "episode_3", CAMERAS, encoder=ENCODER)
    assert str(refused.value) == "episode_3 could not be read" and snapshot(tmp_path) == before


@pytest.mark.skipif(os.geteuid() == 0, reason="the superuser lists a directory whatever its permissions say")
@pytest.mark.parametrize("mode", [0o000, 0o100])
def test_an_episode_directory_that_may_not_be_listed_is_refused_in_words(episode, tmp_path, mode):
    episode.chmod(mode)
    try:
        with pytest.raises(RectifyTakeError) as refused:
            rectify_episode(episode, tmp_path / "derived" / "episode_3", CAMERAS, encoder=ENCODER)
    finally:
        episode.chmod(0o700)
    assert str(refused.value) == "episode_3 could not be read"


# --- a take that has left the session it was recorded in -------------------------------------------------------


@pytest.fixture
def copied_take(episode, tmp_path):
    """The episode copied to another place without its session, as a take carried off on its own."""
    copy = tmp_path / "carried off" / "episode_3"
    shutil.copytree(episode, copy)
    install(tmp_path / "carried off", HEAD_INTRINSICS, good_record())
    return copy


def test_a_take_outside_its_recorded_session_is_refused_because_nothing_says_how_its_video_was_recorded(
    copied_take, tmp_path, no_video_is_opened
):
    before = snapshot(tmp_path)
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(copied_take, tmp_path / "derived" / "episode_3", HEAD, encoder=ENCODER)
    assert str(refused.value) == TAKE_OUTSIDE_SESSION and snapshot(tmp_path) == before


def test_a_take_outside_its_session_is_rectified_when_the_caller_states_its_video_was_recorded_as_received(
    copied_take, tmp_path
):
    record = rectify_episode(
        copied_take, tmp_path / "derived" / "episode_3", HEAD, encoder=ENCODER, video_as_received=True
    )
    assert record["cameras"]["head"]["rectified"] is True


def test_a_take_outside_its_session_that_carries_a_record_of_its_own_is_read_by_that_record(copied_take, tmp_path):
    install(copied_take.parent, LEFT_WRIST_INTRINSICS, good_record())
    left = {"rectified": False, "reason": "no camera role was given for this video"}
    (copied_take / RECORD_NAME).write_text(json.dumps({"version": 1, "cameras": {"head": {}, "wrist": left}}))
    record = rectify_episode(copied_take, tmp_path / "derived" / "episode_3", CAMERAS, encoder=ENCODER)
    # The record speaks for the take: one camera was recorded corrected, the other was left alone and may be.
    assert record["cameras"]["head"] == {"rectified": False, "reason": "this video was recorded already corrected"}
    assert record["cameras"]["wrist"]["rectified"] is True


def test_what_the_caller_states_does_not_stand_against_a_record_that_says_the_video_was_corrected(
    episode, tmp_path
):
    (episode.parent / RECORD_NAME).write_text(json.dumps({"version": 1, "cameras": {"head": {}}}))
    record = rectify_episode(
        episode, tmp_path / "derived" / "episode_3", CAMERAS, encoder=ENCODER, video_as_received=True
    )
    assert record["cameras"]["head"] == {"rectified": False, "reason": "this video was recorded already corrected"}
    assert record["cameras"]["wrist"]["rectified"] is True


# --- a take that was recorded already corrected ----------------------------------------------------------------


def test_a_camera_the_session_says_was_recorded_corrected_is_refused_and_the_others_are_still_rectified(
    episode, tmp_path
):
    applied = plan_rectification(good_intrinsics(), SIZE, SAME_SIZE).metadata()
    (episode.parent / RECORD_NAME).write_text(json.dumps({"version": 1, "cameras": {"head": applied}}))
    out = tmp_path / "derived" / "episode_3"
    record = rectify_episode(episode, out, CAMERAS, encoder=ENCODER)
    assert record["cameras"]["head"] == {"rectified": False, "reason": "this video was recorded already corrected"}
    assert record["cameras"]["wrist"]["rectified"] is True and not (out / "head.mp4").exists()


def test_a_rectified_copy_is_not_rectified_a_second_time(episode, tmp_path, station):
    copy = tmp_path / "derived" / "episode_3"
    rectify_episode(episode, copy, HEAD, encoder=ENCODER)
    # The copy's own directory holds no calibration, and the station's would be applied to corrected video.
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(
            copy, tmp_path / "again" / "episode_3", HEAD, station_calibration_dir=station, encoder=ENCODER
        )
    assert str(refused.value) == (
        "no camera video could be rectified (head: this video was recorded already corrected)"
    )
    assert not (tmp_path / "again").exists()


def test_a_camera_a_record_lists_as_left_alone_may_still_be_rectified(episode, tmp_path):
    left_alone = {"cameras": {"head": {"rectified": False, "reason": "no camera role was given for this video"}}}
    (episode / RECORD_NAME).write_text(json.dumps(left_alone))
    record = rectify_episode(episode, tmp_path / "derived" / "episode_3", HEAD, encoder=ENCODER)
    assert record["cameras"]["head"]["rectified"] is True


@pytest.mark.parametrize("entry", [True, "rectified", {"rectified": "no"}, {}, None])
def test_a_camera_listed_in_any_other_way_counts_as_recorded_corrected(episode, tmp_path, entry):
    (episode.parent / RECORD_NAME).write_text(json.dumps({"cameras": {"head": entry}}))
    record = rectify_episode(episode, tmp_path / "derived" / "episode_3", CAMERAS, encoder=ENCODER)
    assert record["cameras"]["head"]["reason"] == "this video was recorded already corrected"


@pytest.mark.parametrize("content", ["{ not json", "[]", '{"cameras": ["head"]}', '{"version": 1}'])
def test_a_record_that_cannot_be_read_leaves_every_camera_out_because_what_it_says_is_unknown(
    episode, tmp_path, content
):
    (episode.parent / RECORD_NAME).write_text(content)
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(episode, tmp_path / "derived" / "episode_3", CAMERAS, encoder=ENCODER)
    # In the words every reader of a take's record uses, since they all ask the one function.
    assert str(refused.value) == (
        f"no camera video could be rectified (head: {RECORD_UNREADABLE}; wrist: {RECORD_UNREADABLE})"
    )


# --- where the copy may go -------------------------------------------------------------------------------------


def test_the_default_place_is_a_rectified_sibling_of_the_session(episode):
    assert default_rectified_dir(episode) == episode.parent.parent.resolve() / "session_rectified" / "episode_3"


def test_the_default_place_is_beside_the_real_session_when_the_episode_is_reached_through_a_link(
    episode, tmp_path
):
    link = tmp_path / "shortcut"
    link.symlink_to(episode, target_is_directory=True)
    assert default_rectified_dir(link) == default_rectified_dir(episode)


def test_the_default_place_is_accepted_and_written(episode):
    out = default_rectified_dir(episode)
    rectify_episode(episode, out, HEAD, encoder=ENCODER)
    assert (out / "head.mp4").is_file() and (out / RECORD_NAME).is_file()
    # Beside the session, never inside it.
    assert sorted(p.name for p in episode.parent.parent.iterdir()) == ["session", "session_rectified"]


@pytest.mark.parametrize(
    "place",
    [
        "data/studio/session/episode_3",
        "data/studio/session/episode_3/rectified",
        "data/studio/session/episode_9",
        "data/studio/session/rectified/episode_3",
        "data/studio/session/missing/../episode_9",
        "data/studio/session",
        "data/studio",
        "data",
        "link_to_session/episode_9",
        "link_to_episode",
        "link_to_episode/rectified",
        "link_to_studio",
        "link_to_studio/session/deeper/episode_3",
    ],
)
def test_an_output_in_at_or_around_the_recorded_session_is_refused_before_anything_is_written(
    episode, tmp_path, place
):
    (tmp_path / "link_to_session").symlink_to(episode.parent, target_is_directory=True)
    (tmp_path / "link_to_episode").symlink_to(episode, target_is_directory=True)
    (tmp_path / "link_to_studio").symlink_to(episode.parent.parent, target_is_directory=True)
    before = snapshot(tmp_path)
    with pytest.raises(RectifyTakeError, match=OUTSIDE) as refused:
        rectify_episode(episode, tmp_path / place, CAMERAS, encoder=ENCODER)
    assert str(tmp_path) not in str(refused.value) and snapshot(tmp_path) == before


@pytest.mark.parametrize(
    "place",
    ["DATA/STUDIO/SESSION/episode_9", "data/studio/Session/episode_3/rect", "data/Studio/session/new/copy"],
)
def test_another_spelling_of_the_session_on_a_volume_that_ignores_case_is_the_session(episode, tmp_path, place):
    if not (tmp_path / "DATA").exists():
        pytest.skip("this volume tells upper case from lower")
    before = snapshot(tmp_path)
    with pytest.raises(RectifyTakeError, match=OUTSIDE):
        rectify_episode(episode, tmp_path / place, CAMERAS, encoder=ENCODER)
    assert snapshot(tmp_path) == before


def test_an_episode_given_through_a_link_still_protects_its_real_session(episode, tmp_path):
    link = tmp_path / "shortcut"
    link.symlink_to(episode, target_is_directory=True)
    with pytest.raises(RectifyTakeError, match=OUTSIDE):
        rectify_episode(link, episode.parent / "episode_9", HEAD, encoder=ENCODER)
    # Beside the link is not beside the recording, so it is an acceptable place.
    record = rectify_episode(link, tmp_path / "episode_9", HEAD, encoder=ENCODER)
    assert (tmp_path / "episode_9" / "head.mp4").is_file()
    assert record["cameras"]["head"]["calibration_source"] == "session"


@pytest.fixture
def linked_episode(episode, tmp_path):
    """A session whose episode is a link to storage elsewhere: the session directory still holds its files."""
    storage = tmp_path / "disk2" / "store"
    storage.mkdir(parents=True)
    shutil.move(episode, storage / "episode_3")
    episode.symlink_to(storage / "episode_3", target_is_directory=True)
    return episode


@pytest.mark.parametrize(
    "place",
    ["data/studio/session/rectified/episode_3", "data/studio/session/episode_9", "disk2/store/episode_9", "disk2"],
)
def test_an_episode_linked_inside_its_session_protects_the_session_it_is_named_in_and_where_it_is_stored(
    linked_episode, tmp_path, place
):
    before = snapshot(tmp_path)
    with pytest.raises(RectifyTakeError, match=OUTSIDE):
        rectify_episode(linked_episode, tmp_path / place, HEAD, encoder=ENCODER)
    assert snapshot(tmp_path) == before


def test_an_episode_linked_inside_its_session_is_corrected_with_that_sessions_calibration(
    linked_episode, tmp_path
):
    record = rectify_episode(linked_episode, tmp_path / "derived" / "episode_3", HEAD, encoder=ENCODER)
    head = record["cameras"]["head"]
    assert head["calibration_source"] == "session"
    assert head["calibration"]["sha256"] == sha256(linked_episode.parent / HEAD_INTRINSICS)


def test_a_session_file_where_the_episode_is_stored_is_read_after_the_one_it_is_named_in(linked_episode, tmp_path):
    stored = linked_episode.resolve().parent
    install(stored, HEAD_INTRINSICS, good_record(K=camera_matrix(480.0).tolist()))
    install(stored, LEFT_WRIST_INTRINSICS, good_record(K=camera_matrix(480.0).tolist()))
    (linked_episode.parent / LEFT_WRIST_INTRINSICS).unlink()
    record = rectify_episode(linked_episode, tmp_path / "derived" / "episode_3", CAMERAS, encoder=ENCODER)
    assert record["cameras"]["head"]["source_K"] == camera_matrix().tolist()
    assert record["cameras"]["wrist"]["source_K"] == camera_matrix(480.0).tolist()


def test_an_existing_rectified_episode_is_never_replaced(episode, tmp_path):
    out = tmp_path / "derived" / "episode_3"
    out.mkdir(parents=True)
    (out / "head.mp4").write_bytes(b"an earlier result")
    before = snapshot(tmp_path)
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(episode, out, CAMERAS, encoder=ENCODER)
    assert str(refused.value) == "episode_3 already exists; a rectified episode is never replaced"
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize(
    "existing", ["an empty directory", "a file", "a link to nowhere", "a link to a directory"]
)
@pytest.mark.parametrize("spelling", ["derived/episode_3", "derived/missing/../episode_3"])
def test_anything_already_at_the_output_is_a_refusal_however_the_output_is_spelled(
    episode, tmp_path, existing, spelling
):
    out = tmp_path / "derived" / "episode_3"
    out.parent.mkdir()
    if existing == "an empty directory":
        out.mkdir()
    elif existing == "a file":
        out.write_text("in the way")
    elif existing == "a link to nowhere":
        out.symlink_to(tmp_path / "nowhere" / "episode_3")
    else:
        (tmp_path / "elsewhere").mkdir()
        out.symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    before = snapshot(tmp_path)
    with pytest.raises(RectifyTakeError, match="already exists; a rectified episode is never replaced"):
        rectify_episode(episode, tmp_path / spelling, HEAD, encoder=ENCODER)
    assert snapshot(tmp_path) == before and not (tmp_path / "nowhere").exists()


def test_a_link_to_nowhere_at_the_output_is_named_as_it_was_found(episode, tmp_path):
    out = tmp_path / "derived" / "episode_3"
    out.parent.mkdir()
    out.symlink_to(tmp_path / "nowhere" / "target_that_is_not_there")
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(episode, out, HEAD, encoder=ENCODER)
    assert str(refused.value) == "episode_3 already exists; a rectified episode is never replaced"


def recorded_episode(tmp_path, video_frames, time_rows):
    """An episode as the recorder lays it out: one camera's video beside the rows of its frame times."""
    directory = write_bare_episode(
        tmp_path / "data" / "session" / "episode_5",
        camera="head",
        video_frames=video_frames,
        camera_rows=time_rows,
    )
    (directory / "head.mp4").unlink()
    write_video(directory / "head.mp4", frames=video_frames)
    (directory.parent / "config.yaml").write_text("video_sources: []\n")
    install(directory.parent, HEAD_INTRINSICS, good_record())
    return directory


def test_a_video_with_as_many_frames_as_the_take_recorded_is_copied_whole(tmp_path):
    take = recorded_episode(tmp_path, video_frames=5, time_rows=5)
    record = rectify_episode(take, tmp_path / "derived" / "episode_5", HEAD, encoder=ENCODER)
    assert record["cameras"]["head"]["frames"] == 5


@pytest.mark.parametrize("time_rows", [12, 3])
def test_a_video_that_does_not_hold_the_frames_the_take_recorded_is_refused_and_nothing_is_left(
    tmp_path, time_rows
):
    take = recorded_episode(tmp_path, video_frames=5, time_rows=time_rows)
    before = snapshot(tmp_path)
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(take, tmp_path / "derived" / "episode_5", HEAD, encoder=ENCODER)
    assert str(refused.value) == (
        f"head.mp4 gave 5 frames and the take recorded {time_rows}: the video is damaged, so no copy was made "
        "of it"
    )
    assert snapshot(tmp_path) == before


def test_a_disk_that_fails_while_the_copy_is_being_laid_out_is_told_in_words(episode, tmp_path, monkeypatch):
    real = Path.mkdir

    def failing(self, *args, **kwargs):
        if self.name == "episode_3" and ".staging-" in self.parent.name:
            raise OSError(28, "No space left on device", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", failing)
    before = snapshot(tmp_path)
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(episode, tmp_path / "derived" / "episode_3", HEAD, encoder=ENCODER)
    assert str(refused.value) == "episode_3: the rectified episode could not be written"
    assert snapshot(tmp_path) == before


def test_something_that_is_not_an_episode_directory_is_refused_by_name(tmp_path):
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(
            tmp_path / "session" / "episode_7", tmp_path / "derived" / "episode_7", {}, encoder=ENCODER
        )
    assert str(refused.value) == "episode_7 is not a recorded episode"
    (tmp_path / "episode_8").write_text("a file where an episode was named")
    with pytest.raises(RectifyTakeError, match="^episode_8 is not a recorded episode$"):
        rectify_episode(tmp_path / "episode_8", tmp_path / "derived" / "episode_8", {}, encoder=ENCODER)


def test_an_episode_that_cannot_be_looked_at_is_said_to_be_unreadable_and_not_to_be_no_episode(tmp_path):
    # A name longer than a file system takes: looking it up fails, and not because nothing is there.
    unreachable = tmp_path / ("e" * 300)
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(unreachable, tmp_path / "derived" / "episode_9", {}, encoder=ENCODER)
    assert str(refused.value) == f"{unreachable.name} could not be read"


# --- what is refused before any video is opened ----------------------------------------------------------------


@pytest.fixture
def no_video_is_opened(monkeypatch):
    def opened(video):
        raise AssertionError(f"{video} was opened")

    monkeypatch.setattr(cv2, "VideoCapture", opened)


def test_an_unknown_encoder_is_refused_before_anything_is_read_or_written(episode, tmp_path, no_video_is_opened):
    before = snapshot(tmp_path)
    with pytest.raises(RectifyTakeError, match="the video encoder 'h265' is not supported"):
        rectify_episode(episode, tmp_path / "derived" / "episode_3", HEAD, encoder="h265")
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("encoder", ["ffmpeg_h264", "ffmpeg_h264_nvenc"])
def test_an_encoder_that_needs_ffmpeg_is_refused_before_anything_is_read_when_ffmpeg_is_not_there(
    episode, tmp_path, monkeypatch, no_video_is_opened, encoder
):
    asked = []
    monkeypatch.setattr(shutil, "which", lambda program: asked.append(program))
    before = snapshot(tmp_path)
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(episode, tmp_path / "derived" / "episode_3", HEAD, encoder=encoder)
    assert str(refused.value) == f"the video encoder '{encoder}' needs ffmpeg, which was not found"
    assert asked == ["ffmpeg"] and snapshot(tmp_path) == before


def test_the_encoder_that_needs_no_ffmpeg_is_not_refused_for_its_absence(episode, tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda program: None)
    rectify_episode(episode, tmp_path / "derived" / "episode_3", HEAD, encoder=ENCODER)
    assert (tmp_path / "derived" / "episode_3" / "head.mp4").is_file()


def test_an_ffmpeg_encoder_passes_the_check_when_ffmpeg_is_there(episode, tmp_path, monkeypatch):
    opened = []

    def create(encoder, path, width, height, fps):
        opened.append((encoder, width, height, fps))
        return FailingWriter(None)

    monkeypatch.setattr(shutil, "which", lambda program: f"/usr/bin/{program}")
    monkeypatch.setattr(rectify_take, "create_video_writer", create)
    rectify_episode(episode, tmp_path / "derived" / "episode_3", HEAD)
    assert opened == [(DEFAULT_ENCODER, 640, 480, 30.0)]


@pytest.mark.parametrize(
    "geometry, reason",
    [
        (OutputGeometry((641, 481)), "wrist: the output size must be even in both directions, and 641x481 is not"),
        (OutputGeometry((0, 480)), "wrist: the output size must be two positive whole numbers of pixels"),
        (OutputGeometry(SIZE, balance=2.0), "wrist: the balance must be a number from 0"),
    ],
)
def test_an_output_size_or_geometry_that_cannot_work_is_refused_for_its_camera_before_anything_is_read(
    episode, tmp_path, no_video_is_opened, geometry, reason
):
    cameras = {**HEAD, "wrist": CameraRectification("wrist_left", geometry)}
    before = snapshot(tmp_path)
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(episode, tmp_path / "derived" / "episode_3", cameras, encoder=ENCODER)
    assert str(refused.value).startswith(reason) and snapshot(tmp_path) == before


def test_a_role_that_is_no_station_role_is_refused_with_the_roles_there_are(episode, tmp_path, no_video_is_opened):
    cameras = {"head": CameraRectification("head", SAME_SIZE)}
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(episode, tmp_path / "derived" / "episode_3", cameras, encoder=ENCODER)
    assert str(refused.value) == "head: 'head' is not a camera role (ego, wrist_left, wrist_right)"


# --- a reduction one pass would alias --------------------------------------------------------------------------


SMALL = OutputGeometry((160, 120))


def test_a_large_reduction_is_corrected_at_the_oversample_it_needs_where_asked_and_the_record_says_which(
    episode, tmp_path, caplog
):
    cameras = {
        "head": CameraRectification("ego", SAME_SIZE, oversample_as_needed=True),
        "wrist": CameraRectification("wrist_left", SMALL, oversample_as_needed=True),
    }
    out = tmp_path / "derived" / "episode_3"
    caplog.set_level("INFO", logger="isaaccapture.egocap.rectify_take")
    record = rectify_episode(episode, out, cameras, encoder=ENCODER)

    head, wrist = record["cameras"]["head"], record["cameras"]["wrist"]
    one_pass = plan_rectification(good_intrinsics(), SIZE, SMALL)
    assert (
        one_pass.source_pixels_per_output_pixel.worst > 2 * ALIASING_RATIO and one_pass.suggested_oversample == 3
    )
    # Corrected three times as large a side and box-filtered down: the pass skips nothing, and the picture and
    # its camera are the ones asked for.
    assert (wrist["oversample"], wrist["table_size_wh"], wrist["image_size_wh"]) == (3, [480, 360], [160, 120])
    assert wrist["source_pixels_per_output_pixel"]["worst"] <= ALIASING_RATIO and wrist["K"] == one_pass.K.tolist()
    # A camera whose one pass skips nothing is corrected in one pass.
    assert (head["oversample"], head["table_size_wh"]) == (1, [640, 480])
    assert f"rectified wrist.mp4: 3 frames with the session's {LEFT_WRIST_INTRINSICS}, at an oversample of 3" in (
        caplog.text
    )
    plan = plan_rectification(good_intrinsics(), SIZE, OutputGeometry((160, 120), oversample=3))
    source, _fps = read_video(episode / "wrist.mp4")
    written, _fps = read_video(out / "wrist.mp4")
    assert written[0].shape == (120, 160, 3)
    assert np.abs(plan.remap(source[0]).astype(int) - written[0].astype(int)).mean() < 6.0


def test_without_being_asked_a_copy_is_made_at_the_oversample_its_geometry_states_as_a_station_records(
    episode, tmp_path
):
    cameras = {"wrist": CameraRectification("wrist_left", SMALL)}
    out = tmp_path / "derived" / "episode_3"
    wrist = rectify_episode(episode, out, cameras, encoder=ENCODER)["cameras"]["wrist"]
    assert CameraRectification("wrist_left", SMALL).oversample_as_needed is False
    assert (wrist["oversample"], wrist["table_size_wh"]) == (1, [160, 120])
    assert wrist["source_pixels_per_output_pixel"]["worst"] > 2 * ALIASING_RATIO
    plan = plan_rectification(good_intrinsics(), SIZE, SMALL)
    source, _fps = read_video(episode / "wrist.mp4")
    written, _fps = read_video(out / "wrist.mp4")
    assert np.abs(plan.remap(source[0]).astype(int) - written[0].astype(int)).mean() < 6.0


@pytest.mark.parametrize(
    "stated, as_needed, used",
    [
        pytest.param(2, False, 2, id="stated and kept"),
        pytest.param(2, True, 3, id="stated too low and raised"),
        pytest.param(4, True, 4, id="stated above what is needed and kept"),
    ],
)
def test_an_oversample_the_geometry_states_is_kept_unless_more_is_needed_and_asked_for(
    episode, tmp_path, stated, as_needed, used
):
    geometry = OutputGeometry((160, 120), oversample=stated)
    cameras = {"wrist": CameraRectification("wrist_left", geometry, as_needed)}
    wrist = rectify_episode(episode, tmp_path / "derived" / "episode_3", cameras, encoder=ENCODER)["cameras"][
        "wrist"
    ]
    assert (wrist["oversample"], wrist["table_size_wh"]) == (used, [160 * used, 120 * used])
    assert (
        wrist["plan_id"]
        == plan_rectification(good_intrinsics(), SIZE, OutputGeometry((160, 120), oversample=used)).plan_id
    )


# --- the files of a session whose video was recorded corrected -------------------------------------------------


def _session_of_a_corrected_run(episode, layout):
    """Lay the take's session out as a run that corrected the head camera leaves it; returns the lens file."""
    lens = good_record(rms_calibrate_camera=0.125)
    applied = plan_rectification(intrinsics_from_record(dict(lens), HEAD_INTRINSICS), SIZE, SAME_SIZE).metadata(
        calibration_file=HEAD_INTRINSICS, calibration_sha256="0" * 64
    )
    (episode.parent / RECORD_NAME).write_text(json.dumps({"version": 1, "cameras": {"head": applied}}))
    if layout == "lens under its own name":
        # The role's own file describes the recorded picture, and the lens is carried beside it.
        install(episode.parent, HEAD_INTRINSICS, applied)
        return install(episode.parent, HEAD_LENS_INTRINSICS, lens)
    return install(episode.parent, HEAD_INTRINSICS, lens)


@pytest.mark.parametrize("layout", ["lens under its own name", "lens under the role's name"])
def test_a_take_recorded_corrected_is_left_alone_in_either_session_layout_and_the_other_cameras_are_rectified(
    episode, tmp_path, layout
):
    _session_of_a_corrected_run(episode, layout)
    record = rectify_episode(episode, tmp_path / "derived" / "episode_3", CAMERAS, encoder=ENCODER)
    assert record["cameras"]["head"] == {"rectified": False, "reason": "this video was recorded already corrected"}
    wrist = record["cameras"]["wrist"]
    # A camera the run left alone keeps its lens under the role's own name.
    assert wrist["rectified"] is True and wrist["calibration"]["file"] == LEFT_WRIST_INTRINSICS


@pytest.mark.parametrize("layout", ["lens under its own name", "lens under the role's name"])
def test_the_lens_a_role_is_corrected_with_is_the_sessions_lens_file_and_never_the_corrected_pictures_camera(
    episode, tmp_path, layout
):
    lens = _session_of_a_corrected_run(episode, layout)
    # The wrist video, which the run did not correct, asked for with the head camera's lens.
    cameras = {"wrist": CameraRectification("ego", OutputGeometry((320, 240)))}
    wrist = rectify_episode(episode, tmp_path / "derived" / "episode_3", cameras, encoder=ENCODER)["cameras"][
        "wrist"
    ]
    assert wrist["rectified"] is True and wrist["calibration_source"] == "session"
    assert wrist["calibration"]["file"] == lens.name and wrist["calibration"]["sha256"] == sha256(lens)
    assert wrist["calibration"]["rms_px"] == 0.125 and any(wrist["source_dist_coeffs"])


def test_a_lens_file_under_its_lens_name_is_used_before_the_stations_file(episode, tmp_path, station):
    _session_of_a_corrected_run(episode, "lens under its own name")
    cameras = {"wrist": CameraRectification("ego", OutputGeometry((320, 240)))}
    record = rectify_episode(
        episode, tmp_path / "derived" / "episode_3", cameras, station_calibration_dir=station, encoder=ENCODER
    )
    assert record["cameras"]["wrist"]["calibration"]["file"] == HEAD_LENS_INTRINSICS
    assert record["cameras"]["wrist"]["calibration_source"] == "session"


@pytest.mark.parametrize("name", [HEAD_LENS_INTRINSICS, LEFT_WRIST_LENS_INTRINSICS])
def test_a_session_that_holds_a_lens_file_and_no_record_leaves_every_camera_out_as_unknown(
    episode, tmp_path, name
):
    install(episode.parent, name, good_record())
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(episode, tmp_path / "derived" / "episode_3", CAMERAS, encoder=ENCODER)
    assert (
        str(refused.value)
        == f"no camera video could be rectified (head: {RECORD_MISSING}; wrist: {RECORD_MISSING})"
    )
    assert not (tmp_path / "derived").exists()


# --- failures while writing ------------------------------------------------------------------------------------


class FailingWriter:
    """A video writer that accepts frames and then fails where it is told to."""

    def __init__(self, fail_on):
        self.fail_on = fail_on
        self.released = False

    def write(self, frame):
        if self.fail_on == "write":
            raise VideoEncodingFailed("ffmpeg encode backlog (path=/somewhere/private/head.mp4)")

    def release(self):
        self.released = True
        if self.fail_on == "release":
            raise VideoEncodingFailed("ffmpeg failed (returncode=1) for /somewhere/private/head.mp4")


@pytest.mark.parametrize("fail_on", ["open", "write", "release"])
def test_a_writer_that_fails_ends_the_whole_attempt_with_no_path_in_the_message_and_nothing_left(
    episode, tmp_path, monkeypatch, fail_on
):
    writers = []

    def create(encoder, path, width, height, fps):
        if fail_on == "open":
            raise FileNotFoundError(2, "No such file or directory", "ffmpeg")
        writers.append(FailingWriter(fail_on))
        return writers[-1]

    monkeypatch.setattr(rectify_take, "create_video_writer", create)
    out = tmp_path / "deep" / "derived" / "episode_3"
    before = snapshot(tmp_path)
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(episode, out, CAMERAS, encoder=ENCODER)

    assert str(refused.value) == "head.mp4: the rectified video could not be written"
    assert isinstance(refused.value.__cause__, (VideoEncodingFailed, FileNotFoundError))
    assert all(writer.released for writer in writers)
    # Neither the episode, its staging directory nor the directories made to hold them are left.
    assert not (tmp_path / "deep").exists() and snapshot(tmp_path) == before


def test_a_failed_attempt_leaves_a_directory_that_was_there_before_it(episode, tmp_path, monkeypatch):
    def create(encoder, path, width, height, fps):
        raise FileNotFoundError(2, "No such file or directory", "ffmpeg")

    monkeypatch.setattr(rectify_take, "create_video_writer", create)
    (tmp_path / "derived").mkdir()
    with pytest.raises(RectifyTakeError):
        rectify_episode(episode, tmp_path / "derived" / "new" / "episode_3", HEAD, encoder=ENCODER)
    assert list((tmp_path / "derived").iterdir()) == []


def test_a_callers_own_failure_in_progress_is_not_mistaken_for_a_writer_failure_and_leaves_nothing(
    episode, tmp_path
):
    class Cancelled(Exception):
        pass

    def cancel(camera, done, declared):
        raise Cancelled

    out = tmp_path / "derived" / "episode_3"
    with pytest.raises(Cancelled):
        rectify_episode(episode, out, HEAD, encoder=ENCODER, progress=cancel)
    assert not out.parent.exists()


def test_a_destination_that_appears_while_the_copy_is_being_written_is_left_alone(episode, tmp_path):
    out = tmp_path / "derived" / "episode_3"

    def someone_else_publishes_first(camera, done, declared):
        out.mkdir(exist_ok=True)
        (out / "head.mp4").write_bytes(b"someone else's result")

    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(episode, out, HEAD, encoder=ENCODER, progress=someone_else_publishes_first)
    assert str(refused.value) == "episode_3: the rectified episode could not be written"
    assert isinstance(refused.value.__cause__, OSError)
    # The directory this attempt made holds another's work by now, and stays.
    assert [p.name for p in out.parent.iterdir()] == ["episode_3"]
    assert [p.name for p in out.iterdir()] == ["head.mp4"]
    assert (out / "head.mp4").read_bytes() == b"someone else's result"


def test_a_destination_that_cannot_be_created_is_refused_by_name_with_no_path(episode, tmp_path):
    (tmp_path / "in_the_way").write_text("a file where a directory is needed")
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(episode, tmp_path / "in_the_way" / "episode_3", HEAD, encoder=ENCODER)
    assert str(refused.value) == "episode_3: the rectified episode could not be written"
    assert (tmp_path / "in_the_way").read_text() == "a file where a directory is needed"
