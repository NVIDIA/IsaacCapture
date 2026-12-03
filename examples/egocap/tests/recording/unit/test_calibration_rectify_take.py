# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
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

from egocap.calibration import files, rectification_files, rectify_take
from egocap.calibration.files import (
    HEAD_INTRINSICS,
    HEAD_LENS_INTRINSICS,
    LEFT_WRIST_INTRINSICS,
    LEFT_WRIST_LENS_INTRINSICS,
    RIGHT_WRIST_INTRINSICS,
    intrinsics_from_record,
    load_intrinsics,
)
from egocap.calibration.rectification_files import (
    RECORD_MISSING,
    RECORD_UNREADABLE,
    TAKE_OUTSIDE_SESSION,
    take_lens_file,
    take_sessions,
)
from egocap.calibration.rectify import (
    ALIASING_RATIO,
    OutputGeometry,
    RectificationError,
    plan_rectification,
    share_text,
)
from egocap.calibration.rectify_take import (
    DEFAULT_ENCODER,
    DEFAULT_OUTPUT_SIZE_WH,
    DEFAULT_QUALITY,
    QUALITY_RANGES,
    RECORD_NAME,
    CameraRectification,
    RectifyTakeError,
    checked_quality,
    default_rectified_dir,
    encoder_problem,
    other_cameras_lens,
    plan_for_video,
    rectified_notes,
    rectify_episode,
)
from egocap.recording.video_writer_backends import (
    VideoEncoderKind,
    VideoEncodingFailed,
    create_video_writer,
    resolve_video_encoder_options,
)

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


#: The question put to the computer's own ffmpeg, kept for the tests of the question itself.
ASK_FFMPEG = rectify_take._ffmpeg_encoders if hasattr(rectify_take, "_ffmpeg_encoders") else None


@pytest.fixture(autouse=True)
def an_ffmpeg_that_is_not_asked(monkeypatch):
    # Whichever ffmpeg a test names is taken to have every encoder: what this computer's has is not the test's.
    monkeypatch.setattr(rectify_take, "_ffmpeg_encoders", lambda program: None, raising=False)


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


def uncounted(frames):
    """The note of a copy whose take has no frame-time rows, as the ``episode`` fixture has none."""
    return (
        f"the take does not say how many frames it recorded, so the copy's {frames} could not be checked against "
        "it: a video cut short gives a shorter copy"
    )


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
    assert sorted(record) == ["cameras", "encoder", "version", "written_at"] and record["version"] == 1
    # The encoder used here has no quality to set, and the record says so.
    assert record["encoder"] == {"name": ENCODER, "quality": None}
    assert datetime.fromisoformat(record["written_at"]).tzinfo is not None
    frozen = episode.parent / HEAD_INTRINSICS
    plan = plan_rectification(load_intrinsics(frozen), SIZE, SAME_SIZE)
    assert record["cameras"]["head"] == {
        **plan.metadata(calibration_file=HEAD_INTRINSICS, calibration_sha256=sha256(frozen)),
        "calibration_source": "session",
        "source_video": "head.mp4",
        "frames": 4,
        # The fixture is a directory of videos with no frame-time rows.
        "frame_count_checked": False,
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
    # The record of what was done can be read by whoever can read the video beside it.
    assert stat.S_IMODE((out / RECORD_NAME).stat().st_mode) == 0o666 & ~umask
    assert stat.S_IMODE((out / "head.mp4").stat().st_mode) == stat.S_IMODE((out / RECORD_NAME).stat().st_mode)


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


@pytest.mark.skipif(os.geteuid() == 0, reason="the superuser reads a file whatever its permissions say")
def test_a_session_calibration_that_is_out_of_reach_is_not_passed_over_for_the_stations(
    episode, tmp_path, station
):
    # A file that may not be read: it stands there and reading it fails, which is not "there is none".
    (episode.parent / HEAD_INTRINSICS).chmod(0o000)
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


@pytest.mark.parametrize("whose", ["the take's session", "the station"])
def test_a_calibration_stamped_for_another_camera_leaves_the_video_out_whoever_holds_it(
    episode, tmp_path, station, whose
):
    stamped = good_record(camera="another_camera")
    if whose == "the station":
        (episode.parent / HEAD_INTRINSICS).unlink()
        install(station, HEAD_INTRINSICS, stamped)
    else:
        install(episode.parent, HEAD_INTRINSICS, stamped)
    install(episode.parent, LEFT_WRIST_INTRINSICS, good_record(camera="wrist"))
    record = rectify_episode(
        episode, tmp_path / "derived" / "episode_3", CAMERAS, station_calibration_dir=station, encoder=ENCODER
    )
    # A file stamped for this camera, and one stamped for none, correct it as before.
    assert record["cameras"]["wrist"]["rectified"] is True
    assert record["cameras"]["head"] == {
        "rectified": False,
        "reason": (
            f"{HEAD_INTRINSICS} was solved for camera 'another_camera', not 'head'; give this video the role its "
            "camera filled when the take was recorded"
        ),
    }
    assert not (tmp_path / "derived" / "episode_3" / "head.mp4").exists()


def test_a_lens_file_is_another_cameras_only_when_its_stamp_names_another_camera():
    assert other_cameras_lens(good_record(), "head", HEAD_INTRINSICS) is None
    assert other_cameras_lens(good_record(camera="head"), "head", HEAD_INTRINSICS) is None
    assert other_cameras_lens(good_record(camera=7), "head", HEAD_INTRINSICS) is None
    assert other_cameras_lens(good_record(camera="side"), "head", HEAD_INTRINSICS) == (
        f"{HEAD_INTRINSICS} was solved for camera 'side', not 'head'; give this video the role its camera filled "
        "when the take was recorded"
    )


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


def test_a_session_lens_file_in_a_newer_layout_leaves_its_camera_out_and_the_stations_does_not_stand_in(
    episode, tmp_path, station
):
    # The take's own file states a layout this build does not read: its keys may mean something else there.
    install(episode.parent, HEAD_INTRINSICS, good_record(schema_version=2))
    out = tmp_path / "derived" / "episode_3"
    record = rectify_episode(episode, out, CAMERAS, station_calibration_dir=station, encoder=ENCODER)
    assert record["cameras"]["head"] == {
        "rectified": False,
        "reason": (
            f"{HEAD_INTRINSICS} is written in layout 2, and this software reads up to layout 1: update the "
            "software, or calibrate again with this one"
        ),
    }
    # The station holds a file for the role that this build reads, and it is not used in the take's place.
    assert not (out / "head.mp4").exists() and record["cameras"]["wrist"]["rectified"] is True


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
    # Counted against the take's rows, so the record carries no mark and the operator is told nothing.
    head = record["cameras"]["head"]
    assert "frame_count_checked" not in head and rectified_notes(head, take.parent / HEAD_INTRINSICS) == []


def test_a_copy_of_a_take_with_no_frame_time_rows_says_its_frames_were_not_counted_against_the_take(
    episode, tmp_path
):
    record = rectify_episode(episode, tmp_path / "derived" / "episode_3", CAMERAS, encoder=ENCODER)
    head, wrist = record["cameras"]["head"], record["cameras"]["wrist"]
    assert (head["frame_count_checked"], wrist["frame_count_checked"]) == (False, False)
    assert rectified_notes(head, episode.parent / HEAD_INTRINSICS) == [uncounted(4)]
    assert rectified_notes(wrist, episode.parent / LEFT_WRIST_INTRINSICS) == [uncounted(3)]


def test_a_frame_of_another_size_than_the_videos_is_refused_by_the_videos_name_and_nothing_is_left(
    tmp_path, monkeypatch
):
    take = recorded_episode(tmp_path, video_frames=5, time_rows=5)
    real = cv2.VideoCapture

    class Resizing:
        """A capture whose third frame comes out at half the size, as a stream that changed size would."""

        def __init__(self, path):
            self._capture, self._read = real(path), 0

        def read(self):
            ok, frame = self._capture.read()
            self._read += 1
            return ok, frame[::2, ::2] if ok and self._read == 3 else frame

        def __getattr__(self, name):
            return getattr(self._capture, name)

    monkeypatch.setattr(rectify_take.cv2, "VideoCapture", Resizing)
    before = snapshot(tmp_path)
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(take, tmp_path / "derived" / "episode_5", HEAD, encoder=ENCODER)
    assert str(refused.value) == (
        "head.mp4: frame 2 is not of the video's size (a 320x240 frame cannot be corrected by a plan made for "
        "640x480), so no copy was made of it"
    )
    assert snapshot(tmp_path) == before


def test_a_video_that_ends_before_the_frames_the_take_recorded_is_refused_and_nothing_is_left(tmp_path):
    take = recorded_episode(tmp_path, video_frames=5, time_rows=12)
    before = snapshot(tmp_path)
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(take, tmp_path / "derived" / "episode_5", HEAD, encoder=ENCODER)
    assert str(refused.value) == (
        "head.mp4 gave 5 frames and the take recorded 12: the video is damaged, so no copy was made of it"
    )
    assert snapshot(tmp_path) == before


def test_a_video_that_holds_more_frames_than_the_take_recorded_stops_the_copy_at_the_first_frame_too_many(
    tmp_path, monkeypatch
):
    take = recorded_episode(tmp_path, video_frames=20, time_rows=3)
    written, reported = [], []

    class Counting:
        def write(self, frame):
            written.append(frame.shape)

        def release(self):
            pass

    monkeypatch.setattr(rectify_take, "create_video_writer", lambda *args, **options: Counting())
    before = snapshot(tmp_path)
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(
            take,
            tmp_path / "derived" / "episode_5",
            HEAD,
            encoder=ENCODER,
            progress=lambda camera, done, declared: reported.append(done),
        )
    assert str(refused.value) == (
        "head.mp4 holds more frames than the 3 the take recorded: the video is not the take's own, so no copy was "
        "made of it"
    )
    # The frames the take recorded were written, and not one of the seventeen after them.
    assert len(written) == 3 and reported == [1, 2, 3]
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


def test_why_an_encoder_cannot_be_used_here_is_the_sentence_a_copy_is_refused_with(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda program: None)
    assert encoder_problem("ffmpeg_h264") == "the video encoder 'ffmpeg_h264' needs ffmpeg, which was not found"
    assert encoder_problem("opencv_mp4v") is None
    assert encoder_problem("h265") == "the video encoder 'h265' is not supported"
    monkeypatch.setattr(shutil, "which", lambda program: f"/usr/bin/{program}")
    assert [encoder_problem(encoder) for encoder in get_args(VideoEncoderKind)] == [None, None, None]


LISTING = """Encoders:
 V..... = Video
 A..... = Audio
 ------
 V....D libx264              libx264 H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10 (codec h264)
 V....D libx264rgb           libx264 H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10 RGB (codec h264)
 V....D mpeg4                MPEG-4 part 2
 A....D aac                  AAC (Advanced Audio Coding)
"""


@pytest.fixture
def ffmpeg_asked(monkeypatch):
    """The computer's ffmpeg stood in for: what it was asked, and the listing it answers with."""
    asked = []

    def run(command, **options):
        asked.append((command, options))
        return subprocess.CompletedProcess(command, 0, stdout=LISTING, stderr="")

    monkeypatch.setattr(shutil, "which", lambda program: f"/somewhere/bin/{program}")
    monkeypatch.setattr(rectify_take.subprocess, "run", run)
    monkeypatch.setattr(rectify_take, "_ffmpeg_encoders", ASK_FFMPEG)
    ASK_FFMPEG.cache_clear()
    yield asked
    ASK_FFMPEG.cache_clear()


def test_an_ffmpeg_encoder_is_offered_only_where_this_computers_ffmpeg_has_it(ffmpeg_asked):
    assert encoder_problem("ffmpeg_h264") is None
    assert encoder_problem("ffmpeg_h264_nvenc") == (
        "the video encoder 'ffmpeg_h264_nvenc' needs the h264_nvenc encoder, which the ffmpeg on this computer "
        "does not have"
    )
    assert encoder_problem("opencv_mp4v") is None
    # Asked once for all the times the answer is wanted, with nothing a shell would read and a time to give up.
    for _ in range(5):
        encoder_problem("ffmpeg_h264_nvenc"), encoder_problem("ffmpeg_h264")
    assert len(ffmpeg_asked) == 1
    command, options = ffmpeg_asked[0]
    assert command == ["/somewhere/bin/ffmpeg", "-hide_banner", "-encoders"]
    assert options["timeout"] > 0 and not options.get("shell")


def test_a_copy_with_an_encoder_this_computers_ffmpeg_lacks_is_refused_before_anything_is_read(
    episode, tmp_path, ffmpeg_asked, no_video_is_opened
):
    before = snapshot(tmp_path)
    with pytest.raises(RectifyTakeError, match="needs the h264_nvenc encoder"):
        rectify_episode(episode, tmp_path / "derived" / "episode_3", HEAD, encoder="ffmpeg_h264_nvenc")
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("answer", ["it cannot be started", "it takes too long", "it fails", "it lists nothing"])
def test_an_ffmpeg_that_cannot_say_which_encoders_it_has_is_not_held_against_an_encoder(
    monkeypatch, ffmpeg_asked, answer
):
    def run(command, **options):
        if answer == "it cannot be started":
            raise PermissionError(13, "Permission denied", command[0])
        if answer == "it takes too long":
            raise subprocess.TimeoutExpired(command, options["timeout"])
        return subprocess.CompletedProcess(command, 1 if answer == "it fails" else 0, stdout="", stderr="")

    monkeypatch.setattr(rectify_take.subprocess, "run", run)
    # Writing with it then says what is wrong; refusing here would take a working encoder away.
    assert encoder_problem("ffmpeg_h264") is None and encoder_problem("ffmpeg_h264_nvenc") is None


#: What an ffmpeg prints whose software encoders carry no capability flag: only the kind letter is set.
PLAIN_LISTING = """Encoders:
 V..... = Video
 A..... = Audio
 S..... = Subtitle
 .F.... = Frame-level multithreading
 ..S... = Slice-level multithreading
 ...X.. = Codec is experimental
 ....B. = Supports draw_horiz_band
 .....D = Supports direct rendering method 1
 ------
 V..... libx264              libx264 H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10 (codec h264)
 V..... libx264rgb           libx264 H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10 RGB (codec h264)
 V....D h264_nvenc           NVIDIA NVENC H.264 encoder (codec h264)
 VF.... mpeg4                MPEG-4 part 2
 A..... aac                  AAC (Advanced Audio Coding)
 S..... ass                  ASS (Advanced SubStation Alpha) subtitle
"""


def test_an_encoder_listed_with_no_capability_flag_is_one_this_computers_ffmpeg_has(monkeypatch, ffmpeg_asked):
    monkeypatch.setattr(
        rectify_take.subprocess,
        "run",
        lambda command, **options: subprocess.CompletedProcess(command, 0, stdout=PLAIN_LISTING, stderr=""),
    )
    # The legend's rows are no encoders, and a video encoder is one whatever its other flags are.
    assert ASK_FFMPEG("/somewhere/bin/ffmpeg") == {"libx264", "libx264rgb", "h264_nvenc", "mpeg4"}
    assert encoder_problem("ffmpeg_h264") is None and encoder_problem("ffmpeg_h264_nvenc") is None


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs the real ffmpeg")
def test_the_real_ffmpeg_says_it_has_the_software_encoder_the_recorder_defaults_to():
    ASK_FFMPEG.cache_clear()
    listed = ASK_FFMPEG(shutil.which("ffmpeg"))
    assert listed is not None and "libx264" in listed and "aac" not in listed


def test_the_encoder_that_needs_no_ffmpeg_is_not_refused_for_its_absence(episode, tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda program: None)
    rectify_episode(episode, tmp_path / "derived" / "episode_3", HEAD, encoder=ENCODER)
    assert (tmp_path / "derived" / "episode_3" / "head.mp4").is_file()


def test_an_ffmpeg_encoder_passes_the_check_when_ffmpeg_is_there(episode, tmp_path, monkeypatch):
    opened = []

    def create(encoder, path, width, height, fps, source_config=None):
        opened.append((encoder, width, height, fps))
        return FailingWriter(None)

    monkeypatch.setattr(shutil, "which", lambda program: f"/usr/bin/{program}")
    monkeypatch.setattr(rectify_take, "create_video_writer", create)
    rectify_episode(episode, tmp_path / "derived" / "episode_3", HEAD)
    assert opened == [(DEFAULT_ENCODER, 640, 480, 30.0)]


# --- what the page and the command line share with the copy ----------------------------------------------------


def test_the_default_size_of_a_copys_pictures_is_stated_and_is_one_the_planner_takes():
    assert DEFAULT_OUTPUT_SIZE_WH == (640, 480)
    assert plan_rectification(good_intrinsics(), SIZE, OutputGeometry(DEFAULT_OUTPUT_SIZE_WH)).size_wh == (
        640,
        480,
    )


def test_the_plan_for_a_video_is_the_plan_its_copy_is_written_through(episode, tmp_path):
    small = CameraRectification("ego", OutputGeometry((160, 120)), oversample_as_needed=True)
    record = rectify_episode(episode, tmp_path / "derived" / "episode_3", {"head": small}, encoder=ENCODER)
    plan = plan_for_video(good_intrinsics(), SIZE, small)
    assert record["cameras"]["head"]["plan_id"] == plan.plan_id
    # Asked for, the oversample is raised to what the reduction needs; not asked for, the geometry's stands.
    assert plan.geometry.oversample == plan.suggested_oversample > 1
    as_stated = plan_for_video(good_intrinsics(), SIZE, CameraRectification("ego", OutputGeometry((160, 120))))
    assert as_stated.geometry.oversample == 1 and as_stated.plan_id != plan.plan_id


def test_the_plan_for_a_video_of_another_size_than_the_calibration_is_the_planners_refusal():
    with pytest.raises(RectificationError, match="the calibration was solved at 640x480"):
        plan_for_video(good_intrinsics(), (1280, 960), CAMERAS["head"])
    # A declared divisor is the one relation that is taken.
    halved = intrinsics_from_record(
        good_record(stream={"divisor": 2, "source_size_wh": [1280, 960]}), "head_camera_intrinsics.json"
    )
    assert plan_for_video(halved, (1280, 960), CAMERAS["head"]).source_size_wh == (1280, 960)


def test_a_takes_own_lens_file_is_its_sessions_and_never_the_stations(episode, station):
    sessions = take_sessions(episode)
    assert take_lens_file(sessions, "ego") == episode.parent / HEAD_INTRINSICS
    assert take_lens_file(sessions, "wrist_left") == episode.parent / LEFT_WRIST_INTRINSICS
    # The station holds the right wrist's file and the session does not: the take has none of its own.
    assert (station / RIGHT_WRIST_INTRINSICS).is_file() and take_lens_file(sessions, "wrist_right") is None
    # Where the run corrected the camera, the lens is the file under the role's lens name.
    install(episode.parent, HEAD_LENS_INTRINSICS, good_record())
    assert take_lens_file(sessions, "ego") == episode.parent / HEAD_LENS_INTRINSICS


def test_the_notes_of_a_camera_rectified_with_the_takes_own_calibration_say_when_the_station_has_another(
    episode, tmp_path, station
):
    record = rectify_episode(
        episode, tmp_path / "derived" / "episode_3", HEAD, station_calibration_dir=station, encoder=ENCODER
    )
    entry = record["cameras"]["head"]
    assert rectified_notes(entry, station / HEAD_INTRINSICS) == [
        f"the station's {HEAD_INTRINSICS} is another calibration by now; the take's own was used",
        uncounted(4),
    ]
    # The same lens written out again is the same calibration, and a station without a readable file has none.
    again = install(tmp_path, "again.json", dict(reversed(list(good_record().items()))) | {"note": "copied"})
    unreadable = tmp_path / "unreadable.json"
    unreadable.write_text("{")
    for same in (again, unreadable, tmp_path / "missing.json"):
        assert rectified_notes(entry, same) == [uncounted(4)]


def test_the_notes_of_a_camera_rectified_with_the_stations_calibration_say_it_may_not_be_the_takes(
    episode, tmp_path, station
):
    (episode.parent / HEAD_INTRINSICS).unlink()
    record = rectify_episode(
        episode, tmp_path / "derived" / "episode_3", HEAD, station_calibration_dir=station, encoder=ENCODER
    )
    assert rectified_notes(record["cameras"]["head"], station / HEAD_INTRINSICS) == [
        f"the take's session holds no {HEAD_INTRINSICS}, so the station's was used as it is now, which may not be "
        "the calibration the take was recorded under",
        uncounted(4),
    ]


def test_the_notes_say_how_much_of_a_wide_view_is_black_and_at_what_size_a_small_one_was_corrected(
    episode, tmp_path
):
    wide = OutputGeometry((160, 120), balance=1.0, allow_border=True)
    cameras = {"head": CameraRectification("ego", wide, oversample_as_needed=True)}
    record = rectify_episode(episode, tmp_path / "derived" / "episode_3", cameras, encoder=ENCODER)
    entry = record["cameras"]["head"]
    width, height = entry["table_size_wh"]
    assert entry["oversample"] > 1 and entry["outside_share"] > 0
    assert rectified_notes(entry, episode.parent / HEAD_INTRINSICS) == [
        uncounted(4),
        f"{share_text(entry['outside_share'])} of the picture has no source pixel and is black",
        f"corrected at {width}x{height}, an oversample of {entry['oversample']}, then box-filtered down to the "
        "output size",
    ]


# --- the quality a copy is encoded at --------------------------------------------------------------------------


@pytest.fixture
def writers_asked_for(monkeypatch):
    """What each video writer was asked for; ffmpeg counts as installed and the writers accept every frame."""
    asked = []

    def create(encoder, path, width, height, fps, source_config=None):
        asked.append((encoder, source_config))
        return FailingWriter(None)

    monkeypatch.setattr(shutil, "which", lambda program: f"/usr/bin/{program}")
    monkeypatch.setattr(rectify_take, "create_video_writer", create)
    return asked


def test_the_default_quality_is_stated_and_is_what_a_station_records_at_with_either_h264_encoder():
    assert DEFAULT_QUALITY == 12
    for encoder in QUALITY_RANGES:
        assert resolve_video_encoder_options(encoder, None)["crf"] == DEFAULT_QUALITY
        assert checked_quality(encoder, None) == DEFAULT_QUALITY


def test_every_encoder_is_either_given_a_quality_range_or_is_one_the_writers_refuse_a_quality_for():
    assert set(QUALITY_RANGES) < set(get_args(VideoEncoderKind))
    # Neither encoder is asked for 0: one writes a stream few players take, the other reads it as its own choice.
    assert QUALITY_RANGES == {"ffmpeg_h264": (1, 51), "ffmpeg_h264_nvenc": (1, 51)}
    for encoder in get_args(VideoEncoderKind):
        if encoder in QUALITY_RANGES:
            low, high = QUALITY_RANGES[encoder]
            # Both ends are qualities the writer's own check takes.
            assert resolve_video_encoder_options(encoder, {"crf": low})["crf"] == low
            assert resolve_video_encoder_options(encoder, {"crf": high})["crf"] == high
            with pytest.raises(ValueError):
                resolve_video_encoder_options(encoder, {"crf": high + 1})
        else:
            with pytest.raises(ValueError):
                resolve_video_encoder_options(encoder, {"crf": DEFAULT_QUALITY})
            assert checked_quality(encoder, None) is None


def test_a_copy_is_written_at_the_default_quality_when_none_is_asked_for_and_its_record_says_so(
    episode, tmp_path, writers_asked_for
):
    record = rectify_episode(episode, tmp_path / "derived" / "episode_3", CAMERAS)
    told = {"video_encoder_options": {"crf": DEFAULT_QUALITY}}
    assert writers_asked_for == [(DEFAULT_ENCODER, told), (DEFAULT_ENCODER, told)]
    assert record["encoder"] == {"name": DEFAULT_ENCODER, "quality": DEFAULT_QUALITY}


@pytest.mark.parametrize(
    "encoder, quality",
    [
        ("ffmpeg_h264", 1),
        ("ffmpeg_h264", 51),
        ("ffmpeg_h264", np.int64(23)),
        ("ffmpeg_h264_nvenc", 1),
        ("ffmpeg_h264_nvenc", 51),
    ],
)
def test_the_quality_asked_for_is_what_every_writer_is_told_and_what_the_record_states(
    episode, tmp_path, writers_asked_for, encoder, quality
):
    out = tmp_path / "derived" / "episode_3"
    record = rectify_episode(episode, out, CAMERAS, encoder=encoder, quality=quality)
    told = {"video_encoder_options": {"crf": int(quality)}}
    assert writers_asked_for == [(encoder, told), (encoder, told)]
    assert record["encoder"] == {"name": encoder, "quality": int(quality)}
    # A whole number of the plain kind, so the record can be written as JSON.
    assert type(record["encoder"]["quality"]) is int
    assert json.loads((out / RECORD_NAME).read_text())["encoder"] == record["encoder"]


def test_the_encoder_that_has_no_quality_is_told_nothing_about_one(episode, tmp_path, monkeypatch):
    told = []

    def create(encoder, path, width, height, fps, source_config=None):
        told.append(source_config)
        return create_video_writer(encoder, path, width, height, fps, source_config=source_config)

    monkeypatch.setattr(rectify_take, "create_video_writer", create)
    record = rectify_episode(episode, tmp_path / "derived" / "episode_3", HEAD, encoder=ENCODER)
    assert told == [None] and record["encoder"] == {"name": ENCODER, "quality": None}


NO_QUALITY = (
    "the video encoder 'opencv_mp4v' has no quality to set; leave the quality out, or choose ffmpeg_h264 or "
    "ffmpeg_h264_nvenc"
)
SOFTWARE_RANGE = (
    "the quality must be a whole number from 1 (the best picture) to 51 (the smallest file) for the video encoder "
    "'ffmpeg_h264'"
)
HARDWARE_RANGE = (
    "the quality must be a whole number from 1 (the best picture) to 51 (the smallest file) for the video encoder "
    "'ffmpeg_h264_nvenc'"
)


@pytest.mark.parametrize(
    "encoder, quality, said",
    [
        ("opencv_mp4v", 12, NO_QUALITY),
        ("opencv_mp4v", 0, NO_QUALITY),
        # At 0 the software encoder writes a lossless stream in a profile most players refuse.
        ("ffmpeg_h264", 0, SOFTWARE_RANGE),
        ("ffmpeg_h264", 52, SOFTWARE_RANGE),
        ("ffmpeg_h264", -1, SOFTWARE_RANGE),
        ("ffmpeg_h264", 12.0, SOFTWARE_RANGE),
        ("ffmpeg_h264", True, SOFTWARE_RANGE),
        ("ffmpeg_h264", "12", SOFTWARE_RANGE),
        ("ffmpeg_h264", float("nan"), SOFTWARE_RANGE),
        # The hardware encoder would choose a quality of its own for 0.
        ("ffmpeg_h264_nvenc", 0, HARDWARE_RANGE),
        ("ffmpeg_h264_nvenc", 52, HARDWARE_RANGE),
    ],
)
def test_a_quality_the_encoder_cannot_honour_is_refused_before_anything_is_read_or_written(
    episode, tmp_path, monkeypatch, no_video_is_opened, encoder, quality, said
):
    monkeypatch.setattr(shutil, "which", lambda program: f"/usr/bin/{program}")
    before = snapshot(tmp_path)
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(episode, tmp_path / "derived" / "episode_3", HEAD, encoder=encoder, quality=quality)
    assert str(refused.value) == said and snapshot(tmp_path) == before
    with pytest.raises(RectifyTakeError, match="quality"):
        checked_quality(encoder, quality)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs the real ffmpeg encoder")
def test_with_the_real_encoder_a_lower_quality_number_gives_a_larger_copy_nearer_to_the_corrected_frames(
    episode, tmp_path
):
    plan = plan_rectification(good_intrinsics(), SIZE, SAME_SIZE)
    source, _fps = read_video(episode / "head.mp4")
    wanted = [plan.remap(frame).astype(int) for frame in source]
    sizes, errors = {}, {}
    for quality in (4, DEFAULT_QUALITY, 45):
        out = tmp_path / f"quality_{quality}" / "episode_3"
        record = rectify_episode(episode, out, HEAD, quality=quality)
        assert record["encoder"] == {"name": "ffmpeg_h264", "quality": quality}
        written, _fps = read_video(out / "head.mp4")
        assert len(written) == len(wanted)
        sizes[quality] = (out / "head.mp4").stat().st_size
        errors[quality] = float(np.mean([np.abs(a - b).mean() for a, b in zip(wanted, written, strict=True)]))
    assert sizes[4] > sizes[DEFAULT_QUALITY] > sizes[45]
    assert errors[4] <= errors[DEFAULT_QUALITY] < errors[45]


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

    def create(encoder, path, width, height, fps, source_config=None):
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
    def create(encoder, path, width, height, fps, source_config=None):
        raise FileNotFoundError(2, "No such file or directory", "ffmpeg")

    monkeypatch.setattr(rectify_take, "create_video_writer", create)
    (tmp_path / "derived").mkdir()
    with pytest.raises(RectifyTakeError):
        rectify_episode(episode, tmp_path / "derived" / "new" / "episode_3", HEAD, encoder=ENCODER)
    assert list((tmp_path / "derived").iterdir()) == []


def test_the_caller_is_asked_before_each_requested_cameras_plan_and_can_end_the_copy_there(
    episode, tmp_path, monkeypatch
):
    order, real_plan = [], rectify_take.plan_for_video

    def planning(*args, **kwargs):
        order.append("plan")
        return real_plan(*args, **kwargs)

    monkeypatch.setattr(rectify_take, "plan_for_video", planning)
    out = tmp_path / "derived" / "episode_3"
    rectify_episode(episode, out, CAMERAS, encoder=ENCODER, before_camera=order.append)
    # A word before each plan, for the cameras that were asked for, and no plan is made before it.
    assert order == ["head", "plan", "wrist", "plan"]

    class Stopped(Exception):
        pass

    def stop(camera):
        raise Stopped

    order.clear()
    with pytest.raises(Stopped):
        rectify_episode(episode, tmp_path / "other" / "episode_3", HEAD, encoder=ENCODER, before_camera=stop)
    # Ended before any plan was made or anything was created.
    assert order == [] and not (tmp_path / "other").exists()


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


# --- what the encoder itself said of a failure ------------------------------------------------------------------

ENCODER_SAID = """ffmpeg failed (returncode=1) for /somewhere/private/head.mp4.
writer=ffmpeg-h264-nvenc path=/somewhere/private/head.mp4
width=640 height=480 fps=30.0
input_pixel_format=bgr24
encoder_args=['-c:v', 'h264_nvenc']
--- ffmpeg stderr (tail, may be truncated) ---
Input #0, rawvideo, from 'pipe:0':
  Duration: N/A, start: 0.000000, bitrate: 221184 kb/s
[h264_nvenc @ 0x5581e0a3b6c0] Cannot load libnvidia-encode.so.1
[h264_nvenc @ 0x5581e0a3b6c0] The minimum required Nvidia driver for nvenc is 570.0 or newer
Error while opening encoder for output stream #0:0 - maybe incorrect parameters such as bit_rate or rate
Conversion failed!
"""


@pytest.mark.parametrize(
    "said, reason",
    [
        (ENCODER_SAID, ": the encoder said 'Cannot load libnvidia-encode.so.1'"),
        # A line that names a path is not shown, and the next one that reports a failure is.
        (
            "boom\n--- ffmpeg stderr (tail, may be truncated) ---\n"
            "/somewhere/private/head.mp4: No such file or directory\n"
            "Error opening output files: Invalid argument\n",
            ": the encoder said 'Error opening output files: Invalid argument'",
        ),
        # Nothing the encoder said, or nothing in it that reports a failure, leaves the sentence as it is.
        ("ffmpeg encode backlog (path=/somewhere/private/head.mp4)", ""),
        ("boom\n--- ffmpeg stderr (tail, may be truncated) ---\nframe=    2 fps=0.0 q=-1.0 size=0kB\n", ""),
    ],
)
def test_a_writer_that_fails_is_reported_with_what_the_encoder_itself_said_and_never_a_path(
    episode, tmp_path, monkeypatch, said, reason
):
    class Failing:
        def write(self, frame):
            pass

        def release(self):
            raise VideoEncodingFailed(said)

    monkeypatch.setattr(rectify_take, "create_video_writer", lambda *args, **options: Failing())
    before = snapshot(tmp_path)
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(episode, tmp_path / "derived" / "episode_3", HEAD, encoder=ENCODER)
    assert str(refused.value) == f"head.mp4: the rectified video could not be written{reason}"
    assert "/" not in str(refused.value) and len(str(refused.value)) < 300
    assert snapshot(tmp_path) == before


def test_what_the_encoder_said_is_cut_to_a_length_a_page_can_show(episode, tmp_path, monkeypatch):
    class Failing:
        def write(self, frame):
            pass

        def release(self):
            raise VideoEncodingFailed("--- ffmpeg stderr ---\nError: " + "x" * 5000)

    monkeypatch.setattr(rectify_take, "create_video_writer", lambda *args, **options: Failing())
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(episode, tmp_path / "derived" / "episode_3", HEAD, encoder=ENCODER)
    assert len(str(refused.value)) < 300 and str(refused.value).endswith("x'")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs the real ffmpeg")
def test_the_real_ffmpeg_asked_for_an_encoder_it_lacks_is_quoted_in_the_failure(episode, tmp_path, monkeypatch):
    if "h264_nvenc" in (ASK_FFMPEG(shutil.which("ffmpeg")) or ()):
        pytest.skip("this computer's ffmpeg has the hardware encoder")
    out = tmp_path / "derived" / "episode_3"
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(episode, out, HEAD, encoder="ffmpeg_h264_nvenc")
    # Which of its complaints an ffmpeg makes first is its own affair: one of them is passed on, without a path.
    said = str(refused.value)
    assert said.startswith("head.mp4: the rectified video could not be written: the encoder said ")
    assert "/" not in said and len(said) < 300
    assert not out.parent.exists()


# --- the encoder is held to the threads a caller allows it -----------------------------------------------------


def test_an_ffmpeg_encoder_is_held_to_the_threads_a_caller_allows_and_left_to_itself_otherwise(
    episode, tmp_path, writers_asked_for
):
    rectify_episode(episode, tmp_path / "held" / "episode_3", HEAD, encoder_threads=3)
    rectify_episode(episode, tmp_path / "free" / "episode_3", HEAD)
    quality = {"video_encoder_options": {"crf": DEFAULT_QUALITY}}
    # Beside the quality, as the recorder's own sources state a thread limit; unasked, nothing is said of threads.
    assert writers_asked_for == [(DEFAULT_ENCODER, {**quality, "ffmpeg_threads": 3}), (DEFAULT_ENCODER, quality)]


def test_the_writer_that_encodes_in_this_process_is_told_nothing_of_threads(episode, tmp_path, monkeypatch):
    told = []

    def create(encoder, path, width, height, fps, source_config=None):
        told.append(source_config)
        return create_video_writer(encoder, path, width, height, fps, source_config=source_config)

    monkeypatch.setattr(rectify_take, "create_video_writer", create)
    rectify_episode(episode, tmp_path / "derived" / "episode_3", HEAD, encoder=ENCODER, encoder_threads=3)
    assert told == [None]


@pytest.mark.parametrize("threads", [0, -2, True, 2.0, "2"])
def test_a_number_of_encoder_threads_that_is_none_is_refused_before_anything_is_read(
    episode, tmp_path, no_video_is_opened, threads
):
    before = snapshot(tmp_path)
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(
            episode, tmp_path / "derived" / "episode_3", HEAD, encoder=ENCODER, encoder_threads=threads
        )
    assert str(refused.value) == "the encoder's threads must be a whole number of at least 1"
    assert snapshot(tmp_path) == before


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs the real ffmpeg encoder")
def test_the_real_h264_encoder_is_started_with_the_thread_limit_a_caller_gives(episode, tmp_path, monkeypatch):
    started = []
    popen = subprocess.Popen

    def recorded(command, *args, **options):
        started.append(list(command))
        return popen(command, *args, **options)

    monkeypatch.setattr(subprocess, "Popen", recorded)
    record = rectify_episode(episode, tmp_path / "derived" / "episode_3", HEAD, encoder_threads=2)
    assert record["cameras"]["head"]["frames"] == 4
    [command] = [command for command in started if command[0] == "ffmpeg"]
    at = [index for index, word in enumerate(command) if word == "-threads"]
    assert at and all(command[index + 1] == "2" for index in at)


# --- the encoder runs at a low priority ------------------------------------------------------------------------


def test_a_copys_encoder_process_is_run_at_the_lowest_priority_before_it_is_handed_a_frame(
    episode, tmp_path, monkeypatch
):
    assert rectify_take.ENCODER_NICENESS == 19
    encoder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    seen = []

    class Piped:
        """A writer that encodes in a process of its own, as the ffmpeg writers do."""

        encoder_pid = encoder.pid

        def write(self, frame):
            seen.append(os.getpriority(os.PRIO_PROCESS, encoder.pid))

        def release(self):
            pass

    try:
        assert os.getpriority(os.PRIO_PROCESS, encoder.pid) == os.getpriority(os.PRIO_PROCESS, 0)
        monkeypatch.setattr(rectify_take, "create_video_writer", lambda *args, **options: Piped())
        rectify_episode(episode, tmp_path / "piped" / "episode_3", HEAD, encoder=ENCODER)
        # Lowered before the first frame is handed over, and this process's own priority is as it was.
        assert seen == [19] * 4 and os.getpriority(os.PRIO_PROCESS, 0) < 19
    finally:
        encoder.kill()
        encoder.wait()


def test_an_encoder_process_that_has_already_gone_does_not_fail_the_copy(episode, tmp_path, monkeypatch):
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()

    class Ended:
        encoder_pid = gone.pid

        def write(self, frame):
            pass

        def release(self):
            pass

    monkeypatch.setattr(rectify_take, "create_video_writer", lambda *args, **options: Ended())
    record = rectify_episode(episode, tmp_path / "derived" / "episode_3", HEAD, encoder=ENCODER)
    assert record["cameras"]["head"]["frames"] == 4


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs the real ffmpeg encoder")
def test_the_real_h264_encoder_of_a_copy_runs_at_the_lowest_priority(episode, tmp_path, monkeypatch):
    priorities = []

    def create(*args, **options):
        writer = create_video_writer(*args, **options)
        priorities.append((writer.encoder_pid, None))
        return writer

    def look(camera, done, declared):
        pid = priorities[0][0]
        priorities.append((pid, os.getpriority(os.PRIO_PROCESS, pid)))

    monkeypatch.setattr(rectify_take, "create_video_writer", create)
    rectify_episode(episode, tmp_path / "derived" / "episode_3", HEAD, progress=look)
    assert [priority for _pid, priority in priorities[1:]] == [19] * 4


# --- what a take's files are not followed or believed in --------------------------------------------------------


def test_a_video_that_is_a_link_is_not_a_video_of_the_take_and_no_copy_is_made_of_it(episode, tmp_path, station):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    shutil.move(episode / "wrist.mp4", elsewhere / "kept_apart.mp4")
    (episode / "wrist.mp4").symlink_to(elsewhere / "kept_apart.mp4")
    out = tmp_path / "derived" / "episode_3"
    record = rectify_episode(episode, out, CAMERAS, station_calibration_dir=station, encoder=ENCODER)
    # As for a camera the take did not record: nothing is said of it, and nothing is written for it.
    assert list(record["cameras"]) == ["head"] and sorted(p.name for p in out.iterdir()) == [
        "head.mp4",
        RECORD_NAME,
    ]
    # A take whose every video is a link holds none.
    shutil.move(episode / "head.mp4", elsewhere / "head_apart.mp4")
    (episode / "head.mp4").symlink_to(elsewhere / "head_apart.mp4")
    with pytest.raises(RectifyTakeError, match=r"no camera video could be rectified \(the episode holds none\)"):
        rectify_episode(episode, tmp_path / "again" / "episode_3", CAMERAS, encoder=ENCODER)
    assert not (tmp_path / "again").exists()


@pytest.fixture
def the_file_is_not_opened(monkeypatch):
    """Reading the file a test names here fails the test at once: a named pipe would hold its reader for ever."""
    read = files._file_bytes
    kept_closed = []

    def guarded(path):
        assert Path(path) not in kept_closed, f"{Path(path).name} was opened"
        return read(path)

    monkeypatch.setattr(files, "_file_bytes", guarded)
    return kept_closed


@pytest.mark.parametrize("what", ["a link", "a pipe"])
def test_a_session_lens_file_a_recorder_did_not_write_is_not_read_and_the_copy_says_whose_lens_it_used(
    episode, tmp_path, station, the_file_is_not_opened, what
):
    lens = episode.parent / HEAD_INTRINSICS
    lens.unlink()
    if what == "a link":
        lens.symlink_to(install(tmp_path, "placed_by_hand.json", good_record()))
    else:
        os.mkfifo(lens)
    the_file_is_not_opened.append(lens)
    unread = (
        f"{HEAD_INTRINSICS} is not a file a recorder wrote (it is a link, or no regular file), so it is not read"
    )
    record = rectify_episode(
        episode, tmp_path / "derived" / "episode_3", HEAD, station_calibration_dir=station, encoder=ENCODER
    )
    head = record["cameras"]["head"]
    # The station's lens, as for a session that holds none, and the record keeps why the session's was not read.
    assert head["calibration_source"] == "station" and head["calibration"]["sha256"] == sha256(
        station / HEAD_INTRINSICS
    )
    assert head["session_calibration_unread"] == unread
    assert rectified_notes(head, station / HEAD_INTRINSICS) == [
        f"in the take's session {unread}, so the station's was used as it is now, which may not be the "
        "calibration the take was recorded under",
        uncounted(4),
    ]
    # Where the station holds none either, the camera is left out, and told why.
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(episode, tmp_path / "again" / "episode_3", HEAD, encoder=ENCODER)
    assert str(refused.value) == (
        f"no camera video could be rectified (head: in the take's session {unread}, and the station holds no "
        f"{HEAD_INTRINSICS}; wrist: no camera role was given for this video)"
    )


def test_a_copy_made_with_the_sessions_own_lens_keeps_no_word_of_a_file_that_was_not_read(episode, tmp_path):
    record = rectify_episode(episode, tmp_path / "derived" / "episode_3", HEAD, encoder=ENCODER)
    assert "session_calibration_unread" not in record["cameras"]["head"]


@pytest.mark.parametrize("what", ["a link", "a pipe"])
def test_a_session_record_a_recorder_did_not_write_is_not_read_and_no_camera_is_corrected(
    episode, tmp_path, the_file_is_not_opened, what
):
    record = episode.parent / RECORD_NAME
    if what == "a link":
        record.symlink_to(install(tmp_path, "placed_by_hand.json", {"version": 1, "cameras": {}}))
    else:
        os.mkfifo(record)
    the_file_is_not_opened.append(record)
    before = snapshot(tmp_path)
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(episode, tmp_path / "derived" / "episode_3", HEAD, encoder=ENCODER)
    assert str(refused.value) == (
        f"no camera video could be rectified (head: {rectification_files.RECORD_NOT_READ}; wrist: no camera role "
        "was given for this video)"
    )
    assert snapshot(tmp_path) == before


class Declaring:
    """A video that declares a picture size and must not be decoded."""

    size = (0, 0)

    def __init__(self, path):
        self.path = path

    def get(self, what):
        return {cv2.CAP_PROP_FRAME_WIDTH: self.size[0], cv2.CAP_PROP_FRAME_HEIGHT: self.size[1]}.get(what, 30.0)

    def read(self):
        raise AssertionError(f"{Path(self.path).name} was decoded")

    def release(self):
        pass


@pytest.mark.parametrize(
    "declared, most, said",
    [
        (
            (40000, 3000),
            None,
            "head.mp4 declares a picture of 40000x3000, and no picture of more than 32766 pixels a side is "
            "corrected",
        ),
        (
            (16000, 12000),
            16_777_216,
            "head.mp4 declares a picture of 16000x12000, and a picture of more than 16777216 pixels is not opened "
            "here",
        ),
    ],
)
def test_a_video_that_declares_a_picture_too_large_is_left_out_before_a_frame_of_it_is_decoded(
    episode, tmp_path, monkeypatch, declared, most, said
):
    monkeypatch.setattr(Declaring, "size", declared)
    monkeypatch.setattr(cv2, "VideoCapture", Declaring)
    with pytest.raises(RectifyTakeError) as refused:
        rectify_episode(episode, tmp_path / "derived" / "episode_3", HEAD, encoder=ENCODER, max_source_pixels=most)
    assert str(refused.value) == (
        f"no camera video could be rectified (head: {said}; wrist: no camera role was given for this video)"
    )
    assert not (tmp_path / "derived").exists()


def test_a_video_within_the_pixels_a_caller_allows_is_copied_as_before(episode, tmp_path):
    record = rectify_episode(
        episode, tmp_path / "derived" / "episode_3", HEAD, encoder=ENCODER, max_source_pixels=SIZE[0] * SIZE[1]
    )
    assert record["cameras"]["head"]["frames"] == 4
    with pytest.raises(RectifyTakeError, match="and a picture of more than 307199 pixels is not opened here"):
        rectify_episode(
            episode,
            tmp_path / "again" / "episode_3",
            HEAD,
            encoder=ENCODER,
            max_source_pixels=SIZE[0] * SIZE[1] - 1,
        )
