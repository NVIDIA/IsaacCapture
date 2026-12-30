# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import stat
from datetime import datetime, timedelta

import pytest
from calibration_rectify_helpers import SIZE, good_intrinsics, good_record

from egocap.calibration import files, rectification_files
from egocap.calibration.files import (
    HEAD_INTRINSICS,
    HEAD_LENS_INTRINSICS,
    LEFT_WRIST_INTRINSICS,
    LEFT_WRIST_LENS_INTRINSICS,
    ROLE_INTRINSICS,
    ROLE_LENS_INTRINSICS,
    CalibrationFileError,
    intrinsics_from_record,
)
from egocap.calibration.rectification_files import (
    PLAN_DIR,
    PLAN_FILE,
    PLAN_VERSION,
    RECORD_MISSING,
    RECORD_NAME,
    RECORD_UNREADABLE,
    RECORD_VERSION,
    STREAMS_STATE_ENV,
    STREAMS_STATE_VERSION,
    TAKE_OUTSIDE_SESSION,
    TAKE_RECORDED_CORRECTED,
    CameraStream,
    PlanFileError,
    StreamsState,
    TakeRecordError,
    camera_as_recorded,
    declared_divisor,
    knows_how_recorded,
    lens_file_in,
    lies_in_recorded_session,
    plan_path,
    published_by,
    read_plan,
    read_streams_state,
    record_size_problem,
    recorded_rectification,
    stamp_stream,
    stream_stamp,
    take_lens_file,
    take_sessions,
    write_plan,
    write_streams_state,
)
from egocap.calibration.rectify import OutputGeometry, plan_rectification
from egocap.recording.episode_layout import MANIFEST_DIR, SESSION_CONFIG_FILE

HEAD, WRIST = "head_camera", "left_wrist_camera"
CHOICE = {"output_size_wh": [480, 360], "balance": 0.0, "fov_scale": 1.0, "allow_border": False, "K": None}
ON, OFF = {"enabled": True, **CHOICE}, {"enabled": False, **CHOICE}


def applied(**more) -> dict:
    """What is recorded of a corrected camera: the plan's own record, as the launcher and the offline copy
    write it."""
    plan = plan_rectification(good_intrinsics(), SIZE, OutputGeometry((480, 360)))
    return {**plan.metadata(calibration_file=HEAD_INTRINSICS, calibration_sha256="0" * 64), **more}


def put(path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content if isinstance(content, str) else json.dumps(content))


@pytest.fixture
def episode(tmp_path):
    """A recorded take in a session of its own."""
    directory = tmp_path / "session" / "episode_0"
    directory.mkdir(parents=True)
    return directory


def test_the_names_other_programs_and_recordings_hold_these_files_to_are_what_they_are_on_disk(tmp_path):
    # Stations, runs and recordings that exist carry these spellings; changing one orphans them.
    assert (PLAN_DIR, PLAN_FILE, PLAN_VERSION) == ("rectification", "plan.json", 1)
    assert plan_path(tmp_path) == tmp_path / "rectification" / "plan.json"
    assert (STREAMS_STATE_ENV, STREAMS_STATE_VERSION) == ("EGOCAP_STREAMS_STATE", 1)
    assert (RECORD_NAME, RECORD_VERSION) == ("rectification.json", 1)


# --- the plan --------------------------------------------------------------------------------------------------


def test_a_station_without_a_plan_file_or_without_a_calibration_directory_has_no_entries(tmp_path):
    assert read_plan(tmp_path) == {} and read_plan(tmp_path / "absent") == {}
    (tmp_path / "file").write_text("")
    # A calibration directory that is a file holds no plan either.
    assert read_plan(tmp_path / "file") == {}


def test_a_plan_is_read_back_as_it_was_written_and_nothing_else_is_left_beside_it(tmp_path):
    station = tmp_path / "calibration"
    write_plan(station, {"ego": ON, "wrist_left": OFF})
    assert json.loads(plan_path(station).read_text()) == {"version": 1, "cameras": {"ego": ON, "wrist_left": OFF}}
    assert read_plan(station) == {"ego": ON, "wrist_left": OFF}
    # Written whole and renamed into place: no half-written file is ever there to be read.
    assert [path.name for path in plan_path(station).parent.iterdir()] == [PLAN_FILE]
    write_plan(station, {})
    assert read_plan(station) == {}


def test_a_role_written_as_null_has_no_entry_and_a_role_the_reader_does_not_know_keeps_its_own(tmp_path):
    by_hand = {"ego": None, "chest": {"enabled": True, "output_size_wh": "large"}, "wrist_left": OFF}
    put(plan_path(tmp_path), {"version": 1, "cameras": by_hand})
    # Which roles a station has, and whether a geometry can be planned, are for whoever asks to decide.
    assert read_plan(tmp_path) == {"chest": by_hand["chest"], "wrist_left": OFF}


@pytest.mark.parametrize(
    ("content", "said"),
    [
        ("{", "plan.json is not valid JSON"),
        ("[]", "plan.json does not hold a JSON object"),
        ({"version": 2, "cameras": {}}, "plan.json is not a version 1 plan with a cameras object"),
        # True and 1.0 equal 1 to Python, and no program that knows the layout writes either.
        ({"version": True, "cameras": {"ego": ON}}, "plan.json is not a version 1 plan with a cameras object"),
        ({"version": 1.0, "cameras": {"ego": ON}}, "plan.json is not a version 1 plan with a cameras object"),
        ({"version": "1", "cameras": {"ego": ON}}, "plan.json is not a version 1 plan with a cameras object"),
        ({"cameras": {}}, "plan.json is not a version 1 plan with a cameras object"),
        ({"version": 1}, "plan.json is not a version 1 plan with a cameras object"),
        ({"version": 1, "cameras": []}, "plan.json is not a version 1 plan with a cameras object"),
        ({"version": 1, "cameras": {"ego": True}}, "plan.json does not say whether its entry for ego is enabled"),
        (
            {"version": 1, "cameras": {"ego": ON, "wrist_left": CHOICE}},
            "plan.json does not say whether its entry for wrist_left is enabled",
        ),
        (
            {"version": 1, "cameras": {"ego": {**CHOICE, "enabled": "false"}}},
            "plan.json does not say whether its entry for ego is enabled",
        ),
    ],
)
def test_a_plan_file_that_cannot_be_understood_is_one_error_that_names_the_file_and_never_its_directory(
    tmp_path, content, said
):
    put(plan_path(tmp_path), content)
    with pytest.raises(PlanFileError) as refused:
        read_plan(tmp_path)
    assert str(refused.value) == said and str(tmp_path) not in said
    # A reader that only knows calibration files' errors catches it too.
    assert isinstance(refused.value, CalibrationFileError)


def test_a_plan_file_that_is_a_directory_is_not_taken_for_no_plan(tmp_path):
    plan_path(tmp_path).mkdir(parents=True)
    with pytest.raises(PlanFileError, match="^plan.json could not be read$"):
        read_plan(tmp_path)


def test_a_plan_file_that_is_out_of_reach_is_not_taken_for_no_plan(tmp_path):
    # A link that leads back to itself: looking the file up fails, and not because it is not there.
    (tmp_path / PLAN_DIR).symlink_to(tmp_path / PLAN_DIR)
    with pytest.raises(PlanFileError, match="^plan.json could not be read$"):
        read_plan(tmp_path)


def test_a_plan_file_that_is_a_link_leading_nowhere_is_not_taken_for_no_plan(tmp_path):
    plan_path(tmp_path).parent.mkdir(parents=True)
    plan_path(tmp_path).symlink_to(tmp_path / "moved away")
    with pytest.raises(PlanFileError, match="^plan.json could not be read$"):
        read_plan(tmp_path)


def _new_file_mode(directory) -> int:
    """The permissions this process gives a file it creates the ordinary way."""
    probe = directory / "probe"
    probe.write_text("")
    mode = stat.S_IMODE(probe.stat().st_mode)
    probe.unlink()
    return mode


def test_the_plan_and_the_streams_state_get_the_permissions_of_any_new_file(tmp_path):
    # The page and the launcher may run under different accounts, and each reads what the other writes: a file
    # made owner-only, as a private temporary file is, could not be read across them.
    previous = os.umask(0o022)
    try:
        write_plan(tmp_path / "calibration", {"ego": ON})
        write_streams_state(tmp_path / "streams_state.json", [head_stream()], no_rectify=False)
        ordinary = _new_file_mode(tmp_path)
    finally:
        os.umask(previous)
    assert ordinary == 0o644
    assert stat.S_IMODE(plan_path(tmp_path / "calibration").stat().st_mode) == ordinary
    assert stat.S_IMODE((tmp_path / "streams_state.json").stat().st_mode) == ordinary


class _Interrupted(BaseException):
    """What reaches a writer when the program is stopped in the middle of a write."""


@pytest.mark.parametrize("failure", [OSError("the disk is full"), _Interrupted()])
def test_a_write_that_fails_or_is_interrupted_leaves_the_earlier_file_and_nothing_beside_it(
    tmp_path, monkeypatch, failure
):
    write_plan(tmp_path, {"ego": OFF})

    def fail(source, destination):
        # The new content is on the disk by now, under the name it is written to first.
        assert [path.name for path in plan_path(tmp_path).parent.iterdir() if path.name != PLAN_FILE]
        raise failure

    # The writer is the one every calibration file of a station is written with.
    monkeypatch.setattr(files.os, "replace", fail)
    with pytest.raises(type(failure)):
        write_plan(tmp_path, {"ego": ON})
    assert [path.name for path in plan_path(tmp_path).parent.iterdir()] == [PLAN_FILE]
    assert read_plan(tmp_path) == {"ego": OFF}


# --- the streams state -----------------------------------------------------------------------------------------


def head_stream(rectification=None) -> CameraStream:
    if rectification is None:
        return CameraStream(HEAD, "head", "ego", (1280, 960), 2, (640, 480), None)
    return CameraStream(HEAD, "head", "ego", (1280, 960), 1, (480, 360), rectification)


def launched(**cameras) -> dict:
    """A streams state file for the cameras given, each an entry as the writer lays it out."""
    return {"version": 1, "written_at": "2026-03-04T08:00:00+00:00", "no_rectify": False, "cameras": cameras}


def test_what_the_launcher_writes_is_what_the_backend_reads(tmp_path):
    corrected = head_stream(applied(table={"file": "rectify_ego.icrmap", "fnv1a64": "f" * 16, "bytes": 1382448}))
    unknown = CameraStream(WRIST, None, None, None, None, None, None)
    path = tmp_path / "run" / "streams_state.json"
    path.parent.mkdir()
    write_streams_state(path, [corrected, unknown], no_rectify=False)
    state = read_streams_state(path)
    assert state == StreamsState(cameras={HEAD: corrected, WRIST: unknown}, path=path, no_rectify=False)
    assert state.rectified(HEAD) and not state.rectified(WRIST)
    assert state.camera(HEAD).rectification["table"]["file"] == "rectify_ego.icrmap"
    # Written whole and renamed into place, so a backend that starts at once never reads half of it.
    assert [entry.name for entry in path.parent.iterdir()] == ["streams_state.json"]


def test_the_file_states_each_camera_by_name_with_its_stream_role_sizes_and_what_was_applied(tmp_path):
    path = tmp_path / "streams_state.json"
    write_streams_state(path, [head_stream()], no_rectify=True)
    written = json.loads(path.read_text())
    stamped = datetime.fromisoformat(written.pop("written_at"))
    assert timedelta(0) <= datetime.now().astimezone() - stamped <= timedelta(minutes=1)
    assert written == {
        "version": 1,
        "no_rectify": True,
        "cameras": {
            HEAD: {
                "stream": "head",
                "role": "ego",
                "source_size_wh": [1280, 960],
                "divisor": 2,
                "published_size_wh": [640, 480],
                "rectification": None,
            }
        },
    }
    assert read_streams_state(path).no_rectify is True
    # A run that bridges no camera still says so: the backend is always given a file.
    write_streams_state(path, [], no_rectify=False)
    assert read_streams_state(path) == StreamsState(cameras={}, path=path, no_rectify=False)


@pytest.mark.parametrize("word", ["true", 1, None, [True]])
def test_a_run_is_taken_for_one_started_without_rectification_only_on_a_real_true(tmp_path, word):
    put(tmp_path / "state.json", {**launched(), "no_rectify": word})
    assert read_streams_state(tmp_path / "state.json").no_rectify is False
    # A file from a launcher that does not say reads the same way.
    put(tmp_path / "state.json", {"version": 1, "cameras": {}})
    assert read_streams_state(tmp_path / "state.json").no_rectify is False


@pytest.mark.parametrize(
    ("content", "why"),
    [
        (None, "streams_state.json could not be read"),
        ("{not json", "streams_state.json is not valid JSON"),
        ("[]", "streams_state.json does not hold a JSON object"),
        ({"version": 2, "cameras": {}}, "streams_state.json is not version 1 of the streams state"),
        ({"version": True, "cameras": {}}, "streams_state.json is not version 1 of the streams state"),
        ({"version": 1.0, "cameras": {}}, "streams_state.json is not version 1 of the streams state"),
        ({"cameras": {}}, "streams_state.json is not version 1 of the streams state"),
        ({"version": 1}, "streams_state.json does not list its cameras"),
        ({"version": 1, "cameras": [HEAD]}, "streams_state.json does not list its cameras"),
        (launched(**{HEAD: "head"}), "streams_state.json does not describe the stream of camera 'head_camera'"),
        # Something was applied and the file does not say what: taken for nothing, the lens could be
        # calibrated from corrected video, so the whole file is refused.
        (
            launched(**{HEAD: {"stream": "head", "rectification": True}}),
            "streams_state.json does not describe the stream of camera 'head_camera'",
        ),
    ],
)
def test_a_streams_state_that_cannot_be_used_is_an_error_that_names_the_file_and_never_its_directory(
    tmp_path, content, why
):
    path = tmp_path / "streams_state.json"
    if content is not None:
        put(path, content)
    with pytest.raises(CalibrationFileError) as refused:
        read_streams_state(path)
    assert str(refused.value) == why and str(tmp_path) not in why


@pytest.mark.parametrize(
    "entry",
    [
        {"stream": 7, "role": ["ego"], "source_size_wh": "1280x992", "divisor": "2", "published_size_wh": [640]},
        {"source_size_wh": [1280, 992.0], "divisor": True, "published_size_wh": [0, 496]},
        {"source_size_wh": [1280, -992], "divisor": 0, "published_size_wh": [True, 496]},
        {},
    ],
)
def test_a_fact_that_is_not_of_its_shape_is_left_out_and_the_camera_stays_known(tmp_path, entry):
    put(tmp_path / "state.json", launched(**{HEAD: entry}))
    state = read_streams_state(tmp_path / "state.json")
    assert state.camera(HEAD) == CameraStream(HEAD, None, None, None, None, None, None)
    assert state.stamp(HEAD) is None and not state.rectified(HEAD)


def test_a_camera_the_launcher_did_not_report_and_a_role_no_camera_fills_have_no_stream():
    state = StreamsState(cameras={HEAD: head_stream()})
    for unknown in ("unlisted_camera", None):
        assert state.camera(unknown) is None and not state.rectified(unknown)
        assert state.stamp(unknown) is None and state.corrected_camera(unknown) is None
    assert StreamsState() == StreamsState(cameras={}, path=None, no_rectify=False)


def test_a_lens_solved_from_a_published_stream_is_stamped_with_its_divisor_and_source_size():
    without_size = CameraStream(WRIST, "wrist", "wrist_left", None, 2, None, None)
    state = StreamsState(cameras={HEAD: head_stream(), WRIST: without_size})
    assert state.stamp(HEAD) == {"divisor": 2, "source_size_wh": [1280, 960]}
    json.dumps(state.stamp(HEAD))
    # Without both numbers there is nothing to declare.
    assert state.stamp(WRIST) is None


def test_solved_intrinsics_are_stamped_with_the_stream_their_picture_was_published_by():
    stamp = stream_stamp(2, (1280, 960))
    # The entry a stream's state gives and the one made from the two numbers are the same entry.
    assert stamp == StreamsState(cameras={HEAD: head_stream()}).stamp(HEAD)
    assert published_by(stamp, (640, 480)) and published_by(stamp, [640, 480])
    assert not published_by(stamp, (1280, 960)) and not published_by(stamp, (640, 496))
    record = good_record()
    assert stamp_stream(record, stamp) == (
        True,
        "Stream: solved on the 1280x960 picture the camera bridge receives, divided by 2; the calibration "
        "records that for rectification.",
    )
    assert record["stream"] == {"divisor": 2, "source_size_wh": [1280, 960]}
    # The file holds an entry of its own: what is written later into the stamp it was made from is not in it.
    stamp["divisor"] = 4
    assert record["stream"]["divisor"] == 2
    assert declared_divisor(good_intrinsics(stream=record["stream"])) == 2
    undivided = good_record()
    assert stamp_stream(undivided, stream_stamp(1, SIZE))[0] and undivided["stream"]["divisor"] == 1


def test_intrinsics_solved_on_another_picture_than_the_streams_are_not_stamped_and_the_log_says_why():
    record = good_record()
    assert stamp_stream(record, stream_stamp(2, (1920, 1080))) == (
        False,
        "Stream: the take's 640x480 picture is not the 1920x1080 picture the camera bridge receives divided by 2, "
        "so the calibration records no stream; rectification will take it only for a picture of its own size.",
    )
    assert "stream" not in record
    # A stamp the record already held from an earlier solve is left as it was: nothing is written.
    kept = good_record(stream={"divisor": 1, "source_size_wh": list(SIZE)})
    assert not stamp_stream(kept, stream_stamp(3, (1280, 960)))[0]
    assert kept["stream"] == {"divisor": 1, "source_size_wh": list(SIZE)}


def test_a_corrected_stream_gives_no_stamp_since_its_divisor_is_the_plans_oversample():
    # Corrected at twice the published size and shrunk by 2: the published picture is the corrected one, and
    # by coincidence the size the received picture would have at that divisor.
    oversampled = CameraStream(HEAD, "head", "ego", (1280, 960), 2, (640, 480), applied(oversample=2))
    state = StreamsState(cameras={HEAD: oversampled})
    assert state.rectified(HEAD) and state.camera(HEAD).divisor == 2
    # A lens solved from this picture would otherwise be declared a solve of the received picture halved.
    assert state.stamp(HEAD) is None
    assert StreamsState(cameras={HEAD: head_stream(applied())}).stamp(HEAD) is None


def test_an_oversampled_stream_is_read_back_with_its_divisor_and_both_sizes(tmp_path):
    plan = plan_rectification(good_intrinsics(), SIZE, OutputGeometry((320, 240), oversample=2))
    record = plan.metadata(calibration_file=HEAD_INTRINSICS, calibration_sha256="0" * 64)
    path = tmp_path / "streams_state.json"
    write_streams_state(path, [CameraStream(HEAD, "head", "ego", SIZE, 2, (320, 240), record)], no_rectify=False)
    written = json.loads(path.read_text())["cameras"][HEAD]
    assert (written["divisor"], written["source_size_wh"], written["published_size_wh"]) == (
        2,
        list(SIZE),
        [320, 240],
    )
    assert written["rectification"]["oversample"] == 2 and written["rectification"]["table_size_wh"] == [640, 480]
    assert written["rectification"]["image_size_wh"] == [320, 240]
    stream = read_streams_state(path).camera(HEAD)
    assert (stream.divisor, stream.published_size_wh, stream.rectification) == (2, (320, 240), record)
    # The camera of the recorded video is the published picture's.
    corrected = read_streams_state(path).corrected_camera(HEAD)
    assert corrected.image_size_wh == (320, 240) and corrected.K.tolist() == plan.K.tolist()


@pytest.mark.parametrize(
    "stamp, divisor",
    [
        pytest.param(None, 1, id="no stamp"),
        pytest.param("published at half size", 1, id="a stamp that is no object"),
        pytest.param({"source_size_wh": [1280, 960]}, 1, id="a stamp that names no divisor"),
        ({"divisor": 2, "source_size_wh": [1280, 960]}, 2),
        # Whatever else the stamp says is handed on as it is, for the planner to refuse: never read as no stamp.
        ({"divisor": None}, None),
        ({"divisor": "2"}, "2"),
        ({"divisor": 0}, 0),
    ],
)
def test_the_divisor_a_calibration_declares_is_what_its_stream_stamp_says_and_one_without_a_stamp(stamp, divisor):
    assert declared_divisor(good_intrinsics(stream=stamp)) == divisor


def test_the_corrected_camera_of_a_stream_is_the_ideal_pinhole_camera_its_record_describes():
    record = applied()
    camera = StreamsState(cameras={HEAD: head_stream(record)}).corrected_camera(HEAD)
    assert camera.model == "pinhole" and camera.image_size_wh == (480, 360)
    assert camera.K.tolist() == record["K"] and not camera.dist.any()
    # A stream published as received has no corrected camera.
    assert StreamsState(cameras={HEAD: head_stream()}).corrected_camera(HEAD) is None
    # A record that describes no camera still says the video is corrected; asking for the camera says what
    # is wrong with it.
    broken = StreamsState(cameras={HEAD: head_stream({"K": "?"})})
    assert broken.rectified(HEAD)
    with pytest.raises(CalibrationFileError, match=r"rectification\.json: K is not numeric"):
        broken.corrected_camera(HEAD)


def test_a_sessions_record_lists_the_corrected_cameras_each_with_what_was_applied():
    record = applied()
    plain = CameraStream(WRIST, "wrist", "wrist_left", (1280, 800), 2, (640, 400), None)
    state = StreamsState(cameras={HEAD: head_stream(record), WRIST: plain})
    assert state.session_record() == {"version": 1, "cameras": {HEAD: record}}
    # No camera corrected: a session carries no record.
    assert (
        StreamsState(cameras={WRIST: plain}).session_record() is None and StreamsState().session_record() is None
    )


# --- what a take says was done to its video --------------------------------------------------------------------


def test_a_takes_session_is_the_directory_it_lies_in(episode):
    assert take_sessions(episode) == [episode.parent.resolve()]
    # A take that is not there has a session all the same: nothing is read to name it.
    assert take_sessions(episode.parent / "absent") == [episode.parent.resolve()]


@pytest.mark.parametrize("mark", [MANIFEST_DIR, SESSION_CONFIG_FILE])
def test_a_take_linked_inside_a_session_has_that_session_first_and_then_the_one_it_really_lies_in(
    episode, tmp_path, mark
):
    session = tmp_path / "studio" / "session_b"
    session.mkdir(parents=True)
    link = session / "episode_0"
    link.symlink_to(episode, target_is_directory=True)
    # A directory that merely holds a link is no session: the recorder leaves its marks in one.
    assert take_sessions(link) == [episode.parent.resolve()]
    if mark == MANIFEST_DIR:
        (session / mark).mkdir()
    else:
        (session / mark).write_text("video_sources: []\n")
    assert take_sessions(link) == [session.resolve(), episode.parent.resolve()]


@pytest.mark.parametrize("mark", [MANIFEST_DIR, SESSION_CONFIG_FILE])
def test_a_take_lies_in_a_recorded_session_when_a_directory_that_is_its_session_carries_a_sessions_marks(
    episode, tmp_path, mark
):
    # A directory that merely holds the episode says nothing of how it was recorded.
    assert not lies_in_recorded_session(episode) and not knows_how_recorded(episode)
    session = tmp_path / "studio" / "session_b"
    session.mkdir(parents=True)
    link = session / "episode_0"
    link.symlink_to(episode, target_is_directory=True)
    assert not lies_in_recorded_session(link)
    if mark == MANIFEST_DIR:
        (session / mark).mkdir()
    else:
        (session / mark).write_text("video_sources: []\n")
    # Named through the link in its session it lies in one; named by where the link leads it has left it.
    assert lies_in_recorded_session(link) and knows_how_recorded(link)
    assert not lies_in_recorded_session(episode) and not knows_how_recorded(episode)
    # The marks of the directory it really lies in count the same.
    (episode.parent / SESSION_CONFIG_FILE).write_text("video_sources: []\n")
    assert lies_in_recorded_session(episode) and knows_how_recorded(episode)


def test_marks_of_the_wrong_kind_do_not_make_a_session(episode):
    # The recorder's manifests are a directory and its configuration a file.
    (episode.parent / MANIFEST_DIR).write_text("")
    (episode.parent / SESSION_CONFIG_FILE).mkdir()
    assert not lies_in_recorded_session(episode)


@pytest.mark.parametrize("where", ["beside the episode", "in the episode"])
@pytest.mark.parametrize("record", ["a file", "a directory", "a link that leads nowhere"])
def test_a_take_outside_its_session_can_say_how_it_was_recorded_only_through_a_record_that_came_with_it(
    episode, record, where
):
    assert not knows_how_recorded(episode)
    own = (episode.parent if where == "beside the episode" else episode) / RECORD_NAME
    if record == "a file":
        put(own, {"version": 1, "cameras": {}})
    elif record == "a directory":
        own.mkdir()
    else:
        own.symlink_to(episode / "gone")
    # Something stands under the record's name, so the question goes to the reader, which answers or refuses.
    assert knows_how_recorded(episode)
    assert TAKE_OUTSIDE_SESSION == (
        "this take is not in the session it was recorded in, so whether its video was recorded corrected is "
        "unknown"
    )


def test_a_take_says_its_video_was_corrected_in_its_sessions_record_or_in_its_own(episode, tmp_path):
    # No record at all: recorded as received.
    assert recorded_rectification(episode, HEAD) is None
    entry = applied()
    put(episode.parent / RECORD_NAME, {"version": 1, "cameras": {HEAD: entry}})
    assert recorded_rectification(episode, HEAD) == entry
    # A camera the session's record does not list was recorded as received.
    assert recorded_rectification(episode, WRIST) is None
    # An offline corrected copy keeps its record inside the episode, and lists the cameras it left alone too.
    copy = tmp_path / "session_rectified" / "episode_0"
    left = {"rectified": False, "reason": "no camera role was given for this video"}
    put(
        copy / RECORD_NAME,
        {"version": 1, "written_at": "2026-03-04T08:00:00+00:00", "cameras": {HEAD: entry, WRIST: left}},
    )
    assert recorded_rectification(copy, HEAD) == entry and recorded_rectification(copy, WRIST) is None


@pytest.mark.parametrize("entry", [True, "rectified", {"rectified": "no"}, {}, None])
def test_a_camera_listed_in_any_other_way_than_as_left_alone_was_recorded_corrected(episode, entry):
    put(episode.parent / RECORD_NAME, {"cameras": {HEAD: entry}})
    # What was done is then not described, and is still not "nothing".
    assert recorded_rectification(episode, HEAD) == (entry if isinstance(entry, dict) else {})


@pytest.mark.parametrize("content", ["{not json", "[]", '{"version": 1}', '{"cameras": ["head_camera"]}'])
def test_a_record_that_cannot_be_read_is_never_taken_for_video_recorded_as_received(episode, content):
    put(episode.parent / RECORD_NAME, content)
    for camera in (HEAD, WRIST):
        with pytest.raises(TakeRecordError) as refused:
            recorded_rectification(episode, camera)
        assert str(refused.value) == RECORD_UNREADABLE
    assert RECORD_UNREADABLE == (
        "rectification.json of this take cannot be read, so whether its video was recorded corrected is unknown"
    )


@pytest.fixture
def nothing_is_opened(monkeypatch):
    """A file that is opened here fails the test at once: a named pipe would hold its reader for ever."""

    def opened(path):
        raise AssertionError(f"{path.name} was opened")

    monkeypatch.setattr(files, "_file_bytes", opened)


@pytest.mark.parametrize("where", ["session", "episode"])
def test_a_record_that_is_a_directory_is_unknown_and_never_as_received(episode, where):
    record = (episode.parent if where == "session" else episode) / RECORD_NAME
    record.mkdir()
    with pytest.raises(TakeRecordError) as refused:
        recorded_rectification(episode, HEAD)
    assert str(refused.value) == RECORD_UNREADABLE


@pytest.mark.parametrize("where", ["session", "episode"])
@pytest.mark.parametrize(
    "what",
    [
        "a link to a record",
        "a link out of the recording",
        "a link that leads nowhere",
        "a link to itself",
        "a pipe",
    ],
)
def test_a_record_a_recorder_did_not_write_is_not_read_and_what_it_says_is_unknown(
    episode, tmp_path, nothing_is_opened, where, what
):
    holder = episode.parent if where == "session" else episode
    record = holder / RECORD_NAME
    # A record that reads "left alone" for every camera: followed, the take would pass for recorded as received.
    put(holder / "kept.json", {"version": 1, "cameras": {HEAD: {"rectified": False}}})
    put(tmp_path / "elsewhere" / RECORD_NAME, {"version": 1, "cameras": {HEAD: {"rectified": False}}})
    if what == "a link to a record":
        record.symlink_to(holder / "kept.json")
    elif what == "a link out of the recording":
        record.symlink_to(tmp_path / "elsewhere" / RECORD_NAME)
    elif what == "a link that leads nowhere":
        record.symlink_to(holder / "moved away")
    elif what == "a link to itself":
        record.symlink_to(record)
    else:
        os.mkfifo(record)
    with pytest.raises(TakeRecordError) as refused:
        recorded_rectification(episode, HEAD)
    assert str(refused.value) == rectification_files.RECORD_NOT_READ
    assert rectification_files.RECORD_NOT_READ == (
        "rectification.json of this take is not a file a recorder wrote (it is a link, or no regular file), so it "
        "is not read and whether its video was recorded corrected is unknown"
    )


def test_a_file_a_recorder_did_not_write_is_told_from_its_name_alone(tmp_path, nothing_is_opened):
    unread = rectification_files.unread_reason
    put(tmp_path / "plain.json", {})
    (tmp_path / "folder.json").mkdir()
    (tmp_path / "linked.json").symlink_to(tmp_path / "plain.json")
    (tmp_path / "dangling.json").symlink_to(tmp_path / "gone.json")
    (tmp_path / "linked_folder.json").symlink_to(tmp_path / "folder.json")
    os.mkfifo(tmp_path / "pipe.json")
    # A regular file is read, nothing is nothing, and a directory is left to its reader, which fails on it by name.
    assert [unread(tmp_path / name) for name in ("plain.json", "absent.json", "folder.json")] == [None, None, None]
    for name in ("linked.json", "dangling.json", "linked_folder.json", "pipe.json"):
        assert unread(tmp_path / name) == (
            f"{name} is not a file a recorder wrote (it is a link, or no regular file), so it is not read"
        )


@pytest.mark.parametrize("what", ["a link", "a pipe"])
def test_a_takes_lens_file_a_recorder_did_not_write_is_not_the_takes_lens(tmp_path, nothing_is_opened, what):
    take_lens = rectification_files.take_lens
    named, stored = tmp_path / "named", tmp_path / "stored"
    put(stored / HEAD_INTRINSICS, good_record())
    assert take_lens([named, stored], "ego") == (stored / HEAD_INTRINSICS, None)
    assert take_lens([named, stored], "wrist_left") == (None, None)
    # Under the lens name of a session whose video was corrected, with the corrected picture's file beside it.
    put(named / HEAD_INTRINSICS, good_record())
    lens = named / HEAD_LENS_INTRINSICS
    if what == "a link":
        lens.symlink_to(stored / HEAD_INTRINSICS)
    else:
        os.mkfifo(lens)
    # Neither the role's own file beside it nor the next session's is taken in its place: each is another camera.
    assert take_lens([named, stored], "ego") == (
        None,
        f"{HEAD_LENS_INTRINSICS} is not a file a recorder wrote (it is a link, or no regular file), so it is not "
        "read",
    )


def test_the_first_record_that_lists_a_camera_stands_and_an_unreadable_one_beside_it_is_still_refused(episode):
    sessions, own = applied(balance=0.25), applied(balance=0.5)
    put(episode.parent / RECORD_NAME, {"cameras": {HEAD: sessions}})
    put(episode / RECORD_NAME, {"cameras": {HEAD: own, WRIST: own}})
    assert recorded_rectification(episode, HEAD) == sessions and recorded_rectification(episode, WRIST) == own
    # Unknown stays unknown whichever record is read first.
    put(episode / RECORD_NAME, "{not json")
    with pytest.raises(TakeRecordError):
        recorded_rectification(episode, HEAD)


def test_a_take_reached_through_a_link_in_its_session_is_read_by_that_sessions_record(episode, tmp_path):
    session = tmp_path / "studio" / "session_b"
    (session / MANIFEST_DIR).mkdir(parents=True)
    link = session / "episode_0"
    link.symlink_to(episode, target_is_directory=True)
    put(session / RECORD_NAME, {"version": 1, "cameras": {HEAD: applied()}})
    assert recorded_rectification(link, HEAD) == applied() and recorded_rectification(episode, HEAD) is None


def test_the_camera_as_a_take_saw_it_is_the_corrected_one_when_the_take_was_recorded_corrected(episode, tmp_path):
    lens = tmp_path / "calibration" / HEAD_INTRINSICS
    put(lens, good_record())
    # Recorded as received: the lens calibration given.
    seen = camera_as_recorded(episode, HEAD, lens)
    assert (seen.rectified, seen.intrinsics.image_size_wh) == (False, SIZE) and seen.intrinsics.dist.any()
    # Recorded corrected: the ideal pinhole camera the take's own record describes, not the lens.
    entry = applied()
    put(episode.parent / RECORD_NAME, {"version": 1, "cameras": {HEAD: entry}})
    seen = camera_as_recorded(episode, HEAD, lens)
    assert seen.rectified and seen.intrinsics.model == "pinhole" and not seen.intrinsics.dist.any()
    assert seen.intrinsics.image_size_wh == (480, 360) and seen.intrinsics.K.tolist() == entry["K"]
    # The lens file takes no part then, and need not be there.
    lens.unlink()
    assert camera_as_recorded(episode, HEAD, lens).rectified
    # For a take recorded as received it is the caller's to say what a missing lens file means.
    with pytest.raises(CalibrationFileError, match="^head_camera_intrinsics.json could not be read$"):
        camera_as_recorded(episode, WRIST, lens)


def test_a_take_whose_record_is_unreadable_or_describes_no_camera_is_not_looked_through(episode, tmp_path):
    lens = tmp_path / "calibration" / HEAD_INTRINSICS
    put(lens, good_record())
    put(episode.parent / RECORD_NAME, {"cameras": {HEAD: {"rectified": True}}})
    with pytest.raises(TakeRecordError) as refused:
        camera_as_recorded(episode, HEAD, lens)
    assert str(refused.value) == (
        "this take's video was recorded corrected, and rectification.json: K must be a finite 3x3 matrix"
    )
    put(episode.parent / RECORD_NAME, "{not json")
    with pytest.raises(TakeRecordError, match=RECORD_UNREADABLE):
        camera_as_recorded(episode, HEAD, lens)
    # Told apart from a lens file that cannot be read, which each caller words its own way.
    assert not issubclass(TakeRecordError, CalibrationFileError)


def test_a_record_of_another_picture_size_than_the_takes_video_is_said_of_the_record(episode, tmp_path):
    lens = tmp_path / "calibration" / HEAD_INTRINSICS
    put(lens, good_record())
    # A take recorded as received is held to its lens file by each tool, in that tool's words.
    assert record_size_problem(camera_as_recorded(episode, HEAD, lens), (320, 240)) is None
    put(episode.parent / RECORD_NAME, {"version": 1, "cameras": {HEAD: applied()}})
    corrected = camera_as_recorded(episode, HEAD, lens)
    assert record_size_problem(corrected, (480, 360)) is None
    # Nothing installed is at fault, and calibrating again would not cure it: the sentence is about the record.
    assert record_size_problem(corrected, (640, 480)) == (
        "this take's rectification.json says its corrected picture is 480x360, and its video is 640x480: the "
        "record is not of this video"
    )


def test_a_takes_own_lens_file_is_looked_for_in_its_session_directories_in_their_order(tmp_path):
    first, second = tmp_path / "named", tmp_path / "stored"
    put(second / HEAD_INTRINSICS, good_record())
    assert take_lens_file([first, second], "ego") == second / HEAD_INTRINSICS
    put(first / HEAD_LENS_INTRINSICS, good_record())
    assert take_lens_file([first, second], "ego") == first / HEAD_LENS_INTRINSICS
    assert take_lens_file([first, second], "wrist_left") is None and take_lens_file([], "ego") is None


def test_the_lens_of_a_take_recorded_corrected_is_refused_in_one_sentence_for_every_program():
    assert TAKE_RECORDED_CORRECTED == (
        "this take's video was recorded already corrected, so the lens cannot be calibrated from it; record a "
        "take with the capture stack started without rectification"
    )
    assert os.sep not in TAKE_RECORDED_CORRECTED and os.sep not in RECORD_UNREADABLE


# --- the files of a session whose video was recorded corrected ------------------------------------------------


def test_a_roles_lens_is_under_its_lens_name_where_that_stands_and_under_its_own_name_elsewhere(tmp_path):
    assert lens_file_in(tmp_path, "ego") is None and lens_file_in(tmp_path / "absent", "ego") is None
    put(tmp_path / HEAD_INTRINSICS, good_record())
    # A station's directory, a session of a run without correction, and a session written before the lens
    # was carried under a name of its own.
    assert lens_file_in(tmp_path, "ego") == tmp_path / HEAD_INTRINSICS
    assert lens_file_in(tmp_path, "wrist_left") is None
    put(tmp_path / HEAD_LENS_INTRINSICS, good_record())
    assert lens_file_in(tmp_path, "ego") == tmp_path / HEAD_LENS_INTRINSICS
    for role in ROLE_INTRINSICS:
        put(tmp_path / role / ROLE_INTRINSICS[role], good_record())
        put(tmp_path / role / ROLE_LENS_INTRINSICS[role], good_record())
        assert lens_file_in(tmp_path / role, role) == tmp_path / role / ROLE_LENS_INTRINSICS[role]


def test_a_lens_file_that_stands_there_out_of_reach_is_the_lens_and_is_not_passed_over(tmp_path):
    put(tmp_path / HEAD_INTRINSICS, good_record())
    lens = tmp_path / HEAD_LENS_INTRINSICS
    # A link that leads back to itself: reading it fails, and the role's own file is not read in its place.
    lens.symlink_to(lens)
    assert lens_file_in(tmp_path, "ego") == lens


def _corrected_session(episode, layout):
    """Lay out the session of ``episode`` as a run that corrected the head camera leaves it; returns the lens
    record and the corrected camera's."""
    lens, entry = good_record(), applied()
    put(episode.parent / RECORD_NAME, {"version": 1, "cameras": {HEAD: entry}})
    if layout == "lens under its own name":
        put(episode.parent / HEAD_INTRINSICS, entry)
        put(episode.parent / HEAD_LENS_INTRINSICS, lens)
    else:
        put(episode.parent / HEAD_INTRINSICS, lens)
    return lens, entry


@pytest.mark.parametrize("layout", ["lens under its own name", "lens under the role's name"])
def test_a_corrected_take_is_seen_through_the_corrected_camera_in_either_session_layout(episode, tmp_path, layout):
    lens, entry = _corrected_session(episode, layout)
    station = tmp_path / "calibration" / HEAD_INTRINSICS
    put(station, good_record())
    for named in (station, episode.parent / HEAD_INTRINSICS):
        seen = camera_as_recorded(episode, HEAD, named)
        assert seen.rectified and not seen.intrinsics.dist.any()
        assert seen.intrinsics.image_size_wh == (480, 360) and seen.intrinsics.K.tolist() == entry["K"]
    # The lens the offline copy and anything else that needs the glass reads.
    held = lens_file_in(episode.parent, "ego")
    assert json.loads(held.read_text()) == lens
    assert held.name == (HEAD_LENS_INTRINSICS if layout == "lens under its own name" else HEAD_INTRINSICS)
    if layout == "lens under its own name":
        # The role's own file there is the camera of the recorded video: the same camera the record gives.
        own = intrinsics_from_record(json.loads((episode.parent / HEAD_INTRINSICS).read_text()), HEAD_INTRINSICS)
        seen = camera_as_recorded(episode, HEAD, station).intrinsics
        assert own.K.tolist() == seen.K.tolist() and own.image_size_wh == seen.image_size_wh
        assert own.dist.tolist() == seen.dist.tolist() and own.model == seen.model


def test_the_lens_of_a_camera_left_alone_is_read_from_the_lens_file_beside_the_roles_own(episode, tmp_path):
    # The wrist stream was published as received in a run that corrected the head camera.
    _corrected_session(episode, "lens under its own name")
    wrist_lens = {**good_record(), "rms_px": 0.25}
    put(episode.parent / LEFT_WRIST_INTRINSICS, wrist_lens)
    seen = camera_as_recorded(episode, WRIST, episode.parent / LEFT_WRIST_INTRINSICS)
    assert not seen.rectified and seen.intrinsics.record == wrist_lens
    # Named by the role's own file where a lens file stands beside it, the lens is what is read: the role's
    # own file there is not a lens.
    put(episode.parent / LEFT_WRIST_LENS_INTRINSICS, {**good_record(), "rms_px": 0.125})
    put(episode.parent / LEFT_WRIST_INTRINSICS, applied())
    seen = camera_as_recorded(episode, WRIST, episode.parent / LEFT_WRIST_INTRINSICS)
    assert not seen.rectified and seen.intrinsics.record["rms_px"] == 0.125 and seen.intrinsics.dist.any()
    # A file under any other name is read as it is named.
    put(tmp_path / "lens.json", {**good_record(), "rms_px": 0.375})
    put(tmp_path / LEFT_WRIST_LENS_INTRINSICS, good_record())
    assert camera_as_recorded(episode, WRIST, tmp_path / "lens.json").intrinsics.record["rms_px"] == 0.375


@pytest.mark.parametrize("where", ["session", "episode"])
@pytest.mark.parametrize("role", sorted(ROLE_LENS_INTRINSICS))
def test_a_session_that_holds_a_lens_file_and_no_record_is_unknown_and_never_as_received(episode, where, role):
    holder = episode.parent if where == "session" else episode
    put(holder / ROLE_LENS_INTRINSICS[role], good_record())
    for camera in (HEAD, WRIST):
        with pytest.raises(TakeRecordError) as refused:
            recorded_rectification(episode, camera)
        assert str(refused.value) == RECORD_MISSING
    with pytest.raises(TakeRecordError, match="^rectification.json of this take is missing"):
        camera_as_recorded(episode, HEAD, holder / HEAD_INTRINSICS)
    assert RECORD_MISSING == (
        "rectification.json of this take is missing though its session holds the lens file of a corrected run, "
        "so whether its video was recorded corrected is unknown"
    )
    assert os.sep not in RECORD_MISSING
    # With its record the session reads again.
    put(holder / RECORD_NAME, {"version": 1, "cameras": {HEAD: applied()}})
    assert recorded_rectification(episode, HEAD) == applied() and recorded_rectification(episode, WRIST) is None
