# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The launcher's streams state as the backend takes it: named in the environment, read once with the library's
reader, a file that cannot be used standing for a run of which nothing is known; and the files a session of
corrected video carries."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

import recording_service.recording_service as service_module
from egocap.calibration import rectification_files, station_store
from egocap.calibration.files import ROLE_INTRINSICS, ROLE_LENS_INTRINSICS, intrinsics_from_record
from egocap.calibration.rectify import OutputGeometry, plan_rectification
from egocap_web import app as app_module
from egocap_web import streams_state
from egocap_web.recording_command import RecordingContext
from egocap_web.recording_session import RecordingSessionCoordinator
from egocap_web.streams_state import (
    LENS_CHANGED,
    SESSION_FILE_MISSING,
    SESSION_RECORD_NAME,
    STREAMS_STATE_ENV,
    STREAMS_UNREAD_HOLDS_RECORDING,
    CameraStream,
    SessionFiles,
    StreamsState,
    UnreadStreams,
    streams_state_from_env,
    streams_unknown,
)
from recording_service import ConfigurationError, Disposition
from tests.backend import qc_takes
from tests.backend.test_takes_left_behind_wire import TOKEN, _lose_capture, _restart, _send
from tests.recording.unit.calibration_rectify_helpers import fisheye_intrinsics, fisheye_record

HEAD, WRIST = "head_camera", "left_wrist_camera"
HEAD_FILE, HEAD_LENS_FILE = ROLE_INTRINSICS["ego"], ROLE_LENS_INTRINSICS["ego"]
LOGGER = "isaaccapture.egocap.streams_state"


def lens_bytes(**changes) -> bytes:
    """A head camera's lens file as a station holds it."""
    return json.dumps(fisheye_record(**changes), indent=2).encode()


def metadata(sha256: str | None = "0" * 8) -> dict:
    """The planner's own record of a corrected head camera, built from a lens file of the hash given."""
    plan = plan_rectification(fisheye_intrinsics(), (1280, 992), OutputGeometry((960, 720)), calibration_divisor=2)
    return plan.metadata(calibration_file=HEAD_FILE, calibration_sha256=sha256)


def applied(table: str = "head.icrmap", sha256: str | None = "0" * 8) -> dict:
    """What the launcher writes for a corrected stream: the plan's own record and the table file's facts."""
    return {**metadata(sha256), "table": {"file": table, "fnv1a64": "1" * 8, "bytes": 5529648}}


def station(tmp_path: Path, lens: bytes | None = None) -> Path:
    """A calibration directory, holding the head camera's lens file when one is given."""
    directory = tmp_path / "calibration"
    directory.mkdir(parents=True, exist_ok=True)
    if lens is not None:
        (directory / HEAD_FILE).write_bytes(lens)
    return directory


def corrected_run(tmp_path: Path, lens: bytes | None = None, **stream) -> tuple[StreamsState, Path]:
    """A run whose launcher corrected the head camera from the station's lens file, as the backend reads it,
    and the station's calibration directory."""
    lens = lens_bytes() if lens is None else lens
    directory = station(tmp_path, lens)
    record = applied(sha256=hashlib.sha256(lens).hexdigest())
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    state = read_streams_state(written(run, launched(**{HEAD: head_stream(rectification=record, **stream)})))
    return state, directory


def launched(**cameras) -> dict:
    """The launcher's file for the cameras given, each an entry as the launcher lays it out."""
    return {"version": 1, "written_at": "2026-03-04T08:00:00+00:00", "cameras": cameras}


def head_stream(**changes) -> dict:
    entry = {
        "stream": "head",
        "role": "ego",
        "source_size_wh": [1280, 992],
        "divisor": 2,
        "published_size_wh": [640, 496],
        "rectification": None,
    }
    return {**entry, **changes}


def written(tmp_path: Path, content) -> Path:
    path = tmp_path / "streams_state.json"
    path.write_text(content if isinstance(content, str) else json.dumps(content))
    return path


def read_streams_state(path: Path) -> StreamsState:
    """The state as the backend takes it when the launcher names ``path``."""
    return streams_state_from_env({STREAMS_STATE_ENV: str(path)})


def test_the_names_and_the_state_are_the_librarys_own_and_not_a_second_statement_of_them():
    assert streams_state.STREAMS_STATE_ENV is rectification_files.STREAMS_STATE_ENV
    assert streams_state.SESSION_RECORD_NAME is rectification_files.RECORD_NAME
    assert streams_state.StreamsState is rectification_files.StreamsState
    assert streams_state.CameraStream is rectification_files.CameraStream


def test_the_launchers_file_gives_each_cameras_stream_facts_and_which_are_corrected(tmp_path, caplog):
    corrected = head_stream(divisor=1, published_size_wh=[960, 720], rectification=applied())
    plain = {"stream": "wrist", "role": "wrist_left", "source_size_wh": [1280, 800], "divisor": 2}
    path = written(tmp_path, launched(**{HEAD: corrected, WRIST: plain}))
    with caplog.at_level(logging.INFO, logger=LOGGER):
        state = read_streams_state(path)
    assert state.path == path and sorted(state.cameras) == [HEAD, WRIST]
    head = state.camera(HEAD)
    assert (head.camera, head.stream, head.role) == (HEAD, "head", "ego")
    assert (head.source_size_wh, head.divisor, head.published_size_wh) == ((1280, 992), 1, (960, 720))
    assert head.rectified and head.rectification["table"]["file"] == "head.icrmap"
    wrist = state.camera(WRIST)
    # A fact the launcher left out is not known, and a stream it did not correct is published as received.
    assert (wrist.source_size_wh, wrist.divisor, wrist.published_size_wh) == ((1280, 800), 2, None)
    assert not wrist.rectified and wrist.rectification is None
    assert state.rectified(HEAD) and not state.rectified(WRIST)
    # A camera the launcher did not bridge, and a role no camera fills, have no stream and are not corrected.
    for unknown in ("oak_camera", None):
        assert state.camera(unknown) is None and not state.rectified(unknown)
    assert "2 camera stream(s), corrected: head_camera" in caplog.text
    assert state.no_rectify is False and "rectification switched off" not in caplog.text


def test_a_run_started_with_rectification_switched_off_is_kept_apart_from_one_whose_plan_asked_for_none(
    tmp_path, caplog
):
    path = written(tmp_path, {**launched(**{HEAD: head_stream()}), "no_rectify": True})
    with caplog.at_level(logging.INFO, logger=LOGGER):
        state = read_streams_state(path)
    assert state.no_rectify is True and not state.rectified(HEAD)
    assert (
        "1 camera stream(s), corrected: none; the run was started with rectification switched off" in caplog.text
    )


def test_with_no_file_named_there_are_no_stream_facts_nothing_is_corrected_and_nothing_is_unknown(tmp_path):
    for environment in ({}, {STREAMS_STATE_ENV: ""}):
        state = streams_state_from_env(environment)
        assert state == StreamsState() and state.cameras == {} and state.path is None
        # Nothing to know is not the same as a report that could not be read.
        assert not streams_unknown(state)
        files = SessionFiles(state, lambda: tmp_path)
        assert state.session_record() is None and files.files == () and files.ensure() is None
    path = written(tmp_path, launched(**{HEAD: head_stream()}))
    assert streams_state_from_env({STREAMS_STATE_ENV: str(path)}).camera(HEAD).divisor == 2


def test_the_backend_reads_the_file_the_launcher_names_in_the_environment(tmp_path, monkeypatch):
    path = written(tmp_path, launched(**{HEAD: head_stream()}))
    monkeypatch.setenv(STREAMS_STATE_ENV, str(path))
    assert streams_state_from_env().camera(HEAD).published_size_wh == (640, 496)
    monkeypatch.delenv(STREAMS_STATE_ENV)
    assert streams_state_from_env().cameras == {}


@pytest.mark.parametrize(
    ("content", "why"),
    [
        (None, "streams_state.json could not be read"),
        ("{not json", "streams_state.json is not valid JSON"),
        ({"version": 2, "cameras": {}}, "streams_state.json is not version 1 of the streams state"),
        # Something was applied and the file does not say what.
        (
            launched(**{HEAD: head_stream(rectification=True)}),
            "streams_state.json does not describe the stream of camera 'head_camera'",
        ),
        # A corrected camera's session files are named by its role, so a report that corrects a camera as no
        # role, or two as one, cannot stand for the run either.
        (
            launched(**{HEAD: head_stream(role=None, rectification=applied())}),
            "streams_state.json names no camera role for the corrected camera 'head_camera'",
        ),
        (
            launched(**{HEAD: head_stream(role="oak", rectification=applied())}),
            "streams_state.json names no camera role for the corrected camera 'head_camera'",
        ),
        (
            launched(
                **{
                    HEAD: head_stream(rectification=applied()),
                    WRIST: head_stream(stream="wrist", rectification=applied("wrist.icrmap")),
                }
            ),
            "streams_state.json names the role ego for two corrected cameras",
        ),
    ],
    ids=["missing", "damaged", "another-version", "undescribed", "no-role", "unknown-role", "one-role-twice"],
)
def test_a_file_that_cannot_be_used_leaves_the_run_unknown_and_says_why_in_the_log(tmp_path, caplog, content, why):
    path = tmp_path / "streams_state.json" if content is None else written(tmp_path, content)
    with caplog.at_level(logging.ERROR, logger=LOGGER):
        state = read_streams_state(path)
    # Unknown, which is not a run that corrects nothing: it holds no camera, and says that it knows none.
    assert isinstance(state, UnreadStreams) and streams_unknown(state)
    assert state.cameras == {} and state.path == path and state.problem == why
    assert f"could not be used ({why}): what this run does to each camera's video is unknown" in caplog.text
    assert "no take is recorded until the capture stack is started again" in caplog.text
    assert str(tmp_path) not in caplog.text
    # No session file is named for it: recording is held before any session opens.
    assert SessionFiles(state, lambda: tmp_path).files == ()


def test_an_uncorrected_camera_needs_no_role_and_two_plain_cameras_may_share_one(tmp_path):
    cameras = {HEAD: head_stream(role=None), WRIST: head_stream(stream="wrist", role=None)}
    state = read_streams_state(written(tmp_path, launched(**cameras)))
    assert not streams_unknown(state) and sorted(state.cameras) == [HEAD, WRIST]


def test_a_session_of_a_corrected_run_carries_its_record_the_corrected_camera_and_the_lens(tmp_path):
    lens = lens_bytes()
    state, directory = corrected_run(tmp_path, lens)
    record = state.camera(HEAD).rectification
    files = SessionFiles(state, lambda: directory)
    # Named whether or not they are written yet, in the order the session lists them.
    assert [file.name for file in files.files] == [SESSION_RECORD_NAME, HEAD_FILE, HEAD_LENS_FILE]
    assert SESSION_RECORD_NAME == "rectification.json" and HEAD_LENS_FILE == "head_camera_lens_intrinsics.json"
    assert not any(file.source.exists() for file in files.files)
    assert files.ensure() is None
    run = state.path.parent
    # Beside the launcher's file, each under a name of its own there: none is taken for the launcher's.
    assert [file.source for file in files.files] == [
        run / f"session_{name}" for name in (SESSION_RECORD_NAME, HEAD_FILE, HEAD_LENS_FILE)
    ]
    whole, camera, carried = (file.source for file in files.files)
    assert json.loads(whole.read_text()) == {"version": 1, "cameras": {HEAD: record}} == state.session_record()
    # The corrected camera is the planner's own record, to the key: what the launcher added about its table
    # is not part of it.
    described = json.loads(camera.read_text())
    assert described == json.loads(json.dumps(metadata(hashlib.sha256(lens).hexdigest())))
    assert "table" not in described and "table" in record
    # It reads as an intrinsics file of the recorded video: the corrected size, and no distortion left.
    corrected = intrinsics_from_record(described, HEAD_FILE)
    assert corrected.image_size_wh == (960, 720) and not corrected.dist.any()
    # The lens it was built from, byte for byte.
    assert carried.read_bytes() == lens
    # Each has the permissions of any new file: a session's files are read by other accounts than the recorder's.
    plain = run / "plain"
    plain.write_text("")
    assert {file.source.stat().st_mode for file in files.files} == {plain.stat().st_mode}


def test_the_copies_are_written_once_and_a_lens_installed_later_in_the_run_does_not_replace_the_runs_own(tmp_path):
    lens = lens_bytes()
    state, directory = corrected_run(tmp_path, lens)
    files = SessionFiles(state, lambda: directory)
    assert files.ensure() is None
    stamps = [file.source.stat().st_mtime_ns for file in files.files]
    # Another lens is installed while the run goes on: the bridge still corrects with the first.
    (directory / HEAD_FILE).write_bytes(lens_bytes(calibrated_at="2026-03-05T09:00:00+00:00"))
    assert files.ensure() is None
    assert [file.source.stat().st_mtime_ns for file in files.files] == stamps
    assert files.files[-1].source.read_bytes() == lens
    # A copy that went away is written again, while what it is a copy of is still there.
    files.files[0].source.unlink()
    files.files[1].source.unlink()
    assert files.ensure() is None and all(file.source.is_file() for file in files.files)


def test_a_lens_file_that_is_not_the_one_the_correction_was_built_from_is_not_carried_and_holds_the_take(
    tmp_path, caplog
):
    state, directory = corrected_run(tmp_path)
    where = [directory]
    files = SessionFiles(state, lambda: where[0])
    # Replaced between the launcher's start and the first look: another lens beside this correction would
    # describe glass the recorded video never passed through.
    (directory / HEAD_FILE).write_bytes(lens_bytes(calibrated_at="2026-03-05T09:00:00+00:00"))
    with caplog.at_level(logging.ERROR, logger=LOGGER):
        said = files.ensure()
    assert said == LENS_CHANGED.format(name=HEAD_FILE)
    assert said == (
        "head_camera_intrinsics.json is no longer the lens calibration this run's correction was built from, so "
        "no take can be recorded; start the capture stack again"
    )
    assert "The lens file of ego is not the one this run's correction was built from" in caplog.text
    record, camera, lens = files.files
    # The record and the corrected camera are the run's own and are there; the lens is not, and the recorder
    # is told to require it.
    assert record.source.is_file() and camera.source.is_file() and not lens.source.exists()
    # Gone altogether is no better.
    (directory / HEAD_FILE).unlink()
    assert files.ensure() == LENS_CHANGED.format(name=HEAD_FILE)
    # The directory is asked for at each use: once it is one that holds the right file, the file is carried.
    where[0] = station(tmp_path / "second", lens_bytes())
    assert files.ensure() is None and lens.source.read_bytes() == lens_bytes()


def test_a_record_that_states_no_hash_of_its_lens_file_carries_the_file_as_it_is(tmp_path):
    lens = lens_bytes(calibrated_at="2026-03-05T09:00:00+00:00")
    directory = station(tmp_path, lens)
    for unstated in (applied(sha256=None), {**applied(), "calibration": "head"}):
        run = tmp_path / f"run{len(list(tmp_path.iterdir()))}"
        run.mkdir()
        state = read_streams_state(written(run, launched(**{HEAD: head_stream(rectification=unstated)})))
        files = SessionFiles(state, lambda: directory)
        assert files.ensure() is None and files.files[-1].source.read_bytes() == lens


def test_the_copies_go_where_they_are_told_or_into_a_directory_of_the_runs_own(tmp_path):
    state, directory = corrected_run(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    files = SessionFiles(state, lambda: directory, elsewhere)
    assert files.ensure() is None and {file.source.parent for file in files.files} == {elsewhere}
    # A state that was not read from a file has no run directory to write beside.
    unfiled = StreamsState(cameras=dict(state.cameras))
    files = SessionFiles(unfiled, lambda: directory)
    assert files.ensure() is None
    (parent,) = {file.source.parent for file in files.files}
    assert parent.name.startswith("egocap-run-") and len(files.files) == 3


def test_a_corrected_camera_whose_role_is_not_a_stations_has_the_record_alone():
    # Only a state built by hand holds one: the reader refuses a report that corrects a camera as no role.
    corrected = CameraStream(HEAD, "head", None, (1280, 992), 1, (960, 720), {"rectified": True})
    files = SessionFiles(StreamsState(cameras={HEAD: corrected}), lambda: Path("nowhere"))
    assert [file.name for file in files.files] == [SESSION_RECORD_NAME] and files.ensure() is None
    assert json.loads(files.files[0].source.read_text()) == {"version": 1, "cameras": {HEAD: {"rectified": True}}}


def test_a_copy_that_cannot_be_written_holds_the_take_in_the_tools_words_and_stays_required(
    tmp_path, monkeypatch, caplog
):
    state, directory = corrected_run(tmp_path)
    files = SessionFiles(state, lambda: directory)

    def full_disk(path, data):
        raise OSError(28, "No space left on device", str(path))

    monkeypatch.setattr(streams_state, "write_json", full_disk)
    with caplog.at_level(logging.ERROR, logger=LOGGER):
        said = files.ensure()
    assert said == SESSION_FILE_MISSING
    assert said == (
        "the record of this run's rectification is missing, so no take can be recorded; start the capture stack "
        "again"
    )
    # The cause is the log's; the sentence names neither the file's place nor why.
    assert "A session file of this run's rectification could not be written" in caplog.text
    # Named all the same: a required file that is not there holds every session, where a missing optional
    # one would let corrected video be recorded with no word of it.
    assert len(files.files) == 3 and not any(file.source.exists() for file in files.files)
    monkeypatch.undo()
    assert files.ensure() is None


def test_a_lens_copy_that_fails_half_way_leaves_nothing_under_its_name_or_beside_it(tmp_path, monkeypatch):
    state, directory = corrected_run(tmp_path)
    files = SessionFiles(state, lambda: directory)
    real = streams_state.os.replace

    def refused(source, target):
        if Path(target).name == f"session_{HEAD_LENS_FILE}":
            raise OSError(13, "Permission denied")
        return real(source, target)

    monkeypatch.setattr(streams_state.os, "replace", refused)
    assert files.ensure() == SESSION_FILE_MISSING
    run = state.path.parent
    assert sorted(path.name for path in run.iterdir()) == [
        f"session_{HEAD_FILE}",
        f"session_{SESSION_RECORD_NAME}",
        "streams_state.json",
    ]


def monitor() -> SimpleNamespace:
    """A capture monitor with no camera, which is all the recorder's configuration asks of it here."""
    return SimpleNamespace(camera_descriptors=(), native=SimpleNamespace(started=SimpleNamespace(streams=[])))


def test_the_recorder_is_told_to_copy_the_runs_files_into_every_session_and_to_require_them(tmp_path, monkeypatch):
    state, directory = corrected_run(tmp_path)
    monkeypatch.setattr(app_module, "calibration_dir", lambda: directory)
    files = SessionFiles(state, lambda: directory)
    # Asking for the assets is asked on the event loop and does no file work: nothing is written by it.
    unwritten = app_module._session_calibration_assets(files)
    assert not any(asset.path.exists() for asset in unwritten if asset.required)
    # The coordinator has them written, in a thread, before each session opens.
    assert files.ensure() is None
    assets = app_module._session_calibration_assets(files)
    assert assets == unwritten
    by_name = {asset.name: asset for asset in assets}
    # The station's files keep their names and order, and the corrected role's own file is now the run's:
    # under the usual name a reader finds the camera the session's video was recorded with.
    assert [asset.name for asset in assets] == [
        *app_module._STATION_CALIBRATION_FILES,
        SESSION_RECORD_NAME,
        HEAD_LENS_FILE,
    ]
    assert sorted(app_module._STATION_CALIBRATION_FILES) == sorted(station_store.CALIBRATION_FILES)
    run = state.path.parent
    assert by_name[HEAD_FILE].path == run / f"session_{HEAD_FILE}" and by_name[HEAD_FILE].required
    assert by_name[SESSION_RECORD_NAME].required and by_name[HEAD_LENS_FILE].required
    # Every other station file stays the station's own, and optional.
    others = [asset for asset in assets if asset.name not in (HEAD_FILE, SESSION_RECORD_NAME, HEAD_LENS_FILE)]
    assert all(asset.path == directory / asset.name and not asset.required for asset in others)
    # What was written is there to copy: the recorder copies files, not promises.
    assert all(by_name[name].path.is_file() for name in (HEAD_FILE, SESSION_RECORD_NAME, HEAD_LENS_FILE))
    assert json.loads(by_name[SESSION_RECORD_NAME].path.read_text()) == state.session_record()
    assert by_name[HEAD_LENS_FILE].path.read_bytes() == (directory / HEAD_FILE).read_bytes()
    config = app_module._recording_config_factory(monitor(), None, tmp_path / "out", session_files=files)()
    assert config.calibration_assets == assets


def test_the_configuration_that_only_looks_at_earlier_sessions_names_the_runs_files_and_writes_none(
    tmp_path, monkeypatch, caplog
):
    state, directory = corrected_run(tmp_path)
    monkeypatch.setattr(app_module, "calibration_dir", lambda: directory)
    files, run = SessionFiles(state, lambda: directory), state.path.parent

    def configuration(opens_sessions: bool):
        factory = app_module._recording_config_factory
        return factory(monitor(), None, tmp_path / "out", session_files=files, opens_sessions=opens_sessions)()

    # It is built every few seconds to list what earlier sessions left: it neither writes a copy nor looks for one.
    looking = configuration(False)
    assert sorted(path.name for path in run.iterdir()) == ["streams_state.json"] and files.problem is None
    # A session about to record needs the copies: the coordinator has them written before it opens one, as
    # the application wires it (``before_session_opens``), and the configuration only names them.
    assert files.ensure() is None
    recording = configuration(True)
    assert all(asset.path.is_file() for asset in recording.calibration_assets if asset.required)
    # Both name the same files, so a take of this run is found recorded under the configuration that looks.
    assert looking.calibration_assets == recording.calibration_assets
    assert service_module._digest(looking) == service_module._digest(recording)
    # A lens replaced since, with the run's copy of it gone, is the next session's to be held for: a look says
    # nothing of it, and logs nothing however often it is repeated.
    (directory / HEAD_FILE).write_bytes(lens_bytes(calibrated_at="2026-03-05T09:00:00+00:00"))
    (run / f"session_{HEAD_LENS_FILE}").unlink()
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert configuration(False).calibration_assets == recording.calibration_assets
    assert files.problem is None and caplog.records == []
    # Nor does the configuration of a session about to open: it is the write before the open that finds it.
    assert configuration(True).calibration_assets == recording.calibration_assets and files.problem is None
    files.ensure()
    assert files.problem == LENS_CHANGED.format(name=HEAD_FILE)


async def test_a_look_at_earlier_sessions_during_a_take_does_not_hold_the_take_for_a_file_that_went_missing(
    tmp_path, monkeypatch
):
    """A coordinator wired as the application wires it in a run that corrects the head camera: recording is
    held while a file of the run's sessions cannot be had, and what earlier sessions left is read again from
    time to time, during a take too."""
    state, directory = corrected_run(tmp_path)
    monkeypatch.setattr(app_module, "calibration_dir", lambda: directory)
    files, run = SessionFiles(state, lambda: directory), state.path.parent
    assert files.ensure() is None
    recorded = SimpleNamespace(camera_descriptors=(qc_takes.CAMERA,), native=SimpleNamespace(started=None))

    def configuration(opens_sessions: bool):
        return app_module._recording_config_factory(
            recorded,
            qc_takes.STATION,
            tmp_path / "out",
            video_encoder="opencv_mp4v",
            session_files=files,
            opens_sessions=opens_sessions,
        )

    coordinator = RecordingSessionCoordinator(
        configuration(True),
        scan_config_factory=configuration(False),
        queue_capacity=8192,
        readiness_check=app_module._held_without_session_files(files, qc_takes.ALWAYS_READY),
        watch_seconds=0.0,
    )
    coordinator.before_session_opens = files.ensure
    coordinator.set_task("pour water")
    episode = await coordinator.start_episode("alex")
    frames = qc_takes.take_frames()
    qc_takes.offer(coordinator, frames[: len(frames) // 2])
    # While the take records, the station's lens is replaced and the run's copy of it goes away.
    (directory / HEAD_FILE).write_bytes(lens_bytes(calibrated_at="2026-03-05T09:00:00+00:00"))
    (run / f"session_{HEAD_LENS_FILE}").unlink()
    await coordinator.refresh_pending()
    qc_takes.offer(coordinator, frames[len(frames) // 2 :])
    # The take was recorded whole in a session that carries the files it opened with: it is kept, not interrupted.
    result = await coordinator.stop_episode(episode.episode_id)
    assert result.disposition is Disposition.KEPT and files.problem is None
    assert (result.final_path.parent / HEAD_LENS_FILE).read_bytes() == lens_bytes()
    # The next session is the one that cannot carry the lens: it is refused, and recording is held from then on.
    await coordinator.new_batch()
    with pytest.raises(ConfigurationError):
        await coordinator.start_episode("alex")
    assert coordinator.readiness() == (False, LENS_CHANGED.format(name=HEAD_FILE))
    await coordinator.close(final=True)


CANNOT_REOPEN = (
    "This take's session cannot be reopened under the current settings: its source declarations or calibration "
    "files have changed. The take was left on disk."
)


async def test_a_take_left_by_a_run_that_corrected_nothing_is_resolved_only_by_a_run_started_the_same_way(
    tmp_path, monkeypatch
):
    """Three backends, one after another, over the same recordings: the second corrects the head camera, so its
    sessions carry files the first one's session does not hold, and a session is reopened only as it was
    recorded."""
    root = tmp_path / "out"

    async def interrupted_take(context) -> str:
        started = await _send(context, "start_episode")
        qc_takes.offer(context.coordinator, qc_takes.take_frames()[:60])
        await _lose_capture(context)
        return started["snapshot"]["current_episode_id"]

    plain = await _restart(root)
    uncorrected = await interrupted_take(plain)
    await plain.coordinator.close(final=True)

    state, directory = corrected_run(tmp_path)
    monkeypatch.setattr(app_module, "calibration_dir", lambda: directory)
    files = SessionFiles(state, lambda: directory)
    assert files.ensure() is None
    recorded = SimpleNamespace(camera_descriptors=(qc_takes.CAMERA,), native=SimpleNamespace(started=None))

    def configuration(opens_sessions: bool):
        return app_module._recording_config_factory(
            recorded,
            qc_takes.STATION,
            root,
            video_encoder="opencv_mp4v",
            session_files=files,
            opens_sessions=opens_sessions,
        )

    coordinator = RecordingSessionCoordinator(
        configuration(True),
        scan_config_factory=configuration(False),
        queue_capacity=8192,
        readiness_check=qc_takes.ALWAYS_READY,
        watch_seconds=0.0,
    )
    coordinator.set_task("pour water")
    correcting = RecordingContext(coordinator=coordinator, control_token=TOKEN)
    await coordinator.refresh_pending()
    # The take is listed, and nothing is done to it: its session does not hold the files this run requires.
    (row,) = correcting.snapshot()["pending_takes"]
    assert (row["episode_id"], row["current"], row["recoverable"]) == (uncorrected, False, False)
    before = qc_takes.tree(root)
    for action in ("discard_pending", "recover_pending"):
        reply = await _send(correcting, action, episode_id=uncorrected)
        assert (reply["outcome"], reply["reason"]) == ("rejected", CANNOT_REOPEN)
    assert qc_takes.tree(root) == before
    # This run's own takes are resolved as ever, and one it leaves behind is the next backend's to list.
    corrected = await interrupted_take(correcting)
    await coordinator.close(final=True)

    # Started as the first take was recorded, a backend discards it; the corrected run's take it discards too,
    # since the files its session holds are none this run requires.
    again = await _restart(root)
    assert sorted(row["episode_id"] for row in again.snapshot()["pending_takes"]) == sorted(
        [uncorrected, corrected]
    )
    for episode_id in (uncorrected, corrected):
        reply = await _send(again, "discard_pending", episode_id=episode_id)
        assert (reply["outcome"], reply["reason"]) == ("ok", None)
    assert again.snapshot()["pending_takes"] == []
    await again.coordinator.close(final=True)


def test_a_run_that_corrects_nothing_carries_the_stations_files_and_no_other(tmp_path, monkeypatch):
    directory = station(tmp_path, lens_bytes())
    monkeypatch.setattr(app_module, "calibration_dir", lambda: directory)
    plain = read_streams_state(written(tmp_path, launched(**{HEAD: head_stream()})))
    expected = app_module._station_calibration_assets()
    assert [asset.name for asset in expected] == list(app_module._STATION_CALIBRATION_FILES)
    assert all(asset.path == directory / asset.name and not asset.required for asset in expected)
    for state in (plain, StreamsState()):
        files = SessionFiles(state, lambda: directory)
        assert app_module._session_calibration_assets(files) == expected
        config = app_module._recording_config_factory(monitor(), None, tmp_path / "out", session_files=files)()
        assert config.calibration_assets == expected
    assert app_module._session_calibration_assets() == expected
    assert app_module._recording_config_factory(monitor(), None, tmp_path / "out")().calibration_assets == expected
    # Nothing was written beside the launcher's file for it.
    assert sorted(path.name for path in tmp_path.iterdir()) == ["calibration", "streams_state.json"]


def test_recording_is_held_in_the_tools_words_while_a_file_of_the_runs_sessions_cannot_be_had(tmp_path):
    def ready() -> tuple[bool, str | None]:
        return True, None

    state, directory = corrected_run(tmp_path)
    files = SessionFiles(state, lambda: directory)
    held = app_module._held_without_session_files(files, ready)
    # Nothing was looked for yet, and nothing is held.
    assert files.problem is None and held() == (True, None)
    # The lens the run's correction was built from is not the station's any more: the session could not carry
    # it, and the recorder's own refusal of the session would name the directory of the missing copy.
    (directory / HEAD_FILE).write_bytes(lens_bytes(calibrated_at="2026-03-05T09:00:00+00:00"))
    said = files.ensure()
    assert said == LENS_CHANGED.format(name=HEAD_FILE) == files.problem
    assert held() == (False, said) and str(tmp_path) not in said
    # Whatever else holds a take is said once the files are there.
    (directory / HEAD_FILE).write_bytes(lens_bytes())
    assert files.ensure() is None and files.problem is None and held() == (True, None)
    assert app_module._held_without_session_files(files, lambda: (False, "capture is not running"))() == (
        False,
        "capture is not running",
    )
    # A run that corrects nothing carries no file of its own, and is checked as it was.
    plain = read_streams_state(written(tmp_path, launched(**{HEAD: head_stream()})))
    for uncorrected in (plain, StreamsState()):
        assert app_module._held_without_session_files(SessionFiles(uncorrected, lambda: directory), ready) is ready


def test_recording_is_held_for_the_whole_run_while_the_launchers_report_could_not_be_read(tmp_path):
    def ready() -> tuple[bool, str | None]:
        return True, None

    unknown = read_streams_state(tmp_path / "streams_state.json")
    held = app_module._held_while_streams_unknown(unknown, ready)
    assert held() == (False, STREAMS_UNREAD_HOLDS_RECORDING)
    assert STREAMS_UNREAD_HOLDS_RECORDING == (
        "the launcher's report of the camera streams could not be read, so a take could not say whether its "
        "video is corrected; start the capture stack again"
    )
    # A run that was read, and a backend that was given no report at all, are checked as they were.
    plain = read_streams_state(written(tmp_path, launched(**{HEAD: head_stream()})))
    for state in (plain, StreamsState()):
        assert app_module._held_while_streams_unknown(state, ready) is ready
