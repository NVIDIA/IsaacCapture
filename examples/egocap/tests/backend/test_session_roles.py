# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Every session states which camera filled each role when it was opened, through the recorder's own copy of
its calibration assets, also for uncorrected video and without holding a take for it."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace

from egocap.calibration.rectification_files import CameraStream, StreamsState
from egocap_web import app as app_module
from egocap_web import session_roles
from egocap_web.recording_session import RecordingSessionCoordinator
from egocap_web.session_roles import SESSION_ROLES_NAME, SessionRoles, recorded_roles, roles_record
from recording_service import Disposition, RecordingService
from recording_service import native_recorder as native_module
from recording_service import recording_service as service_module
from tests.backend import qc_takes
from tests.backend.test_takes_left_behind_wire import _context, _send, _take

ROLES = {"ego": "cam_a", "wrist_left": "cam_b", "wrist_right": None}
SWAPPED = {"ego": "cam_a", "wrist_left": None, "wrist_right": "cam_b"}


def _run(roles: dict[str, str | None], path: Path | None = None) -> StreamsState:
    cameras = {
        name: CameraStream(name, name, role, (1280, 960), 2, (640, 480), None) for name, role in roles.items()
    }
    return StreamsState(cameras=cameras, path=path)


def test_the_record_states_the_camera_in_each_role_and_what_a_bridged_stream_was_started_as():
    assert roles_record(ROLES, StreamsState()) == {"version": 1, "camera_roles": ROLES}
    launched = roles_record(ROLES, _run({"cam_a": "ego", "cam_b": "wrist_left", "cam_c": None}))
    assert launched == {
        "version": 1,
        "camera_roles": ROLES,
        "started_as": {"cam_a": "ego", "cam_b": "wrist_left", "cam_c": None},
    }


def test_the_copy_for_an_opening_session_is_written_with_the_roles_of_that_moment_and_is_never_required(tmp_path):
    roles = dict(ROLES)
    record = SessionRoles(lambda: roles, StreamsState(), tmp_path)
    (asset,) = record.session_asset()
    assert (asset.name, asset.required, asset.path) == (
        "camera_roles.json",
        False,
        tmp_path / "session_camera_roles.json",
    )
    assert json.loads(asset.path.read_text())["camera_roles"] == ROLES
    # The next session opens after the roles changed: its copy says so.
    roles.update(SWAPPED)
    (later,) = record.session_asset()
    assert json.loads(later.path.read_text())["camera_roles"] == SWAPPED


def test_a_look_at_earlier_sessions_names_the_file_and_writes_nothing(tmp_path):
    record = SessionRoles(lambda: ROLES, StreamsState(), tmp_path)
    (named,) = record.named()
    assert (named.name, named.required) == (SESSION_ROLES_NAME, False) and not named.path.is_file()
    assert list(tmp_path.iterdir()) == []


def test_the_copy_lies_beside_the_launchers_file_and_a_backend_started_by_hand_makes_a_place(
    tmp_path, monkeypatch
):
    run = tmp_path / "run"
    run.mkdir()
    (launched,) = SessionRoles(lambda: ROLES, _run({"cam_a": "ego"}, run / "streams_state.json")).session_asset()
    assert launched.path == run.resolve() / "session_camera_roles.json"
    assert json.loads(launched.path.read_text())["started_as"] == {"cam_a": "ego"}
    made = tmp_path / "made"
    monkeypatch.setattr(session_roles.tempfile, "mkdtemp", lambda prefix: made.mkdir() or str(made))
    by_hand = SessionRoles(lambda: ROLES, StreamsState())
    assert by_hand.session_asset()[0].path == made / "session_camera_roles.json"
    # The place is made once.
    assert by_hand.session_asset()[0].path.parent == made


def test_a_record_that_cannot_be_written_is_recorded_absent_and_an_earlier_sessions_copy_is_not_taken(
    tmp_path, monkeypatch, caplog
):
    record = SessionRoles(lambda: ROLES, StreamsState(), tmp_path)
    (first,) = record.session_asset()

    def failing(path, content):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(session_roles, "write_json", failing)
    with caplog.at_level(logging.ERROR, logger="isaaccapture.egocap.session_roles"):
        (absent,) = record.session_asset()
    assert not absent.path.is_file() and not absent.required and not first.path.exists()
    assert "could not be written" in caplog.text

    def no_place(prefix):
        raise OSError(13, "Permission denied")

    monkeypatch.setattr(session_roles.tempfile, "mkdtemp", no_place)
    (nowhere,) = SessionRoles(lambda: ROLES, StreamsState()).session_asset()
    assert not nowhere.path.is_file() and not nowhere.required


def _monitor():
    return SimpleNamespace(camera_descriptors=(qc_takes.CAMERA,), native=SimpleNamespace(started=None))


def _configuration(root: Path, record: SessionRoles | None, opens_sessions: bool = True):
    given = None if record is None else record.session_asset if opens_sessions else record.named
    return app_module._recording_config_factory(
        _monitor(),
        qc_takes.STATION,
        root,
        video_encoder="opencv_mp4v",
        opens_sessions=opens_sessions,
        roles_record=given,
    )


def test_the_recorder_is_handed_the_record_after_the_stations_files_under_one_configuration(tmp_path):
    record = SessionRoles(lambda: ROLES, StreamsState(), tmp_path / "run-files")
    (tmp_path / "run-files").mkdir()
    recording = _configuration(tmp_path / "out", record)()
    names = [asset.name for asset in recording.calibration_assets]
    assert names == [*app_module._STATION_CALIBRATION_FILES, "camera_roles.json"]
    looking = _configuration(tmp_path / "out", record, opens_sessions=False)()
    # A take of this run is found recorded under the configuration that only looks.
    assert service_module._digest(looking) == service_module._digest(recording)
    # A configuration built without it names no such file, as before.
    plain = _configuration(tmp_path / "out", None)()
    assert [asset.name for asset in plain.calibration_assets] == list(app_module._STATION_CALIBRATION_FILES)
    # Naming the record makes no other configuration of it: a take recorded without it is finished under this.
    assert service_module._digest(plain) == service_module._digest(recording)
    assert service_module._layout_digest(plain) == service_module._layout_digest(recording)


async def test_a_session_of_uncorrected_video_carries_the_roles_it_was_recorded_with_and_the_next_one_its_own(
    tmp_path,
):
    roles = dict(ROLES)
    (tmp_path / "run-files").mkdir()
    record = SessionRoles(lambda: roles, StreamsState(), tmp_path / "run-files")
    coordinator = RecordingSessionCoordinator(
        _configuration(tmp_path / "out", record),
        scan_config_factory=_configuration(tmp_path / "out", record, opens_sessions=False),
        queue_capacity=8192,
        readiness_check=qc_takes.ALWAYS_READY,
        watch_seconds=0.0,
    )
    coordinator.set_task("pour water")
    first = await qc_takes.record(coordinator)
    assert first.disposition is Disposition.KEPT
    session = first.final_path.parent
    carried = session / "camera_roles.json"
    assert json.loads(carried.read_text()) == {"version": 1, "camera_roles": ROLES}
    # Recorded as one of the session's own files, by its hash: what upload sends beside the take.
    preserved = json.loads((session / service_module.MANIFEST_DIR / service_module.CALIBRATION_RECORD).read_text())
    assert preserved["camera_roles.json"] == hashlib.sha256(carried.read_bytes()).hexdigest()
    # The roles change and the batch ends, as the station service ends it: the next session states the new ones.
    roles.update(SWAPPED)
    await coordinator.new_batch()
    second = await qc_takes.record(coordinator)
    assert second.final_path.parent != session
    assert json.loads((second.final_path.parent / "camera_roles.json").read_text())["camera_roles"] == SWAPPED
    assert json.loads(carried.read_text())["camera_roles"] == ROLES
    await coordinator.close(final=True)


async def test_a_session_opened_before_the_record_existed_is_reopened_as_it_is(tmp_path):
    root = tmp_path / "out"
    earlier = RecordingService(_configuration(root, None)())
    session = await earlier.open_session()
    await earlier.close()
    assert not (session.session_path / "camera_roles.json").exists()
    (tmp_path / "run-files").mkdir()
    record = SessionRoles(lambda: ROLES, StreamsState(), tmp_path / "run-files")
    # Both configurations of a backend that knows the record reopen it: the file is asked of no session.
    for opens_sessions in (False, True):
        later = RecordingService(_configuration(root, record, opens_sessions=opens_sessions)())
        reopened = await later.open_session(session.session_id)
        assert reopened.session_path == session.session_path
        await later.close()
    assert not (session.session_path / "camera_roles.json").exists()


async def test_a_take_interrupted_before_the_record_existed_is_recovered_and_kept_by_a_backend_that_knows_it(
    tmp_path, monkeypatch
):
    root = tmp_path / "out"

    def backend(record: SessionRoles | None) -> RecordingSessionCoordinator:
        return RecordingSessionCoordinator(
            _configuration(root, record),
            scan_config_factory=_configuration(root, record, opens_sessions=False),
            queue_capacity=8192,
            readiness_check=qc_takes.ALWAYS_READY,
            watch_seconds=0.0,
        )

    # A backend from before the record: the same configuration with the roles record left out. Its good take
    # is stopped between its checks and its rename, which leaves it to be recovered.
    earlier = _context(backend(None))
    with monkeypatch.context() as patched:
        patched.setattr(
            native_module, "write_episode_attributes", lambda *_: (_ for _ in ()).throw(OSError("io error"))
        )
        (left,) = (await _take(earlier))["pending_takes"]
    assert (left["phase"], left["recoverable"]) == ("CHECKED", True)
    episode = left["episode_id"]
    await earlier.coordinator.close(final=True)
    (session,) = [path for path in root.iterdir() if path.name.startswith("session_")]
    assert not (session / "camera_roles.json").exists()
    before = {path.name for path in session.iterdir()}

    (tmp_path / "run-files").mkdir()
    later = _context(backend(SessionRoles(lambda: ROLES, StreamsState(), tmp_path / "run-files")))
    await later.coordinator.refresh_pending()
    (row,) = later.snapshot()["pending_takes"]
    # Naming the record made the session no other configuration: its take is this backend's to finish.
    assert (row["episode_id"], row["recoverable"]) == (episode, True)
    reply = await _send(later, "recover_pending", episode_id=episode)
    assert reply["outcome"] == "ok", reply["reason"]
    assert reply["snapshot"]["last_result"]["disposition"] == "KEPT" and later.snapshot()["pending_takes"] == []
    # Nothing was written into the old session for it: it still has no record of the roles.
    assert not (session / "camera_roles.json").exists()
    assert {path.name for path in session.iterdir()} - before <= {episode.split("/")[-1]}
    # A session this backend opens carries the record, as before.
    await later.coordinator.new_batch()
    kept = await qc_takes.record(later.coordinator)
    assert kept.disposition is Disposition.KEPT and kept.final_path.parent != session
    assert json.loads((kept.final_path.parent / "camera_roles.json").read_text())["camera_roles"] == ROLES
    await later.coordinator.close(final=True)


# --- reading a session's record back ---------------------------------------------------------------------------


def _session_take(tmp_path: Path, record: object = None) -> Path:
    """An episode in a session the recorder wrote, with what the session states of its camera roles."""
    session = tmp_path / "session_a"
    (session / "episode_0").mkdir(parents=True)
    (session / "config.yaml").write_text("sources: []\n")
    if record is not None:
        text = record if isinstance(record, str) else json.dumps(record)
        (session / SESSION_ROLES_NAME).write_text(text)
    return session / "episode_0"


def test_a_takes_roles_are_read_from_the_record_its_own_session_carries(tmp_path):
    written = roles_record(ROLES, _run({"cam_a": "ego", "cam_b": "wrist_right"}))
    episode = _session_take(tmp_path, written)
    # Role to camera, for the roles that had one: as saved when the session opened, whatever the run was
    # started as and whatever the station says today.
    assert recorded_roles(episode) == {"ego": "cam_a", "wrist_left": "cam_b"}
    assert SESSION_ROLES_NAME == "camera_roles.json"


def test_a_role_the_saved_roles_leave_empty_is_the_streams_that_the_run_was_started_as_it(tmp_path):
    nothing_saved = {"ego": None, "wrist_left": None, "wrist_right": None}
    # A profile's only stream is started as the head camera while no role is saved for it.
    one_stream = roles_record(nothing_saved, _run({"cam_a": "ego"}))
    assert one_stream["camera_roles"] == nothing_saved and one_stream["started_as"] == {"cam_a": "ego"}
    assert recorded_roles(_session_take(tmp_path / "one", one_stream)) == {"ego": "cam_a"}
    # A saved role stands before what the run was started as, for the role and for the camera.
    saved = {"version": 1, "camera_roles": {"ego": "cam_a"}, "started_as": {"cam_b": "ego", "cam_a": "wrist_left"}}
    assert recorded_roles(_session_take(tmp_path / "saved", saved)) == {"ego": "cam_a"}
    # A stream started with no role, a role that is none, and an entry of another shape tell nothing.
    odd = {
        "version": 1,
        "camera_roles": nothing_saved,
        "started_as": {"cam_a": None, "cam_b": "other", "cam_c": 5},
    }
    assert recorded_roles(_session_take(tmp_path / "odd", odd)) == {}
    assert recorded_roles(_session_take(tmp_path / "list", {**odd, "started_as": ["cam_a"]})) == {}


def test_a_record_that_is_missing_unreadable_newer_or_no_record_tells_nothing(tmp_path):
    cases = {
        "none": None,
        "damaged": "{",
        "a list": [1],
        "newer": {"version": 2, "camera_roles": ROLES},
        "no version": {"camera_roles": ROLES},
        "a bool for a version": {"version": True, "camera_roles": ROLES},
        "roles that are no object": {"version": 1, "camera_roles": ["cam_a"]},
        "cameras that are no names": {"version": 1, "camera_roles": {"ego": 5, "other": "cam_x"}},
    }
    for place, record in cases.items():
        assert recorded_roles(_session_take(tmp_path / place.replace(" ", "_"), record)) == {}, place
    # An older layout than this software writes is read: its keys mean what they mean here.
    assert recorded_roles(_session_take(tmp_path / "older", {"version": 0, "camera_roles": ROLES})) == {
        "ego": "cam_a",
        "wrist_left": "cam_b",
    }


def test_a_record_that_is_a_link_is_not_followed(tmp_path):
    episode = _session_take(tmp_path)
    elsewhere = tmp_path / "placed_by_hand.json"
    elsewhere.write_text(json.dumps({"version": 1, "camera_roles": ROLES}))
    (episode.parent / SESSION_ROLES_NAME).symlink_to(elsewhere)
    assert recorded_roles(episode) == {}


def test_an_episode_linked_into_its_session_is_read_from_the_session_that_holds_the_link(tmp_path):
    session = tmp_path / "session_a"
    session.mkdir()
    (session / "config.yaml").write_text("sources: []\n")
    (session / SESSION_ROLES_NAME).write_text(json.dumps({"version": 1, "camera_roles": ROLES}))
    stored = tmp_path / "storage" / "episode_0"
    stored.mkdir(parents=True)
    (session / "episode_0").symlink_to(stored)
    assert recorded_roles(session / "episode_0") == {"ego": "cam_a", "wrist_left": "cam_b"}
    # Named by where the link leads, the take has left its session's record behind.
    assert recorded_roles(stored) == {}
