# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Every way the camera roles in effect can change goes through one authority: the lens files follow their
camera, a change they cannot follow is refused with nothing saved, and what a half-done move holds."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from egocap.calibration import station_store
from egocap.calibration.files import HEAD_EXTRINSICS, ROLE_INTRINSICS
from egocap.calibration.rectification_files import CameraStream, StreamsState
from egocap_web import calibration_moves as cm
from egocap_web import camera_assignment, station_routes
from egocap_web import station_service as station_service_module
from egocap_web.camera_assignment import ROLES_CHANGED
from egocap_web.operator_settings import OperatorSettingsError, OperatorSettingsStore
from egocap_web.operator_settings import router as operator_settings_router
from egocap_web.station_service import (
    STATION_CHANGING,
    TAKE_IN_PROGRESS,
    MoveHalfDone,
    StationService,
    journal_saver,
    session_adapter,
)
from egocap_web.stations import StationError, StationStore

TOKEN = "token-for-tests"
AUTH = {"X-Control-Token": TOKEN}
HEAD, LEFT, RIGHT = (ROLE_INTRINSICS[role] for role in ("ego", "wrist_left", "wrist_right"))
THREE = {"ego": "cam_a", "wrist_left": "cam_b", "wrist_right": "cam_c"}
SWAP = {"ego": "cam_a", "wrist_left": "cam_c", "wrist_right": "cam_b"}
ROTATION = {"ego": "cam_c", "wrist_left": "cam_a", "wrist_right": "cam_b"}
NONE = {"ego": None, "wrist_left": None, "wrist_right": None}
SWAPPED = [
    "left_wrist_camera_intrinsics.json (camera 'cam_b') moved to right_wrist_camera_intrinsics.json",
    "right_wrist_camera_intrinsics.json (camera 'cam_c') moved to left_wrist_camera_intrinsics.json",
]
UNCONFIRMED_LEFT = (
    "left_wrist_camera_intrinsics.json names no camera; confirm on Settings, Station that it is the lens of the "
    "camera in this role, or calibrate that camera's lens"
)


def _hashes(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _stream(name: str, role: str | None) -> CameraStream:
    return CameraStream(name, name, role, (1280, 960), 2, (640, 480), None)


def _run(roles: dict[str, str | None]) -> StreamsState:
    return StreamsState(cameras={camera: _stream(camera, role) for role, camera in roles.items()})


class Rig:
    """A station's files and the live session's answers, with the service and the routes over them."""

    def __init__(
        self, tmp_path: Path, *, stamped: dict | None = None, streams: StreamsState | None = None
    ) -> None:
        self.root = tmp_path
        self.calibration = tmp_path / "calibration"
        self.calibration.mkdir()
        for role, camera in (THREE if stamped is None else stamped).items():
            self.lens(ROLE_INTRINSICS[role], camera)
        self.lens(HEAD_EXTRINSICS, (THREE if stamped is None else stamped).get("ego"), pose_source="openxr")
        # Recordings beside it, with files named like the station's: nothing may ever touch them.
        session = tmp_path / "recordings" / "session_20260304-120000_abc123"
        session.mkdir(parents=True)
        for name in (*ROLE_INTRINSICS.values(), HEAD_EXTRINSICS, "camera_roles.json"):
            (session / name).write_text(json.dumps({"recorded": name}))
        self.outside = _hashes(tmp_path / "recordings")
        self.stations = StationStore(tmp_path / "state" / "stations.json")
        self.settings = OperatorSettingsStore(tmp_path / "state" / "operator_settings.json")
        self.streams = streams
        self.offered: frozenset[str] | None = frozenset(THREE.values())
        self.blocked: str | None = None
        self.rotation_refusal: str | None = None
        self.rotations = 0

    def lens(self, name: str, camera: str | None, **more) -> None:
        record = {"made_as": name, **more, **({} if camera is None else {"camera": camera})}
        (self.calibration / name).write_text(json.dumps(record))

    def stamp(self, name: str) -> str | None:
        return json.loads((self.calibration / name).read_text()).get("camera")

    def stamps(self) -> dict[str, str | None]:
        return {
            role: self.stamp(name) for role, name in ROLE_INTRINSICS.items() if (self.calibration / name).exists()
        }

    async def _rotate(self) -> None:
        if self.rotation_refusal is not None:
            raise StationError(self.rotation_refusal)
        self.rotations += 1

    def service(self, finished: tuple[str, ...] = ()) -> StationService:
        return StationService(
            self.stations,
            session_adapter(
                offered_cameras=lambda: self.offered,
                change_blocked=lambda: self.blocked,
                show_label=lambda label: None,
                rotate_batch=self._rotate,
                renamed=lambda previous, name: None,
            ),
            "Deployment",
            streams=self.streams,
            calibration_dir=lambda: self.calibration,
            camera_setup=self.settings.current,
            finished=finished,
        )

    def client(self, service: StationService | None = None) -> TestClient:
        small = FastAPI()
        small.include_router(station_routes.router)
        small.include_router(operator_settings_router)
        small.state.station_service = service or self.service()
        small.state.station_uptime = object()
        small.state.recording_context = SimpleNamespace(control_token=TOKEN)
        small.state.operator_settings_store = self.settings
        return TestClient(small)

    def saved_roles(self) -> dict[str, str | None]:
        selected = self.stations.load().selected
        return dict(selected.camera_roles if selected is not None else self.settings.load().camera_roles)


CHOOSE_WRISTS = (
    "left_wrist_camera_intrinsics.json and right_wrist_camera_intrinsics.json name no camera, so it cannot be "
    "told which camera each belongs to. Choose for each whether it moves with the camera that had its role or "
    "stays where it is; the change is saved once that is chosen"
)


def _answered_to_stay(send):
    """Make a change that asks about files that name no camera: sent with no answer it is refused, naming the
    files, with nothing changed; the answer to the same change sent with "stay" for each of them."""
    refused = send(None)
    assert refused.status_code == 400, refused.json()
    detail = refused.json()["detail"]
    assert "no camera, so it cannot be told which camera each belongs to. Choose for each" in detail
    return send({name: "stay" for name in re.findall(r"[a-z_]+\.json", detail)})


def _said(body: dict, unnamed: dict | None) -> dict:
    return body if unnamed is None else {**body, "unnamed": unnamed}


def _station_in_use(client: TestClient, roles: dict | None = None, name: str = "Bench A") -> str:
    added = client.post("/api/stations", json={"name": name, "camera_roles": roles or THREE}, headers=AUTH)
    station_id = added.json()["stations"][-1]["id"]
    assert client.post("/api/stations/select", json={"id": station_id}, headers=AUTH).status_code == 200
    return station_id


# --- the station in use ----------------------------------------------------------------------------------------


def test_exchanging_the_wrists_of_the_station_in_use_moves_each_lens_with_its_camera_and_says_so(tmp_path):
    rig = Rig(tmp_path, streams=_run(THREE))
    client = rig.client()
    station_id = _station_in_use(client)
    # Putting a station in use whose cameras are the ones the files name moves nothing.
    assert rig.stamps() == THREE and rig.rotations == 1
    saved = client.put(f"/api/stations/{station_id}", json={"camera_roles": SWAP}, headers=AUTH)
    assert saved.status_code == 200
    assignment = saved.json()["assignment"]
    assert assignment["moved"] == SWAPPED
    # Each role's file is the lens of the camera now in it, so nothing is said of the files; the running stack
    # still goes by the roles it was started with, and a restart is all that is needed.
    assert rig.stamps() == SWAP and rig.saved_roles() == SWAP
    assert assignment["lens_notes"] == [] and assignment["unconfirmed"] == [] and assignment["half_done"] is None
    assert (assignment["restart_needed"], assignment["restart_note"]) == (True, ROLES_CHANGED)
    # The batch ended with the change: the next session copies the files as they now stand.
    assert rig.rotations == 2
    # A plain read says nothing was moved.
    assert client.get("/api/stations").json()["assignment"]["moved"] == []
    assert cm.move_in_progress(rig.calibration) is None and _hashes(tmp_path / "recordings") == rig.outside


def test_a_station_that_is_not_in_use_is_edited_without_any_file_moving(tmp_path):
    rig = Rig(tmp_path)
    client = rig.client()
    _station_in_use(client)
    other = client.post("/api/stations", json={"name": "Cart B", "camera_roles": NONE}, headers=AUTH).json()
    other_id = other["stations"][-1]["id"]
    before, rotations = _hashes(rig.calibration), rig.rotations
    edited = client.put(f"/api/stations/{other_id}", json={"camera_roles": SWAP}, headers=AUTH).json()
    assert (
        edited["assignment"]["moved"] == [] and _hashes(rig.calibration) == before and rig.rotations == rotations
    )
    # Neither do the port labels or the name of the station in use: the roles in effect are what they were.
    station_id = edited["selected"]
    client.put(f"/api/stations/{station_id}", json={"camera_labels": {"cam_a": "J1"}}, headers=AUTH)
    assert _hashes(rig.calibration) == before and rig.rotations == rotations


def test_putting_another_station_or_none_in_use_or_deleting_the_one_in_use_moves_the_files_to_the_roles_in_effect(
    tmp_path,
):
    rig = Rig(tmp_path)
    client = rig.client()
    bench = _station_in_use(client)
    cart = client.post("/api/stations", json={"name": "Cart B", "camera_roles": SWAP}, headers=AUTH).json()
    cart_id = cart["stations"][-1]["id"]
    assert rig.stamps() == THREE
    # The other station gives the wrists the other way round: one calibration directory, so the files follow.
    selected = client.post("/api/stations/select", json={"id": cart_id}, headers=AUTH).json()
    assert selected["assignment"]["moved"] == SWAPPED and rig.stamps() == SWAP
    # No station in use: the camera setup's roles are in effect, and it assigns none. A file whose camera
    # fills no role stays under a role that is empty.
    none = client.post("/api/stations/select", json={"id": None}, headers=AUTH).json()
    assert none["assignment"]["moved"] == [] and rig.stamps() == SWAP
    # Back to the first station: the wrists again.
    back = client.post("/api/stations/select", json={"id": bench}, headers=AUTH).json()
    assert len(back["assignment"]["moved"]) == 2 and rig.stamps() == THREE
    # The camera setup now names one camera, the other way than the station; deleting the station in use puts
    # the camera setup's roles in effect.
    rig.settings.update({"camera_roles": {"ego": "cam_b"}}, None, None)
    client = rig.client()
    removed = client.delete(f"/api/stations/{bench}", headers=AUTH)
    assert removed.status_code == 200
    assert removed.json()["assignment"]["moved"] == [
        "head_camera_intrinsics.json (camera 'cam_a') was set aside in the calibration history: 'cam_a' fills "
        "no role",
        "left_wrist_camera_intrinsics.json (camera 'cam_b') moved to head_camera_intrinsics.json",
        "head_camera_extrinsics.json stayed: it is where camera 'cam_a' sits on the headset. Run the headset "
        "calibration again for 'cam_b' before recording",
    ]
    assert rig.stamps() == {"ego": "cam_b", "wrist_right": "cam_c"}
    assert _hashes(tmp_path / "recordings") == rig.outside


def test_a_change_the_files_cannot_follow_is_refused_with_nothing_saved_moved_or_rotated(tmp_path):
    # The right wrist has no camera, and a file that names none lies under its name: nobody's to confirm.
    two = {"ego": "cam_a", "wrist_left": "cam_b", "wrist_right": None}
    rig = Rig(tmp_path, stamped=two)
    client = rig.client()
    station_id = _station_in_use(client, two)
    before, registry, rotations = _hashes(rig.calibration), rig.stations.path.read_bytes(), rig.rotations
    change = {"camera_roles": {"wrist_left": None, "wrist_right": "cam_b"}}
    refused = client.put(f"/api/stations/{station_id}", json=change, headers=AUTH)
    refusal = (
        "right_wrist_camera_intrinsics.json names no camera and no camera fills its role, so it cannot make way "
        "for the lens of 'cam_b'; first give the right wrist role to the camera that file was made with and "
        "save, then make this change"
    )
    assert (refused.status_code, refused.json()) == (400, {"detail": refusal})
    # The forecast says the same, and neither wrote anything.
    asked = client.post("/api/camera-roles/preview", json={"station": station_id, **change}, headers=AUTH)
    assert asked.json() == {"will": [], "refusal": refusal, "asks": []}
    assert _hashes(rig.calibration) == before and rig.stations.path.read_bytes() == registry
    assert rig.rotations == rotations and client.get("/api/stations").json()["stations"][0]["camera_roles"] == two


def test_files_that_name_no_camera_are_recorded_only_by_a_save_that_answers_that_they_follow(tmp_path):
    rig = Rig(tmp_path, streams=_run(THREE))
    rig.lens(LEFT, None)
    rig.lens(RIGHT, None)
    rig.lens(HEAD_EXTRINSICS, None, pose_source="openxr")
    client = rig.client()
    station_id = _station_in_use(client)
    # Put in use with the cameras it was started with: no role changes hands, and the files only warn.
    listing = client.get("/api/stations").json()["assignment"]
    assert [lens["file"] for lens in listing["unconfirmed"]] == [HEAD_EXTRINSICS, LEFT, RIGHT]
    assert client.app.state.station_service.block_reason() is None
    before, registry = _hashes(rig.calibration), rig.stations.path.read_bytes()
    change = {"camera_roles": {"ego": "cam_b", "wrist_left": "cam_a", "wrist_right": "cam_c"}}
    # Unanswered, each file stays: the head lens names cam_a and cannot move over the left wrist's file, so
    # the change is refused, by the dry run and by the save alike, and the dry run still states its questions.
    stays = (
        "left_wrist_camera_intrinsics.json names no camera and stays where it is, so the lens of 'cam_a' cannot "
        "move to its name; either answer that left_wrist_camera_intrinsics.json was made with 'cam_b' and let it "
        "follow that camera, or confirm on Settings, Station whose lens it is, and then make this change"
    )
    unanswered = client.post("/api/camera-roles/preview", json={"station": station_id, **change}, headers=AUTH)
    assert (unanswered.json()["will"], unanswered.json()["refusal"]) == ([], stays)
    assert [(ask["file"], ask["camera"], ask["kind"], ask["answer"]) for ask in unanswered.json()["asks"]] == [
        (LEFT, "cam_b", "lens", "stay"),
        (HEAD_EXTRINSICS, "cam_a", "head_position", "stay"),
    ]
    refused = client.put(f"/api/stations/{station_id}", json=change, headers=AUTH)
    assert (refused.status_code, refused.json()) == (400, {"detail": stays})
    assert _hashes(rig.calibration) == before and rig.stations.path.read_bytes() == registry
    # Answered that both were made with the cameras that had the roles: recorded, and then as any stamped file.
    change["unnamed"] = {LEFT: "follow", HEAD_EXTRINSICS: "follow"}
    asked = client.post("/api/camera-roles/preview", json={"station": station_id, **change}, headers=AUTH)
    will = asked.json()["will"]
    assert [ask["answer"] for ask in asked.json()["asks"]] == ["follow", "follow"]
    assert asked.json()["refusal"] is None and will == [
        "left_wrist_camera_intrinsics.json names no camera: it is recorded as the lens of 'cam_b', which fills "
        "the left wrist role now",
        "head_camera_extrinsics.json names no camera: it is recorded as the head position of 'cam_a', which "
        "fills the head role now",
        "head_camera_intrinsics.json (camera 'cam_a') moves to left_wrist_camera_intrinsics.json",
        "left_wrist_camera_intrinsics.json (camera 'cam_b') moves to head_camera_intrinsics.json",
        "head_camera_extrinsics.json stays: it is where camera 'cam_a' sits on the headset. Run the headset "
        "calibration again for 'cam_b' before recording",
    ]
    # The forecast read only.
    assert _hashes(rig.calibration) == before
    saved = client.put(f"/api/stations/{station_id}", json=change, headers=AUTH)
    assignment = saved.json()["assignment"]
    assert saved.status_code == 200 and assignment["moved"] == [
        "left_wrist_camera_intrinsics.json named no camera: it was recorded as the lens of 'cam_b', which filled "
        "the left wrist role until this change",
        "head_camera_extrinsics.json named no camera: it was recorded as the head position of 'cam_a', which "
        "filled the head role until this change",
        "head_camera_intrinsics.json (camera 'cam_a') moved to left_wrist_camera_intrinsics.json",
        "left_wrist_camera_intrinsics.json (camera 'cam_b') moved to head_camera_intrinsics.json",
        "head_camera_extrinsics.json stayed: it is where camera 'cam_a' sits on the headset. Run the headset "
        "calibration again for 'cam_b' before recording",
    ]
    # Each lens is under its camera's role; the right wrist kept its camera, and its file still only warns;
    # the head camera's position names the camera it was made with, which is what holds a take from here on.
    # The answers were the change's and are no field of the station.
    assert "unnamed" not in json.loads(rig.stations.path.read_text())["stations"][0]
    assert rig.stamps() == {"ego": "cam_b", "wrist_left": "cam_a", "wrist_right": None}
    assert rig.stamp(HEAD_EXTRINSICS) == "cam_a"
    assert [lens["file"] for lens in assignment["unconfirmed"]] == [RIGHT]
    assert assignment["lens_notes"][0] == (
        "head_camera_extrinsics.json stays: it is where camera 'cam_a' sits on the headset. Run the headset "
        "calibration again for 'cam_b' before recording; takes are held until then"
    )
    assert _hashes(tmp_path / "recordings") == rig.outside


def test_a_directory_that_cannot_be_synced_refuses_the_save_in_a_sentence_and_changes_nothing(
    tmp_path, monkeypatch
):
    rig = Rig(tmp_path)
    client = rig.client()
    station_id = _station_in_use(client)
    before, registry = _hashes(rig.calibration), rig.stations.path.read_bytes()
    monkeypatch.setattr(cm, "fsync_dir", lambda path: (_ for _ in ()).throw(OSError(30, "Read-only file system")))
    refused = client.put(f"/api/stations/{station_id}", json={"camera_roles": SWAP}, headers=AUTH)
    # A refusal of the change, with what was the matter: not a failure to save the registry.
    assert (refused.status_code, refused.json()) == (
        400,
        {"detail": "the lens files could not be moved (Read-only file system); nothing was changed"},
    )
    assert _hashes(rig.calibration) == before and rig.stations.path.read_bytes() == registry
    assert client.app.state.station_service.block_reason() is None


def test_an_archive_that_cannot_be_written_refuses_the_save_and_leaves_the_roles_unsaved(tmp_path):
    rig = Rig(tmp_path)
    client = rig.client()
    station_id = _station_in_use(client)
    (rig.calibration / "history").write_text("in the way")
    before, registry = _hashes(rig.calibration), rig.stations.path.read_bytes()
    refused = client.put(f"/api/stations/{station_id}", json={"camera_roles": SWAP}, headers=AUTH)
    assert refused.status_code == 400
    assert refused.json()["detail"].startswith("left_wrist_camera_intrinsics.json could not be archived (")
    assert refused.json()["detail"].endswith("); nothing was changed")
    assert _hashes(rig.calibration) == before and rig.stations.path.read_bytes() == registry
    assert client.get("/api/stations").json()["assignment"]["half_done"] is None


def test_a_refused_rotation_refuses_a_change_of_roles_before_any_file_is_touched(tmp_path):
    rig = Rig(tmp_path)
    client = rig.client()
    station_id = _station_in_use(client)
    rig.rotation_refusal = "recover or discard the interrupted take first"
    before = _hashes(rig.calibration)
    refused = client.put(f"/api/stations/{station_id}", json={"camera_roles": SWAP}, headers=AUTH)
    assert (refused.status_code, refused.json()["detail"]) == (
        400,
        "recover or discard the interrupted take first",
    )
    assert _hashes(rig.calibration) == before and rig.saved_roles() == THREE


# --- the camera setup, with no station in use ------------------------------------------------------------------


def test_the_camera_setup_states_port_labels_by_the_stations_rules_and_stores_them_only_when_there_are_any(
    tmp_path,
):
    rig = Rig(tmp_path)
    client = rig.client()
    assert client.get("/api/operator-settings").json()["camera_labels"] == {}
    saved = client.put(
        "/api/operator-settings", json={"camera_labels": {"cam_a": "  J1 ", "cam_b": "J2"}}, headers=AUTH
    )
    assert saved.status_code == 200 and saved.json()["camera_labels"] == {"cam_a": "J1", "cam_b": "J2"}
    assert saved.json()["moved"] == []
    # A change names only some cameras; null removes one; nothing else of the settings is touched.
    partly = client.put(
        "/api/operator-settings", json={"camera_labels": {"cam_b": None, "cam_c": "J3"}}, headers=AUTH
    )
    assert partly.json()["camera_labels"] == {"cam_a": "J1", "cam_c": "J3"}
    assert client.get("/api/operator-settings").json()["camera_labels"] == {"cam_a": "J1", "cam_c": "J3"}
    assert json.loads(rig.settings.path.read_text())["camera_labels"] == {"cam_a": "J1", "cam_c": "J3"}
    for labels, refusal in (
        (["J1"], "camera_labels must be an object of camera name to label or null"),
        ({"cam_a": "J" * 25}, "a camera label is limited to 24 characters"),
        ({"cam_a": "J\x071"}, "a camera label cannot contain control characters"),
        ({f"cam_{n}": "J" for n in range(17)}, "a station holds at most 16 camera labels"),
    ):
        refused = client.put("/api/operator-settings", json={"camera_labels": labels}, headers=AUTH)
        assert (refused.status_code, refused.json()) == (400, {"detail": refusal})
    client.put("/api/operator-settings", json={"camera_labels": {"cam_a": None, "cam_c": ""}}, headers=AUTH)
    assert "camera_labels" not in json.loads(rig.settings.path.read_text())
    # Labels are no change of the roles: they are saved during a take, and end no batch.
    rig.blocked = TAKE_IN_PROGRESS
    during = client.put("/api/operator-settings", json={"camera_labels": {"cam_a": "J1"}}, headers=AUTH)
    assert during.status_code == 200 and rig.rotations == 0


def test_saving_the_camera_setups_roles_moves_the_lens_files_and_the_reply_says_what_moved(tmp_path):
    rig = Rig(tmp_path, streams=_run(THREE))
    rig.settings.update({"camera_roles": THREE, "camera_labels": {"cam_b": "J2"}}, None, None)
    client = rig.client()
    assert client.get("/api/stations").json()["assignment"]["restart_needed"] is False
    saved = client.put("/api/operator-settings", json={"camera_roles": SWAP}, headers=AUTH)
    assert saved.status_code == 200 and saved.json()["camera_roles"] == SWAP
    assert saved.json()["moved"] == [
        "left_wrist_camera_intrinsics.json (camera 'cam_b', port label 'J2') moved to "
        "right_wrist_camera_intrinsics.json",
        SWAPPED[1],
    ]
    assert rig.stamps() == SWAP and rig.settings.load().camera_roles == SWAP and rig.rotations == 1
    # The roles changed under the running stack: said on the Station tab and held, with no station at all.
    listing = client.get("/api/stations").json()
    assert (listing["assignment"]["restart_needed"], listing["assignment"]["restart_note"]) == (
        True,
        ROLES_CHANGED,
    )
    assert client.app.state.station_service.block_reason() == ROLES_CHANGED
    # A save that names the roles it already has moves and rotates nothing.
    again = client.put(
        "/api/operator-settings", json={"camera_roles": SWAP, "camera_type": "sensing_gmsl"}, headers=AUTH
    )
    assert again.json()["moved"] == [] and again.json()["camera_type"] == "sensing_gmsl" and rig.rotations == 1
    assert _hashes(tmp_path / "recordings") == rig.outside


def test_a_camera_setup_the_files_cannot_follow_or_that_is_no_setup_is_refused_with_nothing_saved(tmp_path):
    rig = Rig(tmp_path, stamped={"ego": "cam_a", "wrist_left": "cam_b", "wrist_right": None})
    rig.settings.update({"camera_roles": {"ego": "cam_a", "wrist_left": "cam_b"}}, None, None)
    client = rig.client()
    before, settings = _hashes(rig.calibration), rig.settings.path.read_bytes()
    refused = client.put(
        "/api/operator-settings",
        json={"camera_roles": {"wrist_left": None, "wrist_right": "cam_b"}, "camera_type": "sensing_gmsl"},
        headers=AUTH,
    )
    assert refused.status_code == 400 and refused.json()["detail"].startswith(
        "right_wrist_camera_intrinsics.json names no camera and no camera fills its role, so it cannot make way"
    )
    assert _hashes(rig.calibration) == before and rig.settings.path.read_bytes() == settings and rig.rotations == 0
    for roles, refusal in (
        ("cam_a", "camera_roles must be an object of role to camera name or null"),
        ({"ego": "cam_b"}, "camera 'cam_b' cannot fill both ego and wrist_left"),
    ):
        answer = client.put("/api/operator-settings", json={"camera_roles": roles}, headers=AUTH)
        assert (answer.status_code, answer.json()) == (400, {"detail": refusal})
    # A task that is not in the catalog is the settings' own refusal, made before any file moves.
    bad_task = client.put(
        "/api/operator-settings",
        json={"camera_roles": {"wrist_left": "cam_c"}, "preselected_task": "x"},
        headers=AUTH,
    )
    assert bad_task.status_code == 400 and _hashes(rig.calibration) == before
    assert rig.settings.path.read_bytes() == settings


def test_with_a_station_in_use_the_camera_setup_is_the_stations_and_is_not_saved_here(tmp_path):
    rig = Rig(tmp_path)
    client = rig.client()
    station_id = _station_in_use(client)
    client.put(f"/api/stations/{station_id}", json={"camera_labels": {"cam_a": "J1"}}, headers=AUTH)
    assert client.get("/api/operator-settings").json()["camera_labels"] == {"cam_a": "J1"}
    for field in ({"camera_roles": SWAP}, {"camera_labels": {"cam_a": "J9"}}, {"camera_type": "sensing_gmsl"}):
        refused = client.put("/api/operator-settings", json=field, headers=AUTH)
        assert (refused.status_code, refused.json()) == (
            400,
            {"detail": "the station in use holds the camera setup; change it on the station"},
        )
    assert rig.stamps() == THREE


async def test_the_service_itself_refuses_a_camera_setup_while_a_station_is_in_use(tmp_path):
    rig = Rig(tmp_path)
    service = rig.service()
    await service.select((await service.add({"name": "Bench A", "camera_roles": THREE})).station_id)
    with pytest.raises(StationError, match="the station in use holds the camera setup"):
        await service.save_camera_setup(rig.settings, {"camera_roles": SWAP}, None, None)


# --- the restart note and the hold with no station in use ------------------------------------------------------


async def test_with_no_station_the_camera_setups_roles_are_what_a_running_stack_is_compared_with(tmp_path):
    rig = Rig(tmp_path, streams=_run(SWAP))
    rig.settings.update({"camera_roles": THREE}, None, None)
    service = rig.service()
    # Started with the wrists the other way than the camera setup says: held from the first moment, also by a
    # backend started again on the same run.
    assert service.block_reason() == ROLES_CHANGED and service.roles_in_effect() == THREE
    described = await service.described(private=False)
    assert described["assignment"]["restart_note"] == ROLES_CHANGED and described["stations"] == []
    # Saved as the stack was started: nothing waits.
    await service.save_camera_setup(rig.settings, {"camera_roles": SWAP}, None, None)
    assert service.block_reason() is None and rig.service().block_reason() is None
    # A registry that holds stations, none in use, still asks for one first.
    await service.add({"name": "Bench A"})
    assert service.block_reason() == "select a station before recording"


async def test_a_camera_setup_that_assigns_nothing_is_the_configuration_free_default_and_holds_nothing(tmp_path):
    # A run that bridges one camera as the head, and one that bridges several and gave a role to one of them.
    for place, streams in (("one", _run({"ego": "cam_a"})), ("several", _run({"ego": "cam_a"}))):
        (tmp_path / place).mkdir()
        rig = Rig(tmp_path / place, streams=streams)
        if place == "several":
            rig.streams.cameras["cam_b"] = _stream("cam_b", None)
        service = rig.service()
        assert service.roles_in_effect() == NONE and service.block_reason() is None
        assert (await service.described(private=False))["assignment"]["restart_needed"] is False
        # Unreadable settings assign nothing either.
        rig.settings.path.parent.mkdir(parents=True, exist_ok=True)
        rig.settings.path.write_text("{")
        assert rig.service().block_reason() is None


async def test_a_camera_setup_cleared_under_a_run_started_with_roles_for_several_streams_holds_takes(tmp_path):
    rig = Rig(tmp_path, streams=_run(THREE))
    rig.settings.update({"camera_roles": THREE}, None, None)
    service = rig.service()
    assert service.block_reason() is None
    # The wrists are exchanged, which holds takes until the stack is started again; clearing every role then
    # does not lift that: the bridge still runs the roles it was started with.
    await service.save_camera_setup(rig.settings, {"camera_roles": SWAP}, None, None)
    assert service.block_reason() == ROLES_CHANGED
    await service.save_camera_setup(rig.settings, {"camera_roles": NONE}, None, None)
    assert service.roles_in_effect() == NONE and service.block_reason() == ROLES_CHANGED
    described = await service.described(private=False)
    assert (described["assignment"]["restart_needed"], described["assignment"]["restart_note"]) == (
        True,
        ROLES_CHANGED,
    )
    # A backend started again on the same run says the same, and a new start of the stack clears it.
    assert rig.service().block_reason() == ROLES_CHANGED
    rig.streams = _run({"ego": "cam_a"})
    assert rig.service().block_reason() is None


def test_the_lens_notes_and_the_files_to_confirm_are_the_camera_setups_with_no_station_in_use(tmp_path):
    rig = Rig(tmp_path, stamped={"ego": "cam_a", "wrist_left": None, "wrist_right": "cam_c"})
    rig.settings.update(
        {"camera_roles": {"ego": "cam_x", "wrist_left": "cam_b", "wrist_right": "cam_c"}}, None, None
    )
    assignment = rig.client().get("/api/stations").json()["assignment"]
    assert assignment["lens_notes"] == [
        "head_camera_intrinsics.json was solved for camera 'cam_a', and 'cam_x' fills the role now; calibrate "
        "this camera to replace it",
        "head_camera_extrinsics.json stays: it is where camera 'cam_a' sits on the headset. Run the headset "
        "calibration again for 'cam_x' before recording; takes are held until then",
        UNCONFIRMED_LEFT,
    ]
    assert [lens["file"] for lens in assignment["unconfirmed"]] == [LEFT]


# --- during a take ---------------------------------------------------------------------------------------------


def test_every_way_of_changing_the_roles_in_effect_is_refused_during_a_take_and_changes_nothing(tmp_path):
    rig = Rig(tmp_path, stamped={"ego": "cam_a", "wrist_left": None, "wrist_right": "cam_c"})
    client = rig.client()
    station_id = _station_in_use(client)
    cart = client.post("/api/stations", json={"name": "Cart B", "camera_roles": SWAP}, headers=AUTH).json()
    before, registry = _hashes(rig.calibration), rig.stations.path.read_bytes()
    rig.blocked = TAKE_IN_PROGRESS
    refusals = [
        client.put(f"/api/stations/{station_id}", json={"camera_roles": SWAP}, headers=AUTH),
        client.post("/api/stations/select", json={"id": cart["stations"][-1]["id"]}, headers=AUTH),
        client.post("/api/stations/select", json={"id": None}, headers=AUTH),
        client.delete(f"/api/stations/{station_id}", headers=AUTH),
        client.post("/api/camera-roles/confirm-lens", json={"files": [LEFT]}, headers=AUTH),
    ]
    for refused in refusals:
        assert (refused.status_code, refused.json()) == (400, {"detail": TAKE_IN_PROGRESS})
    # The question of what a save would do is answered with the same sentence.
    asked = client.post(
        "/api/camera-roles/preview", json={"station": station_id, "camera_roles": SWAP}, headers=AUTH
    )
    assert asked.json() == {"will": [], "refusal": TAKE_IN_PROGRESS, "asks": []}
    assert _hashes(rig.calibration) == before and rig.stations.path.read_bytes() == registry


def test_the_camera_setups_roles_are_not_saved_during_a_take_either(tmp_path):
    rig = Rig(tmp_path)
    rig.settings.update({"camera_roles": THREE}, None, None)
    client = rig.client()
    before, settings = _hashes(rig.calibration), rig.settings.path.read_bytes()
    rig.blocked = TAKE_IN_PROGRESS
    refused = client.put(
        "/api/operator-settings", json={"camera_roles": SWAP, "require_calibration": True}, headers=AUTH
    )
    assert (refused.status_code, refused.json()) == (400, {"detail": TAKE_IN_PROGRESS})
    assert _hashes(rig.calibration) == before and rig.settings.path.read_bytes() == settings
    asked = client.post("/api/camera-roles/preview", json={"station": None, "camera_roles": SWAP}, headers=AUTH)
    assert asked.json() == {"will": [], "refusal": TAKE_IN_PROGRESS, "asks": []}
    # Every other setting is still saved during a take, as before.
    other = client.put("/api/operator-settings", json={"require_calibration": True}, headers=AUTH)
    assert other.status_code == 200 and other.json()["require_calibration"] is True


# --- two at once -----------------------------------------------------------------------------------------------


async def test_two_saves_at_once_are_made_one_after_the_other_and_end_in_one_whole_state(tmp_path, monkeypatch):
    rig = Rig(tmp_path)
    service = rig.service()
    station = await service.add({"name": "Bench A", "camera_roles": THREE})
    await service.select(station.station_id)
    real, running, most = station_service_module.apply_moves, [0], [0]
    held: list[str | None] = []

    def watched(*args, **kwargs):
        running[0] += 1
        most[0] = max(most[0], running[0])
        # A take asked for while a change is under way is held for that moment.
        held.append(service.block_reason())
        time.sleep(0.05)
        try:
            return real(*args, **kwargs)
        finally:
            running[0] -= 1

    monkeypatch.setattr(station_service_module, "apply_moves", watched)
    first, second = await asyncio.gather(
        service.update(station.station_id, {"camera_roles": SWAP}),
        service.update(station.station_id, {"camera_roles": ROTATION}),
    )
    assert most[0] == 1 and held == [STATION_CHANGING, STATION_CHANGING]
    assert list(first) == SWAPPED and len(second) == 3
    # The second was planned on what the first left: every file is under the role of its camera.
    assert rig.saved_roles() == ROTATION and rig.stamps() == ROTATION
    assert service.block_reason() is None and cm.move_in_progress(rig.calibration) is None


# --- a move that stopped half-way ------------------------------------------------------------------------------


def _fail(monkeypatch, name: str, only: str | None = None) -> None:
    real = getattr(cm, name)

    def failing(path, *more):
        if only is None or Path(path).name == only:
            raise OSError(5, "Input/output error")
        return real(path, *more)

    monkeypatch.setattr(cm, name, failing)


def test_a_move_that_stops_after_its_journal_holds_every_take_and_every_change_until_a_start_finishes_it(
    tmp_path, monkeypatch
):
    rig = Rig(tmp_path)
    service = rig.service()
    client = rig.client(service)
    station_id = _station_in_use(client)
    _fail(monkeypatch, "_rename")
    stopped = client.put(f"/api/stations/{station_id}", json={"camera_roles": SWAP}, headers=AUTH)
    assert (stopped.status_code, stopped.json()) == (503, {"detail": cm.HALF_DONE, "half_done": True})
    monkeypatch.undo()
    # The roles were not saved, no take is recorded, and the listing says why.
    assert rig.saved_roles() == THREE and service.block_reason() == cm.HALF_DONE
    listing = client.get("/api/stations").json()
    assert listing["assignment"]["half_done"] == cm.HALF_DONE and listing["stations"][0]["camera_roles"] == THREE
    # Nothing else that changes the roles, and no confirmation, is begun on half-moved files.
    again = client.put(f"/api/stations/{station_id}", json={"camera_roles": ROTATION}, headers=AUTH)
    assert (again.status_code, again.json()) == (400, {"detail": cm.HALF_DONE})
    confirm = client.post(
        "/api/camera-roles/confirm-lens", json={"files": [{"file": LEFT, "camera": "cam_b"}]}, headers=AUTH
    )
    assert (confirm.status_code, confirm.json()) == (400, {"detail": cm.HALF_DONE})
    asked = client.post(
        "/api/camera-roles/preview", json={"station": station_id, "camera_roles": SWAP}, headers=AUTH
    )
    assert asked.json() == {"will": [], "refusal": cm.HALF_DONE, "asks": []}
    # A change that leaves the roles in effect alone is still saved.
    assert (
        client.put(
            f"/api/stations/{station_id}", json={"camera_labels": {"cam_a": "J1"}}, headers=AUTH
        ).status_code
        == 200
    )
    # A backend built on the journal, without its start having finished the move, holds as well.
    assert rig.service().block_reason() == cm.HALF_DONE
    # The next start finishes it, saves the roles, and the first listing asked for with the control token says
    # what it did; a page without the token is not told, and does not use the telling up.
    finished = cm.recover(rig.calibration, journal_saver(rig.stations, rig.settings))
    assert list(finished) == SWAPPED and rig.saved_roles() == SWAP and rig.stamps() == SWAP
    restarted = rig.client(rig.service(finished))
    assert restarted.get("/api/stations").json()["assignment"]["moved"] == []
    assert restarted.get("/api/stations", headers={"X-Control-Token": "wrong"}).json()["assignment"]["moved"] == []
    first = restarted.get("/api/stations", headers=AUTH).json()
    assert first["assignment"]["moved"] == SWAPPED and first["assignment"]["half_done"] is None
    # Only the roles were the journal's to save: the label saved meanwhile is still the station's.
    assert (
        first["stations"][0]["camera_labels"] == {"cam_a": "J1"} and first["stations"][0]["camera_roles"] == SWAP
    )
    assert restarted.get("/api/stations", headers=AUTH).json()["assignment"]["moved"] == []
    assert restarted.app.state.station_service.block_reason() is None
    assert _hashes(tmp_path / "recordings") == rig.outside


def test_a_move_that_saved_the_roles_and_could_not_remove_its_journal_shows_the_roles_it_saved(
    tmp_path, monkeypatch
):
    rig = Rig(tmp_path)
    service = rig.service()
    client = rig.client(service)
    _station_in_use(client)
    cart = client.post("/api/stations", json={"name": "Cart B", "camera_roles": SWAP}, headers=AUTH).json()
    _fail(monkeypatch, "_remove", only=cm.JOURNAL_NAME)
    stopped = client.post("/api/stations/select", json={"id": cart["stations"][-1]["id"]}, headers=AUTH)
    assert stopped.status_code == 503
    monkeypatch.undo()
    # Memory follows the file: the other station is in use and labels the recordings, and takes are held.
    listing = client.get("/api/stations").json()
    assert (listing["label"], listing["selected"]) == ("Cart B", cart["stations"][-1]["id"])
    assert listing["assignment"]["half_done"] == cm.HALF_DONE and rig.stamps() == SWAP
    assert cm.recover(rig.calibration, journal_saver(rig.stations, rig.settings)) == tuple(SWAPPED)
    assert rig.stations.load().selected.name == "Cart B"


def test_a_camera_setup_whose_move_stops_half_way_answers_as_the_backends_failure_and_holds(tmp_path, monkeypatch):
    rig = Rig(tmp_path)
    rig.settings.update({"camera_roles": THREE}, None, None)
    service = rig.service()
    client = rig.client(service)
    _fail(monkeypatch, "_remove", only=cm.JOURNAL_NAME)
    stopped = client.put("/api/operator-settings", json={"camera_roles": SWAP}, headers=AUTH)
    assert (stopped.status_code, stopped.json()) == (503, {"detail": cm.HALF_DONE, "half_done": True})
    monkeypatch.undo()
    # The settings were written before the journal's removal failed: they are what is in effect.
    assert service.roles_in_effect() == SWAP and service.block_reason() == cm.HALF_DONE
    assert cm.recover(rig.calibration, journal_saver(rig.stations, rig.settings)) == tuple(SWAPPED)
    assert rig.settings.load().camera_roles == SWAP and rig.stamps() == SWAP


def test_only_the_503_of_a_move_left_half_done_says_so_and_one_of_a_registry_that_cannot_be_saved_does_not(
    tmp_path, monkeypatch
):
    rig = Rig(tmp_path)
    client = rig.client(rig.service())
    station_id = _station_in_use(client)
    before = _hashes(rig.calibration)

    def unwritable(registry):
        raise OSError(28, "No space left on device")

    # A change of a station's name moves no file: the registry alone fails, and nothing was changed.
    monkeypatch.setattr(rig.stations, "save", unwritable)
    failed = client.put(f"/api/stations/{station_id}", json={"name": "Bench B"}, headers=AUTH)
    assert (failed.status_code, failed.json()) == (503, {"detail": "could not save the station registry"})
    assert _hashes(rig.calibration) == before
    monkeypatch.undo()
    _fail(monkeypatch, "_rename")
    stopped = client.put(f"/api/stations/{station_id}", json={"camera_roles": SWAP}, headers=AUTH)
    assert (stopped.status_code, stopped.json()) == (503, {"detail": cm.HALF_DONE, "half_done": True})


def _stopped_after_the_journal(rig: Rig, monkeypatch, change) -> dict:
    """Make one change of the roles in effect stop after its journal was written; answers with the journal."""
    rename = cm._rename
    _fail(monkeypatch, "_rename")
    assert change().status_code == 503
    monkeypatch.setattr(cm, "_rename", rename)
    return json.loads((rig.calibration / cm.JOURNAL_NAME).read_text())


def test_the_journal_holds_the_steps_and_the_roles_to_save_and_nothing_else_of_the_registry(tmp_path, monkeypatch):
    rig = Rig(tmp_path)
    client = rig.client()
    bench = _station_in_use(client)
    client.put(
        f"/api/stations/{bench}",
        json={"headset_address": "192.0.2.17", "camera_labels": {"cam_a": "J1"}, "required_devices": ["headset"]},
        headers=AUTH,
    )
    other = client.post(
        "/api/stations",
        json={"name": "Cart B", "camera_roles": {"ego": "cam_q"}, "headset_address": "192.0.2.99"},
        headers=AUTH,
    ).json()["stations"][-1]["id"]
    journal = _stopped_after_the_journal(
        rig, monkeypatch, lambda: client.put(f"/api/stations/{bench}", json={"camera_roles": SWAP}, headers=AUTH)
    )
    # Who holds the new roles and what they are; nothing else of this station, and nothing of any other.
    assert journal["roles"] == {"holder": bench, "roles": SWAP}
    assert sorted(journal) == ["did", "roles", "started_at", "steps", "version"]
    written = (rig.calibration / cm.JOURNAL_NAME).read_text()
    for kept_out in ("192.0.2.17", "192.0.2.99", "Cart B", "Bench A", other, "cam_q", "J1", "headset"):
        assert kept_out not in written
    # The roll-forward changes that station's roles in the registry as it is on disk: everything else stays.
    before = rig.stations.load()
    assert cm.recover(rig.calibration, journal_saver(rig.stations, rig.settings)) == tuple(SWAPPED)
    after = rig.stations.load()
    assert after.selected.camera_roles == SWAP and rig.stamps() == SWAP
    assert after.selected.headset_address == "192.0.2.17" and after.selected.camera_labels == {"cam_a": "J1"}
    assert after.find(other) == before.find(other) and after.selected_id == bench


def test_a_journal_of_the_camera_setup_names_no_station_and_its_roles_are_saved_into_the_settings_on_disk(
    tmp_path, monkeypatch
):
    rig = Rig(tmp_path)
    rig.settings.update(
        {"camera_roles": THREE, "camera_labels": {"cam_a": "J1"}, "require_calibration": True}, None, None
    )
    client = rig.client()
    journal = _stopped_after_the_journal(
        rig, monkeypatch, lambda: client.put("/api/operator-settings", json={"camera_roles": SWAP}, headers=AUTH)
    )
    assert journal["roles"] == {"holder": None, "roles": SWAP}
    assert "J1" not in (rig.calibration / cm.JOURNAL_NAME).read_text()
    # A setting saved between the stop and the start is not undone by the start.
    rig.settings.update({"camera_type": "sensing_gmsl"}, None, None)
    assert cm.recover(rig.calibration, journal_saver(rig.stations, rig.settings)) == tuple(SWAPPED)
    saved = rig.settings.load()
    assert (saved.camera_roles, saved.camera_labels) == (SWAP, {"cam_a": "J1"})
    assert (saved.camera_type, saved.require_calibration) == ("sensing_gmsl", True)
    # No registry is made for a computer that has none.
    assert not rig.stations.path.exists()


def test_a_start_finishes_putting_another_station_or_none_in_use_from_who_holds_the_roles(tmp_path, monkeypatch):
    rig = Rig(tmp_path)
    client = rig.client()
    bench = _station_in_use(client)
    cart = client.post("/api/stations", json={"name": "Cart B", "camera_roles": SWAP}, headers=AUTH).json()
    cart_id = cart["stations"][-1]["id"]
    journal = _stopped_after_the_journal(
        rig, monkeypatch, lambda: client.post("/api/stations/select", json={"id": cart_id}, headers=AUTH)
    )
    assert journal["roles"] == {"holder": cart_id, "roles": SWAP}
    cm.recover(rig.calibration, journal_saver(rig.stations, rig.settings))
    assert rig.stations.load().selected_id == cart_id and rig.stamps() == SWAP
    # Deleting the station in use puts the camera setup's roles in effect: a start that finishes it leaves no
    # station in use. The deletion itself was not the journal's to keep, so the station is still listed.
    rig.settings.update({"camera_roles": THREE}, None, None)
    client = rig.client()
    journal = _stopped_after_the_journal(
        rig, monkeypatch, lambda: client.delete(f"/api/stations/{cart_id}", headers=AUTH)
    )
    assert journal["roles"] == {"holder": None, "roles": THREE}
    cm.recover(rig.calibration, journal_saver(rig.stations, rig.settings))
    registry = rig.stations.load()
    assert registry.selected is None and {station.station_id for station in registry.stations} == {bench, cart_id}
    assert rig.settings.load().camera_roles == THREE and rig.stamps() == THREE


def test_roles_the_camera_setup_would_not_take_are_refused_before_the_station_in_use_is_changed(tmp_path):
    rig = Rig(tmp_path)
    _station_in_use(rig.client())
    registry = rig.stations.path.read_bytes()
    save = journal_saver(rig.stations, rig.settings)
    # A journal for "no station in use" whose roles give one camera two roles: nothing of it is saved.
    with pytest.raises(OperatorSettingsError, match="cannot fill both"):
        save({"holder": None, "roles": {"ego": "cam_a", "wrist_left": "cam_a"}})
    assert rig.stations.path.read_bytes() == registry and rig.stations.load().selected is not None


def test_a_journal_whose_roles_cannot_be_saved_leaves_the_registry_as_it_is_and_the_move_half_done(
    tmp_path, monkeypatch
):
    rig = Rig(tmp_path)
    save = journal_saver(rig.stations, rig.settings)
    for nothing in (
        {},
        {"holder": None},
        {"holder": 5, "roles": {}},
        {"holder": None, "roles": "x"},
        "no mapping",
    ):
        with pytest.raises(StationError, match="names no roles to save"):
            save(nothing)
    # A station that is no longer in the registry, and a registry that cannot be read: nothing is replaced.
    with pytest.raises(StationError, match="no such station"):
        save({"holder": "st_gone", "roles": THREE})
    rig.stations.path.parent.mkdir(parents=True, exist_ok=True)
    rig.stations.path.write_text("{")
    with pytest.raises(StationError):
        save({"holder": None, "roles": THREE})
    assert (
        rig.stations.path.read_text() == "{" and not rig.stations.path.with_name("stations.json.invalid").exists()
    )
    assert not rig.settings.path.exists()
    assert isinstance(MoveHalfDone("x"), StationError) and MoveHalfDone.half_done is True


# --- asking first ----------------------------------------------------------------------------------------------


def test_a_page_is_told_what_a_save_would_do_to_the_files_before_it_saves_and_nothing_changes(tmp_path):
    rig = Rig(tmp_path)
    client = rig.client()
    station_id = _station_in_use(client)
    cart = client.post("/api/stations", json={"name": "Cart B", "camera_roles": SWAP}, headers=AUTH).json()
    cart_id = cart["stations"][-1]["id"]
    before, registry, rotations = _hashes(tmp_path), rig.stations.path.read_bytes(), rig.rotations

    def ask(body: dict) -> tuple[int, dict]:
        answer = client.post("/api/camera-roles/preview", json=body, headers=AUTH)
        assert answer.headers["cache-control"] == "no-store"
        return answer.status_code, answer.json()

    will = [sentence.replace(" moved to ", " moves to ") for sentence in SWAPPED]
    assert ask({"station": station_id, "camera_roles": SWAP}) == (200, {"will": will, "refusal": None, "asks": []})
    # Only the roles named change, as in a save.
    assert ask({"station": station_id, "camera_roles": {"wrist_right": None}}) == (
        200,
        {"will": [], "refusal": None, "asks": []},
    )
    assert ask({"station": station_id, "camera_roles": {}}) == (200, {"will": [], "refusal": None, "asks": []})
    # A station that is not in use moves nothing when it is edited, and the files when it is put in use.
    assert ask({"station": cart_id, "camera_roles": ROTATION}) == (200, {"will": [], "refusal": None, "asks": []})
    assert ask({"station": cart_id, "camera_roles": {}, "selecting": True}) == (
        200,
        {"will": will, "refusal": None, "asks": []},
    )
    assert ask({"station": None, "selecting": True}) == (200, {"will": [], "refusal": None, "asks": []})
    # The camera setup belongs to the station in use.
    assert ask({"station": None, "camera_roles": SWAP}) == (
        200,
        {"will": [], "refusal": "the station in use holds the camera setup; change it on the station", "asks": []},
    )
    for body, status, detail in (
        ({"station": "st_nobody", "camera_roles": SWAP}, 404, "no such station"),
        ({"station": 5, "camera_roles": SWAP}, 400, "station must be a station id or null"),
        (
            {"station": station_id, "camera_roles": SWAP, "selecting": "yes"},
            400,
            "selecting must be true or false",
        ),
        ({"station": station_id}, 400, "camera_roles must be an object of role to camera name or null"),
        (
            {"station": station_id, "camera_roles": {"ego": "cam_b"}},
            400,
            "camera 'cam_b' cannot fill both ego and wrist_left",
        ),
    ):
        assert ask(body) == (status, {"detail": detail})
    assert (
        _hashes(tmp_path) == before and rig.stations.path.read_bytes() == registry and rig.rotations == rotations
    )
    # It needs the token like a change, and its body is bounded like one.
    assert client.post("/api/camera-roles/preview", json={"station": None, "camera_roles": {}}).status_code == 403
    huge = client.post("/api/camera-roles/preview", content=b"x" * 40_000, headers=AUTH)
    assert huge.status_code == 413


def test_the_camera_setup_is_asked_about_with_no_station_in_use_and_a_refusal_is_said_before_the_save(tmp_path):
    rig = Rig(tmp_path, stamped={"ego": "cam_a", "wrist_left": "cam_b", "wrist_right": None})
    rig.settings.update({"camera_roles": {"ego": "cam_a", "wrist_left": "cam_b"}}, None, None)
    client = rig.client()
    asked = client.post(
        "/api/camera-roles/preview",
        json={"station": None, "camera_roles": {"wrist_left": None, "wrist_right": "cam_b"}},
        headers=AUTH,
    ).json()
    assert asked["will"] == [] and asked["refusal"].startswith(
        "right_wrist_camera_intrinsics.json names no camera"
    )
    moved = client.post(
        "/api/camera-roles/preview",
        json={"station": None, "camera_roles": {"ego": "cam_b", "wrist_left": None}},
        headers=AUTH,
    ).json()
    assert moved["refusal"] is None and len(moved["will"]) == 3
    not_roles = client.post("/api/camera-roles/preview", json={"station": None, "camera_roles": "x"}, headers=AUTH)
    assert (not_roles.status_code, not_roles.json()) == (
        400,
        {"detail": "camera_roles must be an object of role to camera name or null"},
    )


def test_the_new_routes_are_unavailable_until_the_application_has_started():
    small = FastAPI()
    small.include_router(station_routes.router)
    client = TestClient(small)
    for path in ("/api/camera-roles/preview", "/api/camera-roles/confirm-lens"):
        assert client.post(path, json={}, headers=AUTH).status_code == 503


# --- the listing reads the files only when they changed --------------------------------------------------------


def test_a_second_listing_reads_no_calibration_file_and_a_changed_file_is_read_again(tmp_path, monkeypatch):
    rig = Rig(tmp_path, stamped={"ego": "cam_a", "wrist_left": None, "wrist_right": "cam_c"})
    read: list[str] = []
    real = camera_assignment.read_json_object

    def counted(path):
        read.append(Path(path).name)
        return real(path)

    monkeypatch.setattr(camera_assignment, "read_json_object", counted)
    client = rig.client()
    station_id = _station_in_use(client)
    # The reply to the change read the files of the roles then in effect, once.
    assert sorted(read) == sorted([HEAD, HEAD_EXTRINSICS, LEFT, RIGHT])
    read.clear()
    # A page without the token gets the notes, and its requests read no file while none has changed.
    first = client.get("/api/stations").json()["assignment"]
    assert first["lens_notes"] == [UNCONFIRMED_LEFT]
    for _ in range(3):
        assert client.get("/api/stations").json()["assignment"] == first
    assert read == []
    # A file that changed is read again: here the one that named no camera now names its own.
    rig.lens(LEFT, "cam_b")
    assert client.get("/api/stations").json()["assignment"]["lens_notes"] == [] and len(read) == 4
    read.clear()
    assert client.get("/api/stations").json()["assignment"]["lens_notes"] == [] and read == []
    # So is everything when the roles or a label change, and when a file goes away.
    client.put(f"/api/stations/{station_id}", json={"camera_labels": {"cam_a": "J1"}}, headers=AUTH)
    assert len(read) == 4
    read.clear()
    (rig.calibration / RIGHT).unlink()
    client.get("/api/stations")
    assert sorted(read) == sorted([HEAD, HEAD_EXTRINSICS, LEFT])


async def test_the_roles_are_held_against_every_change_while_a_calibration_is_installed_for_one(tmp_path):
    rig = Rig(tmp_path)
    service = rig.service()
    station = await service.add({"name": "Bench A", "camera_roles": THREE})
    await service.select(station.station_id)
    async with service.roles_held() as half_done:
        # Nothing stands in the way of an install, and no change of the roles begins meanwhile.
        assert half_done is None and service.half_done is None
        change = asyncio.ensure_future(service.update(station.station_id, {"camera_roles": SWAP}))
        await asyncio.sleep(0.05)
        assert not change.done() and rig.stamps() == THREE and service.roles_in_effect() == THREE
    assert list(await change) == SWAPPED and rig.stamps() == SWAP
    # While a move is not ended the holder is told why nothing may be installed.
    (rig.calibration / cm.JOURNAL_NAME).write_text("{}")
    stuck = rig.service()
    async with stuck.roles_held() as half_done:
        assert half_done == cm.JOURNAL_UNREADABLE == stuck.half_done


# --- a file that names no camera is asked about, and stays unless told to follow ------------------------------

CROSSED = SWAP
STAYED = [
    "left_wrist_camera_intrinsics.json named no camera: it stayed under the left wrist role, with no camera "
    "recorded in it, and keeps its warning",
    "right_wrist_camera_intrinsics.json named no camera: it stayed under the right wrist role, with no camera "
    "recorded in it, and keeps its warning",
]
NOT_ASKED = (
    " is not asked about by this change, so the answer given for it does not apply; nothing was changed. Look "
    "again at what the change does"
)
MALFORMED = 'unnamed must be an object of calibration file name to "stay" or "follow"'


def _unnamed_rig(tmp_path: Path) -> Rig:
    """A station none of whose four camera files names a camera."""
    rig = Rig(tmp_path, streams=_run(THREE))
    for name in (HEAD, LEFT, RIGHT):
        rig.lens(name, None)
    rig.lens(HEAD_EXTRINSICS, None, pose_source="openxr")
    return rig


def test_a_wrong_first_assignment_put_right_over_unnamed_files_stamps_nothing_and_every_warning_stands(tmp_path):
    rig = _unnamed_rig(tmp_path)
    client = rig.client()
    before = _hashes(rig.calibration)
    # The first assignment, with the wrists crossed by mistake: no role changes hands, nothing is asked.
    station_id = _station_in_use(client, CROSSED)
    assert _hashes(rig.calibration) == before
    # The operator sees it and exchanges the wrists. The forecast asks, and nothing is assumed for a file: with
    # no answer the forecast and the save both refuse, in the same sentence, and nothing is changed.
    right = {"station": station_id, "camera_roles": THREE}
    unanswered = client.post("/api/camera-roles/preview", json=right, headers=AUTH).json()
    assert (unanswered["refusal"], unanswered["will"]) == (CHOOSE_WRISTS, [])
    assert [ask["file"] for ask in unanswered["asks"]] == [LEFT, RIGHT]
    refused = client.put(f"/api/stations/{station_id}", json={"camera_roles": THREE}, headers=AUTH)
    assert (refused.status_code, refused.json()["detail"]) == (400, CHOOSE_WRISTS)
    assert _hashes(rig.calibration) == before and rig.saved_roles() == CROSSED and rig.rotations == 1
    # One answer is not both: the file left unanswered still holds the change.
    half = client.post("/api/camera-roles/preview", json={**right, "unnamed": {LEFT: "stay"}}, headers=AUTH)
    assert half.json()["refusal"].startswith("right_wrist_camera_intrinsics.json names no camera, so it cannot")
    # Answered to stay, each file is left as it is.
    stays = {LEFT: "stay", RIGHT: "stay"}
    asked = client.post("/api/camera-roles/preview", json={**right, "unnamed": stays}, headers=AUTH).json()
    assert asked["refusal"] is None and asked["will"] == [
        line.replace("named", "names").replace("stayed", "stays") for line in STAYED
    ]
    assert [(ask["file"], ask["role"], ask["camera"], ask["answer"]) for ask in asked["asks"]] == [
        (LEFT, "wrist_left", "cam_c", "stay"),
        (RIGHT, "wrist_right", "cam_b", "stay"),
    ]
    assert asked["asks"][0]["question"].startswith(
        "Was left_wrist_camera_intrinsics.json made with 'cam_c', the camera in the left wrist role until now?"
    )
    saved = client.put(f"/api/stations/{station_id}", json={"camera_roles": THREE, "unnamed": stays}, headers=AUTH)
    assignment = saved.json()["assignment"]
    assert saved.status_code == 200 and assignment["moved"] == STAYED and rig.saved_roles() == THREE
    # Not a byte of the calibration directory differs: no stamp, no move, no history, no journal.
    assert _hashes(rig.calibration) == before
    # Every warning stands, each file now waiting for the camera that fills its role.
    assert [(lens["file"], lens["camera"]) for lens in assignment["unconfirmed"]] == [
        (HEAD, "cam_a"),
        (HEAD_EXTRINSICS, "cam_a"),
        (LEFT, "cam_b"),
        (RIGHT, "cam_c"),
    ]
    assert len(assignment["lens_notes"]) == 4 and assignment["half_done"] is None
    # The batch still ended: the next session carries the roles as they now are.
    assert rig.rotations == 2


def test_every_way_of_changing_the_roles_in_effect_is_refused_unanswered_and_leaves_unnamed_files_when_told_to(
    tmp_path,
):
    rig = _unnamed_rig(tmp_path)
    client = rig.client()
    before = _hashes(rig.calibration)
    bench = _station_in_use(client, THREE)
    added = client.post("/api/stations", json={"name": "Cart", "camera_roles": ROTATION}, headers=AUTH)
    cart = added.json()["stations"][-1]["id"]

    ways = [
        lambda u: client.put(f"/api/stations/{bench}", json=_said({"camera_roles": SWAP}, u), headers=AUTH),
        lambda u: client.post("/api/stations/select", json=_said({"id": cart}, u), headers=AUTH),
        lambda u: client.post("/api/stations/select", json=_said({"id": None}, u), headers=AUTH),
        # With no station in use and no roles in the camera setup yet, no role changes hands: nothing is asked.
        lambda u: client.put("/api/operator-settings", json=_said({"camera_roles": THREE}, u), headers=AUTH),
        lambda u: client.put("/api/operator-settings", json=_said({"camera_roles": ROTATION}, u), headers=AUTH),
        lambda u: client.post("/api/stations/select", json=_said({"id": bench}, u), headers=AUTH),
    ]
    for number, change in enumerate(ways):
        answer = change(None) if number == 3 else _answered_to_stay(change)
        assert answer.status_code == 200, answer.json()
        assert _hashes(rig.calibration) == before
    # A delete carries no answer, so deleting the station in use over such files is refused, saying where the
    # choice is made; taken out of use first, with the files told to stay, it is deleted.
    refused = client.delete(f"/api/stations/{bench}", headers=AUTH)
    assert refused.status_code == 400 and refused.json()["detail"].endswith(
        "the change is saved once that is chosen; a delete cannot carry that choice, so put another station or "
        "none in use first and choose there"
    )
    assert _hashes(rig.calibration) == before and client.get("/api/stations").json()["selected"] == bench
    answer = _answered_to_stay(
        lambda u: client.post("/api/stations/select", json=_said({"id": None}, u), headers=AUTH)
    )
    # That left the camera setup's roles in effect, and said what stayed: the files of the head and the left
    # wrist, which changed hands, and the head camera's position.
    assert rig.saved_roles() == ROTATION and len(answer.json()["assignment"]["moved"]) == 3
    assert all(" stayed " in line for line in answer.json()["assignment"]["moved"])
    assert client.delete(f"/api/stations/{bench}", headers=AUTH).status_code == 200
    assert _hashes(rig.calibration) == before


def test_putting_a_station_in_use_and_saving_the_camera_setup_carry_the_answers_too(tmp_path):
    rig = _unnamed_rig(tmp_path)
    client = rig.client()
    _station_in_use(client, THREE)
    added = client.post("/api/stations", json={"name": "Cart", "camera_roles": SWAP}, headers=AUTH)
    cart = added.json()["stations"][-1]["id"]
    # The dry run of putting the other station in use asks, and says what the answers given would do.
    answers = {LEFT: "follow", RIGHT: "follow"}
    asked = client.post(
        "/api/camera-roles/preview", json={"station": cart, "selecting": True, "unnamed": answers}, headers=AUTH
    ).json()
    assert [ask["answer"] for ask in asked["asks"]] == ["follow", "follow"] and len(asked["will"]) == 4
    selected = client.post("/api/stations/select", json={"id": cart, "unnamed": answers}, headers=AUTH)
    assert selected.status_code == 200 and len(selected.json()["assignment"]["moved"]) == 4
    # Each wrist's file was recorded for the camera that had the role and followed it; the head's is as it was.
    assert rig.stamps() == {"ego": None, "wrist_left": "cam_c", "wrist_right": "cam_b"}
    # With no station in use the camera setup's save carries them the same way, and stores none of them.
    none = _answered_to_stay(
        lambda u: client.post(
            "/api/stations/select", json={"id": None, **({"unnamed": u} if u else {})}, headers=AUTH
        )
    )
    assert none.status_code == 200
    client.put("/api/operator-settings", json={"camera_roles": {"ego": "cam_a"}}, headers=AUTH)
    setup = client.put(
        "/api/operator-settings",
        json={"camera_roles": {"ego": None}, "unnamed": {HEAD: "follow", HEAD_EXTRINSICS: "stay"}},
        headers=AUTH,
    )
    assert setup.status_code == 200 and setup.json()["moved"] == [
        "head_camera_intrinsics.json named no camera: it was recorded as the lens of 'cam_a', which filled the "
        "head role until this change",
        "head_camera_extrinsics.json named no camera: it stayed where it is, with no camera recorded in it",
    ]
    assert rig.stamp(HEAD) == "cam_a" and rig.stamp(HEAD_EXTRINSICS) is None
    assert "unnamed" not in setup.json() and "unnamed" not in json.loads(rig.settings.path.read_text())


def test_an_answer_for_a_file_that_is_not_asked_about_or_of_another_shape_refuses_every_kind_of_change(tmp_path):
    rig = _unnamed_rig(tmp_path)
    rig.lens(RIGHT, "cam_c")
    client = rig.client()
    bench = _station_in_use(client, THREE)
    added = client.post("/api/stations", json={"name": "Cart", "camera_roles": SWAP}, headers=AUTH)
    cart = added.json()["stations"][-1]["id"]
    before, registry = _hashes(rig.calibration), rig.stations.path.read_bytes()
    stamped, kept = {RIGHT: "follow"}, {HEAD: "stay"}
    refused = [
        # The file names its camera; its role keeps its camera; the station edited is not the one in use; the
        # change is no change of the roles; the name is no calibration file's.
        (
            client.put(f"/api/stations/{bench}", json={"camera_roles": SWAP, "unnamed": stamped}, headers=AUTH),
            RIGHT,
        ),
        (client.put(f"/api/stations/{bench}", json={"camera_roles": SWAP, "unnamed": kept}, headers=AUTH), HEAD),
        (
            client.put(
                f"/api/stations/{cart}", json={"camera_roles": THREE, "unnamed": {LEFT: "stay"}}, headers=AUTH
            ),
            LEFT,
        ),
        (
            client.put(
                f"/api/stations/{bench}", json={"name": "Bench B", "unnamed": {LEFT: "follow"}}, headers=AUTH
            ),
            LEFT,
        ),
        (client.post("/api/stations/select", json={"id": cart, "unnamed": stamped}, headers=AUTH), RIGHT),
        (client.post("/api/stations/select", json={"id": bench, "unnamed": {LEFT: "follow"}}, headers=AUTH), LEFT),
        (
            client.put(
                f"/api/stations/{bench}", json={"camera_roles": SWAP, "unnamed": {"x.json": "stay"}}, headers=AUTH
            ),
            "that file",
        ),
        # The dry run answers the same way, as a bad request and not as a forecast.
        (
            client.post(
                "/api/camera-roles/preview",
                json={"station": bench, "camera_roles": SWAP, "unnamed": stamped},
                headers=AUTH,
            ),
            RIGHT,
        ),
        (
            client.post(
                "/api/camera-roles/preview",
                json={"station": cart, "camera_roles": THREE, "unnamed": kept},
                headers=AUTH,
            ),
            HEAD,
        ),
    ]
    for answer, file in refused:
        assert (answer.status_code, answer.json()) == (400, {"detail": file + NOT_ASKED})
    for unnamed in ([LEFT], "follow", {LEFT: "maybe"}, {LEFT: None}):
        shaped = [
            client.put(f"/api/stations/{bench}", json={"camera_roles": SWAP, "unnamed": unnamed}, headers=AUTH),
            client.post("/api/stations/select", json={"id": cart, "unnamed": unnamed}, headers=AUTH),
            client.post(
                "/api/camera-roles/preview",
                json={"station": bench, "camera_roles": SWAP, "unnamed": unnamed},
                headers=AUTH,
            ),
        ]
        for answer in shaped:
            assert (answer.status_code, answer.json()) == (400, {"detail": MALFORMED})
    assert _hashes(rig.calibration) == before and rig.stations.path.read_bytes() == registry and rig.rotations == 1
    # No answer at all, said as null or as an empty object, is no answer.
    for unnamed in (None, {}):
        asked = client.post(
            "/api/camera-roles/preview",
            json={"station": bench, "camera_roles": SWAP, "unnamed": unnamed},
            headers=AUTH,
        )
        assert asked.status_code == 200 and [ask["file"] for ask in asked.json()["asks"]] == [LEFT]
    # The camera setup's save refuses the same, with no station in use.
    _answered_to_stay(lambda u: client.post("/api/stations/select", json=_said({"id": None}, u), headers=AUTH))
    client.put("/api/operator-settings", json={"camera_roles": THREE}, headers=AUTH)
    settings = rig.settings.path.read_bytes()
    for body, said in (
        ({"camera_roles": SWAP, "unnamed": stamped}, RIGHT + NOT_ASKED),
        ({"camera_labels": {"cam_a": "J1"}, "unnamed": {LEFT: "follow"}}, LEFT + NOT_ASKED),
        ({"unnamed": {LEFT: "follow"}}, LEFT + NOT_ASKED),
        ({"require_calibration": True, "unnamed": [LEFT]}, MALFORMED),
        ({"camera_roles": SWAP, "unnamed": "follow"}, MALFORMED),
    ):
        answer = client.put("/api/operator-settings", json=body, headers=AUTH)
        assert (answer.status_code, answer.json()) == (400, {"detail": said})
    assert rig.settings.path.read_bytes() == settings and _hashes(rig.calibration) == before


async def test_a_service_with_no_calibration_directory_asks_about_no_file_and_refuses_an_answer(tmp_path):
    rig = Rig(tmp_path)
    service = StationService(
        rig.stations,
        session_adapter(
            offered_cameras=lambda: rig.offered,
            change_blocked=lambda: None,
            show_label=lambda label: None,
            rotate_batch=rig._rotate,
            renamed=lambda previous, name: None,
        ),
        "Deployment",
    )
    station = await service.add({"name": "Bench A", "camera_roles": THREE})
    await service.select(station.station_id)
    assert await service.preview(station.station_id, SWAP) == {"will": [], "refusal": None, "asks": []}
    with pytest.raises(StationError) as refused:
        await service.update(station.station_id, {"camera_roles": SWAP, "unnamed": {LEFT: "follow"}})
    assert refused.value.public_message == LEFT + NOT_ASKED
    assert await service.update(station.station_id, {"camera_roles": SWAP, "unnamed": {}}) == ()
    # A change that is no object is the registry's to refuse, whatever it carries.
    with pytest.raises(StationError, match="a station change must be an object"):
        await service.update(station.station_id, ["unnamed"])


def test_a_camera_entry_that_is_no_name_warns_in_words_of_its_own_and_is_not_offered_for_confirming(tmp_path):
    rig = Rig(tmp_path)
    (rig.calibration / LEFT).write_text(json.dumps({"made_as": LEFT, "camera": 7}))
    (rig.calibration / HEAD_EXTRINSICS).write_text(json.dumps({"pose_source": "openxr", "camera": None}))
    client = rig.client()
    station_id = _station_in_use(client)
    assignment = client.get("/api/stations", headers=AUTH).json()["assignment"]
    assert assignment["unconfirmed"] == [] and assignment["lens_notes"] == [
        'head_camera_extrinsics.json has a "camera" entry that is not a camera\'s name, so it cannot be checked '
        "against the camera in the head role and nothing is recorded in it; run the headset calibration again to "
        "replace it",
        'left_wrist_camera_intrinsics.json has a "camera" entry that is not a camera\'s name, so it cannot be '
        "checked against the camera in this role and nothing is recorded in it; calibrate that camera's lens to "
        "replace it",
    ]
    before = _hashes(rig.calibration)
    # A press that names it all the same confirms nothing, and a change of hands does not ask about it.
    press = client.post(
        "/api/camera-roles/confirm-lens", json={"files": [{"file": LEFT, "camera": "cam_b"}]}, headers=AUTH
    )
    assert press.status_code == 400 and "wait to be confirmed" in press.json()["detail"]
    change = {"station": station_id, "camera_roles": {"wrist_left": None}}
    asked = client.post("/api/camera-roles/preview", json=change, headers=AUTH).json()
    assert asked == {
        "will": [
            'left_wrist_camera_intrinsics.json has a "camera" entry that is not a camera\'s name: it stays under '
            "the left wrist role, unchanged"
        ],
        "refusal": None,
        "asks": [],
    }
    assert (
        client.put(
            f"/api/stations/{station_id}",
            json=change["camera_roles"] and {"camera_roles": change["camera_roles"]},
            headers=AUTH,
        ).status_code
        == 200
    )
    assert _hashes(rig.calibration) == before


# --- the launcher's seed never moves a file --------------------------------------------------------------------


def test_a_seed_that_a_lens_file_would_have_to_follow_is_refused_and_writes_nothing(tmp_path):
    rig = Rig(tmp_path)
    settings = rig.settings.path
    # Nothing saved yet, and the files name the cameras the other way round than the seed.
    with pytest.raises(camera_assignment.AssignmentUnreadable) as refused:
        camera_assignment.write_assignment(settings, SWAP, rig.calibration)
    assert str(refused.value) == (
        "the camera roles cannot be saved (a calibration file would have to change with them, which only a save "
        "on the page does)"
    )
    assert not settings.exists() and rig.stamps() == THREE
    # A seed the files already agree with is saved, into the camera setup or the station in use.
    assert camera_assignment.write_assignment(settings, THREE, rig.calibration).roles == THREE
    # A stamped lens that would have to arrive where a file that names no camera stays is refused too: a seed
    # answers no question, so the file in the way stays.
    rig.lens(RIGHT, None)
    before = _hashes(rig.calibration)
    with pytest.raises(camera_assignment.AssignmentUnreadable, match="a calibration file would have to change"):
        camera_assignment.write_assignment(settings, {"ego": "cam_a", "wrist_right": "cam_b"}, rig.calibration)
    assert _hashes(rig.calibration) == before and rig.settings.load().camera_roles == THREE
    # A seed that only takes a role from the camera over such a file is saved: the file stays, byte for byte,
    # and no start ever writes a camera's name into it.
    two = {"ego": "cam_a", "wrist_left": "cam_b"}
    assert camera_assignment.write_assignment(settings, two, rig.calibration).roles == {**two, "wrist_right": None}
    assert _hashes(rig.calibration) == before
    # A destination that names no camera under a role nobody fills refuses a seed as before.
    with pytest.raises(camera_assignment.AssignmentUnreadable, match="a calibration file would have to change"):
        camera_assignment.write_assignment(settings, {"ego": "cam_a", "wrist_right": "cam_b"}, rig.calibration)
    # And so does a move that is half-done, in the sentence that says how it stands.
    (rig.calibration / cm.JOURNAL_NAME).write_text("{}")
    with pytest.raises(camera_assignment.AssignmentUnreadable) as held:
        camera_assignment.write_assignment(settings, THREE, rig.calibration)
    assert str(held.value) == f"the camera roles cannot be saved ({cm.JOURNAL_UNREADABLE})"
    assert rig.settings.load().camera_roles == {"ego": "cam_a", "wrist_left": "cam_b", "wrist_right": None}


def test_a_seed_is_held_against_the_stations_calibration_directory_when_none_is_named(tmp_path, monkeypatch):
    rig = Rig(tmp_path)
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(rig.calibration))
    with pytest.raises(camera_assignment.AssignmentUnreadable, match="a calibration file would have to change"):
        camera_assignment.write_assignment(rig.settings.path, SWAP)
    station = StationStore(rig.stations.path)
    station.save(station.load().added({"name": "Bench A", "camera_roles": THREE}))
    station.save(station.load().selecting(station.load().stations[0].station_id))
    with pytest.raises(camera_assignment.AssignmentUnreadable, match="a calibration file would have to change"):
        camera_assignment.write_assignment(rig.settings.path, SWAP)
    assert rig.saved_roles() == THREE
    # The camera setup's port labels are read with its roles, for the launcher's lines.
    station.save(station.load().selecting(None))
    rig.settings.update({"camera_labels": {"cam_a": "J1"}}, None, None)
    assert camera_assignment.read_assignment(rig.settings.path).labels == {"cam_a": "J1"}


# --- the directory is held from the plan to the save -------------------------------------------------------------


def _arriving(rig: Rig, name: str, camera: str) -> list[bool]:
    """Make a lens file arrive while the batch ends, between a change's plan and its save, whenever the
    returned list holds True. For a rig whose service is not made yet."""
    armed: list[bool] = [False]
    rotate = rig._rotate

    async def install_meanwhile() -> None:
        await rotate()
        if armed[0]:
            rig.lens(name, camera)

    rig._rotate = install_meanwhile
    return armed


def test_a_lens_installed_between_the_plan_and_the_save_refuses_the_change_with_nothing_saved(tmp_path):
    rig = Rig(tmp_path)
    (rig.calibration / LEFT).unlink()
    # A lens of the left wrist's camera arrives just as the batch ends.
    armed = _arriving(rig, LEFT, "cam_b")
    client = rig.client()
    station_id = _station_in_use(client)
    armed[0] = True
    refused = client.put(f"/api/stations/{station_id}", json={"camera_roles": SWAP}, headers=AUTH)
    assert (refused.status_code, refused.json()["detail"]) == (400, cm.CHANGED_SINCE_PLAN)
    # Nothing was moved over the file that arrived, and the roles are the ones the files still go by.
    assert rig.stamps() == THREE and rig.saved_roles() == THREE and cm.move_in_progress(rig.calibration) is None
    # Asked again, the change is planned with the file there and goes through.
    armed[0] = False
    assert client.put(f"/api/stations/{station_id}", json={"camera_roles": SWAP}, headers=AUTH).status_code == 200
    assert rig.stamps() == SWAP and rig.saved_roles() == SWAP


def test_a_change_that_moves_no_file_is_checked_and_saved_with_the_directory_held(tmp_path, monkeypatch):
    rig = Rig(tmp_path, stamped={})
    armed = _arriving(rig, LEFT, "cam_c")
    client = rig.client()
    station_id = _station_in_use(client)
    held: list[bool] = []
    change = StationStore.change

    def watched(store, apply):
        held.append(station_store._INSTALL_LOCK.locked())
        return change(store, apply)

    monkeypatch.setattr(StationStore, "change", watched)
    # No lens file at all: the swap has no step, and its roles are still saved inside the hold an install takes.
    assert client.put(f"/api/stations/{station_id}", json={"camera_roles": SWAP}, headers=AUTH).status_code == 200
    assert held == [True] and rig.saved_roles() == SWAP

    # And a file that arrives while such a change is prepared refuses it too.
    armed[0] = True
    refused = client.put(f"/api/stations/{station_id}", json={"camera_roles": THREE}, headers=AUTH)
    assert (refused.status_code, refused.json()["detail"]) == (400, cm.CHANGED_SINCE_PLAN)
    assert rig.saved_roles() == SWAP and rig.stamp(LEFT) == "cam_c"
