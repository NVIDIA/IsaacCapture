# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A calibration file that names no camera only warns, with one camera assigned or several and whether or not
calibration is required, until its operator confirms whose it is or calibrates that camera; and a confirmation
names the camera it was shown."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from egocap.calibration.files import HEAD_EXTRINSICS, ROLE_INTRINSICS, WRIST_OFFSETS
from egocap_web import calibration_moves as cm
from egocap_web.camera_assignment import UnconfirmedLens, lens_state, lens_warnings
from egocap_web.setup_checks import FAIL, PASS, WARN, CaptureFacts, checklist
from egocap_web.station_service import NOT_WAITING
from tests.backend.test_role_changes import AUTH, SWAP, THREE, UNCONFIRMED_LEFT, Rig, _hashes, _station_in_use

HEAD, LEFT, RIGHT = (ROLE_INTRINSICS[role] for role in ("ego", "wrist_left", "wrist_right"))
ONE = {"ego": "cam_a", "wrist_left": None, "wrist_right": None}
UNCONFIRMED_POSITION = (
    "head_camera_extrinsics.json names no camera; confirm on Settings, Station that it is where the camera in the "
    "head role sits on the headset, or run the headset calibration again"
)


def _item(directory: Path, roles: dict, *, required: bool = False, mock: bool = False):
    items = checklist(
        CaptureFacts(running=True, mock=mock),
        roles,
        calibration_dir=directory,
        output_root=directory,
        free_bytes=lambda path: 10**12,
        require_calibration=required,
    )
    return next(item for item in items if item.id == "calibration")


def _whole_station(tmp_path: Path, unstamped: tuple[str, ...] = ()) -> Rig:
    rig = Rig(tmp_path)
    (rig.calibration / WRIST_OFFSETS).write_text(json.dumps({"pose_source": "openxr"}))
    for name in unstamped:
        rig.lens(name, None, pose_source="openxr")
    return rig


def _pairs(*named: tuple[str, str]) -> dict:
    return {"files": [{"file": file, "camera": camera} for file, camera in named]}


@pytest.mark.parametrize("required", [False, True])
@pytest.mark.parametrize(
    "roles", [THREE, {**THREE, "wrist_right": None}, {**ONE, "ego": None, "wrist_left": "cam_b"}]
)
def test_an_unstamped_lens_warns_and_never_fails_the_checklist_however_many_cameras_are_assigned(
    tmp_path, required, roles
):
    rig = _whole_station(tmp_path, unstamped=(LEFT,))
    item = _item(rig.calibration, roles, required=required)
    # The sentence is the Station tab's, which is where the file is confirmed.
    assert (item.status, item.detail) == (WARN, UNCONFIRMED_LEFT)
    assert lens_warnings(rig.calibration, roles) == [UNCONFIRMED_LEFT]
    # Stamped for the camera in its role, the same station passes.
    rig.lens(LEFT, "cam_b")
    assert (_item(rig.calibration, roles, required=required).status, lens_warnings(rig.calibration, roles)) == (
        PASS,
        [],
    )


@pytest.mark.parametrize("required", [False, True])
def test_a_head_position_that_names_no_camera_warns_and_never_fails_the_checklist(tmp_path, required):
    rig = _whole_station(tmp_path, unstamped=(HEAD_EXTRINSICS,))
    for roles in (THREE, ONE):
        item = _item(rig.calibration, roles, required=required)
        assert (item.status, item.detail) == (WARN, UNCONFIRMED_POSITION)
        assert [
            (lens.file, lens.role, lens.camera, lens.kind)
            for lens in lens_state(rig.calibration, roles).unconfirmed
        ] == [(HEAD_EXTRINSICS, "ego", "cam_a", "head_position")]
    # With no head camera assigned nobody's position is in question.
    assert lens_state(rig.calibration, {**THREE, "ego": None}).unconfirmed == ()


def test_each_unstamped_file_is_said_after_a_file_of_another_camera_and_after_what_is_missing(tmp_path):
    rig = _whole_station(tmp_path, unstamped=(HEAD, RIGHT))
    (rig.calibration / LEFT).unlink()
    rig.lens(HEAD_EXTRINSICS, "cam_z", pose_source="openxr")
    item = _item(rig.calibration, THREE)
    # Another camera's file is what fails it; what only warns is said last.
    assert item.status == FAIL
    assert item.detail == (
        "head_camera_extrinsics.json stays: it is where camera 'cam_z' sits on the headset. Run the headset "
        "calibration again for 'cam_a' before recording; takes are held until then; "
        "missing: left_wrist_camera_intrinsics.json; "
        "head_camera_intrinsics.json names no camera; confirm on Settings, Station that it is the lens of the "
        "camera in this role, or calibrate that camera's lens; "
        "right_wrist_camera_intrinsics.json names no camera; confirm on Settings, Station that it is the lens of "
        "the camera in this role, or calibrate that camera's lens"
    )
    state = lens_state(rig.calibration, THREE, {"cam_a": "J1"})
    assert state.problems[0].endswith(
        "Run the headset calibration again for 'cam_a' (port label 'J1') before "
        "recording; takes are held until then"
    )
    assert [lens.file for lens in state.unconfirmed] == [HEAD, RIGHT]
    assert state.notes == [*state.problems, *state.warnings]
    # A missing file with files that only warn: it fails where calibration is required, and warns where not.
    rig.lens(HEAD_EXTRINSICS, "cam_a", pose_source="openxr")
    assert (_item(rig.calibration, THREE).status, _item(rig.calibration, THREE, required=True).status) == (
        WARN,
        FAIL,
    )


def test_a_one_camera_station_is_warned_of_a_file_that_names_no_camera_and_mock_capture_of_none(tmp_path):
    rig = _whole_station(tmp_path, unstamped=(HEAD, LEFT, HEAD_EXTRINSICS))
    # One camera assigned: its lens and its position are in question, the unassigned wrist's file is nobody's.
    assert (_item(rig.calibration, ONE).status, _item(rig.calibration, ONE, required=True).status) == (WARN, WARN)
    assert [lens.file for lens in lens_state(rig.calibration, ONE).unconfirmed] == [HEAD, HEAD_EXTRINSICS]
    two = {**ONE, "wrist_left": "cam_b"}
    assert [lens.file for lens in lens_state(rig.calibration, two).unconfirmed] == [HEAD, HEAD_EXTRINSICS, LEFT]
    # Mock capture has nothing to calibrate, as ever.
    assert _item(rig.calibration, two, mock=True).status == "skip"


def test_what_confirming_asserts_is_said_for_each_file_in_words():
    asks = {role: UnconfirmedLens(name, role, "cam_x").ask for role, name in ROLE_INTRINSICS.items()}
    assert asks == {
        "ego": "Confirming says that head_camera_intrinsics.json was made with the camera now in the head role. "
        "If unsure, calibrate the lens again instead",
        "wrist_left": "Confirming says that left_wrist_camera_intrinsics.json was made with the camera now in the "
        "left wrist role. If unsure, calibrate the lens again instead",
        "wrist_right": "Confirming says that right_wrist_camera_intrinsics.json was made with the camera now in "
        "the right wrist role. If unsure, calibrate the lens again instead",
    }
    position = UnconfirmedLens(HEAD_EXTRINSICS, "ego", "cam_x")
    assert position.ask == (
        "Confirming says that head_camera_extrinsics.json was made with the camera now in the head role. If "
        "unsure, run the headset calibration again instead"
    )
    assert position.sentence == UNCONFIRMED_POSITION and position.kind == "head_position"
    assert UnconfirmedLens(LEFT, "wrist_left", "cam_x").kind == "lens"


def test_the_listing_names_each_file_to_confirm_and_confirming_stamps_it_and_clears_the_warning(tmp_path):
    rig = _whole_station(tmp_path, unstamped=(LEFT, RIGHT))
    client = rig.client()
    station_id = _station_in_use(client)
    client.put(f"/api/stations/{station_id}", json={"camera_labels": {"cam_b": "J2"}}, headers=AUTH)
    assignment = client.get("/api/stations").json()["assignment"]
    assert assignment["unconfirmed"] == [
        {
            "file": LEFT,
            "role": "wrist_left",
            "camera": "cam_b",
            "ask": "Confirming says that left_wrist_camera_intrinsics.json was made with the camera now in the "
            "left wrist role. If unsure, calibrate the lens again instead",
            "kind": "lens",
        },
        {
            "file": RIGHT,
            "role": "wrist_right",
            "camera": "cam_c",
            "ask": "Confirming says that right_wrist_camera_intrinsics.json was made with the camera now in the "
            "right wrist role. If unsure, calibrate the lens again instead",
            "kind": "lens",
        },
    ]
    assert assignment["lens_notes"][0] == UNCONFIRMED_LEFT and len(assignment["lens_notes"]) == 2
    assert _item(rig.calibration, THREE).status == WARN
    before, rotations = (rig.calibration / LEFT).read_bytes(), rig.rotations
    confirmed = client.post("/api/camera-roles/confirm-lens", json=_pairs((LEFT, "cam_b")), headers=AUTH)
    assert confirmed.status_code == 200
    after = confirmed.json()["assignment"]
    assert after["moved"] == [
        "left_wrist_camera_intrinsics.json is confirmed as the lens of camera 'cam_b' (port label 'J2')"
    ]
    assert [lens["file"] for lens in after["unconfirmed"]] == [RIGHT]
    # The file is the same record with the camera it now names; what it was is in the history; and the batch
    # ended, since an open session holds the file as it was.
    assert json.loads((rig.calibration / LEFT).read_text()) == {**json.loads(before), "camera": "cam_b"}
    assert before in [path.read_bytes() for path in (rig.calibration / "history").rglob(f"*_{LEFT}")]
    assert rig.rotations == rotations + 1
    # The other one, and the checklist says nothing more.
    assert _item(rig.calibration, THREE).status == WARN
    client.post("/api/camera-roles/confirm-lens", json=_pairs((RIGHT, "cam_c")), headers=AUTH)
    assert _item(rig.calibration, THREE).status == PASS
    assert client.get("/api/stations").json()["assignment"]["unconfirmed"] == []
    assert _hashes(tmp_path / "recordings") == rig.outside


def test_several_files_the_head_position_among_them_are_confirmed_by_one_request(tmp_path):
    rig = _whole_station(tmp_path, unstamped=(HEAD, LEFT, RIGHT, HEAD_EXTRINSICS))
    client = rig.client()
    _station_in_use(client)
    listed = client.get("/api/stations").json()["assignment"]["unconfirmed"]
    assert [(lens["file"], lens["kind"], lens["camera"]) for lens in listed] == [
        (HEAD, "lens", "cam_a"),
        (HEAD_EXTRINSICS, "head_position", "cam_a"),
        (LEFT, "lens", "cam_b"),
        (RIGHT, "lens", "cam_c"),
    ]
    position = (rig.calibration / HEAD_EXTRINSICS).read_bytes()
    body = _pairs((RIGHT, "cam_c"), (HEAD_EXTRINSICS, "cam_a"), (HEAD, "cam_a"), (LEFT, "cam_b"))
    confirmed = client.post("/api/camera-roles/confirm-lens", json=body, headers=AUTH)
    assert confirmed.json()["assignment"]["moved"] == [
        "right_wrist_camera_intrinsics.json is confirmed as the lens of camera 'cam_c'",
        "head_camera_extrinsics.json is confirmed as the head position of camera 'cam_a'",
        "head_camera_intrinsics.json is confirmed as the lens of camera 'cam_a'",
        "left_wrist_camera_intrinsics.json is confirmed as the lens of camera 'cam_b'",
    ]
    assert rig.stamps() == THREE and rig.stamp(HEAD_EXTRINSICS) == "cam_a"
    assert position in [path.read_bytes() for path in (rig.calibration / "history").rglob("*extrinsics.json")]
    assert confirmed.json()["assignment"]["unconfirmed"] == []


@pytest.mark.parametrize(
    "files",
    [
        None,
        [],
        "left_wrist_camera_intrinsics.json",
        [5],
        # The form before a confirmation named its camera: a bare file name.
        [LEFT],
        [{"file": LEFT}],
        [{"camera": "cam_b"}],
        [{"file": LEFT, "camera": 5}],
        [{"file": 5, "camera": "cam_b"}],
        [{"file": HEAD, "camera": "cam_a"}],
        [{"file": LEFT, "camera": "cam_b"}, {"file": LEFT, "camera": "cam_b"}],
        [{"file": LEFT, "camera": "cam_b"}, {"file": "../x.json", "camera": "cam_b"}],
        [{"file": LEFT, "camera": "cam_b"}, {"file": HEAD_EXTRINSICS, "camera": "cam_a"}],
        [{"file": WRIST_OFFSETS, "camera": "cam_b"}],
    ],
)
def test_only_files_that_wait_to_be_confirmed_are_confirmed_and_one_wrong_entry_confirms_none(tmp_path, files):
    rig = _whole_station(tmp_path, unstamped=(LEFT,))
    client = rig.client()
    _station_in_use(client)
    before, rotations = _hashes(rig.calibration), rig.rotations
    refused = client.post("/api/camera-roles/confirm-lens", json={"files": files}, headers=AUTH)
    assert (refused.status_code, refused.json()) == (400, {"detail": NOT_WAITING})
    assert NOT_WAITING == (
        "files must name calibration files that wait to be confirmed, each with the camera it is confirmed for"
    )
    assert _hashes(rig.calibration) == before and rig.rotations == rotations


def test_a_confirmation_for_a_camera_that_no_longer_fills_the_files_role_confirms_nothing(tmp_path):
    rig = _whole_station(tmp_path, unstamped=(LEFT, RIGHT, HEAD_EXTRINSICS))
    client = rig.client()
    station_id = _station_in_use(client)
    # One page looked: the left wrist's file would be confirmed as cam_b's.
    looked = client.get("/api/stations", headers=AUTH).json()["assignment"]["unconfirmed"]
    assert [(lens["file"], lens["camera"]) for lens in looked] == [
        (HEAD_EXTRINSICS, "cam_a"),
        (LEFT, "cam_b"),
        (RIGHT, "cam_c"),
    ]
    # Another page gives the left wrist to a camera that has no file and answers that the file under that role
    # stays: nothing is in the way. The right wrist's file still waits, for cam_c.
    other = client.put(
        f"/api/stations/{station_id}",
        json={"camera_roles": {**THREE, "wrist_left": "cam_d"}, "unnamed": {LEFT: "stay"}},
        headers=AUTH,
    )
    assert other.status_code == 200
    before, rotations = _hashes(rig.calibration), rig.rotations
    # The first page presses Confirm for what it was shown, with a file that still waits and one named for a
    # camera that is no longer the one in the role.
    stale = client.post(
        "/api/camera-roles/confirm-lens", json=_pairs((RIGHT, "cam_b"), (HEAD_EXTRINSICS, "cam_a")), headers=AUTH
    )
    assert (stale.status_code, stale.json()) == (
        400,
        {
            "detail": "right_wrist_camera_intrinsics.json was shown as the lens of 'cam_b', and 'cam_c' fills the "
            "right wrist role now; nothing was confirmed"
        },
    )
    position = client.post("/api/camera-roles/confirm-lens", json=_pairs((HEAD_EXTRINSICS, "cam_x")), headers=AUTH)
    assert position.json() == {
        "detail": "head_camera_extrinsics.json was shown as the head position of 'cam_x', and 'cam_a' fills the "
        "head role now; nothing was confirmed"
    }
    # Whole or not at all: the file that was named rightly is not confirmed either, and no batch ended.
    assert _hashes(rig.calibration) == before and rig.rotations == rotations
    # A camera name of any length is not repeated whole.
    long = client.post("/api/camera-roles/confirm-lens", json=_pairs((RIGHT, "c" * 5000)), headers=AUTH)
    assert len(long.json()["detail"]) < 300


def test_a_confirmation_pressed_after_the_wrists_were_exchanged_cannot_stamp_the_other_camera(tmp_path):
    # Files under the wrists' roles that are nobody's lens yet: the roles were first assigned with them there.
    rig = _whole_station(tmp_path)
    client = rig.client()
    station_id = _station_in_use(client, ONE)
    rig.lens(LEFT, None)
    rig.lens(RIGHT, None)
    client.put(f"/api/stations/{station_id}", json={"camera_roles": THREE}, headers=AUTH)
    looked = client.get("/api/stations", headers=AUTH).json()["assignment"]["unconfirmed"]
    assert [(lens["file"], lens["camera"]) for lens in looked] == [(LEFT, "cam_b"), (RIGHT, "cam_c")]
    before = _hashes(rig.calibration)
    # Another page exchanges the wrists and answers that each file stays: it is left as it is, with no camera
    # in it, and now waits for the other camera. The stale press was shown the first one, and stamps nothing.
    stays = {LEFT: "stay", RIGHT: "stay"}
    swapped = client.put(
        f"/api/stations/{station_id}", json={"camera_roles": SWAP, "unnamed": stays}, headers=AUTH
    )
    assert swapped.status_code == 200 and _hashes(rig.calibration) == before
    waiting = swapped.json()["assignment"]["unconfirmed"]
    assert [(lens["file"], lens["camera"]) for lens in waiting] == [(LEFT, "cam_c"), (RIGHT, "cam_b")]
    press = client.post("/api/camera-roles/confirm-lens", json=_pairs((LEFT, "cam_b")), headers=AUTH)
    assert (press.status_code, press.json()) == (
        400,
        {
            "detail": "left_wrist_camera_intrinsics.json was shown as the lens of 'cam_b', and 'cam_c' fills the "
            "left wrist role now; nothing was confirmed"
        },
    )
    assert _hashes(rig.calibration) == before


def test_a_confirmation_needs_the_token_and_one_that_cannot_be_written_changes_nothing(tmp_path, monkeypatch):
    rig = _whole_station(tmp_path, unstamped=(LEFT,))
    client = rig.client()
    _station_in_use(client)
    assert client.post("/api/camera-roles/confirm-lens", json=_pairs((LEFT, "cam_b"))).status_code == 403
    before = _hashes(rig.calibration)

    def failing(path, content):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cm, "_write_staged", failing)
    refused = client.post("/api/camera-roles/confirm-lens", json=_pairs((LEFT, "cam_b")), headers=AUTH)
    assert (refused.status_code, refused.json()) == (
        400,
        {
            "detail": "left_wrist_camera_intrinsics.json could not be written (No space left on device); nothing "
            "was changed"
        },
    )
    assert _hashes(rig.calibration) == before


def test_a_request_for_several_files_whose_second_cannot_be_written_confirms_none_of_them(tmp_path, monkeypatch):
    rig = _whole_station(tmp_path, unstamped=(LEFT, RIGHT))
    client = rig.client()
    _station_in_use(client)
    before = _hashes(rig.calibration)
    real, calls = cm._write_staged, []

    def fails_on_the_second(path, content):
        calls.append(path)
        if len(calls) == 2:
            raise OSError(28, "No space left on device")
        real(path, content)

    monkeypatch.setattr(cm, "_write_staged", fails_on_the_second)
    refused = client.post(
        "/api/camera-roles/confirm-lens", json=_pairs((LEFT, "cam_b"), (RIGHT, "cam_c")), headers=AUTH
    )
    assert (refused.status_code, refused.json()) == (
        400,
        {
            "detail": "right_wrist_camera_intrinsics.json could not be written (No space left on device); nothing "
            "was changed"
        },
    )
    # "Nothing was changed" holds for the whole request: the first file still waits to be confirmed.
    assert _hashes(rig.calibration) == before
    waiting = client.get("/api/stations").json()["assignment"]["unconfirmed"]
    assert [lens["file"] for lens in waiting] == [LEFT, RIGHT]


def test_with_no_station_in_use_the_camera_setups_files_are_confirmed_for_its_cameras(tmp_path):
    rig = _whole_station(tmp_path, unstamped=(RIGHT,))
    rig.settings.update({"camera_roles": THREE}, None, None)
    client = rig.client()
    assert [lens["camera"] for lens in client.get("/api/stations").json()["assignment"]["unconfirmed"]] == [
        "cam_c"
    ]
    confirmed = client.post("/api/camera-roles/confirm-lens", json=_pairs((RIGHT, "cam_c")), headers=AUTH)
    assert confirmed.json()["assignment"]["unconfirmed"] == [] and rig.stamp(RIGHT) == "cam_c"
