# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The saved camera roles as a program reads them before the backend runs, and the rules that follow from them."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from egocap.calibration import station_store
from egocap.calibration.files import HEAD_EXTRINSICS, ROLE_INTRINSICS
from egocap_web import camera_assignment as ca
from egocap_web.operator_settings import OperatorSettingsStore
from egocap_web.stations import StationRegistry, StationStore, station_store_path

NO_ROLES = {"ego": None, "wrist_left": None, "wrist_right": None}


def _settings(tmp_path: Path) -> Path:
    return tmp_path / ".egocap" / "operator_settings.json"


def _station_in_use(settings: Path, roles: dict, labels: dict | None = None, name: str = "Bench A") -> str:
    fields = {"name": name, "camera_roles": roles, **({"camera_labels": labels} if labels else {})}
    registry = StationRegistry().added(fields)
    station_id = registry.stations[-1].station_id
    StationStore(station_store_path(settings)).save(registry.selecting(station_id))
    return station_id


def _lens(directory: Path, name: str, camera: str | None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(json.dumps({} if camera is None else {"camera": camera}))


# --- where the assignment is saved ---------------------------------------------------------------------------


def test_the_file_is_under_the_station_files_recordings_directory_as_the_backend_finds_it(tmp_path, monkeypatch):
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    station = tmp_path / "station.yaml"
    station.write_text(f"stations:\n  bench:\n    recording:\n      data_dir: {tmp_path / 'data'}\n")
    assert ca.assignment_file(station, tmp_path / "elsewhere") == tmp_path / "data/.egocap/operator_settings.json"


def test_without_a_usable_station_file_it_is_under_the_backends_own_directory(tmp_path, monkeypatch):
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    expected = tmp_path / "recordings/.egocap/operator_settings.json"
    assert ca.assignment_file(None, tmp_path) == expected
    damaged = tmp_path / "station.yaml"
    damaged.write_text("stations: [")
    assert ca.assignment_file(damaged, tmp_path) == expected


def test_a_place_named_in_the_environment_is_the_file(tmp_path, monkeypatch):
    monkeypatch.setenv("EGOCAP_OPERATOR_SETTINGS_FILE", "kept/settings.json")
    assert ca.assignment_file(None, tmp_path) == tmp_path / "kept/settings.json"


# --- reading and seeding -------------------------------------------------------------------------------------


def test_nothing_saved_assigns_nothing_and_is_the_camera_setups(tmp_path):
    saved = ca.read_assignment(_settings(tmp_path))
    assert saved.roles == NO_ROLES and saved.empty and saved.station_id is None
    assert saved.holder == "the camera setup" and saved.labels == {}


def test_the_station_in_use_holds_the_roles_and_its_port_labels(tmp_path):
    settings = _settings(tmp_path)
    station_id = _station_in_use(settings, {"ego": "cam_a", "wrist_left": "cam_b"}, {"cam_a": "J1"})
    # The camera setup is not read while a station is in use.
    OperatorSettingsStore(settings).update({"camera_roles": {"ego": "other"}}, None, None)
    saved = ca.read_assignment(settings)
    assert saved.roles == {"ego": "cam_a", "wrist_left": "cam_b", "wrist_right": None} and not saved.empty
    assert (saved.holder, saved.station_id, saved.labels) == ("station 'Bench A'", station_id, {"cam_a": "J1"})


def test_with_stations_and_none_in_use_the_camera_setup_holds_the_roles(tmp_path):
    settings = _settings(tmp_path)
    StationStore(station_store_path(settings)).save(StationRegistry().added({"name": "Bench A"}))
    OperatorSettingsStore(settings).update({"camera_roles": {"ego": "cam_a"}}, None, None)
    assert ca.read_assignment(settings).roles == {**NO_ROLES, "ego": "cam_a"}


@pytest.mark.parametrize("which", ["stations.json", "operator_settings.json"])
def test_a_damaged_file_is_unreadable_in_a_sentence_without_a_path(tmp_path, which):
    settings = _settings(tmp_path)
    settings.parent.mkdir(parents=True)
    (settings.parent / which).write_text("{")
    with pytest.raises(ca.AssignmentUnreadable) as refused:
        ca.read_assignment(settings)
    assert str(refused.value).startswith("the saved camera roles cannot be read (")
    assert str(tmp_path) not in str(refused.value)


def test_a_file_that_cannot_be_opened_is_unreadable_too(tmp_path):
    settings = _settings(tmp_path)
    # A directory where the registry file should be cannot be read as one.
    station_store_path(settings).mkdir(parents=True)
    with pytest.raises(ca.AssignmentUnreadable, match="the saved camera roles cannot be read"):
        ca.read_assignment(settings)


def test_roles_are_seeded_into_the_station_in_use(tmp_path):
    settings = _settings(tmp_path)
    _station_in_use(settings, {})
    saved = ca.write_assignment(settings, {"ego": "cam_a", "wrist_right": "cam_c"})
    assert saved.roles == {"ego": "cam_a", "wrist_left": None, "wrist_right": "cam_c"}
    assert StationStore(station_store_path(settings)).load().selected.camera_roles == saved.roles


def test_with_no_station_in_use_roles_are_seeded_into_the_camera_setup(tmp_path):
    settings = _settings(tmp_path)
    saved = ca.write_assignment(settings, {"wrist_left": "cam_b"})
    assert saved.holder == "the camera setup" and saved.roles == {**NO_ROLES, "wrist_left": "cam_b"}
    assert OperatorSettingsStore(settings).load().camera_roles == saved.roles


def test_roles_that_cannot_be_saved_are_refused_in_a_sentence(tmp_path):
    settings = _settings(tmp_path)
    with pytest.raises(ca.AssignmentUnreadable, match=r"the camera roles cannot be saved \(camera 'cam_a' cannot"):
        ca.write_assignment(settings, {"ego": "cam_a", "wrist_left": "cam_a"})
    # A file where the directory should be: nothing can be written beside it.
    blocked = tmp_path / "blocked"
    blocked.write_text("")
    with pytest.raises(ca.AssignmentUnreadable, match=r"the camera roles cannot be saved \("):
        ca.write_assignment(blocked / "operator_settings.json", {"ego": "cam_a"})


# --- the role of each bridged stream at a start ---------------------------------------------------------------


def test_each_bridged_stream_takes_the_role_assigned_to_it_and_no_other(tmp_path):
    assigned = {"ego": "cam_a", "wrist_left": "cam_b", "wrist_right": "oak"}
    assert ca.launch_roles(assigned, ["cam_b", "cam_a", "cam_c"]) == {"cam_a": "ego", "cam_b": "wrist_left"}
    assert ca.launch_roles(NO_ROLES, ["cam_a", "cam_b"]) == {}


def test_a_profiles_only_stream_is_the_head_camera_unless_the_assignment_says_otherwise():
    assert ca.launch_roles(NO_ROLES, ["head"]) == {"head": "ego"}
    assert ca.launch_roles({}, ["head"]) == {"head": "ego"}
    assert ca.launch_roles({**NO_ROLES, "wrist_left": "head"}, ["head"]) == {"head": "wrist_left"}
    # Another camera is the station's head camera: the stream is not corrected as one.
    assert ca.launch_roles({**NO_ROLES, "ego": "oak"}, ["head"]) == {}


def test_a_new_start_that_would_give_other_roles_is_said_and_one_that_would_not_is_not():
    launched = {"cam_a": "ego", "cam_b": "wrist_left", "cam_c": None}
    same = {"ego": "cam_a", "wrist_left": "cam_b", "wrist_right": None}
    assert ca.restart_note(same, launched) is None
    assert ca.restart_note({**same, "wrist_right": "cam_c"}, launched) == ca.ROLES_CHANGED
    assert ca.restart_note({**same, "wrist_left": None}, launched) == ca.ROLES_CHANGED
    # A profile's only stream that was started as the head camera by default is not a change.
    assert ca.restart_note(NO_ROLES, {"head": "ego"}) is None
    # A run that bridges nothing has nothing to start again for.
    assert ca.restart_note(same, {}) is None


def test_a_device_is_said_in_the_senders_words():
    assert ca.device_words("argus", "0") == "Argus device 0"
    assert ca.device_words("sipl", "2") == "SIPL pipeline 2"
    assert ca.device_words(None, "5") == "device 5"
    assert ca.device_words("argus", None) is None


# --- a role's calibration and the camera now in the role ------------------------------------------------------


def test_a_file_solved_for_another_camera_than_the_one_in_its_role_is_a_problem(tmp_path):
    _lens(tmp_path, ROLE_INTRINSICS["ego"], "cam_a")
    _lens(tmp_path, HEAD_EXTRINSICS, "cam_b")
    _lens(tmp_path, ROLE_INTRINSICS["wrist_left"], "cam_c")
    _lens(tmp_path, ROLE_INTRINSICS["wrist_right"], "cam_b")
    roles = {"ego": "cam_a", "wrist_left": "cam_b", "wrist_right": None}
    assert ca.lens_problems(tmp_path, roles) == [
        "head_camera_extrinsics.json stays: it is where camera 'cam_b' sits on the headset. Run the headset "
        "calibration again for 'cam_a' before recording; takes are held until then",
        "left_wrist_camera_intrinsics.json was solved for camera 'cam_c', and 'cam_b' fills the role now; "
        "calibrate this camera to replace it",
    ]


def test_files_that_are_missing_damaged_or_of_the_camera_in_the_role_are_no_problem(tmp_path):
    _lens(tmp_path, ROLE_INTRINSICS["ego"], "cam_a")
    (tmp_path / ROLE_INTRINSICS["wrist_left"]).write_text("{")
    roles = {"ego": "cam_a", "wrist_left": "cam_b", "wrist_right": "cam_c"}
    assert ca.lens_problems(tmp_path, roles) == [] and ca.lens_warnings(tmp_path, roles) == []


def test_a_file_that_names_no_camera_is_warned_of_with_one_camera_assigned_or_several(tmp_path):
    _lens(tmp_path, ROLE_INTRINSICS["ego"], None)
    _lens(tmp_path, HEAD_EXTRINSICS, None)
    _lens(tmp_path, ROLE_INTRINSICS["wrist_left"], "cam_b")
    _lens(tmp_path, ROLE_INTRINSICS["wrist_right"], None)
    warned = [
        "head_camera_intrinsics.json names no camera; confirm on Settings, Station that it is the lens of the "
        "camera in this role, or calibrate that camera's lens",
        "head_camera_extrinsics.json names no camera; confirm on Settings, Station that it is where the camera "
        "in the head role sits on the headset, or run the headset calibration again",
    ]
    several = {"ego": "cam_a", "wrist_left": "cam_b", "wrist_right": None}
    assert ca.lens_warnings(tmp_path, several) == warned
    assert ca.lens_problems(tmp_path, several) == []
    assert ca.lens_warnings(tmp_path, {**NO_ROLES, "ego": "cam_a"}) == warned
    # A file under a role no camera fills is nobody's to confirm.
    assert ca.lens_warnings(tmp_path, NO_ROLES) == []


def test_a_starts_roles_are_asked_about_and_saved_in_one_hold_of_the_calibration_directory(tmp_path, monkeypatch):

    settings = _settings(tmp_path)
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    held: list[bool] = []
    plan, update = ca.plan_moves_in_hold, OperatorSettingsStore.update

    def planned(*args, **kwargs):
        held.append(station_store._INSTALL_LOCK.locked())
        return plan(*args, **kwargs)

    def updated(store, *args, **kwargs):
        held.append(station_store._INSTALL_LOCK.locked())
        return update(store, *args, **kwargs)

    monkeypatch.setattr(ca, "plan_moves_in_hold", planned)
    monkeypatch.setattr(OperatorSettingsStore, "update", updated)
    saved = ca.write_assignment(settings, {"ego": "cam_a"}, calibration)
    assert saved.roles["ego"] == "cam_a" and held == [True, True]
    assert not station_store._INSTALL_LOCK.locked()
