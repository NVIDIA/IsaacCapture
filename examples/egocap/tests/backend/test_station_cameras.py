# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Assigning a station's cameras: the port labels a station states, the cameras the Station tab lists, a change
that waits for a new start, and a role's calibration held against the camera now in the role."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from egocap.calibration.files import ROLE_INTRINSICS
from egocap.calibration.rectification_files import CameraStream, StreamsState
from egocap_web import station_routes
from egocap_web.camera_assignment import ROLES_CHANGED
from egocap_web.setup_checks import FAIL, PASS, WARN, CaptureFacts, checklist
from egocap_web.station_service import (
    TAKE_IN_PROGRESS,
    StationService,
    session_adapter,
    station_lens_notes,
)
from egocap_web.stations import (
    MAX_CAMERA_LABELS,
    MAX_LABEL_CHARS,
    StationError,
    StationRegistry,
    StationStore,
    parse_registry,
)

TOKEN = "token-for-tests"
AUTH = {"X-Control-Token": TOKEN}
THREE = {"ego": "cam_a", "wrist_left": "cam_b", "wrist_right": "cam_c"}
#: What the listing says of the assignment when nothing waits, nothing moved and no file needs a word.
QUIET = {
    "restart_needed": False,
    "restart_note": None,
    "lens_notes": [],
    "moved": [],
    "unconfirmed": [],
    "half_done": None,
}


def _stream(name: str, role: str | None) -> CameraStream:
    return CameraStream(name, name, role, (1280, 960), 2, (640, 480), None)


def _run(roles: dict[str, str | None], backend: str | None = "argus") -> StreamsState:
    cameras = {name: _stream(name, role) for name, role in roles.items()}
    devices = {name: str(place) for place, name in enumerate(roles)}
    return StreamsState(cameras=cameras, capture_backend=backend, devices=devices)


class _Live:
    """What the service asks of the live session, set by a test."""

    def __init__(self) -> None:
        self.offered: frozenset[str] | None = frozenset()
        self.blocked: str | None = None

    def adapter(self):
        async def rotate() -> None:
            return None

        return session_adapter(
            offered_cameras=lambda: self.offered,
            change_blocked=lambda: self.blocked,
            show_label=lambda label: None,
            rotate_batch=rotate,
            renamed=lambda previous, name: None,
        )


def _service(
    tmp_path: Path, streams: StreamsState | None = None, live: _Live | None = None, **more
) -> StationService:
    live = live or _Live()
    return StationService(
        StationStore(tmp_path / "stations.json"), live.adapter(), "Deployment", streams=streams, **more
    )


async def _in_use(service: StationService, fields: dict) -> str:
    station = await service.add({"name": "Bench A", **fields})
    await service.select(station.station_id)
    return station.station_id


# --- the port labels a station states -------------------------------------------------------------------------


def test_a_station_states_port_labels_which_are_kept_trimmed_and_written_only_when_there_are_any():
    registry = StationRegistry().added(
        {"name": "Bench A", "camera_labels": {"cam_a": "  J1 ", "cam_b": "port  B"}}
    )
    station = registry.stations[0]
    assert station.camera_labels == {"cam_a": "J1", "cam_b": "port B"}
    assert station.stored()["camera_labels"] == {"cam_a": "J1", "cam_b": "port B"}
    assert parse_registry(registry.stored()).stations[0].camera_labels == station.camera_labels
    assert "camera_labels" not in StationRegistry().added({"name": "Cart B"}).stations[0].stored()


def test_a_label_change_names_only_some_cameras_and_null_or_nothing_removes_one():
    registry = StationRegistry().added({"name": "Bench A", "camera_labels": {"cam_a": "J1", "cam_b": "J2"}})
    station_id = registry.stations[0].station_id
    changed = registry.updated(station_id, {"camera_labels": {"cam_b": None, "cam_c": "J3"}})
    assert changed.stations[0].camera_labels == {"cam_a": "J1", "cam_c": "J3"}
    assert changed.updated(station_id, {"camera_labels": {"cam_a": " "}}).stations[0].camera_labels == {
        "cam_c": "J3"
    }
    assert changed.updated(station_id, {"camera_labels": None}).stations[0].camera_labels == {
        "cam_a": "J1",
        "cam_c": "J3",
    }


@pytest.mark.parametrize(
    ("labels", "refusal"),
    [
        (["J1"], "camera_labels must be an object of camera name to label or null"),
        ({"": "J1"}, "camera_labels names a camera that is no camera name"),
        ({"c" * 65: "J1"}, "camera_labels names a camera that is no camera name"),
        ({"cam_a": 1}, "a camera label must be text or null"),
        ({"cam_a": "J" * (MAX_LABEL_CHARS + 1)}, f"a camera label is limited to {MAX_LABEL_CHARS} characters"),
        ({"cam_a": "J\x071"}, "a camera label cannot contain control characters"),
        (
            {f"cam_{n}": "J" for n in range(MAX_CAMERA_LABELS + 1)},
            f"a station holds at most {MAX_CAMERA_LABELS} camera labels",
        ),
    ],
)
def test_a_label_that_is_no_short_line_of_text_is_refused_in_a_sentence(labels, refusal):
    with pytest.raises(StationError) as refused:
        StationRegistry().added({"name": "Bench A", "camera_labels": labels})
    assert refused.value.public_message == refusal


# --- what the Station tab is told ------------------------------------------------------------------------------


async def test_every_bridged_camera_is_listed_with_its_device_and_the_role_it_was_started_with(tmp_path):
    live = _Live()
    live.offered = frozenset({"cam_a", "cam_b", "oak"})
    streams = _run({"cam_b": "wrist_left", "cam_a": "ego", "cam_c": None})
    service = _service(tmp_path, streams, live)
    described = await service.described(private=False)
    assert described["cameras"] == [
        {
            "name": "cam_b",
            "bridged": True,
            "offered": True,
            "device": "Argus device 0",
            "launched_role": "wrist_left",
        },
        {"name": "cam_a", "bridged": True, "offered": True, "device": "Argus device 1", "launched_role": "ego"},
        {"name": "cam_c", "bridged": True, "offered": False, "device": "Argus device 2", "launched_role": None},
        {"name": "oak", "bridged": False, "offered": True, "device": None, "launched_role": None},
    ]
    # No station and no camera setup, yet the run was started with roles for two streams: a saved assignment
    # gave them, and has been cleared since, so the next start would differ.
    assert described["assignment"] == {**QUIET, "restart_needed": True, "restart_note": ROLES_CHANGED}
    # A run that bridges cameras and gave a role to one at most is the configuration-free default.
    one = _service(tmp_path / "one", _run({"cam_b": None, "cam_a": "ego", "cam_c": None}), live)
    assert (await one.described(private=False))["assignment"] == QUIET


async def test_before_the_session_offers_anything_only_the_bridged_cameras_are_listed_and_none_is_offered(
    tmp_path,
):
    live = _Live()
    live.offered = None
    service = _service(tmp_path, _run({"cam_a": "ego"}, backend=None), live)
    assert (await service.described(private=False))["cameras"] == [
        {"name": "cam_a", "bridged": True, "offered": False, "device": "device 0", "launched_role": "ego"}
    ]
    assert (await _service(tmp_path / "other").described(private=False))["cameras"] == []


def _seen(name: str, received: int | None, age: float | None, subscribed: bool | None = True) -> dict:
    return {"name": name, "subscribed": subscribed, "frames_received": received, "last_frame_age_s": age}


async def test_each_listed_camera_carries_its_own_video_and_the_room_wide_facts_sit_beside_the_cameras(tmp_path):
    live = _Live()
    live.offered = frozenset({"cam_a", "cam_b", "oak"})
    room = {
        "joined": True,
        "prepared": True,
        "feeding": False,
        "stage": None,
        "waiting": None,
        "timing_problem": "the clock mapping jumped",
        "cameras": [_seen("cam_b", 0, None), _seen("cam_a", 7, 0.4), _seen("cam_gone", 1, 1.0)],
    }
    service = _service(
        tmp_path, _run({"cam_a": "ego", "cam_b": None, "cam_c": None}), live, video_readiness=lambda: room
    )
    described = await service.described(private=False)
    video = {camera["name"]: camera.get("video") for camera in described["cameras"]}
    # Matched by name, not by position: the observed order differs, a camera not observed has none and an
    # observed camera that is not listed adds nothing.
    assert video == {
        "cam_a": {"subscribed": True, "frames_received": 7, "last_frame_age_s": 0.4},
        "cam_b": {"subscribed": True, "frames_received": 0, "last_frame_age_s": None},
        "cam_c": None,
        "oak": None,
    }
    assert "video" not in next(c for c in described["cameras"] if c["name"] == "cam_c")
    assert described["video"] == {key: value for key, value in room.items() if key != "cameras"}
    assert "cameras" not in described["video"]


async def test_room_wide_facts_pass_through_when_the_source_names_no_cameras(tmp_path):
    room = {"joined": False, "prepared": False, "feeding": False, "stage": "joining", "waiting": "joining"}
    service = _service(tmp_path, _run({"cam_a": "ego"}), video_readiness=lambda: room)
    described = await service.described(private=False)
    assert described["video"] == room
    assert "video" not in described["cameras"][0]


@pytest.mark.parametrize("readiness", [None, "absent"])
async def test_without_video_readiness_the_listing_has_no_video_anywhere(tmp_path, readiness):
    more = {} if readiness == "absent" else {"video_readiness": lambda: readiness}
    service = _service(tmp_path, _run({"cam_a": "ego"}), **more)
    described = await service.described(private=False)
    assert "video" not in described and all("video" not in camera for camera in described["cameras"])
    assert described["cameras"][0]["name"] == "cam_a"


async def test_the_listing_itself_is_what_it_was_and_the_described_one_adds_each_stations_labels(tmp_path):
    service = _service(tmp_path, _run(dict.fromkeys(THREE.values())))
    await _in_use(service, {"camera_roles": THREE, "camera_labels": {"cam_a": "J1"}})
    plain = service.listing(private=True)
    assert "cameras" not in plain and "assignment" not in plain and "camera_labels" not in plain["stations"][0]
    assert (await service.described(private=True))["stations"][0]["camera_labels"] == {"cam_a": "J1"}


async def test_roles_changed_under_a_run_wait_for_a_new_start_and_hold_takes_until_then(tmp_path):
    live = _Live()
    live.offered = frozenset(THREE.values())
    service = _service(tmp_path, _run({"cam_a": "ego", "cam_b": "wrist_left", "cam_c": "wrist_right"}), live)
    station_id = await _in_use(service, {"camera_roles": THREE})
    assert service.block_reason() is None
    assert (await service.described(private=False))["assignment"]["restart_needed"] is False
    # The wrists are exchanged on the page while the run is up.
    await service.update(station_id, {"camera_roles": {"wrist_left": None}})
    await service.update(station_id, {"camera_roles": {"wrist_right": "cam_b", "wrist_left": "cam_c"}})
    assert service.block_reason() == ROLES_CHANGED
    assignment = (await service.described(private=False))["assignment"]
    assert assignment == {**QUIET, "restart_needed": True, "restart_note": ROLES_CHANGED}
    # Put back, nothing waits.
    await service.update(station_id, {"camera_roles": {"wrist_left": None}})
    await service.update(station_id, {"camera_roles": THREE})
    assert service.block_reason() is None


async def test_a_run_started_without_roles_waits_for_a_new_start_once_the_cameras_are_identified(tmp_path):
    live = _Live()
    live.offered = frozenset(THREE.values())
    service = _service(tmp_path, _run(dict.fromkeys(THREE.values())), live)
    station_id = await _in_use(service, {})
    # A station whose head camera is not assigned says that first.
    assert service.block_reason() == "station 'Bench A': no camera is assigned to the ego (head) role"
    await service.update(station_id, {"camera_roles": THREE})
    assert service.block_reason() == ROLES_CHANGED


async def test_a_station_that_is_not_in_use_makes_nothing_wait_and_none_of_its_files_is_read(tmp_path):
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    (calibration / ROLE_INTRINSICS["ego"]).write_text(json.dumps({"camera": "cam_c"}))
    service = _service(tmp_path, _run({"cam_a": "ego"}), calibration_dir=lambda: calibration)
    await service.add({"name": "Bench A", "camera_roles": {"ego": "cam_b"}})
    # The roles in effect are the camera setup's, which assigns nothing here: the station's are not asked about.
    assert (await service.described(private=False))["assignment"] == QUIET


async def test_a_one_camera_station_that_assigns_its_only_stream_nothing_is_not_held(tmp_path):
    live = _Live()
    live.offered = frozenset({"head", "oak"})
    service = _service(tmp_path, _run({"head": "ego"}), live)
    station_id = await _in_use(service, {"camera_roles": {"ego": "head"}})
    assert service.block_reason() is None
    # The station's head camera becomes one the capture server reads itself: the stream would start with no role.
    await service.update(station_id, {"camera_roles": {"ego": "oak"}})
    assert service.block_reason() == ROLES_CHANGED


async def test_the_lens_notes_of_the_station_in_use_are_read_for_its_roles_as_they_are_now(tmp_path):
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    (calibration / ROLE_INTRINSICS["ego"]).write_text(json.dumps({}))
    service = _service(tmp_path, calibration_dir=lambda: calibration)
    await _in_use(service, {"camera_roles": {"ego": "cam_a", "wrist_left": "cam_b"}})
    # Put there by hand after the roles were saved: a save would have moved it or set it aside.
    (calibration / ROLE_INTRINSICS["wrist_left"]).write_text(json.dumps({"camera": "cam_c"}))
    notes = [
        "left_wrist_camera_intrinsics.json was solved for camera 'cam_c', and 'cam_b' fills the role now; "
        "calibrate this camera to replace it",
        "head_camera_intrinsics.json names no camera; confirm on Settings, Station that it is the lens of the "
        "camera in this role, or calibrate that camera's lens",
    ]
    assert (await service.described(private=False))["assignment"]["lens_notes"] == notes
    assert station_lens_notes(calibration, service.roles_in_effect()) == notes


# --- the routes ------------------------------------------------------------------------------------------------


def _client(tmp_path: Path, streams: StreamsState, live: _Live) -> TestClient:
    small = FastAPI()
    small.include_router(station_routes.router)
    small.state.station_service = _service(tmp_path, streams, live)
    small.state.station_uptime = object()
    small.state.recording_context = SimpleNamespace(control_token=TOKEN)
    return TestClient(small)


def test_the_routes_answer_with_the_cameras_the_labels_and_the_assignment(tmp_path):
    live = _Live()
    live.offered = frozenset(THREE.values())
    client = _client(tmp_path, _run(dict.fromkeys(THREE.values())), live)
    opened = client.get("/api/stations").json()
    assert [camera["name"] for camera in opened["cameras"]] == ["cam_a", "cam_b", "cam_c"]
    assert opened["assignment"] == QUIET
    added = client.post("/api/stations", json={"name": "Bench A"}, headers=AUTH).json()
    station_id = added["stations"][0]["id"]
    assert added["stations"][0]["camera_labels"] == {}
    client.post("/api/stations/select", json={"id": station_id}, headers=AUTH)
    saved = client.put(
        f"/api/stations/{station_id}", json={"camera_roles": THREE, "camera_labels": {"cam_a": "J1"}}, headers=AUTH
    ).json()
    assert saved["stations"][0]["camera_roles"] == THREE
    assert saved["stations"][0]["camera_labels"] == {"cam_a": "J1"}
    assert saved["assignment"]["restart_needed"] is True and saved["assignment"]["restart_note"] == ROLES_CHANGED
    removed = client.delete(f"/api/stations/{station_id}", headers=AUTH).json()
    assert removed["stations"] == [] and removed["assignment"]["restart_needed"] is False


def test_a_role_given_to_two_cameras_a_long_label_and_a_change_during_a_take_are_refused_in_a_sentence(tmp_path):
    live = _Live()
    client = _client(tmp_path, _run(dict.fromkeys(THREE.values())), live)
    station_id = client.post("/api/stations", json={"name": "Bench A"}, headers=AUTH).json()["stations"][0]["id"]
    client.post("/api/stations/select", json={"id": station_id}, headers=AUTH)
    twice = client.put(
        f"/api/stations/{station_id}", json={"camera_roles": {"ego": "cam_a", "wrist_left": "cam_a"}}, headers=AUTH
    )
    assert (twice.status_code, twice.json()) == (
        400,
        {"detail": "camera 'cam_a' cannot fill both ego and wrist_left"},
    )
    long = client.put(f"/api/stations/{station_id}", json={"camera_labels": {"cam_a": "J" * 25}}, headers=AUTH)
    assert (long.status_code, long.json()) == (400, {"detail": "a camera label is limited to 24 characters"})
    live.blocked = TAKE_IN_PROGRESS
    during = client.put(f"/api/stations/{station_id}", json={"camera_roles": THREE}, headers=AUTH)
    assert (during.status_code, during.json()) == (400, {"detail": TAKE_IN_PROGRESS})
    assert client.get("/api/stations").json()["stations"][0]["camera_roles"] == dict.fromkeys(THREE)


# --- the checklist ---------------------------------------------------------------------------------------------


def _calibration_item(tmp_path: Path, roles: dict, *, required: bool = False):
    facts = CaptureFacts(running=True)
    items = checklist(
        facts,
        roles,
        calibration_dir=tmp_path,
        output_root=tmp_path,
        free_bytes=lambda path: 10**12,
        require_calibration=required,
    )
    return next(item for item in items if item.id == "calibration")


def test_another_cameras_lens_under_a_roles_name_fails_the_checklist_whether_or_not_files_are_required(tmp_path):
    (tmp_path / ROLE_INTRINSICS["ego"]).write_text(json.dumps({"camera": "cam_b"}))
    (tmp_path / "head_camera_extrinsics.json").write_text(json.dumps({"camera": "cam_a", "pose_source": "openxr"}))
    item = _calibration_item(tmp_path, {"ego": "cam_a", "wrist_left": None, "wrist_right": None})
    assert item.status == FAIL
    assert item.detail == (
        "head_camera_intrinsics.json was solved for camera 'cam_b', and 'cam_a' fills the role now; calibrate "
        "this camera to replace it"
    )


def test_a_lens_of_the_camera_in_the_role_passes_and_a_missing_one_still_only_warns(tmp_path):
    (tmp_path / ROLE_INTRINSICS["ego"]).write_text(json.dumps({"camera": "cam_a"}))
    roles = {"ego": "cam_a", "wrist_left": None, "wrist_right": None}
    missing = _calibration_item(tmp_path, roles)
    assert (missing.status, missing.detail) == (WARN, "missing: head_camera_extrinsics.json")
    (tmp_path / "head_camera_extrinsics.json").write_text(json.dumps({"camera": "cam_a", "pose_source": "openxr"}))
    assert _calibration_item(tmp_path, roles).status == PASS
