# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Operator settings: the file store, the token-gated PUT, the tools registry, and the real application."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from egocap_web.app import app as real_app
from egocap_web.operator_settings import (
    CAMERA_ROLES,
    CAMERA_TYPES,
    OperatorSettings,
    OperatorSettingsError,
    OperatorSettingsStore,
    operator_settings_path,
    router,
)

TOKEN = "t" * 43
AUTH = {"X-Control-Token": TOKEN}


@dataclass
class _Context:
    control_token: str


def _client(tmp_path: Path, with_store: bool = True) -> TestClient:
    small = FastAPI()
    small.include_router(router)
    if with_store:
        small.state.operator_settings_store = OperatorSettingsStore(tmp_path / "operator_settings.json")
        small.state.recording_context = _Context(control_token=TOKEN)
    return TestClient(small)


def test_store_defaults_when_nothing_is_saved_and_round_trips_a_value(tmp_path):
    store = OperatorSettingsStore(tmp_path / "nested" / "operator_settings.json")
    assert store.load() == OperatorSettings()
    store.save(OperatorSettings(camera_type="sensing_gmsl"))
    assert store.load() == OperatorSettings(camera_type="sensing_gmsl")
    assert json.loads(store.path.read_text()) == {
        "camera_type": "sensing_gmsl",
        "camera_roles": {"ego": None, "wrist_left": None, "wrist_right": None},
        "task_file": None,
        "preselected_task": None,
        "require_calibration": False,
    }
    assert not store.path.with_name("operator_settings.json.tmp").exists()


@pytest.mark.parametrize("text", ["not json", "[1, 2]", '{"camera_type": "webcam"}'])
def test_store_rejects_an_unusable_file_instead_of_guessing(tmp_path, text):
    path = tmp_path / "operator_settings.json"
    path.write_text(text)
    with pytest.raises(OperatorSettingsError):
        OperatorSettingsStore(path).load()


def test_the_only_camera_type_a_station_is_built_with_is_the_gmsl_one():
    assert CAMERA_TYPES == ("sensing_gmsl",)


def test_a_stored_retired_camera_type_is_read_silently_as_none_and_every_other_setting_is_kept(tmp_path, caplog):
    path = tmp_path / "operator_settings.json"
    path.write_text(
        json.dumps(
            {
                "camera_type": "oak_d",
                "camera_roles": {"ego": "cam_head", "wrist_left": None, "wrist_right": "cam_right"},
                "task_file": None,
                "preselected_task": "Pour water.",
                "require_calibration": True,
            }
        )
    )
    with caplog.at_level("DEBUG"):
        loaded = OperatorSettingsStore(path).load()
    assert caplog.records == []
    assert loaded.camera_type is None
    assert loaded.camera_roles == {"ego": "cam_head", "wrist_left": None, "wrist_right": "cam_right"}
    assert (loaded.preselected_task, loaded.require_calibration) == ("Pour water.", True)


def test_a_retired_camera_type_cannot_be_submitted_and_leaves_the_saved_settings_alone(tmp_path):
    client = _client(tmp_path)
    saved = {"control_token": TOKEN, "camera_type": "sensing_gmsl", "require_calibration": True}
    assert client.put("/api/operator-settings", json=saved).status_code == 200
    refused = client.put("/api/operator-settings", json={"control_token": TOKEN, "camera_type": "oak_d"})
    assert refused.status_code == 400 and "camera_type must be one of sensing_gmsl" in refused.json()["detail"]
    kept = client.get("/api/operator-settings").json()
    assert (kept["camera_type"], kept["require_calibration"]) == ("sensing_gmsl", True)


def test_any_other_unknown_camera_type_cannot_be_submitted_and_leaves_the_saved_settings_alone(tmp_path):
    client = _client(tmp_path)
    refused = client.put("/api/operator-settings", json={"control_token": TOKEN, "camera_type": "webcam"})
    assert refused.status_code == 400 and "camera_type must be one of sensing_gmsl" in refused.json()["detail"]
    assert client.get("/api/operator-settings").json()["camera_type"] is None


def test_path_is_hidden_under_the_recordings_unless_overridden(tmp_path, monkeypatch):
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    assert operator_settings_path(tmp_path) == tmp_path / ".egocap" / "operator_settings.json"
    monkeypatch.setenv("EGOCAP_OPERATOR_SETTINGS_FILE", str(tmp_path / "elsewhere.json"))
    assert operator_settings_path(tmp_path) == tmp_path / "elsewhere.json"


def test_get_reports_defaults_and_the_accepted_types(tmp_path):
    response = _client(tmp_path).get("/api/operator-settings")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {
        "camera_type": None,
        "camera_types": list(CAMERA_TYPES),
        "camera_roles": {"ego": None, "wrist_left": None, "wrist_right": None},
        "camera_labels": {},
        "roles": ["ego", "wrist_left", "wrist_right"],
        "task_file": None,
        "preselected_task": None,
        "require_calibration": False,
        # On unless someone switched it off; this small application has no aligner for it to switch.
        "auto_align": True,
        "auto_align_available": False,
    }


def test_put_changes_only_the_fields_it_names(tmp_path):
    client = _client(tmp_path)
    client.put("/api/operator-settings", json={"control_token": TOKEN, "camera_type": "sensing_gmsl"})
    tasks = client.put(
        "/api/operator-settings",
        json={"control_token": TOKEN, "task_file": "Kitchen.csv", "preselected_task": "wash_cup"},
    )
    assert tasks.status_code == 200, tasks.text
    body = tasks.json()
    assert (
        body["camera_type"] == "sensing_gmsl"
        and body["task_file"] == "Kitchen.csv"
        and body["preselected_task"] == "wash_cup"
    )
    stored = json.loads((tmp_path / "operator_settings.json").read_text())
    assert stored == {
        "camera_type": "sensing_gmsl",
        "camera_roles": {"ego": None, "wrist_left": None, "wrist_right": None},
        "task_file": "Kitchen.csv",
        "preselected_task": "wash_cup",
        "require_calibration": False,
    }
    cleared = client.put("/api/operator-settings", json={"control_token": TOKEN, "preselected_task": None})
    assert cleared.json()["preselected_task"] is None and cleared.json()["task_file"] == "Kitchen.csv"


@pytest.mark.parametrize(
    "body",
    [
        {"task_file": "../x.csv"},
        {"task_file": "notes.txt"},
        {"task_file": 3},
        {"preselected_task": ""},
        {"preselected_task": 1},
    ],
)
def test_put_rejects_a_bad_task_setting(tmp_path, body):
    response = _client(tmp_path).put("/api/operator-settings", json={"control_token": TOKEN, **body})
    assert response.status_code == 400, response.text


def test_endpoints_answer_503_before_the_store_exists(tmp_path):
    client = _client(tmp_path, with_store=False)
    assert client.get("/api/operator-settings").status_code == 503
    assert (
        client.put(
            "/api/operator-settings", json={"control_token": TOKEN, "camera_type": "sensing_gmsl"}
        ).status_code
        == 503
    )


def test_put_needs_the_control_token_before_it_looks_at_values(tmp_path):
    client = _client(tmp_path)
    for body in (
        {"camera_type": "sensing_gmsl"},
        {"control_token": "x" * 43, "camera_type": "sensing_gmsl"},
        {"control_token": TOKEN[:-1] + "!", "camera_type": "bogus"},
    ):
        response = client.put("/api/operator-settings", json=body)
        assert response.status_code == 403, body
        assert response.json() == {"detail": "control token rejected"}
    assert client.get("/api/operator-settings").json()["camera_type"] is None


def test_put_rejects_a_bad_value_or_body_with_the_reason(tmp_path):
    client = _client(tmp_path)
    bad_value = client.put("/api/operator-settings", json={"control_token": TOKEN, "camera_type": "webcam"})
    assert bad_value.status_code == 400
    assert "camera_type must be one of" in bad_value.json()["detail"]
    assert client.put("/api/operator-settings", json=[TOKEN]).status_code == 400
    assert (
        client.put(
            "/api/operator-settings", content=b"{", headers={"content-type": "application/json"}
        ).status_code
        == 400
    )


def test_put_saves_and_clears_the_camera_type(tmp_path):
    client = _client(tmp_path)
    saved = client.put("/api/operator-settings", json={"control_token": TOKEN, "camera_type": "sensing_gmsl"})
    assert saved.status_code == 200 and saved.json()["camera_type"] == "sensing_gmsl"
    assert client.get("/api/operator-settings").json()["camera_type"] == "sensing_gmsl"
    assert (tmp_path / "operator_settings.json").exists()
    cleared = client.put("/api/operator-settings", json={"control_token": TOKEN, "camera_type": None})
    assert cleared.status_code == 200 and cleared.json()["camera_type"] is None


def test_an_unusable_file_shows_defaults_so_the_form_can_repair_it(tmp_path):
    (tmp_path / "operator_settings.json").write_text("nope")
    response = _client(tmp_path).get("/api/operator-settings")
    assert response.status_code == 200
    assert response.json()["camera_type"] is None
    assert "invalid" in response.json()["warning"]


def test_the_calibration_tools_are_listed_as_launchable_for_every_camera_type(tmp_path):
    body = _client(tmp_path).get("/api/tools").json()
    assert [tool["id"] for tool in body["tools"]] == [
        "headset_calibration",
        "wrist_camera_calibration",
        "glove_calibration",
        "glove_offset",
        "rectification",
    ]
    assert [tool["name"] for tool in body["tools"]] == [
        "Headset calibration",
        "Wrist camera calibration",
        "Glove calibration",
        "Controller–glove offset",
        "Rectification",
    ]
    # The glove maker's calibration says what it costs meanwhile; the last tool saves a choice as well as
    # showing one.
    assert "the cameras and tracking pause while it runs" in body["tools"][2]["description"]
    assert "save how each camera's picture is corrected" in body["tools"][4]["description"]
    for tool in body["tools"]:
        assert tool["available"] is True and tool["unavailable_reason"] is None and tool["applies_to"] is None
        # One sentence the page shows beside the name.
        assert tool["description"].endswith(".") and tool["description"].count(". ") == 0


def test_the_head_camera_and_the_wrist_cameras_are_calibrated_from_two_entries(tmp_path):
    tools = {tool["id"]: tool for tool in _client(tmp_path).get("/api/tools").json()["tools"]}
    head, wrist = tools["headset_calibration"], tools["wrist_camera_calibration"]
    # Each entry says what it is for, and neither claims the other's cameras.
    assert "the head camera's intrinsics and its position on the headset" in head["description"]
    assert "wrist" not in head["description"]
    assert "a wrist camera's intrinsics" in wrist["description"] and "headset" not in wrist["description"]
    # Each names the camera roles it calibrates, which is what the page offers it by; every role is one of the
    # station's, and no role is calibrated from two entries.
    assert (head["camera_roles"], wrist["camera_roles"]) == (["ego"], ["wrist_left", "wrist_right"])
    assert sorted(head["camera_roles"] + wrist["camera_roles"]) == sorted(CAMERA_ROLES)
    # A tool that is not about one camera names none, and is offered whatever cameras the station has.
    assert [tools[name]["camera_roles"] for name in ("glove_calibration", "glove_offset", "rectification")] == [
        None,
        None,
        None,
    ]


def test_the_real_application_honors_the_settings_path_override(monkeypatch, unused_tcp_port, tmp_path):
    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")
    monkeypatch.setenv("EGOCAP_OPERATOR_SETTINGS_FILE", str(tmp_path / "op.json"))
    with TestClient(real_app) as client:
        assert client.get("/api/operator-settings").json()["camera_type"] is None
        # The real run's token is only printed to the backend's console, so the wrong one is all a test can send.
        assert (
            client.put(
                "/api/operator-settings", json={"control_token": TOKEN, "camera_type": "sensing_gmsl"}
            ).status_code
            == 403
        )
        assert client.get("/api/tools").status_code == 200


def test_camera_roles_start_unassigned_and_change_one_role_at_a_time(tmp_path):
    client = _client(tmp_path)
    body = client.get("/api/operator-settings").json()
    assert body["roles"] == ["ego", "wrist_left", "wrist_right"]
    assert body["camera_roles"] == {"ego": None, "wrist_left": None, "wrist_right": None}
    first = client.put("/api/operator-settings", json={"control_token": TOKEN, "camera_roles": {"ego": "Ego"}})
    assert first.status_code == 200, first.text
    assert first.json()["camera_roles"] == {"ego": "Ego", "wrist_left": None, "wrist_right": None}
    second = client.put(
        "/api/operator-settings",
        json={"control_token": TOKEN, "camera_roles": {"wrist_left": "Wrist left", "wrist_right": "Wrist right"}},
    )
    assert second.json()["camera_roles"] == {
        "ego": "Ego",
        "wrist_left": "Wrist left",
        "wrist_right": "Wrist right",
    }
    stored = json.loads((tmp_path / "operator_settings.json").read_text())
    assert stored["camera_roles"] == {"ego": "Ego", "wrist_left": "Wrist left", "wrist_right": "Wrist right"}
    # Swapping the wrists in one change is allowed: the check is on the result, not on each step.
    swapped = client.put(
        "/api/operator-settings",
        json={"control_token": TOKEN, "camera_roles": {"wrist_left": "Wrist right", "wrist_right": "Wrist left"}},
    )
    assert swapped.json()["camera_roles"]["wrist_left"] == "Wrist right"
    cleared = client.put("/api/operator-settings", json={"control_token": TOKEN, "camera_roles": {"ego": None}})
    assert cleared.json()["camera_roles"]["ego"] is None
    assert cleared.json()["camera_roles"]["wrist_left"] == "Wrist right"


@pytest.mark.parametrize(
    ("roles", "fragment"),
    [
        ({"head": "Ego"}, "unknown camera role"),
        ({"ego": ""}, "camera name or null"),
        ({"ego": 1}, "camera name or null"),
        ({"ego": "Cam", "wrist_left": "Cam"}, "cannot fill both ego and wrist_left"),
        ("Ego", "must be an object"),
    ],
)
def test_camera_roles_reject_bad_assignments_without_storing_them(tmp_path, roles, fragment):
    client = _client(tmp_path)
    response = client.put("/api/operator-settings", json={"control_token": TOKEN, "camera_roles": roles})
    assert response.status_code == 400, response.text
    assert fragment in response.json()["detail"]
    assert client.get("/api/operator-settings").json()["camera_roles"]["ego"] is None


@pytest.mark.parametrize("raw", [b"nope", b"\xff", b'{"camera_type": "unknown"}'])
def test_authenticated_put_repairs_corrupt_storage(tmp_path, raw, caplog):
    path = tmp_path / "operator_settings.json"
    path.write_bytes(raw)
    client = _client(tmp_path)
    refused = client.put("/api/operator-settings", json={"camera_type": "sensing_gmsl"})
    assert refused.status_code == 403 and path.read_bytes() == raw
    saved = client.put("/api/operator-settings", json={"control_token": TOKEN, "camera_type": "sensing_gmsl"})
    assert saved.status_code == 200
    assert OperatorSettingsStore(path).load().camera_type == "sensing_gmsl"
    assert "Replacing invalid operator settings" in caplog.text


def test_overlapping_partial_updates_preserve_both_changes(tmp_path, monkeypatch):
    import time
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    client = _client(tmp_path)
    store = client.app.state.operator_settings_store
    original = store.load

    def slow_load():
        current = original()
        time.sleep(0.03)
        return current

    monkeypatch.setattr(store, "load", slow_load)
    start = Barrier(2)

    def save(changes):
        start.wait(timeout=5)
        return client.put("/api/operator-settings", json={"control_token": TOKEN, **changes})

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(save, {"camera_type": "sensing_gmsl"})
        second = pool.submit(save, {"camera_roles": {"ego": "Head"}})
        assert first.result(timeout=5).status_code == second.result(timeout=5).status_code == 200
    saved = original()
    assert saved.camera_type == "sensing_gmsl" and saved.camera_roles["ego"] == "Head"


def test_catalog_and_preselected_task_are_checked_and_catalog_changes_clear_the_task(tmp_path):
    client = _client(tmp_path)
    root = tmp_path / "catalogs"
    root.mkdir()
    (root / "A.csv").write_text("Task Name,Task Description\nfold,Fold a towel\n")
    (root / "B.csv").write_text("Task Name,Task Description\nstack,Stack the cups\n")
    client.app.state.task_file_root = root
    for changes in (
        {"task_file": "Missing.csv"},
        {"preselected_task": "fold"},
        {"task_file": "A.csv", "preselected_task": "unknown"},
    ):
        response = client.put("/api/operator-settings", json={"control_token": TOKEN, **changes})
        assert response.status_code == 400
    saved = client.put(
        "/api/operator-settings", json={"control_token": TOKEN, "task_file": "A.csv", "preselected_task": "fold"}
    )
    assert saved.status_code == 200
    switched = client.put("/api/operator-settings", json={"control_token": TOKEN, "task_file": "B.csv"})
    assert switched.status_code == 200 and switched.json()["preselected_task"] is None


def test_failed_replace_preserves_saved_settings_and_cleans_temporary_file(tmp_path, monkeypatch):
    from egocap_web import operator_settings

    store = OperatorSettingsStore(tmp_path / "settings.json")
    store.save(OperatorSettings(camera_type="sensing_gmsl"))

    def fail(*args):
        raise OSError("storage unavailable")

    monkeypatch.setattr(operator_settings.os, "replace", fail)
    with pytest.raises(OSError):
        store.save(OperatorSettings(camera_type="sensing_gmsl"))
    assert store.load().camera_type == "sensing_gmsl"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["settings.json"]


def test_real_application_uses_hidden_settings_and_catalog_storage_by_default(
    monkeypatch, unused_tcp_port, tmp_path
):
    from egocap_web import app as app_module

    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    monkeypatch.delenv("EGOCAP_STATION_CONFIG", raising=False)
    monkeypatch.setattr(app_module, "_recording_output_root", lambda data_dir: tmp_path)
    with TestClient(real_app) as client:
        token = real_app.state.recording_context.control_token
        response = client.put(
            "/api/operator-settings", json={"control_token": token, "camera_type": "sensing_gmsl"}
        )
        assert response.status_code == 200
        assert real_app.state.operator_settings_store.path == tmp_path / ".egocap" / "operator_settings.json"
        assert real_app.state.imported_task_file_root == tmp_path / ".egocap" / "taskfiles"
        assert (tmp_path / ".egocap" / "operator_settings.json").is_file()


def test_header_authenticated_update_and_oversize_do_not_mutate_storage(tmp_path):
    client = _client(tmp_path)
    headers = {"X-Control-Token": TOKEN}
    saved = client.put("/api/operator-settings", headers=headers, json={"camera_type": "sensing_gmsl"})
    assert saved.status_code == 200
    oversized = client.put("/api/operator-settings", headers=headers, json={"camera_type": "x" * (16 * 1024)})
    assert oversized.status_code == 413
    assert client.app.state.operator_settings_store.load().camera_type == "sensing_gmsl"


def test_storage_failures_are_logged_without_exposing_paths_in_responses(tmp_path, monkeypatch, caplog):
    client = _client(tmp_path)

    def fail_save(settings):
        raise OSError("permission denied at /private/station-secret/operator.json")

    monkeypatch.setattr(client.app.state.operator_settings_store, "save", fail_save)
    response = client.put(
        "/api/operator-settings", headers={"X-Control-Token": TOKEN}, json={"camera_type": "sensing_gmsl"}
    )
    assert response.status_code == 503
    assert response.json() == {"detail": "could not save operator settings"}
    assert "station-secret" not in response.text
    assert "station-secret" in caplog.text


def test_the_calibration_requirement_is_off_by_default_and_saved_like_any_other_setting(tmp_path):
    client = _client(tmp_path)
    store = client.app.state.operator_settings_store
    assert client.get("/api/operator-settings").json()["require_calibration"] is False
    assert store.calibration_required() is False
    refused = client.put("/api/operator-settings", json={"require_calibration": True})
    assert refused.status_code == 403 and store.calibration_required() is False
    saved = client.put("/api/operator-settings", json={"require_calibration": True}, headers=AUTH)
    assert saved.status_code == 200 and saved.json()["require_calibration"] is True
    assert store.calibration_required() is True
    # Another field's change leaves it as it is, and it survives a new store on the same file.
    client.put("/api/operator-settings", json={"camera_type": "sensing_gmsl"}, headers=AUTH)
    assert OperatorSettingsStore(store.path).calibration_required() is True
    assert (
        client.put("/api/operator-settings", json={"require_calibration": False}, headers=AUTH).json()[
            "require_calibration"
        ]
        is False
    )


@pytest.mark.parametrize("value", [None, "yes", 1])
def test_the_calibration_requirement_must_be_a_boolean(tmp_path, value):
    client = _client(tmp_path)
    response = client.put("/api/operator-settings", json={"require_calibration": value}, headers=AUTH)
    assert response.status_code == 400
    assert response.json() == {"detail": "require_calibration must be true or false"}
    assert not (tmp_path / "operator_settings.json").exists()


def test_a_settings_file_saved_before_the_requirement_existed_or_unreadable_does_not_require_calibration(tmp_path):
    path = tmp_path / "operator_settings.json"
    store = OperatorSettingsStore(path)
    path.write_text('{"camera_type": "sensing_gmsl"}')
    assert store.load().require_calibration is False and store.calibration_required() is False
    # A file that cannot be used must not start holding takes.
    path.write_text('{"require_calibration": "yes"}')
    assert store.calibration_required() is False
    path.unlink()
    path.mkdir()
    assert store.calibration_required() is False


def test_the_calibration_requirement_is_saved_while_a_station_is_in_use(tmp_path):
    client = _client(tmp_path)
    selected = SimpleNamespace(camera_type="sensing_gmsl", camera_roles={"ego": "cam_head"}, camera_labels={})
    client.app.state.station_service = SimpleNamespace(registry=SimpleNamespace(selected=selected))
    saved = client.put("/api/operator-settings", json={"require_calibration": True}, headers=AUTH)
    assert saved.status_code == 200 and saved.json()["require_calibration"] is True
    # The camera setup still belongs to the station.
    assert (
        client.put("/api/operator-settings", json={"camera_type": "sensing_gmsl"}, headers=AUTH).status_code == 400
    )


def test_an_answer_about_a_calibration_file_is_refused_where_nothing_asks_about_one(tmp_path):
    # An application built without the station service changes no camera role in effect, so it asks nothing.
    client = _client(tmp_path)
    refused = client.put(
        "/api/operator-settings",
        json={"camera_type": "sensing_gmsl", "unnamed": {"left_wrist_camera_intrinsics.json": "follow"}},
        headers={"X-Control-Token": TOKEN},
    )
    assert (refused.status_code, refused.json()) == (
        400,
        {"detail": "unnamed answers a change of the camera roles, and none is made here"},
    )
    assert client.get("/api/operator-settings").json()["camera_type"] is None
    # No answer is no answer, and is not a setting to store.
    saved = client.put(
        "/api/operator-settings",
        json={"camera_type": "sensing_gmsl", "unnamed": {}},
        headers={"X-Control-Token": TOKEN},
    )
    assert saved.status_code == 200 and "unnamed" not in saved.json()
    assert "unnamed" not in json.loads((tmp_path / "operator_settings.json").read_text())
