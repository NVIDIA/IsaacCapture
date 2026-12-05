# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The real application's start: a move of lens files an earlier run left half-done is finished before anything
reads the files or the roles, and what cannot be finished holds every take."""

from __future__ import annotations

import json
import logging

import pytest
from fastapi.testclient import TestClient

from egocap.calibration import station_store
from egocap.calibration.files import ROLE_INTRINSICS
from egocap_web import app as app_module
from egocap_web import calibration_moves as cm
from tests.backend.test_role_changes import AUTH, SWAP, SWAPPED, THREE, Rig, _fail, _hashes, _station_in_use

LEFT, RIGHT = ROLE_INTRINSICS["wrist_left"], ROLE_INTRINSICS["wrist_right"]


@pytest.fixture
def station(tmp_path, monkeypatch, unused_tcp_port) -> Rig:
    """A station's files, and the environment that points the real application at them."""
    rig = Rig(tmp_path)
    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")
    monkeypatch.setenv("EGOCAP_OPERATOR_SETTINGS_FILE", str(rig.settings.path))
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(rig.calibration))
    monkeypatch.delenv("EGOCAP_STATION_CONFIG", raising=False)
    monkeypatch.setattr(app_module, "_recording_output_root", lambda data_dir: tmp_path / "recordings")
    return rig


def _left_half_done(rig: Rig, monkeypatch) -> None:
    """The wrists of the station in use exchanged by a backend whose move stopped after its journal."""
    client = rig.client()
    station_id = _station_in_use(client)
    rename = cm._rename
    _fail(monkeypatch, "_rename")
    stopped = client.put(f"/api/stations/{station_id}", json={"camera_roles": SWAP}, headers=AUTH)
    assert stopped.status_code == 503 and cm.move_in_progress(rig.calibration) == cm.HALF_DONE
    monkeypatch.setattr(cm, "_rename", rename)


def test_a_start_finishes_a_half_done_move_before_the_station_is_read_and_the_first_listing_says_so(
    station, monkeypatch, caplog
):
    _left_half_done(station, monkeypatch)
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.calibration_moves"):
        with TestClient(app_module.app) as client:
            token = {"X-Control-Token": client.app.state.recording_context.control_token}
            # A page without the control token is not told what the start did to the files.
            assert client.get("/api/stations").json()["assignment"]["moved"] == []
            first = client.get("/api/stations", headers=token).json()
            # The roles are the ones the move was for, each file is under its camera's role, and nothing holds.
            assert first["assignment"]["moved"] == SWAPPED and first["assignment"]["half_done"] is None
            assert first["stations"][0]["camera_roles"] == SWAP and station.stamps() == SWAP
            assert client.app.state.station_service.block_reason() != cm.HALF_DONE
            assert client.get("/api/stations", headers=token).json()["assignment"]["moved"] == []
    assert cm.move_in_progress(station.calibration) is None
    said = [entry.getMessage() for entry in caplog.records]
    assert [line for line in said if line.startswith("Finished a move of lens files")] == [
        f"Finished a move of lens files that a stopped backend left half-done: {sentence}" for sentence in SWAPPED
    ]
    assert _hashes(station.root / "recordings" / "session_20260304-120000_abc123") == {
        name.split("/", 1)[1]: digest for name, digest in station.outside.items()
    }


def test_a_move_that_a_start_cannot_finish_holds_every_take_and_the_listing_and_the_log_say_so(
    station, monkeypatch, caplog
):
    _left_half_done(station, monkeypatch)
    # The staged copies are gone after the lens files had left their names: nothing holds what the journal
    # promises, and nothing can put the files back.
    for staged in station.calibration.glob(".*.role_change"):
        staged.unlink()
    before = _hashes(station.calibration)
    with caplog.at_level(logging.ERROR, logger="isaaccapture.egocap"):
        with TestClient(app_module.app) as client:
            listing = client.get("/api/stations").json()
            # The sentence says what to do, since no start can end this one.
            assert listing["assignment"]["half_done"] == cm.COPIES_LOST and listing["assignment"]["moved"] == []
            assert listing["stations"][0]["camera_roles"] == THREE
            assert client.app.state.setup_service.block_reason() == cm.COPIES_LOST
            assert client.get("/api/setup").json()["blocked_reason"] == cm.COPIES_LOST
            token = client.app.state.recording_context.control_token
            refused = client.post("/api/stations/select", json={"id": None}, headers={"X-Control-Token": token})
            assert (refused.status_code, refused.json()) == (400, {"detail": cm.COPIES_LOST})
    # The start touched nothing.
    assert _hashes(station.calibration) == before
    assert cm.standing_move(station.calibration) == cm.StandingMove(cm.COPIES_LOST, False)
    assert any(cm.COPIES_LOST in entry.getMessage() for entry in caplog.records if entry.name.endswith(".app"))
    # What the sentence says to do ends it: with the journal removed by hand the next start holds nothing for
    # a move, the roles are as they were, and each lens the move took from its name is in the history.
    (station.calibration / cm.JOURNAL_NAME).unlink()
    with TestClient(app_module.app) as client:
        listing = client.get("/api/stations").json()
        assert listing["assignment"]["half_done"] is None and listing["stations"][0]["camera_roles"] == THREE
        assert client.app.state.station_service.block_reason() != cm.COPIES_LOST
    kept = {json.loads(path.read_text())["camera"] for path in (station.calibration / "history").rglob("*.json")}
    assert kept == {"cam_b", "cam_c"} and station.stamps() == {"ego": "cam_a"}


def test_a_start_drops_a_move_that_lost_its_copies_before_any_file_changed_and_the_listing_says_so(
    station, monkeypatch, caplog
):
    client = station.client()
    station_id = _station_in_use(client)
    # Stopped right after the journal was written, by a failure the move could not take back.
    remove, keep = cm._remove, station_store.keep_copy
    _fail(monkeypatch, "_remove", only=cm.JOURNAL_NAME)
    monkeypatch.setattr(station_store, "keep_copy", lambda *args: (_ for _ in ()).throw(OSError(28, "No space")))
    stopped = client.put(f"/api/stations/{station_id}", json={"camera_roles": SWAP}, headers=AUTH)
    assert stopped.status_code == 503
    # Put back one by one: undoing everything would also undo where the application looks for its files.
    monkeypatch.setattr(station_store, "keep_copy", keep)
    monkeypatch.setattr(cm, "_remove", remove)
    for staged in station.calibration.glob(".*.role_change"):
        staged.unlink()
    assert cm.standing_move(station.calibration) == cm.StandingMove(cm.WILL_DROP, True)
    files = {name: digest for name, digest in _hashes(station.calibration).items() if name != cm.JOURNAL_NAME}
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.calibration_moves"):
        with TestClient(app_module.app) as started:
            token = {"X-Control-Token": started.app.state.recording_context.control_token}
            listing = started.get("/api/stations", headers=token).json()
            assert listing["assignment"]["moved"] == [cm.DROPPED] and listing["assignment"]["half_done"] is None
            assert listing["stations"][0]["camera_roles"] == THREE
            assert started.app.state.station_service.block_reason() is None
    # Files and roles are as before the change, and nothing of the move is left.
    assert _hashes(station.calibration) == files and station.stamps() == THREE
    assert any(entry.getMessage().startswith("Dropped a move of lens files") for entry in caplog.records)


def test_a_start_whose_journal_names_a_station_that_is_gone_ends_the_move_and_says_to_assign_again(
    station, monkeypatch
):
    _left_half_done(station, monkeypatch)
    journal = station.calibration / cm.JOURNAL_NAME
    record = json.loads(journal.read_text())
    record["roles"]["holder"] = "st_gone"
    journal.write_text(json.dumps(record))
    with TestClient(app_module.app) as client:
        token = {"X-Control-Token": client.app.state.recording_context.control_token}
        listing = client.get("/api/stations", headers=token).json()
        # The files are where the move put them, the roles as they were, and the journal is gone: the page
        # can assign the cameras again, and until then each file that names another camera says so.
        assert listing["assignment"]["moved"] == [*SWAPPED, cm.ROLES_NOT_SAVED]
        assert listing["assignment"]["half_done"] is None and listing["stations"][0]["camera_roles"] == THREE
        assert station.stamps() == SWAP and len(listing["assignment"]["lens_notes"]) == 2
        again = client.put(
            f"/api/stations/{listing['selected']}", json={"camera_roles": SWAP}, headers=token
        ).json()
        assert again["assignment"]["lens_notes"] == [] and again["assignment"]["moved"] == []
    assert cm.standing_move(station.calibration) is None


def test_a_start_removes_the_temporaries_of_a_move_that_never_reached_its_journal(station):
    stray = station.calibration / f".{RIGHT}.{'a' * 32}.role_change"
    stray.write_text("half")
    before = _hashes(station.calibration)
    with TestClient(app_module.app) as client:
        assignment = client.get("/api/stations").json()["assignment"]
        assert assignment["moved"] == [] and assignment["half_done"] is None
    assert not stray.exists()
    assert _hashes(station.calibration) == {name: digest for name, digest in before.items() if name != stray.name}


def test_the_running_application_hands_the_recorder_the_roles_in_effect_for_each_session_it_opens(
    station, monkeypatch
):
    seen: list[dict] = []
    real = app_module._recording_config_factory

    def spy(*args, **kwargs):
        seen.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(app_module, "_recording_config_factory", spy)
    station.settings.update({"camera_roles": THREE}, None, None)
    with TestClient(app_module.app) as client:
        token = {"X-Control-Token": client.app.state.recording_context.control_token}
        opening, looking = (kwargs["roles_record"] for kwargs in seen)
        (asset,) = opening()
        assert asset.name == "camera_roles.json" and not asset.required
        assert json.loads(asset.path.read_text()) == {"version": 1, "camera_roles": THREE}
        # A session opened after the roles changed states the new ones.
        saved = client.put("/api/operator-settings", json={"camera_roles": SWAP}, headers=token)
        assert saved.status_code == 200 and saved.json()["moved"] == SWAPPED
        assert json.loads(opening()[0].path.read_text())["camera_roles"] == SWAP
        # The configuration that only looks names the file and writes nothing.
        assert [(named.name, named.path.is_file()) for named in looking()] == [("camera_roles.json", False)]
