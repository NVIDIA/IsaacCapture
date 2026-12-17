# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The uploader inside the real application: started with it, told about takes by it, stopped with it."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import egocap_web
from egocap_web import app as app_module
from egocap_web import upload_service
from tests.backend.upload_fakes import add_take, make_session, session_name

#: What the station's own browser sends: the page says where it is open.
PAGE = {"Origin": "http://127.0.0.1:8000"}
GOOD = {
    "egocap_upload_settings": 1,
    "endpoint": "https://storage.example.com",
    "bucket": "example-bucket",
    "region": "region-1",
    "kept_folder": "kept",
    "flagged_folder": "aside",
}


def _wait(condition, seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.02)


def test_the_application_runs_the_uploader_and_tells_it_when_a_take_is_recorded(
    monkeypatch, unused_tcp_port, tmp_path
):
    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    monkeypatch.delenv("EGOCAP_STATION_CONFIG", raising=False)
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(tmp_path / "calibration"))
    output = tmp_path / "recordings"
    output.mkdir()
    add_take(make_session(output), 0, "kept")
    monkeypatch.setattr(app_module, "_recording_output_root", lambda data_dir: output)
    real_app = app_module.app
    with TestClient(real_app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 5)) as client:
        upload = real_app.state.upload
        auth = {"X-Control-Token": real_app.state.recording_context.control_token, **PAGE}
        # Its settings are this login's, outside the recordings and the calibration directory.
        store = upload._settings_store
        assert store.directory == Path(os.environ["XDG_CONFIG_HOME"]) / "egocap" / "upload"
        assert store._keep_out == (output, tmp_path / "calibration")
        assert upload._thread.is_alive()
        # The recorder asks the capture server's own report when a take starts; with no capture session yet
        # (nothing answers at the capture server's address here) neither it nor the uploader knows.
        assert real_app.state.recording_context.coordinator._capture_is_synthetic() is None
        assert upload._mock_capture is None
        told = client.get("/api/upload", headers=auth)
        assert (
            told.status_code == 200 and told.json()["state"] == "not_set_up" and told.json()["at_station"] is True
        )
        assert client.get("/api/upload").status_code == 403
        # The worker found the finished batch by itself; nothing is sent, since nothing is set up.
        _wait(lambda: client.get("/api/upload", headers=auth).json()["batches"] != [])
        # The same fact the calibration tools go by reaches the uploader within a moment.
        assert upload._recording is False
        # A take that is asked for holds it at once, with the other work in the background: not a poll later.
        # No take follows here, so the next word from the event loop lets it go again.
        real_app.state.recording_context.coordinator.on_episode_starting()
        assert upload._recording is True
        _wait(lambda: upload._recording is False)
        monkeypatch.setattr(real_app.state.calibration, "take_in_progress", lambda: "a take is being recorded")
        _wait(lambda: upload._recording is True)
        assert client.get("/api/upload", headers=auth).json()["recording"] is True
        # So does whether the batch being recorded is a practice batch, which is one nobody can hold back.
        assert upload._practice is False
        coordinator = real_app.state.recording_context.coordinator
        monkeypatch.setattr(type(coordinator), "practice", property(lambda self: True))
        _wait(lambda: upload._practice is True)
        # The day's report, which lists this station's own batches, says whether each take was uploaded.
        own = make_session(
            output, session_name(clock="100000", tail="own000"), real_app.state.station_service.label()
        )
        add_take(own, 0, "kept")
        add_take(own, 1, "discarded")
        report = client.get("/api/day-report", headers=auth).json()["report"]
        (listed,) = [session for session in report["sessions"] if session["session_id"] == own.name]
        assert [episode["upload"]["state"] for episode in listed["episodes"]] == ["waiting", "never"]
    assert not upload._thread.is_alive()
    # Uploading wrote nothing into the session, and with nothing sent it wrote no ledger either.
    assert not (output / ".egocap" / "uploads").exists()


def _arrange(case: str, config: Path) -> None:
    """Leave this run's configuration directory as the case says, before the application starts."""
    upload = config / "egocap" / "upload"

    def write(settings: str) -> None:
        upload.mkdir(parents=True, mode=0o700)
        (upload / "station-upload.json").write_text(settings)
        (upload / "station-upload.json").chmod(0o600)

    if case == "a number no file should hold":
        write(json.dumps(GOOD)[:-1] + ', "attempts": 1e999}')
    elif case == "a file too deep to parse":
        write('{"egocap_upload_settings": ' + "[" * 100000 + "]" * 100000 + "}")
    elif case == "a file where the directory should be":
        (config / "egocap").write_text("left here by something else")
    elif case == "a directory this login may not search":
        (config / "egocap").mkdir(mode=0o700)
        (config / "egocap").chmod(0)
    elif case == "a link that leads back to itself":
        (config / "egocap").mkdir()
        upload.symlink_to(upload)
    elif case == "a saved state of other types":
        write(json.dumps(GOOD))
        (upload / "state.json").write_text('{"key": "x", "hold": "y", "test": 3, "in_flight": 7, "auto": "on"}')
        (upload / "state.json").chmod(0o600)
    else:
        write(json.dumps(GOOD))


@pytest.mark.parametrize(
    ("case", "state"),
    [
        ("settings as they should be", "needs_key"),
        ("a number no file should hold", "settings_refused"),
        ("a file too deep to parse", "settings_refused"),
        ("a file where the directory should be", "settings_refused"),
        ("a directory this login may not search", "settings_refused"),
        ("a link that leads back to itself", "settings_refused"),
        ("a saved state of other types", "needs_key"),
    ],
)
def test_whatever_uploads_own_files_hold_the_application_starts_and_the_page_is_told(
    monkeypatch, unused_tcp_port, tmp_path, case, state
):
    config = tmp_path / "config"
    config.mkdir()
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    monkeypatch.delenv("EGOCAP_STATION_CONFIG", raising=False)
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(tmp_path / "calibration"))
    output = tmp_path / "recordings"
    output.mkdir()
    monkeypatch.setattr(app_module, "_recording_output_root", lambda data_dir: output)
    _arrange(case, config)
    try:
        with TestClient(app_module.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 5)) as client:
            auth = {"X-Control-Token": app_module.app.state.recording_context.control_token, **PAGE}
            # The application is up: capture answers, and so does the recording side's own status.
            assert client.get("/api/capture-status").status_code == 200
            told = client.get("/api/upload", headers=auth)
            assert told.status_code == 200 and told.json()["state"] == state
            if state == "settings_refused":
                assert told.json()["line"] == {"text": "Upload needs attention", "shape": "attention"}
                assert told.json()["actions"] == ["enter_settings"]
            # A command is answered too, with a sentence and never with a failure of the server.
            assert client.post("/api/upload/test", headers=auth, json={}).status_code in (200, 409)
    finally:
        if case == "a directory this login may not search":
            (config / "egocap").chmod(0o700)


def test_an_uploader_that_cannot_even_be_built_leaves_the_application_started(
    monkeypatch, unused_tcp_port, tmp_path, caplog
):
    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    monkeypatch.delenv("EGOCAP_STATION_CONFIG", raising=False)
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(tmp_path / "calibration"))
    output = tmp_path / "recordings"
    output.mkdir()
    monkeypatch.setattr(app_module, "_recording_output_root", lambda data_dir: output)

    def broken(*_arguments, **_named):
        raise RuntimeError("something nobody foresaw")

    monkeypatch.setattr(upload_service, "UploadService", broken)
    with TestClient(app_module.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 5)) as client:
        auth = {"X-Control-Token": app_module.app.state.recording_context.control_token, **PAGE}
        assert client.get("/api/capture-status").status_code == 200
        told = client.get("/api/upload", headers=auth).json()
        assert told["state"] == "unavailable" and told["line"]["text"] == "Upload needs attention"
        assert client.post("/api/upload/now", headers=auth, json={}).status_code == 503
        # The day's report is as it always was: it says nothing of upload, and does not fail.
        assert client.get("/api/day-report", headers=auth).status_code == 200
        # A stop of the uploader that fails does not keep the rest of the shutdown from running.
        monkeypatch.setattr(app_module.app.state.upload, "close", broken)
    assert "upload could not start (RuntimeError); recording is not affected" in caplog.text
    assert "the uploader did not stop cleanly: RuntimeError" in caplog.text


def _without(monkeypatch, *libraries: str) -> None:
    """Make the named libraries impossible to import, and the modules that need them not yet imported."""
    for library in libraries:
        for name in [name for name in sys.modules if name == library or name.startswith(f"{library}.")]:
            monkeypatch.delitem(sys.modules, name)
        monkeypatch.setitem(sys.modules, library, None)
    for module in ("upload_service", "upload_client", "upload_check"):
        monkeypatch.delitem(sys.modules, f"egocap_web.{module}")
        monkeypatch.delattr(egocap_web, module)


def test_a_computer_without_the_storage_clients_library_starts_and_says_upload_is_unavailable(
    monkeypatch, unused_tcp_port, tmp_path, caplog
):
    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    monkeypatch.delenv("EGOCAP_STATION_CONFIG", raising=False)
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(tmp_path / "calibration"))
    output = tmp_path / "recordings"
    output.mkdir()
    add_take(make_session(output), 0, "kept")
    monkeypatch.setattr(app_module, "_recording_output_root", lambda data_dir: output)
    _without(monkeypatch, "botocore")
    with TestClient(app_module.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 5)) as client:
        auth = {"X-Control-Token": app_module.app.state.recording_context.control_token, **PAGE}
        # The application started and serves everything else.
        assert client.get("/api/capture-status").status_code == 200
        assert client.get("/api/day-report", headers=auth).status_code == 200
        told = client.get("/api/upload", headers=auth)
        assert told.status_code == 200 and told.json()["state"] == "unavailable"
        assert told.json()["headline"] == "Upload could not start on this station."
        for path in ("now", "test", "pause"):
            refused = client.post(f"/api/upload/{path}", headers=auth, json={})
            assert refused.status_code == 503 and refused.json()["reason"] == "unavailable"
        assert client.put("/api/upload/settings", headers=auth, json={"settings": GOOD}).status_code == 503
    assert "upload could not start (ModuleNotFoundError); recording is not affected" in caplog.text


def test_the_application_can_be_imported_without_the_storage_clients_or_the_keychains_library():
    # In a process of its own, as a start by another route than the documented one would be: importing the
    # application, the routes and everything the page's answer is made of needs neither library.
    script = (
        "import sys\n"
        "sys.modules['botocore'] = None\n"
        "sys.modules['keyring'] = None\n"
        "import egocap_web.app, egocap_web.upload_routes, egocap_web.upload_unavailable\n"
        "from egocap_web.upload_unavailable import UnavailableUpload\n"
        "assert UnavailableUpload().describe(True)['state'] == 'unavailable'\n"
        "assert 'egocap_web.upload_client' not in sys.modules\n"
        "assert 'egocap_web.upload_service' not in sys.modules\n"
        "print('imported')\n"
    )
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(path for path in sys.path if path)}
    ran = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120, env=environment, check=False
    )
    assert ran.returncode == 0 and ran.stdout.strip() == "imported", ran.stderr[-2000:]
