# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The gloves' HTTP routes, first against a service that only records what it is asked, then as part of the whole
application: the production CaptureServer with mock acquisition and the scripted stand-in for the glove maker's
calibration worker, the real recorder, and the real station checklist, with more than one page sending commands
under different operator names. No real glove is involved anywhere.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from capture_server.client import CaptureClient
from egocap.core.data_root import GLOVE_CALIBRATION_DIR_ENV
from egocap.recording.episode_layout import CALIBRATION_RECORD, MANIFEST_DIR
from egocap_web import app as app_module
from egocap_web import glove_pairs as pairs
from egocap_web import glove_service as service
from egocap_web.app import app as real_app
from egocap_web.glove_routes import router
from egocap_web.glove_service import GloveRefusal
from egocap_web.recording_command import parse_recording_command
from egocap_web.setup_checks import CaptureFacts, DeviceFact
from egocap_web.setup_service import SetupService
from egocap_web.station_uptime import DOWN, READY, RECORDING
from recording_service import RecordingPhase
from tests.backend.glove_rig import StationThread, write_pair
from tests.backend.real_room import HEAD_STREAM, feed_the_room, livekit_room  # noqa: F401

TOKEN = "the-control-token"
AUTH = {"X-Control-Token": TOKEN}
STATE = {"uses_gloves": True, "in_use": "Blake"}
TAKE = "finish the take being recorded first"


@pytest.fixture(autouse=True)
def capture_settled_as_soon_as_it_runs(monkeypatch):
    """Have capture count as settled the moment it runs again, so a test that changes operators does not wait
    the seconds a station does; the tests of that wait set their own."""
    monkeypatch.setattr(service, "_SETTLED_SECONDS", 0.0)


#: Each change: its route, a body, what the service is asked, and the operator its reply is the state for.
#: The first two reply for the name as the service gives it back; the last two for the one the page names.
CHANGES = [
    ("/api/gloves/operator", {"operator": "Alex  Kim"}, ("look_up", "Alex  Kim"), "Alex_Kim"),
    ("/api/gloves/calibration", {"operator": "Alex  Kim"}, ("start_calibration", "Alex  Kim"), "Alex_Kim"),
    (
        "/api/gloves/calibration/confirm",
        {"calibration": "c1", "token": "left-0", "operator": "Sam"},
        ("confirm", "c1", "left-0"),
        "Sam",
    ),
    (
        "/api/gloves/calibration/cancel",
        {"calibration": "c1", "operator": "Sam"},
        ("cancel_calibration", "c1"),
        "Sam",
    ),
]


class _Gloves:
    """A glove service that records what it is asked, and refuses when a test tells it to."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.refusal: GloveRefusal | None = None

    def state(self, shown: Any = None) -> dict[str, Any]:
        self.calls.append(("state", shown))
        return {**STATE, "operator": shown}

    def watched(self, run_id: Any) -> None:
        self.calls.append(("watched", run_id))

    async def _asked(self, *call: Any) -> None:
        self.calls.append(call)
        if self.refusal is not None:
            raise self.refusal

    async def look_up(self, raw: Any) -> str:
        await self._asked("look_up", raw)
        return "_".join(raw.split())

    async def start_calibration(self, raw: Any) -> str:
        await self._asked("start_calibration", raw)
        return "_".join(raw.split())

    async def confirm(self, run_id: Any, token: Any) -> None:
        await self._asked("confirm", run_id, token)

    async def cancel_calibration(self, run_id: Any) -> None:
        await self._asked("cancel_calibration", run_id)


def _client(started: bool = True) -> tuple[TestClient, _Gloves]:
    small = FastAPI()
    small.include_router(router)
    gloves = _Gloves()
    if started:
        small.state.gloves = gloves
        small.state.recording_context = type("Context", (), {"control_token": TOKEN})()
    return TestClient(small), gloves


def test_the_state_is_read_with_the_token_for_the_operator_and_the_calibration_the_page_names():
    client, gloves = _client()
    read = client.get("/api/gloves?operator=Sam&watch=c1", headers=AUTH)
    assert (read.status_code, read.headers["cache-control"]) == (200, "no-store")
    assert read.json() == {**STATE, "operator": "Sam"}
    assert gloves.calls == [("watched", "c1"), ("state", "Sam")]
    # A page that names neither is shown the operator in use, and keeps no calibration going.
    assert client.get("/api/gloves", headers=AUTH).json() == {**STATE, "operator": None}
    assert gloves.calls[-2:] == [("watched", None), ("state", None)]


@pytest.mark.parametrize(("path", "body", "call", "shown"), CHANGES)
def test_each_change_is_passed_to_the_service_and_answered_with_the_state_for_the_pages_operator(
    path, body, call, shown
):
    client, gloves = _client()
    changed = client.post(path, json=body, headers=AUTH)
    assert (changed.status_code, changed.headers["cache-control"]) == (200, "no-store")
    assert changed.json() == {**STATE, "operator": shown}
    assert gloves.calls == [call, ("state", shown)]


@pytest.mark.parametrize(("path", "body", "call", "shown"), CHANGES)
def test_a_refusal_is_answered_with_its_status_its_sentence_and_the_state_for_the_operator_the_page_named(
    path, body, call, shown
):
    client, gloves = _client()
    gloves.refusal = GloveRefusal(409, TAKE)
    refused = client.post(path, json=body, headers=AUTH)
    assert (refused.status_code, refused.headers["cache-control"]) == (409, "no-store")
    # Nothing came back from the service, so the state is for the name as the page sent it.
    assert refused.json() == {"detail": TAKE, "gloves": {**STATE, "operator": body["operator"]}}
    assert gloves.calls == [call, ("state", body["operator"])]


@pytest.mark.parametrize("refused", [False, True])
def test_a_step_or_a_cancel_from_a_page_that_names_no_operator_is_answered_for_the_operator_in_use(refused):
    for path, body, call, _ in CHANGES[2:]:
        client, gloves = _client()
        gloves.refusal = GloveRefusal(409, service.RUN_ENDED) if refused else None
        unnamed = {key: value for key, value in body.items() if key != "operator"}
        answer = client.post(path, json=unnamed, headers=AUTH).json()
        assert (answer["gloves"] if refused else answer) == {**STATE, "operator": None}
        assert gloves.calls == [call, ("state", None)]


def test_nothing_is_read_or_changed_without_the_runs_control_token():
    client, gloves = _client()
    for headers in ({}, {"X-Control-Token": "wrong"}):
        read = client.get("/api/gloves?operator=Alex&watch=c1", headers=headers)
        assert (read.status_code, read.json()) == (403, {"detail": "control token rejected"})
        for path, body, _, _ in CHANGES:
            changed = client.post(path, json=body, headers=headers)
            assert (changed.status_code, changed.json()) == (403, {"detail": "control token rejected"}), path
    # Not the state, not who is in use, not even that a calibration is asked after.
    assert gloves.calls == []
    # The token is also accepted in the body, as the other routes of a change accept it.
    assert (
        client.post("/api/gloves/operator", json={"operator": "Alex", "control_token": TOKEN}).status_code == 200
    )
    assert gloves.calls == [("look_up", "Alex"), ("state", "Alex")]


def test_a_body_that_is_not_a_small_json_object_is_refused_before_the_service_is_asked():
    client, gloves = _client()
    for path, _, _, _ in CHANGES:
        assert client.post(path, content=b"not json", headers=AUTH).status_code == 400
        assert client.post(path, json=["a", "list"], headers=AUTH).status_code == 400
        assert client.post(path, json={"operator": "x" * 20_000}, headers=AUTH).status_code == 413
    assert gloves.calls == []


def test_before_the_application_has_started_every_route_says_the_gloves_are_not_available_yet():
    client, _ = _client(started=False)
    unavailable = (503, {"detail": "the gloves are not available yet"})
    read = client.get("/api/gloves", headers=AUTH)
    assert (read.status_code, read.json()) == unavailable
    for path, body, _, _ in CHANGES:
        changed = client.post(path, json=body, headers=AUTH)
        assert (changed.status_code, changed.json()) == unavailable


# --- the whole application ---------------------------------------------------------------------------------------


def _poll(predicate, *, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("condition not met within timeout")


def _station_environment(monkeypatch, tmp_path, station: StationThread) -> None:
    """A deployment with gloves and one camera, told where the capture server keeps the calibration files."""
    station_file = tmp_path / "station.yaml"
    station_file.write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("EGOCAP_STATION_CONFIG", str(station_file))
    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", station.url)
    monkeypatch.setenv("EGOCAP_CAPTURE_PLUGINS", "manus")
    monkeypatch.setenv(GLOVE_CALIBRATION_DIR_ENV, str(station.directory))
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(tmp_path / "calibration"))
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    monkeypatch.setattr(app_module, "_recording_output_root", lambda data_dir: tmp_path / "recordings")


def _raw_command(client: TestClient, operator: str, action: str, **payload: Any) -> dict[str, Any]:
    """One recording command as a page under ``operator``'s name sends it."""
    context = client.app.state.recording_context
    return {
        "request_id": "r1",
        "action": action,
        "payload": {"batch_id": context.batch_id, **payload},
        "operator_token": operator,
        "control_token": context.control_token,
    }


def _command(client: TestClient, operator: str, action: str, **payload: Any) -> tuple[str, str | None]:
    """Send one recording command as the page would, and return its outcome and reason."""
    context = client.app.state.recording_context
    answer = client.portal.call(
        context.apply, parse_recording_command(_raw_command(client, operator, action, **payload))
    )
    if action == "stop_episode":
        # What the checks made of the take is published after its stop is answered: these tests go on from it.
        client.portal.call(context.coordinator.verdicts_published)
    return answer


def _capturing(client: TestClient) -> None:
    monitor = client.app.state.monitor
    _poll(lambda: monitor.snapshot().running and monitor.preview.tracking() is not None)
    feed_the_room(client)


def _ready(client: TestClient) -> None:
    """Wait until the recording page would offer Record."""
    context = client.app.state.recording_context
    _poll(lambda: context.snapshot()["ready_to_record"])


def _press_until_admitted(client: TestClient, operator: str) -> list[str | None]:
    """Press Record as ``operator`` until the take starts; returns what the presses before were refused with."""
    refusals: list[str | None] = []
    deadline = time.monotonic() + 20.0
    while True:
        outcome, reason = _command(client, operator, "start_episode")
        if outcome == "ok":
            return refusals
        refusals.append(reason)
        assert time.monotonic() < deadline, f"the take is still refused: {refusals[-3:]}"
        time.sleep(0.02)


def _finish(client: TestClient, operator: str) -> Path:
    """Let the take being recorded run for a moment, stop it from ``operator``'s page, and return the directory
    of the session that kept it."""
    context = client.app.state.recording_context
    episode = context.snapshot()["current_episode_id"]
    time.sleep(0.4)
    assert _command(client, operator, "stop_episode", episode_id=episode) == ("ok", None)
    # The mock stack's take is generated, so the capture checks flag it bad and set it apart; it is still kept.
    assert context.last_result["disposition"] in ("KEPT", "QUARANTINED"), context.last_result
    return client.portal.call(lambda: context.coordinator.snapshot().service.session.session_path)


def _take(client: TestClient, operator: str) -> Path:
    """Record a short take as ``operator``, pressing Record until it starts, and return its session directory."""
    _ready(client)
    _press_until_admitted(client, operator)
    return _finish(client, operator)


def _gloves(client: TestClient) -> dict[str, Any]:
    """The gloves' state as a page that names no operator reads it."""
    auth = {"X-Control-Token": client.app.state.recording_context.control_token}
    return client.get("/api/gloves", headers=auth).json()


def _glove_check(client: TestClient, headers: dict[str, str] | None = None) -> dict[str, Any]:
    checks = client.get("/api/setup", headers=headers or {}).json()["checks"]
    return next(item for item in checks if item["id"] == "glove_calibration")


def _capture_session(client: TestClient) -> str | None:
    """The id of the capture session the backend holds, which changes with every restart of capture."""
    started = client.app.state.monitor.native.started
    return None if started is None else started.session_id


def _loaded_by_capture(client: TestClient) -> tuple[str | None, str | None]:
    """The calibration files the running capture session was started with, as the capture server echoes them."""
    plugin = client.app.state.monitor.native.started.effective_config.plugins[0]
    return plugin.left_calibration, plugin.right_calibration


def _uptime(client: TestClient) -> tuple[str, str, str | None]:
    """What the uptime log would be told of the station now."""
    state = client.app.state
    return app_module._station_state(
        state.recording_context.coordinator,
        state.recording_context,
        state.station_service,
        state.gloves,
        state.setup_service,
    )


def _names_nobody(text: str | None) -> bool:
    """Whether a sentence or a reply names no operator of these tests and no calibration file."""
    return text is not None and not any(word in text for word in ("Alex", "Sam", "Blake", ".mcal"))


def _copies(session: Path) -> dict[str, bytes | None]:
    """The glove calibration a session kept, per hand; None for a hand it kept no file for."""
    copies = {side: session / pairs.ARCHIVE_NAMES[side] for side in pairs.SIDES}
    return {side: copy.read_bytes() if copy.exists() else None for side, copy in copies.items()}


class _HeldStarts:
    """Holds every capture start the backend asks for while ``held`` is set: a capture stack that takes a while
    to come up, as a real one does, so that what is said meanwhile can be read."""

    def __init__(self, monkeypatch) -> None:
        self.held = False
        real = CaptureClient.start

        async def start(client: CaptureClient, **kwargs: Any) -> None:
            while self.held:
                await asyncio.sleep(0.01)
            await real(client, **kwargs)

        monkeypatch.setattr(CaptureClient, "start", start)


def test_the_application_loads_the_pair_of_the_operator_whose_take_is_asked_for_and_names_nobody_without_the_token(
    monkeypatch, unused_tcp_port, tmp_path
):
    station = StationThread(tmp_path, monkeypatch, unused_tcp_port, livekit_streams=(HEAD_STREAM,))
    write_pair(station.directory, "Alex", b"alex left calibration", b"alex right calibration")
    _station_environment(monkeypatch, tmp_path, station)
    starts = _HeldStarts(monkeypatch)
    try:
        with TestClient(real_app) as client:
            context = client.app.state.recording_context
            auth = {"X-Control-Token": context.control_token}
            _capturing(client)
            first = _capture_session(client)
            # Nobody has asked for a take: no operator is in use, no file is loaded, and the checklist says
            # that a take brings the calibration in, to a page with the token and to one without alike.
            assert _gloves(client)["problem"] == pairs.NO_OPERATOR
            _poll(lambda: _glove_check(client)["detail"] == pairs.NO_OPERATOR)
            assert (_glove_check(client)["status"], _glove_check(client, auth)["detail"]) == (
                "warn",
                pairs.NO_OPERATOR,
            )

            # A page that says who its operator is has the pair looked up and shown. Nothing is loaded for it.
            said = client.post("/api/gloves/operator", json={"operator": "Alex"}, headers=auth)
            assert said.status_code == 200, said.json()
            shown = said.json()
            assert (shown["operator"], shown["in_use"], shown["current"], shown["found"]) == (
                "Alex",
                None,
                False,
                True,
            )
            assert shown["expected"] == {"left": "Alex_left.mcal", "right": "Alex_right.mcal"}
            assert (shown["loaded"], shown["can_save"]) == (None, True)
            assert _capture_session(client) == first

            # Alex's take is what has capture load Alex's files. While capture restarts for it the take is
            # refused, and what is said of it, to any page, names nobody.
            context.coordinator.set_task("Pour water.")
            _ready(client)
            batch = context.batch_id
            starts.held = True
            assert _command(client, "Alex", "start_episode") == ("rejected", service.RESTARTING_WITH)
            status = client.get("/api/capture-status")
            assert status.json()["error_message"] == service.RESTARTING_WITH and _names_nobody(status.text)
            assert context.snapshot()["not_ready_reason"] == service.RESTARTING_WITH
            # A station changing operators is in use, not down.
            assert _uptime(client) == (client.app.state.station_service.label(), READY, None)
            starts.held = False
            refusals = _press_until_admitted(client, "Alex")
            assert all(_names_nobody(reason) for reason in refusals), refusals
            # No session was open yet, so there was no batch to end: the take's own session copies the files.
            assert _capture_session(client) != first and context.batch_id == batch
            assert _loaded_by_capture(client) == ("Alex_left.mcal", "Alex_right.mcal")
            assert (_gloves(client)["in_use"], _gloves(client)["problem"]) == ("Alex", None)

            # The take's session keeps a copy of both files, with the other calibration files and their hashes.
            session = _finish(client, "Alex")
            assert _copies(session) == {"left": b"alex left calibration", "right": b"alex right calibration"}
            record = json.loads((session / MANIFEST_DIR / CALIBRATION_RECORD).read_text())
            assert record[pairs.ARCHIVE_NAMES["left"]] == hashlib.sha256(b"alex left calibration").hexdigest()
            assert record[pairs.ARCHIVE_NAMES["right"]] == hashlib.sha256(b"alex right calibration").hexdigest()

            # The checklist, read without a token, says the pair is loaded and not whose it is or what the files
            # are called; a page with the token is told.
            _poll(lambda: _glove_check(client)["status"] == "pass")
            assert _glove_check(client)["detail"] == service.PUBLIC_LOADED
            assert _glove_check(client, auth)["detail"] == "for Alex: Alex_left.mcal and Alex_right.mcal"
            assert _names_nobody(client.get("/api/setup").text)

            # Sam has no pair: Sam's take has capture restarted without files, which ends the batch the copy
            # belongs to. Again the take is refused while that lasts, in words that name nobody.
            batch, with_alex = context.batch_id, _capture_session(client)
            starts.held = True
            assert _command(client, "Sam", "start_episode") == ("rejected", service.RESTARTING_WITHOUT)
            assert _names_nobody(client.get("/api/capture-status").text)
            starts.held = False
            assert all(_names_nobody(reason) for reason in _press_until_admitted(client, "Sam"))
            assert _capture_session(client) != with_alex and context.batch_id != batch
            assert _loaded_by_capture(client) == (None, None)
            # Sam's session declares the same two names and records that the gloves had no file.
            sams = _finish(client, "Sam")
            assert sams != session and _copies(sams) == {"left": None, "right": None}
            sams_record = json.loads((sams / MANIFEST_DIR / CALIBRATION_RECORD).read_text())
            assert [sams_record[name] for name in pairs.ARCHIVE_NAMES.values()] == [None, None]

            # The missing pair is advisory until the station requires calibration; then it is a failed check.
            missing = pairs.NO_PAIR.format(operator="Sam")
            _poll(lambda: _glove_check(client)["detail"] == pairs.PUBLIC_PROBLEM)
            assert _glove_check(client)["status"] == "warn" and _glove_check(client, auth)["detail"] == missing
            assert _names_nobody(client.get("/api/setup").text)
            required = client.put("/api/operator-settings", json={"require_calibration": True}, headers=auth)
            assert required.status_code == 200
            assert _glove_check(client)["status"] == "fail" and _glove_check(client, auth)["detail"] == missing

            # Back to Alex: the first Record is refused while capture restarts, a later one is admitted, in a
            # batch of its own whose session holds Alex's files.
            batch, without = context.batch_id, _capture_session(client)
            starts.held = True
            assert _command(client, "Alex", "start_episode") == ("rejected", service.RESTARTING_WITH)
            starts.held = False
            _press_until_admitted(client, "Alex")
            assert _capture_session(client) != without and context.batch_id != batch
            again = _finish(client, "Alex")
            assert again not in (session, sams)
            again_record = json.loads((again / MANIFEST_DIR / CALIBRATION_RECORD).read_text())
            assert (
                again_record[pairs.ARCHIVE_NAMES["left"]] == hashlib.sha256(b"alex left calibration").hexdigest()
            )
    finally:
        station.stop()


def test_what_a_page_under_another_name_does_restarts_nothing_ends_no_batch_and_changes_nobody(
    monkeypatch, unused_tcp_port, tmp_path
):
    station = StationThread(tmp_path, monkeypatch, unused_tcp_port, livekit_streams=(HEAD_STREAM,))
    write_pair(station.directory, "Alex", b"alex left calibration", b"alex right calibration")
    # Sam has a pair too, so making Sam the operator in use would restart capture.
    write_pair(station.directory, "Sam", b"sam left calibration", b"sam right calibration")
    _station_environment(monkeypatch, tmp_path, station)
    try:
        with TestClient(real_app) as client:
            context = client.app.state.recording_context
            auth = {"X-Control-Token": context.control_token}
            _capturing(client)
            context.coordinator.set_task("Pour water.")
            _take(client, "Alex")
            capture, batch = _capture_session(client), context.batch_id
            assert context.saved_count + context.quarantined_count == 1

            def untouched(saved: int) -> None:
                state = _gloves(client)
                assert (state["in_use"], state["loaded"]) == (
                    "Alex",
                    {"left": "Alex_left.mcal", "right": "Alex_right.mcal"},
                )
                assert (
                    _capture_session(client),
                    context.batch_id,
                    context.saved_count + context.quarantined_count,
                ) == (capture, batch, saved)

            # A second page, where another name is remembered, edits the task text.
            assert _command(client, "Sam", "set_task", task="Pour water slowly.") == ("ok", None)
            untouched(1)
            # It stops the take Alex is recording: the take is kept as any other, and nothing follows it.
            assert _command(client, "Alex", "start_episode") == ("ok", None)
            episode = context.snapshot()["current_episode_id"]
            time.sleep(0.4)
            assert _command(client, "Sam", "stop_episode", episode_id=episode) == ("ok", None)
            assert context.last_result["disposition"] in ("KEPT", "QUARANTINED")
            untouched(2)
            # It discards one.
            assert _command(client, "Alex", "start_episode") == ("ok", None)
            episode = context.snapshot()["current_episode_id"]
            assert _command(client, "Sam", "discard_episode", episode_id=episode) == ("ok", None)
            untouched(2)
            # It is opened, or its dialog is: the name it remembers is announced, and its own pair shown to it.
            said = client.post("/api/gloves/operator", json={"operator": "Sam"}, headers=auth).json()
            assert (said["operator"], said["in_use"], said["current"], said["found"]) == (
                "Sam",
                "Alex",
                False,
                True,
            )
            assert said["expected"] == {"left": "Sam_left.mcal", "right": "Sam_right.mcal"}
            assert said["loaded"] == {"left": "Alex_left.mcal", "right": "Alex_right.mcal"}
            untouched(2)
            # Nothing follows a moment later either, when the backend's own duty has had its turn.
            time.sleep(1.3)
            untouched(2)
            # It starts a new batch: the batch ends because that was asked, and capture and the operator in use
            # stay as they are.
            assert _command(client, "Sam", "new_batch") == ("ok", None)
            assert context.batch_id != batch and _capture_session(client) == capture
            assert _gloves(client)["in_use"] == "Alex"
            # Alex, who never left, records the next take at the first press, with Alex's own files.
            _ready(client)
            assert _command(client, "Alex", "start_episode") == ("ok", None)
            session = _finish(client, "Alex")
            assert _copies(session) == {"left": b"alex left calibration", "right": b"alex right calibration"}
            assert _capture_session(client) == capture
    finally:
        station.stop()


def test_capture_that_has_only_just_come_back_for_one_operator_is_not_taken_away_by_another_operators_record(
    monkeypatch, unused_tcp_port, tmp_path
):
    station = StationThread(tmp_path, monkeypatch, unused_tcp_port, livekit_streams=(HEAD_STREAM,))
    write_pair(station.directory, "Alex", b"alex left calibration", b"alex right calibration")
    write_pair(station.directory, "Sam", b"sam left calibration", b"sam right calibration")
    _station_environment(monkeypatch, tmp_path, station)
    # Capture that came back for one operator stays that operator's for as long as this test lasts.
    monkeypatch.setattr(service, "_SETTLED_SECONDS", 3600.0)
    try:
        with TestClient(real_app) as client:
            context = client.app.state.recording_context
            _capturing(client)
            context.coordinator.set_task("Pour water.")
            # Alex's take has capture restarted for Alex's pair, and is recorded.
            _take(client, "Alex")
            capture, batch = _capture_session(client), context.batch_id
            # Sam, at another page, presses Record right after, again and again.
            _ready(client)
            for _ in range(5):
                assert _command(client, "Sam", "start_episode") == ("rejected", service.ONLY_JUST_BACK)
            state = _gloves(client)
            assert (state["in_use"], state["loaded"]) == (
                "Alex",
                {"left": "Alex_left.mcal", "right": "Alex_right.mcal"},
            )
            assert (_capture_session(client), context.batch_id) == (capture, batch)
            assert _names_nobody(service.ONLY_JUST_BACK)
            # Alex, for whom capture came back, records the next take at the first press.
            assert _command(client, "Alex", "start_episode") == ("ok", None)
            again = _finish(client, "Alex")
            assert _copies(again) == {"left": b"alex left calibration", "right": b"alex right calibration"}
            # Once capture has run for a while, Sam's press has it restarted for Sam's pair, as at any time.
            monkeypatch.setattr(service, "_SETTLED_SECONDS", 0.0)
            _ready(client)
            refusals = _press_until_admitted(client, "Sam")
            assert refusals and all(_names_nobody(reason) for reason in refusals), refusals
            assert _loaded_by_capture(client) == ("Sam_left.mcal", "Sam_right.mcal")
            sams = _finish(client, "Sam")
            assert _copies(sams) == {"left": b"sam left calibration", "right": b"sam right calibration"}
    finally:
        station.stop()


def test_where_nobody_has_calibration_files_the_first_record_after_each_change_of_name_is_admitted(
    monkeypatch, unused_tcp_port, tmp_path
):
    station = StationThread(tmp_path, monkeypatch, unused_tcp_port, livekit_streams=(HEAD_STREAM,))
    _station_environment(monkeypatch, tmp_path, station)
    try:
        with TestClient(real_app) as client:
            context = client.app.state.recording_context
            _capturing(client)
            context.coordinator.set_task("Pour water.")
            capture, batch = _capture_session(client), context.batch_id
            for operator in ("Alex", "Sam", "Alex", "Blake"):
                _ready(client)
                # Nothing has to change for this operator, so nothing holds the take: not even once.
                assert _command(client, operator, "start_episode") == ("ok", None), operator
                assert _gloves(client)["in_use"] == operator
                episode = context.snapshot()["current_episode_id"]
                assert _command(client, operator, "discard_episode", episode_id=episode) == ("ok", None)
            assert (_capture_session(client), context.batch_id) == (capture, batch)
            assert _gloves(client)["loaded"] is None
    finally:
        station.stop()


def test_a_station_in_use_that_requires_calibration_never_admits_an_operator_without_a_pair_and_leaves_no_dead_end(
    monkeypatch, unused_tcp_port, tmp_path
):
    station = StationThread(tmp_path, monkeypatch, unused_tcp_port, livekit_streams=(HEAD_STREAM,))
    write_pair(station.directory, "Alex", b"alex left calibration", b"alex right calibration")
    _station_environment(monkeypatch, tmp_path, station)
    try:
        with TestClient(real_app) as client:
            context = client.app.state.recording_context
            auth = {"X-Control-Token": context.control_token}
            monitor = client.app.state.monitor
            _capturing(client)
            bench = {"name": "Bench A", "camera_roles": {"ego": "head_human_camera"}}
            added = client.post("/api/stations", json=bench, headers=auth).json()["stations"][0]["id"]
            client.post("/api/stations/select", json={"id": added}, headers=auth)
            client.put("/api/operator-settings", json={"require_calibration": True}, headers=auth)
            _poll(lambda: _gloves(client)["required"] is True)
            context.coordinator.set_task("Pour water.")
            _ready(client)
            missing = pairs.NO_PAIR.format(operator="Sam")

            # Sam has no pair, and so cannot record here: the gate itself answers, in Sam's own sentence, from
            # the first press on, and Sam is not made the operator in use.
            capture = _capture_session(client)
            for _ in range(5):
                assert _command(client, "Sam", "start_episode") == ("rejected", missing)
            assert _capture_session(client) == capture and context.snapshot()["episode_phase"] == "IDLE"
            assert _gloves(client)["in_use"] is None
            # Sam's own page is shown why. The checklist speaks of the operator in use, of whom there is
            # none, and is not what holds the take.
            sams = client.get("/api/gloves?operator=Sam", headers=auth).json()
            assert (sams["operator"], sams["problem"]) == ("Sam", missing)
            _poll(lambda: _glove_check(client)["status"] == "fail")
            assert _glove_check(client)["detail"] == pairs.NO_OPERATOR
            assert client.get("/api/setup").json()["blocked_reason"] is None

            # Alex, who has a pair, records right after: the failed item of a moment ago is no dead end.
            session = _take(client, "Alex")
            assert _copies(session) == {"left": b"alex left calibration", "right": b"alex right calibration"}

            # Sam again, now with Alex's files loaded. However often and however fast Sam presses, past the
            # checklist's next look, no take starts, and nothing is restarted or ended for takes that are
            # refused all the same: capture and the batch stay Alex's.
            capture, batch = _capture_session(client), context.batch_id
            reasons: list[str | None] = []
            pressed_until = time.monotonic() + 2.5
            while time.monotonic() < pressed_until:
                outcome, reason = _command(client, "Sam", "start_episode")
                assert outcome == "rejected", reasons
                reasons.append(reason)
                time.sleep(0.02)
            # Every refusal is the gate's own sentence, never the checklist's.
            assert set(reasons) == {missing}
            assert (_capture_session(client), context.batch_id) == (capture, batch)
            assert monitor.snapshot().running
            assert _loaded_by_capture(client) == ("Alex_left.mcal", "Alex_right.mcal")
            state = _gloves(client)
            assert (state["required"], state["in_use"], state["problem"]) == (True, "Alex", None)

            # And Alex records right after again, at the first press, in the batch that was open.
            _ready(client)
            assert _command(client, "Alex", "start_episode") == ("ok", None)
            again = _finish(client, "Alex")
            assert again == session and context.batch_id == batch
            assert _copies(again) == {"left": b"alex left calibration", "right": b"alex right calibration"}
    finally:
        station.stop()


def test_where_calibration_is_required_a_record_right_after_a_loaded_file_vanished_is_refused_without_a_path(
    monkeypatch, unused_tcp_port, tmp_path
):
    station = StationThread(tmp_path, monkeypatch, unused_tcp_port, livekit_streams=(HEAD_STREAM,))
    write_pair(station.directory, "Alex", b"alex left calibration", b"alex right calibration")
    _station_environment(monkeypatch, tmp_path, station)
    try:
        with TestClient(real_app) as client:
            context = client.app.state.recording_context
            auth = {"X-Control-Token": context.control_token}
            _capturing(client)
            client.put("/api/operator-settings", json={"require_calibration": True}, headers=auth)
            _poll(lambda: _gloves(client)["required"] is True)
            context.coordinator.set_task("Pour water.")
            _take(client, "Alex")
            # A new batch: the next take opens a session, and a session copies the files it requires.
            assert _command(client, "Alex", "new_batch") == ("ok", None)
            _ready(client)
            (station.directory / "Alex_left.mcal").unlink()
            outcome, reason = _command(client, "Alex", "start_episode")
            # Refused by the gloves' own look at the folder, before the recorder could refuse with a directory:
            # capture, which runs with files the folder no longer holds, is restarted.
            assert (outcome, reason) == ("rejected", service.FILES_CHANGED)
            assert context.snapshot()["episode_phase"] == "IDLE"
            # However often Record is pressed, no take starts without the pair, and no refusal names a folder.
            refusals = [reason]
            pressed_until = time.monotonic() + 2.0
            while time.monotonic() < pressed_until:
                outcome, reason = _command(client, "Alex", "start_episode")
                assert outcome == "rejected", refusals
                refusals.append(reason)
                time.sleep(0.05)
            assert not any("/" in reason or str(tmp_path) in reason for reason in refusals), set(refusals)
            missing = pairs.ONE_SIDE.format(have="right", operator="Alex", missing="Alex_left.mcal")
            assert refusals[-1] == missing and _loaded_by_capture(client) == (None, None)
            # The file is put back and the page has the files looked for again: the take starts.
            (station.directory / "Alex_left.mcal").write_bytes(b"alex left calibration")
            looked = client.post("/api/gloves/operator", json={"operator": "Alex"}, headers=auth)
            assert (looked.status_code, looked.json()["found"]) == (200, True)
            _press_until_admitted(client, "Alex")
            session = _finish(client, "Alex")
            assert _copies(session) == {"left": b"alex left calibration", "right": b"alex right calibration"}
    finally:
        station.stop()


def test_at_a_station_without_gloves_a_record_and_a_calibration_start_in_the_same_turn_never_cross(
    monkeypatch, unused_tcp_port, tmp_path
):
    station = StationThread(tmp_path, monkeypatch, unused_tcp_port, livekit_streams=(HEAD_STREAM,))
    _station_environment(monkeypatch, tmp_path, station)
    monkeypatch.delenv("EGOCAP_CAPTURE_PLUGINS")
    try:
        with TestClient(real_app) as client:
            state = client.app.state
            context, gloves, monitor = state.recording_context, state.gloves, state.monitor
            auth = {"X-Control-Token": context.control_token}
            _capturing(client)
            context.coordinator.set_task("Pour water.")
            _ready(client)
            capture = _capture_session(client)

            async def both_at_once() -> list[Any]:
                record = parse_recording_command(_raw_command(client, "Alex", "start_episode"))
                # The calibration is asked for first and looks at its folder; the take is admitted meanwhile.
                return await asyncio.gather(
                    gloves.start_calibration("Alex"), context.apply(record), return_exceptions=True
                )

            started, recorded = client.portal.call(both_at_once)
            # The take came first, so capture is not given up under it: the calibration is refused in the
            # take's words, and the take is recorded and kept.
            assert recorded == ("ok", None)
            assert isinstance(started, GloveRefusal) and (started.status, started.detail) == (409, TAKE)
            assert _gloves(client)["calibration"] is None
            _finish(client, "Alex")
            assert _capture_session(client) == capture and monitor.snapshot().running

            async def one_after_the_other() -> tuple[str, str | None]:
                await gloves.start_calibration("Alex")
                # The calibration's own task has not had a turn: capture still runs when the take is asked for.
                record = parse_recording_command(_raw_command(client, "Alex", "start_episode"))
                return await context.apply(record)

            _ready(client)
            # The calibration came first, so the take is refused, in the gloves' words and before any storage
            # is opened for it: never "start was superseded while storage was opening".
            assert client.portal.call(one_after_the_other) == ("rejected", service.CALIBRATING)
            assert context.snapshot()["episode_phase"] == "IDLE"
            assert client.portal.call(context.coordinator.pending_episodes) == ()
            run = _gloves(client)["calibration"]
            assert run["active"]
            _poll(lambda: _capture_session(client) is None)
            assert _command(client, "Alex", "start_episode") == ("rejected", service.CALIBRATING)
            cancelled = client.post(
                "/api/gloves/calibration/cancel", json={"calibration": run["id"]}, headers=auth
            )
            assert cancelled.status_code == 200
            _poll(lambda: _gloves(client)["calibration"]["capture_back"])
            _take(client, "Alex")
    finally:
        station.stop()


def test_the_application_runs_a_guided_calibration_holds_takes_meanwhile_and_never_starts_one_under_a_take(
    monkeypatch, unused_tcp_port, tmp_path
):
    station = StationThread(tmp_path, monkeypatch, unused_tcp_port, livekit_streams=(HEAD_STREAM,))
    _station_environment(monkeypatch, tmp_path, station)
    try:
        with TestClient(real_app) as client:
            context = client.app.state.recording_context
            auth = {"X-Control-Token": context.control_token}
            monitor = client.app.state.monitor
            _capturing(client)
            context.coordinator.set_task("Pour water.")

            # While a take is being recorded a calibration is refused, and the take is left alone.
            _ready(client)
            assert _command(client, "Alex", "start_episode") == ("ok", None)
            episode = context.snapshot()["current_episode_id"]
            refused = client.post("/api/gloves/calibration", json={"operator": "Alex"}, headers=auth)
            assert refused.status_code == 409
            assert refused.json()["detail"] == TAKE
            assert refused.json()["gloves"]["calibration"] is None
            assert context.snapshot()["episode_phase"] == "RECORDING" and monitor.snapshot().running
            time.sleep(0.3)
            assert _command(client, "Alex", "stop_episode", episode_id=episode) == ("ok", None)
            assert context.last_result["disposition"] in ("KEPT", "QUARANTINED")
            batch = context.batch_id

            started = client.post("/api/gloves/calibration", json={"operator": "Alex"}, headers=auth)
            assert started.status_code == 200, started.json()
            assert started.json()["operator"] == "Alex"
            run = started.json()["calibration"]["id"]

            def calibration() -> dict[str, Any]:
                watched = client.get(f"/api/gloves?operator=Alex&watch={run}", headers=auth).json()
                return watched["calibration"]

            # Capture is given up: the page's status says why, Record is held with the same sentence, and a
            # take that is asked for all the same is refused.
            _poll(lambda: monitor.native.started is None)
            assert client.get("/api/capture-status").json()["error_message"] == service.CALIBRATING
            _poll(lambda: context.snapshot()["not_ready_reason"] == service.CALIBRATING)
            outcome, reason = _command(client, "Alex", "start_episode")
            assert (outcome, reason) == ("rejected", service.CALIBRATING)
            # The uptime log does not count the calibration as the station being down.
            assert _uptime(client) == (client.app.state.station_service.label(), READY, None)

            for token in ("left-0", "left-1", "right-0", "right-1"):
                _poll(lambda: (calibration()["step"] or {}).get("token") == token)  # noqa: B023
                step = calibration()["step"]
                assert step["instruction"] in ("Lay your hand flat.", "Wave your fingers.")
                confirmed = client.post(
                    "/api/gloves/calibration/confirm",
                    json={"calibration": run, "token": token, "operator": "Alex"},
                    headers=auth,
                )
                assert confirmed.status_code == 200, confirmed.json()
                assert confirmed.json()["operator"] == "Alex"
            # A press that arrives for a step that is no longer waiting is refused by the capture server.
            stale = client.post(
                "/api/gloves/calibration/confirm", json={"calibration": run, "token": "left-7"}, headers=auth
            )
            assert stale.status_code == 409
            assert stale.json()["detail"] in (service.STALE_STEP, service.ENDED_FIRST, service.RUN_ENDED)

            _poll(lambda: calibration()["phase"] == "saved")
            assert calibration()["message"] == service.SAVED.format(operator="Alex")
            # Nothing of the attempt is left in the folder the capture server lists.
            assert sorted(path.name for path in station.directory.iterdir()) == [
                "Alex_left.mcal",
                "Alex_right.mcal",
            ]
            _poll(lambda: calibration()["capture_back"])
            _capturing(client)
            assert _loaded_by_capture(client) == ("Alex_left.mcal", "Alex_right.mcal")
            state = _gloves(client)
            assert state["problem"] is None and state["capture"] is None and state["capture_running"] is True
            # The batch that was open before the calibration is ended: its session never held these files.
            assert context.batch_id != batch
            _ready(client)
            assert _command(client, "Alex", "start_episode") == ("ok", None)
            session = _finish(client, "Alex")
            assert _copies(session) == {
                side: (station.directory / f"Alex_{side}.mcal").read_bytes() for side in pairs.SIDES
            }
    finally:
        station.stop()


def test_a_disk_that_fills_while_the_gloves_are_calibrated_is_logged_though_capture_is_away_for_the_gloves(
    monkeypatch, unused_tcp_port, tmp_path
):
    station = StationThread(tmp_path, monkeypatch, unused_tcp_port, livekit_streams=(HEAD_STREAM,))
    _station_environment(monkeypatch, tmp_path, station)
    try:
        with TestClient(real_app) as client:
            state = client.app.state
            auth = {"X-Control-Token": state.recording_context.control_token}
            _capturing(client)
            bench = {"name": "Bench A", "camera_roles": {"ego": "head_human_camera"}}
            added = client.post("/api/stations", json=bench, headers=auth).json()["stations"][0]["id"]
            client.post("/api/stations/select", json={"id": added}, headers=auth)
            _poll(lambda: _uptime(client) == ("Bench A", READY, None))
            started = client.post("/api/gloves/calibration", json={"operator": "Alex"}, headers=auth)
            run = started.json()["calibration"]["id"]

            def watched() -> dict[str, Any]:
                return client.get(f"/api/gloves?watch={run}", headers=auth).json()["calibration"]

            _poll(lambda: watched()["phase"] == "awaiting_step")
            # Capture is given up for the calibration. The checklist says so, as its one failed item, and the
            # station is in use for it: not down.
            _poll(
                lambda: (
                    client.get("/api/setup").json()["blocked_reason"] == f"Capture session: {service.CALIBRATING}"
                )
            )
            assert _uptime(client) == ("Bench A", READY, None)
            # The disk fills meanwhile. That does not follow from capture being away, and is logged.
            monkeypatch.setattr(state.setup_service, "_free_bytes", lambda path: 0)
            full = "Free disk space: 0.0 GB free; 10 GB needed"
            _poll(lambda: _uptime(client) == ("Bench A", DOWN, full) and watched()["active"])
            # Room again: the station counts as in use for the calibration, as before.
            monkeypatch.setattr(state.setup_service, "_free_bytes", lambda path: 10**12)
            _poll(lambda: _uptime(client) == ("Bench A", READY, None) and watched()["active"])
            cancelled = client.post("/api/gloves/calibration/cancel", json={"calibration": run}, headers=auth)
            assert cancelled.status_code == 200
            _poll(lambda: watched()["capture_back"])
            _poll(lambda: _uptime(client) == ("Bench A", READY, None))
    finally:
        station.stop()


def test_closing_the_application_during_a_calibration_cancels_it_on_the_capture_server(
    monkeypatch, unused_tcp_port, tmp_path
):
    station = StationThread(tmp_path, monkeypatch, unused_tcp_port, livekit_streams=(HEAD_STREAM,))
    _station_environment(monkeypatch, tmp_path, station)
    try:
        with TestClient(real_app) as client:
            auth = {"X-Control-Token": client.app.state.recording_context.control_token}
            _capturing(client)
            started = client.post("/api/gloves/calibration", json={"operator": "Alex"}, headers=auth)
            run = started.json()["calibration"]["id"]
            _poll(
                lambda: (
                    client.get(f"/api/gloves?watch={run}", headers=auth).json()["calibration"]["phase"]
                    == "awaiting_step"
                )
            )
        assert "cancel" in station.commands()
        assert sorted(path.name for path in station.directory.iterdir()) == []
    finally:
        station.stop()


# --- what the application puts around the service ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("phase", "episode", "operation", "blocked"),
    [
        (RecordingPhase.IDLE, False, None, None),
        (RecordingPhase.RECORDING, True, None, TAKE),
        (RecordingPhase.IDLE, False, "starting", TAKE),
        (
            RecordingPhase.RECOVERY_REQUIRED,
            True,
            None,
            "an interrupted take is waiting; recover or discard it on the recording page first",
        ),
    ],
)
def test_capture_is_never_restarted_or_given_up_under_a_take_being_recorded_or_one_that_waits(
    phase, episode, operation, blocked
):
    service_snapshot = SimpleNamespace(phase=phase, episode=SimpleNamespace(episode_id="e1") if episode else None)
    coordinator = SimpleNamespace(
        snapshot=lambda: SimpleNamespace(service=service_snapshot, active_operation=operation),
        pending_takes=lambda: (),
    )
    assert app_module._capture_change_blocked(coordinator) == blocked
    # Before any session was opened there is no take at all.
    never_opened = SimpleNamespace(snapshot=lambda: SimpleNamespace(service=None, active_operation=None))
    assert app_module._capture_change_blocked(never_opened) is None


def test_recording_readiness_gives_the_backends_own_reason_while_it_keeps_capture_from_running():
    doing: list[str | None] = [None]
    check = app_module._held_while_capture_changes(
        lambda: doing[0], lambda: (False, "tracking source not yet accepted")
    )
    assert check() == (False, "tracking source not yet accepted")
    doing[0] = service.RESTARTING_WITH
    assert check() == (False, service.RESTARTING_WITH)


def test_the_uptime_log_counts_capture_away_for_the_gloves_as_ready_and_capture_that_does_not_return_as_down():
    pausing = [True]
    gloves = SimpleNamespace(pausing_capture=lambda: pausing[0])
    missing = "Capture session: capture is not running"

    def observed(*, episode=None, phase=RecordingPhase.IDLE, blocked=None, ready=(True, None), service=gloves):
        recorder = SimpleNamespace(episode=episode, phase=phase)
        coordinator = SimpleNamespace(snapshot=lambda: SimpleNamespace(service=recorder), readiness=lambda: ready)
        context = SimpleNamespace(setup_block=lambda: blocked)
        return app_module._station_state(coordinator, context, SimpleNamespace(label=lambda: "Bench A"), service)

    # Capture is away for a calibration or an operator change. The checklist and readiness both report it
    # missing, and neither is asked: the station is in use for that, and counts as ready.
    for away in (service.CALIBRATING, service.RESTARTING_WITH, service.RESTARTING_WITHOUT, service.COMING_BACK):
        assert observed(blocked=missing, ready=(False, away)) == ("Bench A", READY, None)
    # A take, and one that was interrupted, are what they are whatever the gloves do.
    assert observed(episode=object(), phase=RecordingPhase.RECORDING) == ("Bench A", RECORDING, None)
    assert observed(episode=object(), phase=RecordingPhase.RECOVERY_REQUIRED) == (
        "Bench A",
        DOWN,
        app_module.INTERRUPTED_TAKE,
    )
    # Getting capture back keeps failing: the station is down, with the reason the checklist or readiness gives.
    pausing[0] = False
    assert observed(blocked=missing, ready=(False, service.COMING_BACK)) == ("Bench A", DOWN, missing)
    assert observed(ready=(False, service.COMING_BACK)) == ("Bench A", DOWN, service.COMING_BACK)
    assert observed() == ("Bench A", READY, None)
    # A caller that passes no glove service is answered as before.
    assert observed(ready=(False, "capture is not running"), service=None) == (
        "Bench A",
        DOWN,
        "capture is not running",
    )


async def test_while_capture_is_away_for_the_gloves_the_uptime_log_still_hears_what_does_not_follow_from_that(
    tmp_path,
):
    away = CaptureFacts(running=False, error=service.CALIBRATING)
    world = SimpleNamespace(facts=away, free=50 * 1024**3, required=False, station_problem=None, pausing=True)
    bench = SimpleNamespace(
        camera_roles={"ego": "cam_head", "wrist_left": None, "wrist_right": None}, required_devices=()
    )
    stations = SimpleNamespace(
        label=lambda: "Bench A",
        block_reason=lambda: world.station_problem,
        registry=SimpleNamespace(selected=bench),
    )
    setup = SetupService(
        facts=lambda: world.facts,
        stations=stations,
        calibration_dir=lambda: tmp_path / "calibration",
        output_root=tmp_path,
        require_calibration=lambda: world.required,
        free_bytes=lambda path: world.free,
    )
    gloves = SimpleNamespace(pausing_capture=lambda: world.pausing)
    coordinator = SimpleNamespace(
        snapshot=lambda: SimpleNamespace(service=None), readiness=lambda: (world.facts.running, world.facts.error)
    )
    context = SimpleNamespace(setup_block=setup.block_reason)

    async def logged() -> tuple[str, str, str | None]:
        """What the uptime log is told once the checklist has been judged afresh."""
        await setup.refresh()
        return app_module._station_state(coordinator, context, stations, gloves, setup)

    # Capture is given up for a calibration. The one item that says so is not a fault of the station.
    assert await logged() == ("Bench A", READY, None)
    assert setup.block_reason() == f"Capture session: {service.CALIBRATING}"
    # A disk that fills, calibration files that are missing where they are required, and a station that
    # cannot record do not follow from capture being away: each is logged as it is at any other time.
    world.free = 0
    assert await logged() == ("Bench A", DOWN, "Free disk space: 0.0 GB free; 10 GB needed")
    world.free, world.required = 50 * 1024**3, True
    missing = "Camera calibration: missing: head_camera_intrinsics.json, head_camera_extrinsics.json"
    assert await logged() == ("Bench A", DOWN, missing)
    world.required, world.station_problem = False, "the station in use cannot record"
    assert await logged() == ("Bench A", DOWN, "the station in use cannot record")
    world.station_problem = None
    # Capture is only just back: the first samples and frames take a moment, which is no fault either.
    headset = DeviceFact("Headset", True, headset=True)
    world.facts = CaptureFacts(
        running=True, tracking_fresh=False, devices=(headset,), livekit_cameras=frozenset({"cam_head"})
    )
    assert await logged() == ("Bench A", READY, None)
    # A camera that is missing is seen again once capture runs, and logged once the moment has passed.
    world.pausing = False
    assert await logged() == ("Bench A", DOWN, "Tracking data: no recent sample")
    world.facts = CaptureFacts(
        running=True,
        tracking_fresh=True,
        devices=(headset,),
        livekit_cameras=frozenset({"cam_head"}),
        livekit_blocked="no capture time",
    )
    world.pausing = True
    assert await logged() == ("Bench A", READY, None)
    world.pausing = False
    assert await logged() == ("Bench A", DOWN, "Ego (head): cam_head: no capture time")
