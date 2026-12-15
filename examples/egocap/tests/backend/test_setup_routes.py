# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Start-of-day route: reading the flow and the headset address, and the real application end to end."""

from __future__ import annotations

import time
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from capture_server.server import ServerConfig
from egocap_web import setup_routes
from egocap_web.app import app as real_app
from egocap_web.host_addresses import HostAddress
from egocap_web.livekit_sightings import LiveKitSightings
from egocap_web.recording_command import handle_recording_command, parse_recording_command
from egocap_web.setup_checks import GLOVE_ITEM, CaptureFacts, DeviceFact, GloveFact
from egocap_web.setup_service import SetupService
from egocap_web.station_routes import router as station_router
from egocap_web.station_service import StationService, session_adapter
from egocap_web.station_uptime import READY, RECORDING, UptimeLog
from egocap_web.stations import StationStore
from tests.backend.real_room import HEAD_STREAM, feed_the_room, livekit_room  # noqa: F401
from tests.backend.test_preview_routes import _poll_until_sync, _ServerThread

TOKEN = "t" * 43
AUTH = {"X-Control-Token": TOKEN}
BENCH = {"name": "Bench A", "camera_roles": {"ego": "cam_head"}}


@dataclass
class _Context:
    control_token: str
    saved_count: int = 0


class _World:
    """What a test can change between requests: whether the headset is connected and tracking arrives, and how
    the gloves stand at a station with gloves."""

    headset_connected = True
    tracking_fresh = True
    #: The cameras the session offers over LiveKit, by name.
    livekit_cameras: frozenset[str] = frozenset({"cam_head"})
    #: What the glove service says for the checklist, which is read without a token; None without gloves.
    glove_fact: GloveFact | None = None
    #: What it says to a request that holds the token, and how often it was asked.
    named_detail: str | None = None
    named_asked = 0

    def __init__(self) -> None:
        self.sightings = LiveKitSightings()


async def _rotate() -> None:
    """Nothing to rotate in these tests."""


def _client(tmp_path, world: _World | None = None, ready: bool = True) -> TestClient:
    world = world or _World()
    small = FastAPI()
    small.include_router(setup_routes.router)
    small.include_router(station_router)
    if not ready:
        return TestClient(small)

    def facts() -> CaptureFacts:
        return CaptureFacts(
            running=True,
            mock=True,
            tracking_fresh=world.tracking_fresh,
            devices=(DeviceFact("Headset", world.headset_connected, "disconnected", headset=True),),
            livekit_cameras=world.livekit_cameras,
            livekit_seen=world.sightings.seen(),
        )

    uptime = UptimeLog(tmp_path / "station_status")
    stations = StationService(
        StationStore(tmp_path / "stations.json"),
        session_adapter(
            offered_cameras=lambda: frozenset({"cam_head"}),
            change_blocked=lambda: None,
            show_label=lambda label: None,
            rotate_batch=_rotate,
            renamed=uptime.rename,
        ),
        "Deployment",
    )
    small.state.station_service = stations
    small.state.station_uptime = uptime
    small.state.setup_service = SetupService(
        facts=facts,
        stations=stations,
        calibration_dir=lambda: tmp_path / "calibration",
        output_root=tmp_path,
        free_bytes=lambda path: 50 * 1024**3,
        gloves=lambda: world.glove_fact,
    )

    def named_detail() -> str | None:
        world.named_asked += 1
        return world.named_detail

    # A station with gloves has a glove service; the route asks it only for what a token holder may read.
    if world.glove_fact is not None:
        small.state.gloves = SimpleNamespace(named_detail=named_detail)
    small.state.recording_context = _Context(control_token=TOKEN)
    small.state.settings = SimpleNamespace(capture=SimpleNamespace(capture_server_url="ws://127.0.0.1:8082"))
    small.state.livekit_sightings = world.sightings
    return TestClient(small)


def _use_bench(client: TestClient, **fields) -> str:
    listing = client.post("/api/stations", json={**BENCH, **fields}, headers=AUTH).json()
    bench = listing["stations"][0]["id"]
    client.post("/api/stations/select", json={"id": bench}, headers=AUTH)
    return bench


def _steps(body: dict) -> dict[str, tuple[str, str | None]]:
    return {step["id"]: (step["status"], step["detail"]) for step in body["steps"]}


def _host(monkeypatch, *addresses: str) -> list[str]:
    """Make the capture host have these addresses; returns the URLs the route asked about."""
    asked: list[str] = []

    def candidates(url: str) -> list[HostAddress]:
        asked.append(url)
        return [HostAddress(address, "wlp2s0", "wireless") for address in addresses]

    monkeypatch.setattr(setup_routes, "headset_addresses", candidates)
    return asked


def test_the_route_answers_503_until_the_application_has_started(tmp_path):
    response = _client(tmp_path, ready=False).get("/api/setup")
    assert response.status_code == 503 and response.headers["cache-control"] == "no-store"


def test_the_flow_and_the_live_checklist_are_read_openly(tmp_path, monkeypatch):
    _host(monkeypatch, "10.0.0.42")
    world = _World()
    client = _client(tmp_path, world)
    _use_bench(client)
    report = {"page": "page-a", "streams": {"cam_head": "receiving"}}
    client.post("/api/setup/livekit-preview", json=report, headers=AUTH)
    body = client.get("/api/setup").json()
    assert body["enforced"] is True and body["blocked_reason"] is None
    assert _steps(body) == {
        "station": ("done", "Bench A"),
        "devices": ("done", "all checks pass"),
        "record": ("todo", None),
        "wrap_up": ("todo", None),
    }
    assert [(item["label"], item["status"]) for item in body["checks"]] == [
        ("Headset", "pass"),
        ("Ego (head): cam_head", "pass"),
        ("Left wrist", "skip"),
        ("Right wrist", "skip"),
        ("Camera calibration", "skip"),
        ("Free disk space", "pass"),
    ]
    # Nothing is run: the next read simply shows what changed. A device's state alone is advisory.
    world.headset_connected = False
    warned = client.get("/api/setup").json()
    assert warned["blocked_reason"] is None
    assert _steps(warned)["devices"] == ("done", "Headset: disconnected; recording is not blocked")
    assert {item["status"] for item in warned["checks"]} == {"pass", "warn", "skip"}
    world.tracking_fresh = False
    held = client.get("/api/setup").json()
    assert held["blocked_reason"] == "Tracking data: no recent sample"
    assert _steps(held)["devices"] == ("attention", "Tracking data: no recent sample")
    # A batch's count alone is not a take today: it may be left from yesterday.
    client.app.state.recording_context.saved_count = 2
    assert _steps(client.get("/api/setup").json())["record"] == ("todo", None)
    uptime = client.app.state.station_uptime
    uptime.observe("Bench A", RECORDING, None)
    uptime.observe("Bench A", READY, None)
    uptime.save_report("Bench A", {})
    done = _steps(client.get("/api/setup").json())
    assert (done["record"], done["wrap_up"]) == (
        ("done", "recorded today · 2 saved in this batch"),
        ("done", "report saved"),
    )
    # A new batch restarts the count; the step stays done for the day.
    client.app.state.recording_context.saved_count = 0
    assert _steps(client.get("/api/setup").json())["record"] == ("done", "recorded today")
    assert not hasattr(client.app.state.setup_service, "run_connection_test")


def _change_station_during(client: TestClient, times: int) -> list[int]:
    """Put another station in use during the first ``times`` evaluations of a read; returns the call count."""
    setup, stations = client.app.state.setup_service, client.app.state.station_service
    refresh, calls = setup.refresh, [0]

    async def refresh_while_the_station_changes():
        calls[0] += 1
        result = await refresh()
        if calls[0] <= times:
            other = await stations.add({"name": f"Cart {calls[0]}", "camera_roles": {"ego": "cam_head"}})
            await stations.select(other.station_id)
        return result

    setup.refresh = refresh_while_the_station_changes
    return calls


def test_a_read_during_which_the_station_in_use_changed_starts_over_for_the_new_station(tmp_path, monkeypatch):
    _host(monkeypatch, "10.0.0.42")
    client = _client(tmp_path)
    _use_bench(client, headset_address="10.0.0.7")
    uptime = client.app.state.station_uptime
    uptime.observe("Bench A", RECORDING, None)
    uptime.observe("Bench A", READY, None)
    uptime.save_report("Bench A", {})
    calls = _change_station_during(client, 1)
    body = client.get("/api/setup", headers=AUTH).json()
    # Cart 1 has recorded nothing and saved no report and no address: none of Bench A's day is shown as its own.
    steps = _steps(body)
    assert calls == [2] and steps["station"] == ("done", "Cart 1")
    assert (steps["record"], steps["wrap_up"]) == (("todo", None), ("todo", None))
    assert body["headset"]["saved"] is None and body["blocked_reason"] is None


@pytest.mark.parametrize("change", ["edit", "switch_back"])
@pytest.mark.parametrize("phase", ["refresh", "headset", "day"])
def test_a_read_retries_when_the_generation_changes_with_the_same_id_and_label(
    tmp_path, monkeypatch, change, phase
):
    _host(monkeypatch, "10.0.0.42")
    client = _client(tmp_path)
    bench = _use_bench(client, headset_address="10.0.0.7")
    stations = client.app.state.station_service
    setup = client.app.state.setup_service
    calls = 0

    async def gather_and_change(*args, **kwargs):
        nonlocal calls
        calls += 1
        result = await original(*args, **kwargs)
        if calls == 1:
            if change == "edit":
                await stations.update(bench, {"headset_address": "10.0.0.42"})
            else:
                await stations.select(None)
                await stations.select(bench)
        return result

    if phase == "refresh":
        original = setup.refresh
        monkeypatch.setattr(setup, "refresh", gather_and_change)
    elif phase == "headset":
        original = setup_routes.headset_address
        monkeypatch.setattr(setup_routes, "headset_address", gather_and_change)
    else:
        original = setup_routes.asyncio.to_thread

        async def thread_call(function, *args, **kwargs):
            if function is setup_routes._day_so_far:
                return await gather_and_change(function, *args, **kwargs)
            return await original(function, *args, **kwargs)

        monkeypatch.setattr(setup_routes.asyncio, "to_thread", thread_call)

    response = client.get("/api/setup", headers=AUTH)
    assert response.status_code == 200 and calls == 2
    body = response.json()
    assert _steps(body)["station"] == ("done", "Bench A")
    assert (_steps(body)["record"], _steps(body)["wrap_up"]) == (("todo", None), ("todo", None))
    assert body["headset"]["saved"] == ("10.0.0.42" if change == "edit" else "10.0.0.7")


def test_a_read_that_never_sees_one_station_throughout_is_refused_rather_than_mixed(tmp_path, monkeypatch):
    _host(monkeypatch, "10.0.0.42")
    client = _client(tmp_path)
    _use_bench(client)
    calls = _change_station_during(client, 99)
    response = client.get("/api/setup")
    assert response.status_code == 503 and calls == [3]
    assert response.json() == {"detail": "the station in use is changing; try again"}


def test_the_headset_address_is_returned_only_with_the_token(tmp_path, monkeypatch):
    asked = _host(monkeypatch, "10.0.0.42", "192.168.1.10")
    client = _client(tmp_path)
    _use_bench(client)
    assert client.get("/api/setup").json()["headset"] is None
    assert client.get("/api/setup", headers={"X-Control-Token": "wrong"}).json()["headset"] is None
    assert client.get("/api/setup", headers=AUTH).json()["headset"] == {
        "address": "10.0.0.42",
        "saved": None,
        "changed": False,
    }
    assert set(asked) == {"ws://127.0.0.1:8082"}


def test_the_glove_check_names_the_operator_and_the_files_only_to_a_request_that_holds_the_token(
    tmp_path, monkeypatch
):
    _host(monkeypatch, "10.0.0.42")
    world = _World()
    world.glove_fact = GloveFact(None, "the operator's glove calibration is loaded")
    world.named_detail = "for Alex: Alex_left.mcal and Alex_right.mcal"
    client = _client(tmp_path, world)
    _use_bench(client)

    def checks(headers=None) -> dict[str, dict]:
        return {item["id"]: item for item in client.get("/api/setup", headers=headers or {}).json()["checks"]}

    # Read openly, or with a wrong token: that a pair is loaded, not whose it is or what the files are called.
    for headers in (None, {"X-Control-Token": "wrong"}):
        glove = checks(headers)[GLOVE_ITEM]
        assert (glove["status"], glove["detail"]) == ("pass", "the operator's glove calibration is loaded")
    assert world.named_asked == 0
    # With the token the same item says who and which files; nothing else of the checklist changes.
    public, named = checks(), checks(AUTH)
    assert named[GLOVE_ITEM] == {**public[GLOVE_ITEM], "detail": "for Alex: Alex_left.mcal and Alex_right.mcal"}
    assert {key: item for key, item in named.items() if key != GLOVE_ITEM} == {
        key: item for key, item in public.items() if key != GLOVE_ITEM
    }
    assert world.named_asked == 1
    # A problem is named in full to the token holder and in general to everybody else, with one status.
    world.glove_fact = GloveFact("the operator in use has no glove calibration that can be used")
    world.named_detail = "there is no glove calibration for Sam"
    assert (checks()[GLOVE_ITEM]["status"], checks()[GLOVE_ITEM]["detail"]) == (
        "warn",
        "the operator in use has no glove calibration that can be used",
    )
    assert (checks(AUTH)[GLOVE_ITEM]["status"], checks(AUTH)[GLOVE_ITEM]["detail"]) == (
        "warn",
        "there is no glove calibration for Sam",
    )
    # With nothing to name, the token holder reads what everybody reads.
    world.named_detail = None
    assert checks(AUTH)[GLOVE_ITEM] == checks()[GLOVE_ITEM]
    # The address a token holder is given is unaffected by any of it.
    assert client.get("/api/setup", headers=AUTH).json()["headset"]["address"] == "10.0.0.42"
    assert client.get("/api/setup").json()["headset"] is None


def test_a_remembered_address_the_host_no_longer_has_needs_attention_unless_the_headset_is_connected(
    tmp_path, monkeypatch
):
    _host(monkeypatch, "10.0.0.42")
    world = _World()
    client = _client(tmp_path, world)
    bench = _use_bench(client, headset_address="10.0.0.7")
    # A connected headset proves the address it was given works, whatever is remembered.
    connected = client.get("/api/setup", headers=AUTH).json()
    assert connected["headset"] == {"address": "10.0.0.42", "saved": "10.0.0.7", "changed": False}
    assert _steps(connected)["station"] == ("done", "Bench A")
    world.headset_connected = False
    stale = client.get("/api/setup", headers=AUTH).json()
    assert stale["headset"]["changed"] is True
    assert _steps(stale)["station"] == ("attention", "this host's address changed; update the headset")
    client.put(f"/api/stations/{bench}", json={"headset_address": "10.0.0.42"}, headers=AUTH)
    assert client.get("/api/setup", headers=AUTH).json()["headset"]["changed"] is False


def test_a_host_with_no_address_reports_none(tmp_path, monkeypatch):
    _host(monkeypatch)
    client = _client(tmp_path)
    assert client.get("/api/setup", headers=AUTH).json()["headset"] == {
        "address": None,
        "saved": None,
        "changed": False,
    }


def _ego(client: TestClient) -> tuple[str, str | None]:
    ego = next(item for item in client.get("/api/setup").json()["checks"] if item["id"] == "camera:ego")
    return ego["status"], ego["detail"]


def test_a_livekit_camera_passes_once_an_operators_page_reports_its_frames_and_warns_again_when_none_does(
    tmp_path, monkeypatch
):
    _host(monkeypatch, "192.0.2.42")
    world = _World()
    world.livekit_cameras = frozenset({"cam_head"})
    client = _client(tmp_path, world)
    _use_bench(client)
    unseen = (
        "not checked here: keep this page in view with the control token entered; "
        "the recorder checks this camera itself when a take starts"
    )
    assert _ego(client) == ("warn", unseen)
    assert client.get("/api/setup").json()["blocked_reason"] is None
    report = {"page": "page-a", "streams": {"cam_head": "receiving"}}
    answered = client.post("/api/setup/livekit-preview", json=report, headers=AUTH)
    assert (answered.status_code, answered.json(), answered.headers["cache-control"]) == (200, {}, "no-store")
    assert _ego(client) == ("pass", "frames are arriving in the preview")
    client.post(
        "/api/setup/livekit-preview", json={"page": "page-a", "streams": {"cam_head": "no_track"}}, headers=AUTH
    )
    assert _ego(client) == (
        "warn",
        "its sender is not publishing it: start the camera sender; "
        "the recorder checks this camera itself when a take starts",
    )
    # Never a hold: the recorder joins the room itself when a take starts.
    assert client.get("/api/setup").json()["blocked_reason"] is None
    # A page that stops reporting (closed, or out of view) is no longer watching the camera.
    client.post("/api/setup/livekit-preview", json=report, headers=AUTH)
    monkeypatch.setattr(world.sightings, "_monotonic", lambda: 1e9)
    assert _ego(client) == ("warn", unseen)


@pytest.mark.parametrize(
    ("body", "headers", "status", "detail"),
    [
        ({"page": "page-a", "streams": {"cam_head": "receiving"}}, {}, 403, "control token rejected"),
        (
            {"page": "page-a", "streams": {"cam_head": "receiving"}},
            {"X-Control-Token": "wrong"},
            403,
            "control token rejected",
        ),
        ({"streams": {"cam_head": "receiving"}}, AUTH, 400, "page must be a short text id"),
        (
            {"page": "page-a", "streams": {"cam_head": "live"}},
            AUTH,
            400,
            "each stream must be one of receiving, silent, no_track, not_connected",
        ),
        ({"page": "page-a", "streams": {"cam_head": "receiving"}, "padding": "x" * 9000}, AUTH, 413, None),
    ],
)
def test_a_preview_report_needs_the_token_and_a_well_formed_bounded_body_and_otherwise_changes_nothing(
    tmp_path, monkeypatch, body, headers, status, detail
):
    _host(monkeypatch, "192.0.2.42")
    world = _World()
    world.livekit_cameras = frozenset({"cam_head"})
    client = _client(tmp_path, world)
    _use_bench(client)
    refused = client.post("/api/setup/livekit-preview", json=body, headers=headers)
    assert refused.status_code == status
    assert detail is None or refused.json()["detail"] == detail
    assert world.sightings.seen() == {} and _ego(client)[0] == "warn"


def test_a_preview_report_before_the_application_has_started_is_answered_503(tmp_path):
    report = {"page": "page-a", "streams": {}}
    response = _client(tmp_path, ready=False).post("/api/setup/livekit-preview", json=report, headers=AUTH)
    assert response.status_code == 503 and response.json() == {"detail": "setup is not available yet"}


def test_a_station_with_a_missing_device_cannot_record_and_says_why(monkeypatch, unused_tcp_port, tmp_path):
    """The real application against the real CaptureServer in its mock mode."""
    from egocap_web import app as app_module

    station_file = tmp_path / "station.yaml"
    station_file.write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("EGOCAP_STATION_CONFIG", str(station_file))
    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    monkeypatch.setattr(app_module, "_recording_output_root", lambda data_dir: tmp_path)
    server = _ServerThread(unused_tcp_port, config=ServerConfig(livekit_streams=(HEAD_STREAM,)))
    try:
        with TestClient(real_app) as client:
            context = client.app.state.recording_context
            auth = {"X-Control-Token": context.control_token}
            monitor = client.app.state.monitor
            _poll_until_sync(lambda: monitor.snapshot().running and monitor.preview.tracking() is not None)
            feed_the_room(client)
            context.coordinator.set_task("Pour water.")

            def add(name: str, ego: str) -> str:
                fields = {"name": name, "camera_roles": {"ego": ego}}
                listing = client.post("/api/stations", json=fields, headers=auth).json()
                return listing["stations"][-1]["id"]

            bench, cart = add("Bench A", "head_human_camera"), add("Cart B", "cart_top_camera")

            # A station whose camera the session does not offer never reaches the recording step.
            client.post("/api/stations/select", json={"id": cart}, headers=auth)
            missing = (
                "station 'Cart B': camera 'cart_top_camera' (ego (head)) is not offered by the capture session"
            )
            assert context.snapshot()["not_ready_reason"] == missing
            held = client.get("/api/setup").json()
            assert held["blocked_reason"] == missing and _steps(held)["station"] == ("attention", missing)
            ego = next(item for item in held["checks"] if item["id"] == "camera:ego")
            assert (ego["status"], ego["detail"]) == (
                "fail",
                "camera 'cart_top_camera' is not offered by the capture session",
            )

            # The station whose devices are all present may record, with nothing to run first.
            client.post("/api/stations/select", json={"id": bench}, headers=auth)
            _poll_until_sync(lambda: client.get("/api/setup").json()["blocked_reason"] is None)
            ready = client.get("/api/setup").json()
            # No page watches the camera here; the recorder checks it when a take starts.
            assert _steps(ready)["devices"][0] == "done"
            assert {item["status"] for item in ready["checks"] if item["group"] != "system"} <= {
                "pass",
                "skip",
                "warn",
            }
            _poll_until_sync(lambda: context.snapshot()["ready_to_record"] is True)
    finally:
        server.stop()


#: A board a calibration take can be asked for; nothing here looks at one.
BOARD = {
    "charuco_squares": [8, 6],
    "square_length_m": 0.05,
    "marker_length_m": 0.0375,
    "aruco_dict": "DICT_4X4_50",
}


def _command(client, context, action: str) -> dict:
    """One recording command, sent as the page's socket handler sends it; the reply."""
    parsed = parse_recording_command(
        {
            "request_id": f"r-{time.monotonic_ns()}",
            "action": action,
            "payload": {"batch_id": context.batch_id},
            "operator_token": "alex",
            "control_token": context.control_token,
        }
    )
    return client.portal.call(handle_recording_command, parsed, context)


def test_a_station_that_requires_a_tracking_device_the_session_does_not_have_cannot_record_and_says_why(
    monkeypatch, unused_tcp_port, tmp_path
):
    """The real application against the real CaptureServer in its mock mode, which reports a headset and two
    controllers and, with no glove plugin asked for, no glove."""
    from egocap_web import app as app_module

    station_file = tmp_path / "station.yaml"
    station_file.write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("EGOCAP_STATION_CONFIG", str(station_file))
    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    monkeypatch.delenv("EGOCAP_CAPTURE_PLUGINS", raising=False)
    monkeypatch.setattr(app_module, "_recording_output_root", lambda data_dir: tmp_path)
    server = _ServerThread(unused_tcp_port, config=ServerConfig(livekit_streams=(HEAD_STREAM,)))
    try:
        with TestClient(real_app) as client:
            context = client.app.state.recording_context
            auth = {"X-Control-Token": context.control_token}
            monitor = client.app.state.monitor
            _poll_until_sync(lambda: monitor.snapshot().running and monitor.preview.tracking() is not None)
            feed_the_room(client)
            context.coordinator.set_task("Pour water.")
            fields = {"name": "Bench A", "camera_roles": {"ego": "head_human_camera"}}
            bench = client.post("/api/stations", json=fields, headers=auth).json()["stations"][-1]["id"]
            client.post("/api/stations/select", json={"id": bench}, headers=auth)

            # A station that says nothing records with whatever tracking devices the session has.
            _poll_until_sync(lambda: context.snapshot()["ready_to_record"] is True)
            reported = [item for item in client.get("/api/setup").json()["checks"] if item["group"] == "tracking"]
            assert [item["status"] for item in reported] == ["pass"] * len(reported) and len(reported) >= 1

            # Requiring what the session reports changes nothing; requiring a glove it does not have holds a take.
            required = {"required_devices": ["headset", "controller_left", "controller_right"]}
            listing = client.put(f"/api/stations/{bench}", json=required, headers=auth).json()
            assert listing["stations"][0]["required_devices"] == required["required_devices"]
            _poll_until_sync(lambda: context.snapshot()["ready_to_record"] is True)
            gloved = {"required_devices": ["headset", "glove_left"]}
            client.put(f"/api/stations/{bench}", json=gloved, headers=auth)
            missing = "Left glove: not reported by the capture session; this station requires it"
            _poll_until_sync(lambda: client.get("/api/setup").json()["blocked_reason"] == missing)
            held = client.get("/api/setup").json()
            assert _steps(held)["devices"] == ("attention", missing)
            glove = next(item for item in held["checks"] if item["id"] == "device:required:glove_left")
            assert (glove["group"], glove["label"], glove["status"]) == ("tracking", "Left glove", "fail")
            # The same sentence is why Record refuses, and the command itself is refused with it.
            assert context.snapshot()["not_ready_reason"] == missing
            assert context.snapshot()["ready_to_record"] is False
            refused = _command(client, context, "start_episode")
            assert (refused["outcome"], refused["reason"]) == ("rejected", missing)
            assert context.snapshot()["episode_phase"] == "IDLE"

            # The headset calibration records no glove, so its take is not held for one: a station that
            # requires gloves can still calibrate its camera before they are on.
            camera_take = {
                "tool": "camera",
                "role": "ego",
                "mode": "intrinsic",
                "operator": "alex",
                "board": BOARD,
            }
            take = client.post("/api/calibration/recording", json=camera_take, headers=auth)
            assert take.status_code == 200, take.json()
            assert client.post("/api/calibration/recording/cancel", json={}, headers=auth).status_code == 200
            # The controller-glove offset is fitted on the gloves: its take waits for them.
            glove_take = client.post(
                "/api/calibration/recording", json={"tool": "glove", "operator": "alex"}, headers=auth
            )
            assert (glove_take.status_code, glove_take.json()) == (409, {"detail": missing})

            # Clearing the requirement is all it takes: nothing is run.
            client.put(f"/api/stations/{bench}", json={"required_devices": []}, headers=auth)
            _poll_until_sync(lambda: context.snapshot()["ready_to_record"] is True)
            assert client.get("/api/setup").json()["blocked_reason"] is None
    finally:
        server.stop()


def test_a_required_glove_that_is_there_and_delivers_nothing_cannot_record(monkeypatch, unused_tcp_port, tmp_path):
    """The real application against the real CaptureServer in its mock mode, with its glove plugin. The mock
    reports a glove only as connected or unavailable, so the state a real glove reports while it has no
    skeleton to send is put in place of the left glove's, in the protocol's own types, where the application
    reads the session's status."""
    import dataclasses

    from capture_server import protocol as p
    from egocap_web import app as app_module
    from egocap_web.config import config_from_env
    from egocap_web.setup_service import capture_facts

    station_file = tmp_path / "station.yaml"
    station_file.write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("EGOCAP_STATION_CONFIG", str(station_file))
    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    monkeypatch.setenv("EGOCAP_CAPTURE_PLUGINS", "manus")
    monkeypatch.setattr(app_module, "_recording_output_root", lambda data_dir: tmp_path)
    server = _ServerThread(unused_tcp_port, config=ServerConfig(livekit_streams=(HEAD_STREAM,)))
    try:
        with TestClient(real_app) as client:
            context = client.app.state.recording_context
            auth = {"X-Control-Token": context.control_token}
            monitor = client.app.state.monitor
            _poll_until_sync(lambda: monitor.snapshot().running and monitor.preview.tracking() is not None)
            feed_the_room(client)
            context.coordinator.set_task("Pour water.")
            fields = {
                "name": "Bench A",
                "camera_roles": {"ego": "head_human_camera"},
                "required_devices": ["headset", "glove_left"],
            }
            bench = client.post("/api/stations", json=fields, headers=auth).json()["stations"][-1]["id"]
            client.post("/api/stations/select", json={"id": bench}, headers=auth)
            # Every required device connected: the station records.
            _poll_until_sync(lambda: context.snapshot()["ready_to_record"] is True)

            class _Native:
                """The session as the application's monitor holds it, saying one thing else of the left glove."""

                state: tuple[p.DeviceState, p.StatusReason, str]

                def __getattr__(self, name):
                    return getattr(monitor.native, name)

                @property
                def latest_status(self):
                    real = monitor.native.latest_status
                    status, reason, error = self.state
                    devices = tuple(
                        dataclasses.replace(device, status=status, reason=reason, error=error)
                        if device.path == "/hand/left"
                        else device
                        for device in real.devices
                    )
                    return dataclasses.replace(real, devices=devices)

            native = _Native()
            said = SimpleNamespace(native=native, preview=monitor.preview, snapshot=monitor.snapshot)
            service, config = client.app.state.setup_service, config_from_env()
            monkeypatch.setattr(service, "_facts", lambda: capture_facts(said, config))

            # Present, with no usable skeleton to send: the session calls the glove degraded, and Record is held.
            silent = "glove present but has no current usable skeleton data"
            native.state = (p.DeviceState.DEGRADED, p.StatusReason.NO_CURRENT_DATA, silent)
            held = f"Left glove: {silent}; this station requires it"
            _poll_until_sync(lambda: client.get("/api/setup").json()["blocked_reason"] == held)
            _poll_until_sync(lambda: context.snapshot()["ready_to_record"] is False)
            assert context.snapshot()["not_ready_reason"] == held
            refused = _command(client, context, "start_episode")
            assert (refused["outcome"], refused["reason"]) == ("rejected", held)
            assert context.snapshot()["episode_phase"] == "IDLE"

            # Streaming with a calibration file it rejected, the glove delivers: the row warns, Record is free.
            native.state = (p.DeviceState.DEGRADED, p.StatusReason.CALIBRATION_FAILED, "glove calibration failed")
            _poll_until_sync(lambda: client.get("/api/setup").json()["blocked_reason"] is None)
            rows = {item["label"]: item for item in client.get("/api/setup").json()["checks"]}
            assert (rows["Left glove"]["status"], rows["Left glove"]["detail"]) == (
                "warn",
                "glove calibration failed",
            )
            _poll_until_sync(lambda: context.snapshot()["ready_to_record"] is True)
    finally:
        server.stop()
