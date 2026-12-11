# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The calibration routes: the credential on every one, the replies the page reads, a real solve of a synthetic
take installed end to end and corrected from, and the real application recording a calibration take from the
mock capture server, with and without a launcher that corrects its camera's video."""

from __future__ import annotations

import functools
import hashlib
import json
import math
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import zarr
from fastapi import FastAPI
from fastapi.testclient import TestClient

from capture_server.server import ServerConfig
from egocap.calibration import files, rectification_files, station_store
from egocap.calibration.board import BoardSpec
from egocap.recording.episode_layout import write_episode_attributes
from egocap_web import (
    calibration_routes,
    glove_offset_session,
    rectification_routes,
    rectification_service,
)
from egocap_web.app import app as real_app
from egocap_web.calibration_common import CalibrationRefusal
from egocap_web.calibration_frames import WatchedLiveKitSource
from egocap_web.calibration_service import ANOTHER_SOLVE, BATCH_ENDED, NO_TRACKING_RECORDED, CalibrationService
from egocap_web.capture_preview import TRACKING_HISTORY_SECONDS
from egocap_web.livekit_recording import tracking_event_time
from egocap_web.recording_command import handle_recording_command, parse_recording_command
from egocap_web.rectification_service import (
    RECTIFIED_NOW,
    RECTIFIED_UNKNOWN,
    STREAMS_UNREAD_NOTE,
    RectificationService,
    camera_as_recorded,
)
from egocap_web.streams_state import (
    STREAMS_STATE_ENV,
    STREAMS_UNREAD_HOLDS_RECORDING,
    CameraStream,
    StreamsState,
)
from recording_service import Disposition
from tests.backend import test_preview_routes as capture_server_support
from tests.backend.real_room import (  # noqa: F401
    HEAD_STREAM,
    feed_the_room,
    head_stream_of_size,
    livekit_room,
    wait_until_ready,
)
from tests.backend.test_calibration_service import (
    BOARD,
    CAMERA_TAKE,
    DATA_KEPT,
    GLOVE_TAKE,
    HEAD,
    NO_CAMERA_ROWS,
    NO_CAMERA_ROWS_SAID,
    POSITION,
    SESSION,
    SOLVE,
    TOKEN,
    Pipeline,
    World,
    board_picture,
    image_of,
)
from tests.backend.test_preview_routes import _poll_until_sync, _ServerThread
from tests.backend.test_rectification_service import SMALL_CHOICE, launcher_applied, launcher_plan
from tests.recording.unit import calibration_synthetic as synthetic
from tests.recording.unit.calibration_rectify_helpers import good_record

AUTH = {"X-Control-Token": TOKEN}
ROOT = "/api/calibration"
#: Every route, with the body a change sends.
ROUTES = [
    ("get", "", None),
    ("post", "/recording", CAMERA_TAKE),
    ("get", "/recording", None),
    ("post", "/recording/stop", {}),
    ("post", "/recording/cancel", {}),
    ("post", "/camera/solve", SOLVE),
    ("get", "/camera/job", None),
    ("post", "/camera/job/cancel", {}),
    ("get", "/camera/job/picks/0", None),
    ("post", "/camera/install", {"operator": "alex", "what": ["intrinsics"]}),
]
#: The rectification tool's routes, which have a module of their own.
RECTIFICATION_ROUTES = [
    ("get", "/rectification", None),
    ("post", "/rectification/preview", {"role": "ego", **SMALL_CHOICE}),
    ("put", "/rectification/plan", {"cameras": {"ego": None}}),
]


def station(tmp_path: Path, ready: bool = True, streams: StreamsState | None = None) -> tuple[TestClient, World]:
    """A small application with only the calibration and rectification routes, over one station's stand-ins."""
    world = World(tmp_path, streams=streams)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        # As the real application does: nothing the service started outlives the event loop.
        await world.service.aclose()

    small = FastAPI(lifespan=lifespan)
    small.include_router(calibration_routes.router)
    small.include_router(rectification_routes.router)
    if ready:
        small.state.calibration = world.service
        small.state.recording_context = world.context
        small.state.rectification = RectificationService(
            host=world.service, streams=streams or StreamsState(), output_root=world.root
        )
    return TestClient(small), world


def wait_for_capture(monitor) -> None:
    """Wait until the mock capture stack delivers what a take is admitted on: a running session and a tracking
    sample. The mock offers no camera."""
    _poll_until_sync(lambda: monitor.snapshot().running and monitor.preview.tracking() is not None)


def call(client: TestClient, method: str, path: str, body, headers=None):
    arguments = {"headers": headers} if body is None else {"headers": headers, "json": body}
    return getattr(client, method)(f"{ROOT}{path}", **arguments)


@pytest.mark.parametrize(("method", "path", "body"), ROUTES)
def test_every_route_reads_included_needs_the_application_and_the_control_token(tmp_path, method, path, body):
    (tmp_path / "starting").mkdir()
    starting, _ = station(tmp_path / "starting", ready=False)
    before = call(starting, method, path, body, AUTH)
    assert (before.status_code, before.json()) == (503, {"detail": "calibration is not available yet"})
    client, world = station(tmp_path)
    for headers in (None, {"X-Control-Token": "wrong"}, {"X-Control-Token": TOKEN[:-1] + "x"}):
        refused = call(client, method, path, body, headers)
        assert (refused.status_code, refused.json()) == (403, {"detail": "control token rejected"})
        assert refused.headers["cache-control"] == "no-store"
    # Nothing was started, read or changed for a caller without the credential.
    assert world.recorder.calls == [] and world.service.job_status() == {"state": "idle"}


def test_the_overview_carries_the_glove_tools_session_when_that_tool_has_one(tmp_path):
    client, world = station(tmp_path)
    with client:
        overview = client.get(ROOT, headers=AUTH)
        assert overview.status_code == 200 and overview.headers["cache-control"] == "no-store"
        body = overview.json()
        assert sorted(body) == [
            "board",
            "camera_job",
            "cameras",
            "files",
            "glove_session",
            "last_camera_take",
            "ledger",
            "recording",
            "rectification",
        ]
        # No launcher named a report of the camera streams, and nothing is to be noted of the run.
        assert body["rectification"] == {"restart_needed": False, "streams_reported": False, "notes": []}
        assert body["last_camera_take"] is None
        assert [camera["default_model"] for camera in body["cameras"]] == ["pinhole"] * 3
        assert [camera["rectified"] for camera in body["cameras"]] == [False] * 3
        assert (
            body["glove_session"] is None and body["recording"] is None and body["camera_job"] == {"state": "idle"}
        )
        assert body["board"] == BoardSpec().to_record() and [camera["role"] for camera in body["cameras"]] == [
            "ego",
            "wrist_left",
            "wrist_right",
        ]
        assert [file["name"] for file in body["files"]] == list(station_store.CALIBRATION_FILES)
        # The glove tool's routes own the session; the overview only passes on its summary.
        summary = {"take": f"{SESSION}/episode_4", "samples": 40, "installed": False}
        client.app.state.glove_session = SimpleNamespace(summary=lambda: summary)
        assert client.get(ROOT, headers=AUTH).json()["glove_session"] == summary


def test_a_calibration_take_is_started_followed_and_stopped_through_the_routes(tmp_path):
    client, world = station(tmp_path)
    with client:
        nothing = client.get(f"{ROOT}/recording", headers=AUTH)
        assert (nothing.status_code, nothing.json()) == (
            404,
            {"detail": "no calibration recording has been started"},
        )
        world.show(HEAD, board_picture())
        world.track()
        started = client.post(f"{ROOT}/recording", json=CAMERA_TAKE, headers=AUTH)
        assert started.status_code == 200 and started.headers["cache-control"] == "no-store"
        status = started.json()
        assert sorted(status) == [
            "camera",
            "elapsed_s",
            "guide",
            "mode",
            "model",
            "phase",
            "preview",
            "problem",
            "role",
            "take",
            "tool",
        ]
        assert (status["tool"], status["role"], status["camera"], status["mode"], status["model"]) == (
            "camera",
            "ego",
            HEAD,
            "both",
            "pinhole",
        )
        assert status["phase"] == "recording" and status["guide"]["available"] is True
        assert status["guide"]["board_visible"] is True and isinstance(status["guide"]["hints"], list)
        assert image_of(status["preview"]["jpeg"]).shape == (480, 640, 3)
        # A page that says which picture it holds is not sent it again; one that says nothing is.
        held = client.get(f"{ROOT}/recording", params={"have": status["preview"]["seq"]}, headers=AUTH).json()
        assert held["preview"] == {"width": 640, "height": 480, "seq": status["preview"]["seq"]}
        assert client.get(f"{ROOT}/recording", headers=AUTH).json()["preview"] == status["preview"]

        again = client.post(f"{ROOT}/recording", json=CAMERA_TAKE, headers=AUTH)
        assert (again.status_code, again.json()) == (
            409,
            {"detail": "a calibration recording is already in progress"},
        )
        malformed = client.post(f"{ROOT}/recording", json={**CAMERA_TAKE, "tool": "lidar"}, headers=AUTH)
        assert (malformed.status_code, malformed.json()) == (400, {"detail": "tool must be camera or glove"})

        world.now += 1.5
        world.show(HEAD, board_picture(0.3))
        polled = client.get(f"{ROOT}/recording", headers=AUTH).json()
        assert polled["phase"] == "recording" and polled["guide"]["views"] == 2 and polled["elapsed_s"] == 1.5
        assert client.get(ROOT, headers=AUTH).json()["recording"]["phase"] == "recording"

        stopped = client.post(f"{ROOT}/recording/stop", json={}, headers=AUTH)
        assert stopped.status_code == 200
        assert (stopped.json()["phase"], stopped.json()["take"]) == ("saved", f"{SESSION}/episode_1")
        assert world.task() == ("Pour water.", "left hand")
        # The camera take kept last is named with what it was recorded for, for the page to solve it as meant.
        assert client.get(ROOT, headers=AUTH).json()["last_camera_take"] == {
            "take": f"{SESSION}/episode_1",
            "role": "ego",
            "mode": "both",
            "model": "pinhole",
        }
        for path in ("/recording/stop", "/recording/cancel"):
            late = client.post(f"{ROOT}{path}", json={}, headers=AUTH)
            assert (late.status_code, late.json()) == (409, {"detail": "no calibration recording is in progress"})
        # The older way of sending the credential, in the body, still admits a change.
        world.now += 5
        legacy = client.post(f"{ROOT}/recording", json={**CAMERA_TAKE, "control_token": TOKEN})
        assert legacy.status_code == 200
        cancelled = client.post(f"{ROOT}/recording/cancel", json={"control_token": TOKEN})
        assert (cancelled.json()["phase"], cancelled.json()["problem"]) == ("failed", "cancelled")


def test_a_take_ended_from_another_page_is_settled_by_the_next_poll_and_the_overview(tmp_path):
    client, world = station(tmp_path)
    with client:
        client.post(f"{ROOT}/recording", json=CAMERA_TAKE, headers=AUTH)
        world.recorder.quality = NO_CAMERA_ROWS
        world.recorder.finish(Disposition.REJECTED)
        polled = client.get(f"{ROOT}/recording", headers=AUTH).json()
        assert polled["phase"] == "failed" and polled["take"] is None
        # The tool's lead, then the recording page's own sentence for what the integrity check found.
        assert polled["problem"] == f"the integrity check rejected it; {DATA_KEPT}. {NO_CAMERA_ROWS_SAID}"
        assert world.task() == ("Pour water.", "left hand")
        assert client.get(ROOT, headers=AUTH).json()["recording"] == polled


def test_a_change_with_a_body_too_large_or_not_an_object_is_refused_before_it_is_read(tmp_path):
    client, world = station(tmp_path)
    huge = client.post(f"{ROOT}/recording", json={**CAMERA_TAKE, "padding": "x" * (300 * 1024)}, headers=AUTH)
    assert (huge.status_code, huge.json()) == (413, {"detail": "request body is too large"})
    listed = client.post(f"{ROOT}/camera/solve", json=[SOLVE], headers=AUTH)
    assert (listed.status_code, listed.json()) == (400, {"detail": "body must be an object"})
    assert world.recorder.calls == []


def wait_for_the_solve(client: TestClient, headers: dict[str, str], seconds: float = 30.0) -> dict:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        job = client.get(f"{ROOT}/camera/job", headers=headers).json()
        if job["state"] != "running":
            return job
        time.sleep(0.02)
    raise AssertionError("the solve never finished")


def test_a_take_is_solved_graded_and_installed_end_to_end(tmp_path):
    client, world = station(tmp_path)
    take = "session_a/episode_0"
    (world.root / "session_a").mkdir()
    # The camera's frame times are written 50 ms late, as a real camera's are against the tracking.
    synthetic.write_episode(world.root / take, frames=24, camera_latency_s=0.05)
    recorded = synthetic.tree_snapshot(world.root)
    with client:
        # No lag is given, as the page sends it: the solve is left to find it.
        found = {**SOLVE, "take": take, "camera_latency_ms": None}
        started = client.post(f"{ROOT}/camera/solve", json=found, headers=AUTH)
        assert started.status_code == 200 and started.json()["state"] == "running"
        job = wait_for_the_solve(client, AUTH)
        assert (job["state"], job["progress"], job["message"]) == ("done", 1.0, "Solved"), job.get("error")
        assert (job["role"], job["mode"], job["take"], job["installed"]) == ("ego", "both", take, [])
        # No model was named and the station names no camera type; the solve is told apart by its id.
        assert job["model"] == "pinhole" and job["id"] == started.json()["id"]
        result = job["result"]
        assert sorted(result) == [
            "extrinsics",
            "extrinsics_problem",
            "grade",
            "install",
            "intrinsics",
            "log",
            "picks",
        ]

        # The synthetic camera and its place on the headset are known, so the figures can be checked.
        figures = result["intrinsics"]
        assert figures["rms_px"] < 0.5 and figures["image_size_wh"] == [640, 480] and figures["views_used"] >= 20
        assert (figures["fx"], figures["fy"]) == pytest.approx((520.0, 515.0), abs=6.0)
        assert (figures["cx"], figures["cy"]) == pytest.approx((322.0, 238.0), abs=6.0)
        assert len(figures["dist_coeffs"]) == 5 and figures["views_removed"] >= 0
        # How far out the lens was seen, against where the picture's own corner lies under the solved model.
        assert figures["model"] == "pinhole" and "max_usable_alpha" not in figures
        reach = figures["field_angle_deg"]
        assert (
            sorted(reach) == ["picture_corner", "seen"] and 10.0 < reach["seen"] <= reach["picture_corner"] < 45.0
        )
        position = result["extrinsics"]
        assert position["camera_position_mm"] == pytest.approx(
            {"forward": 80.0, "left": 20.0, "up": -30.0}, abs=5.0
        )
        assert position["position_spread_mm"] < 5.0 and position["pnp_rms_px"] < 1.0 and position["views"] >= 20
        assert sorted(position["head_rotation_deg"]) == ["max", "mean", "min"] and position["best_method"]
        assert position["camera_lag_ms"] == pytest.approx(50.0) and position["camera_lag_found"] is True
        grade = result["grade"]
        assert (grade["overall"], grade["intrinsics"], grade["extrinsics"]) == ("excellent",) * 3
        assert grade["field_of_view"].startswith("Corners seen out to") and isinstance(grade["feedback"], list)
        allowed = {"allowed": True, "reason": None}
        assert result["install"] == {"intrinsics": allowed, "extrinsics": {**allowed, "with_intrinsics": True}}
        assert (
            result["picks"] == {"wanted": 24, "found": 24, "images": 24} and result["extrinsics_problem"] is None
        )
        assert result["log"][0] == "head_camera: 24 frames of 640x480."

        # Each picked frame is served as a picture, in order; anything else is a 404.
        first = client.get(f"{ROOT}/camera/job/picks/0", headers=AUTH)
        assert first.status_code == 200 and first.headers["content-type"] == "image/jpeg"
        assert first.headers["cache-control"] == "no-store"
        assert cv2.imdecode(np.frombuffer(first.content, dtype=np.uint8), cv2.IMREAD_COLOR).shape == (480, 640, 3)
        assert client.get(f"{ROOT}/camera/job/picks/23", headers=AUTH).status_code == 200
        for missing in ("24", "-1", "first", "1.5"):
            gone = client.get(f"{ROOT}/camera/job/picks/{missing}", headers=AUTH)
            assert (gone.status_code, gone.json()) == (404, {"detail": "no such picked frame"})
        # A page that names the solve it shows gets that solve's frame, and a conflict once it is another's.
        named = client.get(f"{ROOT}/camera/job/picks/0", params={"solve": job["id"]}, headers=AUTH)
        assert named.status_code == 200 and named.content == first.content
        other = client.get(f"{ROOT}/camera/job/picks/0", params={"solve": "0" * 16}, headers=AUTH)
        assert (other.status_code, other.json()) == (409, {"detail": ANOTHER_SOLVE})
        stale = {"operator": "alex", "what": ["extrinsics"], "solve": "0" * 16}
        refused = client.post(f"{ROOT}/camera/install", json=stale, headers=AUTH)
        assert (refused.status_code, refused.json()) == (409, {"detail": ANOTHER_SOLVE})
        assert not (world.calibration / "head_camera_intrinsics.json").exists()

        # Work files sit beside the calibration files; the recording is exactly as it was written.
        runs = list((world.calibration / "runs").iterdir())
        assert len(runs) == 1 and (runs[0] / "picks.json").is_file() and (runs[0] / "summary.json").is_file()
        assert synthetic.tree_snapshot(world.root) == recorded

        # Asked for the position alone: the intrinsics it was solved under are installed with it.
        installed = client.post(f"{ROOT}/camera/install", json={**stale, "solve": job["id"]}, headers=AUTH)
        assert installed.status_code == 200
        assert installed.json()["installed"] == ["head_camera_intrinsics.json", "head_camera_extrinsics.json"]
        # The session that was open predates the files, so the batch was ended for the next take to copy them.
        assert installed.json()["recording_batch"] == {
            "ended": True,
            "new_batch_needed": False,
            "note": BATCH_ENDED,
        }
        assert world.recorder.calls == [("new_batch",)]
        overview = client.get(ROOT, headers=AUTH).json()
        files = {file["name"]: file for file in overview["files"]}
        assert files["head_camera_intrinsics.json"]["quality"] == {"rms_px": figures["rms_px"]}
        assert files["head_camera_extrinsics.json"]["quality"] == {
            "position_spread_mm": pytest.approx(position["position_spread_mm"])
        }
        assert overview["ledger"]["headset"]["operator"] == "alex"
        assert overview["camera_job"]["installed"] == installed.json()["installed"]

        # The synthetic camera's pictures are drawn without a lens, and the solve says so: the rectification
        # tool lists the installed calibration as one a correction would only bend, and plans nothing from it.
        listing = client.get(f"{ROOT}/rectification", headers=AUTH).json()
        head = listing["cameras"][0]
        assert (head["installed"], head["model"]) == (True, "pinhole") and len(head["problems"]) == 1
        bends_too_little = head["problems"][0]
        assert bends_too_little.startswith("the lens model moves three quarters of the picture less than")
        # The take just solved holds the camera's picture as received, so a choice could be previewed on it.
        assert (head["plan"], head["applied"], head["stream"], head["preview_source"]) == (
            None,
            None,
            None,
            "take",
        )
        assert listing["restart_needed"] is False
        world.show(HEAD, board_picture())
        choice = {"output_size_wh": [640, 480], "balance": 0.0, "fov_scale": 1.0, "allow_border": False, "K": None}
        preview = client.post(f"{ROOT}/rectification/preview", json={"role": "ego", **choice}, headers=AUTH)
        assert (preview.status_code, preview.json()) == (409, {"detail": bends_too_little})
        change = {"cameras": {"ego": {"enabled": True, **choice}, "wrist_left": None, "wrist_right": None}}
        saved = client.put(f"{ROOT}/rectification/plan", json=change, headers=AUTH)
        assert (saved.status_code, saved.json()) == (409, {"detail": bends_too_little, "role": "ego"})
        assert client.get(ROOT, headers=AUTH).json()["rectification"]["restart_needed"] is False

        # The same take with the lag given: solved at that lag, and nothing is said to have been found.
        given = {**SOLVE, "take": take, "camera_latency_ms": 50}
        assert client.post(f"{ROOT}/camera/solve", json=given, headers=AUTH).status_code == 200
        position = wait_for_the_solve(client, AUTH)["result"]["extrinsics"]
        assert position["camera_lag_ms"] == pytest.approx(50.0) and position["camera_lag_found"] is False
        assert position["position_spread_mm"] < 5.0


def test_a_fisheye_take_is_solved_as_a_fisheye_stamped_with_its_stream_and_corrected_from(tmp_path):
    # The launcher bridges the head camera and publishes it divided by two, uncorrected: a lens can be solved.
    published = CameraStream(HEAD, "head", "ego", (1280, 960), 2, (640, 480), None)
    client, world = station(tmp_path, streams=StreamsState(cameras={HEAD: published}))
    world.station.camera_type = "sensing_gmsl"
    take = "session_a/episode_0"
    (world.root / "session_a").mkdir()
    # Enough views for the board to be seen well out towards the picture's corners.
    synthetic.write_episode(world.root / take, frames=30, fisheye=True)
    with client:
        overview = client.get(ROOT, headers=AUTH).json()
        assert (
            overview["cameras"][0]["default_model"] == "fisheye" and overview["cameras"][0]["rectified"] is False
        )
        # The page names no model: the wide-angle camera type's default is the fisheye one.
        started = client.post(f"{ROOT}/camera/solve", json={**SOLVE, "take": take, "model": None}, headers=AUTH)
        assert started.status_code == 200 and started.json()["model"] == "fisheye"
        job = wait_for_the_solve(client, AUTH)
        assert job["state"] == "done", job.get("error")
        result = job["result"]
        figures = result["intrinsics"]
        assert figures["model"] == "fisheye" and len(figures["dist_coeffs"]) == 4 and figures["rms_px"] < 0.5
        assert (figures["fx"], figures["fy"]) == pytest.approx((282.0, 280.0), abs=3.0)
        # A wide lens: corners were seen far from the axis, and the picture's own corner lies further still.
        reach = figures["field_angle_deg"]
        assert 55.0 < reach["seen"] < reach["picture_corner"] < 90.0
        assert result["grade"]["overall"] == "excellent", result["grade"]["feedback"]
        assert result["grade"]["field_of_view"].startswith("Corners seen out to")
        assert result["extrinsics"]["position_spread_mm"] < 5.0
        stream_lines = [line for line in result["log"] if line.startswith("Stream:")]
        assert stream_lines == [
            "Stream: solved on the 1280x960 picture the camera bridge receives, divided by 2; the calibration "
            "records that for rectification."
        ]
        install = {"operator": "alex", "what": ["intrinsics", "extrinsics"], "solve": job["id"]}
        assert client.post(f"{ROOT}/camera/install", json=install, headers=AUTH).status_code == 200
        installed = json.loads((world.calibration / "head_camera_intrinsics.json").read_text())
        assert (installed["model"], installed["distortion_model"]) == ("fisheye", "k1_k2_k3_k4")
        assert installed["stream"] == {"divisor": 2, "source_size_wh": [1280, 960]}

        # The rectification tool plans from it for the picture the bridge receives. The backend holds no live
        # picture of a bridged camera, so the take just solved is what a choice is previewed on.
        head = client.get(f"{ROOT}/rectification", headers=AUTH).json()["cameras"][0]
        assert (head["installed"], head["model"], head["problems"]) == (True, "fisheye", [])
        assert head["stream"] == {"source_size_wh": [1280, 960], "divisor": 2, "published_size_wh": [640, 480]}
        assert (head["applied"], head["preview_source"]) == (None, "take")
        choice = {"output_size_wh": [960, 720], "balance": 0.0, "fov_scale": 1.0, "allow_border": False, "K": None}
        preview = client.post(f"{ROOT}/rectification/preview", json={"role": "ego", **choice}, headers=AUTH)
        assert preview.status_code == 200, preview.json()
        shown = preview.json()
        assert (shown["source"], shown["received_size_wh"], shown["corrected_size_wh"]) == (
            "take",
            [1280, 960],
            [960, 720],
        )
        assert shown["figures"]["outside_share"] == 0.0 and isinstance(shown["warnings"], list)
        assert 100.0 < shown["figures"]["field_of_view_deg"][0] < 125.0
        change = {"cameras": {"ego": {"enabled": True, **choice}, "wrist_left": None, "wrist_right": None}}
        saved = client.put(f"{ROOT}/rectification/plan", json=change, headers=AUTH)
        assert saved.status_code == 200 and saved.json()["restart_needed"] is True
        assert client.get(ROOT, headers=AUTH).json()["rectification"] == {
            "restart_needed": True,
            "streams_reported": True,
            "notes": [],
        }
        stored = json.loads((world.calibration / "rectification" / "plan.json").read_text())
        # Saved with the oversample a request that names none asks for: one pass.
        assert stored == {"version": 1, "cameras": {"ego": {"enabled": True, **choice, "oversample": 1}}}
        # What the launcher will build at the next start is what the preview showed.
        applied = launcher_applied(installed, (1280, 960), choice)
        assert applied["K"] == shown["figures"]["K"] and applied["calibration_divisor"] == 2


def test_the_tracking_latency_a_headset_take_was_recorded_under_is_installed_beside_the_lag_the_glove_tool_reads(
    tmp_path,
):
    client, world = station(tmp_path)
    (world.root / "session_a").mkdir()
    stated, silent = "session_a/episode_0", "session_a/episode_1"
    for take in (stated, silent):
        synthetic.write_episode(world.root / take, frames=24, camera_latency_s=0.05)
    # The recorder says in a take what it took off its tracking times; a take from elsewhere does not.
    under = {"pico_controller": 0.02, "manus_glove": 0.02}
    write_episode_attributes(world.root / stated, {"timing": {"event_time": tracking_event_time(under)}})
    position = world.calibration / "head_camera_extrinsics.json"

    def solved_and_installed(take: str) -> dict:
        solve = {**SOLVE, "take": take, "camera_latency_ms": None}
        assert client.post(f"{ROOT}/camera/solve", json=solve, headers=AUTH).status_code == 200
        job = wait_for_the_solve(client, AUTH)
        assert job["state"] == "done", job.get("error")
        install = {"operator": "alex", "what": ["intrinsics", "extrinsics"], "solve": job["id"]}
        assert client.post(f"{ROOT}/camera/install", json=install, headers=AUTH).status_code == 200
        return json.loads(position.read_text())

    with client:
        installed = solved_and_installed(stated)
        # The lag was measured against tracking times recorded under that latency, and the file says both.
        assert installed["camera_latency_s"] == pytest.approx(0.05)
        assert installed["tracking_latency_s"] == 0.02
        # Which is the pair the glove tool reads: for a glove take recorded under another tracking latency
        # the lag is moved by what the latency changed by, and a take that does not say its own is refused.
        assert glove_offset_session._camera_lag_s(installed, 0.02) == pytest.approx(0.05)
        assert glove_offset_session._camera_lag_s(installed, 0.0625) == pytest.approx(0.0925)
        with pytest.raises(CalibrationRefusal) as unknown:
            glove_offset_session._camera_lag_s(installed, None)
        assert unknown.value.status == 409 and "does not say which tracking latency" in unknown.value.detail
        # Solved from a take that does not say, the file states none, and its lag is used as it is stored.
        installed = solved_and_installed(silent)
        assert "tracking_latency_s" not in installed and installed["camera_latency_s"] == pytest.approx(0.05)
        assert glove_offset_session._camera_lag_s(installed, None) == pytest.approx(0.05)


#: The ideal pinhole camera the synthetic takes are drawn through, as a corrected stream's record describes it.
CORRECTED = {
    "rectified": True,
    "model": "pinhole",
    "dist_coeffs": [0.0] * 5,
    "image_size_wh": list(synthetic.SIZE),
    "K": synthetic.K_TRUE.tolist(),
}


def test_a_run_that_corrects_the_head_camera_refuses_its_lens_and_solves_its_position_as_the_take_saw_it(
    tmp_path,
):
    corrected = CameraStream(HEAD, "head", "ego", (1280, 960), 1, synthetic.SIZE, CORRECTED)
    client, world = station(tmp_path, streams=StreamsState(cameras={HEAD: corrected}))
    take = "session_a/episode_0"
    (world.root / "session_a").mkdir()
    synthetic.write_episode(world.root / take, frames=24, camera_latency_s=0.05)
    # As the recorder leaves it in every session of such a run.
    record = {"version": 1, "cameras": {HEAD: CORRECTED}}
    (world.root / "session_a" / "rectification.json").write_text(json.dumps(record))
    with client:
        assert client.get(ROOT, headers=AUTH).json()["cameras"][0]["rectified"] is True
        for mode in ("both", "intrinsic"):
            recording = client.post(f"{ROOT}/recording", json={**CAMERA_TAKE, "mode": mode}, headers=AUTH)
            assert (recording.status_code, recording.json()) == (409, {"detail": RECTIFIED_NOW})
            solve = client.post(f"{ROOT}/camera/solve", json={**SOLVE, "take": take, "mode": mode}, headers=AUTH)
            assert (solve.status_code, solve.json()) == (409, {"detail": RECTIFIED_NOW})
        assert world.recorder.calls == []
        # The position alone is solved, through the corrected camera the take's own session describes: no
        # lens file is installed, and none is needed.
        position_only = {**SOLVE, "take": take, "mode": "extrinsic", "camera_latency_ms": None}
        assert client.post(f"{ROOT}/camera/solve", json=position_only, headers=AUTH).status_code == 200
        job = wait_for_the_solve(client, AUTH)
        assert job["state"] == "done", job.get("error")
        assert job["model"] is None and job["result"]["intrinsics"] is None
        position = job["result"]["extrinsics"]
        assert position["camera_position_mm"] == pytest.approx(
            {"forward": 80.0, "left": 20.0, "up": -30.0}, abs=5.0
        )
        assert position["camera_lag_ms"] == pytest.approx(50.0) and position["position_spread_mm"] < 5.0
        assert job["result"]["install"]["extrinsics"] == {
            "allowed": True,
            "reason": None,
            "with_intrinsics": False,
        }
        installed = client.post(
            f"{ROOT}/camera/install", json={"operator": "alex", "what": ["extrinsics"]}, headers=AUTH
        )
        assert installed.status_code == 200
        assert installed.json()["installed"] == ["head_camera_extrinsics.json"]
        assert not (world.calibration / "head_camera_intrinsics.json").exists()


def test_a_running_solve_is_cancelled_through_its_route_and_the_job_is_then_gone(tmp_path, monkeypatch):
    client, world = station(tmp_path)
    pipeline = Pipeline(monkeypatch)
    pipeline.release.clear()
    world.episode(f"{SESSION}/episode_1")
    with client:
        nothing = client.post(f"{ROOT}/camera/job/cancel", json={}, headers=AUTH)
        assert (nothing.status_code, nothing.json()) == (409, {"detail": "no solve is running"})
        assert nothing.headers["cache-control"] == "no-store"
        take = {**SOLVE, "take": f"{SESSION}/episode_1"}
        assert client.post(f"{ROOT}/camera/solve", json=take, headers=AUTH).json()["state"] == "running"
        told = client.post(f"{ROOT}/camera/job/cancel", json={}, headers=AUTH)
        assert told.status_code == 200 and told.headers["cache-control"] == "no-store"
        assert (told.json()["state"], told.json()["message"]) == ("running", "Stopping")
        assert wait_for_the_solve(client, AUTH) == {"state": "idle"}
        assert pipeline.left.is_set()
        # The solve that was stopped holds nothing back: the same take is solved again at once.
        pipeline.release.set()
        assert client.post(f"{ROOT}/camera/solve", json=take, headers=AUTH).status_code == 200
        assert wait_for_the_solve(client, AUTH)["state"] == "done"


def test_a_solve_the_library_refuses_fails_in_the_librarys_words_and_bad_requests_are_refused(tmp_path):
    client, world = station(tmp_path)
    take = "session_a/episode_0"
    (world.root / "session_a").mkdir()
    synthetic.write_episode(world.root / take, frames=6, tracking=False)
    with client:
        nothing = client.post(f"{ROOT}/camera/solve", json=SOLVE, headers=AUTH)
        assert (nothing.status_code, nothing.json()) == (404, {"detail": "record a calibration take first"})
        outside = client.post(
            f"{ROOT}/camera/solve", json={**SOLVE, "take": "../session_a/episode_0"}, headers=AUTH
        )
        assert (outside.status_code, outside.json()) == (
            400,
            {"detail": "the take is outside the recording output"},
        )
        malformed = client.post(f"{ROOT}/camera/solve", json={**SOLVE, "mode": "everything"}, headers=AUTH)
        assert malformed.status_code == 400
        no_solve = client.post(
            f"{ROOT}/camera/install", json={"operator": "alex", "what": ["intrinsics"]}, headers=AUTH
        )
        assert (no_solve.status_code, no_solve.json()) == (
            409,
            {"detail": "there is no finished solve to install"},
        )

        # The station's default board is not the one this take shows.
        wrong_board = {**SOLVE, "take": take, "mode": "intrinsic", "board": BoardSpec().to_record()}
        assert client.post(f"{ROOT}/camera/solve", json=wrong_board, headers=AUTH).status_code == 200
        failed = wait_for_the_solve(client, AUTH)
        assert failed["state"] == "failed" and "result" not in failed
        assert failed["error"].startswith("The board was not found in any frame of head_camera.")
        assert client.get(f"{ROOT}/camera/job/picks/0", headers=AUTH).status_code == 404

        # Without head tracking a run of both parts still solves the intrinsics, and says why the rest is missing.
        assert client.post(f"{ROOT}/camera/solve", json={**SOLVE, "take": take}, headers=AUTH).status_code == 200
        partial = wait_for_the_solve(client, AUTH)
        assert partial["state"] == "done", partial.get("error")
        result = partial["result"]
        assert result["intrinsics"] is not None and result["extrinsics"] is None
        assert result["extrinsics_problem"].startswith("The take has no head tracking")
        assert result["install"]["extrinsics"] == {
            "allowed": False,
            "reason": result["extrinsics_problem"],
            "with_intrinsics": False,
        }
        # The position was not solved, so asking for it is refused with why, alone or beside the intrinsics.
        alone = client.post(
            f"{ROOT}/camera/install", json={"operator": "alex", "what": ["extrinsics"]}, headers=AUTH
        )
        assert (alone.status_code, alone.json()) == (409, {"detail": result["extrinsics_problem"]})
        refused = client.post(
            f"{ROOT}/camera/install", json={"operator": "alex", "what": ["intrinsics", "extrinsics"]}, headers=AUTH
        )
        # Asked for both, the reason given is the first refused part's; how a take this short grades its
        # intrinsics is the library's to say.
        decisions = result["install"]
        held = [
            decisions[part]["reason"] for part in ("intrinsics", "extrinsics") if not decisions[part]["allowed"]
        ]
        assert (refused.status_code, refused.json()) == (409, {"detail": held[0]})
        assert not (world.calibration / "head_camera_intrinsics.json").exists()


def test_the_real_recorder_rejects_a_take_without_tracking_and_the_tool_says_why_before_and_after(
    monkeypatch, unused_tcp_port, tmp_path
):
    """The real application against the real CaptureServer, whose mock leaves the left controller untracked."""
    from egocap_web import app as app_module

    station_file = tmp_path / "station.yaml"
    station_file.write_text("video_sources: []\n", encoding="utf-8")
    monkeypatch.setenv("EGOCAP_STATION_CONFIG", str(station_file))
    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(tmp_path / "calibration"))
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    monkeypatch.setattr(app_module, "_recording_output_root", lambda data_dir: tmp_path / "recordings")
    # The shared server thread starts the mock through this name; here it starts it with one controller lost.
    start = capture_server_support.start_capture_server
    untracked = functools.partial(start, ic_faults={"controller_left_absent"})
    monkeypatch.setattr(capture_server_support, "start_capture_server", untracked)
    server = _ServerThread(unused_tcp_port, config=ServerConfig(livekit_streams=(HEAD_STREAM,)))
    try:
        with TestClient(real_app) as client:
            context = client.app.state.recording_context
            auth = {"X-Control-Token": context.control_token}
            monitor = client.app.state.monitor
            wait_for_capture(monitor)
            feed_the_room(client)
            wait_until_ready(client)
            context.coordinator.set_task("Pour water.")
            client.put("/api/operator-settings", json={"camera_roles": {"ego": "head_human_camera"}}, headers=auth)
            # A wrist-style intrinsics-only take needs no head pose to solve, and is still not kept without rows.
            started = client.post(f"{ROOT}/recording", json={**CAMERA_TAKE, "mode": "intrinsic"}, headers=auth)
            assert started.status_code == 200, started.json()
            time.sleep(0.4)
            guide = client.get(f"{ROOT}/recording", headers=auth).json()["guide"]
            assert (guide["tracking_recorded"], guide["headset_tracked"], guide["ready"]) == (False, True, False)
            assert guide["controllers_tracked"] == {"left": False, "right": True}
            assert guide["hints"][0].startswith("The left controller is not tracked: the recorder stores tracking")

            stopped = client.post(f"{ROOT}/recording/stop", json={}, headers=auth).json()
            assert (stopped["phase"], stopped["take"]) == ("failed", None)
            said = "The recorded data failed an integrity check: pico_controller: required source has no rows."
            assert stopped["problem"] == f"{NO_TRACKING_RECORDED}; {DATA_KEPT}. {said}"
            snapshot = context.snapshot()
            assert snapshot["task_text"] == "Pour water."
            # The recording page is told the same of the take, and lists it with its data still on disk.
            result = snapshot["last_result"]
            assert (result["outcome"], result["reasons"], result["media_removed"]) == (
                "rejected_data_kept",
                [said],
                False,
            )
            (row,) = snapshot["pending_takes"]
            assert (row["episode_id"], row["phase"], row["task"]) == (
                result["episode_id"],
                "REJECTED",
                "Calibration: head camera",
            )
            assert (row["recoverable"], row["discardable"], row["current"]) == (False, True, False)
            pending = tmp_path / "recordings" / result["location"]
            assert pending.name.endswith(".pending") and pending.is_dir()
            # It holds nothing: the tool records again at once, and the page's Discard removes the data.
            assert snapshot["ready_to_record"] is True
            discard = parse_recording_command(
                {
                    "request_id": "r1",
                    "action": "discard_pending",
                    "payload": {"batch_id": context.batch_id, "episode_id": row["episode_id"]},
                    "operator_token": "sam",
                    "control_token": context.control_token,
                }
            )
            discarded = client.portal.call(handle_recording_command, discard, context)
            assert (discarded["outcome"], discarded["reason"]) == ("ok", None)
            assert discarded["snapshot"]["pending_takes"] == [] and not pending.exists()
    finally:
        server.stop()


#: How long each take of the mock's faults lasts: long enough for the freeze rule to judge it.
FAULT_TAKE_SECONDS = 3.5


def test_the_real_application_keeps_a_tools_take_the_capture_checks_set_aside_when_record_starts_it(
    monkeypatch, unused_tcp_port, tmp_path
):
    """The real application against the real CaptureServer, whose mock stops changing every tracking pose, as
    hands and a headset held still do."""
    faults, tool_request, from_the_page = (
        {"ic_faults": {"sample_freeze"}},
        GLOVE_TAKE,
        ("quarantined", "FLAGGED_BAD", False),
    )
    from egocap_web import app as app_module

    station_file = tmp_path / "station.yaml"
    station_file.write_text("video_sources: []\n", encoding="utf-8")
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    # The glove tool builds on the head camera's installed calibration.
    (calibration / "head_camera_intrinsics.json").write_text(json.dumps(good_record()))
    (calibration / "head_camera_extrinsics.json").write_text(json.dumps(POSITION))
    monkeypatch.setenv("EGOCAP_STATION_CONFIG", str(station_file))
    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(calibration))
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    output = tmp_path / "recordings"
    monkeypatch.setattr(app_module, "_recording_output_root", lambda data_dir: output)
    start = capture_server_support.start_capture_server
    monkeypatch.setattr(capture_server_support, "start_capture_server", functools.partial(start, **faults))
    server = _ServerThread(unused_tcp_port, config=ServerConfig(livekit_streams=(HEAD_STREAM,)))
    try:
        with TestClient(real_app) as client:
            context = client.app.state.recording_context
            auth = {"X-Control-Token": context.control_token}
            wait_for_capture(client.app.state.monitor)
            feed_the_room(client)
            wait_until_ready(client)
            context.coordinator.set_task("Pour water.")
            client.put("/api/operator-settings", json={"camera_roles": {"ego": "head_human_camera"}}, headers=auth)

            def manifest(episode_id: str) -> dict:
                session, episode = episode_id.split("/")
                return json.loads((output / session / ".recording" / f"{episode}.json").read_text())

            def page(action: str, **payload) -> dict:
                command = parse_recording_command(
                    {
                        "request_id": "r1",
                        "action": action,
                        "payload": {"batch_id": context.batch_id, **payload},
                        "operator_token": "sam",
                        "control_token": context.control_token,
                    }
                )
                return client.portal.call(handle_recording_command, command, context)

            # The tool's take is kept, unjudged, and the tool names it as the take it means from now on.
            started = client.post(f"{ROOT}/recording", json=tool_request, headers=auth)
            assert started.status_code == 200, started.json()
            time.sleep(FAULT_TAKE_SECONDS)
            stopped = client.post(f"{ROOT}/recording/stop", json={}, headers=auth).json()
            assert (stopped["phase"], stopped["problem"]) == ("saved", None), stopped
            kept = context.snapshot()["last_result"]
            assert (kept["outcome"], kept["qc_decision"], kept["location"]) == ("kept", "SKIPPED", stopped["take"])
            assert manifest(kept["episode_id"])["capture_checks_exempt"] is True
            assert (output / stopped["take"] / "head_human_camera.mp4").is_file()
            assert not (output / "_quarantine").exists()

            # The same capture, recorded from the recording page for as long, is judged.
            record = page("start_episode")
            assert record["outcome"] == "ok", record["reason"]
            time.sleep(FAULT_TAKE_SECONDS)
            judged = page("stop_episode", episode_id=record["snapshot"]["current_episode_id"])
            # Answered with the take safe on disk; the judgement follows.
            assert judged["snapshot"]["last_result"]["outcome"] == "checking"
            client.portal.call(context.coordinator.verdicts_published)
            result = context.snapshot()["last_result"]
            assert (result["outcome"], result["qc_decision"], result["media_removed"]) == from_the_page
            assert manifest(result["episode_id"])["capture_checks_exempt"] is False
    finally:
        server.stop()


def test_the_real_application_holds_a_tools_take_only_for_the_devices_it_records_with_and_keeps_it_unjudged(
    monkeypatch, unused_tcp_port, tmp_path
):
    """The real application against the real CaptureServer in its mock mode, whose tracking stops changing. The
    mock reports a headset and two controllers and no glove, and the station in use requires one."""
    from egocap_web import app as app_module

    station_file = tmp_path / "station.yaml"
    station_file.write_text("video_sources: []\n", encoding="utf-8")
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    (calibration / "head_camera_intrinsics.json").write_text(json.dumps(good_record()))
    (calibration / "head_camera_extrinsics.json").write_text(json.dumps(POSITION))
    monkeypatch.setenv("EGOCAP_STATION_CONFIG", str(station_file))
    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(calibration))
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    monkeypatch.delenv("EGOCAP_CAPTURE_PLUGINS", raising=False)
    output = tmp_path / "recordings"
    monkeypatch.setattr(app_module, "_recording_output_root", lambda data_dir: output)
    start = capture_server_support.start_capture_server
    frozen = functools.partial(start, ic_faults={"sample_freeze"})
    monkeypatch.setattr(capture_server_support, "start_capture_server", frozen)
    server = _ServerThread(unused_tcp_port, config=ServerConfig(livekit_streams=(HEAD_STREAM,)))
    try:
        with TestClient(real_app) as client:
            context = client.app.state.recording_context
            auth = {"X-Control-Token": context.control_token}
            wait_for_capture(client.app.state.monitor)
            feed_the_room(client)
            wait_until_ready(client)
            context.coordinator.set_task("Pour water.")
            fields = {
                "name": "Bench A",
                "camera_roles": {"ego": "head_human_camera"},
                "required_devices": ["headset", "glove_left"],
            }
            bench = client.post("/api/stations", json=fields, headers=auth).json()["stations"][-1]["id"]
            client.post("/api/stations/select", json={"id": bench}, headers=auth)
            missing = "Left glove: not reported by the capture session; this station requires it"
            _poll_until_sync(lambda: client.get("/api/setup").json()["blocked_reason"] == missing)

            def page(action: str, **payload) -> dict:
                command = parse_recording_command(
                    {
                        "request_id": "r1",
                        "action": action,
                        "payload": {"batch_id": context.batch_id, **payload},
                        "operator_token": "sam",
                        "control_token": context.control_token,
                    }
                )
                return client.portal.call(handle_recording_command, command, context)

            # An ordinary take is held by any device the station requires, in the station's own sentence: it is
            # the reason the recording page shows beside Record, and the reason the command is refused with.
            assert context.snapshot()["not_ready_reason"] == missing
            refused = page("start_episode")
            assert (refused["outcome"], refused["reason"]) == ("rejected", missing)
            # The glove tool records with the gloves, so its take waits for them like an ordinary one.
            glove = client.post(f"{ROOT}/recording", json=GLOVE_TAKE, headers=auth)
            assert (glove.status_code, glove.json()) == (409, {"detail": missing})
            assert not output.exists() or not any(output.glob("session_*"))

            # The headset tool records no glove: its take starts, and it is not judged by the capture checks,
            # which would have set it aside for the tracking that did not change.
            started = client.post(f"{ROOT}/recording", json={**CAMERA_TAKE, "mode": "intrinsic"}, headers=auth)
            assert started.status_code == 200, started.json()
            time.sleep(FAULT_TAKE_SECONDS)
            stopped = client.post(f"{ROOT}/recording/stop", json={}, headers=auth).json()
            assert (stopped["phase"], stopped["problem"]) == ("saved", None), stopped
            kept = context.snapshot()["last_result"]
            assert (kept["outcome"], kept["qc_decision"], kept["location"]) == ("kept", "SKIPPED", stopped["take"])
            session, episode = kept["episode_id"].split("/")
            record = json.loads((output / session / ".recording" / f"{episode}.json").read_text())
            assert record["capture_checks_exempt"] is True and record["task"] == "Calibration: head camera"
            # The exemption and the tool's devices were that take's alone: Record is still held for the glove.
            assert context.snapshot()["not_ready_reason"] == missing
            again = page("start_episode")
            assert (again["outcome"], again["reason"]) == ("rejected", missing)
            # With the requirement cleared the same capture, recorded from the page, is judged and rejected.
            client.put(f"/api/stations/{bench}", json={"required_devices": []}, headers=auth)
            _poll_until_sync(lambda: context.snapshot()["ready_to_record"] is True)
            judged = page("start_episode")
            assert judged["outcome"] == "ok", judged["reason"]
            time.sleep(FAULT_TAKE_SECONDS)
            assert page("stop_episode", episode_id=judged["snapshot"]["current_episode_id"])["outcome"] == "ok"
            client.portal.call(context.coordinator.verdicts_published)
            result = context.snapshot()["last_result"]
            assert (result["outcome"], result["qc_decision"], result["media_removed"]) == (
                "quarantined",
                "FLAGGED_BAD",
                False,
            )
    finally:
        server.stop()


def test_the_real_application_refuses_every_take_in_the_stations_own_words_while_its_stations_file_is_unreadable(
    monkeypatch, unused_tcp_port, tmp_path
):
    """The real application against the real CaptureServer in its mock mode, started over a stations file that
    this build cannot read."""
    from egocap_web import app as app_module

    station_file = tmp_path / "station.yaml"
    station_file.write_text("video_sources: []\n", encoding="utf-8")
    monkeypatch.setenv("EGOCAP_STATION_CONFIG", str(station_file))
    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(tmp_path / "calibration"))
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    output = tmp_path / "recordings"
    monkeypatch.setattr(app_module, "_recording_output_root", lambda data_dir: output)
    (output / ".egocap").mkdir(parents=True)
    (output / ".egocap" / "stations.json").write_text("{ not a registry", encoding="utf-8")
    server = _ServerThread(unused_tcp_port, config=ServerConfig(livekit_streams=(HEAD_STREAM,)))
    unreadable = "Saved stations are unreadable. Adding a station replaces them"
    try:
        with TestClient(real_app) as client:
            context = client.app.state.recording_context
            auth = {"X-Control-Token": context.control_token}
            wait_for_capture(client.app.state.monitor)
            feed_the_room(client)
            context.coordinator.set_task("Pour water.")
            client.put("/api/operator-settings", json={"camera_roles": {"ego": "head_human_camera"}}, headers=auth)
            # The page's reason beside Record, the refused command and a tool's refused take say the one sentence.
            snapshot = context.snapshot()
            assert (snapshot["ready_to_record"], snapshot["not_ready_reason"]) == (False, unreadable)

            def record() -> dict:
                """Record, as the page sends it for the batch it shows."""
                command = parse_recording_command(
                    {
                        "request_id": "r1",
                        "action": "start_episode",
                        "payload": {"batch_id": context.batch_id},
                        "operator_token": "sam",
                        "control_token": context.control_token,
                    }
                )
                return client.portal.call(handle_recording_command, command, context)

            refused = record()
            assert (refused["outcome"], refused["reason"]) == ("rejected", unreadable)
            tool = client.post(f"{ROOT}/recording", json={**CAMERA_TAKE, "mode": "intrinsic"}, headers=auth)
            assert (tool.status_code, tool.json()) == (409, {"detail": unreadable})
            assert not any(output.glob("session_*"))
            # Adding a station replaces the file, and with that station in use a take starts.
            fields = {"name": "Bench A", "camera_roles": {"ego": "head_human_camera"}}
            bench = client.post("/api/stations", json=fields, headers=auth).json()["stations"][-1]["id"]
            client.post("/api/stations/select", json={"id": bench}, headers=auth)
            _poll_until_sync(lambda: context.snapshot()["ready_to_record"] is True)
            started = record()
            assert (started["outcome"], started["reason"]) == ("ok", None)
    finally:
        server.stop()


GLOVE_ROUTES = [
    ("post", "/glove/session", {"take": None, "samples": 40}),
    ("get", "/glove/session", None),
    ("get", "/glove/session/samples/0", None),
    ("get", "/glove/session/samples/0/frame", None),
    ("post", "/glove/session/fit", {"clicks": []}),
    ("post", "/glove/session/reset", {}),
    ("post", "/glove/session/install", {"operator": "alex"}),
]


def test_the_real_application_serves_every_calibration_route_and_each_asks_for_the_token(
    monkeypatch, unused_tcp_port, tmp_path
):
    from egocap_web import app as app_module

    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(tmp_path / "calibration"))
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    monkeypatch.delenv("EGOCAP_STATION_CONFIG", raising=False)
    monkeypatch.setattr(app_module, "_recording_output_root", lambda data_dir: tmp_path / "recordings")
    with TestClient(real_app) as client:
        # Registered, and not the catch-all's 404: the camera tool's routes, the glove tool's and the
        # rectification tool's alike.
        for method, path, body in [*ROUTES, *GLOVE_ROUTES, *RECTIFICATION_ROUTES]:
            refused = call(client, method, path, body)
            assert (refused.status_code, refused.json()) == (403, {"detail": "control token rejected"}), path
        auth = {"X-Control-Token": client.app.state.recording_context.control_token}
        session = client.get(f"{ROOT}/glove/session", headers=auth)
        assert session.status_code == 404 and "labelling session" in session.json()["detail"]
        # The glove routes ask the calibration service which take is meant; none was recorded yet.
        client.put("/api/operator-settings", json={"camera_roles": {"ego": "head_human_camera"}}, headers=auth)
        client.get(ROOT, headers=auth)
        prepared = client.post(f"{ROOT}/glove/session", json={"take": None, "samples": 40}, headers=auth)
        assert (prepared.status_code, prepared.json()) == (404, {"detail": "record a calibration take first"})
        assert client.get(ROOT, headers=auth).json()["glove_session"] is None
        # The listing was planned on the planning worker, which the application lets go when it stops.
        assert client.get(f"{ROOT}/rectification", headers=auth).status_code == 200
        assert rectification_service._PLANNER is not None
    assert rectification_service._PLANNER is None


def test_the_real_application_records_a_calibration_take_and_gives_the_operators_task_back(
    monkeypatch, unused_tcp_port, tmp_path
):
    """The real application against the real CaptureServer in its mock mode."""
    from egocap_web import app as app_module

    station_file = tmp_path / "station.yaml"
    station_file.write_text("video_sources: []\n", encoding="utf-8")
    monkeypatch.setenv("EGOCAP_STATION_CONFIG", str(station_file))
    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(tmp_path / "calibration"))
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    output = tmp_path / "recordings"
    monkeypatch.setattr(app_module, "_recording_output_root", lambda data_dir: output)
    server = _ServerThread(unused_tcp_port, config=ServerConfig(livekit_streams=(HEAD_STREAM,)))
    try:
        with TestClient(real_app) as client:
            service = client.app.state.calibration
            assert isinstance(service, CalibrationService)
            context = client.app.state.recording_context
            # The recording page has the tool put the operator's task back before it publishes or starts a take.
            assert context.settle_tools == service.settle
            auth = {"X-Control-Token": context.control_token}
            assert client.get(ROOT).status_code == 403
            monitor = client.app.state.monitor
            wait_for_capture(monitor)
            feed_the_room(client)
            wait_until_ready(client)
            context.coordinator.set_task("Pour water.", task_details="left hand")
            take_request = {**CAMERA_TAKE, "mode": "intrinsic"}
            # The recorder's LiveKit feed is watched, so a camera that arrives that way is guided by the frames
            # a take is fed; the calibration service reads the frames it notes.
            feed = context.coordinator._livekit_source
            assert isinstance(feed, WatchedLiveKitSource) and feed._frames is service._decoded_frames
            # The station's lens file, as every session of a run that corrects nothing carries it.
            lens = json.dumps(good_record(), indent=2).encode()
            (tmp_path / "calibration").mkdir()
            (tmp_path / "calibration" / "head_camera_intrinsics.json").write_bytes(lens)

            # With no station in use and no role assigned there is no camera to calibrate.
            none = client.post(f"{ROOT}/recording", json=take_request, headers=auth)
            assert (none.status_code, none.json()) == (
                409,
                {"detail": "no camera is assigned to the head camera role"},
            )
            roles = {"camera_roles": {"ego": "head_human_camera"}}
            assert client.put("/api/operator-settings", json=roles, headers=auth).status_code == 200
            overview = client.get(ROOT, headers=auth).json()
            assert overview["cameras"][0] == {
                "role": "ego",
                "camera": "head_human_camera",
                "video_room": True,
                "intrinsics_file": "head_camera_intrinsics.json",
                "default_model": "pinhole",
                "rectified": False,
                "rectification_waits": False,
                # Said before the take: the mock camera sends another size of picture than the station's lens
                # file was solved at, so a lens take would replace that file and a position take contradict it.
                "picture_notes": {
                    "lens": (
                        "head_camera_intrinsics.json was solved on a 640x480 picture, and this camera now sends "
                        "1280x720. A solve from this take replaces it with one for the new size: if the size "
                        "changed by mistake, set the camera's picture mode back before recording"
                    ),
                    "position": (
                        "head_camera_intrinsics.json is for a 640x480 picture, and this camera now sends "
                        "1280x720, so the camera's position cannot be solved against it. Solve the lens as "
                        "well, or set the camera's picture mode back before recording"
                    ),
                },
            }
            assert overview["recording"] is None and overview["glove_session"] is None

            started = client.post(f"{ROOT}/recording", json=take_request, headers=auth)
            assert started.status_code == 200, started.json()
            assert started.json()["phase"] == "recording" and started.json()["camera"] == "head_human_camera"
            snapshot = context.snapshot()
            assert snapshot["task_text"] == "Calibration: head camera" and snapshot["episode_phase"] == "RECORDING"
            # Frames must flow into the take before it is stopped, or the integrity check rejects it as empty.
            time.sleep(0.4)
            polled = client.get(f"{ROOT}/recording", headers=auth).json()
            assert polled["phase"] == "recording" and polled["guide"]["available"] is True
            # Beside the newest tracking sample the monitor keeps the ones that arrived just before it, in
            # order, for a guide that takes each of them. Asked on the loop, where they are written.
            kept, newest = client.portal.call(
                lambda: (monitor.preview.tracking_after(None), monitor.preview.tracking())
            )
            assert len(kept) > 1 and kept[-1] is newest
            assert all(later.sequence > earlier.sequence for earlier, later in zip(kept, kept[1:], strict=False))
            assert newest.received_monotonic - kept[0].received_monotonic <= TRACKING_HISTORY_SECONDS
            # A take that solves the lens alone takes none of them for its guide.
            assert service._recording.track_seconds == -math.inf
            # The mock tracks the headset and both controllers, so the take is getting its tracking rows.
            assert polled["guide"]["tracking_recorded"] is True and polled["guide"]["headset_tracked"] is True
            assert polled["guide"]["controllers_tracked"] == {"left": True, "right": True}
            # The mock camera shows no board, which the guide says; the preview is the live picture.
            assert polled["guide"]["board_visible"] is False and polled["guide"]["hints"]
            assert polled["preview"]["width"] > 0 and image_of(polled["preview"]["jpeg"]) is not None

            stopped = client.post(f"{ROOT}/recording/stop", json={}, headers=auth).json()
            assert stopped["phase"] == "saved", stopped
            episode = output / stopped["take"]
            assert (episode / "zarr.json").is_file() and (episode / "head_human_camera.mp4").is_file()
            # No launcher named a streams state: nothing is corrected. The session carries the station's files
            # under their own names, the lens under the role's, the record of which camera filled each role,
            # and no record of a rectification and no second lens file.
            carried = sorted(path.name for path in episode.parent.glob("*.json"))
            assert carried == ["camera_roles.json", "head_camera_intrinsics.json"]
            assert (episode.parent / "head_camera_intrinsics.json").read_bytes() == lens
            roles = (episode.parent / "camera_roles.json").read_bytes()
            assert json.loads(roles)["camera_roles"]["ego"] == "head_human_camera"
            assets = dict(zarr.open_group(str(episode), mode="r").attrs)["calibration_assets"]
            assert assets == {
                "head_camera_intrinsics.json": hashlib.sha256(lens).hexdigest(),
                "camera_roles.json": hashlib.sha256(roles).hexdigest(),
            }
            # The take was recorded under the calibration task, and the operator's own is back on the page.
            manifest = json.loads((episode.parent / ".recording" / f"{episode.name}.json").read_text())
            assert (manifest["task"], manifest["operator"]) == ("Calibration: head camera", "alex")
            snapshot = context.snapshot()
            assert (snapshot["task_text"], snapshot["task_details"]) == ("Pour water.", "left hand")
            assert json.loads((tmp_path / "calibration" / ".calibration_board.json").read_text()) == BOARD
            # The station's directory holds what was put there and the board note, and nothing of a run.
            assert sorted(path.name for path in (tmp_path / "calibration").iterdir()) == [
                ".calibration_board.json",
                "head_camera_intrinsics.json",
            ]

            # Solving the take just saved: there is no board in it, which the library says in its own words.
            solve = {**SOLVE, "mode": "intrinsic"}
            assert client.post(f"{ROOT}/camera/solve", json=solve, headers=auth).status_code == 200
            failed = wait_for_the_solve(client, auth)
            assert failed["state"] == "failed" and failed["take"] == stopped["take"]
            assert failed["error"].startswith("The board was not found in any frame of head_human_camera.")
            assert {tool["id"]: tool["available"] for tool in client.get("/api/tools").json()["tools"]} == {
                "headset_calibration": True,
                "wrist_camera_calibration": True,
                "glove_calibration": True,
                "glove_offset": True,
                "rectification": True,
            }

            # A second take, stopped from the recording page and never polled by the tool: the recorder's own
            # result settles it, and the task text goes back without any calibration request arriving.
            again = client.post(f"{ROOT}/recording", json=take_request, headers=auth).json()
            assert again["phase"] == "recording" and context.snapshot()["task_text"] == "Calibration: head camera"
            time.sleep(0.4)
            client.portal.call(context.coordinator.stop_episode, context.snapshot()["current_episode_id"])
            _poll_until_sync(lambda: context.snapshot()["task_text"] == "Pour water.")
            settled = client.get(f"{ROOT}/recording", headers=auth).json()
            assert settled["phase"] == "saved" and settled["take"] != stopped["take"]
            assert (output / settled["take"] / "zarr.json").is_file()
            # And one discarded there is reported as discarded, not as cancelled by the tool.
            client.post(f"{ROOT}/recording", json=take_request, headers=auth)
            client.portal.call(context.coordinator.discard_episode, context.snapshot()["current_episode_id"])
            discarded = client.get(f"{ROOT}/recording", headers=auth).json()
            assert (discarded["phase"], discarded["problem"]) == ("failed", "the take was discarded")
            assert context.snapshot()["task_text"] == "Pour water."

            # The glove tool's take needs the headset calibrated, then follows the mock's real tracking payload.
            glove = {"tool": "glove", "operator": "alex"}
            uncalibrated = client.post(f"{ROOT}/recording", json=glove, headers=auth)
            assert uncalibrated.status_code == 409
            assert uncalibrated.json()["detail"].startswith("calibrate the headset first")
            calibration = tmp_path / "calibration"
            # Solved at the size of the picture the mock camera sends: the guide refuses to look through
            # intrinsics that are for a picture of another shape.
            live_size = [polled["preview"]["width"], polled["preview"]["height"]]
            (calibration / "head_camera_intrinsics.json").write_text(
                json.dumps(good_record(image_size_wh=live_size))
            )
            # A position another tool wrote, for another tracking source's head poses, is not built on.
            foreign = {"T_headset_camera": synthetic.T_HEADSET_CAMERA.tolist()}
            (calibration / "head_camera_extrinsics.json").write_text(json.dumps(foreign))
            untrusted = client.post(f"{ROOT}/recording", json=glove, headers=auth)
            assert (untrusted.status_code, untrusted.json()) == (
                409,
                {
                    "detail": "calibrate the headset first: head_camera_extrinsics.json does not state its "
                    "pose source: calibrate again to stamp it"
                },
            )
            files = {row["name"]: row for row in client.get(ROOT, headers=auth).json()["files"]}
            assert files["head_camera_extrinsics.json"]["problem"].endswith("calibrate again to stamp it")
            (calibration / "head_camera_extrinsics.json").write_text(json.dumps(POSITION))
            hands = client.post(f"{ROOT}/recording", json=glove, headers=auth).json()
            assert (hands["tool"], hands["camera"], hands["phase"]) == ("glove", "head_human_camera", "recording")
            assert context.snapshot()["task_text"] == "Calibration: controller–glove offset"
            guide = hands["guide"]
            assert guide["available"] is True and sorted(guide["hands"]) == ["left", "right"]
            assert isinstance(guide["head_tracked"], bool) and isinstance(guide["ready"], bool) and guide["hints"]
            cancelled = client.post(f"{ROOT}/recording/cancel", json={}, headers=auth).json()
            assert (cancelled["phase"], cancelled["problem"]) == ("failed", "cancelled")
            assert context.snapshot()["task_text"] == "Pour water."
    finally:
        server.stop()


def recorded_video_size(path: Path) -> tuple[int, int]:
    """The (width, height) of a recorded video file."""
    capture = cv2.VideoCapture(str(path))
    try:
        return int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()


def test_the_real_application_refuses_the_lens_of_a_corrected_camera_and_records_what_was_done_in_its_sessions(
    monkeypatch, unused_tcp_port, tmp_path
):
    """The real application against the real CaptureServer in its mock mode, started as the launcher starts it
    when it has the camera bridge correct the head camera's picture."""
    from egocap_web import app as app_module

    station_file = tmp_path / "station.yaml"
    station_file.write_text("video_sources: []\n", encoding="utf-8")
    # What the launcher writes of the stream it corrected: the plan's own record and the table's facts.
    applied = launcher_applied(good_record(), (640, 480), SMALL_CHOICE)
    stream = {
        "stream": "head",
        "role": "ego",
        "source_size_wh": [640, 480],
        "divisor": 1,
        "published_size_wh": [640, 480],
        "rectification": applied,
    }
    run = tmp_path / "run"
    run.mkdir()
    state = {"version": 1, "written_at": "2026-03-04T08:00:00+00:00", "cameras": {"head_human_camera": stream}}
    (run / "streams_state.json").write_text(json.dumps(state))
    # The station's lens file, which the launcher built the correction from, with files a session also carries.
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    station_lens = json.dumps(good_record()).encode()
    (calibration / "head_camera_intrinsics.json").write_bytes(station_lens)
    (calibration / "head_camera_extrinsics.json").write_text(json.dumps(POSITION))
    assert applied["calibration"]["sha256"] == hashlib.sha256(station_lens).hexdigest()
    monkeypatch.setenv(STREAMS_STATE_ENV, str(run / "streams_state.json"))
    monkeypatch.setenv("EGOCAP_STATION_CONFIG", str(station_file))
    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(tmp_path / "calibration"))
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    output = tmp_path / "recordings"
    monkeypatch.setattr(app_module, "_recording_output_root", lambda data_dir: output)
    # The camera whose picture the launcher corrected is the size the correction was built for.
    small_head = head_stream_of_size(640, 480)
    server = _ServerThread(unused_tcp_port, config=ServerConfig(livekit_streams=(small_head,)))
    try:
        with TestClient(real_app) as client:
            context = client.app.state.recording_context
            auth = {"X-Control-Token": context.control_token}
            monitor = client.app.state.monitor
            wait_for_capture(monitor)
            feed_the_room(client, small_head)
            context.coordinator.set_task("Pour water.")
            client.put("/api/operator-settings", json={"camera_roles": {"ego": "head_human_camera"}}, headers=auth)
            overview = client.get(ROOT, headers=auth).json()
            assert overview["cameras"][0]["rectified"] is True
            # A copy of the run's that went away is written again before a session opens: the coordinator is
            # given that file work to do in a thread, and its configuration does none.
            copies = sorted(run.glob("session_*.json"))
            assert copies
            copies[0].unlink()
            app_module._session_calibration_assets(context.coordinator.before_session_opens.__self__)
            assert not copies[0].exists()
            assert context.coordinator.before_session_opens() is None and copies[0].is_file()
            # The lens of a camera whose video is being corrected is not calibrated, by take or by solve.
            lens = client.post(f"{ROOT}/recording", json={**CAMERA_TAKE, "mode": "intrinsic"}, headers=auth)
            assert (lens.status_code, lens.json()) == (409, {"detail": RECTIFIED_NOW})
            solve = client.post(f"{ROOT}/camera/solve", json={**SOLVE, "mode": "intrinsic"}, headers=auth)
            assert (solve.status_code, solve.json()) == (409, {"detail": RECTIFIED_NOW})

            # The rectification tool shows what the run applies: built from the installed lens, and not saved.
            listing = client.get(f"{ROOT}/rectification", headers=auth).json()
            head = listing["cameras"][0]
            assert head["stream"] == {"source_size_wh": [640, 480], "divisor": 1, "published_size_wh": [640, 480]}
            assert (head["applied"]["plan_matches"], head["applied"]["calibration_matches"]) == (False, True)
            assert head["applied"]["output_size_wh"] == [640, 480] and listing["restart_needed"] is True
            change = {"cameras": {"ego": {"enabled": True, **SMALL_CHOICE}}}
            saved = client.put(f"{ROOT}/rectification/plan", json=change, headers=auth).json()
            assert saved["cameras"][0]["applied"]["plan_matches"] is True and saved["restart_needed"] is False
            assert client.get(ROOT, headers=auth).json()["rectification"] == {
                "restart_needed": False,
                "streams_reported": True,
                "notes": [],
            }
            # A lens installed while the run goes on is the station's from now on, and is not the glass this
            # run's video passes through.
            later = json.dumps(good_record(calibrated_at="2026-03-05T09:00:00+00:00")).encode()
            (calibration / "head_camera_intrinsics.json").write_bytes(later)

            wait_until_ready(client)
            # A take of the camera's position is recorded, and its session says what was done to its pictures.
            started = client.post(f"{ROOT}/recording", json={**CAMERA_TAKE, "mode": "extrinsic"}, headers=auth)
            assert started.status_code == 200, started.json()
            assert started.json()["model"] is None
            time.sleep(0.4)
            # The position is solved, so the guide is handed the head poses that arrived since the take began,
            # out of the monitor's own run of tracking samples, on the clock its pictures are timed on.
            assert client.get(f"{ROOT}/recording", headers=auth).json()["phase"] == "recording"
            recording = client.app.state.calibration._recording
            assert recording.track_handed is not None and recording.track_anchor is not None
            # The last pose handed over lies about now on that clock: where it arrived, give or take what
            # the capture server's own spacing moves it by.
            assert abs(time.monotonic() - recording.track_seconds) < 2.0
            stopped = client.post(f"{ROOT}/recording/stop", json={}, headers=auth).json()
            assert stopped["phase"] == "saved", stopped
            episode = output / stopped["take"]
            # The video is the size the correction was built for, which is what its saved intrinsics describe.
            assert recorded_video_size(episode / "head_human_camera.mp4") == (640, 480)
            carried = episode.parent / "rectification.json"
            assert json.loads(carried.read_text()) == {"version": 1, "cameras": {"head_human_camera": applied}}
            # Copied and hashed like the calibration files, from the one file written when the backend started.
            source = run / "session_rectification.json"
            assert carried.read_bytes() == source.read_bytes()
            assets = dict(zarr.open_group(str(episode), mode="r").attrs)["calibration_assets"]
            assert assets["rectification.json"] == hashlib.sha256(carried.read_bytes()).hexdigest()
            # Under the role's own name the session holds the camera its video was recorded with: the
            # corrected one, exactly as the planner records it.
            planned = launcher_plan(good_record(), (640, 480), SMALL_CHOICE).metadata(
                calibration_file="head_camera_intrinsics.json",
                calibration_sha256=hashlib.sha256(station_lens).hexdigest(),
            )
            camera = episode.parent / "head_camera_intrinsics.json"
            assert json.loads(camera.read_text()) == json.loads(json.dumps(planned))
            assert camera.read_bytes() == (run / "session_head_camera_intrinsics.json").read_bytes()
            recorded_with = files.load_intrinsics(camera)
            assert recorded_with.image_size_wh == (640, 480) and not recorded_with.dist.any()
            assert recorded_with.K.tolist() == applied["K"]
            # And under the role's lens name the lens the correction was built from, byte for byte: the file
            # the launcher read, not the one installed since.
            assert (episode.parent / "head_camera_lens_intrinsics.json").read_bytes() == station_lens != later
            # The station's other files are carried as ever.
            assert json.loads((episode.parent / "head_camera_extrinsics.json").read_text()) == POSITION
            assert sorted(path.name for path in episode.parent.glob("*.json")) == [
                "camera_roles.json",
                "head_camera_extrinsics.json",
                "head_camera_intrinsics.json",
                "head_camera_lens_intrinsics.json",
                "rectification.json",
            ]
            for name in ("head_camera_intrinsics.json", "head_camera_lens_intrinsics.json"):
                assert assets[name] == hashlib.sha256((episode.parent / name).read_bytes()).hexdigest()
            # Which is what tells every later reader that this video is of the corrected camera.
            seen = camera_as_recorded(episode, "head_human_camera", calibration)
            assert seen.rectified and seen.intrinsics.K.tolist() == applied["K"]
            # The library reads the session by the same layout: the camera the take saw, and the lens beside it.
            at_session = rectification_files.camera_as_recorded(episode, "head_human_camera", camera)
            assert at_session.rectified and at_session.intrinsics.K.tolist() == applied["K"]
            assert rectification_files.lens_file_in(episode.parent, "ego") == (
                episode.parent / "head_camera_lens_intrinsics.json"
            )
    finally:
        server.stop()


def test_the_real_application_holds_a_take_in_its_own_words_while_a_file_of_the_runs_sessions_cannot_be_had(
    monkeypatch, unused_tcp_port, tmp_path
):
    """The real application against the real CaptureServer in its mock mode, in a run that corrects the head
    camera from a lens file that is no longer the station's when the backend starts."""
    from egocap_web import app as app_module

    station_file = tmp_path / "station.yaml"
    station_file.write_text("video_sources: []\n", encoding="utf-8")
    applied = launcher_applied(good_record(), (640, 480), SMALL_CHOICE)
    stream = {
        "stream": "head",
        "role": "ego",
        "source_size_wh": [640, 480],
        "divisor": 1,
        "rectification": applied,
    }
    run = tmp_path / "run"
    run.mkdir()
    (run / "streams_state.json").write_text(json.dumps({"version": 1, "cameras": {"head_human_camera": stream}}))
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    replaced = json.dumps(good_record(calibrated_at="2026-03-05T09:00:00+00:00"))
    (calibration / "head_camera_intrinsics.json").write_text(replaced)
    monkeypatch.setenv(STREAMS_STATE_ENV, str(run / "streams_state.json"))
    monkeypatch.setenv("EGOCAP_STATION_CONFIG", str(station_file))
    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(calibration))
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    output = tmp_path / "recordings"
    monkeypatch.setattr(app_module, "_recording_output_root", lambda data_dir: output)
    held = (
        "head_camera_intrinsics.json is no longer the lens calibration this run's correction was built from, so "
        "no take can be recorded; start the capture stack again"
    )
    # The camera whose picture the launcher corrected is the size the correction was built for.
    small_head = head_stream_of_size(640, 480)
    server = _ServerThread(unused_tcp_port, config=ServerConfig(livekit_streams=(small_head,)))
    try:
        with TestClient(real_app) as client:
            context = client.app.state.recording_context
            auth = {"X-Control-Token": context.control_token}
            monitor = client.app.state.monitor
            wait_for_capture(monitor)
            feed_the_room(client, small_head)
            context.coordinator.set_task("Pour water.")
            client.put("/api/operator-settings", json={"camera_roles": {"ego": "head_human_camera"}}, headers=auth)
            # The session could not carry the lens its video passes through: no take, from either page, and
            # neither is told where the missing copy would lie.
            position = {**CAMERA_TAKE, "mode": "extrinsic"}
            refused = client.post(f"{ROOT}/recording", json=position, headers=auth)
            assert (refused.status_code, refused.json()) == (409, {"detail": held})
            command = parse_recording_command(
                {
                    "request_id": "r1",
                    "action": "start_episode",
                    "payload": {"batch_id": context.batch_id},
                    "operator_token": "sam",
                    "control_token": context.control_token,
                }
            )
            started = client.portal.call(handle_recording_command, command, context)
            assert (started["outcome"], started["reason"]) == ("rejected", held)
            assert str(tmp_path) not in refused.text and str(tmp_path) not in json.dumps(started)
            assert context.snapshot()["task_text"] == "Pour water."
            assert not output.exists() or not list(output.rglob("episode_*"))
            # With the lens the launcher read back in its place, the next take finds it and is recorded.
            (calibration / "head_camera_intrinsics.json").write_text(json.dumps(good_record()))
            assert context.coordinator.before_session_opens() is None
            wait_until_ready(client)
            again = client.post(f"{ROOT}/recording", json=position, headers=auth)
            assert again.status_code == 200, again.json()
            time.sleep(0.4)
            stopped = client.post(f"{ROOT}/recording/stop", json={}, headers=auth).json()
            assert stopped["phase"] == "saved", stopped
            session = (output / stopped["take"]).parent
            assert recorded_video_size(output / stopped["take"] / "head_human_camera.mp4") == (640, 480)
            assert (session / "head_camera_lens_intrinsics.json").read_text() == json.dumps(good_record())
            assert (session / "rectification.json").is_file()
    finally:
        server.stop()


@pytest.mark.parametrize("damage", ["missing", "truncated", "another-version"])
def test_the_real_application_holds_every_take_while_the_launchers_report_cannot_be_read(
    monkeypatch, unused_tcp_port, tmp_path, damage
):
    """The real application against the real CaptureServer in its mock mode, started by a launcher whose
    report of the camera streams the backend cannot use."""
    from egocap_web import app as app_module

    station_file = tmp_path / "station.yaml"
    station_file.write_text("video_sources: []\n", encoding="utf-8")
    applied = launcher_applied(good_record(), (640, 480), SMALL_CHOICE)
    stream = {
        "stream": "head",
        "role": "ego",
        "source_size_wh": [640, 480],
        "divisor": 1,
        "rectification": applied,
    }
    state = {"version": 1, "cameras": {"head_human_camera": stream}}
    run = tmp_path / "run"
    run.mkdir()
    report = run / "streams_state.json"
    if damage == "truncated":
        report.write_text(json.dumps(state)[:200])
    elif damage == "another-version":
        report.write_text(json.dumps({**state, "version": 2}))
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    (calibration / "head_camera_intrinsics.json").write_text(json.dumps(good_record()))
    monkeypatch.setenv(STREAMS_STATE_ENV, str(report))
    monkeypatch.setenv("EGOCAP_STATION_CONFIG", str(station_file))
    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(calibration))
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    output = tmp_path / "recordings"
    monkeypatch.setattr(app_module, "_recording_output_root", lambda data_dir: output)
    server = _ServerThread(unused_tcp_port, config=ServerConfig(livekit_streams=(HEAD_STREAM,)))
    try:
        with TestClient(real_app) as client:
            context = client.app.state.recording_context
            auth = {"X-Control-Token": context.control_token}
            monitor = client.app.state.monitor
            wait_for_capture(monitor)
            feed_the_room(client)
            context.coordinator.set_task("Pour water.")
            client.put("/api/operator-settings", json={"camera_roles": {"ego": "head_human_camera"}}, headers=auth)
            # Not "not corrected", as if it were known: null, and the note that says why and what to do.
            overview = client.get(ROOT, headers=auth).json()
            assert overview["cameras"][0]["rectified"] is None
            assert overview["rectification"] == {
                "restart_needed": False,
                "streams_reported": False,
                "notes": [STREAMS_UNREAD_NOTE],
            }
            listing = client.get(f"{ROOT}/rectification", headers=auth).json()
            assert (listing["streams_reported"], listing["notes"]) == (False, [STREAMS_UNREAD_NOTE])
            # The lens of a camera the bridge may be correcting is not calibrated, by take or by solve.
            lens = client.post(f"{ROOT}/recording", json={**CAMERA_TAKE, "mode": "intrinsic"}, headers=auth)
            assert (lens.status_code, lens.json()) == (409, {"detail": RECTIFIED_UNKNOWN})
            solve = client.post(f"{ROOT}/camera/solve", json={**SOLVE, "mode": "intrinsic"}, headers=auth)
            assert (solve.status_code, solve.json()) == (409, {"detail": RECTIFIED_UNKNOWN})
            # No other take is recorded either: its session could not say whether its video is corrected.
            position = client.post(f"{ROOT}/recording", json={**CAMERA_TAKE, "mode": "extrinsic"}, headers=auth)
            assert (position.status_code, position.json()) == (409, {"detail": STREAMS_UNREAD_HOLDS_RECORDING})
            # The recording page's own take is held by the same sentence, and the operator's task is untouched.
            command = parse_recording_command(
                {
                    "request_id": "r1",
                    "action": "start_episode",
                    "payload": {"batch_id": context.batch_id},
                    "operator_token": "sam",
                    "control_token": context.control_token,
                }
            )
            started = client.portal.call(handle_recording_command, command, context)
            assert started["outcome"] != "ok" and started["reason"] == STREAMS_UNREAD_HOLDS_RECORDING
            assert context.snapshot()["task_text"] == "Pour water."
            assert not output.exists() or not list(output.rglob("episode_*"))
            # Nothing was written beside the launcher's file for a run of which nothing is known.
            assert sorted(path.name for path in run.iterdir()) == ([] if damage == "missing" else [report.name])
    finally:
        server.stop()


async def test_both_tools_routes_answer_through_one_helper():
    """What a service returned, or the refusal it raised with what it carries: written once, for both route
    modules."""
    from egocap_web import calibration_common

    async def returns() -> dict:
        return {"phase": "idle"}

    async def refuses() -> dict:
        raise calibration_common.CalibrationRefusal(409, "a take is being recorded", {"role": "ego"})

    answered = await calibration_common.answer(returns())
    assert (answered.status_code, json.loads(answered.body)) == (200, {"phase": "idle"})
    assert answered.headers["cache-control"] == "no-store"
    refused = await calibration_common.answer(refuses())
    assert (refused.status_code, json.loads(refused.body)) == (
        409,
        {"role": "ego", "detail": "a take is being recorded"},
    )
    for module in (calibration_routes, rectification_routes):
        assert module.answer is calibration_common.answer
        assert not hasattr(module, "_answer")
