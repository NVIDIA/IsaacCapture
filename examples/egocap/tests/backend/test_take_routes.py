# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The rectification tool's routes for kept takes: who is admitted to each, and choosing a take, looking through
it and writing its corrected copy as the page sends and reads them, over a small application that holds only
these routes."""

from __future__ import annotations

import asyncio
import base64
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from egocap.calibration.files import HEAD_INTRINSICS
from egocap_web import glove_offset_routes, rectification_routes
from egocap_web.recordings import BROWSING_OFF
from egocap_web.rectification_service import RectificationService
from egocap_web.rectified_copy import (
    COPY_RUNNING,
    NO_COPY_RUNNING,
    TAKE_STARTING,
    RectifiedCopyService,
    copy_options,
)
from egocap_web.streams_state import StreamsState
from egocap_web.take_inspection import TakeInspection
from tests.backend.kept_takes import HEAD, TakeHostDouble, freeze, number_of, snapshot, write_kept_take
from tests.recording.unit.calibration_rectify_helpers import good_record

TOKEN = "t" * 43
AUTH = {"X-Control-Token": TOKEN}
ROOT = "/api/calibration/rectification"
TAKE = "session_a/episode_0"
GEOMETRY = {"output_size_wh": [320, 240], "balance": 0.0, "fov_scale": 1.0, "allow_border": False, "K": None}
FRAME = {"take": TAKE, "camera": HEAD, "role": "ego", "frame": 2, "geometry": GEOMETRY, "max_side": 320}
COPY = {"take": TAKE, "cameras": {HEAD: "ego"}, "geometry": GEOMETRY, "encoder": "opencv_mp4v"}
#: The routes that list the recording output or show a recorded frame, and the routes of the copy.
TAKE_ROUTES = [("get", "/takes", None), ("get", f"/take?take={TAKE}", None), ("post", "/take/frame", FRAME)]
COPY_ROUTES = [("get", "/copy", None), ("post", "/copy", COPY), ("post", "/copy/cancel", {})]
BUSY = "finish the take being recorded first"


@pytest.fixture(autouse=True)
def recordings_may_be_browsed(monkeypatch):
    # The take tools are held to the recordings browser's switch; a test of the switch sets it for itself.
    monkeypatch.setenv("EGOCAP_RECORDINGS_ENABLED", "1")


class TakeStartsAfterTheCopy(TakeHostDouble):
    """A recorder that is idle while a copy is admitted and writes a take from then on."""

    asked = 0

    def take_in_progress(self) -> str | None:
        # A start asks twice, around looking for its take; whoever asks after that is the running copy.
        self.asked += 1
        return None if self.asked <= 2 else BUSY


def station(
    tmp_path: Path, ready: bool = True, token: bool = True, host_kind: type[TakeHostDouble] = TakeHostDouble
) -> tuple[FastAPI, TakeHostDouble]:
    """A small application with only the rectification routes, over one station's stand-ins and one kept take."""
    output = tmp_path / "recordings"
    write_kept_take(output / TAKE, {HEAD: 6})
    freeze(output / "session_a", HEAD_INTRINSICS, good_record(camera=HEAD))
    host = host_kind(tmp_path / "calibration", output)
    small = FastAPI()
    small.include_router(rectification_routes.router)
    if token:
        small.state.recording_context = SimpleNamespace(control_token=TOKEN)
    if ready:
        small.state.calibration = host
        small.state.rectification = RectificationService(host=host, streams=StreamsState(), output_root=output)
    return small, host


def call(client: TestClient, method: str, path: str, body, headers=None):
    arguments = {"headers": headers} if body is None else {"headers": headers, "json": body}
    return getattr(client, method)(f"{ROOT}{path}", **arguments)


def picture_of(view: dict) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(base64.b64decode(view["jpeg"]), dtype=np.uint8), cv2.IMREAD_COLOR)


@pytest.mark.parametrize(("method", "path", "body"), TAKE_ROUTES)
def test_the_routes_that_read_recordings_admit_whom_the_recordings_browser_admits(tmp_path, method, path, body):
    small, host = station(tmp_path)
    with TestClient(small) as client:
        # No credential, or a wrong one: the recordings browser's own answer.
        for headers in (None, {"X-Control-Token": "wrong"}, {"X-Control-Token": TOKEN[:-1] + "x"}):
            refused = call(client, method, path, body, headers)
            assert refused.status_code == 401
            assert refused.json() == {"detail": "enter the control token to browse recordings"}
            assert refused.headers["cache-control"] == "no-store"
        # A request a browser marks as coming from another site is refused whatever it carries.
        for elsewhere in ({"Sec-Fetch-Site": "cross-site"}, {"Origin": "https://elsewhere.example"}):
            refused = call(client, method, path, body, {**AUTH, **elsewhere})
            assert (refused.status_code, refused.json()) == (403, {"detail": "origin not allowed"})
        # The page's own requests are admitted.
        own = {**AUTH, "Sec-Fetch-Site": "same-origin", "Origin": "http://testserver"}
        assert call(client, method, path, body, own).status_code == 200
    # Nothing was resolved or read for a caller that was not admitted.
    assert len(host.resolved) == (0 if path == "/takes" else 1)


@pytest.mark.parametrize(("method", "path", "body"), TAKE_ROUTES)
def test_the_routes_that_read_recordings_answer_that_they_are_not_available_before_the_application_is(
    tmp_path, method, path, body
):
    (tmp_path / "starting").mkdir()
    starting, _ = station(tmp_path / "starting", ready=False, token=False)
    with TestClient(starting) as client:
        before = call(client, method, path, body, AUTH)
    assert (before.status_code, before.json()) == (503, {"detail": "recordings are not available yet"})
    small, _ = station(tmp_path)
    del small.state.rectification
    with TestClient(small) as client:
        without = call(client, method, path, body, AUTH)
    assert (without.status_code, without.json()) == (503, {"detail": "calibration is not available yet"})
    assert without.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(("method", "path", "body"), COPY_ROUTES)
def test_the_routes_of_the_copy_need_the_application_and_the_control_token(tmp_path, method, path, body):
    (tmp_path / "starting").mkdir()
    starting, _ = station(tmp_path / "starting", ready=False)
    with TestClient(starting) as client:
        before = call(client, method, path, body, AUTH)
    assert (before.status_code, before.json()) == (503, {"detail": "calibration is not available yet"})
    small, host = station(tmp_path)
    kept = snapshot(tmp_path)
    with TestClient(small) as client:
        for headers in (None, {"X-Control-Token": "wrong"}):
            refused = call(client, method, path, body, headers)
            assert (refused.status_code, refused.json()) == (403, {"detail": "control token rejected"})
            assert refused.headers["cache-control"] == "no-store"
    # Nothing was started for a caller without the credential.
    assert host.resolved == [] and snapshot(tmp_path) == kept
    del small.state.rectification
    with TestClient(small) as client:
        without = call(client, method, path, body, AUTH)
    assert (without.status_code, without.json()) == (503, {"detail": "calibration is not available yet"})


#: What a station that left the recordings browser off refuses: listing, describing, showing, and copying.
HELD_TO_THE_SWITCH = [*TAKE_ROUTES, ("post", "/copy", COPY)]


@pytest.mark.parametrize("switch", [None, "0"])
@pytest.mark.parametrize(("method", "path", "body"), HELD_TO_THE_SWITCH)
def test_a_station_that_left_the_recordings_browser_off_refuses_the_take_routes_and_a_copy_in_one_sentence(
    tmp_path, monkeypatch, method, path, body, switch
):
    if switch is None:
        monkeypatch.delenv("EGOCAP_RECORDINGS_ENABLED")
    else:
        monkeypatch.setenv("EGOCAP_RECORDINGS_ENABLED", switch)
    small, host = station(tmp_path)
    kept = snapshot(tmp_path)
    with TestClient(small) as client:
        # The credential comes first: a caller without it is told nothing of how the station is set.
        without = call(client, method, path, body, None)
        assert without.status_code in (401, 403) and without.json()["detail"] != BROWSING_OFF
        refused = call(client, method, path, body, AUTH)
        assert (refused.status_code, refused.json()) == (403, {"detail": BROWSING_OFF})
        assert refused.headers["cache-control"] == "no-store"
    # Nothing was listed, resolved, decoded or written.
    assert host.resolved == [] and host.refreshed == 0 and snapshot(tmp_path) == kept
    assert small.state.rectification.takes._video is None


def test_with_the_recordings_browser_off_the_copys_state_is_still_read_and_says_why_none_can_be_started(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("EGOCAP_RECORDINGS_ENABLED")
    small, _ = station(tmp_path)
    with TestClient(small, headers=AUTH) as client:
        state = client.get(f"{ROOT}/copy")
        # This is what the page's card reads to say so in place of its list of takes.
        assert state.status_code == 200
        assert state.json() == {"job": {"state": "idle"}, "options": copy_options(), "browsing_off": BROWSING_OFF}
        nothing = client.post(f"{ROOT}/copy/cancel", json={})
        assert (nothing.status_code, nothing.json()) == (409, {"detail": NO_COPY_RUNNING})


def test_a_take_is_chosen_looked_through_and_copied_as_the_page_sends_and_reads_it(tmp_path):
    small, host = station(tmp_path)
    with TestClient(small, headers=AUTH) as client:
        top = client.get(f"{ROOT}/takes")
        assert top.status_code == 200 and top.headers["cache-control"] == "no-store"
        assert [(entry["name"], entry["take"]) for entry in top.json()["entries"]] == [("session_a", False)]
        inside = client.get(f"{ROOT}/takes", params={"path": "session_a"}).json()
        assert inside["path"] == "session_a"
        assert [(entry["name"], entry["take"]) for entry in inside["entries"]] == [("episode_0", True)]

        described = client.get(f"{ROOT}/take", params={"take": TAKE}).json()
        assert described["take"] == TAKE and described["cameras"][0]["camera"] == HEAD
        assert described["cameras"][0]["role"] == "ego" and described["lenses"]["ego"]["file"] == HEAD_INTRINSICS
        assert described["copy"] == {"name": "session_a_rectified/episode_0", "exists": False, "problem": None}

        frame = client.post(f"{ROOT}/take/frame", json=FRAME)
        assert frame.status_code == 200 and frame.headers["cache-control"] == "no-store"
        shown = frame.json()
        assert (shown["frame"], shown["frames"], shown["recorded"]) == (2, 6, "as_received")
        assert number_of(picture_of(shown["views"]["recorded"])) == 2
        assert shown["views"]["stored"]["size_wh"] == [320, 240] and "figures" in shown["views"]["stored"]
        assert shown["views"]["corrected"]["outlined"] is True

        idle = client.get(f"{ROOT}/copy").json()
        assert idle == {"job": {"state": "idle"}, "options": copy_options(), "browsing_off": None}
        started = client.post(f"{ROOT}/copy", json=COPY)
        assert started.status_code == 200 and started.json()["job"]["state"] == "running"
        job = polled(client, lambda job: job["state"] != "running")
        assert job["state"] == "done" and job["result"]["copy"] == "session_a_rectified/episode_0"
        assert (tmp_path / "recordings" / "session_a_rectified" / "episode_0" / f"{HEAD}.mp4").is_file()
        # The description says a copy is there now, and a second is refused by the job in the library's words.
        assert client.get(f"{ROOT}/take", params={"take": TAKE}).json()["copy"]["exists"] is True
        nothing = client.post(f"{ROOT}/copy/cancel", json={})
        assert (nothing.status_code, nothing.json()) == (409, {"detail": NO_COPY_RUNNING})
    assert str(tmp_path) not in top.text + frame.text + started.text


def test_refusals_reach_the_page_with_their_status_and_sentence(tmp_path):
    small, _ = station(tmp_path)
    with TestClient(small, headers=AUTH) as client:
        missing = client.get(f"{ROOT}/takes", params={"path": "nowhere"})
        assert (missing.status_code, missing.json()) == (
            404,
            {"detail": "that folder is not in the recording output"},
        )
        unnamed = client.get(f"{ROOT}/take")
        assert (unnamed.status_code, unnamed.json()) == (
            400,
            {"detail": "take must be a path under the recording output"},
        )
        beyond = client.post(f"{ROOT}/take/frame", json={**FRAME, "frame": 99})
        assert (beyond.status_code, beyond.json()) == (
            400,
            {"detail": "frame must be from 0 to 5: the take holds 6 frames"},
        )
        too_large = client.post(f"{ROOT}/take/frame", json={**FRAME, "padding": "x" * 300_000})
        assert (too_large.status_code, too_large.json()) == (413, {"detail": "request body is too large"})
        no_take = client.post(f"{ROOT}/copy", json={**COPY, "take": "session_a/episode_9"})
        assert (no_take.status_code, no_take.json()) == (404, {"detail": "that is not a recorded take"})
        for refused in (missing, unnamed, beyond, no_take):
            assert refused.headers["cache-control"] == "no-store"


def polled(client: TestClient, ended) -> dict:
    """The copy's job, read as the page reads it, once ``ended`` holds of it."""
    for _ in range(600):
        job = client.get(f"{ROOT}/copy").json()["job"]
        if ended(job):
            return job
        time.sleep(0.02)
    raise AssertionError(f"the copy never got there: {job}")


def test_a_copy_held_for_a_take_refuses_another_and_is_cancelled_over_the_routes_leaving_nothing(tmp_path):
    small, _ = station(tmp_path, host_kind=TakeStartsAfterTheCopy)
    kept = snapshot(tmp_path / "recordings" / "session_a")
    with TestClient(small, headers=AUTH) as client:
        started = client.post(f"{ROOT}/copy", json=COPY)
        assert started.status_code == 200 and started.json()["job"]["state"] == "running"
        held = polled(client, lambda job: job["paused"])
        assert held["state"] == "running" and held["message"].startswith("Paused while a take is being recorded")
        another = client.post(f"{ROOT}/copy", json=COPY)
        assert (another.status_code, another.json()) == (409, {"detail": COPY_RUNNING})
        stopping = client.post(f"{ROOT}/copy/cancel", json={})
        assert stopping.status_code == 200 and stopping.json()["job"]["message"] == "Stopping"
        ended = polled(client, lambda job: job["state"] != "running")
        assert (ended["state"], ended["message"]) == ("cancelled", "Cancelled. Nothing was written.")
        # A start during the take is refused in the recorder's words.
        during = client.post(f"{ROOT}/copy", json=COPY)
        assert (during.status_code, during.json()) == (409, {"detail": BUSY})
    assert [path.name for path in (tmp_path / "recordings").iterdir()] == ["session_a"]
    assert snapshot(tmp_path / "recordings" / "session_a") == kept


def test_the_tool_holds_the_take_tools_and_stops_them_with_the_application(tmp_path):
    small, _ = station(tmp_path)
    tool = small.state.rectification
    assert isinstance(tool.takes, TakeInspection) and isinstance(tool.copies, RectifiedCopyService)

    async def use_and_close() -> tuple[dict, dict]:
        shown = await tool.takes.frame(FRAME)
        await tool.copies.start(COPY)
        await tool.aclose()
        return shown, tool.copies.status()

    shown, job = asyncio.run(use_and_close())
    # The video that was open is closed, and the copy has ended one way or the other: nothing runs on.
    assert shown["frame"] == 2 and tool.takes._video is None and job["state"] in ("done", "cancelled")


def test_the_real_application_has_the_recorder_hold_a_copy_and_the_glove_tools_work_as_a_take_is_about_to_start(
    monkeypatch, unused_tcp_port, tmp_path
):
    from egocap_web import app as app_module

    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(tmp_path / "calibration"))
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    monkeypatch.delenv("EGOCAP_STATION_CONFIG", raising=False)
    monkeypatch.setattr(app_module, "_recording_output_root", lambda data_dir: tmp_path / "recordings")
    with TestClient(app_module.app) as client:
        coordinator = client.app.state.recording_context.coordinator
        copies = client.app.state.rectification.copies
        # Every take, the recording page's and a calibration tool's alike, starts through this coordinator,
        # which tells the copy and the glove tool's preparation and fit alike that one is about to start.
        told: list[str] = []
        monkeypatch.setattr(copies, "hold_for_a_take", lambda: told.append("copy"))
        working = glove_offset_routes._TakeSignal()
        coordinator.on_episode_starting()
        assert told == ["copy"] and working.coming()
        working.release()
        assert glove_offset_routes._WORKING == set()
        # And the glove tool's routes ask the application's one answer before they begin either.
        assert client.app.state.take_holds_background_work() is False
        # And the job is held to the recording output the application records into.
        assert copies._output_root == tmp_path / "recordings"


def test_the_real_application_refuses_a_copy_while_the_recorder_has_a_take_to_answer_and_closes_past_the_tools(
    monkeypatch, unused_tcp_port, tmp_path, caplog
):
    from egocap_web import app as app_module

    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(tmp_path / "calibration"))
    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    monkeypatch.delenv("EGOCAP_STATION_CONFIG", raising=False)
    monkeypatch.setattr(app_module, "_recording_output_root", lambda data_dir: tmp_path / "recordings")
    after: list[str] = []
    with TestClient(app_module.app) as client:
        state = client.app.state
        coordinator = state.recording_context.coordinator
        auth = {"X-Control-Token": state.recording_context.control_token}
        assert coordinator.take_asked_for is False
        # A take was asked for and its start is not answered: the gloves are being looked up, say. The copy
        # job reads that from the recorder itself, and starts nothing meanwhile.
        coordinator._takes_asked += 1
        waiting = client.post(f"{ROOT}/copy", json=COPY, headers=auth)
        assert (waiting.status_code, waiting.json()) == (409, {"detail": TAKE_STARTING})
        coordinator._takes_asked -= 1
        # Answered, the next request gets as far as its take, which this output does not hold.
        answered = client.post(f"{ROOT}/copy", json=COPY, headers=auth)
        assert (answered.status_code, answered.json()) == (404, {"detail": "that is not a recorded take"})

        async def broken() -> None:
            raise KeyError("take tools that cannot be closed")

        closing_gloves, closing_recorder = state.gloves.aclose, coordinator.close

        async def gloves_closed() -> None:
            after.append("the gloves were closed")
            await closing_gloves()

        async def recorder_closed(**how):
            after.append("the recorder was closed")
            return await closing_recorder(**how)

        state.rectification.aclose = broken
        state.gloves.aclose = gloves_closed
        coordinator.close = recorder_closed
    # The steps of the shutdown after the take tools still ran, in their order.
    assert after == ["the gloves were closed", "the recorder was closed"]
    assert "The take tools could not be closed" in caplog.text
