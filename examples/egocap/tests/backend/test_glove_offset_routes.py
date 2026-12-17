# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The glove offset tool's routes: a labelling session built from a synthetic take, fitted to clicks on its
true fingertips and installed, with the calibration service faked down to what the routes may ask of it."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from egocap.calibration.files import HEAD_EXTRINSICS, HEAD_INTRINSICS, WRIST_OFFSETS
from egocap.calibration.station_store import HISTORY_DIR, LEDGER_NAME
from egocap.calibration.wrist_offset import BONES, SIDES, WristOffset, offsets_from_record, wrist_in_controller
from egocap_web import glove_offset_routes, glove_offset_session
from egocap_web.calibration_common import CalibrationHost, CalibrationRefusal

from .test_glove_offset_session import (
    BUILD_STOOD_ASIDE,
    CAMERA,
    DIRECTORY_CHANGED,
    FIT_STOOD_ASIDE,
    HEADSET_CHANGED,
    KEYS_OF_THE_SAVED_FILE,
    LATENCY_UNKNOWN,
    NO_GLOVES,
    NOMINAL_SHOWN,
    PINNED_FRAMES,
    PINNING,
    TAKE,
    TOO_FEW_FRAMES,
    TRUTH,
    UNKEPT_OPERATOR,
    VIDEO_WH,
    FakeFits,
    corrected_camera,
    failing_once_written,
    fit_entry,
    grey_of,
    install_headset_calibration,
    install_wrist_offsets,
    keys_of,
    more_frames,
    near_truth,
    offset_of,
    some_clicks,
    synthetic,
    timing_of,
    true_clicks,
    wrist,
    write_take,
)

TOKEN = "t" * 43
AUTH = {"X-Control-Token": TOKEN}
SESSION = "/api/calibration/glove/session"
BUSY = "a fit or an install of this session is still running; try again in a moment"
NO_SESSION = "there is no labelling session; prepare one from a take first"
NO_SAMPLE = "there is no such sample in this session"
REPLACED = "This labelling session was replaced by a newer one. Reopen the tool to go on."
#: What the fake service says became of the recording batch after an install.
BATCH = {"ended": True, "new_batch_needed": False, "note": "the batch was ended"}
ROUTES = [
    ("post", SESSION),
    ("get", SESSION),
    ("get", f"{SESSION}/samples/0"),
    ("get", f"{SESSION}/samples/0/frame"),
    ("post", f"{SESSION}/fit"),
    ("post", f"{SESSION}/turn"),
    ("post", f"{SESSION}/reset"),
    ("post", f"{SESSION}/install"),
]


class _Host:
    """The calibration service as these routes may use it: what ``CalibrationHost`` names and nothing more."""

    def __init__(self, calibration: Path, output: Path) -> None:
        self.calibration = calibration
        self.output = output
        self.camera: str | None = CAMERA
        #: Head cameras the stored settings came to name since the service last read them, oldest first.
        self.unread_roles: list[str | None] = []
        self.writing: str | None = None
        self.last_take: str | None = TAKE
        self.asked: list[tuple[str, str]] = []
        #: What the calibration directory held each time the service was told of an install.
        self.told_of_installs: list[list[str]] = []
        self.batch_breaks = False
        #: Whether the recorder was asked for a take whose start it has not answered yet.
        self.take_asked = False
        #: Why nothing may be installed now, as the station service says it of a move that is not ended, and
        #: whether the roles are held at this moment.
        self.half_done: str | None = None
        self.roles_are_held = False

    def take_holds_background_work(self) -> bool:
        """The application's answer, as ``app.py`` gives it: a take is coming or being written."""
        return self.take_asked or self.writing is not None

    @contextlib.asynccontextmanager
    async def roles_held(self):
        self._asked("roles_held")
        self.roles_are_held = True
        try:
            yield self.half_done
        finally:
            self.roles_are_held = False

    def _asked(self, what: str) -> None:
        self.asked.append((what, threading.current_thread().name))

    def calibration_dir(self) -> Path:
        self._asked("calibration_dir")
        return self.calibration

    async def refresh_roles(self) -> None:
        self._asked("refresh_roles")
        # What the stored settings came to say: another page can have changed them since they were last read.
        if self.unread_roles:
            self.camera = self.unread_roles.pop(0)

    def camera_for(self, role: str) -> str | None:
        self._asked("camera_for")
        return self.camera if role == "ego" else None

    def take_in_progress(self) -> str | None:
        self._asked("take_in_progress")
        return self.writing

    def resolve_take(self, take: str | None, tool: str) -> Path:
        self._asked("resolve_take")
        assert tool == "glove"
        name = self.last_take if take is None else take
        if name is None:
            raise CalibrationRefusal(409, "record a glove take first")
        if not (self.output / name).is_dir():
            raise CalibrationRefusal(400, "that take is not a recorded episode")
        return self.output / name

    def take_name(self, episode_dir: Path) -> str:
        self._asked("take_name")
        return episode_dir.relative_to(self.output).as_posix()

    async def after_install(self) -> dict:
        self._asked("after_install")
        self.told_of_installs.append(sorted(path.name for path in self.calibration.iterdir()))
        if self.batch_breaks:
            raise RuntimeError(f"no coordinator under {self.calibration}")
        return dict(BATCH)


@pytest.fixture(scope="module")
def recorded(tmp_path_factory) -> Path:
    """The recording output with one glove take in it. Shared: nothing here ever writes to a take."""
    output = tmp_path_factory.mktemp("recordings")
    write_take(output / TAKE)
    return output


def _app(tmp_path: Path, recorded: Path, ready: bool = True) -> tuple[TestClient, _Host]:
    small = FastAPI()
    small.include_router(glove_offset_routes.router)
    host = _Host(tmp_path / "calibration", recorded)
    install_headset_calibration(host.calibration)
    if ready:
        small.state.calibration = host
        small.state.take_holds_background_work = host.take_holds_background_work
        small.state.recording_context = SimpleNamespace(control_token=TOKEN)
    return TestClient(small), host


def _create(client: TestClient, **body):
    return client.post(SESSION, json={"take": None, "samples": 10, **body}, headers=AUTH)


def _fit(client: TestClient, clicks):
    return client.post(f"{SESSION}/fit", json={"clicks": clicks}, headers=AUTH)


def _post(client: TestClient, action: str, **body):
    return client.post(f"{SESSION}/{action}", json=body, headers=AUTH)


def _fit_a_hand(client: TestClient) -> dict:
    """Fit the left hand on enough clicks to pass, with the stand-in fit; the session as the fit answers it.
    A session that started from the installed offsets installs only once it has fitted a hand."""
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(glove_offset_session, "optimize", FakeFits())
        fitted = _fit(client, some_clicks("left", PINNING))
    assert fitted.status_code == 200 and fitted.json()["install"] == {"allowed": True, "reason": None}
    return fitted.json()


def _refusal(response) -> tuple[int, str]:
    assert response.headers["cache-control"] == "no-store" and list(response.json()) == ["detail"]
    return response.status_code, response.json()["detail"]


def _frame_indices(client: TestClient) -> list[int]:
    count = client.get(SESSION, headers=AUTH).json()["samples"]
    return [client.get(f"{SESSION}/samples/{index}", headers=AUTH).json()["frame_index"] for index in range(count)]


def test_the_fake_service_offers_only_what_a_route_module_may_ask_of_it():
    def public(cls):
        return {name for name in vars(cls) if not name.startswith("_")}

    # But for the application's own answer on takes, which the routes read from the application's state.
    assert public(_Host) - {"take_holds_background_work"} == public(CalibrationHost)


@pytest.mark.parametrize(("method", "path"), ROUTES)
def test_every_route_needs_the_application_and_the_control_token(tmp_path, recorded, method, path):
    starting, _ = _app(tmp_path / "starting", recorded, ready=False)
    body = {} if method == "get" else {"json": {}}
    assert _refusal(getattr(starting, method)(path, headers=AUTH, **body)) == (
        503,
        "calibration is not available yet",
    )
    client, host = _app(tmp_path, recorded)
    # With a session to show, so that a read without the token has something it must not give away.
    assert _create(client).status_code == 200
    host.asked.clear()
    for headers in ({}, {"X-Control-Token": "wrong"}, {"X-Control-Token": "t" * 42 + "u"}):
        assert _refusal(getattr(client, method)(path, headers=headers, **body)) == (403, "control token rejected")
    assert host.asked == [] and client.get(SESSION, headers=AUTH).json()["fits"] == {"left": None, "right": None}


@pytest.mark.parametrize(("method", "path"), ROUTES[1:])
def test_every_session_route_is_not_found_while_there_is_no_session(tmp_path, recorded, method, path):
    client, _ = _app(tmp_path, recorded)
    body = {} if method == "get" else {"json": {"clicks": [], "operator": "alex"}}
    assert _refusal(getattr(client, method)(path, headers=AUTH, **body)) == (404, NO_SESSION)
    # The application before it has ever held a session, and after one was cleared.
    client.app.state.glove_session = None
    assert _refusal(getattr(client, method)(path, headers=AUTH, **body)) == (404, NO_SESSION)


def test_a_session_is_built_from_the_last_glove_take_and_shown_as_the_contract_describes_it(tmp_path, recorded):
    client, _ = _app(tmp_path, recorded)
    created = _create(client)
    assert created.status_code == 200 and created.headers["cache-control"] == "no-store"
    assert created.json() == {
        "id": client.app.state.glove_session.id,
        "take": TAKE,
        "samples": 10,
        "image_size_wh": list(VIDEO_WH),
        "fingers": ["thumb", "index", "middle", "ring", "little"],
        "bones": [list(bone) for bone in BONES],
        "start": "nominal",
        # The hands that may still be turned by hand, and the quarter turns there are.
        "turnable": ["left", "right"],
        "turns": ["roll", "swing"],
        "camera_lag_ms": 0.0,
        # Which description of the head camera the hands are projected with: here the installed lens.
        "camera": {"rectified": False, "model": "pinhole"},
        # What the operator should know before the first click; here nothing.
        "warnings": [],
        # Nothing is installed: each hand starts from the nominal mounting of a controller on a glove.
        "offsets": NOMINAL_SHOWN,
        "fits": {"left": None, "right": None},
        "review_above_rms_px": 0.01 * max(VIDEO_WH),
        "install_within_fingertip_mm": 3.0,
        "pass_needs": {
            "frames": 5,
            "clicks": 8,
            "view_turn_deg": 15.0,
            "fingertip_sigma_mm": 3.0,
            "held_out_px": 0.01 * max(VIDEO_WH),
        },
        "install": {"allowed": False, "reason": "Fit both hands first"},
        "installed": False,
        "stale": None,
    }
    read = client.get(SESSION, headers=AUTH)
    assert read.json() == created.json() and read.headers["cache-control"] == "no-store"
    # The calibration overview shows the same object, read from the application's state.
    assert client.app.state.glove_session.summary() == created.json()


def test_the_session_says_which_camera_description_it_projects_with(tmp_path):
    output = tmp_path / "recordings"
    write_take(output / TAKE, frames=12)
    client, host = _app(tmp_path, output)
    assert _create(client).json()["camera"] == {"rectified": False, "model": "pinhole"}
    # The take's session says the head camera's video was recorded corrected: the corrected camera is used,
    # and the session read and the overview's copy say so.
    record = {"version": 1, "cameras": {CAMERA: corrected_camera()}}
    (output / TAKE).parent.joinpath("rectification.json").write_text(json.dumps(record))
    assert _create(client).json()["camera"] == {"rectified": True, "model": "pinhole"}
    assert client.get(SESSION, headers=AUTH).json()["camera"] == {"rectified": True, "model": "pinhole"}
    assert client.app.state.glove_session.summary()["camera"]["rectified"] is True
    # A record that cannot be read is never taken for video recorded as received.
    (output / TAKE).parent.joinpath("rectification.json").write_text("{not json")
    assert _refusal(_create(client)) == (
        409,
        "rectification.json of this take cannot be read, so whether its video was recorded corrected is unknown",
    )


def test_the_session_reports_the_camera_lag_the_headset_calibration_stored(tmp_path, recorded):
    client, host = _app(tmp_path, recorded)
    install_headset_calibration(host.calibration, camera_latency_s=0.05)
    created = _create(client)
    assert created.status_code == 200 and created.json()["camera_lag_ms"] == 50.0
    assert client.get(SESSION, headers=AUTH).json()["camera_lag_ms"] == 50.0
    # A value that is no lag is not believed, and the session says it used none.
    install_headset_calibration(host.calibration, camera_latency_s="soon")
    assert _create(client).json()["camera_lag_ms"] == 0.0


def test_a_lag_stored_with_its_tracking_latency_is_moved_to_the_takes_and_refused_a_take_that_states_none(
    tmp_path, recorded
):
    output = tmp_path / "output"
    write_take(output / TAKE, frames=30, tracking_latency_s=0.02, timing=timing_of(0.02))
    client, host = _app(tmp_path, output)
    # The headset was calibrated with no tracking latency configured; the station has been given one since.
    install_headset_calibration(host.calibration, camera_latency_s=0.05, tracking_latency_s=0.0)
    created = _create(client)
    assert created.status_code == 200 and created.json()["camera_lag_ms"] == 70.0
    # The shared take was written by the recorder's store alone and does not say what its times are.
    host.output = recorded
    assert _refusal(_create(client)) == (409, LATENCY_UNKNOWN)
    # The session of the take that does say stays the one being labelled.
    assert client.get(SESSION, headers=AUTH).json()["id"] == created.json()["id"]


def test_the_number_of_samples_defaults_to_forty_and_a_take_can_be_named(tmp_path, recorded):
    client, host = _app(tmp_path, recorded)
    assert client.post(SESSION, json={}, headers=AUTH).json()["samples"] == 40
    assert client.post(SESSION, json={"samples": None}, headers=AUTH).json()["samples"] == 40
    host.last_take = None
    assert _refusal(_create(client)) == (409, "record a glove take first")
    named = _create(client, take=TAKE, samples=12)
    assert (named.status_code, named.json()["take"], named.json()["samples"]) == (200, TAKE, 12)


def test_samples_carry_their_frame_and_overlay_and_frames_are_the_recorded_pictures(tmp_path, recorded):
    client, _ = _app(tmp_path, recorded)
    _create(client)
    assert _frame_indices(client) == [0, 7, 13, 20, 26, 33, 39, 46, 52, 59]
    sample = client.get(f"{SESSION}/samples/4", headers=AUTH)
    assert sample.headers["cache-control"] == "no-store" and list(sample.json()) == [
        "index",
        "frame_index",
        "overlay",
    ]
    assert (sample.json()["index"], sample.json()["frame_index"]) == (4, 26)
    for side in SIDES:
        hand = sample.json()["overlay"][side]
        assert set(hand) == {"valid", "joints_px", "tips_px", "wrist_axes_px", "controller_axes_px"}
        assert hand["valid"] is True and len(hand["joints_px"]) == 25 and len(hand["tips_px"]) == 5
    frame = client.get(f"{SESSION}/samples/4/frame", headers=AUTH)
    assert frame.status_code == 200 and frame.headers["content-type"] == "image/jpeg"
    assert frame.headers["cache-control"] == "no-store"
    picture = cv2.imdecode(np.frombuffer(frame.content, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert picture.shape == (VIDEO_WH[1], VIDEO_WH[0], 3) and abs(float(picture.mean()) - grey_of(26)) < 4.0
    # Leading zeros still name the sample.
    assert client.get(f"{SESSION}/samples/0004", headers=AUTH).json()["frame_index"] == 26


@pytest.mark.parametrize(
    "index", ["10", "-1", "abc", "1.5", "4x", "00004", "\N{ARABIC-INDIC DIGIT FOUR}", "9" * 30]
)
def test_a_sample_that_is_not_in_the_session_is_not_found(tmp_path, recorded, index):
    client, _ = _app(tmp_path, recorded)
    _create(client)
    assert _refusal(client.get(f"{SESSION}/samples/{index}", headers=AUTH)) == (404, NO_SAMPLE)
    assert _refusal(client.get(f"{SESSION}/samples/{index}/frame", headers=AUTH)) == (404, NO_SAMPLE)


def test_clicks_on_the_true_fingertips_recover_the_offset_and_installing_writes_it(tmp_path, recorded):
    client, host = _app(tmp_path, recorded)
    before_take = synthetic.tree_snapshot(recorded)
    _create(client)
    clicks = true_clicks(_frame_indices(client))
    overlay_before = client.get(f"{SESSION}/samples/4", headers=AUTH).json()["overlay"]

    # From the nominal mounting the wrists are a long way round from the truth; the fit has to search for them.
    fitted = _fit(client, clicks)
    assert fitted.status_code == 200 and fitted.headers["cache-control"] == "no-store"
    summary = fitted.json()
    for side in SIDES:
        assert wrist.rotation_apart_deg(offset_of(summary, side), TRUTH[side]) < 1.0
        assert wrist.translation_apart_m(offset_of(summary, side), TRUTH[side]) < 0.003
        assert summary["fits"][side]["rms_px"] < 1.5
        assert summary["fits"][side]["clicks"] == sum(click["side"] == side for click in clicks) >= 20
    assert summary["install"] == {"allowed": True, "reason": None} and summary["installed"] is False
    assert client.get(SESSION, headers=AUTH).json() == summary

    # The overlay is drawn under the fitted offsets now: every clicked fingertip is under its click.
    overlay_after = client.get(f"{SESSION}/samples/4", headers=AUTH).json()["overlay"]
    assert overlay_after != overlay_before
    for click in (click for click in clicks if click["sample"] == 4):
        tip = overlay_after[click["side"]]["tips_px"][click["finger"]]
        moved_from = overlay_before[click["side"]]["tips_px"][click["finger"]]
        assert np.hypot(tip[0] - click["u"], tip[1] - click["v"]) < 1.5
        assert moved_from is None or np.hypot(moved_from[0] - click["u"], moved_from[1] - click["v"]) > 5.0

    installed = _post(client, "install", operator="alex")
    assert installed.status_code == 200
    assert installed.json() == {**summary, "installed": True, "recording_batch": BATCH}
    assert client.get(SESSION, headers=AUTH).json() == {**summary, "installed": True}
    record = json.loads((host.calibration / WRIST_OFFSETS).read_text())
    assert sorted(record) == sorted(KEYS_OF_THE_SAVED_FILE) and record["n_samples"] == 10
    for side in SIDES:
        assert sorted(record[side]) == sorted(
            [
                "rot_about_origin_deg",
                "trans_offset_m",
                f"hand_{side}_pico_rotation",
                f"hand_{side}_pico_translation",
            ]
        )
        read_back = offsets_from_record(record)[side]
        assert np.allclose(wrist_in_controller(read_back), wrist_in_controller(offset_of(summary, side)))
        assert wrist.rotation_apart_deg(read_back, TRUTH[side]) < 1.0
    archived = list((host.calibration / HISTORY_DIR).glob(f"*/*_{WRIST_OFFSETS}"))
    assert len(archived) == 1 and json.loads(archived[0].read_text()) == record
    ledger = json.loads((host.calibration / LEDGER_NAME).read_text())
    assert list(ledger) == ["wrist"] and ledger["wrist"]["operator"] == "alex"
    assert ledger["wrist"]["files"] == [WRIST_OFFSETS] and archived[0].parent.name == ledger["wrist"]["date"]

    # A session built now starts from what was just installed.
    assert _create(client).json()["start"] == "installed"
    # Through all of it the take, and everything else in the recording output, was only read.
    assert synthetic.tree_snapshot(recorded) == before_take
    assert sorted(path.name for path in host.calibration.iterdir()) == sorted(
        [LEDGER_NAME, HEAD_EXTRINSICS, HEAD_INTRINSICS, HISTORY_DIR, WRIST_OFFSETS]
    )


def test_a_session_is_refused_while_the_recorder_is_writing_a_take(tmp_path, recorded):
    client, host = _app(tmp_path, recorded)
    host.writing = "a take is being recorded; stop it first"
    assert _refusal(_create(client)) == (409, "a take is being recorded; stop it first")
    assert [what for what, _ in host.asked] == ["take_in_progress"]
    assert _refusal(client.get(SESSION, headers=AUTH)) == (404, NO_SESSION)


def test_a_session_is_refused_when_the_station_has_no_head_camera(tmp_path, recorded):
    client, host = _app(tmp_path, recorded)
    host.camera = None
    assert _refusal(_create(client)) == (409, "The station in use has no head camera assigned.")


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        (lambda d: (d / HEAD_INTRINSICS).unlink(), f"{HEAD_INTRINSICS} is not installed"),
        (lambda d: (d / HEAD_EXTRINSICS).unlink(), f"{HEAD_EXTRINSICS} is not installed"),
        (lambda d: (d / HEAD_INTRINSICS).write_text("not json"), f"{HEAD_INTRINSICS} is not valid JSON"),
        (
            lambda d: (d / HEAD_EXTRINSICS).write_text("{}"),
            f"{HEAD_EXTRINSICS}: T_headset_camera must be a finite 4x4 matrix",
        ),
    ],
)
def test_a_session_is_refused_until_the_headset_is_calibrated(tmp_path, recorded, damage, reason):
    client, host = _app(tmp_path, recorded)
    damage(host.calibration)
    assert _refusal(_create(client)) == (409, f"{reason}; calibrate the headset first")


def test_a_session_is_refused_for_a_take_without_the_head_cameras_video(tmp_path, recorded):
    client, host = _app(tmp_path, recorded)
    host.camera = "chest_cam"
    assert _refusal(_create(client)) == (
        409,
        "The take holds no video of the head camera (chest_cam). Record it again with the head camera running.",
    )


def test_a_session_is_refused_in_the_librarys_words_when_too_few_frames_show_a_hand(tmp_path):
    output = tmp_path / "recordings"
    write_take(output / TAKE, frames=4)
    client, _ = _app(tmp_path, output)
    assert _refusal(_create(client)) == (409, TOO_FEW_FRAMES)


def test_a_session_is_refused_for_a_take_recorded_without_gloves(tmp_path):
    output = tmp_path / "recordings"
    write_take(output / TAKE, frames=12, gloves=False)
    client, _ = _app(tmp_path, output)
    assert _refusal(_create(client)) == (409, NO_GLOVES)
    assert _refusal(client.get(SESSION, headers=AUTH)) == (404, NO_SESSION)


def test_a_take_the_service_does_not_accept_is_refused_in_the_services_words(tmp_path, recorded):
    client, _ = _app(tmp_path, recorded)
    assert _refusal(_create(client, take="session_a/episode_9")) == (400, "that take is not a recorded episode")


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ({"samples": 9}, "samples must be a whole number from 10 to 80"),
        ({"samples": 81}, "samples must be a whole number from 10 to 80"),
        ({"samples": "40"}, "samples must be a whole number from 10 to 80"),
        ({"samples": 40.0}, "samples must be a whole number from 10 to 80"),
        ({"samples": True}, "samples must be a whole number from 10 to 80"),
        ({"take": 7}, "take must be a take's path under the recording output, or null"),
        ({"take": [TAKE]}, "take must be a take's path under the recording output, or null"),
    ],
)
def test_a_malformed_request_for_a_session_is_refused_before_the_service_is_asked(
    tmp_path, recorded, body, reason
):
    client, host = _app(tmp_path, recorded)
    assert _refusal(_create(client, **body)) == (400, reason)
    assert host.asked == []


def test_a_new_session_replaces_the_old_one_only_once_it_was_built(tmp_path, recorded, monkeypatch):
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    client, host = _app(tmp_path, recorded)
    _create(client)
    fitted = _fit(client, some_clicks("left", 5)).json()
    held = client.app.state.glove_session

    # Every way a build can fail leaves the session, and what was fitted in it, as it was.
    host.camera = "chest_cam"
    assert _create(client).status_code == 409
    host.camera, host.writing = CAMERA, "a take is being recorded; stop it first"
    assert _create(client).status_code == 409
    host.writing = None
    assert _create(client, samples=5).status_code == 400
    monkeypatch.setattr(glove_offset_session.cv2, "imencode", lambda *arguments: (False, None))
    assert _create(client).status_code == 500
    assert client.app.state.glove_session is held and client.get(SESSION, headers=AUTH).json() == fitted

    monkeypatch.undo()
    replaced = _create(client, samples=12)
    assert replaced.status_code == 200 and client.app.state.glove_session is not held
    assert client.get(SESSION, headers=AUTH).json() == replaced.json()
    assert replaced.json()["samples"] == 12 and replaced.json()["fits"] == {"left": None, "right": None}


def test_a_second_session_is_refused_while_one_is_being_prepared(tmp_path, recorded, monkeypatch):
    client, _ = _app(tmp_path, recorded)
    real = glove_offset_session.build_samples
    during: list[tuple[int, str]] = []
    threads: list[str] = []

    def sampling(*arguments, **options):
        # A second request arriving while the first is reading its take.
        threads.append(threading.current_thread().name)
        during.append(_refusal(_create(client)))
        return real(*arguments, **options)

    monkeypatch.setattr(glove_offset_session, "build_samples", sampling)
    assert _create(client).status_code == 200
    assert during == [(409, "a session is already being prepared")]
    # The take is read in a worker thread, never on the event loop.
    assert len(threads) == 1 and "asyncio_" in threads[0]
    monkeypatch.setattr(glove_offset_session, "build_samples", real)
    assert _create(client).status_code == 200


def test_a_hand_at_the_nominal_is_searched_for_until_enough_clicks_settle_it_and_later_fits_balance_earlier_clicks(
    tmp_path, recorded, monkeypatch
):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    client, _ = _app(tmp_path, recorded)
    assert _create(client).json()["start"] == "nominal"
    first = some_clicks("left", PINNING) + some_clicks("right", 2)
    summary = _fit(client, first).json()
    assert [(call["side"], call["multi_start"], call["earlier"]) for call in fits.calls] == [
        ("left", True, set()),
        ("right", True, set()),
    ]
    # Two clicks are too few for the right hand: it keeps its offset and still has no fit.
    assert summary["fits"] == {"left": fit_entry(clicks=PINNING, frames=PINNED_FRAMES), "right": None}
    assert summary["offsets"]["right"] == NOMINAL_SHOWN["right"]
    assert summary["offsets"]["left"]["rot_deg"] == [1.0, 0.0, 0.0]
    assert summary["install"] == {"allowed": False, "reason": "Fit the right hand first"}
    assert _refusal(_post(client, "install", operator="alex")) == (409, "Fit the right hand first")

    summary = _fit(client, first + some_clicks("right", 3, sample=5)).json()
    # The left hand's search rested on enough clicks, so it is fitted from one start now, and searched once
    # more since its clicks weigh as earlier ones, which that search did not try.
    assert fits.starts("left") == [True, False, True] and fits.last("left")["earlier"] == keys_of(
        some_clicks("left", PINNING)
    )
    assert fits.last("left")["start"] == WristOffset(rot_deg=(1.0, 0.0, 0.0))
    assert fits.starts("right") == [True, True]
    assert summary["fits"]["right"] == fit_entry(clicks=5, frames=2, review=more_frames(3), held_out_frame=5)
    # Five clicks over two frames fit the right hand, which is three frames short of a pass.
    reason = more_frames(3, "the right hand")
    assert summary["install"] == {"allowed": False, "reason": reason}
    assert _refusal(_post(client, "install", operator="alex")) == (409, reason)
    summary = _fit(client, some_clicks("left", PINNING) + some_clicks("right", PINNING)).json()
    assert summary["install"] == {"allowed": True, "reason": None}


def test_a_session_started_from_installed_offsets_fits_from_them_and_installs_once_a_hand_is_fitted(
    tmp_path, recorded, monkeypatch
):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    client, host = _app(tmp_path, recorded)
    install_wrist_offsets(host.calibration, near_truth())
    before = (host.calibration / WRIST_OFFSETS).read_text()
    created = _create(client).json()
    # Nothing is fitted yet: the offsets are the file's own, and there is nothing to install.
    assert created["start"] == "installed" and created["install"] == {
        "allowed": False,
        "reason": "Fit a hand first",
    }
    assert created["fits"] == {"left": None, "right": None} and created["installed"] is False
    for side in SIDES:
        assert np.allclose(wrist_in_controller(offset_of(created, side)), wrist_in_controller(near_truth()[side]))
    _fit(client, some_clicks("left", 5) + some_clicks("right", 5))
    # Five clicks on one frame are fitted from the installed offsets and nowhere else.
    assert [(call["side"], call["multi_start"]) for call in fits.calls] == [("left", False), ("right", False)]
    assert {call["side"]: call["start"] for call in fits.calls} == {
        side: offset_of(created, side) for side in SIDES
    }
    # Back at the installed offsets, with nothing fitted, an install would write the same file again: it is
    # refused as any held install is, with nothing written, nothing logged and the batch left alone.
    assert _post(client, "reset").json() == created
    assert _refusal(_post(client, "install", operator="alex")) == (409, "Fit a hand first")
    assert (host.calibration / WRIST_OFFSETS).read_text() == before
    assert not (host.calibration / LEDGER_NAME).exists() and host.told_of_installs == []
    # One hand fitted so that it passes: the install goes through, and the other hand is as the file had it.
    fitted = _fit(client, some_clicks("left", PINNING)).json()
    assert fitted["install"] == {"allowed": True, "reason": None}
    installed = _post(client, "install", operator="alex")
    assert installed.status_code == 200
    assert installed.json() == {**fitted, "installed": True, "recording_batch": BATCH}
    assert (host.calibration / WRIST_OFFSETS).read_text() != before
    written = offsets_from_record(json.loads((host.calibration / WRIST_OFFSETS).read_text()))
    assert np.allclose(wrist_in_controller(written["right"]), wrist_in_controller(near_truth()["right"]))
    assert not np.allclose(wrist_in_controller(written["left"]), wrist_in_controller(near_truth()["left"]))


def test_a_reset_takes_the_offsets_back_and_a_later_fit_or_reset_ends_installed(tmp_path, recorded, monkeypatch):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    client, _ = _app(tmp_path, recorded)
    start = _create(client).json()
    both = some_clicks("left", PINNING) + some_clicks("right", PINNING)
    assert _fit(client, both).json() != start
    assert _post(client, "install", operator="alex").json()["installed"] is True
    assert _fit(client, both).json()["installed"] is False
    assert _post(client, "install", operator="alex").json()["installed"] is True
    reset = _post(client, "reset")
    assert reset.status_code == 200 and reset.json() == start and reset.headers["cache-control"] == "no-store"
    assert client.get(SESSION, headers=AUTH).json() == start
    # The clicks the earlier fits used are forgotten with them, and the hand is searched for again.
    _fit(client, both)
    assert fits.last("left")["earlier"] == set() and fits.starts("left") == [True, False, True, True]


def test_a_hand_is_turned_by_hand_through_its_route_until_it_is_fitted(tmp_path, recorded, monkeypatch):
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    client, _ = _app(tmp_path, recorded)
    start = _create(client).json()
    turned = _post(client, "turn", side="left", about="roll", session=start["id"])
    assert turned.status_code == 200 and turned.headers["cache-control"] == "no-store"
    before, after = offset_of(start, "left"), offset_of(turned.json(), "left")
    assert np.isclose(wrist.rotation_apart_deg(before, after), 90.0)
    assert (
        turned.json() == {**start, "offsets": turned.json()["offsets"]} == client.get(SESSION, headers=AUTH).json()
    )
    # The overlay the page reads next is drawn where the turn put the hand.
    assert _refusal(_post(client, "turn", side="left", about="flip")) == (400, "about must be one of: roll, swing")
    assert _refusal(_post(client, "turn", side="both", about="roll")) == (400, "side must be left or right")
    # A turn meant for a session that was replaced is refused like any change to it.
    assert _post(client, "turn", side="left", about="roll", session="0123456789abcdef").status_code == 409
    assert _fit(client, some_clicks("left", PINNING)).json()["turnable"] == ["right"]
    assert _refusal(_post(client, "turn", side="left", about="roll")) == (
        409,
        "This hand has been fitted. Reset to turn it by hand.",
    )
    assert _post(client, "turn", side="right", about="swing").status_code == 200


def test_a_second_fit_a_reset_and_an_install_are_refused_while_a_fit_is_running(tmp_path, recorded, monkeypatch):
    client, host = _app(tmp_path, recorded)
    _create(client)
    answer = FakeFits()
    during: list[tuple[int, str]] = []
    threads: list[str] = []

    def fitting(*arguments, **options):
        # Requests arriving while this fit is in the solver.
        threads.append(threading.current_thread().name)
        during.append(_refusal(_fit(client, some_clicks("left", 3))))
        during.append(_refusal(_post(client, "reset")))
        during.append(_refusal(_post(client, "install", operator="alex")))
        during.append(_refusal(_post(client, "turn", side="right", about="roll")))
        return answer(*arguments, **options)

    monkeypatch.setattr(glove_offset_session, "optimize", fitting)
    both = some_clicks("left", PINNING) + some_clicks("right", PINNING)
    assert _fit(client, both).status_code == 200
    assert during == [(409, BUSY)] * 8 and not (host.calibration / WRIST_OFFSETS).exists()
    # The solver runs in a worker thread, never on the event loop.
    assert len(threads) == 2 and all("asyncio_" in name for name in threads)
    # Reads are answered while it runs, and everything is allowed again once it is done.
    monkeypatch.setattr(glove_offset_session, "optimize", answer)
    assert _fit(client, both).status_code == 200 and _post(client, "install", operator="alex").status_code == 200


@pytest.mark.parametrize(
    ("clicks", "reason"),
    [
        (None, "clicks must be a list"),
        ("all", "clicks must be a list"),
        ([7], "clicks[0] must be an object"),
        (
            [{"sample": 10, "side": "left", "finger": 0, "u": 1, "v": 1}],
            "clicks[0]: sample must be a whole number from 0 to 9",
        ),
        (
            [{"sample": 0.0, "side": "left", "finger": 0, "u": 1, "v": 1}],
            "clicks[0]: sample must be a whole number from 0 to 9",
        ),
        ([{"sample": 0, "side": "LEFT", "finger": 0, "u": 1, "v": 1}], "clicks[0]: side must be left or right"),
        (
            [{"sample": 0, "side": "left", "finger": 5, "u": 1, "v": 1}],
            "clicks[0]: finger must be a whole number from 0 to 4",
        ),
        (
            [{"sample": 0, "side": "left", "finger": 0, "u": "1", "v": 1}],
            "clicks[0]: u and v must be a pixel in or near the picture",
        ),
        (
            [{"sample": 0, "side": "left", "finger": 0, "u": 1}],
            "clicks[0]: u and v must be a pixel in or near the picture",
        ),
        (
            [{"sample": 0, "side": "left", "finger": 0, "u": 1e300, "v": 1}],
            "clicks[0]: u and v must be a pixel in or near the picture",
        ),
        (
            some_clicks("left", 3) + some_clicks("left", 1),
            "clicks[3] repeats an earlier click on the same fingertip",
        ),
        (some_clicks("left", 101), "clicks may hold at most 100 entries, one per fingertip"),
    ],
)
def test_a_malformed_click_is_refused_and_fits_nothing(tmp_path, recorded, monkeypatch, clicks, reason):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    client, _ = _app(tmp_path, recorded)
    start = _create(client).json()
    assert _refusal(_fit(client, clicks)) == (400, reason)
    assert fits.calls == [] and client.get(SESSION, headers=AUTH).json() == start


def test_numbers_json_cannot_carry_are_refused_as_clicks_too(tmp_path, recorded):
    client, _ = _app(tmp_path, recorded)
    _create(client)
    body = '{"clicks": [{"sample": 0, "side": "left", "finger": 0, "u": NaN, "v": Infinity}]}'
    refused = client.post(f"{SESSION}/fit", content=body, headers={**AUTH, "Content-Type": "application/json"})
    assert _refusal(refused) == (400, "clicks[0]: u and v must be a pixel in or near the picture")


@pytest.mark.parametrize("operator", [None, "", "  ", 7])
def test_installing_needs_an_operators_name(tmp_path, recorded, operator):
    client, host = _app(tmp_path, recorded)
    install_wrist_offsets(host.calibration, near_truth())
    _create(client)
    assert _refusal(_post(client, "install", operator=operator)) == (
        400,
        "Enter an operator name before installing",
    )
    assert _refusal(client.post(f"{SESSION}/install", json={}, headers=AUTH))[0] == 400
    assert not (host.calibration / LEDGER_NAME).exists()


@pytest.mark.parametrize("operator", ["al\x00ex", "al\x7fex", "al\ud800ex", "x" * 129])
def test_a_name_the_calibration_log_cannot_keep_as_spelled_is_refused_before_anything_is_installed(
    tmp_path, recorded, operator
):
    client, host = _app(tmp_path, recorded)
    install_wrist_offsets(host.calibration, near_truth())
    _create(client)
    # Written out with escapes, as a page's JSON can carry even half of a surrogate pair.
    body = json.dumps({"operator": operator})
    refused = client.post(f"{SESSION}/install", content=body, headers={**AUTH, "Content-Type": "application/json"})
    assert body.isascii() and _refusal(refused) == (400, UNKEPT_OPERATOR)
    assert not (host.calibration / LEDGER_NAME).exists() and host.told_of_installs == []
    assert client.get(SESSION, headers=AUTH).json()["installed"] is False


def test_offsets_are_not_installed_once_the_calibration_directory_is_another_than_the_sessions(tmp_path, recorded):
    client, host = _app(tmp_path, recorded)
    install_wrist_offsets(host.calibration, near_truth())
    _create(client)
    host.calibration = tmp_path / "another_directory"
    assert _refusal(_post(client, "install", operator="alex")) == (409, DIRECTORY_CHANGED)
    assert not (tmp_path / "another_directory").exists()
    assert not (tmp_path / "calibration" / LEDGER_NAME).exists()
    # Nothing was installed, so the service has no batch to end.
    assert "after_install" not in [what for what, _ in host.asked]
    # The session says it is over where the page reads that, so the page offers to prepare the frames again:
    # in the session itself and in what the calibration overview carries of it.
    read = client.get(SESSION, headers=AUTH).json()
    assert read["stale"] == DIRECTORY_CHANGED and read["install"] == {
        "allowed": False,
        "reason": DIRECTORY_CHANGED,
    }
    assert client.app.state.glove_session.summary()["stale"] == DIRECTORY_CHANGED
    assert _refusal(_fit(client, some_clicks("left", PINNING))) == (409, DIRECTORY_CHANGED)


def test_a_reopened_tool_learns_from_the_session_read_that_the_calibration_directory_changed(tmp_path, recorded):
    client, host = _app(tmp_path, recorded)
    _create(client)
    assert client.get(SESSION, headers=AUTH).json()["stale"] is None
    # No install was tried: the read alone looks at the directory the backend uses now.
    host.calibration = tmp_path / "another_directory"
    assert client.get(SESSION, headers=AUTH).json()["stale"] == DIRECTORY_CHANGED
    host.calibration = tmp_path / "calibration"
    assert client.get(SESSION, headers=AUTH).json()["stale"] is None


def test_what_breaks_unexpectedly_is_logged_and_answered_with_a_fixed_sentence(
    tmp_path, recorded, monkeypatch, caplog
):
    client, host = _app(tmp_path, recorded)
    install_wrist_offsets(host.calibration, near_truth())
    secret = str(tmp_path / "private")

    def broken(*arguments, **options):
        raise OSError(f"cannot write {secret}")

    with monkeypatch.context() as patched:
        patched.setattr(glove_offset_session, "build_samples", broken)
        assert _refusal(_create(client)) == (500, "the labelling session could not be prepared")
    assert _create(client).status_code == 200
    with monkeypatch.context() as patched:
        patched.setattr(glove_offset_session, "optimize", broken)
        assert _refusal(_fit(client, some_clicks("left", 3))) == (500, "the fit could not be carried out")
    _fit_a_hand(client)
    with monkeypatch.context() as patched:
        patched.setattr(glove_offset_session.station_store, "install", broken)
        assert _refusal(_post(client, "install", operator="alex")) == (500, "the offsets could not be installed")
        assert client.get(SESSION, headers=AUTH).json()["installed"] is False
    # The cause, with its path, went to the log and nowhere else; the session still works.
    logged = [record for record in caplog.records if record.name == "isaaccapture.egocap.glove_offset_routes"]
    assert len(logged) == 3 and all(f"cannot write {secret}" in str(record.exc_info[1]) for record in logged)
    assert _post(client, "install", operator="alex").json()["installed"] is True


def test_an_install_that_failed_after_it_replaced_the_file_can_be_fitted_and_tried_again(
    tmp_path, recorded, monkeypatch, caplog
):
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    client, host = _app(tmp_path, recorded)
    install_wrist_offsets(host.calibration, near_truth())
    _create(client)
    before = (host.calibration / WRIST_OFFSETS).read_bytes()
    assert _fit(client, some_clicks("left", PINNING)).status_code == 200
    with monkeypatch.context() as patched:
        store = glove_offset_session.station_store
        patched.setattr(store, "install", failing_once_written(store.install))
        answer = _post(client, "install", operator="alex")
    assert (host.calibration / WRIST_OFFSETS).read_bytes() != before
    # The file went in, so the offsets are installed whatever the request came to: said as that, never as
    # "could not be installed", with what became of the batch, which was ended as after any install.
    assert answer.status_code == 503 and answer.headers["cache-control"] == "no-store"
    assert answer.json() == {
        "detail": "wrist_calibration_offsets.json is installed, but the calibration log was not updated. "
        "the batch was ended",
        "installed": True,
        "recording_batch": BATCH,
    }
    assert host.told_of_installs == [sorted(path.name for path in host.calibration.iterdir())]
    assert "the ledger could not be written" in str(caplog.records[-1].exc_info[1])
    # The state the recovery is for: the offsets are the station's, and the ledger has no word of them.
    unlogged = (host.calibration / WRIST_OFFSETS).read_bytes()
    assert not (host.calibration / LEDGER_NAME).exists()
    read = client.get(SESSION, headers=AUTH).json()
    assert read["installed"] is True and read["stale"] is None
    # Installed again as it is, the file stays and the ledger is brought up to date.
    again = _post(client, "install", operator="alex")
    assert again.status_code == 200 and again.json()["installed"] is True
    assert (host.calibration / WRIST_OFFSETS).read_bytes() == unlogged
    assert json.loads((host.calibration / LEDGER_NAME).read_text())["wrist"]["files"] == [WRIST_OFFSETS]
    # The file is the session's own, not a change under it.
    assert _fit(client, some_clicks("left", PINNING)).status_code == 200
    again = _post(client, "install", operator="alex")
    assert again.status_code == 200 and again.json()["installed"] is True
    assert len(host.told_of_installs) == 3


def test_offsets_that_went_in_unlogged_say_so_alone_when_no_batch_was_open_and_say_it_of_a_batch_that_broke(
    tmp_path, recorded, monkeypatch
):
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    client, host = _app(tmp_path, recorded)
    install_wrist_offsets(host.calibration, near_truth())
    _create(client)
    assert _fit(client, some_clicks("left", PINNING)).status_code == 200
    store = glove_offset_session.station_store
    monkeypatch.setattr(store, "install", failing_once_written(store.install))
    # No session was open: there is nothing to say of the batch, and the sentence ends with the file.
    monkeypatch.setattr(host, "after_install", no_batch_open)
    answer = _post(client, "install", operator="alex")
    assert (answer.status_code, answer.json()["detail"]) == (
        503,
        "wrist_calibration_offsets.json is installed, but the calibration log was not updated.",
    )
    assert answer.json()["recording_batch"]["note"] is None
    # A batch that could not be ended is the more pressing thing to say, and says the offsets are installed.
    monkeypatch.undo()
    monkeypatch.setattr(store, "install", failing_once_written(store.install))
    host.batch_breaks = True
    assert _refusal(_post(client, "install", operator="alex")) == (
        500,
        "The offsets were installed, but the recording batch could not be ended. "
        "Start a new batch before recording.",
    )


async def no_batch_open() -> dict:
    """What the service says became of the batch when no session was open."""
    return {"ended": False, "new_batch_needed": False, "note": None}


def test_only_the_lookup_of_a_take_on_disk_is_asked_of_the_service_from_a_worker_thread(
    tmp_path, recorded, monkeypatch
):
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    client, host = _app(tmp_path, recorded)
    install_wrist_offsets(host.calibration, near_truth())
    assert _create(client).status_code == 200
    # The roles are read again before the head camera is asked for.
    assert [what for what, _ in host.asked] == [
        "take_in_progress",
        "refresh_roles",
        "camera_for",
        "calibration_dir",
        "resolve_take",
        "take_name",
    ]
    assert _fit(client, some_clicks("left", 3)).status_code == 200
    assert _post(client, "reset").status_code == 200
    assert _fit(client, some_clicks("left", PINNING)).status_code == 200
    assert _post(client, "install", operator="alex").status_code == 200
    # A fit and an install each ask where the calibration directory is now, to hold the session to its own.
    # A fit asks first whether a take is being written, and an install holds the roles and reads them again.
    assert [what for what, _ in host.asked][6:] == [
        "calibration_dir",
        "take_in_progress",
        "calibration_dir",
        "take_in_progress",
        "roles_held",
        "refresh_roles",
        "camera_for",
        "calibration_dir",
        "after_install",
    ]
    # Finding a take follows links and looks at files; everything else is the recorder's state, or memory.
    in_workers = {what for what, thread in host.asked if "asyncio_" in thread}
    assert in_workers == {"resolve_take"}


def test_the_head_camera_is_the_one_the_roles_name_when_the_session_is_asked_for(tmp_path, recorded):
    client, host = _app(tmp_path, recorded)
    # The service last read the roles when no head camera was assigned; one has been assigned since.
    host.camera, host.unread_roles = None, [CAMERA]
    assert _create(client).status_code == 200
    # And the other way round: the role was given up on another page, and the tool says so at once.
    host.unread_roles = [None]
    assert _refusal(_create(client)) == (409, "The station in use has no head camera assigned.")


def test_a_take_is_looked_for_only_once_the_recorder_allows_a_session(tmp_path, recorded):
    client, host = _app(tmp_path, recorded)
    host.writing = "finish the take being recorded first"
    assert _refusal(_create(client, take="session_a/episode_9")) == (409, host.writing)
    assert "resolve_take" not in [what for what, _ in host.asked]
    host.writing = None
    # A station with no head camera does not stop the lookup: the take's own session may say which it was.
    host.camera = None
    assert _refusal(_create(client)) == (409, "The station in use has no head camera assigned.")
    assert "resolve_take" in [what for what, _ in host.asked]
    host.camera = CAMERA
    # A refusal raised in the worker is the service's own answer, with its status.
    host.last_take = None
    assert _refusal(_create(client)) == (409, "record a glove take first")
    assert _refusal(_create(client, take="session_a/episode_9")) == (400, "that take is not a recorded episode")
    assert _refusal(client.get(SESSION, headers=AUTH)) == (404, NO_SESSION)


def _state_roles(output: Path, **roles: str | None) -> None:
    """Have the take's session state the camera roles it was recorded with, as the recorder's copy does."""
    record = {"version": 1, "camera_roles": {"ego": None, "wrist_left": None, "wrist_right": None, **roles}}
    (output / TAKE).parent.joinpath("camera_roles.json").write_text(json.dumps(record))


def test_the_head_camera_is_the_one_the_takes_session_recorded_before_the_one_the_station_assigns_now(tmp_path):
    output = tmp_path / "recordings"
    write_take(output / TAKE)
    client, host = _app(tmp_path, output)
    # The head camera role went to another camera after the take was recorded.
    host.camera = "bench_cam"
    # A session that states no roles leaves the station's to stand, and the take holds no such video.
    assert _refusal(_create(client))[1].startswith("The take holds no video of the head camera (bench_cam).")
    # The take's own record says which camera its head camera was: its video is the one labelled.
    _state_roles(output, ego=CAMERA, wrist_left="bench_cam")
    created = _create(client)
    assert created.status_code == 200 and client.app.state.glove_session.camera == CAMERA
    assert client.get(f"{SESSION}/samples/0/frame", headers=AUTH).status_code == 200
    # Nor is a station that assigns none needed to label a take that says its own.
    host.camera = None
    assert _create(client).status_code == 200
    # A record that names no head camera is no statement, and the station's stands again.
    _state_roles(output, wrist_left=CAMERA)
    assert _refusal(_create(client)) == (409, "The station in use has no head camera assigned.")


ROLE_CHANGED = (
    "These offsets were fitted through camera 'head_cam', and the head role {holder} now; nothing was installed. "
    "Prepare the frames of a take of the camera now in the role, or give the role back to 'head_cam'."
)


def test_offsets_are_not_installed_once_the_head_camera_role_changed_hands(tmp_path, recorded, monkeypatch):
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    client, host = _app(tmp_path, recorded)
    install_wrist_offsets(host.calibration, near_truth())
    _create(client)
    _fit_a_hand(client)
    before = (host.calibration / WRIST_OFFSETS).read_bytes()
    # The calibration files name no camera, so they stayed where they were when the role changed hands: the
    # session's sources read as they did, and only the roles say the fit is of another camera's place.
    for now, holder in (("bench_cam", "is filled by 'bench_cam'"), (None, "has no camera")):
        host.unread_roles = [now]
        refused = _refusal(_post(client, "install", operator="alex"))
        assert refused == (409, ROLE_CHANGED.format(holder=holder))
    # A move of lens files that is not ended holds every install, in the station service's sentence.
    host.camera, host.half_done = CAMERA, "A change of the camera roles is not finished; restart the backend."
    assert _refusal(_post(client, "install", operator="alex")) == (409, host.half_done)
    assert (host.calibration / WRIST_OFFSETS).read_bytes() == before and host.told_of_installs == []
    assert client.get(SESSION, headers=AUTH).json()["installed"] is False
    # The role back with the camera the hands were labelled in: installed, with the roles held while the file
    # is written, so no change of them falls between the check and the write.
    host.half_done = None
    store = glove_offset_session.station_store
    held: list[bool] = []
    real = store.install

    def noting(*arguments, **options):
        held.append(host.roles_are_held)
        return real(*arguments, **options)

    monkeypatch.setattr(store, "install", noting)
    assert _post(client, "install", operator="alex").json()["installed"] is True
    assert held == [True] and host.roles_are_held is False
    assert (host.calibration / WRIST_OFFSETS).read_bytes() != before


def test_a_session_and_a_fit_are_refused_while_a_take_is_asked_for_or_being_written(
    tmp_path, recorded, monkeypatch
):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    client, host = _app(tmp_path, recorded)
    # Asked for and not yet under way: the recorder has no sentence for it, and the take is not looked for.
    host.take_asked = True
    assert _refusal(_create(client)) == (409, BUILD_STOOD_ASIDE)
    assert "resolve_take" not in [what for what, _ in host.asked]
    host.take_asked = False
    assert _create(client).status_code == 200
    clicks = some_clicks("left", PINNING)
    host.take_asked = True
    assert _refusal(_fit(client, clicks)) == (409, FIT_STOOD_ASIDE)
    # Being written: in the recorder's own sentence, as a session is refused.
    host.take_asked, host.writing = False, "finish the take being recorded first"
    assert _refusal(_fit(client, clicks)) == (409, host.writing)
    assert fits.calls == [] and client.get(SESSION, headers=AUTH).json()["fits"] == {"left": None, "right": None}
    # With the recorder idle again both are there as before.
    host.writing = None
    assert _fit(client, clicks).status_code == 200 and _create(client).status_code == 200
    assert glove_offset_routes._WORKING == set()


def test_a_take_announced_while_a_session_is_prepared_or_fitted_stops_the_work_at_its_next_step(
    tmp_path, recorded, monkeypatch
):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    client, host = _app(tmp_path, recorded)
    assert _create(client).status_code == 200
    first = client.app.state.glove_session.id
    lookup = host.resolve_take

    def announced_during_the_lookup(take, tool):
        # The recorder's word that a take is about to start, as the application passes it on.
        glove_offset_routes.hold_for_a_take()
        return lookup(take, tool)

    with monkeypatch.context() as patched:
        patched.setattr(host, "resolve_take", announced_during_the_lookup)
        patched.setattr(glove_offset_session, "_jpeg_bytes", lambda frame: pytest.fail("a frame was decoded"))
        assert _refusal(_create(client)) == (409, BUILD_STOOD_ASIDE)
    # The session there was is still the one being labelled.
    assert client.app.state.glove_session.id == first

    def announced_during_the_left_hand(*arguments, **options):
        glove_offset_routes.hold_for_a_take()
        return fits(*arguments, **options)

    both = some_clicks("left", PINNING) + some_clicks("right", PINNING)
    with monkeypatch.context() as patched:
        patched.setattr(glove_offset_session, "optimize", announced_during_the_left_hand)
        assert _refusal(_fit(client, both)) == (409, FIT_STOOD_ASIDE)
    # The right hand was not begun and the left one's fit was not kept.
    assert {call["side"] for call in fits.calls} == {"left"}
    assert client.get(SESSION, headers=AUTH).json()["fits"] == {"left": None, "right": None}
    # Nothing is resumed and nothing stays held: asked again once the take has ended, both run whole.
    assert glove_offset_routes._WORKING == set()
    assert _fit(client, both).json()["install"] == {"allowed": True, "reason": None}
    assert _create(client).status_code == 200


def test_a_lookup_that_breaks_is_logged_and_answered_with_a_fixed_sentence(
    tmp_path, recorded, monkeypatch, caplog
):
    client, host = _app(tmp_path, recorded)
    secret = str(tmp_path / "private")

    def looping(take, tool):
        raise RuntimeError(f"symlink loop under {secret}")

    monkeypatch.setattr(host, "resolve_take", looping)
    assert _refusal(_create(client)) == (500, "the labelling session could not be prepared")
    assert secret in str(caplog.records[-1].exc_info[1])


def test_a_request_body_larger_than_any_click_list_is_refused_unread(tmp_path, recorded):
    client, _ = _app(tmp_path, recorded)
    _create(client)
    padded = {"clicks": [], "padding": "x" * (300 * 1024)}
    assert client.post(f"{SESSION}/fit", json=padded, headers=AUTH).status_code == 413


def test_a_change_that_names_a_session_another_browser_has_since_replaced_is_refused(
    tmp_path, recorded, monkeypatch
):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    client, host = _app(tmp_path, recorded)
    install_wrist_offsets(host.calibration, near_truth())
    # One browser prepares a session and labels it; another then prepares its own.
    first = _create(client).json()["id"]
    clicks = some_clicks("left", PINNING)
    assert _post(client, "fit", clicks=clicks, session=first).status_code == 200
    second = _create(client, samples=12).json()
    assert second["id"] != first and second["samples"] == 12
    calls = len(fits.calls)
    # The first browser still shows its frames and sends its clicks: none of it reaches the newer session.
    assert _refusal(_post(client, "fit", clicks=clicks, session=first)) == (409, REPLACED)
    assert _refusal(_post(client, "reset", session=first)) == (409, REPLACED)
    assert _refusal(_post(client, "install", operator="alex", session=first)) == (409, REPLACED)
    assert _refusal(client.get(f"{SESSION}/samples/3?session={first}", headers=AUTH)) == (409, REPLACED)
    assert _refusal(client.get(f"{SESSION}/samples/3/frame?session={first}", headers=AUTH)) == (409, REPLACED)
    # A name that is no session's is another session's as well.
    for named in (7, "", [second["id"]], second["id"].upper()):
        assert _refusal(_post(client, "fit", clicks=clicks, session=named)) == (409, REPLACED)
    assert len(fits.calls) == calls and not (host.calibration / LEDGER_NAME).exists()
    assert "after_install" not in [what for what, _ in host.asked]
    assert client.get(SESSION, headers=AUTH).json() == second

    # The session that is current answers to its own name.
    mine = second["id"]
    assert client.get(f"{SESSION}/samples/3?session={mine}", headers=AUTH).json()["index"] == 3
    assert client.get(f"{SESSION}/samples/3/frame?session={mine}", headers=AUTH).status_code == 200
    assert _post(client, "fit", clicks=clicks, session=mine).json()["fits"]["left"]["clicks"] == PINNING
    assert _post(client, "reset", session=mine).json() == second
    assert _post(client, "fit", clicks=clicks, session=mine).status_code == 200
    assert _post(client, "install", operator="alex", session=mine).json()["installed"] is True


def test_a_change_that_names_no_session_means_the_current_one(tmp_path, recorded, monkeypatch):
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    client, host = _app(tmp_path, recorded)
    install_wrist_offsets(host.calibration, near_truth())
    _create(client)
    current = _create(client).json()["id"]
    # A page that predates the id sends none, and a null is none.
    assert _fit(client, some_clicks("left", PINNING)).json()["id"] == current
    assert _post(client, "fit", clicks=some_clicks("left", PINNING), session=None).json()["id"] == current
    assert _post(client, "reset").json()["id"] == current
    assert _fit(client, some_clicks("left", PINNING)).json()["id"] == current
    assert _post(client, "install", operator="alex").json()["id"] == current
    assert client.get(f"{SESSION}/samples/0", headers=AUTH).status_code == 200
    # Reading the session is how a page learns which one is current, so that read takes no name.
    assert client.get(f"{SESSION}?session=someone_elses", headers=AUTH).json()["id"] == current


def test_a_session_whose_headset_calibration_was_installed_again_refuses_and_says_so_until_it_is_rebuilt(
    tmp_path, recorded, monkeypatch
):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    client, host = _app(tmp_path, recorded)
    install_wrist_offsets(host.calibration, near_truth())
    built = _create(client).json()
    assert built["stale"] is None and built["camera_lag_ms"] == 0.0
    # The headset is calibrated again and installed into the same directory, with a lag found this time.
    install_headset_calibration(host.calibration, camera_latency_s=0.08)
    assert _refusal(_fit(client, some_clicks("left", PINNING))) == (409, HEADSET_CHANGED)
    assert _refusal(_post(client, "install", operator="alex")) == (409, HEADSET_CHANGED)
    assert fits.calls == [] and not (host.calibration / LEDGER_NAME).exists()
    assert "after_install" not in [what for what, _ in host.asked]
    # A reopened tool reads the session and is told, before it offers to go on labelling.
    over = {**built, "stale": HEADSET_CHANGED, "install": {"allowed": False, "reason": HEADSET_CHANGED}}
    assert client.get(SESSION, headers=AUTH).json() == over
    assert client.app.state.glove_session.summary()["stale"] == HEADSET_CHANGED

    rebuilt = _create(client, take=built["take"]).json()
    assert rebuilt["id"] != built["id"] and rebuilt["stale"] is None and rebuilt["camera_lag_ms"] == 80.0
    assert _fit(client, some_clicks("left", PINNING)).status_code == 200
    assert _post(client, "install", operator="alex").json()["installed"] is True


def test_reading_the_session_looks_at_its_sources_again_in_a_worker_thread(
    tmp_path, recorded, monkeypatch, caplog
):
    client, host = _app(tmp_path, recorded)
    _create(client)
    session = client.app.state.glove_session
    threads: list[str] = []
    real = session.stale_reason

    def looking(directory):
        threads.append(threading.current_thread().name)
        return real(directory)

    monkeypatch.setattr(session, "stale_reason", looking)
    install_headset_calibration(host.calibration, camera_latency_s=0.08)
    assert client.get(SESSION, headers=AUTH).json()["stale"] == HEADSET_CHANGED
    assert len(threads) == 1 and "asyncio_" in threads[0]
    # A look that breaks is logged and answered with a sentence, like any other file work.
    secret = str(tmp_path / "private")

    def broken(directory):
        raise OSError(f"cannot read {secret}")

    monkeypatch.setattr(session, "stale_reason", broken)
    assert _refusal(client.get(SESSION, headers=AUTH)) == (500, "the labelling session could not be read")
    assert secret in str(caplog.records[-1].exc_info[1])


def test_an_install_tells_the_service_once_the_file_is_written_so_the_next_takes_carry_it(
    tmp_path, recorded, monkeypatch
):
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    client, host = _app(tmp_path, recorded)
    _create(client)
    # An install that is refused wrote nothing, and the batch is left alone.
    assert _post(client, "install", operator="alex").status_code == 409
    assert _post(client, "install", operator="").status_code == 400
    assert host.told_of_installs == []
    _fit(client, some_clicks("left", PINNING) + some_clicks("right", PINNING))
    installed = _post(client, "install", operator="alex")
    assert installed.status_code == 200 and installed.json()["recording_batch"] == BATCH
    assert installed.json()["installed"] is True and installed.headers["cache-control"] == "no-store"
    # Told once, on the event loop, when the offsets file was already in the directory.
    assert len(host.told_of_installs) == 1 and WRIST_OFFSETS in host.told_of_installs[0]
    assert not any("asyncio_" in thread for what, thread in host.asked if what == "after_install")
    # What became of the batch belongs to the install's reply, not to the session.
    assert "recording_batch" not in client.get(SESSION, headers=AUTH).json()


def test_an_install_whose_batch_could_not_be_ended_says_the_offsets_are_installed_all_the_same(
    tmp_path, recorded, caplog
):
    client, host = _app(tmp_path, recorded)
    install_wrist_offsets(host.calibration, near_truth())
    _create(client)
    _fit_a_hand(client)
    host.batch_breaks = True
    assert _refusal(_post(client, "install", operator="alex")) == (
        500,
        "The offsets were installed, but the recording batch could not be ended. "
        "Start a new batch before recording.",
    )
    assert client.get(SESSION, headers=AUTH).json()["installed"] is True
    assert json.loads((host.calibration / LEDGER_NAME).read_text())["wrist"]["operator"] == "alex"
    # The cause, with its path, went to the log and nowhere else.
    logged = [record for record in caplog.records if record.name == "isaaccapture.egocap.glove_offset_routes"]
    assert len(logged) == 1 and str(host.calibration) in str(logged[0].exc_info[1])


def test_an_install_goes_on_to_end_the_batch_when_the_page_has_closed_its_request():
    async def scenario() -> list[str]:
        done: list[str] = []
        written, release = asyncio.Event(), asyncio.Event()

        async def install_and_carry():
            done.append("offsets written")
            written.set()
            await release.wait()
            done.append("batch ended")
            return "reply"

        request = asyncio.ensure_future(glove_offset_routes._owned(install_and_carry()))
        await written.wait()
        # The page goes away between the write and the end of the batch.
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        assert done == ["offsets written"] and len(glove_offset_routes._INSTALLS) == 1
        release.set()
        await asyncio.gather(*glove_offset_routes._INSTALLS)
        # One turn of the loop lets the finished task take itself off the list.
        await asyncio.sleep(0)
        assert not glove_offset_routes._INSTALLS
        return done

    assert asyncio.run(scenario()) == ["offsets written", "batch ended"]


def test_the_install_stamps_the_ledger_with_the_name_the_takes_carry(tmp_path, recorded):
    client, host = _app(tmp_path, recorded)
    install_wrist_offsets(host.calibration, near_truth())
    _create(client)
    _fit_a_hand(client)
    assert _post(client, "install", operator=" Alex  Kim ").status_code == 200
    assert json.loads((host.calibration / LEDGER_NAME).read_text())["wrist"]["operator"] == "Alex_Kim"


async def test_a_worker_whose_request_was_cancelled_still_hears_of_a_take_until_it_returns():
    state = SimpleNamespace(take_holds_background_work=lambda: False)
    request = SimpleNamespace(app=SimpleNamespace(state=state))
    host = SimpleNamespace(take_in_progress=lambda: None)
    started, released, signals, heard = threading.Event(), threading.Event(), [], []

    def work():
        started.set()
        released.wait(10)
        heard.append(signals[0].coming())

    async def asked():
        with glove_offset_routes._aside_for_a_take(request, host, "held") as signal:
            signals.append(signal)
            await glove_offset_routes._in_worker(work, "failed", signal)

    asking = asyncio.ensure_future(asked())
    await asyncio.to_thread(started.wait, 10)
    asking.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asking
    # The request is gone and its thread is not: a take announced now still reaches it.
    assert glove_offset_routes._WORKING == set(signals)
    glove_offset_routes.hold_for_a_take()
    released.set()
    for _ in range(500):
        if not glove_offset_routes._WORKING:
            break
        await asyncio.sleep(0.01)
    assert heard == [True]
    assert glove_offset_routes._WORKING == set() and glove_offset_routes._THREADS == set()
