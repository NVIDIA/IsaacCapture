# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The live check of the installed head-camera calibration: what it is refused for, how it is fed pictures
and head poses, what it reports, and that it writes nothing. The pictures are rendered boards and the head
poses are written out to match them."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from scipy.spatial.transform import Rotation

from egocap.calibration import files
from egocap.calibration.files import HEAD_EXTRINSICS, HEAD_INTRINSICS, OPENXR_POSES, POSE_SOURCE_KEY
from egocap.calibration.rectification_files import CameraStream, StreamsState
from egocap_web import calibration_check, calibration_routes
from egocap_web.calibration_check import (
    ENDED_FOR_CAPTURE,
    ENDED_LONG,
    MAX_CHECK_SECONDS,
    NO_CHECK,
    READS_ONLY,
    LiveCheckService,
)
from egocap_web.calibration_check_pictures import Picture
from egocap_web.calibration_common import CalibrationRefusal
from egocap_web.calibration_service import NO_LIVE_PICTURE, capture_protocol
from egocap_web.capture_preview import LatestPreviewCache
from egocap_web.streams_state import UnreadStreams
from tests.backend.test_recording_adapter import default_tracking_values
from tests.recording.unit import calibration_synthetic as synthetic

HEAD = synthetic.CAMERA
BOARD = synthetic.SPEC.to_record()
TOKEN = "t" * 43
AUTH = {"X-Control-Token": TOKEN}
#: How fast the synthetic head goes along its sweep, and how often it is looked at and tracked.
PACE, LOOK_S, POSE_S = 0.02, 0.25, 0.01
#: How long the synthetic head holds still before it sets off, as the check asks while it fixes the board's place.
HOLD_S = 2.0


def board_at(seconds: float) -> np.ndarray:
    """The board in the camera at a moment: held at the sweep's start, then along the sweep."""
    return synthetic.sweep_pose(PACE * max(seconds - HOLD_S, 0.0))


#: The installed lens file of the synthetic camera, and its position on the headset as the tools write it.
LENS = {
    "model": "pinhole",
    "K": synthetic.K_TRUE.tolist(),
    "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
    "image_size_wh": list(synthetic.SIZE),
    "camera": HEAD,
}
POSITION = {POSE_SOURCE_KEY: OPENXR_POSES, "T_headset_camera": synthetic.T_HEADSET_CAMERA.tolist(), "camera": HEAD}


def tree(root: Path) -> dict[str, bytes]:
    return {str(path.relative_to(root)): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def replaced_after_its_first_read(monkeypatch, path: Path, replacement: dict) -> None:
    """Have another install replace a calibration file the moment it was first read: whoever reads it twice
    gets two files."""
    real, done = files._file_bytes, []

    def reading(read: Path) -> bytes:
        data = real(read)
        if Path(read) == path and not done:
            done.append(True)
            path.write_text(json.dumps(replacement))
        return data

    monkeypatch.setattr(files, "_file_bytes", reading)


class _Pictures:
    """The pictures of one check: whatever the test last delivered, already in the form the check reads."""

    leased = False
    in_room = False

    def __init__(self) -> None:
        self.latest: Picture | None = None

    def open(self) -> None:
        """Nothing to join."""

    def newest(self) -> Picture | None:
        return self.latest

    def waiting(self) -> str | None:
        return None

    def failure(self) -> str | None:
        return None

    async def close(self) -> None:
        """Nothing was held."""


class _Room:
    """The video room of a station whose head camera is a LiveKit stream: one set of pictures, shared."""

    def __init__(self, pictures: _Pictures) -> None:
        self._pictures = pictures

    def stream(self, camera: str):
        return object() if camera == HEAD else None

    def refusal(self, stream) -> None:
        return None

    def pictures(self, stream) -> _Pictures:
        return self._pictures


class World:
    """One station as the check sees it: the capture monitor's cache, the calibration directory, the run."""

    def __init__(self, tmp_path: Path, streams: StreamsState | None = None, lag_s: float = 0.0):
        self.now = 1_000.0
        self.directory = tmp_path / "calibration"
        self.directory.mkdir(parents=True)
        self.install(HEAD_INTRINSICS, LENS)
        self.install(HEAD_EXTRINSICS, {**POSITION, "camera_latency_s": lag_s})
        self.preview = LatestPreviewCache(lambda: self.now)
        self.camera: str | None = HEAD
        self.room_pictures = _Pictures()
        self.pictures = self.samples = 0
        self.fed = 0.0
        self.lag_s = lag_s
        self.service = LiveCheckService(
            monitor=SimpleNamespace(preview=self.preview),
            calibration_dir=lambda: self.directory,
            streams=streams,
            camera_for=lambda role: self.camera if role == "ego" else None,
            monotonic=lambda: self.now,
            video_room=_Room(self.room_pictures),
        )

    def install(self, name: str, record: object) -> None:
        (self.directory / name).write_text(record if isinstance(record, str) else json.dumps(record))

    def head(self, seconds: float) -> np.ndarray:
        return synthetic.head_pose_for(board_at(seconds))

    def track(self, seconds: float, pose: np.ndarray | None = None, valid: bool = True) -> None:
        """Deliver the tracking sample of a moment: the head where the sweep has it, unless told otherwise."""
        pose = self.head(seconds) if pose is None else pose
        values = {
            **default_tracking_values(),
            "head.position": tuple(pose[:3, 3]),
            "head.orientation": tuple(Rotation.from_matrix(pose[:3, :3]).as_quat()),
            "head.is_valid": int(valid),
        }
        self.samples += 1
        self.preview.set_tracking(
            sequence=self.samples,
            capture_time_ns=round(seconds * 1e9),
            receive_time_ns=round(seconds * 1e9),
            payload=capture_protocol.encode_tracking_frame(values),
        )

    def show(self, seconds: float, image: np.ndarray | None = None, raw: bytes | None = None) -> None:
        """Deliver the picture of a moment, stamped later by the camera's lag, with the tracking up to it."""
        # Tracking runs ahead of the pictures: by the time a picture arrives, the poses up to its stamp have.
        for moment in np.arange(self.fed, seconds + self.lag_s + 3 * POSE_S, POSE_S):
            self.track(float(moment))
        self.fed = seconds + self.lag_s + 3 * POSE_S
        picture = synthetic.render(board_at(seconds)) if image is None else image
        self.deliver(
            round((seconds + self.lag_s) * 1e9),
            cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes() if raw is None else raw,
        )

    def deliver(self, capture_time_ns: int, jpeg: bytes) -> None:
        """Hand the check a picture, received now."""
        self.pictures += 1
        self.room_pictures.latest = Picture(("test", self.pictures), capture_time_ns, self.now, jpeg)

    async def sweep(self, looks: int, start: float = 0.5) -> dict:
        """Show the board from a moving head ``looks`` times, polling after each; the last status."""
        status = {}
        for index in range(looks):
            self.show(start + index * LOOK_S)
            status = await self.service.poll()
        return status


async def refused(work, status: int) -> str:
    with pytest.raises(CalibrationRefusal) as caught:
        await work
    assert caught.value.status == status, caught.value.detail
    return caught.value.detail


@pytest.fixture
def world(tmp_path) -> World:
    made = World(tmp_path)
    made.show(0.25)
    return made


async def test_a_true_calibration_is_followed_live_in_pixels_to_a_verdict_and_nothing_is_written(world, tmp_path):
    before = tree(tmp_path)
    started = await world.service.start({"board": BOARD})
    assert started == {
        "phase": "checking",
        "camera": HEAD,
        "corrected": False,
        "camera_lag_ms": 0.0,
        "elapsed_s": 0.0,
        "available": True,
        "unavailable_reason": None,
        # The pictures here are handed over directly: no video room is joined, and nothing is waited for.
        "video_room": False,
        "waiting": None,
        "check": None,
        "preview": None,
        "note": "The check reads the installed head_camera_intrinsics.json and head_camera_extrinsics.json. "
        "It records nothing and changes no file.",
    }
    world.now += 2.5
    done = await world.sweep(44)
    check = done["check"]
    assert (done["elapsed_s"], done["available"], check["phase"], check["judged"]) == (2.5, True, "checking", True)
    assert check["verdict"] == "excellent" and check["rms_px"] < 1.5 and check["error_px"] < 1.5
    assert check["views"] >= 10 and check["board_wander_m"] < 0.003
    # The picture is sent with the corners seen and the corners predicted drawn on it.
    preview = done["preview"]
    assert (preview["width"], preview["height"]) == synthetic.SIZE
    shown = cv2.imdecode(np.frombuffer(base64.b64decode(preview["jpeg"]), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert shown.shape[:2] == (synthetic.SIZE[1], synthetic.SIZE[0])
    plain = synthetic.render(board_at(0.5 + 43 * LOOK_S))
    assert np.abs(shown.astype(int) - plain.astype(int)).max() > 80
    # A poll with no new picture answers with what is known and looks at nothing.
    again = await world.service.poll()
    assert again["check"] == check and again["preview"] == preview
    assert await world.service.stop() == {"phase": "stopped", "note": READS_ONLY}
    assert await refused(world.service.poll(), 404) == NO_CHECK
    # Not a file was added, changed or removed: no take, no ledger entry, no note of the board.
    assert tree(tmp_path) == before


async def test_a_camera_position_that_is_off_is_graded_bad(tmp_path):
    world = World(tmp_path)
    # Three centimeters off and turned two degrees: enough to move the board by more than the grade allows.
    turned = np.eye(4)
    turned[:3, :3] = Rotation.from_euler("y", 2, degrees=True).as_matrix()
    turned[:3, 3] = [0.03, 0.0, 0.0]
    off = synthetic.T_HEADSET_CAMERA @ turned
    world.install(HEAD_EXTRINSICS, {**POSITION, "T_headset_camera": off.tolist()})
    world.show(0.25)
    await world.service.start({"board": BOARD})
    check = (await world.sweep(44))["check"]
    assert check["verdict"] == "bad" and check["rms_px"] > 5.0 and check["board_wander_m"] > 0.010


async def test_the_cameras_stored_lag_is_taken_off_a_pictures_time_before_its_head_pose_is_looked_up(tmp_path):
    # Pictures stamped 80 ms after the head poses they were taken at, as the installed position says they are.
    world = World(tmp_path, lag_s=0.08)
    world.show(0.25)
    started = await world.service.start({"board": BOARD})
    assert started["camera_lag_ms"] == 80.0
    assert (await world.sweep(40))["check"]["rms_px"] < 1.5
    # Checked without the lag being stated, the same pictures are paired with the wrong poses.
    unstated = World(tmp_path / "unstated")
    unstated.lag_s = 0.08
    unstated.show(0.25)
    await unstated.service.start({"board": BOARD})
    wrong = (await unstated.sweep(40))["check"]
    # The pixels show it, and the check names it: the pictures are some 80 ms older than the file says.
    assert wrong["rms_px"] > 1.0 and wrong["verdict"] == "bad"
    assert wrong["camera_lag_off_s"] == pytest.approx(0.08, abs=0.02)


async def test_a_check_is_refused_with_the_reason_when_the_calibration_cannot_be_judged_at_all(world, tmp_path):
    def after(change) -> World:
        made = World(tmp_path / f"case{len(list(tmp_path.iterdir()))}")
        made.show(0.25)
        change(made)
        return made

    start = {"board": BOARD}
    nobody = after(lambda made: setattr(made, "camera", None))
    assert await refused(nobody.service.start(start), 409) == "no camera is assigned to the head camera role"
    # A camera that is no LiveKit stream has no live picture, whether the session offers a room or none.
    unseen = World(tmp_path / "unseen")
    unseen.camera = "not_a_livekit_camera"
    assert await refused(unseen.service.start(start), 409) == NO_LIVE_PICTURE
    unseen.service._room = None
    assert await refused(unseen.service.start(start), 409) == NO_LIVE_PICTURE
    assert NO_LIVE_PICTURE == "there is no live picture from this camera"
    missing = after(lambda made: (made.directory / HEAD_EXTRINSICS).unlink())
    assert await refused(missing.service.start(start), 409) == (
        "calibrate the headset first: head_camera_extrinsics.json could not be read"
    )
    other = after(lambda made: made.install(HEAD_INTRINSICS, {**LENS, "camera": "cam_a"}))
    assert (await refused(other.service.start(start), 409)).startswith(
        "calibrate the headset first: head_camera_intrinsics.json was solved for camera 'cam_a'"
    )
    # A position replaced while it is read is held to its own stamp, not to the stamp of what replaced it.
    swapped = after(lambda made: made.install(HEAD_EXTRINSICS, {**POSITION, "camera": "cam_a"}))
    with pytest.MonkeyPatch.context() as patched:
        replaced_after_its_first_read(patched, swapped.directory / HEAD_EXTRINSICS, {**POSITION, "camera": HEAD})
        assert (await refused(swapped.service.start(start), 409)).startswith(
            "calibrate the headset first: head_camera_extrinsics.json was solved for camera 'cam_a'"
        )
    foreign = after(lambda made: made.install(HEAD_EXTRINSICS, {"T_headset_camera": POSITION["T_headset_camera"]}))
    assert await refused(foreign.service.start(start), 409) == (
        "calibrate the headset first: head_camera_extrinsics.json does not state its pose source: calibrate "
        "again to stamp it"
    )
    assert (await refused(world.service.start({"board": {"squares": [1, 1]}}), 400)) != ""
    # Nothing was started by any of them.
    assert await refused(world.service.poll(), 404) == NO_CHECK


async def test_a_camera_whose_video_is_corrected_is_checked_with_the_corrected_cameras_matrix(tmp_path):
    corrected = {
        "model": "pinhole",
        "K": synthetic.K_TRUE.tolist(),
        "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
        "image_size_wh": list(synthetic.SIZE),
    }
    stream = CameraStream(HEAD, "head", "ego", synthetic.SIZE, 1, synthetic.SIZE, corrected)
    world = World(tmp_path, streams=StreamsState(cameras={HEAD: stream}))
    # The installed lens is another camera altogether: the pictures are the corrected camera's, not its.
    world.install(HEAD_INTRINSICS, {**LENS, "K": (synthetic.K_TRUE * [[1.3], [1.3], [1.0]]).tolist()})
    world.show(0.25)
    started = await world.service.start({"board": BOARD})
    assert started["corrected"] is True
    assert (await world.sweep(40))["check"]["verdict"] == "excellent"

    # A correction the launcher's record does not describe, and a report of the run that could not be read,
    # leave it unknown which camera the pictures are of.
    broken = CameraStream(HEAD, "head", "ego", synthetic.SIZE, 1, synthetic.SIZE, {"K": "not a matrix"})
    undescribed = World(tmp_path / "broken", streams=StreamsState(cameras={HEAD: broken}))
    undescribed.show(0.25)
    assert (await refused(undescribed.service.start({"board": BOARD}), 409)).startswith(
        "this camera's video is being corrected, and "
    )
    unread = World(tmp_path / "unread", streams=UnreadStreams(problem="not valid JSON"))
    unread.show(0.25)
    assert "report of the camera streams could not be read" in await refused(
        unread.service.start({"board": BOARD}), 409
    )


async def test_a_look_without_a_live_picture_or_with_one_that_cannot_be_read_says_so_and_keeps_what_was_found(
    world, monkeypatch, caplog
):
    await world.service.start({"board": BOARD})
    found = (await world.sweep(8))["check"]
    assert found["phase"] == "checking"
    # The camera stops sending: its last picture grows too old to call live.
    world.now += 5.0
    stale = await world.service.poll()
    assert (stale["available"], stale["unavailable_reason"], stale["preview"]) == (
        False,
        "there is no live picture from this camera",
        None,
    )
    assert stale["check"] == found
    # A picture that does not decode, and one the check fails on, say so without ending the check.
    world.show(3.0, raw=b"not a jpeg")
    undecoded = await world.service.poll()
    assert (undecoded["available"], undecoded["unavailable_reason"]) == (
        False,
        "the check could not read this picture; see the backend logs",
    )
    assert undecoded["check"] == found

    def failing(*arguments):
        raise RuntimeError("detector fault")

    monkeypatch.setattr(LiveCheckService, "_observe", staticmethod(failing))
    world.show(3.25)
    failed = await world.service.poll()
    assert failed["available"] is False and failed["check"] == found
    assert "The live calibration check failed on a picture" in caplog.text
    monkeypatch.undo()
    world.show(3.5)
    assert (await world.service.poll())["available"] is True


async def test_a_picture_of_another_size_than_the_installed_calibration_is_not_judged_and_the_check_says_why(
    world, tmp_path
):
    before = tree(tmp_path)
    await world.service.start({"board": BOARD})
    width, height = synthetic.SIZE
    # The camera was started in another picture mode: the board is in view at half the size the lens was solved on.
    half = cv2.resize(synthetic.render(board_at(0.5)), (width // 2, height // 2))
    world.show(0.5, image=half)
    other = await world.service.poll()
    assert (other["available"], other["check"]) == (False, None)
    # The picture is shown as it came, with nothing drawn on it.
    assert (other["preview"]["width"], other["preview"]["height"]) == (width // 2, height // 2)
    assert other["unavailable_reason"] == (
        f"this camera sends a {width // 2}x{height // 2} picture, and the installed calibration is for "
        f"{width}x{height}, so it cannot be checked on this picture: set the camera's picture mode back, or "
        "calibrate again"
    )
    # Set back, the same check judges the pictures that follow.
    judged = await world.sweep(8, start=0.75)
    assert judged["available"] is True and judged["check"]["corners"] > 0
    assert tree(tmp_path) == before


async def test_head_poses_that_are_not_valid_are_not_handed_over_and_a_picture_without_one_is_not_judged(tmp_path):
    world = World(tmp_path)
    world.show(0.25)
    await world.service.start({"board": BOARD})
    # From here the headset reports no valid pose.
    for moment in np.arange(world.fed, 1.0, POSE_S):
        world.track(float(moment), valid=False)
    world.fed = 10.0
    world.show(0.9)
    status = await world.service.poll()
    assert status["check"]["judged"] is False
    assert status["check"]["cannot_judge"] == "Head tracking is not arriving: check the headset is on and tracked."


def picture_alone(world: World, seconds: float) -> None:
    """Deliver the picture of a moment and no tracking with it."""
    world.deliver(round(seconds * 1e9), cv2.imencode(".jpg", synthetic.render(board_at(seconds)))[1].tobytes())


async def test_a_picture_newer_than_the_tracking_that_has_arrived_waits_for_it_and_is_judged_with_its_own_pose(
    world,
):
    await world.service.start({"board": BOARD})
    first = (await world.service.poll())["check"]
    assert (first["judged"], first["fixing"]["views"]) == (True, 1)
    # The next picture is here before the tracking sample after it: nothing is said of it yet.
    picture_alone(world, 0.5)
    waiting = await world.service.poll()
    assert waiting["available"] is True and waiting["check"] == first
    # A newer picture does not take its turn: the tracking reaches the one that waits first.
    picture_alone(world, 0.75)
    assert (await world.service.poll())["check"] == first
    # The tracking reaches the first of the two, and not the second: a judged picture is the one that waited.
    for moment in np.arange(world.fed, 0.6, POSE_S):
        world.track(float(moment))
    reached = (await world.service.poll())["check"]
    assert (reached["judged"], reached["fixing"]["views"]) == (True, 2)


async def test_a_picture_the_tracking_never_reaches_is_looked_at_after_a_wait_and_not_judged(tmp_path):
    world = World(tmp_path)
    picture = cv2.imencode(".jpg", synthetic.render(synthetic.sweep_pose(0.0)))[1].tobytes()
    world.deliver(5_000_000_000, picture)
    await world.service.start({"board": BOARD})
    held = await world.service.poll()
    assert (held["available"], held["check"]) == (True, None)
    world.now += 0.4
    assert (await world.service.poll())["check"] is None
    world.now += 0.1
    status = await world.service.poll()
    assert status["available"] is True and status["check"]["board_visible"] is True
    assert (
        status["check"]["judged"] is False and "Head tracking is not arriving" in status["check"]["cannot_judge"]
    )


async def test_polls_that_arrive_while_a_picture_is_looked_at_do_not_pile_up_behind_it(world, monkeypatch):
    import asyncio

    await world.service.start({"board": BOARD})
    world.show(0.5)
    entered, release = asyncio.Event(), asyncio.Event()
    loop = asyncio.get_running_loop()
    observe = LiveCheckService._observe

    def slow(*arguments):
        loop.call_soon_threadsafe(entered.set)
        asyncio.run_coroutine_threadsafe(release.wait(), loop).result(5)
        return observe(*arguments)

    monkeypatch.setattr(LiveCheckService, "_observe", staticmethod(slow))
    first = asyncio.create_task(world.service.poll())
    await entered.wait()
    # Answered at once, from what is known, while the first is still at the picture.
    meanwhile = await world.service.poll()
    assert meanwhile["check"] is None
    release.set()
    assert (await first)["check"]["phase"] == "fixing"


async def test_a_check_started_again_replaces_the_one_before(world):
    await world.service.start({"board": BOARD})
    assert (await world.sweep(8))["check"]["phase"] == "checking"
    again = await world.service.start({"board": BOARD})
    assert again["check"] is None and again["elapsed_s"] == 0.0


def test_the_overlay_draws_nothing_for_a_prediction_no_line_can_reach():
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    record = {"image_size_wh": [64, 48], "corner_points": [[10.0, 10.0]], "predicted_points": [[1e9, -1e9]]}
    shown = calibration_check._overlay(frame, record)
    # Only the corner seen is drawn.
    assert shown[10, 10].tolist() == [0, 255, 0] and int(shown.sum()) < 255 * 3 * 30
    record["predicted_points"] = [[30.0, 10.0]]
    assert int(calibration_check._overlay(frame, record).sum()) > int(shown.sum())


# --- the routes ------------------------------------------------------------------------------------------------


def _client(world: World | None, ready: bool = True) -> TestClient:
    app = FastAPI()
    app.include_router(calibration_routes.router)
    if ready:
        app.state.calibration = SimpleNamespace()
        app.state.recording_context = SimpleNamespace(control_token=TOKEN)
    if world is not None:
        app.state.calibration_check = world.service
    return TestClient(app)


def test_the_check_is_started_polled_and_stopped_over_http_with_the_control_token(world):
    client = _client(world)
    for call in (
        lambda headers: client.post("/api/calibration/check", json={"board": BOARD}, headers=headers),
        lambda headers: client.get("/api/calibration/check", headers=headers),
        lambda headers: client.post("/api/calibration/check/stop", json={}, headers=headers),
    ):
        assert call({}).status_code == 403 and call({"X-Control-Token": "wrong"}).status_code == 403
    none = client.get("/api/calibration/check", headers=AUTH)
    assert (none.status_code, none.json()) == (404, {"detail": "no check is running"})
    started = client.post("/api/calibration/check", json={"board": BOARD}, headers=AUTH)
    assert started.status_code == 200 and started.json()["phase"] == "checking"
    assert started.headers["cache-control"] == "no-store"
    world.show(0.5)
    polled = client.get("/api/calibration/check", headers=AUTH).json()
    assert polled["check"]["phase"] == "fixing" and polled["preview"]["width"] == synthetic.SIZE[0]
    stopped = client.post("/api/calibration/check/stop", json={}, headers=AUTH)
    assert (stopped.status_code, stopped.json()) == (200, {"phase": "stopped", "note": READS_ONLY})
    refused_start = client.post("/api/calibration/check", json={"board": {"squares": [1, 1]}}, headers=AUTH)
    assert refused_start.status_code == 400 and isinstance(refused_start.json()["detail"], str)


def test_the_check_routes_answer_503_until_the_application_has_set_the_service(world):
    for client in (_client(None), _client(world, ready=False)):
        assert client.post("/api/calibration/check", json={}, headers=AUTH).status_code == 503
        assert client.get("/api/calibration/check", headers=AUTH).status_code == 503
        assert client.post("/api/calibration/check/stop", json={}, headers=AUTH).status_code == 503


async def test_head_poses_are_not_kept_while_no_picture_is_judged(tmp_path):
    world = World(tmp_path)
    world.show(0.25)
    await world.service.start({"board": BOARD})
    await world.service.poll()
    # The camera stops sending; the tracking goes on for two minutes, and the page keeps asking.
    status = {}
    for second in range(120):
        for moment in np.arange(1.0 + second, 2.0 + second, POSE_S):
            world.track(float(moment))
        world.now += 1.0
        status = await world.service.poll()
    assert status["unavailable_reason"] == NO_LIVE_PICTURE
    # Only what a picture could still be placed among is held: a few seconds of poses, not two minutes.
    assert len(world.service._check.poses) <= 5 / POSE_S


async def test_a_check_has_the_same_longest_length_whatever_feeds_its_pictures(tmp_path):
    world = World(tmp_path)
    world.service._watch_seconds = 0.01
    world.show(0.25)
    await world.service.start({"board": BOARD})
    world.now += MAX_CHECK_SECONDS - 1.0
    await asyncio.sleep(0.05)
    assert (await world.service.poll())["phase"] == "checking"
    world.now += 2.0
    await asyncio.sleep(0.05)
    assert await refused(world.service.poll(), 404) == ENDED_LONG


#: What the backend says, everywhere, while it has given capture up for a glove calibration.
GLOVES_CALIBRATED = (
    "the gloves are being calibrated, so the cameras and tracking are paused; they come back when it is "
    "finished or cancelled"
)


async def test_a_check_is_not_started_and_does_not_go_on_while_the_backend_keeps_capture_from_running(tmp_path):
    world = World(tmp_path)
    away: list[str | None] = [GLOVES_CALIBRATED]
    world.service._capture_away = lambda: away[0]
    world.service._watch_seconds = 0.01
    world.show(0.25)
    before = tree(world.directory)
    # Refused in the sentence the capture status and Record give, not for the picture that stopped coming.
    assert await refused(world.service.start({"board": BOARD}), 409) == GLOVES_CALIBRATED
    assert await refused(world.service.poll(), 404) == NO_CHECK
    # With capture back a check starts; when capture is taken away under it, the check ends and says why. What
    # it gathered was of a capture session that is gone.
    away[0] = None
    await world.service.start({"board": BOARD})
    await asyncio.sleep(0.05)
    assert (await world.service.poll())["phase"] == "checking"
    away[0] = "capture is restarting to load the operator's glove calibration"
    await asyncio.sleep(0.05)
    assert await refused(world.service.poll(), 404) == ENDED_FOR_CAPTURE
    assert (
        ENDED_FOR_CAPTURE == "the check ended because capture was restarted: start it again once capture is back"
    )
    assert tree(world.directory) == before
