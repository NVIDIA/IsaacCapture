# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The gloves' calibration by operator beside the capture checks, the label corrections and the tracking devices
a station requires.

A session keeps a copy of the pair capture ran with. The first tests record through the real coordinator and the
real recording service, configured by the application's own factory with a pair of files as the glove service
hands them over, and follow that copy through a take that is set apart, a take that is discarded, a take that
waits, and a correction of the session's labels (takes are built in the test, see qc_takes.py). The last run the
whole application against the production CaptureServer with mock acquisition and the stand-in calibration worker
(glove_rig.py): what a station says while the backend keeps capture from running, and a take left behind by a
session that kept no pair. No real glove is involved anywhere.
"""

from __future__ import annotations

import errno
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import recording_service.recording_service as service_module
from egocap.recording.capture_qc_policy import CaptureQcPolicy
from egocap_web import app as app_module
from egocap_web import glove_pairs as pairs
from egocap_web import glove_service as service
from egocap_web.app import app as real_app
from egocap_web.recording_command import RecordingContext
from egocap_web.recording_session import RecordingSessionCoordinator
from egocap_web.setup_checks import CaptureFacts, DeviceFact
from egocap_web.setup_service import SetupService
from egocap_web.station_uptime import DOWN, READY
from recording_service import CalibrationAsset
from tests.backend.glove_rig import StationThread, write_pair
from tests.backend.qc_takes import ALWAYS_READY, STATION, monitor_offering, take_frames
from tests.backend.real_room import HEAD_STREAM, livekit_room  # noqa: F401
from tests.backend.test_calibration_service import POSITION
from tests.backend.test_day_report_with_takes_waiting import (
    _files,
    _interrupted,
    _new_batch,
    _page,
    _studio,
    _task,
)
from tests.backend.test_glove_routes import (
    _capture_session,
    _capturing,
    _command,
    _copies,
    _finish,
    _gloves,
    _loaded_by_capture,
    _poll,
    _press_until_admitted,
    _ready,
    _station_environment,
    _uptime,
)
from tests.backend.test_setup_routes import BOARD
from tests.backend.test_takes_left_behind_wire import _context, _rows, _send, _take
from tests.recording.unit.calibration_rectify_helpers import good_record

#: A take the capture checks mark bad, which this station sets apart: nothing tracked moves.
NOTHING_MOVES = dict(frozen_head=True, frozen_hands=True)
LEFT, RIGHT = (pairs.ARCHIVE_NAMES[side] for side in pairs.SIDES)
PAIR = {LEFT: b"alex left calibration", RIGHT: b"alex right calibration"}
CAPTURE_CALIBRATING = f"Capture session: {service.CALIBRATING}"
GLOVE_NOT_REPORTED = "Left glove: not reported by the capture session; this station requires it"


@pytest.fixture(autouse=True)
def capture_settled_as_soon_as_it_runs(monkeypatch):
    """Have capture count as settled the moment it runs again, so a test that changes operators does not wait
    the seconds a station does."""
    monkeypatch.setattr(service, "_SETTLED_SECONDS", 0.0)


class _Gloves:
    """What the recorder is handed of the gloves: the loaded pair for a session that opens, and the two names
    alone for a look at what earlier sessions left. Counts the copies asked for."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.copies = 0
        write_pair(folder, "Alex", PAIR[LEFT], PAIR[RIGHT])

    def session_assets(self) -> tuple[CalibrationAsset, ...]:
        self.copies += 1
        pair = pairs.pair_for("Alex")
        return (
            CalibrationAsset(name=LEFT, path=self.folder / pair.left, required=True),
            CalibrationAsset(name=RIGHT, path=self.folder / pair.right, required=True),
        )

    def archive_names(self) -> tuple[CalibrationAsset, ...]:
        never = Path("/dev/null")
        return tuple(CalibrationAsset(name=name, path=never / name, required=False) for name in (LEFT, RIGHT))


async def _station(root: Path, gloves: _Gloves) -> RecordingContext:
    """A backend's recorder at a station with gloves: the application's two configurations, the one that opens
    sessions and the one that only looks, over the real coordinator. Like a backend, it has read the output."""
    monitor = monitor_offering()

    def factory(opens_sessions: bool):
        return app_module._recording_config_factory(
            monitor,
            STATION,
            root,
            video_encoder="opencv_mp4v",
            qc_policy=CaptureQcPolicy(),
            opens_sessions=opens_sessions,
            glove_assets=gloves.session_assets if opens_sessions else gloves.archive_names,
        )

    coordinator = RecordingSessionCoordinator(
        factory(True),
        queue_capacity=8192,
        readiness_check=ALWAYS_READY,
        watch_seconds=0.0,
        scan_config_factory=factory(False),
    )
    await coordinator.refresh_pending()
    return _context(coordinator)


def _pair_in(directory: Path) -> dict[str, bytes]:
    """The glove calibration files a directory holds, by name."""
    return {name: (directory / name).read_bytes() for name in (LEFT, RIGHT) if (directory / name).exists()}


def _no_room_for_the_right_file(monkeypatch) -> None:
    """Have the disk refuse the second file of a pair on its way into a quarantine folder."""
    real = service_module._copy_file_atomic

    def copy(source: Path, dest: Path) -> None:
        if dest.name == RIGHT and "_quarantine" in dest.parts:
            raise OSError(errno.ENOSPC, "No space left on device", str(dest))
        real(source, dest)

    monkeypatch.setattr(service_module, "_copy_file_atomic", copy)


# --- the session's copy of the pair, through the capture checks ----------------------------------------------


async def test_a_take_set_apart_takes_the_whole_pair_with_it_and_never_half(tmp_path, monkeypatch):
    root = tmp_path / "out"
    context = await _station(root, _Gloves(tmp_path / "mcal"))
    try:
        with monkeypatch.context() as full_disk:
            _no_room_for_the_right_file(full_disk)
            stopped = await _take(context, take_frames(**NOTHING_MOVES))
        # Setting the take apart failed between the two files: the take waits, and its folder holds neither.
        assert stopped["last_result"]["outcome"] == "interrupted"
        (waiting,) = _rows(stopped)
        session = root / waiting.split("/")[0]
        folder = root / "_quarantine" / session.name
        assert _pair_in(folder) == {} and _pair_in(session) == PAIR
        # Recovered from the page, the take is set apart with both files of the pair its session kept.
        recovered = await _send(context, "recover_pending", episode_id=waiting)
        assert recovered["snapshot"]["last_result"]["outcome"] == "quarantined", recovered["reason"]
        assert _pair_in(folder) == PAIR and (folder / "episode_0").is_dir()
        assert _pair_in(session) == PAIR
    finally:
        await context.coordinator.close(final=True)


async def test_a_take_discarded_part_way_to_quarantine_leaves_no_half_pair_and_the_sessions_copy_whole(
    tmp_path, monkeypatch
):
    root = tmp_path / "out"
    gloves = _Gloves(tmp_path / "mcal")
    context = await _station(root, gloves)
    try:
        with monkeypatch.context() as full_disk:
            _no_room_for_the_right_file(full_disk)
            stopped = await _take(context, take_frames(**NOTHING_MOVES))
        (waiting,) = _rows(stopped)
        session = root / waiting.split("/")[0]
        folder = root / "_quarantine" / session.name
        discarded = await _send(context, "discard_pending", episode_id=waiting)
        assert discarded["snapshot"]["last_result"]["outcome"] == "discarded", discarded["reason"]
        # The take is gone; the folder it never reached holds no file of the pair, and the session's copy stays.
        assert _pair_in(folder) == {} and _pair_in(session) == PAIR
        record = json.loads((session / ".recording" / "calibration_assets.json").read_text())
        assert record[LEFT] is not None and record[RIGHT] is not None
        # The next take the checks mark bad is set apart with the whole pair, and a kept one changes nothing.
        bad = await _take(context, take_frames(**NOTHING_MOVES))
        assert bad["last_result"]["outcome"] == "quarantined"
        assert (await _take(context))["last_result"]["outcome"] == "kept"
        assert _pair_in(folder) == PAIR and _pair_in(session) == PAIR
        # One session, one copy: asked for when it opened, and not again by any look at earlier sessions.
        await context.coordinator.refresh_pending()
        assert gloves.copies == 1
    finally:
        await context.coordinator.close(final=True)


async def test_a_correction_of_the_sessions_labels_leaves_its_pair_as_it_was_and_its_waiting_take_recoverable(
    tmp_path, monkeypatch
):
    root = tmp_path / "out"
    context = await _station(root, _Gloves(tmp_path / "mcal"))
    try:
        kept = await _take(context)
        session = root / kept["last_result"]["location"].split("/")[0]
        waiting = await _interrupted(context, monkeypatch, "finalize_episode_dir")
        assert waiting in _rows(await _new_batch(context))
        record = (session / ".recording" / "calibration_assets.json").read_bytes()
        client = _page(root, context)
        # The pair is no label and no take's metadata: it neither holds the correction nor is touched by it.
        corrected = _studio(client, session=session.name, studio="Pantry")
        assert (corrected.status_code, corrected.json()["updated"]) == (200, ["episode_0"])
        relabelled = _task(client, session=session.name, episodes="0", task="Wash the cup.")
        assert (relabelled.status_code, relabelled.json()["updated"]) == (200, ["episode_0"])
        assert _pair_in(session) == PAIR
        assert (session / ".recording" / "calibration_assets.json").read_bytes() == record
        # The session is reopened to finish its waiting take: its copies are still the ones it recorded.
        recovered = await _send(context, "recover_pending", episode_id=waiting)
        assert (recovered["outcome"], recovered["reason"]) == ("ok", None)
        assert recovered["snapshot"]["last_result"]["outcome"] == "kept"
        assert _pair_in(session) == PAIR and sorted(_files(session / "episode_1")) != []
    finally:
        await context.coordinator.close(final=True)


# --- capture the backend keeps away, and a station that requires its devices ---------------------------------


async def test_a_required_device_is_not_the_stations_fault_while_capture_is_away_or_only_just_back_for_the_gloves(
    tmp_path,
):
    headset = DeviceFact("Headset", True, None, headset=True, kind="headset")
    back = CaptureFacts(running=True, tracking_fresh=True, devices=(headset,))
    world = SimpleNamespace(facts=CaptureFacts(running=False, error=service.CALIBRATING), pausing=True)
    bench = SimpleNamespace(
        camera_roles={"ego": None, "wrist_left": None, "wrist_right": None},
        required_devices=("headset", "glove_left"),
    )
    stations = SimpleNamespace(
        label=lambda: "Bench A", block_reason=lambda: None, registry=SimpleNamespace(selected=bench)
    )
    setup = SetupService(
        facts=lambda: world.facts,
        stations=stations,
        calibration_dir=lambda: tmp_path / "calibration",
        output_root=tmp_path,
        require_calibration=lambda: False,
        free_bytes=lambda path: 50 * 1024**3,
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

    # Given up for a calibration: one item says so, for every device and camera, and Record is held with it.
    assert await logged() == ("Bench A", READY, None)
    assert setup.block_reason() == CAPTURE_CALIBRATING
    # Capture is back and the glove has not reported yet. Record is held in the device's own sentence; the
    # station, in use for its gloves a moment ago, is not logged as down for it.
    world.facts = back
    assert await logged() == ("Bench A", READY, None)
    assert setup.block_reason() == GLOVE_NOT_REPORTED
    # Once the moment has passed, a glove that still does not report is the station's fault, in that sentence.
    world.pausing = False
    assert await logged() == ("Bench A", DOWN, GLOVE_NOT_REPORTED)


def test_a_station_that_requires_a_glove_says_one_thing_everywhere_while_the_gloves_are_calibrated(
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
            fields = {
                "name": "Bench A",
                "camera_roles": {"ego": "head_human_camera"},
                "required_devices": ["headset", "glove_left"],
            }
            bench = client.post("/api/stations", json=fields, headers=auth).json()["stations"][-1]["id"]
            client.post("/api/stations/select", json={"id": bench}, headers=auth)
            _ready(client)

            started = client.post("/api/gloves/calibration", json={"operator": "Alex"}, headers=auth)
            assert started.status_code == 200, started.json()
            run = started.json()["calibration"]["id"]
            _poll(lambda: monitor.native.started is None)
            # The checklist has one item for capture, with the backend's sentence, and no row for any device:
            # the required glove is not said to be missing while nothing can report.
            _poll(lambda: client.get("/api/setup").json()["blocked_reason"] == CAPTURE_CALIBRATING)
            checks = client.get("/api/setup").json()["checks"]
            capture = next(item for item in checks if item["id"] == "capture")
            assert (capture["status"], capture["detail"]) == ("fail", service.CALIBRATING)
            assert not [item["id"] for item in checks if item["id"].startswith("device:")]
            # Record, the capture status, a calibration tool's take and the live check give the same sentence.
            _poll(lambda: context.snapshot()["not_ready_reason"] == CAPTURE_CALIBRATING)
            assert _command(client, "Alex", "start_episode") == ("rejected", CAPTURE_CALIBRATING)
            assert client.get("/api/capture-status").json()["error_message"] == service.CALIBRATING
            check = client.post("/api/calibration/check", json={"board": BOARD}, headers=auth)
            assert (check.status_code, check.json()) == (409, {"detail": service.CALIBRATING})
            # In use for its gloves, the station is not down.
            assert _uptime(client) == ("Bench A", READY, None)

            cancelled = client.post(
                "/api/gloves/calibration/cancel", json={"calibration": run, "operator": "Alex"}, headers=auth
            )
            assert cancelled.status_code == 200, cancelled.json()
            # Capture comes back, the glove reports, and nothing is logged against the station on the way.
            seen: set[tuple[str, str | None]] = set()

            def back() -> bool:
                seen.add(_uptime(client)[1:])
                return context.snapshot()["ready_to_record"]

            _poll(back)
            assert not [reason for state, reason in seen if state == DOWN and "requires it" in (reason or "")]
            assert client.get("/api/setup").json()["blocked_reason"] is None
    finally:
        station.stop()


# --- a take left behind by a session that kept no pair -------------------------------------------------------


def test_a_take_left_by_a_session_that_kept_no_pair_is_resolved_once_calibration_is_required(
    monkeypatch, unused_tcp_port, tmp_path
):
    station = StationThread(tmp_path, monkeypatch, unused_tcp_port, livekit_streams=(HEAD_STREAM,))
    write_pair(station.directory, "Alex", PAIR[LEFT], PAIR[RIGHT])
    _station_environment(monkeypatch, tmp_path, station)
    try:
        with TestClient(real_app) as client:
            context = client.app.state.recording_context
            auth = {"X-Control-Token": context.control_token}
            _capturing(client)
            context.coordinator.set_task("Pour water.")
            # Sam has no pair, and none is required: Sam's session keeps neither file. Its take is cut off.
            _ready(client)
            _press_until_admitted(client, "Sam")
            waiting = context.snapshot()["current_episode_id"]
            time.sleep(0.3)
            client.portal.call(lambda: context.coordinator.on_capture_lost("capture is not running"))

            def retained() -> bool:
                """Whether the take waits and the recorder has finished setting it aside for that."""
                rows = [row["episode_id"] for row in context.snapshot()["pending_takes"]]
                return rows == [waiting] and context.coordinator.snapshot().active_operation is None

            _poll(retained)
            sams = tmp_path / "recordings" / waiting.split("/")[0]
            assert _copies(sams) == {"left": None, "right": None}
            assert _command(client, "Sam", "new_batch") == ("ok", None)

            # From now on calibration is required, and Alex, who has a pair, records.
            required = client.put("/api/operator-settings", json={"require_calibration": True}, headers=auth)
            assert required.status_code == 200, required.json()
            _ready(client)
            _press_until_admitted(client, "Alex")
            alexs = _finish(client, "Alex")
            assert _copies(alexs) == {"left": PAIR[LEFT], "right": PAIR[RIGHT]}

            # Sam's take is still listed, and the page's command resolves it: the session it lies in is
            # reopened by its own record, which says it was given no pair, whatever is required today.
            _poll(lambda: waiting in [row["episode_id"] for row in context.snapshot()["pending_takes"]])
            assert _command(client, "Alex", "discard_pending", episode_id=waiting) == ("ok", None)
            assert context.snapshot()["pending_takes"] == []
            assert context.last_result["outcome"] == "discarded"
            # Looking at Sam's session took no copy: Alex's open session still holds Alex's pair, and records on.
            assert _copies(alexs) == {"left": PAIR[LEFT], "right": PAIR[RIGHT]}
            _ready(client)
            assert _command(client, "Alex", "start_episode") == ("ok", None)
            assert _finish(client, "Alex") == alexs
    finally:
        station.stop()


# --- a take that records with no glove -----------------------------------------------------------------------


def test_the_headset_tools_take_starts_for_an_operator_without_a_pair_and_changes_nothing_of_the_gloves(
    monkeypatch, unused_tcp_port, tmp_path
):
    station = StationThread(tmp_path, monkeypatch, unused_tcp_port, livekit_streams=(HEAD_STREAM,))
    write_pair(station.directory, "Alex", PAIR[LEFT], PAIR[RIGHT])
    _station_environment(monkeypatch, tmp_path, station)
    # The controller-glove offset tool builds on the head camera's installed calibration.
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    (calibration / "head_camera_intrinsics.json").write_text(json.dumps(good_record()))
    (calibration / "head_camera_extrinsics.json").write_text(json.dumps(POSITION))
    tool = "/api/calibration/recording"
    try:
        with TestClient(real_app) as client:
            context = client.app.state.recording_context
            auth = {"X-Control-Token": context.control_token}
            _capturing(client)
            context.coordinator.set_task("Pour water.")
            settings = {"camera_roles": {"ego": "head_human_camera"}, "require_calibration": True}
            assert client.put("/api/operator-settings", json=settings, headers=auth).status_code == 200
            # Alex, who has a pair, records: capture runs with it and the open session keeps its copy.
            _ready(client)
            _press_until_admitted(client, "Alex")
            alexs = _finish(client, "Alex")
            assert _copies(alexs) == {"left": PAIR[LEFT], "right": PAIR[RIGHT]}
            capture, loaded = _capture_session(client), _loaded_by_capture(client)
            assert loaded == ("Alex_left.mcal", "Alex_right.mcal")

            # Sam has no pair, and one is required. Record is refused, and so is the take of the tool that
            # records with the gloves, in the gloves' own sentence.
            missing = pairs.NO_PAIR.format(operator="Sam")
            assert _command(client, "Sam", "start_episode") == ("rejected", missing)
            gloved = client.post(tool, json={"tool": "glove", "operator": "Sam"}, headers=auth)
            assert (gloved.status_code, gloved.json()) == (409, {"detail": missing})

            # The headset calibration records with no glove: Sam's take of it starts, exempt from the capture
            # checks, and is kept.
            request = {"tool": "camera", "role": "ego", "mode": "intrinsic", "operator": "Sam", "board": BOARD}
            started = client.post(tool, json=request, headers=auth)
            assert started.status_code == 200, started.json()
            time.sleep(0.5)
            stopped = client.post(f"{tool}/stop", json={}, headers=auth).json()
            assert (stopped["phase"], stopped["problem"]) == ("saved", None), stopped
            kept = context.snapshot()["last_result"]
            assert (kept["outcome"], kept["qc_decision"], kept["location"]) == ("kept", "SKIPPED", stopped["take"])
            session, episode = kept["episode_id"].split("/")
            record = json.loads((alexs / ".recording" / f"{episode}.json").read_text())
            assert (record["operator"], record["capture_checks_exempt"]) == ("Sam", True)
            # Nothing of the gloves changed for it: capture was not restarted and runs with the same pair, Alex
            # is still the operator in use, and the take lies in the open session, whose copy is as it was.
            assert (_capture_session(client), _loaded_by_capture(client)) == (capture, loaded)
            assert (_gloves(client)["in_use"], session) == ("Alex", alexs.name)
            assert _copies(alexs) == {"left": PAIR[LEFT], "right": PAIR[RIGHT]}

            # Sam's own next take is refused as before, and Alex records on in the same session.
            assert _command(client, "Sam", "start_episode") == ("rejected", missing)
            _ready(client)
            assert _command(client, "Alex", "start_episode") == ("ok", None)
            assert _finish(client, "Alex") == alexs
            assert _capture_session(client) == capture
    finally:
        station.stop()
