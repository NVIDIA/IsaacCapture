# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The guided glove calibration as the backend runs it: capture is given up for it and comes back on every
path, each step is shown as the glove software names it and starts only on the operator's word with the
capture server's token, and what it made is saved under the operator's names, both files or neither, with
nothing of the attempt left beside them.

The glove software is the scripted stand-in the capture server's own calibration tests use
(tests/capture_server/calibration_fake_worker.py): it names its own steps and writes synthetic bytes. Nothing
here has run against a real glove or the glove maker's software.
"""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest
import websockets

from capture_server import protocol as p
from capture_server.calibration import CalibrationConfig
from capture_server.client import CaptureClient, DeviceQueryError, RequestRejectedError
from capture_server.server import ServerConfig
from egocap_web import app as app_module
from egocap_web import capture_status, reasons
from egocap_web import glove_pairs as pairs
from egocap_web import glove_service as service
from egocap_web.glove_service import GloveRefusal
from egocap_web.station_uptime import DOWN, READY
from tests.backend.glove_rig import Rig, write_pair
from tests.backend.test_capture_status import _ComesUpOrNot
from tests.backend.test_glove_pairs import _fold_case
from tests.capture_server.calibration_helpers import (
    CONTINUOUS_STEPS,
    Station,
    install_fake_worker,
    start_station,
    stop_station,
)
from tests.support.capture_server import poll_until, start_capture_server

TAKE = "finish the take being recorded first"
#: The stand-in's default steps: a pose to hold, then a movement timed at 0.2 s; the same for each glove.
TOKENS = ("left-0", "left-1", "right-0", "right-1")
#: What the stand-in writes for each hand.
MADE = {side: (b"MCAL-" + side.encode()) * 64 for side in pairs.SIDES}
ALEX = ("Alex_left.mcal", "Alex_right.mcal")
#: What a session that fails as it comes up says, in the mock's words.
NATIVE_FAILED = "mock startup_error fault: native entry failed"


@pytest.fixture(autouse=True)
def capture_settled_as_soon_as_it_runs(monkeypatch):
    """Have capture count as settled the moment it runs again, so a test that changes operators does not wait
    the seconds a station does; the tests of that wait set their own."""
    monkeypatch.setattr(service, "_SETTLED_SECONDS", 0.0)


@pytest.fixture
async def make_rig(tmp_path, monkeypatch, unused_tcp_port_factory):
    """Stations with the stand-in calibration worker, each with a rig on it; all are stopped afterwards.

    ``source`` is the acquisition the capture server runs in place of the mock's own, for a test that has its
    sessions fail. ``make.stop`` stops a station in the middle of a test and ``make.station`` starts one, on
    a port that was used before when the capture server is to come back where it was.
    """
    stations, rigs = [], []

    async def station(*, port=None, scenario=None, calibration=True, source=None) -> Station:
        port = port or unused_tcp_port_factory()
        if source is None:
            started = await start_station(tmp_path, monkeypatch, port, scenario=scenario, calibration=calibration)
        else:
            worker, log = install_fake_worker(tmp_path, monkeypatch, scenario)
            directory = tmp_path / "managed-mcal"
            config = ServerConfig(calibration=CalibrationConfig(worker_path=worker, directory=directory))
            running = await start_capture_server(port, source_factory=source, config=config)
            started = Station(f"ws://127.0.0.1:{port}", port, directory, log, running, worker)
        stations.append(started)
        return started

    async def stop(started: Station) -> None:
        stations.remove(started)
        await stop_station(started)

    async def make(*, scenario=None, calibration=True, source=None, **rig_options) -> Rig:
        started = await station(scenario=scenario, calibration=calibration, source=source)
        rig = Rig(started, **rig_options)
        rig.station = started
        rigs.append(rig)
        return rig

    make.station, make.stop = station, stop
    try:
        yield make
    finally:
        for rig in rigs:
            await rig.close()
        for started in list(stations):
            await stop_station(started)


async def _capturing(rig: Rig, operator: str | None = "Alex") -> None:
    await rig.gloves.start_capture(operator)
    await rig.running()


def _names(rig: Rig) -> list[str]:
    """Everything in the folder of calibration files, by name."""
    return sorted(path.name for path in rig.station.directory.iterdir())


def _quick_retries(monkeypatch) -> None:
    """Have capture asked for again without the seconds a station waits between tries."""
    monkeypatch.setattr(capture_status, "_RETRY_FIRST_S", 0.05)
    monkeypatch.setattr(capture_status, "_RETRY_MAX_S", 0.2)


def _silent_catalog(monkeypatch, answers: int = 0) -> None:
    """Have the capture server stop saying which files it has, after ``answers`` more answers."""
    real, left = CaptureClient.query_devices, [answers]

    async def query(self):
        if left[0] <= 0:
            raise DeviceQueryError("no reply to the device query")
        left[0] -= 1
        return await real(self)

    monkeypatch.setattr(CaptureClient, "query_devices", query)


def _uptime(rig: Rig) -> tuple[str, str, str | None]:
    """What the uptime log is told of a station with this glove service, at rest between takes, with recording
    readiness put together as the application puts it together."""
    readiness = app_module._held_while_capture_changes(
        rig.gloves.capture_note, lambda: (rig.monitor.snapshot().running, "capture is not running")
    )
    coordinator = SimpleNamespace(snapshot=lambda: SimpleNamespace(service=None), readiness=readiness)
    context = SimpleNamespace(setup_block=lambda: None)
    return app_module._station_state(coordinator, context, SimpleNamespace(label=lambda: "Bench A"), rig.gloves)


# --- a calibration that completes -------------------------------------------------------------------------------


async def test_a_calibration_gives_capture_up_runs_every_step_on_the_operators_word_and_saves_the_pair(make_rig):
    rig = await make_rig()
    await _capturing(rig)
    first = rig.session()
    assert rig.gloves.state()["problem"] == pairs.NO_PAIR.format(operator="Alex")

    assert await rig.gloves.start_calibration("  Alex ") == "Alex"
    # Capture is given up, and every viewer is told why in the backend's words.
    await poll_until(lambda: rig.monitor.native.started is None)
    snapshot = rig.monitor.snapshot()
    assert (snapshot.running, snapshot.connecting, snapshot.terminal) == (False, False, False)
    assert snapshot.error_message == service.CALIBRATING == rig.gloves.capture_note()
    state = rig.gloves.state()
    assert (state["capture"], state["capture_running"]) == (service.CALIBRATING, False)
    assert state["calibration"]["capture_back"] is False
    assert rig.gloves.take_gate("Alex") == service.CALIBRATING
    # The station is in use for the calibration: the uptime log does not count the pause as a fault.
    assert _uptime(rig) == ("Bench A", READY, None)

    run = await rig.step("left-0")
    # The step is the glove software's own, word for word: the station has no name of its own for this one.
    assert run["step"] == {
        "token": "left-0",
        "side": "left",
        "index": 0,
        "count": 2,
        "title": "Flat hand",
        "software_title": "Flat hand",
        "instruction": "Lay your hand flat.",
        "mode": "hold",
        "duration_seconds": 0.0,
        "continuous": False,
        "estimated_seconds": 0.0,
    }
    assert (run["operator"], run["active"], run["gloves"]) == ("Alex", True, ["left", "right"])
    assert run["files"] == {"left": "Alex_left.mcal", "right": "Alex_right.mcal"}
    # Nothing starts by itself: the prompt waits for as long as the operator takes.
    await asyncio.sleep(0.3)
    assert rig.calibration()["step"]["token"] == "left-0" and rig.station.commands().count("confirm") == 0

    await rig.through(*TOKENS)
    run = await rig.phase("saved")
    assert run["message"] == service.SAVED.format(operator="Alex") and not run["active"]
    assert [step["token"] for step in run["offered"]] == list(TOKENS)
    assert [step["title"] for step in run["offered"]] == ["Flat hand", "Wave", "Flat hand", "Wave"]
    assert rig.station.commands().count("confirm") == 4

    # The operator's two names hold what the attempt made, and nothing of the attempt is left beside them:
    # no file under the attempt's own name, no working file, no marker.
    assert _names(rig) == list(ALEX)
    for side in pairs.SIDES:
        assert (rig.station.directory / f"Alex_{side}.mcal").read_bytes() == MADE[side]

    # Capture comes back by itself, with the new pair, and the batch is ended for it.
    await rig.back()
    assert rig.session() != first and rig.files() == ALEX
    state = rig.gloves.state()
    assert state["problem"] is None and state["capture"] is None and state["capture_running"] is True
    assert (state["found"], state["loaded"]) == (True, {"left": "Alex_left.mcal", "right": "Alex_right.mcal"})
    assert rig.rotations == 1 and rig.gloves.take_gate("Alex") is None
    assert _uptime(rig) == ("Bench A", READY, None)


async def test_calibrations_one_after_another_leave_each_operators_two_files_and_nothing_else(make_rig):
    rig = await make_rig()
    await _capturing(rig)
    expected: list[str] = []
    for operator in ("Alex", "Alex", "Sam"):
        await rig.gloves.start_calibration(operator)
        await rig.through(*TOKENS)
        await rig.phase("saved")
        await rig.back()
        expected = sorted({*expected, f"{operator}_left.mcal", f"{operator}_right.mcal"})
        # However many calibrations there were, the folder the capture server lists holds only the pairs.
        assert _names(rig) == expected
    assert not [name for name in _names(rig) if name.startswith(("cal-", "."))]
    # A calibration cut off after the left glove leaves nothing either, here where the stand-in writes none.
    await rig.gloves.start_calibration("Blake")
    await rig.through("left-0", "left-1")
    run = await rig.step("right-0")
    await rig.gloves.cancel_calibration(run["id"])
    await rig.back()
    assert _names(rig) == expected


async def test_a_step_the_station_renames_is_titled_in_the_stations_words_and_keeps_the_softwares(make_rig):
    software = "Touch your knuckles with your thumb"
    said = "Move your thumb to the base of your little finger and extend it outwards repeatedly"
    steps = [
        {"title": "Flat hand", "instruction": "Lay your hand flat.", "time": 0},
        {"title": software, "instruction": said, "time": 0},
    ]
    rig = await make_rig(scenario={"steps": steps})
    await _capturing(rig)
    await rig.gloves.start_calibration("Alex")
    await rig.through("left-0")
    run = await rig.step("left-1")
    # The name the page shows is the station's; the software's own name and instruction go with it untouched.
    assert run["step"]["title"] == "Touch your inner knuckle with your thumb"
    assert (run["step"]["software_title"], run["step"]["instruction"]) == (software, said)
    # The list of steps offered names it the same way, and leaves the step beside it as the software named it.
    assert [(step["title"], step["software_title"]) for step in run["offered"]] == [
        ("Flat hand", "Flat hand"),
        ("Touch your inner knuckle with your thumb", software),
    ]
    await rig.gloves.cancel_calibration(run["id"])
    await rig.back()


async def test_a_timed_step_reports_its_progress_and_a_continuous_one_its_estimate(make_rig):
    rig = await make_rig(scenario={"steps": [{"title": "Wave", "instruction": "Wave your fingers.", "time": 0.6}]})
    await _capturing(rig)
    await rig.gloves.start_calibration("Alex")
    run = await rig.step("left-0")
    assert (run["step"]["mode"], run["step"]["duration_seconds"]) == ("motion", 0.6)
    await rig.gloves.confirm(run["id"], "left-0")
    seen: list[float] = []

    def progressing() -> bool:
        now = rig.calibration()
        if now["phase"] == "capturing_step" and now["elapsed_seconds"]:
            seen.append(now["elapsed_seconds"])
            # The stand-in's snapshot of a step being read names no glove; one found once stays found.
            assert now["gloves"] == ["left", "right"]
        return len(set(seen)) >= 2

    await poll_until(progressing, timeout_s=10.0)
    assert all(0 < elapsed <= 0.6 + 1e-6 for elapsed in seen) and sorted(seen) == seen
    await rig.through("right-0")
    await rig.phase("saved")
    await rig.back()


async def test_a_continuous_step_carries_the_softwares_estimate_and_no_duration(make_rig):
    rig = await make_rig(scenario={"steps": CONTINUOUS_STEPS})
    await _capturing(rig)
    await rig.gloves.start_calibration("Alex")
    step = (await rig.step("left-0"))["step"]
    assert (step["title"], step["instruction"]) == ("Make a fist", "Lift up your hand and make a fist.")
    assert (step["mode"], step["continuous"], step["estimated_seconds"], step["duration_seconds"]) == (
        "hold",
        True,
        3.0,
        0.0,
    )
    await rig.gloves.cancel_calibration(rig.calibration()["id"])
    await rig.back()


async def test_recalibrating_replaces_the_operators_pair_and_ends_the_batch_though_the_names_are_the_same(
    make_rig,
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex", b"old left", b"old right")
    await _capturing(rig)
    rig.gloves.session_assets()
    rig.session_open = True
    rig.rotation_fails = True
    await rig.gloves.start_calibration("Alex")
    await rig.through(*TOKENS)
    await rig.phase("saved")
    await rig.back()
    assert (rig.station.directory / "Alex_left.mcal").read_bytes() == MADE["left"]
    assert rig.files() == ALEX and _names(rig) == list(ALEX)
    # The open session copied the old files under the same names: a take waits for a new batch.
    assert rig.gloves.take_gate("Alex") == service.NEW_BATCH_FIRST


async def test_a_calibration_saved_for_another_operator_than_the_one_in_use_leaves_what_is_loaded(make_rig):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    await _capturing(rig)
    await rig.gloves.start_calibration("Sam")
    await rig.through(*TOKENS)
    await rig.phase("saved")
    await rig.back()
    assert (rig.station.directory / "Sam_left.mcal").is_file()
    assert rig.files() == ALEX and rig.rotations == 0
    # The page that calibrated Sam is shown Sam's pair as it was found after the save; Alex stays in use.
    sam = rig.gloves.state("Sam")
    assert (sam["operator"], sam["in_use"], sam["current"], sam["found"]) == ("Sam", "Alex", False, True)


async def test_a_name_written_out_by_its_numbers_is_calibrated_and_saved_under_the_encoded_file_names(make_rig):
    rig = await make_rig()
    await _capturing(rig, "José")
    files = {"left": "Jos.e9-_left.mcal", "right": "Jos.e9-_right.mcal"}
    assert await rig.gloves.start_calibration("José") == "José"
    run = await rig.step("left-0")
    assert (run["operator"], run["files"]) == ("José", files)
    await rig.through(*TOKENS)
    ended = await rig.phase("saved")
    assert ended["message"] == service.SAVED.format(operator="José")
    # The page reads the name as the operator typed it; how it is spelled in file names is only in ``files``.
    assert "Jos.e9-" not in json.dumps({key: value for key, value in ended.items() if key != "files"})
    assert _names(rig) == sorted(files.values())
    await rig.back()
    assert rig.files() == (files["left"], files["right"])
    state = rig.gloves.state()
    assert (state["operator"], state["loaded"], state["problem"]) == ("José", files, None)


# --- "saved" is said of files the capture server offers ----------------------------------------------------------


async def test_a_calibration_whose_files_the_capture_server_cannot_list_afterwards_is_not_called_saved(
    make_rig, monkeypatch
):
    rig = await make_rig()
    await _capturing(rig)
    # The folder is at the bound of what the capture server lists: the pair tips it over.
    monkeypatch.setattr(p, "MAX_MCAL_FILES", 1)
    await rig.gloves.start_calibration("Alex")
    await rig.through(*TOKENS)
    ended = await rig.phase("saved", "failed")
    unlisted = pairs.CATALOG_UNAVAILABLE.format(
        reason="the calibration directory has more than 1 selectable files"
    )
    assert (ended["phase"], ended["message"]) == (
        "failed",
        service.SAVED_UNUSABLE.format(operator="Alex", problem=unlisted),
    )
    # The files are in place all the same, and capture comes back with what it ran with: no file.
    assert _names(rig) == list(ALEX)
    await rig.back()
    assert rig.files() == (None, None) and rig.rotations == 0
    assert rig.gloves.state()["loaded"] is None
    # Once the capture server lists the folder again the pair is found and loaded, with nobody asking.
    monkeypatch.setattr(p, "MAX_MCAL_FILES", 2000)
    rig.ahead += service._ASK_AGAIN_SECONDS
    await rig.gloves.settle()
    await rig.running()
    assert rig.files() == ALEX and rig.rotations == 1 and rig.gloves.state()["problem"] is None


async def test_a_recalibration_the_capture_server_does_not_confirm_keeps_the_loaded_names_and_ends_the_batch(
    make_rig, monkeypatch
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex", b"old left", b"old right")
    await _capturing(rig)
    await rig.gloves.start_calibration("Alex")
    await rig.through("left-0", "left-1", "right-0")
    run = await rig.step("right-1")
    # From here the capture server does not say which files it has.
    _silent_catalog(monkeypatch)
    await rig.gloves.confirm(run["id"], "right-1")
    ended = await rig.phase("saved", "failed")
    assert (ended["phase"], ended["message"]) == (
        "failed",
        service.SAVED_UNUSABLE.format(operator="Alex", problem=pairs.NO_ANSWER),
    )
    assert (rig.station.directory / "Alex_left.mcal").read_bytes() == MADE["left"]
    await rig.back()
    # What was loaded is kept and said to be kept; the names hold a new calibration, so the batch is ended.
    assert rig.files() == ALEX and rig.rotations == 1
    state = rig.gloves.state()
    assert (state["problem"], state["note"]) == (None, service.KEPT.format(reason=pairs.DID_NOT_ANSWER))


async def test_a_folder_that_does_not_take_the_files_in_time_ends_the_calibration_and_capture_comes_back(
    make_rig, monkeypatch
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex", b"old left", b"old right")
    await _capturing(rig)
    monkeypatch.setattr(service, "_SAVE_SECONDS", 0.1)
    answering = threading.Event()

    def save_into_a_folder_that_hangs(folder, pair, made) -> None:
        answering.wait(20.0)

    monkeypatch.setattr(service, "save", save_into_a_folder_that_hangs)
    try:
        await rig.gloves.start_calibration("Alex")
        await rig.through(*TOKENS)
        ended = await rig.phase("saved", "failed")
        assert (ended["phase"], ended["message"]) == ("failed", service.SAVE_SLOW)
        # Capture is not kept waiting for the folder: it comes back with the pair there was.
        await rig.back()
        assert rig.files() == ALEX and rig.rotations == 0
        assert (rig.station.directory / "Alex_left.mcal").read_bytes() == b"old left"
        assert (rig.station.directory / "Alex_right.mcal").read_bytes() == b"old right"
    finally:
        answering.set()


@pytest.mark.parametrize("operator", ["Alex", "Sam"])
async def test_files_the_folder_takes_after_the_calibration_was_given_up_are_loaded_between_takes(
    make_rig, monkeypatch, operator
):
    rig = await make_rig()
    folder = rig.station.directory
    write_pair(folder, "Alex", b"old left", b"old right")
    first = await _capturing(rig)
    monkeypatch.setattr(service, "_SAVE_SECONDS", 0.1)
    answering, returning = threading.Event(), threading.Event()
    real = service.save

    def save_into_a_folder_that_answers_late(folder, pair, made) -> None:
        answering.wait(20.0)
        real(folder, pair, made)
        # The files are in place before the folder's thread is back with its answer.
        returning.wait(20.0)

    monkeypatch.setattr(service, "save", save_into_a_folder_that_answers_late)
    try:
        await rig.gloves.start_calibration(operator)
        await rig.through(*TOKENS)
        ended = await rig.phase("saved", "failed")
        assert (ended["phase"], ended["message"]) == ("failed", service.SAVE_SLOW)
        await rig.back()
        back = rig.session()
        assert back != first and rig.files() == ALEX and rig.rotations == 0
        # The save the service gave up, which it takes note of once the folder's thread has come back with it.
        late, _pair = rig.gloves._late_save
        # While the save is still out the duty has nothing to act on.
        await rig.gloves.settle()
        assert rig.session() == back
        # The folder answers after all: the files are in place though the calibration was not called saved.
        answering.set()
        await poll_until(
            lambda: not any(entry.name.startswith("cal-") for entry in folder.iterdir()), timeout_s=10.0
        )
        await poll_until(
            lambda: not [entry for entry in folder.iterdir() if entry.name.startswith(".")], timeout_s=10.0
        )
        # Files that are in place are not yet the save's answer: nothing is acted on before that is back.
        await rig.gloves.settle()
        assert rig.session() == back and not late.done()
    finally:
        answering.set()
        returning.set()
    await poll_until(late.done, timeout_s=10.0)
    rig.blocked = "finish the take being recorded first"
    await rig.gloves.settle()
    # Never under a take, as any change of what capture runs with.
    assert rig.session() == back
    rig.blocked = None
    await rig.gloves.settle()
    await rig.running()
    if operator == "Alex":
        # The names capture runs with hold other bytes: capture loads them again, and the batch ends.
        assert rig.session() != back and rig.files() == ALEX and rig.rotations == 1
        assert (folder / "Alex_left.mcal").read_bytes() != b"old left"
    else:
        # Another operator's files: capture is left alone, and the pair is there when that operator records.
        assert rig.session() == back and rig.rotations == 0
        assert (folder / "Alex_left.mcal").read_bytes() == b"old left"
        await rig.recording("Sam")
        assert rig.files() == ("Sam_left.mcal", "Sam_right.mcal")
    # Once taken note of, the late save is not acted on again.
    settled = rig.session()
    await rig.gloves.settle()
    assert rig.session() == settled


async def test_a_calibration_that_finishes_while_the_folder_is_already_not_answering_is_not_saved_and_says_so(
    make_rig, monkeypatch
):
    rig = await make_rig()
    folder = rig.station.directory
    write_pair(folder, "Alex", b"old left", b"old right")
    await _capturing(rig)
    monkeypatch.setattr(service, "_FOLDER_SECONDS", 0.1)
    answering = threading.Event()
    real = service.look

    def look_into_a_folder_that_hangs(folder, pair):
        answering.wait(20.0)
        return real(folder, pair)

    try:
        await rig.gloves.start_calibration("Alex")
        await rig.step("left-0")
        # A look hangs in the folder while the calibration goes on, and is still out when it completes.
        monkeypatch.setattr(service, "look", look_into_a_folder_that_hangs)
        await rig.gloves.look_up("Sam")
        await rig.through(*TOKENS)
        ended = await rig.phase("saved", "failed")
        assert (ended["phase"], ended["message"]) == ("failed", service.SAVE_NOT_SENT)
        await rig.back()
        # Nothing was sent after the folder, so nothing can land later: the pair is the one there was.
        assert rig.files() == ALEX and rig.rotations == 0
        assert (folder / "Alex_left.mcal").read_bytes() == b"old left"
    finally:
        answering.set()
    await asyncio.sleep(0.2)
    back = rig.session()
    await rig.gloves.settle()
    assert rig.session() == back and (folder / "Alex_left.mcal").read_bytes() == b"old left"


async def test_a_save_given_up_as_too_slow_that_then_fails_changes_nothing_later(make_rig, monkeypatch):
    rig = await make_rig()
    folder = rig.station.directory
    write_pair(folder, "Alex", b"old left", b"old right")
    await _capturing(rig)
    monkeypatch.setattr(service, "_SAVE_SECONDS", 0.1)
    answering = threading.Event()

    def save_that_is_refused_late(folder, pair, made) -> None:
        answering.wait(20.0)
        raise pairs.SaveError(pairs.NOT_SAVED.format(operator=pair.operator))

    monkeypatch.setattr(service, "save", save_that_is_refused_late)
    try:
        await rig.gloves.start_calibration("Alex")
        await rig.through(*TOKENS)
        assert (await rig.phase("saved", "failed"))["message"] == service.SAVE_SLOW
        await rig.back()
        back = rig.session()
    finally:
        answering.set()
    await asyncio.sleep(0.2)
    await rig.gloves.settle()
    await rig.gloves.settle()
    assert rig.session() == back and rig.rotations == 0 and rig.files() == ALEX
    assert (folder / "Alex_left.mcal").read_bytes() == b"old left"


# --- a stale prompt ---------------------------------------------------------------------------------------------


async def test_a_token_of_a_step_that_is_no_longer_waiting_is_refused_and_starts_nothing(make_rig):
    rig = await make_rig()
    await _capturing(rig)
    await rig.gloves.start_calibration("Alex")
    run = await rig.step("left-0")
    await rig.gloves.confirm(run["id"], "left-0")
    await rig.step("left-1")
    confirms = rig.station.commands().count("confirm")
    # The page still showed the first step when the operator pressed: a token the capture server never offered,
    # and one of a step that is still to come, are turned down by the capture server itself.
    for stale in ("left-9", "right-0"):
        with pytest.raises(GloveRefusal) as refused:
            await rig.gloves.confirm(run["id"], stale)
        assert (refused.value.status, refused.value.detail) == (409, service.STALE_STEP)
    now = rig.calibration()
    assert now["phase"] == "awaiting_step" and now["step"]["token"] == "left-1"
    assert rig.station.commands().count("confirm") == confirms
    # A second press on a step already started is no second step either.
    await rig.gloves.confirm(run["id"], "left-0")
    assert rig.station.commands().count("confirm") == confirms
    await rig.gloves.cancel_calibration(run["id"])
    await rig.back()


async def test_a_confirmation_needs_the_calibration_it_is_for_and_a_step_to_start(make_rig):
    rig = await make_rig()
    await _capturing(rig)
    with pytest.raises(GloveRefusal) as none:
        await rig.gloves.confirm("no-such", "left-0")
    assert (none.value.status, none.value.detail) == (404, service.NO_RUN)
    with pytest.raises(GloveRefusal) as nothing:
        await rig.gloves.cancel_calibration("no-such")
    assert (nothing.value.status, nothing.value.detail) == (404, service.NO_RUN)
    await rig.gloves.start_calibration("Alex")
    run = rig.calibration()
    # Before the capture server has accepted the calibration there is no step to start.
    with pytest.raises(GloveRefusal) as early:
        await rig.gloves.confirm(run["id"], "left-0")
    assert (early.value.status, early.value.detail) == (409, service.NOT_STARTED_YET)
    await rig.step("left-0")
    for token in ("", None, 7):
        with pytest.raises(GloveRefusal) as shapeless:
            await rig.gloves.confirm(run["id"], token)
        assert shapeless.value.status == 400
    with pytest.raises(GloveRefusal) as other:
        await rig.gloves.confirm("another-calibration", "left-0")
    assert (other.value.status, other.value.detail) == (409, service.ANOTHER_RUN)
    with pytest.raises(GloveRefusal) as not_this:
        await rig.gloves.cancel_calibration("another-calibration")
    assert (not_this.value.status, not_this.value.detail) == (409, service.ANOTHER_RUN)
    assert rig.calibration()["active"]
    await rig.gloves.cancel_calibration(run["id"])
    await rig.phase("cancelled")
    with pytest.raises(GloveRefusal) as late:
        await rig.gloves.confirm(run["id"], "left-0")
    assert (late.value.status, late.value.detail) == (409, service.RUN_ENDED)
    await rig.back()


async def test_a_step_confirmed_as_the_calibration_ends_says_it_ended_first(make_rig, monkeypatch):
    rig = await make_rig(scenario={"slow_confirm": 5.0})
    await _capturing(rig)
    await rig.gloves.start_calibration("Alex")
    run = await rig.step("left-0")
    confirming = asyncio.ensure_future(rig.gloves.confirm(run["id"], "left-0"))
    await asyncio.sleep(0.2)
    await rig.gloves.cancel_calibration(run["id"])
    with pytest.raises(GloveRefusal) as refused:
        await confirming
    assert (refused.value.status, refused.value.detail) == (409, service.ENDED_FIRST)
    await rig.back()


# --- cancelled, failed, uncertain: the previous pair stays, and capture comes back -------------------------------


async def test_a_cancelled_calibration_saves_nothing_keeps_the_previous_pair_and_brings_capture_back(make_rig):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex", b"old left", b"old right")
    await _capturing(rig)
    await rig.gloves.start_calibration("Alex")
    await rig.through("left-0", "left-1")
    run = await rig.step("right-0")
    await rig.gloves.cancel_calibration(run["id"])
    ended = await rig.phase("cancelled")
    # The operator's own cancel, in the words for it.
    assert ended["message"] == service.CANCELLED and ended["step"] is None
    await rig.back()
    # The left glove was finished and nothing of it is kept: both files are saved together or not at all.
    assert _names(rig) == list(ALEX)
    assert (rig.station.directory / "Alex_left.mcal").read_bytes() == b"old left"
    assert (rig.station.directory / "Alex_right.mcal").read_bytes() == b"old right"
    assert rig.files() == ALEX and rig.rotations == 0
    # A second cancel of a calibration that has ended changes nothing.
    await rig.gloves.cancel_calibration(run["id"])
    assert rig.calibration()["phase"] == "cancelled"


async def test_a_calibration_the_capture_server_ended_by_itself_is_not_worded_as_the_operators_cancel(
    make_rig, monkeypatch
):
    _quick_retries(monkeypatch)
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex", b"old left", b"old right")
    await _capturing(rig)
    await rig.gloves.start_calibration("Alex")
    await rig.through("left-0", "left-1")
    await rig.step("right-0")
    # The capture server is stopped, as for a restart: it ends the calibration itself, and nobody here asked.
    port = rig.station.port
    await make_rig.stop(rig.station)
    ended = await rig.phase("cancelled", "failed")
    assert (ended["phase"], ended["message"]) == ("cancelled", service.SERVER_CANCELLED)
    # Capture is asked for all the same, of a capture server that is not there: that is said, not hidden.
    away = f"{service.COMING_BACK}; the capture server cannot be reached; trying again"
    await poll_until(lambda: rig.gloves.state()["capture"] == away, timeout_s=15.0)
    assert rig.calibration()["capture_back"] is False
    # When the capture server is there again capture comes back by itself, with the pair there was.
    rig.station = await make_rig.station(port=port)
    await rig.back()
    assert rig.files() == ALEX and rig.rotations == 0
    assert (rig.station.directory / "Alex_left.mcal").read_bytes() == b"old left"
    assert _names(rig) == list(ALEX)


async def test_a_calibration_cancelled_before_the_capture_server_accepted_it_is_cancelled_all_the_same(
    make_rig, monkeypatch
):
    rig = await make_rig()
    await _capturing(rig)
    release = asyncio.Event()
    real_start = CaptureClient.start_calibration

    async def held_start(self, **kwargs):
        await release.wait()
        await real_start(self, **kwargs)

    monkeypatch.setattr(CaptureClient, "start_calibration", held_start)
    await rig.gloves.start_calibration("Alex")
    await poll_until(lambda: rig.monitor.native.started is None)
    await rig.gloves.cancel_calibration(rig.calibration()["id"])
    release.set()
    ended = await rig.phase("cancelled", "failed")
    assert (ended["phase"], ended["message"]) == ("cancelled", service.CANCELLED)
    await rig.back()
    assert rig.station.commands() == ["start", "cancel"] or "confirm" not in rig.station.commands()


async def test_a_calibration_the_glove_software_fails_saves_nothing_and_says_what_the_software_said(make_rig):
    rig = await make_rig(scenario={"fail_at_step": ["right", 0]})
    write_pair(rig.station.directory, "Alex", b"old left", b"old right")
    await _capturing(rig)
    await rig.gloves.start_calibration("Alex")
    await rig.through("left-0", "left-1", "right-0")
    ended = await rig.phase("failed")
    assert ended["message"].startswith("the glove software did not complete the calibration (")
    assert "the SDK refused the step" in ended["message"] and "nothing was saved" in ended["message"]
    await rig.back()
    assert (rig.station.directory / "Alex_left.mcal").read_bytes() == b"old left"
    assert (rig.station.directory / "Alex_right.mcal").read_bytes() == b"old right"
    assert rig.files() == ALEX


async def test_glove_software_that_could_not_be_stopped_is_said_in_the_capture_servers_words(make_rig):
    rig = await make_rig(scenario={"unreleased": True})
    await _capturing(rig)
    await rig.gloves.start_calibration("Alex")
    run = await rig.step("left-0")
    await rig.gloves.cancel_calibration(run["id"])
    ended = await rig.phase("failed")
    assert ended["message"].startswith("the capture server could not establish what the glove software did (")
    assert "restart the capture server if capture does not come back" in ended["message"]
    # Capture is asked for again and the capture server, which keeps the gloves, refuses it: said, and retried.
    await poll_until(lambda: "trying again" in (rig.gloves.state()["capture"] or ""), timeout_s=10.0)
    snapshot = rig.monitor.snapshot()
    assert snapshot.connecting and rig.gloves.state()["capture"] == snapshot.error_message
    assert snapshot.error_message.startswith(f"{service.COMING_BACK}; ")
    assert rig.gloves.capture_note() == service.COMING_BACK
    # Asked for is not back: the page is not told the cameras are coming, and the station counts as down.
    assert rig.calibration()["capture_back"] is False
    assert _uptime(rig) == ("Bench A", DOWN, service.COMING_BACK)


async def test_a_calibration_whose_page_went_away_is_cancelled_and_capture_comes_back(make_rig):
    rig = await make_rig()
    await _capturing(rig)
    await rig.gloves.start_calibration("Alex")
    run = await rig.step("left-0")
    # A page that asks after the calibration keeps it going.
    rig.ahead = service.LEASE_SECONDS - 1
    await rig.gloves.settle()
    assert rig.calibration()["active"]
    rig.gloves.watched(run["id"])
    rig.ahead += service.LEASE_SECONDS - 1
    await rig.gloves.settle()
    assert rig.calibration()["active"]
    # A page asking after another calibration does not.
    rig.gloves.watched("another-calibration")
    rig.ahead += 2
    await rig.gloves.settle()
    ended = await rig.phase("cancelled")
    # Not the operator's cancel and not the capture server's: the page that started it stopped asking.
    assert ended["message"] == service.PAGE_GONE
    await rig.back()
    assert rig.files() == (None, None)


async def test_a_cancel_the_capture_server_never_confirms_ends_the_calibration_and_asks_for_capture(
    make_rig, monkeypatch
):
    rig = await make_rig(scenario={"slow_cancel": 1.0})
    monkeypatch.setattr(service, "_CANCEL_SECONDS", 0.2)
    await _capturing(rig)
    await rig.gloves.start_calibration("Alex")
    run = await rig.step("left-0")
    await rig.gloves.cancel_calibration(run["id"])
    ended = await rig.phase("failed")
    assert ended["message"] == service.NO_REPLY_TO_CANCEL
    # The capture server is still stopping the glove software; capture is asked for until it lets go.
    await rig.back()
    # What the capture server said of the calibration after it was given up on changed nothing of how it ended.
    assert rig.calibration()["message"] == service.NO_REPLY_TO_CANCEL


async def test_a_lost_connection_during_the_calibration_saves_nothing_and_brings_capture_back(make_rig):
    rig = await make_rig()
    await _capturing(rig)
    await rig.gloves.start_calibration("Alex")
    await rig.step("left-0")
    # The capture server's side of the calibration's connection goes away.
    await rig.station.server._owner.close()
    ended = await rig.phase("failed", "cancelled")
    assert (ended["phase"], ended["message"]) == ("failed", service.LOST)
    await rig.back()
    assert list(rig.station.directory.glob("*.mcal")) == []


async def test_a_calibration_cancelled_at_once_never_reaches_the_glove_software_and_capture_comes_back(make_rig):
    rig = await make_rig()
    await _capturing(rig)
    await rig.gloves.start_calibration("Alex")
    # Cancelled while capture is still being given up: there is no calibration on the capture server yet.
    await rig.gloves.cancel_calibration(rig.calibration()["id"])
    ended = await rig.phase("cancelled")
    assert ended["message"] == service.CANCELLED
    await rig.back()
    assert rig.station.commands() == []


async def test_a_cancel_reaches_a_start_the_capture_server_has_not_answered_yet(tmp_path, unused_tcp_port):
    answered = asyncio.Event()

    async def silent(connection):
        """A peer that takes the connection and says nothing, as a capture server that is slow to accept."""
        answered.set()
        await connection.wait_closed()

    async with websockets.serve(silent, "127.0.0.1", unused_tcp_port):
        rig = Rig(None, url=f"ws://127.0.0.1:{unused_tcp_port}", folder=tmp_path)
        try:
            await rig.gloves.start_calibration("Alex")
            await answered.wait()
            await poll_until(lambda: rig.calibration()["phase"] == "starting")
            await asyncio.sleep(0.05)
            await rig.gloves.cancel_calibration(rig.calibration()["id"])
            ended = await rig.phase("cancelled", "failed")
            assert (ended["phase"], ended["message"]) == ("cancelled", service.CANCELLED)
            # Capture is asked for again, here of a peer that never answers; that is said, not hidden, and
            # capture is not called back before a session runs.
            await poll_until(lambda: rig.gloves.capture_note() == service.COMING_BACK)
            assert rig.monitor.snapshot().connecting and rig.gloves.state()["capture"] == service.COMING_BACK
            assert rig.calibration()["capture_back"] is False
        finally:
            await rig.close()


# --- capture comes back whatever happens at the hand-back, and is back only once it runs ------------------------


async def test_capture_is_called_back_only_once_a_session_runs_again_not_when_it_was_asked_for(
    make_rig, monkeypatch
):
    _quick_retries(monkeypatch)
    source = _ComesUpOrNot()
    rig = await make_rig(source=source)
    write_pair(rig.station.directory, "Alex")
    await _capturing(rig)
    await rig.gloves.start_calibration("Alex")
    run = await rig.step("left-0")
    # From here the capture stack accepts a start and then does not come up, as one whose devices the glove
    # software has only just let go.
    source.failing = True
    await rig.gloves.cancel_calibration(run["id"])
    await rig.phase("cancelled")
    said = f"{service.COMING_BACK}; {NATIVE_FAILED}; trying again"
    started = source.started
    await poll_until(
        lambda: source.started >= started + 3 and rig.gloves.state()["capture"] == said, timeout_s=15.0
    )
    state = rig.gloves.state()
    # Asked for, accepted and gone again is not back.
    assert (state["calibration"]["capture_back"], state["capture_running"]) == (False, False)
    assert rig.monitor.released is None and rig.gloves.capture_note() == service.COMING_BACK
    # A station that does not get its capture back is down, with what the backend is doing about it.
    assert _uptime(rig) == ("Bench A", DOWN, service.COMING_BACK)
    # The fault lifts, and nobody has to ask: capture runs, with the pair it had, and is then called back.
    source.failing = False
    await poll_until(lambda: rig.calibration()["capture_back"], timeout_s=15.0)
    back = rig.gloves.state()
    assert (back["capture"], back["capture_running"]) == (None, True)
    assert rig.files() == ALEX and _uptime(rig) == ("Bench A", READY, None)


async def test_capture_that_is_slow_to_stop_and_slow_to_start_is_waited_for_and_is_neither_back_nor_down_meanwhile(
    make_rig, monkeypatch
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    await _capturing(rig)
    real_stop, real_start = CaptureClient.stop, CaptureClient.start
    coming_up = asyncio.Event()
    coming_up.set()

    async def slow_stop(self) -> None:
        # A capture stack that takes its time letting go of the devices.
        await asyncio.sleep(0.6)
        await real_stop(self)

    async def start_when_the_stack_is_up(self, **kwargs) -> None:
        await coming_up.wait()
        await real_start(self, **kwargs)

    monkeypatch.setattr(CaptureClient, "stop", slow_stop)
    monkeypatch.setattr(CaptureClient, "start", start_when_the_stack_is_up)
    await rig.gloves.start_calibration("Alex")
    # The glove software is not asked before capture has let go: until then the calibration is starting.
    await asyncio.sleep(0.3)
    assert rig.calibration()["phase"] == "starting" and rig.station.commands() == []
    assert rig.gloves.state()["capture"] == service.CALIBRATING
    run = await rig.step("left-0")
    coming_up.clear()
    await rig.gloves.cancel_calibration(run["id"])
    await rig.phase("cancelled")
    await poll_until(lambda: rig.gloves.capture_note() == service.COMING_BACK)
    await asyncio.sleep(0.3)
    # Capture was asked for and nothing has gone wrong with that: it is not back yet, and the station not down.
    state = rig.gloves.state()
    assert (state["capture"], state["capture_running"]) == (service.COMING_BACK, False)
    assert state["calibration"]["capture_back"] is False and rig.gloves.take_gate("Alex") is None
    assert _uptime(rig) == ("Bench A", READY, None)
    coming_up.set()
    await rig.back()
    assert rig.files() == ALEX and rig.gloves.state()["capture"] is None


async def test_capture_comes_back_with_what_was_loaded_when_the_look_for_the_pair_fails_at_the_hand_back(
    make_rig, monkeypatch, caplog
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    await _capturing(rig)
    await rig.gloves.start_calibration("Alex")
    run = await rig.step("left-0")
    real_look, failed = service.look, []

    def look_that_fails_once(folder, pair):
        if not failed:
            failed.append(pair.operator)
            raise RuntimeError("a fault nobody planned for")
        return real_look(folder, pair)

    monkeypatch.setattr(service, "look", look_that_fails_once)
    await rig.gloves.cancel_calibration(run["id"])
    await rig.back()
    assert failed == ["Alex"] and "could not be chosen as capture comes back" in caplog.text
    assert rig.files() == ALEX and rig.rotations == 0
    assert rig.calibration()["message"] == service.CANCELLED and rig.gloves.take_gate("Alex") is None


async def test_an_answer_the_capture_server_cannot_give_at_the_hand_back_keeps_what_was_loaded(
    make_rig, monkeypatch
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    await _capturing(rig)
    await rig.gloves.start_calibration("Sam")
    await rig.through("left-0", "left-1", "right-0")
    run = await rig.step("right-1")
    # The capture server answers once more, as the pair is saved, and is silent when capture comes back.
    _silent_catalog(monkeypatch, answers=1)
    await rig.gloves.confirm(run["id"], "right-1")
    ended = await rig.phase("saved", "failed")
    assert (ended["phase"], ended["message"]) == ("saved", service.SAVED.format(operator="Sam"))
    await rig.back()
    # Not knowing is not "Alex has no pair": the loaded files stay, and no batch ends for another's files.
    assert rig.files() == ALEX and rig.rotations == 0
    state = rig.gloves.state()
    assert (state["problem"], state["note"]) == (None, service.KEPT.format(reason=pairs.DID_NOT_ANSWER))
    assert state["loaded"] == {"left": "Alex_left.mcal", "right": "Alex_right.mcal"}


# --- a station without the glove plugin -------------------------------------------------------------------------


async def test_a_station_without_the_glove_plugin_can_still_have_a_pair_made_and_holds_takes_meanwhile(make_rig):
    rig = await make_rig(plugins=())
    await _capturing(rig)
    assert await rig.take("Alex") is None
    await rig.gloves.start_calibration("Alex")
    # From the request on, before capture is given up: the gate knows of the calibration at any station.
    assert rig.gloves.take_gate("Alex") == service.CALIBRATING
    await rig.step("left-0")
    assert await rig.take("Alex") == service.CALIBRATING == await rig.take("Sam")
    await rig.through(*TOKENS)
    await rig.phase("saved")
    await rig.back()
    assert _names(rig) == list(ALEX) and rig.rotations == 0
    assert rig.monitor.native.started.effective_config.plugins == ()
    assert await rig.take("Alex") is None


# --- what is refused before capture is touched ------------------------------------------------------------------


async def test_a_calibration_never_starts_while_a_take_is_recorded_or_waits(make_rig):
    rig = await make_rig()
    await _capturing(rig)
    first = rig.session()
    for blocked in (TAKE, "an interrupted take is waiting; recover or discard it on the recording page first"):
        rig.blocked = blocked
        with pytest.raises(GloveRefusal) as refused:
            await rig.gloves.start_calibration("Alex")
        assert (refused.value.status, refused.value.detail) == (409, blocked)
    assert rig.gloves.state()["calibration"] is None
    assert rig.session() == first and rig.monitor.snapshot().running
    assert rig.station.commands() == []


async def test_a_take_admitted_between_the_request_and_the_release_ends_the_calibration_and_keeps_capture(
    make_rig,
):
    rig = await make_rig()
    await _capturing(rig)
    first = rig.session()
    await rig.gloves.start_calibration("Alex")
    # The request was answered; before the calibration's own task has its turn a take is admitted.
    rig.blocked = TAKE
    ended = await rig.phase("failed", "cancelled", "saved")
    assert (ended["phase"], ended["message"]) == ("failed", TAKE)
    # Capture was never given up under the take, and the glove software was never started.
    await poll_until(lambda: rig.calibration()["capture_back"])
    assert rig.session() == first and rig.monitor.snapshot().running and rig.monitor.released is None
    assert rig.gloves.capture_note() is None and rig.station.commands() == []
    rig.blocked = None
    assert await rig.take("Alex") is None


async def test_a_calibration_that_never_gave_capture_up_leaves_what_capture_is_said_to_run_with(make_rig):
    rig = await make_rig()
    await _capturing(rig)
    first = rig.session()
    # The operator in use is given a pair, and nobody has looked for it yet.
    write_pair(rig.station.directory, "Alex", b"alex left", b"alex right")
    await rig.gloves.start_calibration("Sam")
    rig.blocked = TAKE
    ended = await rig.phase("failed", "cancelled", "saved")
    assert (ended["phase"], ended["message"]) == ("failed", TAKE)
    await poll_until(lambda: rig.calibration()["capture_back"])
    # Capture went on as it was, without files: nothing may say Alex's pair is loaded, and the take being
    # recorded keeps its batch and would copy no file capture does not run with.
    assert rig.session() == first and rig.files() == (None, None)
    assert rig.gloves.state()["loaded"] is None and rig.rotations == 0
    assert {asset.path.parent for asset in rig.gloves.session_assets()} == {service._NEVER_A_FILE}
    # The pair is loaded as at any other time: when a page has it looked for, between takes.
    rig.blocked = None
    await rig.gloves.look_up("Alex")
    await rig.running()
    assert rig.files() == ALEX and rig.gloves.state()["loaded"] == {"left": ALEX[0], "right": ALEX[1]}


async def test_a_calibration_needs_an_operator_whose_name_can_name_the_files_and_a_folder_to_save_into(make_rig):
    rig = await make_rig()
    await _capturing(rig)
    with pytest.raises(GloveRefusal) as nameless:
        await rig.gloves.start_calibration("  ")
    assert (nameless.value.status, nameless.value.detail) == (400, service.ENTER_OPERATOR)
    # A name is too long by what its file names come to: a plain character counts once, any other several times.
    for fits, too_long in (("x" * 122, "x" * 123), ("é" * 30, "é" * 31)):
        assert pairs.pair_for(fits) is not None
        with pytest.raises(GloveRefusal) as long:
            await rig.gloves.start_calibration(too_long)
        assert (long.value.status, long.value.detail) == (400, pairs.TOO_LONG.format(operator=too_long))
    blind = await make_rig(folder=None)
    await _capturing(blind)
    with pytest.raises(GloveRefusal) as nowhere:
        await blind.gloves.start_calibration("Alex")
    assert (nowhere.value.status, nowhere.value.detail) == (409, service.NO_FOLDER_TO_SAVE)
    for untouched in (rig, blind):
        assert untouched.gloves.state()["calibration"] is None
        assert untouched.monitor.snapshot().running and untouched.station.commands() == []


async def test_a_calibration_is_refused_for_a_name_the_disk_would_confuse_with_another_operators(
    make_rig, monkeypatch
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex", b"Alex left", b"Alex right")
    await _capturing(rig)
    with monkeypatch.context() as folding:
        # A disk that folds case, whatever disk the test runs on: "alex" would write over Alex's files.
        _fold_case(folding, rig.station.directory)
        with pytest.raises(GloveRefusal) as clash:
            await rig.gloves.start_calibration("alex")
    assert (clash.value.status, clash.value.detail) == (409, pairs.CASE_CLASH.format(operator="alex"))
    assert rig.gloves.state()["calibration"] is None
    assert rig.monitor.snapshot().running and rig.station.commands() == []
    assert (rig.station.directory / "Alex_left.mcal").read_bytes() == b"Alex left" and _names(rig) == list(ALEX)


async def test_a_second_calibration_is_refused_while_one_runs_and_allowed_once_capture_is_back(make_rig):
    rig = await make_rig()
    await _capturing(rig)
    await rig.gloves.start_calibration("Alex")
    run = await rig.step("left-0")
    with pytest.raises(GloveRefusal) as refused:
        await rig.gloves.start_calibration("Alex")
    assert (refused.value.status, refused.value.detail) == (409, service.ALREADY_CALIBRATING)
    await rig.gloves.cancel_calibration(run["id"])
    await rig.back()
    await rig.gloves.start_calibration("Alex")
    assert rig.calibration()["id"] != run["id"]
    await rig.through(*TOKENS)
    await rig.phase("saved")
    await rig.back()


# --- a capture server that cannot calibrate ---------------------------------------------------------------------


async def test_a_capture_server_with_no_glove_software_refuses_in_its_own_words_and_capture_comes_back(
    tmp_path, monkeypatch, unused_tcp_port
):
    station = await start_station(tmp_path, monkeypatch, unused_tcp_port, calibration=False)
    rig = Rig(station, folder=tmp_path / "somewhere")
    try:
        await _capturing(rig)
        first = rig.session()
        await rig.gloves.start_calibration("Alex")
        ended = await rig.phase("failed")
        # The capture server's own account, without the prefix this backend's sentence already carries.
        assert ended["message"] == service.NOT_AVAILABLE.format(
            reason="the server has no calibration directory (--manus-calibration-dir) and no Manus calibration "
            "worker (--manus-calibrator)"
        )
        await rig.back()
        assert rig.session() != first
    finally:
        await rig.close()
        await stop_station(station)


async def test_a_capture_server_that_stays_busy_is_given_up_on_after_a_while_and_capture_is_asked_for_again(
    make_rig, monkeypatch
):
    rig = await make_rig()
    monkeypatch.setattr(service, "_START_SECONDS", 0.6)
    await _capturing(rig)

    async def busy(self, **kwargs):
        raise RequestRejectedError("cal", p.RejectionReason.BUSY, "another session is already active")

    monkeypatch.setattr(CaptureClient, "start_calibration", busy)
    await rig.gloves.start_calibration("Alex")
    ended = await rig.phase("failed")
    assert ended["message"] == service.SERVER_BUSY.format(reason="another session is already active")
    await rig.back()


async def test_a_capture_server_that_cannot_be_reached_is_said_plainly_and_capture_is_asked_for_again(
    make_rig, monkeypatch
):
    rig = await make_rig()
    monkeypatch.setattr(service, "_START_SECONDS", 0.6)
    await _capturing(rig)

    async def unreachable(self, **kwargs):
        raise OSError("connection refused")

    monkeypatch.setattr(CaptureClient, "start_calibration", unreachable)
    await rig.gloves.start_calibration("Alex")
    ended = await rig.phase("failed")
    assert ended["message"] == service.NOT_REACHED
    await rig.back()


async def test_an_unexpected_fault_ends_the_calibration_with_a_plain_sentence_and_capture_comes_back(
    make_rig, monkeypatch
):
    rig = await make_rig()
    await _capturing(rig)

    async def broken(self, **kwargs):
        raise RuntimeError("a fault nobody planned for, in /some/directory")

    monkeypatch.setattr(CaptureClient, "start_calibration", broken)
    await rig.gloves.start_calibration("Alex")
    ended = await rig.phase("failed")
    assert ended["message"] == service.UNEXPECTED
    await rig.back()


# --- saving ------------------------------------------------------------------------------------------------------


async def test_a_backend_given_another_folder_than_the_capture_servers_saves_nothing_and_says_so(
    make_rig, tmp_path
):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    rig = await make_rig(folder=elsewhere)
    await _capturing(rig)
    await rig.gloves.start_calibration("Alex")
    await rig.through(*TOKENS)
    ended = await rig.phase("failed")
    assert ended["message"] == pairs.FILES_NOT_FOUND
    await rig.back()
    assert list(elsewhere.iterdir()) == []


async def test_a_completed_calibration_that_names_only_one_glove_saves_nothing(make_rig, monkeypatch):
    rig = await make_rig()
    await _capturing(rig)
    real_start = CaptureClient.start_calibration

    async def one_sided(self, *, sides, **kwargs):
        await real_start(self, sides=(p.HandSide.LEFT,), **kwargs)

    monkeypatch.setattr(CaptureClient, "start_calibration", one_sided)
    await rig.gloves.start_calibration("Alex")
    await rig.through("left-0", "left-1")
    ended = await rig.phase("failed")
    assert ended["message"] == service.INCOMPLETE
    await rig.back()
    assert not (rig.station.directory / "Alex_left.mcal").exists()


# --- while the calibration runs, and at shutdown ----------------------------------------------------------------


async def test_during_a_calibration_no_take_changes_the_operator_in_use_whose_pair_capture_returns_with(
    make_rig,
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Sam")
    await _capturing(rig)
    await rig.gloves.start_calibration("Alex")
    run = await rig.step("left-0")
    # A take of another operator is held, and does not make that operator the one in use.
    assert await rig.take("Sam") == service.CALIBRATING
    assert rig.gloves.state()["in_use"] == "Alex"
    # A page that names an operator has the pair looked up and shown; nothing is restarted under the calibration.
    assert await rig.gloves.look_up("Sam") == "Sam"
    shown = rig.gloves.state("Sam")
    assert (shown["found"], shown["current"], shown["loaded"]) == (True, False, None)
    # The operator in use is given a pair meanwhile, and a page has it looked for: it is not loaded yet.
    write_pair(rig.station.directory, "Alex")
    await rig.gloves.look_up("Alex")
    assert rig.monitor.native.started is None and rig.monitor.snapshot().error_message == service.CALIBRATING
    assert rig.gloves.state()["loaded"] is None and rig.rotations == 0
    await rig.gloves.cancel_calibration(run["id"])
    await rig.back()
    # Capture comes back with the pair the operator in use has by then, and the batch is ended for it.
    assert rig.files() == ALEX and rig.rotations == 1
    # Sam's own take then has capture restarted for Sam's pair, as at any other time.
    await rig.recording("Sam")
    assert rig.files() == ("Sam_left.mcal", "Sam_right.mcal")


async def test_shutdown_cancels_a_calibration_on_the_capture_server_and_starts_no_capture(make_rig):
    rig = await make_rig()
    await _capturing(rig)
    await rig.gloves.start_calibration("Alex")
    await rig.step("left-0")
    await rig.gloves.aclose()
    run = rig.calibration()
    # It ended as cancelled, and capture is neither asked for nor called back: the application stops next.
    assert (run["phase"], run["capture_back"]) == ("cancelled", False)
    assert rig.monitor.native.started is None and rig.monitor.released == service.CALIBRATING
    assert "cancel" in rig.station.commands()
    # The capture server is free again: the worker was stopped, not left holding the gloves.
    await poll_until(lambda: rig.station.server._active_session is None)


async def test_shutdown_just_after_a_calibration_was_asked_for_starts_neither_it_nor_capture(make_rig):
    rig = await make_rig()
    await _capturing(rig)
    await rig.gloves.start_calibration("Alex")
    await rig.gloves.aclose()
    run = rig.calibration()
    assert run["phase"] == "cancelled" and rig.station.commands() == []
    assert rig.monitor.native.started is None


async def test_shutdown_does_not_wait_for_a_calibration_that_will_not_stop(make_rig, monkeypatch):
    rig = await make_rig(scenario={"slow_cancel": 2.0})
    monkeypatch.setattr(service, "_CLOSE_SECONDS", 0.2)
    await _capturing(rig)
    await rig.gloves.start_calibration("Alex")
    await rig.step("left-0")
    started = asyncio.get_running_loop().time()
    await rig.gloves.aclose()
    assert asyncio.get_running_loop().time() - started < 1.5
    run = rig.calibration()
    assert (run["phase"], run["message"]) == ("failed", service.UNEXPECTED)
    assert rig.monitor.native.started is None


async def test_a_reason_quoted_from_the_capture_server_is_one_bounded_line_and_never_names_a_path():
    assert reasons.quoted("the worker did not respond within 20 s; it may be blocked inside the SDK") == (
        "the worker did not respond within 20 s; it may be blocked inside the SDK"
    )
    assert reasons.quoted("two\n  lines") == "two lines"
    assert reasons.quoted("cannot use /var/lib/somewhere: permission denied") == reasons.SEE_LOG
    assert reasons.quoted("cannot launch C:\\somewhere\\worker") == reasons.SEE_LOG
    assert reasons.quoted(None) == reasons.SEE_LOG and reasons.quoted("  ") == reasons.SEE_LOG
    # A ratio or a date is no path, and is shown; a path that begins or ends with a digit is still withheld.
    assert reasons.quoted("3/4 frames arrived since 2026/12/03") == "3/4 frames arrived since 2026/12/03"
    for path in ("no such file: /srv/7/3", "cannot read gloves/2", "cannot read 2/gloves", "see /2026/12"):
        assert reasons.quoted(path) == reasons.SEE_LOG
    assert len(reasons.quoted("x" * 1000)) == 240


# --- one change at a time, and files that land or change while nobody looks --------------------------------------


async def test_while_capture_comes_back_after_a_calibration_another_operators_take_does_not_have_it_restarted(
    make_rig, monkeypatch
):
    monkeypatch.setattr(service, "_SETTLED_SECONDS", 0.6)
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    await _capturing(rig)
    await rig.gloves.start_calibration("Kim")
    run = await rig.step("left-0")
    real_start, coming_up = CaptureClient.start, asyncio.Event()

    async def start_when_the_stack_is_up(self, **kwargs) -> None:
        await coming_up.wait()
        await real_start(self, **kwargs)

    monkeypatch.setattr(CaptureClient, "start", start_when_the_stack_is_up)
    await rig.gloves.cancel_calibration(run["id"])
    await rig.phase("cancelled")
    await poll_until(lambda: rig.gloves.capture_note() == service.COMING_BACK)
    # Capture is coming back with Alex's pair. Sam's take does not take it away before it is there.
    for _ in range(3):
        assert await rig.take("Sam") == service.COMING_BACK
    assert rig.gloves.state()["in_use"] == "Alex"
    coming_up.set()
    await rig.back()
    # Back, for Alex, who records at once; Sam's take waits a few seconds more, and then has it restarted.
    assert await rig.take("Alex") is None and rig.files() == ALEX
    assert await rig.take("Sam") == service.ONLY_JUST_BACK
    assert rig.gloves.state()["in_use"] == "Alex" and rig.rotations == 0
    await asyncio.sleep(0.6)
    await rig.recording("Sam")
    assert rig.files() == ("Sam_left.mcal", "Sam_right.mcal") and rig.rotations == 1


async def test_capture_that_does_not_come_back_after_a_calibration_holds_other_operators_for_thirty_seconds_only(
    make_rig, monkeypatch
):
    _quick_retries(monkeypatch)
    source = _ComesUpOrNot()
    rig = await make_rig(source=source)
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    await _capturing(rig)
    await rig.gloves.start_calibration("Kim")
    run = await rig.step("left-0")
    # From here the capture stack accepts a start and then does not come up.
    source.failing = True
    await rig.gloves.cancel_calibration(run["id"])
    await rig.phase("cancelled")
    started = source.started
    await poll_until(lambda: source.started >= started + 3, timeout_s=15.0)
    # Capture is coming back with Alex's pair, and Sam's take does not take it away.
    assert await rig.take("Sam") in (service.COMING_BACK, service.ONLY_JUST_BACK)
    assert rig.gloves.state()["in_use"] == "Alex"
    # Half a minute after it was asked for no session runs, and Sam's take makes a change of its own.
    rig.ahead = 30.0
    held = await rig.take("Sam")
    assert held is None and rig.gloves.state()["in_use"] == "Sam"
    source.failing = False
    await rig.recording("Sam")
    assert rig.files() == ("Sam_left.mcal", "Sam_right.mcal")


async def test_the_only_operator_at_a_station_that_names_nobody_records_right_after_their_own_calibration(
    make_rig, monkeypatch
):
    monkeypatch.setattr(service, "_SETTLED_SECONDS", 3600.0)
    rig = await make_rig()
    await _capturing(rig, None)
    await rig.gloves.start_calibration("Alex")
    await rig.through(*TOKENS)
    await rig.phase("saved")
    await rig.back()
    # Nobody is the operator in use yet, so capture came back for nobody: there is no one whose capture the
    # first take could take away, and it is not kept waiting for capture to settle.
    held = await rig.take("Alex")
    assert held is None and rig.gloves.state()["in_use"] == "Alex"
    await rig.recording("Alex")
    assert rig.files() == ALEX
    # What an operator who does wait for capture to settle is told is true of a station with one operator.
    assert "another operator" not in service.ONLY_JUST_BACK
    assert not any(name in service.ONLY_JUST_BACK for name in ("Alex", ".mcal", "/"))


async def test_a_save_the_folder_took_late_is_taken_note_of_by_the_next_take_before_any_duty_has_run(
    make_rig, monkeypatch
):
    rig = await make_rig()
    folder = rig.station.directory
    write_pair(folder, "Alex", b"old left", b"old right")
    await _capturing(rig)
    monkeypatch.setattr(service, "_SAVE_SECONDS", 0.1)
    answering, returning = threading.Event(), threading.Event()
    real = service.save

    def save_into_a_folder_that_answers_late(folder, pair, made) -> None:
        answering.wait(20.0)
        real(folder, pair, made)
        # The files are in place before the folder's thread is back with its answer.
        returning.wait(20.0)

    monkeypatch.setattr(service, "save", save_into_a_folder_that_answers_late)
    try:
        await rig.gloves.start_calibration("Alex")
        await rig.through(*TOKENS)
        assert (await rig.phase("saved", "failed"))["message"] == service.SAVE_SLOW
        await rig.back()
        back = rig.session()
        # The save the service gave up, which it takes note of once the folder's thread has come back with it.
        late, _pair = rig.gloves._late_save
        assert await rig.take("Alex") is None
        # The folder takes the files after all: Alex's two names hold the new calibration.
        answering.set()
        await poll_until(lambda: (folder / "Alex_left.mcal").read_bytes() == MADE["left"], timeout_s=10.0)
        await poll_until(
            lambda: not [entry for entry in folder.iterdir() if entry.name.startswith(".")], timeout_s=10.0
        )
    finally:
        answering.set()
        returning.set()
    await poll_until(late.done, timeout_s=10.0)
    # Alex presses Record before the backend's duty has had a turn: capture, which still runs with what the
    # names held before, is restarted for that take, and the take's session copies what capture then runs with.
    assert await rig.take("Alex") is None
    assert rig.session() != back or not rig.monitor.snapshot().running
    await rig.recording("Alex")
    assert rig.session() != back and rig.files() == ALEX and rig.rotations == 1
    copies = [asset.path.read_bytes() for asset in rig.gloves.session_assets()]
    assert copies == [MADE["left"], MADE["right"]]


async def test_files_refused_at_a_start_while_the_capture_server_cannot_list_its_folder_point_at_the_folder(
    make_rig, monkeypatch
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex", b"old left", b"old right")
    await _capturing(rig)
    assert rig.files() == ALEX
    # The folder goes over what the capture server lists, as one that collects files of other origin does.
    monkeypatch.setattr(p, "MAX_MCAL_FILES", 1)
    reason = "the calibration directory has more than 1 selectable files"
    await rig.gloves.start_calibration("Alex")
    await rig.through(*TOKENS)
    ended = await rig.phase("saved", "failed")
    unlisted = pairs.CATALOG_UNAVAILABLE.format(reason=reason)
    assert ended["message"] == service.SAVED_UNUSABLE.format(operator="Alex", problem=unlisted)
    await rig.back()
    # Capture came back without the files: the capture server will not load from a folder it cannot list.
    assert rig.files() == (None, None)
    said = [rig.gloves.state()["problem"], rig.gloves.named_detail(), ended["message"]]
    # Asked again a while later, it still cannot list the folder.
    rig.ahead += service._ASK_AGAIN_SECONDS + 1
    await rig.gloves.settle()
    said.append(rig.gloves.state()["problem"])
    rig.required = True
    said.append(await rig.take("Alex"))
    # Whatever the operator is shown, the remedy is the folder, and whose it is to see to; another
    # calibration would only add two files to it.
    assert said[0] == service.BEGIN_REFUSED_UNLISTED.format(operator="Alex", reason=reason)
    for sentence in said:
        assert "whoever looks after the station checks that folder" in sentence, sentence
        assert "calibrate the gloves again" not in sentence, sentence


async def test_a_calibration_left_waiting_longer_than_a_pause_may_last_is_logged_as_a_station_that_is_down(
    make_rig,
):
    rig = await make_rig()
    await _capturing(rig)
    await rig.gloves.start_calibration("Alex")
    run = await rig.step("left-0")
    logged = []
    # The dialog stays open on its first step, which keeps the calibration going; nobody is at the station.
    for seconds in (0, service._PAUSE_SECONDS - 5, service._PAUSE_SECONDS + 5, 8 * 3600):
        rig.ahead = seconds
        rig.gloves.watched(run["id"])
        await rig.gloves.settle()
        assert rig.calibration()["phase"] == "awaiting_step"
        logged.append(_uptime(rig))
    in_use, down = ("Bench A", READY, None), ("Bench A", DOWN, service.CALIBRATING)
    assert logged == [in_use, in_use, down, down]
    # When it ends at last capture comes back, and the station is ready.
    await rig.gloves.cancel_calibration(run["id"])
    await rig.back()
    assert _uptime(rig) == in_use


# --- an operator whose pair is under the other spelling ----------------------------------------------------------

#: The spelling that is read and never written: the name as it stands, then the hand with a capital letter.
ALEX_OTHER = ("AlexLeft.mcal", "AlexRight.mcal")
THERE = {"left": b"there before, left", "right": b"there before, right"}


def _write_other(rig: Rig) -> None:
    """Put Alex's two files in the folder under the other spelling, as a person copying them in would."""
    rig.station.directory.mkdir(parents=True, exist_ok=True)
    for name, side in zip(ALEX_OTHER, pairs.SIDES, strict=True):
        (rig.station.directory / name).write_bytes(THERE[side])


def _others_as_they_were(rig: Rig) -> bool:
    return all(
        (rig.station.directory / name).read_bytes() == THERE[side]
        for name, side in zip(ALEX_OTHER, pairs.SIDES, strict=True)
    )


async def test_a_calibration_for_an_operator_with_a_pair_under_the_other_spelling_saves_under_the_tools_own_names(
    make_rig,
):
    rig = await make_rig()
    folder = rig.station.directory
    _write_other(rig)
    await _capturing(rig)
    first = rig.session()
    assert rig.files() == ALEX_OTHER
    before = rig.gloves.state()
    assert before["loaded"] == before["expected"] == {"left": "AlexLeft.mcal", "right": "AlexRight.mcal"}

    await rig.gloves.start_calibration("Alex")
    run = await rig.step("left-0")
    # What the calibration is saved as is said from its start: the tool's own names, whatever is loaded.
    assert run["files"] == {"left": "Alex_left.mcal", "right": "Alex_right.mcal"}
    assert rig.gloves.state()["loaded"] == {"left": "AlexLeft.mcal", "right": "AlexRight.mcal"}
    await rig.through(*TOKENS)
    run = await rig.phase("saved")
    assert run["message"] == service.SAVED.format(operator="Alex")

    # The two files that were there are in place byte for byte, beside the pair the calibration made; nothing
    # else is in the folder.
    assert _names(rig) == sorted([*ALEX, *ALEX_OTHER])
    assert _others_as_they_were(rig)
    for side in pairs.SIDES:
        assert (folder / f"Alex_{side}.mcal").read_bytes() == MADE[side]

    # Capture comes back with the pair under the tool's own names, and the batch is ended for it.
    await rig.back()
    assert rig.session() != first and rig.files() == ALEX and rig.rotations == 1
    state = rig.gloves.state()
    assert (state["found"], state["problem"]) == (True, None)
    assert state["loaded"] == state["expected"] == {"left": "Alex_left.mcal", "right": "Alex_right.mcal"}
    # From then on those names win: a look, a take and a session's copy all go by them.
    second = rig.session()
    await rig.gloves.look_up("Alex")
    assert await rig.take("Alex") is None
    await rig.gloves.settle()
    assert rig.session() == second and rig.files() == ALEX and rig.rotations == 1
    assert [asset.path for asset in rig.gloves.session_assets()] == [folder / name for name in ALEX]
    assert rig.gloves.named_detail() == "for Alex: Alex_left.mcal and Alex_right.mcal"
    assert _others_as_they_were(rig) and _names(rig) == sorted([*ALEX, *ALEX_OTHER])


async def test_a_calibration_that_saves_nothing_brings_capture_back_with_the_pair_under_the_other_spelling(
    make_rig,
):
    rig = await make_rig()
    _write_other(rig)
    await _capturing(rig)
    await rig.gloves.start_calibration("Alex")
    run = await rig.step("left-0")
    await rig.gloves.cancel_calibration(run["id"])
    await rig.back()
    assert rig.calibration()["message"] == service.CANCELLED
    # Nothing was saved, so nothing is under the tool's own names, and the pair there was is loaded again.
    assert rig.files() == ALEX_OTHER and rig.rotations == 0
    assert _names(rig) == sorted(ALEX_OTHER) and _others_as_they_were(rig)
    assert rig.gloves.take_gate("Alex") is None
