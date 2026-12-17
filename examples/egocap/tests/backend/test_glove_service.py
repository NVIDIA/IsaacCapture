# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Whose glove calibration files capture runs with: the operator in use is the one whose take was last asked
for, that operator's pair is chosen by name from what the capture server offers and loaded by restarting capture
between takes, a page that names an operator is shown their pair and nothing more, an answer the capture server
could not give keeps what is loaded, and what holds a take is said in words that name no folder.

Every test runs against the production CaptureServer with mock acquisition (tests/backend/glove_rig.py); the
calibration files are synthetic bytes. The recorder is stood in for by the rig, whose ``take`` asks for a take
the way the recorder does. What a real glove makes of a file is stood in for by a status the test writes. The
guided calibration itself is in test_glove_calibration.py.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from capture_server import mcal_catalog
from capture_server import protocol as p
from capture_server.calibration import CalibrationConfig
from capture_server.client import CaptureClient, CaptureStatus, CaptureStatusType
from capture_server.server import ServerConfig
from egocap_web import capture_status
from egocap_web import glove_pairs as pairs
from egocap_web import glove_service as service
from egocap_web.glove_service import GloveRefusal
from egocap_web.setup_checks import FAIL, PASS, WARN, CaptureFacts, GloveFact, checklist
from tests.backend.glove_rig import Rig, write_pair
from tests.capture_server.calibration_helpers import Station, install_fake_worker, start_station, stop_station
from tests.support.capture_server import poll_until, start_capture_server
from tests.support.fake_isaac_capture import build_mock_source_factory

#: What the recorder says while a take forbids a change of capture: one being recorded, one that waits.
TAKE = "finish the take being recorded first"
INTERRUPTED = "an interrupted take is waiting; recover or discard it on the recording page first"

ALEX = ("Alex_left.mcal", "Alex_right.mcal")
SAM = ("Sam_left.mcal", "Sam_right.mcal")
BLAKE = ("Blake_left.mcal", "Blake_right.mcal")
NO_FILES = (None, None)
NO_HANDS = {"left": None, "right": None}
#: Everything a page is told of the gloves.
STATE_KEYS = {
    "uses_gloves",
    "required",
    "operator",
    "in_use",
    "current",
    "expected",
    "found",
    "loaded",
    "problem",
    "note",
    "hands",
    "waiting",
    "capture",
    "capture_running",
    "can_save",
    "calibration",
}

#: The two ways the capture server can fail to say which files it has.
SILENT, UNAVAILABLE = "does not answer in time", "says its catalog is unavailable"
CANNOT_SAY = (SILENT, UNAVAILABLE)
#: How the mock words a session that was accepted and then did not come up.
DID_NOT_COME_UP = "mock startup_error fault: native entry failed"

#: How long capture must have run before another operator's take may have it restarted, as a station has it.
SETTLED_SECONDS = service._SETTLED_SECONDS

not_the_superuser = pytest.mark.skipif(
    os.geteuid() == 0, reason="the superuser reads a directory whatever its permissions say"
)


@pytest.fixture(autouse=True)
def capture_settled_as_soon_as_it_runs(monkeypatch):
    """Have capture count as settled the moment it runs again, so a test that changes operators does not wait
    the seconds a station does; the tests of that wait set their own."""
    monkeypatch.setattr(service, "_SETTLED_SECONDS", 0.0)


@pytest.fixture
async def make_rig(tmp_path, monkeypatch, unused_tcp_port_factory):
    """Stations with the stand-in calibration worker, each with a rig on it; all are stopped afterwards.
    ``source_factory`` gives a station acquisition the test controls in place of the mock's own."""
    stations, rigs = [], []

    async def make(*, scenario=None, calibration=True, config=None, source_factory=None, **rig_options) -> Rig:
        port = unused_tcp_port_factory()
        if source_factory is None:
            station = await start_station(
                tmp_path, monkeypatch, port, scenario=scenario, calibration=calibration, config=config
            )
        else:
            worker, log = install_fake_worker(tmp_path, monkeypatch, scenario)
            directory = tmp_path / "managed-mcal"
            wanted = dataclasses.replace(
                config or ServerConfig(), calibration=CalibrationConfig(worker_path=worker, directory=directory)
            )
            running = await start_capture_server(port, source_factory=source_factory, config=wanted)
            station = Station(f"ws://127.0.0.1:{port}", port, directory, log, running, worker)
        stations.append(station)
        rig = Rig(station, **rig_options)
        rig.station = station
        rigs.append(rig)
        return rig

    async def stop(station: Station) -> None:
        """Stop a station in the middle of a test: a capture server that goes away."""
        stations.remove(station)
        await stop_station(station)

    make.stop = stop
    try:
        yield make
    finally:
        for rig in rigs:
            await rig.close()
        for station in stations:
            await stop_station(station)


def _hand(side: str, reason: p.StatusReason) -> p.DeviceStatus:
    return p.DeviceStatus(
        id=f"device-hand-{side}",
        path=f"/hand/{side}",
        type="hand",
        description=f"{side} hand",
        provider_id="provider-manus",
        status=p.DeviceState.DEGRADED if reason is not p.StatusReason.NONE else p.DeviceState.CONNECTED,
        reason=reason,
        error="glove calibration failed" if reason is not p.StatusReason.NONE else "",
    )


def _report(rig: Rig, **reasons: p.StatusReason) -> None:
    """Have the running session report each hand with a reason, as the glove plugin's status would."""
    status = p.StatusSnapshot(
        updated_at_ns=1, devices=tuple(_hand(side, reason) for side, reason in reasons.items())
    )
    session = rig.monitor.native.started.session_id
    rig.monitor.native = dataclasses.replace(
        rig.monitor.native,
        status=CaptureStatus(session, CaptureStatusType.STATUS_CHANGE, True, None, None, status),
        latest_status=status,
    )


async def _capturing(rig: Rig, operator: str | None = "Alex") -> str | None:
    """Start capture as the backend does when it starts, for the operator the station names, and wait until
    it runs; returns the capture session's id."""
    await rig.gloves.start_capture(operator)
    await rig.running()
    return rig.session()


def _both(files: tuple[str | None, str | None]) -> dict[str, str | None]:
    """A pair's two file names as the page reads them."""
    return {"left": files[0], "right": files[1]}


def _could_record(rig: Rig, operator: str) -> bool:
    """Whether a take of ``operator`` would start now as far as the gloves and capture go: the gate holds
    nothing, the backend is doing nothing to capture, and a session runs."""
    return (
        rig.gloves.take_gate(operator) is None
        and rig.gloves.capture_note() is None
        and rig.monitor.snapshot().running
    )


def _records_only_with(rig: Rig, operator: str, files: tuple[str | None, str | None]) -> bool:
    """Whether, at this moment, a take of ``operator`` is either held or would record with ``files`` loaded:
    what must hold at every moment of a change of pair."""
    return not _could_record(rig, operator) or rig.files() == files


def _queries(patched, *, held: float = 0) -> SimpleNamespace:
    """Count the device queries the service sends (``asked``) and the ones answered (``answered``), and keep
    the first ``held`` of them waiting until ``release`` is set: a capture server that takes its time."""
    seen = SimpleNamespace(asked=0, answered=0, release=asyncio.Event())
    real = CaptureClient.query_devices

    async def watched(self):
        seen.asked += 1
        if seen.asked <= held:
            await seen.release.wait()
        devices = await real(self)
        seen.answered += 1
        return devices

    patched.setattr(CaptureClient, "query_devices", watched)
    return seen


#: For ``_queries``: every query waits.
EVERY = float("inf")


@contextlib.contextmanager
def _catalog_that_cannot_say(monkeypatch, kind: str):
    """For as long as the block lasts the capture server gives no definite answer about its files: it does not
    answer within the time the service waits, or it answers that its catalog is unavailable. Yields the reason
    as the service quotes it (``reason``) and how often it was asked (``asked``)."""
    with monkeypatch.context() as patched:
        if kind == SILENT:
            patched.setattr(service, "_CATALOG_SECONDS", 0.05)
            unsure = SimpleNamespace(reason=pairs.DID_NOT_ANSWER, asked=0)

            async def unanswered(self):
                unsure.asked += 1
                await asyncio.sleep(3600)

            patched.setattr(CaptureClient, "query_devices", unanswered)
        else:
            # The capture server's own scan refuses to list a folder with more files than one reply carries.
            patched.setattr(p, "MAX_MCAL_FILES", 1)
            unsure = _queries(patched)
            unsure.reason = "the calibration directory has more than 1 selectable files"
        yield unsure


def _restarts(rig: Rig, monkeypatch, *, held: bool = False) -> SimpleNamespace:
    """Watch the restarts of capture the service asks the monitor for. ``asked`` lists, for each, the reason
    given and what the capture status said the moment the restart had been asked. With ``held`` no restart
    begins until ``release`` is set, as while the monitor is busy with another change; ``waiting`` counts those."""
    seen = SimpleNamespace(asked=[], waiting=0, release=asyncio.Event())
    real = rig.monitor.restart

    async def watched(note: str) -> None:
        if held:
            seen.waiting += 1
            await seen.release.wait()
        await real(note)
        seen.asked.append((note, rig.gloves.capture_note(), rig.monitor.snapshot()))

    monkeypatch.setattr(rig.monitor, "restart", watched)
    return seen


def _held_starts(patched) -> SimpleNamespace:
    """Keep every capture start the backend asks for from reaching the capture server until ``release`` is
    set: capture that was asked for and is not accepted yet."""
    held = SimpleNamespace(release=asyncio.Event())
    real = CaptureClient.start

    async def start(self, **kwargs) -> None:
        await held.release.wait()
        await real(self, **kwargs)

    patched.setattr(CaptureClient, "start", start)
    return held


def _slow_stops(patched, seconds: float) -> None:
    """Have every capture session take ``seconds`` to stop, as a capture stack letting go of its devices."""
    real = CaptureClient.stop

    async def stop(self) -> None:
        await asyncio.sleep(seconds)
        await real(self)

    patched.setattr(CaptureClient, "stop", stop)


def _session_would_copy(rig: Rig) -> dict[str, bytes | None]:
    """What a session opened now would keep of the gloves' calibration, per hand: the file's bytes, or None
    for a hand it is given no file for."""
    hands = dict(zip(pairs.SIDES, rig.gloves.session_assets(), strict=True))
    return {side: asset.path.read_bytes() if asset.path.is_file() else None for side, asset in hands.items()}


def _hung_folder(patched) -> SimpleNamespace:
    """Have the backend's own look at the folder block until ``release`` is set, as a network folder that
    stopped answering does. ``looks`` lists the operators looked for."""
    hung = SimpleNamespace(looks=[], release=threading.Event())
    real = service.look

    def blocked(folder: Path, pair: pairs.Pair) -> pairs.FolderLook:
        hung.looks.append(pair.operator)
        hung.release.wait(60)
        return real(folder, pair)

    patched.setattr(service, "look", blocked)
    return hung


async def _settled_until(rig: Rig, reached) -> None:
    """Run the settle duty, as the application does each second, until ``reached`` says so."""
    async with asyncio.timeout(10):
        while True:
            await rig.gloves.settle()
            if reached():
                return
            await asyncio.sleep(0.01)


async def _cancelled_and_back(rig: Rig) -> None:
    """Cancel the guided calibration once it has reached its first step, and wait until capture runs again."""
    await rig.phase("awaiting_step")
    await rig.gloves.cancel_calibration(rig.calibration()["id"])
    await rig.back()


#: The mock's own faults: a session that is accepted and fails as it comes up, and one that runs for a moment
#: and then fails.
NEVER_RUNS, RUNS_THEN_FAILS = "startup_error", "fatal_acquisition_error"


class _FailsToComeUp:
    """Mock acquisition whose sessions are accepted and then fail while ``failing`` is set: at native start-up,
    as a capture stack whose devices were not yet let go, or after they ran for a moment (``fault``)."""

    def __init__(self, fault: str = NEVER_RUNS) -> None:
        self.failing = False
        self.started = 0
        self._good = build_mock_source_factory(scenario="demo", seed=1)
        self._bad = build_mock_source_factory(scenario="demo", seed=1, ic_faults={fault})

    def __call__(self, begin):
        self.started += 1
        return (self._bad if self.failing else self._good)(begin)


class _FailsWith:
    """Mock acquisition whose sessions are accepted and then fail at native start-up whenever they are given the
    calibration files of ``operator``: a capture stack that cannot start with one pair. No glove plugin is known
    to do this; it stands for whatever keeps capture from coming up with the files it was given."""

    def __init__(self, operator: str) -> None:
        self.left = pairs.pair_for(operator).left
        self.started = 0
        self._good = build_mock_source_factory(scenario="demo", seed=1)
        self._bad = build_mock_source_factory(scenario="demo", seed=1, ic_faults={NEVER_RUNS})

    def __call__(self, begin):
        self.started += 1
        given = any(getattr(plugin, "left_calibration", None) == self.left for plugin in begin.plugins)
        return (self._bad if given else self._good)(begin)


# --- the pair capture starts with -------------------------------------------------------------------------------


async def test_the_operator_the_station_names_has_their_pair_passed_at_the_first_capture_start(make_rig):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    await _capturing(rig)
    assert rig.files() == ALEX
    state = rig.gloves.state()
    assert (state["operator"], state["in_use"], state["current"]) == ("Alex", "Alex", True)
    assert (state["found"], state["problem"], state["note"], state["waiting"]) == (True, None, None, None)
    assert state["loaded"] == state["expected"] == _both(ALEX)
    assert state["uses_gloves"] and state["can_save"] and state["capture_running"]
    assert (state["capture"], state["calibration"], state["hands"]) == (None, None, NO_HANDS)
    assert set(state) == STATE_KEYS and state["required"] is False
    # One capture session only: nothing was restarted to get there.
    assert rig.monitor.generation == 1 and rig.rotations == 0
    assert rig.gloves.uses_gloves and rig.gloves.capture_note() is None


async def test_with_no_operator_in_use_capture_starts_without_files_and_says_a_take_loads_them(make_rig):
    rig = await make_rig()
    await _capturing(rig, None)
    assert rig.files() == NO_FILES
    state = rig.gloves.state()
    assert state["uses_gloves"] and state["loaded"] is None
    assert (state["operator"], state["in_use"], state["current"], state["expected"]) == (None, None, True, None)
    assert state["problem"] == pairs.NO_OPERATOR
    # The backend hears an operator's name only with a take, so it cannot say that a page has none: it says
    # what it knows, and what brings the calibration in.
    assert pairs.NO_OPERATOR == (
        "no take naming an operator has been asked for in this run yet, so no glove calibration is loaded; it is "
        "loaded for the operator named on the recording page when Record is pressed"
    )
    assert "no operator name is set" not in pairs.NO_OPERATOR
    # A page that names its operator to look their files up is shown them, and is still not who records.
    write_pair(rig.station.directory, "Alex")
    assert await rig.gloves.look_up("Alex") == "Alex"
    assert rig.gloves.fact() == GloveFact(pairs.NO_OPERATOR) and rig.gloves.state()["in_use"] is None
    # A take that names nobody is not the glove service's to hold, and makes nobody the operator in use.
    assert await rig.take("") is None and rig.gloves.state()["in_use"] is None
    assert rig.gloves.fact() == GloveFact(pairs.NO_OPERATOR)
    # The take that names the operator is what the sentence said it would be.
    await rig.recording("Alex")
    assert rig.gloves.fact() == GloveFact(None, service.PUBLIC_LOADED) and rig.files() == ALEX


async def test_a_pair_with_one_side_missing_is_refused_naming_the_missing_file(make_rig):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    (rig.station.directory / "Alex_right.mcal").unlink()
    await _capturing(rig)
    assert rig.files() == NO_FILES
    state = rig.gloves.state()
    assert state["problem"] == pairs.ONE_SIDE.format(have="left", operator="Alex", missing="Alex_right.mcal")
    assert state["found"] is False and state["loaded"] is None


async def test_a_file_the_catalog_will_not_list_is_refused_by_name(make_rig):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex", right=b"")
    await _capturing(rig)
    assert rig.files() == NO_FILES
    assert rig.gloves.state()["problem"] == pairs.NOT_OFFERED.format(names="Alex_right.mcal")


async def test_a_capture_server_started_without_a_folder_says_so(tmp_path, monkeypatch, unused_tcp_port):
    station = await start_station(tmp_path, monkeypatch, unused_tcp_port, calibration=False)
    rig = Rig(station, folder=None)
    try:
        await _capturing(rig)
        state = rig.gloves.state()
        assert state["problem"] == pairs.CATALOG_OFF and state["can_save"] is False
        # A catalog that is switched off is a definite answer, and the sentence names nobody.
        assert state["found"] is False and rig.gloves.fact() == GloveFact(pairs.CATALOG_OFF)
    finally:
        await rig.close()
        await stop_station(station)


async def test_a_server_config_without_calibration_still_lists_the_folder(tmp_path, monkeypatch, unused_tcp_port):
    # The folder alone (no calibration worker) is enough for pairs to be chosen and loaded.
    folder = tmp_path / "pairs"
    write_pair(folder, "Alex")
    station = await start_station(
        tmp_path,
        monkeypatch,
        unused_tcp_port,
        calibration=False,
        config=ServerConfig(manus_calibration_dir=folder),
    )
    rig = Rig(station, folder=folder)
    try:
        await _capturing(rig)
        assert rig.files() == ALEX
    finally:
        await rig.close()
        await stop_station(station)


# --- a take makes its operator the operator in use ---------------------------------------------------------------


async def test_the_first_take_after_each_change_of_name_is_admitted_at_once_where_nobody_has_files(make_rig):
    rig = await make_rig()
    first = await _capturing(rig, None)
    for operator in ("Alex", "Sam", "Alex", "Sam"):
        assert await rig.take(operator) is None
        state = rig.gloves.state()
        assert (state["in_use"], state["operator"], state["current"]) == (operator, operator, True)
        assert state["problem"] == pairs.NO_PAIR.format(operator=operator)
    # Nothing had to change, so nothing did: the same capture session, the same batch.
    assert rig.session() == first and rig.monitor.generation == 1 and rig.rotations == 0
    assert rig.monitor.snapshot().running and rig.gloves.capture_note() is None


async def test_a_take_of_the_operator_in_use_again_with_the_same_pair_restarts_nothing(make_rig):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    first = await _capturing(rig)
    for _ in range(3):
        assert await rig.take("Alex") is None
    assert rig.session() == first and rig.monitor.generation == 1 and rig.rotations == 0
    assert rig.monitor.snapshot().running


async def test_a_take_of_an_operator_with_another_pair_restarts_capture_and_ends_the_batch_once_for_their_files(
    make_rig, monkeypatch
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    first = await _capturing(rig)
    restarts = _restarts(rig, monkeypatch)
    # The take's own gate holds nothing once the restart is asked: capture not running is what holds it then.
    assert await rig.take("Sam") is None
    assert rig.gloves.state()["in_use"] == "Sam"
    [(note, said, shown)] = restarts.asked
    # What every page is shown meanwhile is why capture is not running, in words that name nobody.
    assert note == said == shown.error_message == service.RESTARTING_WITH
    assert shown.connecting and not shown.terminal and not shown.running
    assert "Sam" not in note and "Alex" not in note
    await rig.recording("Sam")
    assert rig.session() != first and rig.monitor.generation == 2
    assert rig.files() == SAM and rig.gloves.state()["loaded"] == _both(SAM)
    assert rig.gloves.capture_note() is None and rig.monitor.snapshot().error_message is None
    # However often Record was pressed meanwhile, the batch ended once and capture restarted once.
    assert rig.rotations == 1 and len(restarts.asked) == 1


async def test_a_take_of_an_operator_without_a_pair_restarts_capture_without_the_previous_operators_files(
    make_rig, monkeypatch
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    await _capturing(rig)
    restarts = _restarts(rig, monkeypatch)
    assert await rig.take("Sam") is None
    [(note, said, shown)] = restarts.asked
    assert note == said == shown.error_message == service.RESTARTING_WITHOUT
    assert "Sam" not in note and "Alex" not in note
    await rig.recording("Sam")
    # Sam is never recorded with Alex's calibration loaded.
    assert rig.files() == NO_FILES and rig.rotations == 1
    state = rig.gloves.state()
    assert (state["operator"], state["loaded"], state["found"]) == ("Sam", None, False)
    assert state["expected"] == _both(SAM)
    assert state["problem"] == pairs.NO_PAIR.format(operator="Sam")


async def test_takes_of_two_operators_in_turn_swap_the_pair_each_way(make_rig):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    await _capturing(rig)
    await rig.recording("Sam")
    assert rig.files() == SAM
    await rig.recording("Alex")
    assert rig.files() == ALEX
    assert rig.monitor.generation == 3 and rig.rotations == 2


async def test_the_gate_asked_about_an_operator_whose_take_was_never_announced_holds_it_and_starts_nothing(
    make_rig,
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    first = await _capturing(rig)
    assert rig.gloves.take_gate("Alex") is None
    # The gate answers from memory: it has no pair in hand for Sam, and it starts nothing itself.
    assert rig.gloves.take_gate("Sam") == service.LOOKING_UP.format(operator="Sam")
    await asyncio.sleep(0.1)
    assert rig.session() == first and rig.gloves.state()["in_use"] == "Alex" and rig.rotations == 0


async def test_while_capture_is_being_restarted_for_a_take_the_gate_holds_that_take(make_rig, monkeypatch):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    await _capturing(rig)
    restarts = _restarts(rig, monkeypatch, held=True)
    asking = asyncio.ensure_future(rig.take("Sam"))
    await poll_until(lambda: restarts.waiting == 1)
    # The restart is decided and the monitor has not said anything yet: Alex's session still runs.
    assert rig.gloves.state()["in_use"] == "Sam" and rig.files() == ALEX
    assert rig.gloves.take_gate("Sam") == service.LOOKING_UP.format(operator="Sam")
    assert not _could_record(rig, "Sam")
    restarts.release.set()
    assert await asking is None
    await rig.recording("Sam")
    assert rig.files() == SAM


async def test_a_session_opened_with_another_pair_holds_a_take_until_a_new_batch(make_rig):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    await _capturing(rig)
    # A session opens, and copies Alex's files.
    rig.gloves.session_assets()
    rig.session_open = True
    assert await rig.take("Alex") is None
    # The batch cannot be ended when the pair changes, so the open session still holds Alex's files.
    rig.rotation_fails = True
    assert await rig.take("Sam") == service.NEW_BATCH_FIRST
    await rig.running()
    assert rig.files() == SAM and await rig.take("Sam") == service.NEW_BATCH_FIRST
    # A new batch: the next session copies what is loaded now.
    rig.session_open = False
    assert await rig.take("Sam") is None
    rig.gloves.session_assets()
    rig.session_open = True
    assert await rig.take("Sam") is None


async def test_naming_the_files_for_a_look_at_earlier_sessions_takes_no_copy_and_requires_none(make_rig):
    rig = await make_rig()
    rig.required = True
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    await _capturing(rig)
    assert await rig.take("Alex") is None
    # The session that opens copies Alex's files, which are required here.
    opened = rig.gloves.session_assets()
    rig.session_open = True
    assert [(asset.name, asset.path.name, asset.required) for asset in opened] == [
        ("glove_calibration_left.mcal", "Alex_left.mcal", True),
        ("glove_calibration_right.mcal", "Alex_right.mcal", True),
    ]
    # The pair changes and the batch cannot be ended: the open session still holds Alex's files.
    rig.rotation_fails = True
    assert await rig.take("Sam") == service.NEW_BATCH_FIRST
    await rig.running()
    assert rig.files() == SAM
    # A configuration that looks at what earlier sessions left is built every few seconds, with a session open.
    # It names the same two files, so a take recorded here is found recorded under it; it asks for no copy, so
    # the open session is still known to hold another pair; and it requires neither file, so a session that
    # was given none, or another operator's, is reopened to resolve its take.
    for _ in range(3):
        named = rig.gloves.archive_names()
        assert [asset.name for asset in named] == [asset.name for asset in opened]
        assert not any(asset.required or asset.path.exists() for asset in named)
    assert await rig.take("Sam") == service.NEW_BATCH_FIRST
    # Asking for the copy is what a session's opening does: it is then taken to hold what is loaded.
    rig.session_open = False
    assert await rig.take("Sam") is None
    rig.gloves.session_assets()
    rig.session_open = True
    assert await rig.take("Sam") is None


# --- a take that records with no glove ---------------------------------------------------------------------------

#: The tracking devices each calibration tool's take records with, as the tools say them.
HEADSET_TAKE = frozenset({"headset", "controller_left", "controller_right"})
GLOVE_TAKE = HEADSET_TAKE | {"glove_left", "glove_right"}


async def test_a_take_that_records_with_no_glove_changes_nothing_and_is_not_refused_for_an_operator_without_a_pair(
    make_rig, monkeypatch
):
    rig = await make_rig()
    rig.required = True
    write_pair(rig.station.directory, "Alex", b"alex left", b"alex right")
    first = await _capturing(rig)
    assert await rig.take("Alex") is None
    # A session is open with Alex's files, which capture runs with.
    assert _session_would_copy(rig) == {"left": b"alex left", "right": b"alex right"}
    rig.session_open = True
    restarts = _restarts(rig, monkeypatch)
    queries = _queries(monkeypatch)

    def untouched() -> bool:
        """Whether capture, the batch and the operator in use are what they were."""
        state = rig.gloves.state()
        same_capture = (rig.session(), rig.files(), restarts.asked, rig.rotations) == (first, ALEX, [], 0)
        return same_capture and (state["in_use"], state["problem"]) == ("Alex", None)

    # Sam has no pair. The headset calibration records with no glove: its take is not asked whose it is.
    await rig.gloves.before_take("Sam", HEADSET_TAKE)
    assert rig.gloves.take_gate("Sam", HEADSET_TAKE) is None
    assert untouched() and queries.asked == 0
    # Sam's own take and the take of the tool that records with the gloves are refused as before, and
    # nothing is changed for them either: an operator without a pair restarts nothing where one is required.
    missing = pairs.NO_PAIR.format(operator="Sam")
    assert await rig.take("Sam") == missing
    await rig.gloves.before_take("Sam", GLOVE_TAKE)
    assert rig.gloves.take_gate("Sam", GLOVE_TAKE) == missing
    assert untouched()
    # The answer held for Sam's own take is not taken away by a take without gloves under another name.
    await rig.gloves.before_take("Kim", HEADSET_TAKE)
    assert rig.gloves.take_gate("Sam") == missing
    # Alex records on with the session as it was.
    assert await rig.take("Alex") is None and untouched()


async def test_a_take_with_no_glove_is_held_only_for_the_session_it_would_be_recorded_into(
    make_rig, monkeypatch, tmp_path
):
    rig = await make_rig()
    folder = rig.station.directory
    write_pair(folder, "Alex", b"alex left", b"alex right")
    write_pair(folder, "Sam", b"sam left", b"sam right")
    await _capturing(rig)
    assert await rig.take("Alex") is None
    rig.gloves.session_assets()
    rig.session_open = True
    # A change of pair is under way: capture restarts for Sam, then the batch is being ended for it.
    rig.rotation_held = asyncio.Event()
    changing = asyncio.ensure_future(rig.take("Sam"))

    def back_with_sams() -> bool:
        """Whether capture runs again, with Sam's files."""
        return rig.monitor.native.started is not None and rig.files() == SAM and rig.monitor.snapshot().running

    await poll_until(back_with_sams, timeout_s=10.0)
    assert rig.gloves.take_gate("Kim", HEADSET_TAKE) == service.ONLY_JUST_BACK
    # The batch is ended for Sam's pair; the session the next take opens copies it.
    rig.session_open = False
    rig.rotation_held.set()
    assert await changing is None
    assert rig.gloves.take_gate("Kim", HEADSET_TAKE) is None
    rig.gloves.session_assets()
    rig.session_open = True
    # A batch that could not be ended still holds another pair's copy: no take is recorded into it.
    rig.rotation_fails = True
    assert await rig.take("Alex") == service.NEW_BATCH_FIRST
    await rig.running()
    assert rig.gloves.take_gate("Kim", HEADSET_TAKE) == service.NEW_BATCH_FIRST
    rig.session_open, rig.rotation_fails = False, False
    assert rig.gloves.take_gate("Kim", HEADSET_TAKE) is None
    # Files that changed in the folder and that capture has yet to load: a session opened now would copy
    # what capture does not run with.
    write_pair(folder, "Alex", b"other left", b"other right")
    rig.blocked = TAKE
    await rig.gloves.settle()
    assert rig.gloves.take_gate("Kim", HEADSET_TAKE) == service.FILES_CHANGED
    rig.blocked = None
    await rig.recording("Alex")
    assert rig.gloves.take_gate("Kim", HEADSET_TAKE) is None


async def test_where_calibration_is_required_a_take_with_no_glove_waits_for_a_session_that_can_copy_the_pair(
    make_rig, monkeypatch, tmp_path
):
    # The backend was given another folder than the one the capture server loads from.
    elsewhere = tmp_path / "elsewhere"
    rig = await make_rig(folder=elsewhere)
    write_pair(rig.station.directory, "Alex", b"alex left", b"alex right")
    await _capturing(rig)
    gone = service.FILES_GONE.format(names="Alex_left.mcal and Alex_right.mcal")
    # Not required: the session records both files as absent, and the take goes on, as any take does.
    assert rig.gloves.take_gate("Kim", HEADSET_TAKE) is None
    # Required, which is read as the take is asked for: a session the take opened would be given neither file,
    # and takes with the gloves would follow in it. The take waits, in the words that say what is missing.
    rig.required = True
    await rig.gloves.before_take("Kim", HEADSET_TAKE)
    assert rig.gloves.take_gate("Kim", HEADSET_TAKE) == gone
    # A session that is already open has its copy: nothing more is copied for a take recorded into it.
    rig.gloves.session_assets()
    rig.session_open = True
    assert rig.gloves.take_gate("Kim", HEADSET_TAKE) is None
    rig.session_open = False
    # With the files there, capture loads them as the folder now shows them, and the take goes on.
    write_pair(elsewhere, "Alex", b"alex left", b"alex right")
    await rig.recording("Alex")
    assert rig.gloves.take_gate("Kim", HEADSET_TAKE) is None
    # Until a look has answered for a pair that was just loaded, the take waits for it.
    write_pair(rig.station.directory, "Sam")
    write_pair(elsewhere, "Sam")
    monkeypatch.setattr(service, "_FOLDER_SECONDS", 0.1)
    hung = _hung_folder(monkeypatch)
    try:
        await asyncio.wait_for(rig.take("Sam"), timeout=5.0)
        await rig.running()
        assert rig.files() == SAM
        assert rig.gloves.take_gate("Kim", HEADSET_TAKE) == service.CHECKING_COPY
    finally:
        hung.release.set()
    await rig.recording("Sam")
    assert rig.gloves.take_gate("Kim", HEADSET_TAKE) is None


async def test_at_a_station_with_no_pair_loaded_a_take_with_no_glove_starts_where_calibration_is_required(
    make_rig,
):
    rig = await make_rig()
    rig.required = True
    first = await _capturing(rig, "Sam")
    assert rig.files() == NO_FILES
    missing = pairs.NO_PAIR.format(operator="Sam")
    assert await rig.take("Sam") == missing
    await rig.gloves.before_take("Sam", HEADSET_TAKE)
    assert rig.gloves.take_gate("Sam", HEADSET_TAKE) is None
    # The session it opens says the gloves had no file, which is what capture runs with.
    assert _session_would_copy(rig) == {"left": None, "right": None}
    assert not any(asset.required for asset in rig.gloves.session_assets())
    assert rig.session() == first and rig.rotations == 0


# --- a page that names an operator is shown their pair, and nothing follows from it ------------------------------


async def test_looking_up_another_operator_shows_their_pair_and_leaves_capture_and_the_operator_in_use_alone(
    make_rig,
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    first = await _capturing(rig)
    assert await rig.gloves.look_up("Sam") == "Sam"
    shown = rig.gloves.state("Sam")
    assert (shown["operator"], shown["in_use"], shown["current"]) == ("Sam", "Alex", False)
    assert (shown["found"], shown["problem"], shown["expected"]) == (True, None, _both(SAM))
    # What capture runs with is Alex's, and is said as such; nothing of Alex's standing is put under Sam's name.
    assert shown["loaded"] == _both(ALEX)
    assert (shown["note"], shown["waiting"], shown["hands"]) == (None, None, NO_HANDS)
    # An operator without a pair is shown the reason, under their own name.
    assert await rig.gloves.look_up("Kim") == "Kim"
    missing = rig.gloves.state("Kim")
    assert (missing["found"], missing["problem"]) == (False, pairs.NO_PAIR.format(operator="Kim"))
    assert missing["expected"] == {"left": "Kim_left.mcal", "right": "Kim_right.mcal"}
    # Nothing was restarted, no batch ended, and the operator in use is who it was.
    assert rig.session() == first and rig.monitor.generation == 1 and rig.rotations == 0
    assert rig.monitor.snapshot().running and rig.files() == ALEX
    mine = rig.gloves.state()
    assert (mine["operator"], mine["in_use"], mine["current"], mine["problem"]) == ("Alex", "Alex", True, None)
    assert await rig.take("Alex") is None


async def test_a_name_is_looked_up_in_the_spelling_takes_carry_and_one_never_looked_up_shows_only_its_file_names(
    make_rig,
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex_Kim")
    await _capturing(rig)
    # The name as typed; the pair goes by the spelling takes carry.
    assert await rig.gloves.look_up("  Alex   Kim ") == "Alex_Kim"
    typed = rig.gloves.state("  Alex   Kim ")
    assert (typed["operator"], typed["found"]) == ("Alex_Kim", True)
    assert typed["expected"] == {"left": "Alex_Kim_left.mcal", "right": "Alex_Kim_right.mcal"}
    # Nobody looked for Blake: the names are known, whether the files are there is not.
    unknown = rig.gloves.state("Blake")
    assert (unknown["operator"], unknown["current"], unknown["found"], unknown["problem"]) == (
        "Blake",
        False,
        None,
        None,
    )
    assert unknown["expected"] == {"left": "Blake_left.mcal", "right": "Blake_right.mcal"}


async def test_no_name_at_all_is_refused_and_changes_nothing(make_rig):
    rig = await make_rig()
    await _capturing(rig)
    for nothing in ("", "   ", None, 7, "x" * 200):
        with pytest.raises(GloveRefusal) as refused:
            await rig.gloves.look_up(nothing)
        assert (refused.value.status, refused.value.detail) == (400, service.ENTER_OPERATOR)
    assert rig.gloves.state()["in_use"] == "Alex"


async def test_only_the_operators_looked_up_last_are_kept_for_the_pages_that_show_them(make_rig, monkeypatch):
    monkeypatch.setattr(service, "_SHOWN_OPERATORS", 2)
    rig = await make_rig()
    await _capturing(rig)
    for operator in ("Sam", "Blake", "Sam", "Kim"):
        await rig.gloves.look_up(operator)
    # Blake was looked up longest ago, and is forgotten; a page that shows Blake asks again.
    assert [rig.gloves.state(operator)["found"] for operator in ("Sam", "Blake", "Kim")] == [False, None, False]


async def test_looking_up_the_operator_in_use_again_with_the_same_pair_restarts_nothing(make_rig):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    first = await _capturing(rig)
    assert await rig.gloves.look_up("Alex") == "Alex"
    assert rig.session() == first and rig.monitor.generation == 1 and rig.rotations == 0
    assert rig.monitor.snapshot().running and rig.gloves.state()["problem"] is None


async def test_looking_up_the_operator_in_use_whose_pair_changed_restarts_capture_between_takes(
    make_rig, monkeypatch
):
    rig = await make_rig()
    await _capturing(rig)
    restarts = _restarts(rig, monkeypatch)
    # Alex's files are put in the folder by hand, and the page has the folder looked at afresh.
    write_pair(rig.station.directory, "Alex")
    await rig.gloves.look_up("Alex")
    await rig.running()
    assert rig.files() == ALEX and rig.rotations == 1 and rig.gloves.state()["problem"] is None
    # They are taken away again: capture is not left running with files that are no longer the operator's.
    for name in ALEX:
        (rig.station.directory / name).unlink()
    await rig.gloves.look_up("Alex")
    await rig.running()
    assert rig.files() == NO_FILES and rig.rotations == 2
    assert rig.gloves.state()["problem"] == pairs.NO_PAIR.format(operator="Alex")
    assert [note for note, _, _ in restarts.asked] == [service.RESTARTING_WITH, service.RESTARTING_WITHOUT]


async def test_a_changed_pair_of_the_operator_in_use_waits_for_the_take_and_is_loaded_by_the_settle_duty(make_rig):
    rig = await make_rig()
    first = await _capturing(rig)
    write_pair(rig.station.directory, "Alex")
    rig.blocked = TAKE
    await rig.gloves.look_up("Alex")
    await rig.gloves.settle()
    # The take's capture session is untouched, and the page is told what is waiting and why.
    assert rig.session() == first and rig.monitor.snapshot().running and rig.rotations == 0
    assert rig.files() == NO_FILES
    waiting = service.WAITING.format(operator="Alex", why=TAKE)
    state = rig.gloves.state()
    assert (state["waiting"], state["problem"], state["loaded"], state["found"]) == (waiting, waiting, None, True)
    # The checklist says it without a name, the tool with one: Alex's own pair is not the one loaded yet.
    assert rig.gloves.fact() == GloveFact(pairs.PUBLIC_PROBLEM) and rig.gloves.named_detail() == waiting
    rig.blocked = None
    await rig.gloves.settle()
    await rig.running()
    assert rig.files() == ALEX and rig.rotations == 1
    state = rig.gloves.state()
    assert (state["waiting"], state["problem"]) == (None, None)


async def test_a_changed_pair_that_waited_for_a_take_is_loaded_when_that_operators_next_take_is_asked_for(
    make_rig,
):
    rig = await make_rig()
    first = await _capturing(rig)
    write_pair(rig.station.directory, "Alex")
    rig.blocked = INTERRUPTED
    await rig.gloves.look_up("Alex")
    # The gate names what holds the change back: waiting a moment would not help.
    waiting = service.WAITING.format(operator="Alex", why=INTERRUPTED)
    for _ in range(3):
        assert await rig.take("Alex") == waiting
    assert rig.session() == first and rig.rotations == 0
    rig.blocked = None
    await rig.recording("Alex")
    assert rig.files() == ALEX and rig.rotations == 1 and rig.gloves.state()["waiting"] is None


async def test_a_look_up_answered_after_another_operator_became_the_one_in_use_is_shown_and_not_acted_on(
    make_rig, monkeypatch
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    await _capturing(rig)
    queries = _queries(monkeypatch, held=1)
    looking = asyncio.ensure_future(rig.gloves.look_up("Alex"))
    await poll_until(lambda: queries.asked == 1)
    # While the capture server is asked about Alex, Sam records; Alex's files then go from the folder.
    await rig.recording("Sam")
    session, rotations = rig.session(), rig.rotations
    for name in ALEX:
        (rig.station.directory / name).unlink()
    queries.release.set()
    assert await looking == "Alex"
    # The answer is Alex's page's to show. Capture is Sam's and stays as it is.
    assert rig.gloves.state("Alex")["problem"] == pairs.NO_PAIR.format(operator="Alex")
    state = rig.gloves.state()
    assert (state["in_use"], state["problem"], state["loaded"]) == ("Sam", None, _both(SAM))
    assert rig.session() == session and rig.rotations == rotations and rig.files() == SAM


# --- never under a take -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("blocked", [TAKE, INTERRUPTED])
async def test_while_a_take_forbids_it_a_take_of_another_operator_changes_nothing_and_the_gate_says_that_sentence(
    make_rig, monkeypatch, blocked
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    first = await _capturing(rig)
    queries = _queries(monkeypatch)
    rig.blocked = blocked
    for _ in range(3):
        # Not "in a moment": the cause is named, since waiting does not end it.
        assert await rig.take("Sam") == blocked
        await rig.gloves.settle()
    state = rig.gloves.state()
    assert (state["in_use"], state["loaded"], state["waiting"], state["problem"]) == (
        "Alex",
        _both(ALEX),
        None,
        None,
    )
    assert rig.session() == first and rig.monitor.snapshot().running and rig.rotations == 0
    # The capture server was not even asked: nothing could follow from its answer.
    assert queries.asked == 0
    # The sentence is that take's own; a third operator nobody asked a take for is not told it.
    assert rig.gloves.take_gate("Kim") == service.LOOKING_UP.format(operator="Kim")
    assert await rig.take("Alex") is None
    rig.blocked = None
    await rig.recording("Sam")
    assert rig.files() == SAM and rig.rotations == 1


async def test_a_take_that_began_while_another_operators_pair_was_looked_up_holds_that_operators_change(
    make_rig, monkeypatch
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    first = await _capturing(rig)
    queries = _queries(monkeypatch, held=1)
    asking = asyncio.ensure_future(rig.take("Sam"))
    await poll_until(lambda: queries.asked == 1)
    rig.blocked = TAKE
    queries.release.set()
    assert await asking == TAKE
    assert rig.gloves.state()["in_use"] == "Alex" and rig.session() == first and rig.rotations == 0


async def test_a_take_and_a_look_up_whose_operator_was_replaced_while_they_waited_their_turn_change_nothing(
    make_rig, monkeypatch
):
    rig = await make_rig()
    first = await _capturing(rig)
    # A pair is made for Alex while a take is recorded: loading it waits, so Alex's next take has that to do.
    write_pair(rig.station.directory, "Alex")
    rig.blocked = TAKE
    await rig.gloves.look_up("Alex")
    rig.blocked = None
    queries = _queries(monkeypatch)
    # While another change has its turn, three more wait theirs: Sam's take, which has its answer, then a
    # page's look for Alex, which has its answer too, then a take of Alex. Alex is still the operator in use.
    async with rig.gloves._lock:
        sam = asyncio.ensure_future(rig.take("Sam"))
        await poll_until(lambda: rig.gloves.state("Sam")["found"] is False)
        again = asyncio.ensure_future(rig.gloves.look_up("Alex"))
        await poll_until(lambda: queries.answered == 2)
        await asyncio.sleep(0.05)
        alex = asyncio.ensure_future(rig.take("Alex"))
        await asyncio.sleep(0.05)
        assert rig.gloves.state()["in_use"] == "Alex" and not (sam.done() or again.done() or alex.done())
    assert await sam is None
    # By their turn Sam is the operator in use. The look's answer about Alex is not put in Sam's place, and
    # the take is held for a moment: nothing was looked up for a change back.
    assert await again == "Alex"
    assert await alex == service.LOOKING_UP.format(operator="Alex")
    state = rig.gloves.state()
    assert (state["in_use"], state["problem"], state["waiting"]) == (
        "Sam",
        pairs.NO_PAIR.format(operator="Sam"),
        None,
    )
    # Sam has no files and none were loaded, so nothing was restarted for any of it.
    assert rig.session() == first and rig.rotations == 0
    # Alex's next take looks the pair up and has it loaded.
    await rig.recording("Alex")
    assert rig.files() == ALEX and rig.rotations == 1


# --- "could not find out" is never "has no pair" -----------------------------------------------------------------


@pytest.mark.parametrize("kind", CANNOT_SAY)
async def test_a_capture_server_that_cannot_say_keeps_the_loaded_pair_admits_the_take_and_is_asked_again(
    make_rig, monkeypatch, kind
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    first = await _capturing(rig)
    with _catalog_that_cannot_say(monkeypatch, kind) as unsure:
        await rig.gloves.look_up("Alex")
        kept = service.KEPT.format(reason=unsure.reason)
        state = rig.gloves.state()
        # No problem: the files loaded are still the last ones the capture server said Alex has.
        assert (state["problem"], state["note"], state["found"], state["loaded"]) == (
            None,
            kept,
            True,
            _both(ALEX),
        )
        assert rig.gloves.fact() == GloveFact(None, service.PUBLIC_LOADED)
        assert await rig.take("Alex") is None
        # Not yet: it was asked a moment ago.
        await rig.gloves.settle()
        assert unsure.asked == 1
        # Asked again after a while, whichever way it could not say; the answer is still none.
        rig.ahead += service._ASK_AGAIN_SECONDS + 1
        await rig.gloves.settle()
        assert unsure.asked == 2 and rig.gloves.state()["note"] == kept
        await rig.gloves.settle()
        assert unsure.asked == 2
        assert await rig.take("Alex") is None
    # Capture was never restarted and the batch never ended over an answer that was not given.
    assert rig.session() == first and rig.monitor.generation == 1 and rig.rotations == 0
    assert rig.monitor.snapshot().running and rig.files() == ALEX
    # Once the capture server can say, the note goes.
    rig.ahead += service._ASK_AGAIN_SECONDS + 1
    await rig.gloves.settle()
    state = rig.gloves.state()
    assert (state["problem"], state["note"], state["found"]) == (None, None, True)
    assert rig.session() == first and rig.rotations == 0


@pytest.mark.parametrize("kind", CANNOT_SAY)
async def test_a_take_of_another_operator_while_the_capture_server_cannot_say_is_refused_and_changes_nothing(
    make_rig, monkeypatch, kind
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    first = await _capturing(rig)
    with _catalog_that_cannot_say(monkeypatch, kind) as unsure:
        held = await rig.take("Sam")
        assert held == service.TAKE_UNSURE.format(operator="Sam", reason=unsure.reason)
        # Sam's page is shown that nothing is known, not that Sam has no pair.
        shown = rig.gloves.state("Sam")
        assert (shown["found"], shown["current"]) == (None, False)
        assert shown["problem"] in (pairs.NO_ANSWER, pairs.CATALOG_UNAVAILABLE.format(reason=unsure.reason))
        state = rig.gloves.state()
        assert (state["in_use"], state["loaded"], state["problem"], state["note"]) == (
            "Alex",
            _both(ALEX),
            None,
            None,
        )
        # Alex, whose files are loaded, goes on recording.
        assert await rig.take("Alex") is None
    assert rig.session() == first and rig.monitor.generation == 1 and rig.rotations == 0
    assert rig.monitor.snapshot().running and rig.files() == ALEX
    # Once the capture server can say, Sam's take goes through with Sam's files.
    await rig.recording("Sam")
    assert rig.files() == SAM


@not_the_superuser
async def test_a_folder_that_cannot_be_read_for_a_while_keeps_the_loaded_pair_and_never_fails_a_take_or_the_duty(
    make_rig,
):
    rig = await make_rig()
    folder = rig.station.directory
    write_pair(folder, "Alex")
    first = await _capturing(rig)
    await rig.gloves.settle()
    folder.chmod(0o000)
    try:
        await rig.gloves.look_up("Alex")
        held = await rig.take("Alex")
        await rig.gloves.settle()
        state = rig.gloves.state()
    finally:
        folder.chmod(0o755)
    reason = "the calibration directory cannot be read (permission denied)"
    assert held is None
    # The pair stays loaded; what is said is that takes cannot keep a copy of files nobody can read.
    assert (state["problem"], state["note"], state["loaded"]) == (
        service.COPY_UNREADABLE,
        service.KEPT.format(reason=reason),
        _both(ALEX),
    )
    assert rig.session() == first and rig.rotations == 0 and rig.files() == ALEX
    # Readable again: asked again, and nothing is left of it.
    rig.ahead += service._ASK_AGAIN_SECONDS + 1
    await rig.gloves.settle()
    state = rig.gloves.state()
    assert (state["problem"], state["note"]) == (None, None)
    assert rig.session() == first and rig.rotations == 0


async def test_a_capture_server_that_is_not_there_is_asked_again_and_the_pair_loaded_once_it_answers(
    tmp_path, monkeypatch, unused_tcp_port
):
    rig = Rig(None, url=f"ws://127.0.0.1:{unused_tcp_port}", folder=tmp_path / "managed-mcal")
    write_pair(tmp_path / "managed-mcal", "Alex")
    await rig.gloves.start_capture("Alex")
    state = rig.gloves.state()
    # Nothing is loaded, so there is nothing to keep: the reason is the problem, and it names nobody.
    assert (state["problem"], state["note"], state["loaded"], state["found"]) == (
        pairs.NO_ANSWER,
        None,
        None,
        None,
    )
    assert rig.gloves.fact() == GloveFact(pairs.NO_ANSWER)
    # Not yet: it was asked a moment ago.
    await rig.gloves.settle()
    assert rig.gloves.state()["problem"] == pairs.NO_ANSWER
    station = await start_station(tmp_path, monkeypatch, unused_tcp_port)
    try:
        rig.ahead = service._ASK_AGAIN_SECONDS + 1
        await rig.gloves.settle()
        await rig.running()
        assert rig.files() == ALEX
        state = rig.gloves.state()
        assert (state["problem"], state["found"], state["loaded"]) == (None, True, _both(ALEX))
    finally:
        await rig.close()
        await stop_station(station)


async def test_a_capture_server_that_cannot_list_its_folder_at_the_start_says_why_and_is_asked_again(make_rig):
    rig = await make_rig()
    folder = rig.station.directory
    folder.parent.mkdir(parents=True, exist_ok=True)
    # A file where the folder should be: the capture server's own scan says what is wrong.
    folder.write_bytes(b"not a folder")
    await _capturing(rig)
    said = pairs.CATALOG_UNAVAILABLE.format(reason="the calibration directory is not a directory")
    state = rig.gloves.state()
    assert (state["problem"], state["note"], state["loaded"], state["found"]) == (said, None, None, None)
    assert rig.gloves.fact() == GloveFact(said) and rig.files() == NO_FILES
    # The folder is put right: asked again after a while, and the pair is loaded.
    folder.unlink()
    write_pair(folder, "Alex")
    await rig.gloves.settle()
    assert rig.gloves.state()["problem"] == said
    rig.ahead = service._ASK_AGAIN_SECONDS + 1
    await rig.gloves.settle()
    await rig.running()
    assert rig.files() == ALEX and rig.gloves.state()["problem"] is None


async def test_a_capture_server_that_answers_too_late_counts_as_no_answer(make_rig, monkeypatch):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    with _catalog_that_cannot_say(monkeypatch, SILENT):
        await rig.gloves.start_capture("Alex")
    assert rig.gloves.state()["problem"] == pairs.NO_ANSWER
    await rig.running()
    assert rig.files() == NO_FILES


async def test_a_capture_server_whose_answer_has_no_entry_for_the_gloves_counts_as_no_answer(
    make_rig, monkeypatch
):
    rig = await make_rig()

    async def nothing(self):
        return ()

    monkeypatch.setattr(CaptureClient, "query_devices", nothing)
    await rig.gloves.start_capture("Alex")
    assert rig.gloves.state()["problem"] == pairs.NO_ANSWER


async def test_an_answer_about_the_operator_in_use_that_arrives_after_another_took_their_place_is_dropped(
    make_rig, monkeypatch
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    await _capturing(rig)
    with _catalog_that_cannot_say(monkeypatch, SILENT):
        await rig.gloves.look_up("Alex")
    # The settle duty asks again about Alex; before the answer comes, Sam records.
    queries = _queries(monkeypatch, held=1)
    rig.ahead = service._ASK_AGAIN_SECONDS + 1
    settling = asyncio.ensure_future(rig.gloves.settle())
    await poll_until(lambda: queries.asked == 1)
    await rig.recording("Sam")
    session, rotations = rig.session(), rig.rotations
    for name in ALEX:
        (rig.station.directory / name).unlink()
    queries.release.set()
    await settling
    state = rig.gloves.state()
    assert (state["in_use"], state["problem"], state["note"], state["loaded"]) == ("Sam", None, None, _both(SAM))
    assert rig.session() == session and rig.rotations == rotations


# --- where calibration is required the gate itself holds the take ------------------------------------------------


async def test_files_the_capture_server_refuses_at_the_start_are_dropped_and_no_take_asks_for_them_again(
    make_rig, monkeypatch
):
    rig = await make_rig()
    listed = p.DeviceEntry(p.PluginType.MANUS, p.ManusCalibrationCatalogStatus.READY, ALEX)

    async def stale_listing(self):
        """A listing taken before the files went away: the start itself is what refuses them."""
        return (listed,)

    monkeypatch.setattr(CaptureClient, "query_devices", stale_listing)
    first = await _capturing(rig)
    assert rig.files() == NO_FILES
    refused = service.BEGIN_REFUSED.format(operator="Alex")
    state = rig.gloves.state()
    assert (state["loaded"], state["problem"]) == (None, refused)
    assert rig.gloves.fact() == GloveFact(pairs.PUBLIC_PROBLEM) and rig.gloves.named_detail() == refused
    # Refused once. Alex's takes go on without the files and do not have capture restarted for them again.
    for _ in range(3):
        assert await rig.take("Alex") is None and _could_record(rig, "Alex")
    assert rig.session() == first and rig.monitor.generation == 1 and rig.rotations == 0
    # Where calibration is required, the refusal holds the take, and still restarts nothing.
    rig.required = True
    await rig.gloves.settle()
    for _ in range(3):
        assert await rig.take("Alex") == refused
    assert rig.session() == first and rig.rotations == 0 and rig.gloves.problem() == refused
    # Only a look taken since may choose the files again; this one lists them still, and they are refused again.
    await rig.gloves.look_up("Alex")
    await rig.running()
    assert rig.session() != first and rig.files() == NO_FILES and rig.rotations == 1
    assert rig.gloves.problem() == refused


def _refuses_to_build(begin):
    """An acquisition source that cannot be built, as a capture stack with a missing device cannot."""
    raise RuntimeError("no such device")


async def test_a_start_refused_for_another_reason_than_the_files_is_reported_as_it_is(make_rig):
    rig = await make_rig(source_factory=_refuses_to_build)
    await rig.gloves.start_capture("Alex")
    await poll_until(lambda: rig.monitor.snapshot().connecting is False)
    # No file was chosen, so there is nothing for the glove service to take back: the refusal stands.
    assert "could not construct an acquisition source" in rig.monitor.snapshot().error_message
    assert rig.gloves.state()["problem"] == pairs.NO_PAIR.format(operator="Alex")


async def test_a_glove_that_refuses_its_file_is_reported_for_that_hand_and_holds_a_take_only_where_required(
    make_rig,
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    await _capturing(rig)
    _report(rig, left=p.StatusReason.NONE, right=p.StatusReason.CALIBRATION_FAILED)
    refusal = pairs.HAND_REFUSED.format(side="right", name="Alex_right.mcal")
    state = rig.gloves.state()
    assert state["hands"] == {"left": None, "right": refusal}
    assert state["problem"] == refusal
    # The checklist names neither the hand's file nor the operator; the tool does.
    assert rig.gloves.fact() == GloveFact(pairs.PUBLIC_PROBLEM) and rig.gloves.named_detail() == refusal
    assert await rig.take("Alex") is None
    rig.required = True
    await rig.gloves.settle()
    assert await rig.take("Alex") == refusal
    # Another operator's page is not shown Alex's gloves.
    assert rig.gloves.state("Sam")["hands"] == NO_HANDS
    # Once the glove takes the file (the right glove was put on, say), the refusal is gone.
    _report(rig, left=p.StatusReason.NONE, right=p.StatusReason.NONE)
    assert rig.gloves.state()["hands"] == NO_HANDS
    assert rig.gloves.fact() == GloveFact(None, service.PUBLIC_LOADED)
    assert await rig.take("Alex") is None


async def test_a_glove_cannot_refuse_a_file_it_was_never_given(make_rig):
    rig = await make_rig()
    await _capturing(rig)
    _report(rig, left=p.StatusReason.CALIBRATION_FAILED, right=p.StatusReason.CALIBRATION_FAILED)
    state = rig.gloves.state()
    assert state["hands"] == NO_HANDS
    assert state["problem"] == pairs.NO_PAIR.format(operator="Alex")


async def test_a_loaded_pair_the_backends_own_folder_does_not_hold_is_said_and_holds_a_take_where_required(
    make_rig, tmp_path
):
    # The backend was given another folder than the one the capture server loads from.
    elsewhere = tmp_path / "elsewhere"
    rig = await make_rig(folder=elsewhere)
    write_pair(rig.station.directory, "Alex", b"alex left", b"alex right")
    first = await _capturing(rig)
    assert rig.files() == ALEX
    # Capture runs with the pair; a take could keep no copy of files this backend cannot find.
    gone = service.FILES_GONE.format(names="Alex_left.mcal and Alex_right.mcal")
    assert rig.gloves.problem() == gone
    assert rig.gloves.fact() == GloveFact(pairs.PUBLIC_PROBLEM) and rig.gloves.named_detail() == gone
    # Not required: the session records both files as absent, and the take goes on.
    assert await rig.take("Alex") is None
    assert _session_would_copy(rig) == {"left": None, "right": None}
    rig.required = True
    assert await rig.take("Alex") == gone
    # One file alone is no copy either, and is said by name.
    elsewhere.mkdir()
    (elsewhere / "Alex_right.mcal").write_bytes(b"alex right")
    one_gone = service.FILES_GONE.format(names="Alex_left.mcal")
    assert await rig.take("Alex") == one_gone
    await rig.running()
    assert await rig.take("Alex") == one_gone
    assert _session_would_copy(rig) == {"left": None, "right": None}
    # With both there the take goes on, and its session copies them.
    (elsewhere / "Alex_left.mcal").write_bytes(b"alex left")
    await rig.recording("Alex")
    assert rig.session() != first and rig.gloves.problem() is None
    assert _session_would_copy(rig) == {"left": b"alex left", "right": b"alex right"}


async def test_a_backend_that_was_not_given_the_folder_still_loads_the_pair_and_says_it_cannot_copy_it(make_rig):
    rig = await make_rig(folder=None)
    write_pair(rig.station.directory, "Alex")
    await _capturing(rig)
    await rig.gloves.settle()
    assert rig.files() == ALEX
    state = rig.gloves.state()
    assert state["can_save"] is False and state["problem"] == service.NO_FOLDER_TO_COPY
    assert not any(asset.required or asset.path.is_file() for asset in rig.gloves.session_assets())
    assert await rig.take("Alex") is None
    rig.required = True
    await rig.gloves.settle()
    assert await rig.take("Alex") == service.NO_FOLDER_TO_COPY
    assert not any(asset.required for asset in rig.gloves.session_assets())


# --- a look under way, and a folder that hangs, hold no take -----------------------------------------------------


async def test_the_gate_admits_the_operator_in_use_while_their_pair_is_looked_up_and_the_capture_server_is_silent(
    make_rig, monkeypatch
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    first = await _capturing(rig)
    # One question went unanswered, so the settle duty has one to ask again.
    with _catalog_that_cannot_say(monkeypatch, SILENT):
        await rig.gloves.look_up("Alex")
    queries = _queries(monkeypatch, held=EVERY)
    rig.ahead = service._ASK_AGAIN_SECONDS + 1
    looking = asyncio.gather(rig.gloves.look_up("Alex"), rig.gloves.settle())
    await poll_until(lambda: queries.asked == 2)
    # A page's look and the duty's are both waiting for the capture server. Nothing is changing: Alex records.
    for _ in range(5):
        assert await rig.take("Alex") is None and _could_record(rig, "Alex")
        await asyncio.sleep(0.01)
    assert not looking.done()
    queries.release.set()
    await looking
    assert rig.gloves.state()["note"] is None
    assert rig.session() == first and rig.rotations == 0


async def test_a_folder_that_hangs_is_given_a_bounded_time_and_holds_neither_a_take_nor_a_calibrations_hand_back(
    make_rig, monkeypatch
):
    rig = await make_rig()
    folder = rig.station.directory
    write_pair(folder, "Alex")
    first = await _capturing(rig)
    await rig.gloves.settle()
    monkeypatch.setattr(service, "_FOLDER_SECONDS", 0.1)
    hung = _hung_folder(monkeypatch)
    try:
        # The look comes back with the capture server's answer alone.
        await asyncio.wait_for(rig.gloves.look_up("Alex"), timeout=5.0)
        state = rig.gloves.state()
        assert (state["found"], state["problem"], state["loaded"]) == (True, None, _both(ALEX))
        # Nothing more is sent after the look that is still out: later looks do not wait for the folder at all.
        await asyncio.wait_for(rig.gloves.look_up("Alex"), timeout=5.0)
        (folder / "Alex_left.mcal").unlink()
        await rig.gloves.settle()
        assert hung.looks == ["Alex"]
        # The take is not held, as no copy is required here, and nothing is called a problem; a session
        # opened meanwhile is given neither file.
        assert await rig.take("Alex") is None and rig.gloves.problem() is None
        assert _session_would_copy(rig) == {"left": None, "right": None}
        assert rig.session() == first and rig.rotations == 0
        write_pair(folder, "Alex")
        # A calibration ends meanwhile: capture comes back, with the operator's pair.
        await rig.gloves.start_calibration("Alex")
        await _cancelled_and_back(rig)
        assert rig.files() == ALEX and hung.looks == ["Alex"]
    finally:
        hung.release.set()
    # Once the look that hung has returned, the folder is asked again: a file that went from it is noticed,
    # and capture does not go on with the pair.
    (folder / "Alex_left.mcal").unlink()
    one_side = pairs.ONE_SIDE.format(have="right", operator="Alex", missing="Alex_left.mcal")
    await _settled_until(rig, lambda: rig.gloves.problem() == one_side)
    await rig.running()
    assert rig.files() == NO_FILES


async def test_a_required_take_waits_for_the_folder_to_be_looked_at_for_the_pair_just_loaded_and_is_told_no_path(
    make_rig, monkeypatch
):
    rig = await make_rig()
    folder = rig.station.directory
    write_pair(folder, "Alex")
    rig.required = True
    await _capturing(rig)
    said = []
    # The folder was looked at for the pair before capture was started with it, so nothing holds the take.
    assert rig.gloves.take_gate("Alex") is None
    # The take itself has the folder looked at again, and finds a file gone: capture is restarted, and the
    # take refused by what is missing, where the recorder's own refusal of a required file would name the
    # folder.
    (folder / "Alex_left.mcal").unlink()
    said.append(await rig.take("Alex"))
    assert said[-1] == service.FILES_GONE.format(names="Alex_left.mcal")
    # Put back and looked for again, the pair is loaded and the take goes on.
    write_pair(folder, "Alex")
    await rig.running()
    await rig.gloves.look_up("Alex")
    await rig.recording("Alex")
    assert rig.files() == ALEX
    # Another pair is loaded while the folder hangs: the take waits for the look, in words of its own.
    write_pair(folder, "Sam")
    monkeypatch.setattr(service, "_FOLDER_SECONDS", 0.1)
    hung = _hung_folder(monkeypatch)
    try:
        said.append(await asyncio.wait_for(rig.take("Sam"), timeout=5.0))
        await rig.running()
        assert rig.files() == SAM
        said.append(await rig.take("Sam"))
        assert said[-2:] == [service.CHECKING_COPY] * 2
    finally:
        hung.release.set()
    await rig.recording("Sam")
    assert not any("/" in sentence or str(folder) in sentence for sentence in said)


async def test_a_pair_dropped_while_the_folder_was_being_looked_at_is_not_blamed_for_what_was_found(
    make_rig, monkeypatch
):
    rig = await make_rig()
    folder = rig.station.directory
    write_pair(folder, "Alex")
    await _capturing(rig)
    (folder / "Alex_left.mcal").unlink()
    entered, release = threading.Event(), threading.Event()
    real = service._stamp

    def slow(path: Path) -> tuple[int, int] | None:
        entered.set()
        release.wait(30)
        return real(path)

    with monkeypatch.context() as patched:
        patched.setattr(service, "_stamp", slow)
        settling = asyncio.ensure_future(rig.gloves.settle())
        try:
            await poll_until(entered.is_set)
            # The capture server refuses the files at a start while the folder look is still in its thread.
            assert rig.monitor.on_begin_refused("calibration file is not an available file") is True
        finally:
            release.set()
        await settling
    state = rig.gloves.state()
    assert state["loaded"] is None and state["problem"] == service.BEGIN_REFUSED.format(operator="Alex")


async def test_a_start_refused_for_anything_but_the_files_keeps_the_pair_and_blames_no_file(make_rig):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex", b"left", b"right")
    await rig.gloves.start_capture("Alex")
    loaded = rig.gloves.state()["loaded"]
    assert loaded is not None
    # Reasons the capture server gives with the same code for faults that have nothing to do with the files.
    for reason in (
        "session_id was already used by a completed session",
        "could not construct an acquisition source: no such device",
    ):
        assert rig.monitor.on_begin_refused(reason) is False
    state = rig.gloves.state()
    assert state["loaded"] == loaded and state["problem"] is None


def test_every_refusal_of_selected_files_the_capture_server_composes_is_known_as_one():
    listed = p.ManusCalibrationCatalogStatus
    cases = [
        (mcal_catalog.Catalog(listed.DISABLED, (), None), ["a.mcal"]),
        (mcal_catalog.Catalog(listed.UNAVAILABLE, (), "the directory cannot be read"), ["a.mcal"]),
        (mcal_catalog.Catalog(listed.READY, ("b.mcal",), None), ["a.mcal"]),
    ]
    for catalog, names in cases:
        refusal = mcal_catalog.selection_refusal(catalog, names)
        assert refusal is not None and service._refuses_the_files(refusal), refusal


async def test_files_that_cannot_be_examined_are_said_in_words_and_never_handed_to_the_recorder(
    make_rig, monkeypatch
):
    rig = await make_rig()
    folder = rig.station.directory
    write_pair(folder, "Alex")
    rig.required = True
    await _capturing(rig)
    assert await rig.take("Alex") is None

    def denied(path: Path) -> tuple[int, int] | None:
        raise PermissionError(13, "Permission denied")

    with monkeypatch.context() as patched:
        patched.setattr(service, "_stamp", denied)
        # Neither the take nor the duty fails over it. Where a copy is required the take is held in words
        # that name no folder, where the recorder would have refused it with the folder's path.
        assert await rig.take("Alex") == service.COPY_UNREADABLE
        await rig.gloves.settle()
        assert rig.gloves.problem() == service.COPY_UNREADABLE and "/" not in service.COPY_UNREADABLE
        # A session opened all the same is told of no file it could stumble over.
        assert all(
            asset.path.parent == Path(os.devnull) and not asset.required for asset in rig.gloves.session_assets()
        )
        rig.required = False
        await rig.gloves.settle()
        assert await rig.take("Alex") is None
    # Readable again: the copy is there to keep.
    await rig.gloves.settle()
    assert rig.gloves.problem() is None
    assert [asset.path.name for asset in rig.gloves.session_assets()] == list(ALEX)


async def test_an_answer_the_capture_server_cannot_give_replaces_an_earlier_no_pair_where_nothing_is_loaded(
    make_rig, monkeypatch
):
    rig = await make_rig()
    await _capturing(rig)
    assert rig.gloves.state()["problem"] == pairs.NO_PAIR.format(operator="Alex")
    # The pair is made meanwhile, and the capture server then cannot list its folder.
    write_pair(rig.station.directory, "Alex")
    monkeypatch.setattr(p, "MAX_MCAL_FILES", 1)
    await rig.gloves.look_up("Alex")
    state = rig.gloves.state()
    reason = "the calibration directory has more than 1 selectable files"
    # "There is no pair, make one" would no longer be true: what is said is that the capture server cannot say.
    assert (state["problem"], state["note"], state["loaded"], state["found"]) == (
        pairs.CATALOG_UNAVAILABLE.format(reason=reason),
        None,
        None,
        None,
    )
    assert rig.gloves.fact() == GloveFact(pairs.CATALOG_UNAVAILABLE.format(reason=reason))
    monkeypatch.undo()
    rig.ahead += service._ASK_AGAIN_SECONDS + 1
    await rig.gloves.settle()
    await rig.running()
    assert rig.files() == ALEX and rig.gloves.state()["problem"] is None


# --- what the checklist and the capture status say names nobody --------------------------------------------------


def _glove_item(gloves: GloveFact | None, required: bool, tmp_path: Path):
    items = checklist(
        CaptureFacts(),
        None,
        calibration_dir=tmp_path,
        output_root=tmp_path,
        free_bytes=lambda path: 10**12,
        require_calibration=required,
        gloves=gloves,
    )
    return next((item for item in items if item.id == "glove_calibration"), None)


async def test_the_checklist_passes_a_loaded_pair_and_fails_a_missing_one_only_where_calibration_is_required(
    make_rig, tmp_path
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    await _capturing(rig)
    standing = _glove_item(rig.gloves.fact(), True, tmp_path)
    assert (standing.status, standing.label, standing.detail) == (PASS, "Glove calibration", service.PUBLIC_LOADED)
    await rig.recording("Sam")
    held = _glove_item(rig.gloves.fact(), True, tmp_path)
    assert (held.status, held.detail, held.group) == (FAIL, pairs.PUBLIC_PROBLEM, "system")
    advised = _glove_item(rig.gloves.fact(), False, tmp_path)
    assert (advised.status, advised.detail) == (WARN, pairs.PUBLIC_PROBLEM)


async def test_the_checklist_fact_never_names_an_operator_or_a_file_and_the_named_detail_does(make_rig):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    await _capturing(rig, None)
    # Nobody is in use: the sentence is the same for everyone, and is said as it is.
    assert rig.gloves.fact() == GloveFact(pairs.NO_OPERATOR) and rig.gloves.named_detail() == pairs.NO_OPERATOR
    await rig.recording("Alex")
    assert rig.gloves.fact() == GloveFact(None, service.PUBLIC_LOADED)
    assert rig.gloves.named_detail() == "for Alex: Alex_left.mcal and Alex_right.mcal"
    await rig.recording("Sam")
    assert rig.gloves.fact() == GloveFact(pairs.PUBLIC_PROBLEM)
    assert rig.gloves.named_detail() == pairs.NO_PAIR.format(operator="Sam")
    # Whatever stood in the way in this file's other tests, the public sentences are these few.
    for public in (
        service.PUBLIC_LOADED,
        pairs.PUBLIC_PROBLEM,
        pairs.NO_OPERATOR,
        pairs.NO_ANSWER,
        pairs.CATALOG_OFF,
    ):
        assert not any(name in public for name in ("Alex", "Sam", ".mcal", "/"))


# --- capture away on the service's account is a pause, not a fault -----------------------------------------------


async def test_capture_away_for_another_pair_or_a_calibration_counts_as_a_pause_until_a_moment_after_it_is_back(
    make_rig,
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    await _capturing(rig)
    await rig.gloves.settle()
    assert rig.gloves.pausing_capture() is False
    # A restart for another operator's pair.
    assert await rig.take("Sam") is None
    assert rig.gloves.pausing_capture() is True
    await rig.running()
    await rig.gloves.settle()
    # Just back: the devices and the checklist take a moment to follow.
    assert rig.gloves.pausing_capture() is True
    rig.ahead += service._BACK_GRACE_SECONDS + 1
    assert rig.gloves.pausing_capture() is False
    # A guided calibration.
    await rig.gloves.start_calibration("Sam")
    await rig.phase("awaiting_step")
    assert rig.gloves.pausing_capture() is True and rig.gloves.capture_note() == service.CALIBRATING
    assert rig.gloves.state()["capture"] == service.CALIBRATING
    await rig.gloves.cancel_calibration(rig.calibration()["id"])
    await rig.back()
    assert rig.gloves.pausing_capture() is True
    rig.ahead += service._BACK_GRACE_SECONDS + 1
    assert rig.gloves.pausing_capture() is False


# --- capture that is slow to stop or start, or does not come up --------------------------------------------------


async def test_a_session_that_ends_by_itself_after_a_restart_for_another_pair_comes_back_by_itself_and_is_no_pause(
    make_rig, monkeypatch
):
    monkeypatch.setattr(capture_status, "_RETRY_FIRST_S", 0.05)
    monkeypatch.setattr(capture_status, "_RETRY_MAX_S", 0.2)
    source = _FailsToComeUp()
    rig = await make_rig(source_factory=source)
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    await _capturing(rig)
    source.failing = True
    # The restart is asked, and each start is then accepted and fails as it comes up.
    assert await rig.take("Sam") is None
    said = f"{service.RESTARTING_WITH}; {DID_NOT_COME_UP}; trying again"
    await poll_until(lambda: source.started >= 4 and rig.monitor.snapshot().error_message == said, timeout_s=15.0)
    state = rig.gloves.state()
    # The pages are told what is being done and why it has not worked yet, in words that name nobody.
    assert (state["capture"], state["capture_running"]) == (said, False) and "Sam" not in said
    assert rig.gloves.capture_note() == service.RESTARTING_WITH and not _could_record(rig, "Sam")
    # Capture that fails to come back is down, not paused.
    assert rig.monitor.retrying == DID_NOT_COME_UP and rig.gloves.pausing_capture() is False
    # Nobody has to ask: once the capture stack comes up, the session runs with Sam's files.
    source.failing = False
    await rig.running()
    assert rig.files() == SAM and rig.gloves.state()["capture"] is None and rig.monitor.retrying is None
    assert _could_record(rig, "Sam") and rig.rotations == 1


async def test_a_capture_start_that_takes_a_while_never_lets_a_take_through_on_another_operators_session(make_rig):
    rig = await make_rig(config=ServerConfig(connect_delay=0.4))
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    await _capturing(rig)
    # The service returns once the restart is asked; it does not wait for capture to run.
    assert await rig.take("Sam") is None
    assert not rig.monitor.snapshot().running
    accepted_before_it_ran = False
    async with asyncio.timeout(10):
        while not rig.monitor.snapshot().running:
            # Either the backend says it is restarting, which holds the take, or the session accepted is Sam's.
            assert rig.gloves.capture_note() == service.RESTARTING_WITH or rig.files() == SAM
            accepted_before_it_ran = accepted_before_it_ran or rig.gloves.capture_note() is None
            await asyncio.sleep(0.01)
    # The session was accepted well before it ran, and through all of that no take could start.
    assert accepted_before_it_ran
    assert _could_record(rig, "Sam") and rig.files() == SAM


async def test_a_capture_stop_that_takes_a_while_holds_the_take_with_what_is_being_done_until_the_stop_is_over(
    make_rig, monkeypatch
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    first = await _capturing(rig)
    real = CaptureClient.stop

    async def slow(self) -> None:
        await asyncio.sleep(0.3)
        await real(self)

    with monkeypatch.context() as patched:
        patched.setattr(CaptureClient, "stop", slow)
        asking = asyncio.ensure_future(rig.take("Sam"))
        await poll_until(lambda: rig.gloves.capture_note() == service.RESTARTING_WITH)
        seen = 0
        while not asking.done():
            if rig.session() == first:
                # Alex's session is still the one running: Sam's take is held, and told what is being done.
                assert rig.gloves.state()["in_use"] == "Sam" and rig.files() == ALEX
                assert rig.gloves.take_gate("Sam") == service.RESTARTING_WITH
                assert rig.gloves.capture_note() == service.RESTARTING_WITH
                seen += 1
            assert _records_only_with(rig, "Sam", SAM)
            await asyncio.sleep(0.01)
        assert seen > 5
        # The old session is over and the next was asked for: from here capture not running holds the take.
        assert await asking is None and rig.session() != first
    async with asyncio.timeout(10):
        while not rig.monitor.snapshot().running:
            assert rig.gloves.capture_note() == service.RESTARTING_WITH or rig.files() == SAM
            assert _records_only_with(rig, "Sam", SAM)
            await asyncio.sleep(0.01)
    assert _could_record(rig, "Sam") and rig.files() == SAM and rig.rotations == 1


# --- names -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("operator", "files"),
    [
        ("José", ("Jos.e9-_left.mcal", "Jos.e9-_right.mcal")),
        ("李雷", ("0-.674e-.96f7-_left.mcal", "0-.674e-.96f7-_right.mcal")),
    ],
)
async def test_an_operator_whose_name_has_other_letters_has_a_pair_looked_up_loaded_and_shown_like_any_other(
    make_rig, operator, files
):
    rig = await make_rig()
    write_pair(rig.station.directory, operator)
    assert sorted(path.name for path in rig.station.directory.iterdir()) == sorted(files)
    await _capturing(rig, None)
    assert await rig.gloves.look_up(operator) == operator
    shown = rig.gloves.state(operator)
    assert (shown["operator"], shown["found"], shown["problem"], shown["expected"]) == (
        operator,
        True,
        None,
        _both(files),
    )
    await rig.recording(operator)
    assert rig.files() == files
    state = rig.gloves.state()
    assert (state["in_use"], state["loaded"], state["problem"]) == (operator, _both(files), None)
    assert rig.gloves.named_detail() == f"for {operator}: {files[0]} and {files[1]}"
    assert [asset.path for asset in rig.gloves.session_assets()] == [
        rig.station.directory / name for name in files
    ]


async def test_a_name_too_long_to_name_files_is_refused_in_words_without_asking_the_capture_server(
    make_rig, monkeypatch
):
    rig = await make_rig()
    first = await _capturing(rig, None)
    queries = _queries(monkeypatch)
    # Forty letters the file names write out by their number: more than a file name holds.
    operator = "é" * 40
    too_long = pairs.TOO_LONG.format(operator=operator)
    assert await rig.gloves.look_up(operator) == operator
    shown = rig.gloves.state(operator)
    assert (shown["problem"], shown["expected"], shown["found"]) == (too_long, None, False)
    # Not required: the operator records, without a calibration.
    assert await rig.take(operator) is None
    state = rig.gloves.state()
    assert (state["in_use"], state["problem"], state["expected"]) == (operator, too_long, None)
    assert rig.gloves.fact() == GloveFact(pairs.PUBLIC_PROBLEM) and rig.gloves.named_detail() == too_long
    # Required: the gate says what to do about it.
    rig.required = True
    await rig.gloves.settle()
    assert await rig.take(operator) == too_long
    assert queries.asked == 0 and rig.session() == first and rig.rotations == 0


# --- a station without gloves ------------------------------------------------------------------------------------


async def test_a_station_without_gloves_asks_the_capture_server_nothing_and_holds_a_take_only_during_a_calibration(
    make_rig, monkeypatch, tmp_path
):
    rig = await make_rig(plugins=())
    first = await _capturing(rig)
    asked = []

    async def never(self):
        asked.append("a device query")
        raise AssertionError("a station without gloves asked the capture server about glove files")

    monkeypatch.setattr(CaptureClient, "query_devices", never)
    rig.required = True
    assert await rig.gloves.look_up("  Sam ") == "Sam"
    assert await rig.take("Sam") is None
    await rig.gloves.settle()
    assert rig.session() == first and rig.rotations == 0
    assert rig.gloves.uses_gloves is False
    assert rig.gloves.fact() is None and rig.gloves.named_detail() is None
    assert _glove_item(None, True, tmp_path) is None
    assert rig.gloves.take_gate("Anyone") is None and rig.gloves.session_assets() == ()
    assert rig.gloves.archive_names() == ()
    assert rig.gloves.pausing_capture() is False
    state = rig.gloves.state("Sam")
    assert (state["uses_gloves"], state["required"], state["operator"], state["in_use"]) == (
        False,
        False,
        "Sam",
        None,
    )
    assert (state["problem"], state["found"], state["loaded"]) == (None, None, None)
    # The calibration tool is still there: while it has capture, a take is held in the gloves' own words,
    # from the very turn the calibration is started in.
    await rig.gloves.start_calibration("Sam")
    assert rig.gloves.take_gate("Sam") == service.CALIBRATING
    assert await rig.take("Sam") == service.CALIBRATING
    await _cancelled_and_back(rig)
    assert await rig.take("Sam") is None
    assert asked == []


# --- during a guided calibration ---------------------------------------------------------------------------------


async def test_a_take_asked_for_while_the_gloves_are_calibrated_is_held_and_makes_nobody_the_operator_in_use(
    make_rig, monkeypatch
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    await _capturing(rig)
    queries = _queries(monkeypatch, held=1)
    # Sam's take is still having the pair looked up when the calibration starts.
    asking = asyncio.ensure_future(rig.take("Sam"))
    await poll_until(lambda: queries.asked == 1)
    await rig.gloves.start_calibration("Kim")
    queries.release.set()
    assert await asking == service.CALIBRATING
    # And one asked for once it runs is not looked up at all.
    asked = queries.asked
    assert await rig.take("Sam") == service.CALIBRATING and queries.asked == asked
    assert await rig.take("Alex") == service.CALIBRATING
    assert rig.gloves.state()["in_use"] == "Alex"
    await _cancelled_and_back(rig)
    assert rig.files() == ALEX and await rig.take("Alex") is None


async def test_a_pair_found_changed_while_the_gloves_are_calibrated_is_loaded_when_capture_comes_back(make_rig):
    rig = await make_rig()
    await _capturing(rig)
    await rig.gloves.start_calibration("Sam")
    await rig.phase("awaiting_step")
    # Alex's files are put in the folder by hand meanwhile, and Alex's page has the folder looked at.
    write_pair(rig.station.directory, "Alex")
    await rig.gloves.look_up("Alex")
    state = rig.gloves.state()
    # Found, and not loaded yet: capture is the calibration's, and is not restarted under it.
    assert (state["found"], state["problem"], state["loaded"]) == (True, None, None)
    assert rig.monitor.released == service.CALIBRATING and rig.gloves.named_detail() is None
    await rig.gloves.cancel_calibration(rig.calibration()["id"])
    await rig.back()
    assert rig.files() == ALEX and rig.gloves.state()["loaded"] == _both(ALEX)


# --- the copy each session keeps --------------------------------------------------------------------------------


async def test_a_session_copies_the_loaded_pair_under_fixed_names_and_requires_it_where_calibration_is_required(
    make_rig,
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    await _capturing(rig)
    optional = rig.gloves.session_assets()
    assert [(asset.name, asset.path, asset.required) for asset in optional] == [
        ("glove_calibration_left.mcal", rig.station.directory / "Alex_left.mcal", False),
        ("glove_calibration_right.mcal", rig.station.directory / "Alex_right.mcal", False),
    ]
    rig.required = True
    await rig.gloves.settle()
    assert rig.gloves.state()["required"] is True
    assert [asset.required for asset in rig.gloves.session_assets()] == [True, True]


async def test_with_no_pair_loaded_a_session_declares_the_same_two_names_as_absent_and_never_requires_them(
    make_rig,
):
    rig = await make_rig()
    rig.required = True
    await _capturing(rig)
    await rig.gloves.settle()
    assets = rig.gloves.session_assets()
    assert [asset.name for asset in assets] == ["glove_calibration_left.mcal", "glove_calibration_right.mcal"]
    assert not any(asset.required or asset.path.is_file() for asset in assets)


# --- shutdown ----------------------------------------------------------------------------------------------------


async def test_shutdown_leaves_capture_alone_and_the_duty_and_a_take_then_do_nothing(make_rig, monkeypatch):
    rig = await make_rig()
    first = await _capturing(rig)
    # A change of pair waits for a take, and would be carried out by the next duty pass or take.
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    rig.blocked = TAKE
    await rig.gloves.look_up("Alex")
    rig.blocked = None
    await rig.gloves.aclose()
    queries = _queries(monkeypatch)
    await rig.gloves.settle()
    await rig.gloves.before_take("Alex")
    await rig.gloves.before_take("Sam")
    assert rig.session() == first and rig.monitor.snapshot().running and rig.rotations == 0
    assert queries.asked == 0 and rig.gloves.state()["in_use"] == "Alex"


async def test_shutdown_ends_a_take_whose_pair_was_still_being_looked_up_without_touching_capture(
    make_rig, monkeypatch
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    first = await _capturing(rig)
    queries = _queries(monkeypatch, held=1)
    asking = asyncio.ensure_future(rig.gloves.before_take("Sam"))
    await poll_until(lambda: queries.asked == 1)
    await rig.gloves.aclose()
    queries.release.set()
    # The take's question is answered after shutdown began: it ends without an error, and nothing follows.
    await asking
    assert rig.gloves.state()["in_use"] == "Alex"
    assert rig.session() == first and rig.monitor.snapshot().running and rig.files() == ALEX and rig.rotations == 0


@pytest.mark.parametrize("asked_by", ["a page", "the settle duty"])
async def test_a_look_still_out_at_shutdown_that_finds_the_pair_changed_restarts_nothing(
    make_rig, monkeypatch, asked_by
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    first = await _capturing(rig)
    if asked_by == "the settle duty":
        # One question went unanswered, so the duty has one to ask again.
        with _catalog_that_cannot_say(monkeypatch, SILENT):
            await rig.gloves.look_up("Alex")
        rig.ahead = service._ASK_AGAIN_SECONDS + 1
    queries = _queries(monkeypatch, held=1)
    look = rig.gloves.settle() if asked_by == "the settle duty" else rig.gloves.look_up("Alex")
    looking = asyncio.ensure_future(look)
    await poll_until(lambda: queries.asked == 1)
    # Alex's files go from the folder, which the answer will say; before it comes the backend shuts down.
    for name in ALEX:
        (rig.station.directory / name).unlink()
    await rig.gloves.aclose()
    queries.release.set()
    await looking
    assert queries.answered == 1
    # Capture is the application's to stop next: it is not restarted, and no batch is ended.
    assert rig.session() == first and rig.monitor.snapshot().running and rig.files() == ALEX and rig.rotations == 0


# --- one change of pair at a time --------------------------------------------------------------------------------


async def test_while_capture_restarts_or_has_only_just_come_back_for_one_operator_anothers_take_changes_nothing(
    make_rig, monkeypatch
):
    monkeypatch.setattr(service, "_SETTLED_SECONDS", 0.6)
    rig = await make_rig(config=ServerConfig(connect_delay=0.3))
    for operator in ("Alex", "Sam", "Blake"):
        write_pair(rig.station.directory, operator)
    await _capturing(rig)
    starts = _held_starts(monkeypatch)
    queries = _queries(monkeypatch)
    restarts = _restarts(rig, monkeypatch)
    # Sam's take has capture restarted for Sam's pair, and the capture server has not accepted the start yet.
    assert await rig.take("Sam") is None
    asked = queries.asked
    for _ in range(3):
        # Blake is told what every page is told. Nothing is looked up for Blake: nothing could follow from it.
        assert await rig.take("Blake") == service.RESTARTING_WITH
    assert rig.gloves.state()["in_use"] == "Sam" and queries.asked == asked and len(restarts.asked) == 1
    # Accepted, and still coming up: capture is no more Blake's to take than a moment ago.
    starts.release.set()
    await poll_until(lambda: rig.gloves.capture_note() is None)
    assert not rig.monitor.snapshot().running
    assert await rig.take("Blake") == service.ONLY_JUST_BACK
    await rig.running()
    # It runs. The operator it came back for records at once; anyone else waits a few seconds more.
    assert await rig.take("Sam") is None and _could_record(rig, "Sam") and rig.files() == SAM
    assert await rig.take("Blake") == service.ONLY_JUST_BACK
    assert rig.gloves.state()["in_use"] == "Sam" and queries.asked == asked
    assert len(restarts.asked) == 1 and rig.rotations == 1
    assert not any(name in service.ONLY_JUST_BACK for name in ("Sam", "Blake", ".mcal"))
    # After that Blake's take is any other operator's: capture restarts for Blake's pair.
    await asyncio.sleep(0.6)
    assert await rig.take("Blake") is None
    await rig.recording("Blake")
    assert rig.files() == BLAKE and len(restarts.asked) == 2 and rig.rotations == 2


async def test_two_takes_of_one_operator_asked_at_once_have_capture_restarted_once(make_rig, monkeypatch):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    await _capturing(rig)
    queries = _queries(monkeypatch)
    restarts = _restarts(rig, monkeypatch)
    # Record is pressed twice under Sam's name before the first press is answered: by a pedal and a key, say.
    assert await asyncio.gather(rig.take("Sam"), rig.take("Sam")) == [None, None]
    # One look and one restart serve both.
    assert queries.asked == 1 and [note for note, _, _ in restarts.asked] == [service.RESTARTING_WITH]
    await rig.recording("Sam")
    assert rig.files() == SAM and rig.rotations == 1 and len(restarts.asked) == 1


async def test_a_session_that_ended_by_itself_does_not_keep_another_operators_take_waiting_for_it_to_settle(
    make_rig, monkeypatch
):
    monkeypatch.setattr(service, "_SETTLED_SECONDS", 3600.0)
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    await _capturing(rig)
    await rig.recording("Sam")
    assert await rig.take("Alex") == service.ONLY_JUST_BACK
    # The backend is told to ask for nothing again, and the capture server goes away: the session is over.
    rig.monitor.wind_down()
    await make_rig.stop(rig.station)
    await poll_until(lambda: rig.monitor.snapshot().terminal)
    # Capture is not coming back for Sam any more, so that is not what Alex is told: the take gets as far as
    # asking the capture server, which is not there to say.
    held = await rig.take("Alex")
    assert held == service.TAKE_UNSURE.format(operator="Alex", reason=pairs.DID_NOT_ANSWER)
    assert rig.gloves.state()["in_use"] == "Sam"


async def test_where_calibration_is_required_an_operator_without_a_pair_is_refused_and_nothing_is_restarted(
    make_rig, monkeypatch
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    first = await _capturing(rig)
    rig.required = True
    restarts = _restarts(rig, monkeypatch)
    # A session is open with Alex's files.
    rig.gloves.session_assets()
    rig.session_open = True
    assert await rig.take("Alex") is None
    missing = pairs.NO_PAIR.format(operator="Sam")
    for _ in range(3):
        # Sam cannot record here whatever is loaded, so nothing is loaded or unloaded for Sam.
        assert await rig.take("Sam") == missing and rig.gloves.take_gate("Sam") == missing
    state = rig.gloves.state()
    assert (state["in_use"], state["loaded"], state["problem"]) == ("Alex", _both(ALEX), None)
    assert rig.session() == first and rig.monitor.generation == 1 and rig.files() == ALEX
    assert restarts.asked == [] and rig.rotations == 0
    # Sam's own page is shown why, under Sam's name.
    assert rig.gloves.state("Sam")["problem"] == missing
    # Alex, whose capture and batch were left alone, records at the very next press.
    assert await rig.take("Alex") is None and _could_record(rig, "Alex")
    # Where it is not required, Sam's take has capture restarted without files, as at any station, and the
    # batch ended, which closes the session that copied Alex's.
    rig.required = False
    assert await rig.take("Sam") == service.NEW_BATCH_FIRST
    rig.session_open = False
    await rig.recording("Sam")
    assert rig.files() == NO_FILES and rig.rotations == 1


@pytest.mark.parametrize(
    ("start", "stop", "settled", "press", "rounds"),
    [(0.12, 0.1, 0.3, 0.03, 4), (1.2, 1.0, None, 0.3, 1)],
    ids=["a tenth of the seconds", "seconds as a station has them"],
)
async def test_three_operators_pressing_record_until_admitted_each_record_within_a_bounded_number_of_presses(
    make_rig, monkeypatch, start, stop, settled, press, rounds
):
    settled = SETTLED_SECONDS if settled is None else settled
    monkeypatch.setattr(service, "_SETTLED_SECONDS", settled)
    rig = await make_rig(config=ServerConfig(connect_delay=start))
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Blake")
    wanted = {"Alex": ALEX, "Blake": BLAKE, "Sam": NO_FILES}
    await _capturing(rig)
    _slow_stops(monkeypatch, stop)
    take = press
    # One operator's turn at capture: the restart, then the wait before anyone else may have it restarted or
    # the operator's own take, whichever is longer. The last of three waits for what is left of the turn before,
    # for two turns, and for capture to restart for their own pair.
    turn = stop + start + max(settled, press + take) + press
    bound = math.ceil((settled + 2 * turn + stop + start) / press) + 2
    presses: dict[str, list[int]] = {operator: [] for operator in wanted}
    wrong: list[str] = []

    async def records_once(operator: str, after: float) -> None:
        """Press Record under one name until the take starts, then record a short take."""
        await asyncio.sleep(after)
        pressed = 1
        while await rig.take(operator) is not None or not _could_record(rig, operator):
            assert pressed < 3 * bound, f"{operator} is still refused after {pressed} presses"
            pressed += 1
            await asyncio.sleep(press)
        presses[operator].append(pressed)
        # The take is being recorded: capture must be the operator's own, and must not change under it.
        session = rig.session()
        if rig.files() != wanted[operator]:
            wrong.append(f"{operator} was admitted with {rig.files()} loaded")
        rig.blocked = TAKE
        await asyncio.sleep(take)
        if rig.session() != session or not rig.monitor.snapshot().running:
            wrong.append(f"capture changed under the take of {operator}")
        rig.blocked = None

    names = list(wanted)
    began = time.monotonic()
    for turn_of in range(rounds):
        # All three want to record at once, each from a page of their own; who presses first changes.
        order = names[turn_of % 3 :] + names[: turn_of % 3]
        async with asyncio.timeout(3 * bound * press + 20):
            await asyncio.gather(*(records_once(operator, at * press / 3) for at, operator in enumerate(order)))
    assert wrong == []
    assert all(len(counts) == rounds for counts in presses.values())
    worst = max(max(counts) for counts in presses.values())
    assert worst <= bound, (presses, bound, time.monotonic() - began)


# --- the hold on a change of pair lapses -------------------------------------------------------------------------


async def test_a_pair_capture_cannot_start_with_holds_other_operators_for_thirty_seconds_and_then_gives_way(
    make_rig, monkeypatch
):
    monkeypatch.setattr(capture_status, "_RETRY_FIRST_S", 0.05)
    monkeypatch.setattr(capture_status, "_RETRY_MAX_S", 0.2)
    source = _FailsWith("Blake")
    rig = await make_rig(source_factory=source)
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Blake")
    await _capturing(rig)
    restarts = _restarts(rig, monkeypatch)
    # Blake's take has capture restarted with Blake's files, and with those no session comes up.
    assert await rig.take("Blake") is None
    began = source.started
    await poll_until(lambda: source.started >= began + 3, timeout_s=15.0)
    assert not rig.monitor.snapshot().running
    # While the change is being retried, nobody else changes the pair.
    for operator in ("Alex", "Sam"):
        assert await rig.take(operator) in (service.RESTARTING_WITH, service.ONLY_JUST_BACK)
    assert rig.gloves.state()["in_use"] == "Blake" and len(restarts.asked) == 1
    # Not for ever: half a minute after the change was asked for with no session that runs, Alex's take makes
    # a change of its own, and capture comes back with Alex's files.
    rig.ahead = 30.0
    await rig.recording("Alex")
    state = rig.gloves.state()
    assert (state["in_use"], state["loaded"], rig.files()) == ("Alex", _both(ALEX), ALEX)
    assert [note for note, _, _ in restarts.asked] == [service.RESTARTING_WITH] * 2
    assert service._HOLD_SECONDS == 30.0
    # Blake's files do not come back by themselves: not when the capture server is asked again, not by the duty.
    rig.ahead += service._ASK_AGAIN_SECONDS + 1
    for _ in range(3):
        await rig.gloves.settle()
    await rig.gloves.look_up("Blake")
    assert rig.files() == ALEX and rig.monitor.snapshot().running and len(restarts.asked) == 2
    # Blake's page shows the pair as found and another operator in use; nothing of capture is Blake's.
    blakes = rig.gloves.state("Blake")
    assert (blakes["current"], blakes["in_use"], blakes["found"], blakes["problem"]) == (False, "Alex", True, None)


async def test_a_session_that_is_accepted_and_never_comes_to_run_holds_other_operators_for_thirty_seconds_only(
    make_rig, monkeypatch
):
    monkeypatch.setattr(service, "_SETTLED_SECONDS", 3600.0)
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    await _capturing(rig)
    # From here a session is accepted and then sits in its start: a headset that does not join.
    server = rig.station.server
    server.config = dataclasses.replace(server.config, connect_delay=3600.0)
    assert await rig.take("Sam") is None
    await poll_until(lambda: rig.gloves.capture_note() is None and rig.session() is not None)
    assert not rig.monitor.snapshot().running
    held = await rig.take("Alex")
    assert held is not None and rig.gloves.state()["in_use"] == "Sam"
    assert held == service.ONLY_JUST_BACK
    # Thirty seconds on it still has not come to run, and Alex's take is held by it no longer.
    rig.ahead = 30.0
    server.config = dataclasses.replace(server.config, connect_delay=0.0)
    assert await rig.take("Alex") is None
    assert rig.gloves.state()["in_use"] == "Alex"
    await rig.running()
    assert rig.files() == ALEX


async def test_capture_lost_long_after_a_change_holds_other_operators_for_thirty_seconds_from_when_it_went(
    make_rig, monkeypatch
):
    monkeypatch.setattr(capture_status, "_RETRY_FIRST_S", 0.05)
    monkeypatch.setattr(capture_status, "_RETRY_MAX_S", 0.2)
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    await _capturing(rig)
    await rig.recording("Sam")
    # The duty sees capture settled with Sam's files. An hour later the capture server goes away, and capture
    # is asked for again and again.
    await rig.gloves.settle()
    rig.ahead = 3600.0
    await make_rig.stop(rig.station)
    await poll_until(lambda: rig.gloves.capture_note() == capture_status.LOST_NOTE)
    # The half minute counts from when capture was seen to be away, not from the change of an hour ago.
    assert await rig.take("Alex") == capture_status.LOST_NOTE
    rig.ahead += 29.0
    assert await rig.take("Alex") == capture_status.LOST_NOTE
    # After it the take is held by that no longer: it gets as far as asking the capture server, which is not
    # there to say, so what is loaded stays.
    rig.ahead += 2.0
    held = await rig.take("Alex")
    assert held == service.TAKE_UNSURE.format(operator="Alex", reason=pairs.DID_NOT_ANSWER)
    assert rig.gloves.state()["in_use"] == "Sam"


# --- the operator refused first is served first ------------------------------------------------------------------


async def _two_wait_while_capture_restarts_for_sam(rig: Rig, monkeypatch) -> SimpleNamespace:
    """Alex is the operator in use. Sam's take has capture restarted for Sam's pair, and while it restarts
    Blake presses Record, and then Alex does. Returns the watch on the restarts once capture runs for Sam."""
    for operator in ("Alex", "Sam", "Blake"):
        write_pair(rig.station.directory, operator)
    await _capturing(rig)
    restarts = _restarts(rig, monkeypatch)
    with monkeypatch.context() as patched:
        starts = _held_starts(patched)
        assert await rig.take("Sam") is None
        assert await rig.take("Blake") == service.RESTARTING_WITH
        assert await rig.take("Alex") == service.RESTARTING_WITH
        starts.release.set()
        await rig.running()
    return restarts


async def test_the_operator_refused_first_while_capture_restarted_is_served_first_once_it_has_settled(
    make_rig, monkeypatch
):
    rig = await make_rig()
    restarts = await _two_wait_while_capture_restarts_for_sam(rig, monkeypatch)
    # Capture has settled. Alex happens to press first, but Blake was refused first: Alex's take changes nothing.
    held = await rig.take("Alex")
    assert held is not None and rig.gloves.state()["in_use"] == "Sam" and len(restarts.asked) == 1
    assert held == service.TURN_KEPT == rig.gloves.take_gate("Alex")
    assert not any(word in service.TURN_KEPT for word in ("Alex", "Blake", "Sam", ".mcal", "another operator"))
    # Sam, for whom capture runs, is held by nobody's turn.
    assert await rig.take("Sam") is None and _could_record(rig, "Sam")
    # Blake's next press is the one that changes the pair.
    assert await rig.take("Blake") is None
    assert rig.gloves.state()["in_use"] == "Blake" and len(restarts.asked) == 2
    await rig.recording("Blake")
    assert rig.files() == BLAKE


async def test_with_three_operators_the_turn_passes_to_whoever_is_refused_next_once_the_first_was_served(
    make_rig, monkeypatch
):
    rig = await make_rig()
    restarts = await _two_wait_while_capture_restarts_for_sam(rig, monkeypatch)
    with monkeypatch.context() as patched:
        starts = _held_starts(patched)
        # Blake, refused first, is served. Alex was refused meanwhile too, and was not remembered: of the two
        # who press while capture restarts for Blake, Sam is refused first, and so Sam is next.
        assert await rig.take("Blake") is None
        assert await rig.take("Sam") == service.RESTARTING_WITH
        assert await rig.take("Alex") == service.RESTARTING_WITH
        starts.release.set()
        await rig.running()
    held = await rig.take("Alex")
    assert held is not None and rig.gloves.state()["in_use"] == "Blake"
    assert held == service.TURN_KEPT
    assert await rig.take("Sam") is None
    assert rig.gloves.state()["in_use"] == "Sam" and len(restarts.asked) == 3
    await rig.recording("Sam")
    # Nobody waits any more: the next to press, whoever it is, is served.
    await rig.recording("Alex")
    assert rig.files() == ALEX


async def test_a_waiting_operator_who_does_not_press_again_keeps_the_turn_for_a_few_seconds_only(
    make_rig, monkeypatch
):
    rig = await make_rig()
    restarts = await _two_wait_while_capture_restarts_for_sam(rig, monkeypatch)
    # Blake, who was refused first, has walked away. Alex is held from the moment capture is seen to be free
    # for a change, and for no longer than the turn lasts.
    held = await rig.take("Alex")
    assert held is not None and rig.gloves.state()["in_use"] == "Sam"
    rig.ahead = service._TURN_SECONDS - 1.0
    assert await rig.take("Alex") == service.TURN_KEPT
    rig.ahead = service._TURN_SECONDS
    assert await rig.take("Alex") is None
    assert rig.gloves.state()["in_use"] == "Alex" and len(restarts.asked) == 2
    await rig.recording("Alex")
    # Blake, back at last, is an operator like any other.
    await rig.recording("Blake")
    assert rig.files() == BLAKE


async def test_a_waiting_operator_who_presses_during_a_take_of_the_operator_in_use_has_the_turn_when_it_ends(
    make_rig, monkeypatch
):
    rig = await make_rig()
    restarts = await _two_wait_while_capture_restarts_for_sam(rig, monkeypatch)
    # The duty sees capture free for a change, and Sam begins a long take before Blake has pressed again.
    await rig.gloves.settle()
    rig.blocked = TAKE
    rig.ahead = 10 * service._TURN_SECONDS
    await rig.gloves.settle()
    # Blake's press during the take is refused for the take, as is Alex's.
    assert await rig.take("Blake") == TAKE and await rig.take("Alex") == TAKE
    # The take is over. However long it lasted, the turn is still Blake's, who pressed during it.
    rig.blocked = None
    held = await rig.take("Alex")
    assert held == service.TURN_KEPT and rig.gloves.state()["in_use"] == "Sam" and len(restarts.asked) == 1
    # Nobody presses for a while. The duty has seen capture free for a change, so the turn runs out by itself.
    await rig.gloves.settle()
    rig.ahead += service._TURN_SECONDS
    await rig.gloves.settle()
    assert await rig.take("Alex") is None
    assert rig.gloves.state()["in_use"] == "Alex" and len(restarts.asked) == 2


async def test_a_waiting_operator_who_walked_away_does_not_keep_the_turn_through_the_takes_of_the_operator_in_use(
    make_rig, monkeypatch
):
    rig = await make_rig()
    restarts = await _two_wait_while_capture_restarts_for_sam(rig, monkeypatch)
    # Blake, refused first, has walked away. The duty sees capture free for a change.
    await rig.gloves.settle()
    # Sam records take after take with a moment between them, and Alex presses during each and after each.
    for _ in range(3):
        rig.blocked = TAKE
        assert await rig.take("Alex") == TAKE
        await rig.gloves.settle()
        rig.blocked = None
        assert await rig.take("Alex") == service.TURN_KEPT
        rig.ahead += service._TURN_SECONDS / 4
    # Sam's takes do not keep the turn for Blake: it has run out, and Alex is served between two of them.
    rig.ahead += service._TURN_SECONDS / 2
    rig.blocked = TAKE
    await rig.gloves.settle()
    rig.blocked = None
    assert await rig.take("Alex") is None
    assert rig.gloves.state()["in_use"] == "Alex" and len(restarts.asked) == 2


async def test_a_turn_nobody_presses_for_runs_out_by_the_duty_and_the_next_to_press_is_not_held_at_all(
    make_rig, monkeypatch
):
    rig = await make_rig()
    restarts = await _two_wait_while_capture_restarts_for_sam(rig, monkeypatch)
    # Blake, refused first, has walked away, and nobody presses. The duty sees capture free for a change.
    await rig.gloves.settle()
    rig.ahead = service._TURN_SECONDS
    # Alex's first press, whenever it comes after that, is held by nobody's turn.
    assert await rig.take("Alex") is None
    assert rig.gloves.state()["in_use"] == "Alex" and len(restarts.asked) == 2


async def test_an_operator_who_cannot_be_served_gives_the_turn_up_at_the_press_that_finds_it_out(
    make_rig, monkeypatch
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Blake")
    rig.required = True
    await _capturing(rig)
    restarts = _restarts(rig, monkeypatch)
    with monkeypatch.context() as patched:
        starts = _held_starts(patched)
        assert await rig.take("Blake") is None
        # Sam, who has no pair where one is required, is refused first while capture restarts.
        assert await rig.take("Sam") == service.RESTARTING_WITH
        assert await rig.take("Alex") == service.RESTARTING_WITH
        starts.release.set()
        await rig.running()
    # Sam's turn comes, and Sam cannot record here: the turn is free again at once.
    assert await rig.take("Sam") == pairs.NO_PAIR.format(operator="Sam")
    assert await rig.take("Alex") is None
    assert rig.gloves.state()["in_use"] == "Alex" and len(restarts.asked) == 2


# --- an answer that is not there holds a take only where files are loaded ----------------------------------------


@pytest.mark.parametrize("kind", CANNOT_SAY)
async def test_with_no_files_loaded_a_capture_server_that_cannot_say_holds_nobodys_take_and_is_asked_again(
    make_rig, monkeypatch, kind
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    with _catalog_that_cannot_say(monkeypatch, kind) as unsure:
        # The station names nobody: no file is loaded, so there is nobody's calibration to protect.
        first = await _capturing(rig, None)
        cannot_say = (pairs.NO_ANSWER, pairs.CATALOG_UNAVAILABLE.format(reason=unsure.reason))
        for operator in ("Alex", "Blake", "Alex"):
            assert await rig.take(operator) is None
            state = rig.gloves.state()
            assert (state["in_use"], state["found"], state["loaded"], state["note"]) == (
                operator,
                None,
                None,
                None,
            )
            # The page is told what is not known, not that the operator has no pair.
            assert state["problem"] in cannot_say
        assert rig.session() == first and rig.monitor.generation == 1 and rig.rotations == 0
        # Where calibration is required the gate holds the take all the same, with that sentence.
        rig.required = True
        assert await rig.take("Alex") in cannot_say
        rig.required = False
        # The capture server is asked again after a while, about the operator in use.
        asked = unsure.asked
        await rig.gloves.settle()
        assert unsure.asked == asked
        rig.ahead += service._ASK_AGAIN_SECONDS + 1
        await rig.gloves.settle()
        assert unsure.asked == asked + 1 and rig.session() == first
    # Once it can say, Alex's pair is found and loaded, between takes.
    rig.ahead += service._ASK_AGAIN_SECONDS + 1
    await rig.gloves.settle()
    await rig.running()
    assert rig.files() == ALEX and rig.rotations == 1 and rig.gloves.state()["problem"] is None


async def test_a_take_waits_only_a_moment_for_a_slow_answer_where_nothing_is_loaded_and_the_answer_is_used_later(
    make_rig, monkeypatch
):
    monkeypatch.setattr(service, "_TAKE_WAIT_SECONDS", 0.1)
    rig = await make_rig()
    write_pair(rig.station.directory, "Sam")
    first = await _capturing(rig, None)
    queries = _queries(monkeypatch, held=1)
    # The capture server is slow to say whether Sam has a pair. Nothing is loaded, so the take does not need
    # the answer: it is admitted without it, after a moment and not after the whole time a look may take.
    assert await asyncio.wait_for(rig.take("Sam"), timeout=2.0) is None
    state = rig.gloves.state()
    assert (state["in_use"], state["problem"], state["found"], state["loaded"]) == (
        "Sam",
        pairs.NO_ANSWER,
        None,
        None,
    )
    assert rig.session() == first and rig.rotations == 0
    # The look goes on, and nobody asks a second time: the duty waits for the answer that is still out.
    assert await rig.take("Sam") is None
    settling = asyncio.ensure_future(rig.gloves.settle())
    await asyncio.sleep(0.1)
    assert not settling.done() and queries.asked == 1
    queries.release.set()
    await settling
    # The answer finds Sam's pair: capture restarts for it between takes, as after any look.
    await rig.running()
    assert rig.files() == SAM and rig.rotations == 1 and queries.asked == 1
    state = rig.gloves.state()
    assert (state["problem"], state["found"], state["loaded"]) == (None, True, _both(SAM))


async def test_with_files_loaded_a_take_whose_look_is_still_out_is_refused_and_the_next_take_finds_the_answer(
    make_rig, monkeypatch
):
    monkeypatch.setattr(service, "_TAKE_WAIT_SECONDS", 0.1)
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    first = await _capturing(rig)
    queries = _queries(monkeypatch, held=1)
    not_yet = service.TAKE_UNSURE.format(operator="Sam", reason=service.NOT_YET)
    # Alex's files are loaded and nobody knows yet whether Sam has others: Sam's take is refused, after a
    # moment, and a second press waits for the same look.
    assert await asyncio.wait_for(rig.take("Sam"), timeout=2.0) == not_yet
    assert await asyncio.wait_for(rig.take("Sam"), timeout=2.0) == not_yet
    assert queries.asked == 1
    state = rig.gloves.state()
    assert (state["in_use"], state["loaded"]) == ("Alex", _both(ALEX))
    assert rig.session() == first and rig.rotations == 0 and await rig.take("Alex") is None
    queries.release.set()
    await poll_until(lambda: queries.answered == 1)
    # The answer came while nobody waited. Sam's next press finds it, and capture restarts for Sam's pair.
    assert await rig.take("Sam") is None
    assert rig.gloves.state()["in_use"] == "Sam" and queries.asked == 1
    await rig.recording("Sam")
    assert rig.files() == SAM and rig.rotations == 1 and queries.asked == 1


async def test_a_take_that_is_given_up_while_its_look_is_out_leaves_the_look_to_answer_the_operators_next_take(
    make_rig, monkeypatch
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    first = await _capturing(rig)
    queries = _queries(monkeypatch, held=1)
    asking = asyncio.ensure_future(rig.take("Sam"))
    await poll_until(lambda: queries.asked == 1)
    # The page that pressed Record goes away before the capture server has answered.
    asking.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asking
    assert rig.gloves.state()["in_use"] == "Alex" and rig.session() == first
    queries.release.set()
    await poll_until(lambda: queries.answered == 1)
    # The look went on by itself. Sam's next press is answered by it, and has capture restarted for Sam.
    assert await rig.take("Sam") is None and queries.asked == 1
    await rig.recording("Sam")
    assert rig.files() == SAM and queries.asked == 1


async def test_an_answer_that_came_long_before_the_operators_next_take_is_not_acted_on_and_the_take_asks_again(
    make_rig, monkeypatch
):
    monkeypatch.setattr(service, "_TAKE_WAIT_SECONDS", 0.1)
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    await _capturing(rig)
    queries = _queries(monkeypatch, held=1)
    assert await rig.take("Sam") == service.TAKE_UNSURE.format(operator="Sam", reason=service.NOT_YET)
    queries.release.set()
    await poll_until(lambda: queries.answered == 1)
    # Sam walks away, and Sam's files go from the folder. Much later Sam presses Record again.
    for name in SAM:
        (rig.station.directory / name).unlink()
    rig.ahead += service._LOOK_SERVES_SECONDS + 1
    assert await rig.take("Sam") is None
    assert queries.asked == 2 and rig.gloves.state()["problem"] == pairs.NO_PAIR.format(operator="Sam")
    await rig.recording("Sam")
    assert rig.files() == NO_FILES


# --- a take is never kept waiting without end, and never fails over the gloves -----------------------------------


async def test_a_batch_that_is_not_ended_in_time_keeps_no_take_waiting_and_the_gate_asks_for_a_new_batch(
    make_rig, monkeypatch
):
    monkeypatch.setattr(service, "_BATCH_SECONDS", 0.2)
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    await _capturing(rig)
    # A session is open with Alex's files, and the recorder does not finish ending the batch.
    rig.gloves.session_assets()
    rig.session_open = True
    rig.rotation_held = asyncio.Event()
    assert await asyncio.wait_for(rig.take("Sam"), timeout=5.0) == service.NEW_BATCH_FIRST
    await rig.running()
    assert rig.files() == SAM and rig.rotations == 0
    # Nobody waits behind it: not the same operator's next press, not a page's look, not another operator.
    assert await asyncio.wait_for(rig.take("Sam"), timeout=5.0) == service.NEW_BATCH_FIRST
    assert await asyncio.wait_for(rig.gloves.look_up("Sam"), timeout=5.0) == "Sam"
    assert await asyncio.wait_for(rig.take("Alex"), timeout=5.0) == service.NEW_BATCH_FIRST
    await rig.running()
    assert rig.files() == ALEX
    # Once the batch is ended, by the recorder or by the operator, the session the take opens copies the pair.
    rig.rotation_held.set()
    rig.session_open = False
    assert await rig.take("Alex") is None


async def test_a_look_that_fails_in_a_way_nobody_planned_for_never_fails_a_take_and_is_taken_as_no_answer(
    make_rig, monkeypatch, caplog
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    first = await _capturing(rig, None)

    async def broken(self):
        raise RuntimeError("a fault nobody planned for")

    with monkeypatch.context() as patched:
        patched.setattr(CaptureClient, "query_devices", broken)
        # Nothing is loaded: the take is admitted, and the operator's page is told nothing is known.
        assert await rig.take("Sam") is None
        state = rig.gloves.state()
        assert (state["in_use"], state["problem"], state["found"]) == ("Sam", pairs.NO_ANSWER, None)
        assert "a fault nobody planned for" in caplog.text and rig.session() == first
    # Asked again once the fault is gone: Sam's pair is loaded.
    rig.ahead += service._ASK_AGAIN_SECONDS + 1
    await rig.gloves.settle()
    await rig.running()
    assert rig.files() == SAM
    with monkeypatch.context() as patched:
        patched.setattr(CaptureClient, "query_devices", broken)
        # Sam's files are loaded: Alex's take is refused in words, and Sam goes on recording.
        failed = service.TAKE_UNSURE.format(operator="Alex", reason=service.LOOK_FAILED)
        assert await rig.take("Alex") == failed and "/" not in failed
        assert rig.gloves.state()["in_use"] == "Sam" and await rig.take("Sam") is None
    await rig.recording("Alex")
    assert rig.files() == ALEX


async def test_a_restart_that_fails_never_fails_the_take_and_holds_it_until_capture_was_restarted_after_all(
    make_rig, monkeypatch, caplog
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    first = await _capturing(rig)
    real, failed = rig.monitor.restart, []

    async def fails_once(note: str) -> None:
        if not failed:
            failed.append(note)
            raise RuntimeError("a fault nobody planned for")
        await real(note)

    monkeypatch.setattr(rig.monitor, "restart", fails_once)
    # Capture still runs with Alex's files, so Sam's take is held: in the words of the restart it is owed.
    assert await rig.take("Sam") == service.RESTARTING_WITH
    assert rig.session() == first and rig.files() == ALEX and rig.rotations == 0
    assert "a fault nobody planned for" in caplog.text and not _could_record(rig, "Sam")
    # The next press asks for the restart again, and only then does Sam record, with Sam's files.
    await rig.recording("Sam")
    assert rig.files() == SAM and failed == [service.RESTARTING_WITH] and rig.rotations == 1


async def test_a_setting_that_cannot_be_read_at_a_take_keeps_what_was_last_read_and_never_fails_the_take(
    make_rig, monkeypatch, caplog
):
    monkeypatch.setattr(service, "_TAKE_WAIT_SECONDS", 0.1)
    rig = await make_rig()
    await _capturing(rig)
    missing = pairs.NO_PAIR.format(operator="Alex")
    rig.required = True
    assert await rig.take("Alex") == missing
    answering, reads = threading.Event(), []

    def slow() -> bool:
        reads.append("begun")
        answering.wait(20.0)
        return False

    def broken() -> bool:
        raise OSError("a settings file that cannot be read")

    try:
        # The settings file is slow to answer: the take is not kept waiting, and calibration stays required,
        # as it was when the setting was last read. A second take waits for the same read, not for another.
        rig.gloves._require = slow
        assert await asyncio.wait_for(rig.take("Alex"), timeout=2.0) == missing
        assert await asyncio.wait_for(rig.take("Alex"), timeout=2.0) == missing
        # Said once in the log, however many takes found it so.
        assert caplog.text.count("could not be read (it did not answer in time)") == 1 and reads == ["begun"]
    finally:
        answering.set()
    await poll_until(lambda: rig.gloves._reading.done())
    # Then it cannot be read at all: the take does not fail, and what was last read still stands.
    rig.gloves._require = broken
    assert await rig.take("Alex") == missing and "a settings file that cannot be read" in caplog.text
    rig.gloves._require = lambda: False
    assert await rig.take("Alex") is None


async def test_calibration_made_required_holds_the_very_next_take_of_an_operator_without_a_pair(make_rig):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    await _capturing(rig)
    await rig.recording("Sam")
    # The setting is changed on the page, and Sam presses Record before any duty of the backend has run.
    rig.required = True
    assert await rig.take("Sam") == pairs.NO_PAIR.format(operator="Sam")
    assert rig.gloves.state()["required"] is True
    # And lifted again: the next take goes on.
    rig.required = False
    assert await rig.take("Sam") is None and rig.gloves.state()["required"] is False


# --- the files as they are in the folder, and as capture loaded them ---------------------------------------------


async def test_files_replaced_in_the_folder_under_a_running_capture_are_loaded_again_between_takes(
    make_rig, monkeypatch
):
    rig = await make_rig()
    folder = rig.station.directory
    write_pair(folder, "Alex", b"first left", b"first right")
    first = await _capturing(rig)
    await rig.gloves.settle()
    assert _session_would_copy(rig) == {"left": b"first left", "right": b"first right"}
    restarts = _restarts(rig, monkeypatch)
    # Someone copies another calibration over the two files, under the same names, while a take is recorded.
    write_pair(folder, "Alex", b"other left", b"other right")
    rig.blocked = TAKE
    await rig.gloves.settle()
    # Never under a take. The pages are told what was found and what it waits for.
    assert rig.session() == first and restarts.asked == [] and rig.rotations == 0
    state = rig.gloves.state()
    waiting = service.WAITING.format(operator="Alex", why=TAKE)
    assert (state["note"], state["waiting"]) == (service.FILES_CHANGED, waiting)
    assert rig.gloves.take_gate("Alex") == waiting
    # The take is over: capture restarts with the same names, and the batch that copied the old files ends.
    rig.blocked = None
    await rig.gloves.settle()
    [(note, said, shown)] = restarts.asked
    assert note == said == shown.error_message == service.FILES_CHANGED
    assert not any(name in service.FILES_CHANGED for name in ("Alex", ".mcal", "/"))
    await rig.recording("Alex")
    assert rig.session() != first and rig.files() == ALEX and rig.rotations == 1
    state = rig.gloves.state()
    assert (state["note"], state["waiting"], state["problem"]) == (None, None, None)
    # A session opened from here on copies what capture runs with.
    assert _session_would_copy(rig) == {"left": b"other left", "right": b"other right"}
    # Nothing follows a second time: the files are as capture loaded them.
    await rig.gloves.settle()
    assert await rig.take("Alex") is None and len(restarts.asked) == 1 and rig.rotations == 1


async def test_a_file_changed_without_changing_its_size_is_noticed_by_the_take_itself_which_is_refused(
    make_rig, monkeypatch
):
    rig = await make_rig()
    folder = rig.station.directory
    write_pair(folder, "Alex", b"first left", b"first right")
    first = await _capturing(rig)
    assert await rig.take("Alex") is None
    restarts = _restarts(rig, monkeypatch)
    # Other bytes of the same length, written a moment later.
    left = folder / "Alex_left.mcal"
    changed = left.stat().st_mtime_ns + 2_000_000_000
    left.write_bytes(b"other left")
    os.utime(left, ns=(changed, changed))
    # No duty has run: the take that is asked for looks, has capture restarted, and is refused meanwhile.
    assert await rig.take("Alex") is None
    assert [note for note, _, _ in restarts.asked] == [service.FILES_CHANGED]
    assert not _could_record(rig, "Alex") or rig.session() != first
    await rig.recording("Alex")
    assert rig.session() != first and rig.rotations == 1
    assert _session_would_copy(rig) == {"left": b"other left", "right": b"first right"}


async def test_a_loaded_file_that_went_from_the_folder_has_capture_restarted_without_the_pair_between_takes(
    make_rig,
):
    rig = await make_rig()
    folder = rig.station.directory
    write_pair(folder, "Alex", b"alex left", b"alex right")
    first = await _capturing(rig)
    await rig.gloves.settle()
    (folder / "Alex_left.mcal").unlink()
    rig.blocked = TAKE
    await rig.gloves.settle()
    # A take is being recorded, so capture still runs with both files. A session that opened now would be
    # given neither file: never the one that is left.
    assert rig.session() == first and rig.files() == ALEX
    assert _session_would_copy(rig) == {"left": None, "right": None}
    assert not any(asset.required for asset in rig.gloves.session_assets())
    rig.blocked = None
    await rig.gloves.settle()
    await rig.running()
    # Capture does not go on with a pair the folder no longer holds, and says what is missing.
    assert rig.session() != first and rig.files() == NO_FILES and rig.rotations == 1
    state = rig.gloves.state()
    one_side = pairs.ONE_SIDE.format(have="right", operator="Alex", missing="Alex_left.mcal")
    assert (state["loaded"], state["problem"], state["note"]) == (None, one_side, None)
    assert _session_would_copy(rig) == {"left": None, "right": None}
    # Put back and looked for again, the pair is loaded as any pair that is found.
    write_pair(folder, "Alex", b"alex left", b"alex right")
    await rig.gloves.look_up("Alex")
    await rig.running()
    assert rig.files() == ALEX and _session_would_copy(rig) == {"left": b"alex left", "right": b"alex right"}


# --- changed files are told by their bytes -----------------------------------------------------------------------


def _later(path: Path, seconds: int = 2) -> None:
    """Give a file a time of last change some seconds after the one it has, as a write a moment later would."""
    changed = path.stat().st_mtime_ns + seconds * 1_000_000_000
    os.utime(path, ns=(changed, changed))


async def test_a_loaded_file_touched_without_a_change_of_its_bytes_costs_no_restart_and_no_batch(
    make_rig, monkeypatch
):
    rig = await make_rig()
    folder = rig.station.directory
    write_pair(folder, "Alex", b"alex left", b"alex right")
    first = await _capturing(rig)
    await rig.gloves.settle()
    restarts = _restarts(rig, monkeypatch)
    # A copy tool, a backup or a hand sets a new time on a file and leaves its bytes alone.
    _later(folder / "Alex_left.mcal")
    assert await rig.take("Alex") is None and _could_record(rig, "Alex")
    for _ in range(3):
        await rig.gloves.settle()
    assert rig.session() == first and restarts.asked == [] and rig.rotations == 0
    assert rig.gloves.state()["note"] is None and rig.gloves.take_gate("Alex") is None
    assert _session_would_copy(rig) == {"left": b"alex left", "right": b"alex right"}


async def test_a_folder_whose_file_times_are_never_twice_the_same_costs_no_restart_and_no_batch(
    make_rig, monkeypatch
):
    rig = await make_rig()
    folder = rig.station.directory
    write_pair(folder, "Alex", b"alex left", b"alex right")
    first = await _capturing(rig)
    restarts = _restarts(rig, monkeypatch)
    real, looks = service._stamp, [0]

    def unsteady(path: Path) -> tuple[int, int] | None:
        """A file's size and a time that differs at every look, as no real folder is known to report."""
        found = real(path)
        looks[0] += 1
        return None if found is None else (found[0], found[1] + looks[0])

    monkeypatch.setattr(service, "_stamp", unsteady)
    for _ in range(5):
        await rig.gloves.settle()
        assert await rig.take("Alex") is None and _could_record(rig, "Alex")
    assert rig.session() == first and restarts.asked == [] and rig.rotations == 0
    assert rig.gloves.state()["note"] is None
    # Other bytes of the same length are told all the same, by the take itself.
    (folder / "Alex_left.mcal").write_bytes(b"ALEX LEFT")
    assert await rig.take("Alex") is None
    assert [note for note, _, _ in restarts.asked] == [service.FILES_CHANGED]
    await rig.recording("Alex")
    assert rig.session() != first and rig.rotations == 1
    assert _session_would_copy(rig) == {"left": b"ALEX LEFT", "right": b"alex right"}


async def test_a_folder_that_reports_file_times_precisely_at_first_and_coarsely_later_costs_no_restart(
    make_rig, monkeypatch
):
    rig = await make_rig()
    folder = rig.station.directory
    write_pair(folder, "Alex", b"alex left", b"alex right")
    for name in ALEX:
        # Times with a fraction of a second, which a coarse look drops.
        os.utime(folder / name, ns=(1_700_000_000_123_456_789, 1_700_000_000_123_456_789))
    first = await _capturing(rig)
    await rig.gloves.settle()
    restarts = _restarts(rig, monkeypatch)
    real = service._stamp

    def coarse(path: Path) -> tuple[int, int] | None:
        """A file's size and its time to the second, as a folder on a network may report it once cached."""
        found = real(path)
        return None if found is None else (found[0], found[1] // 1_000_000_000 * 1_000_000_000)

    monkeypatch.setattr(service, "_stamp", coarse)
    for _ in range(3):
        await rig.gloves.settle()
        assert await rig.take("Alex") is None and _could_record(rig, "Alex")
    assert rig.session() == first and restarts.asked == [] and rig.rotations == 0
    assert rig.gloves.state()["note"] is None


async def test_a_loaded_file_is_read_again_only_when_its_size_or_time_differ_and_never_beyond_a_bound(
    make_rig, monkeypatch
):
    monkeypatch.setattr(service, "_HASHED_BYTES", 8)
    rig = await make_rig()
    folder = rig.station.directory
    write_pair(folder, "Alex", b"left hand, first", b"right hand")
    await _capturing(rig)
    restarts = _restarts(rig, monkeypatch)
    real, read = service._digest, []

    def counted(path: Path) -> bytes:
        read.append(path.name)
        return real(path)

    monkeypatch.setattr(service, "_digest", counted)
    # Files whose size and time are as they were are not read again, by the duty or by a take.
    for _ in range(3):
        await rig.gloves.settle()
        assert await rig.take("Alex") is None
    assert read == []
    # A touched file is read once: the time it has by then is the one remembered.
    left = folder / "Alex_left.mcal"
    _later(left)
    for _ in range(3):
        await rig.gloves.settle()
    assert read == ["Alex_left.mcal"] and restarts.asked == []
    # Only a file's beginning is read, so that a file far too large to be a calibration is not read whole.
    # Bytes changed beyond it, in a file of the same size, are not told; this is the price of the bound.
    left.write_bytes(b"left hand, other")
    _later(left)
    await rig.gloves.settle()
    assert read == ["Alex_left.mcal"] * 2 and restarts.asked == []
    # Another size is always told.
    left.write_bytes(b"left hand, and longer than before")
    await rig.gloves.settle()
    assert [note for note, _, _ in restarts.asked] == [service.FILES_CHANGED]


# --- a take whose look at the folder gets no answer --------------------------------------------------------------


async def test_a_take_whose_look_at_the_folder_gets_no_answer_gives_the_session_neither_file_and_waits_if_required(
    make_rig, monkeypatch
):
    rig = await make_rig()
    folder = rig.station.directory
    write_pair(folder, "Alex", b"first left", b"first right")
    await _capturing(rig)
    assert await rig.take("Alex") is None
    assert _session_would_copy(rig) == {"left": b"first left", "right": b"first right"}
    # Someone replaces the files, and the folder then stops answering.
    write_pair(folder, "Alex", b"other left", b"other right")
    monkeypatch.setattr(service, "_FOLDER_SECONDS", 0.1)
    release, real = threading.Event(), service._stamp

    def hangs(path: Path) -> tuple[int, int] | None:
        release.wait(30)
        return real(path)

    with monkeypatch.context() as patched:
        patched.setattr(service, "_stamp", hangs)
        try:
            # The look before the take runs out of its time. Where no copy is required the take is not held,
            # and capture still runs with the files it loaded.
            assert await asyncio.wait_for(rig.take("Alex"), timeout=5.0) is None
            # What the folder holds by now is not known to be what capture loaded, so a session opened now
            # is given neither file.
            assert _session_would_copy(rig) == {"left": None, "right": None}
            assert not any(asset.required for asset in rig.gloves.session_assets())
            # Where a copy is required the take waits for the folder, in words that name no folder.
            rig.required = True
            assert await asyncio.wait_for(rig.take("Alex"), timeout=5.0) == service.CHECKING_COPY
            # The duty's look, which gets no answer either, changes nothing of that.
            await rig.gloves.settle()
            assert rig.gloves.take_gate("Alex") == service.CHECKING_COPY
            assert _session_would_copy(rig) == {"left": None, "right": None}
        finally:
            release.set()
    # The folder answers again: the files are seen to have changed, capture loads them, and the take goes on
    # with a session that copies what capture runs with.
    await rig.recording("Alex")
    assert rig.rotations == 1 and rig.files() == ALEX
    assert _session_would_copy(rig) == {"left": b"other left", "right": b"other right"}


# --- capture that keeps failing is not a pause -------------------------------------------------------------------


async def test_capture_that_comes_to_run_and_fails_again_and_again_counts_as_coming_back_once_and_no_more(
    make_rig, monkeypatch
):
    monkeypatch.setattr(capture_status, "_RETRY_FIRST_S", 0.05)
    monkeypatch.setattr(capture_status, "_RETRY_MAX_S", 0.2)
    source = _FailsToComeUp(RUNS_THEN_FAILS)
    rig = await make_rig(source_factory=source)
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    await _capturing(rig)
    source.failing = True
    # Capture restarts for Sam's pair, and from here every session runs for a moment and fails.
    assert await rig.take("Sam") is None
    assert rig.gloves.pausing_capture() is True
    await rig.running()
    came_back = rig.monitor.generation
    # Just back, for the first time since the service asked for it: a moment's grace.
    assert rig.gloves.pausing_capture() is True
    seen_running_again = 0
    async with asyncio.timeout(30):
        while seen_running_again < 5 or rig.monitor.generation < came_back + 3:
            again = rig.monitor.generation > came_back
            running = rig.monitor.snapshot().running
            pausing = rig.gloves.pausing_capture()
            if again:
                # However often it is accepted again, running or not, the station is not counted as in use
                # for the gloves: capture that keeps failing is down.
                assert pausing is False, (rig.monitor.generation, running, rig.monitor.retrying)
                seen_running_again += running
            await asyncio.sleep(0.01)
    # The fault lifts: capture runs with Sam's files, as a station at rest, with no pause left over.
    source.failing = False
    await poll_until(lambda: rig.monitor.snapshot().running and _could_record(rig, "Sam"), timeout_s=15.0)
    assert rig.files() == SAM and rig.gloves.pausing_capture() is False


# --- shutdown, again ---------------------------------------------------------------------------------------------


async def test_once_shutdown_has_begun_capture_that_ends_by_itself_is_not_asked_for_again(make_rig, monkeypatch):
    monkeypatch.setattr(capture_status, "_RETRY_FIRST_S", 0.05)
    monkeypatch.setattr(capture_status, "_RETRY_MAX_S", 0.2)
    source = _FailsToComeUp()
    rig = await make_rig(source_factory=source)
    write_pair(rig.station.directory, "Alex")
    write_pair(rig.station.directory, "Sam")
    await _capturing(rig)
    source.failing = True
    assert await rig.take("Sam") is None
    # Every session fails as it comes up and is asked for again, a few times a second.
    await poll_until(lambda: source.started >= 5, timeout_s=15.0)
    await rig.gloves.aclose()
    # A start that was already on its way may still arrive; after that there is none, though the application
    # has yet to close the recorder before it stops the capture monitor.
    await asyncio.sleep(0.3)
    asked = source.started
    await asyncio.sleep(1.0)
    assert source.started == asked


def test_the_folders_thread_answers_work_it_never_began_at_shutdown_and_ends_when_nobody_is_left_to_tell():
    folder = service._FolderThread()
    entered, answering = threading.Event(), threading.Event()

    def hangs() -> str:
        entered.set()
        answering.wait(30.0)
        return "an answer nobody waits for"

    async def shut_down_with_work_out() -> asyncio.Future:
        hung = folder.submit(hangs)
        await asyncio.to_thread(entered.wait, 10.0)
        behind = folder.submit(lambda: "never begun")
        folder.close()
        # What was queued behind the work that hangs is answered at once, as a folder that did not answer,
        # and nothing more is taken; closing a second time changes nothing.
        assert await behind is service._NO_ANSWER and folder.submit(hangs) is None
        folder.close()
        return hung

    hung = asyncio.run(shut_down_with_work_out())
    # A thread that does not hold the process: the loop is gone while the folder is still out.
    assert folder._thread.daemon and folder._thread.is_alive()
    answering.set()
    folder._thread.join(timeout=10.0)
    assert not folder._thread.is_alive() and not hung.done()


_FOLDER_STILL_OUT_AT_EXIT = """
import asyncio, sys, time
from types import SimpleNamespace
from egocap_web import glove_service as service


async def close_with_folder_work_out(seconds):
    monitor = SimpleNamespace(on_begin_refused=None, wind_down=lambda: None)
    gloves = service.GloveService(
        monitor=monitor, plugins=(), capture_server_url="ws://127.0.0.1:9", folder=None, required=lambda: False,
        change_blocked=lambda: None, session_open=lambda: False, rotate_batch=None,
    )
    answer = await gloves._in_folder(0.1, time.sleep, seconds)
    assert answer is service._NO_ANSWER
    await gloves.aclose()


asyncio.run(close_with_folder_work_out(float(sys.argv[1])))
print("closed", flush=True)
"""


def test_folder_work_that_is_still_out_at_shutdown_does_not_keep_the_process_from_exiting():
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "PYTHONDONTWRITEBYTECODE": "1"}
    # A folder that answers after a minute; the backend is closed a moment after asking it, and the process
    # is given a quarter of that to be gone.
    child = subprocess.run(
        [sys.executable, "-c", _FOLDER_STILL_OUT_AT_EXIT, "60"],
        env=environment,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert (child.returncode, child.stdout.strip()) == (0, "closed"), child.stderr


# --- a pair under the other spelling is read like any other ------------------------------------------------------

#: The spelling that is read and never written: the name as it stands, then the hand with a capital letter.
ALEX_OTHER = ("AlexLeft.mcal", "AlexRight.mcal")
SAM_OTHER = ("SamLeft.mcal", "SamRight.mcal")


def _write_other(folder: Path, names: tuple[str, str], left: bytes = b"left hand", right: bytes = b"right hand"):
    """Put two calibration files in the folder under the other spelling, as a person copying them in would."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / names[0]).write_bytes(left)
    (folder / names[1]).write_bytes(right)


async def test_capture_starts_with_a_pair_under_the_other_spelling_and_every_view_names_the_files_in_use(make_rig):
    rig = await make_rig()
    _write_other(rig.station.directory, ALEX_OTHER)
    await _capturing(rig)
    # The capture server echoes the names the session was started with.
    assert rig.files() == ALEX_OTHER
    state = rig.gloves.state()
    assert (state["operator"], state["in_use"], state["current"]) == ("Alex", "Alex", True)
    assert (state["found"], state["problem"], state["note"], state["waiting"]) == (True, None, None, None)
    assert state["loaded"] == state["expected"] == _both(ALEX_OTHER)
    assert rig.monitor.generation == 1 and rig.rotations == 0
    assert rig.gloves.fact() == GloveFact(None, service.PUBLIC_LOADED)
    assert rig.gloves.named_detail() == "for Alex: AlexLeft.mcal and AlexRight.mcal"
    assert await rig.take("Alex") is None
    rig.required = True
    await rig.gloves.settle()
    assert await rig.take("Alex") is None
    # A glove that refuses its file is told by the name of the file it was given.
    _report(rig, left=p.StatusReason.CALIBRATION_FAILED, right=p.StatusReason.NONE)
    refusal = pairs.HAND_REFUSED.format(side="left", name="AlexLeft.mcal")
    assert rig.gloves.state()["hands"] == {"left": refusal, "right": None}
    assert await rig.take("Alex") == refusal


async def test_takes_of_operators_whose_pairs_are_spelled_differently_swap_the_pair_and_a_page_shows_what_is_there(
    make_rig,
):
    rig = await make_rig()
    write_pair(rig.station.directory, "Alex")
    _write_other(rig.station.directory, SAM_OTHER)
    first = await _capturing(rig)
    assert rig.files() == ALEX
    # A page that names Sam is shown the files that are there; one that names nobody known, the names a
    # calibration would be saved under.
    await rig.gloves.look_up("Sam")
    shown = rig.gloves.state("Sam")
    assert (shown["found"], shown["problem"], shown["expected"]) == (True, None, _both(SAM_OTHER))
    assert shown["loaded"] == _both(ALEX) and rig.session() == first
    await rig.gloves.look_up("Kim")
    assert rig.gloves.state("Kim")["expected"] == {"left": "Kim_left.mcal", "right": "Kim_right.mcal"}
    assert rig.gloves.state("Blake")["expected"] == _both(BLAKE)
    await rig.recording("Sam")
    assert rig.files() == SAM_OTHER and rig.session() != first and rig.rotations == 1
    assert rig.gloves.state()["loaded"] == rig.gloves.state()["expected"] == _both(SAM_OTHER)
    await rig.recording("Alex")
    assert rig.files() == ALEX and rig.rotations == 2


async def test_a_session_copies_a_pair_under_the_other_spelling_under_the_fixed_archive_names(make_rig):
    rig = await make_rig()
    folder = rig.station.directory
    _write_other(folder, ALEX_OTHER, b"alex left", b"alex right")
    await _capturing(rig)
    assets = rig.gloves.session_assets()
    assert [(asset.name, asset.path, asset.required) for asset in assets] == [
        ("glove_calibration_left.mcal", folder / "AlexLeft.mcal", False),
        ("glove_calibration_right.mcal", folder / "AlexRight.mcal", False),
    ]
    assert _session_would_copy(rig) == {"left": b"alex left", "right": b"alex right"}
    rig.required = True
    await rig.gloves.settle()
    assert [asset.required for asset in rig.gloves.session_assets()] == [True, True]
    # A file that went is said by its own name, and the session is then given neither.
    (folder / "AlexRight.mcal").unlink()
    assert await rig.take("Alex") is not None
    assert _session_would_copy(rig) == {"left": None, "right": None}


async def test_a_file_under_the_other_spelling_changed_without_changing_its_size_is_noticed_by_its_bytes(
    make_rig, monkeypatch
):
    rig = await make_rig()
    folder = rig.station.directory
    _write_other(folder, ALEX_OTHER, b"first left", b"first right")
    first = await _capturing(rig)
    assert await rig.take("Alex") is None
    restarts = _restarts(rig, monkeypatch)
    # Touched only: the same bytes at another time are the same file, and nothing follows.
    _later(folder / "AlexRight.mcal")
    assert await rig.take("Alex") is None and restarts.asked == [] and rig.session() == first
    # Other bytes of the same length, written a moment later.
    left = folder / "AlexLeft.mcal"
    changed = left.stat().st_mtime_ns + 2_000_000_000
    left.write_bytes(b"other left")
    os.utime(left, ns=(changed, changed))
    assert await rig.take("Alex") is None
    assert [note for note, _, _ in restarts.asked] == [service.FILES_CHANGED]
    await rig.recording("Alex")
    assert rig.session() != first and rig.rotations == 1 and rig.files() == ALEX_OTHER
    assert _session_would_copy(rig) == {"left": b"other left", "right": b"first right"}


async def test_one_file_alone_under_the_other_spelling_is_refused_naming_the_missing_file_and_nothing_is_loaded(
    make_rig,
):
    rig = await make_rig()
    _write_other(rig.station.directory, ALEX_OTHER)
    (rig.station.directory / "AlexRight.mcal").unlink()
    await _capturing(rig)
    assert rig.files() == NO_FILES
    state = rig.gloves.state()
    assert state["problem"] == pairs.ONE_SIDE.format(have="left", operator="Alex", missing="AlexRight.mcal")
    assert (state["found"], state["loaded"], state["expected"]) == (False, None, _both(ALEX_OTHER))
    # There but not offered is said of that file too: the folder is looked at for the pair that was chosen.
    (rig.station.directory / "AlexRight.mcal").write_bytes(b"")
    await rig.gloves.look_up("Alex")
    assert rig.gloves.state()["problem"] == pairs.NOT_OFFERED.format(names="AlexRight.mcal")


async def test_an_own_name_file_in_the_folder_keeps_the_own_names_though_the_other_spelling_has_a_whole_pair(
    make_rig,
):
    rig = await make_rig()
    folder = rig.station.directory
    _write_other(folder, ALEX_OTHER)
    # Empty, so the capture server does not offer it: it is there all the same, and is said, not passed over.
    (folder / "Alex_left.mcal").write_bytes(b"")
    await _capturing(rig)
    assert rig.files() == NO_FILES
    state = rig.gloves.state()
    assert state["problem"] == pairs.NOT_OFFERED.format(names="Alex_left.mcal")
    assert (state["found"], state["loaded"], state["expected"]) == (False, None, _both(ALEX))
    # With the file gone the pair under the other spelling is the operator's, loaded between takes.
    (folder / "Alex_left.mcal").unlink()
    await rig.gloves.look_up("Alex")
    await rig.recording("Alex")
    assert rig.files() == ALEX_OTHER and rig.gloves.state()["expected"] == _both(ALEX_OTHER)


async def test_a_save_under_the_own_names_cut_short_before_it_placed_a_file_leaves_the_other_spelling_in_use(
    make_rig,
):
    rig = await make_rig()
    folder = rig.station.directory
    _write_other(folder, ALEX_OTHER)
    # The marker of a save that wrote down there was no file, and died before it placed one.
    (folder / ".Alex.glove-save").write_text("")
    await _capturing(rig)
    assert rig.files() == ALEX_OTHER and rig.gloves.state()["problem"] is None


async def test_a_backend_that_was_not_given_the_folder_reads_the_other_spelling_by_the_catalog_alone(make_rig):
    rig = await make_rig(folder=None)
    _write_other(rig.station.directory, ALEX_OTHER)
    # Not offered, and without the folder not known to be there.
    (rig.station.directory / "Alex_left.mcal").write_bytes(b"")
    await _capturing(rig)
    assert rig.files() == ALEX_OTHER
    assert rig.gloves.state()["loaded"] == rig.gloves.state()["expected"] == _both(ALEX_OTHER)
