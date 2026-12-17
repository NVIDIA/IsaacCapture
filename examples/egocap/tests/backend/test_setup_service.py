# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The start-of-day service: the facts it reads, the steps it reports, and the gate recording asks."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from capture_server import protocol as p
from capture_server.acquisition.isaac_capture import IsaacCaptureAdapter
from egocap_web.config import CaptureStatusConfig
from egocap_web.setup_checks import (
    GLOVE_ITEM,
    CaptureFacts,
    DeviceFact,
    GloveFact,
    checklist,
    first_failure,
)
from egocap_web.setup_service import CHECKS_PENDING, SetupService, capture_facts, reported_tracking_devices
from egocap_web.station_service import StationService, session_adapter
from egocap_web.stations import StationStore

BENCH = {"name": "Bench A", "camera_roles": {"ego": "cam_head", "wrist_left": "cam_left"}}
CALIBRATION = (
    "head_camera_intrinsics.json",
    "head_camera_extrinsics.json",
    "left_wrist_camera_intrinsics.json",
    "wrist_calibration_offsets.json",
)
#: The camera each file of a camera names, as a solve stamps it: the one in the file's role at the bench. A
#: file that names none warns, which is its own subject (test_lens_confirmation.py).
STAMPED_FOR = {
    "head_camera_intrinsics.json": "cam_head",
    "head_camera_extrinsics.json": "cam_head",
    "left_wrist_camera_intrinsics.json": "cam_left",
}


def _calibration_text(name: str) -> str:
    # As this project's tools write a position and offsets: made with the OpenXR poses.
    stamp = {"camera": STAMPED_FOR[name]} if name in STAMPED_FOR else {}
    return json.dumps({"pose_source": "openxr", **stamp})


def _healthy(**overrides) -> CaptureFacts:
    base = dict(
        running=True,
        tracking_fresh=True,
        devices=(DeviceFact("Headset", True, headset=True),),
        livekit_cameras=frozenset({"cam_head", "cam_left"}),
        livekit_seen={"cam_head": "receiving", "cam_left": "receiving"},
    )
    return CaptureFacts(**{**base, **overrides})


class _World:
    """The capture facts, clock, disk and deployment setting a test can change between evaluations."""

    def __init__(self):
        self.facts: CaptureFacts | Exception = _healthy()
        self.now = 1_000.0
        self.free = 50 * 1024**3
        self.fact_reads = 0
        self.require_calibration = False
        #: How the glove calibration of the operator in use stands; None at a station without gloves.
        self.gloves: GloveFact | None = None
        self.free_reads_on: list[int] = []
        #: Set to make the disk read wait, as a stalled mount would.
        self.disk_gate: threading.Event | None = None
        self.disk_entered = threading.Event()

    def read_facts(self) -> CaptureFacts:
        self.fact_reads += 1
        if isinstance(self.facts, Exception):
            raise self.facts
        return self.facts

    def free_bytes(self, path) -> int:
        self.free_reads_on.append(threading.get_ident())
        self.disk_entered.set()
        if self.disk_gate is not None:
            self.disk_gate.wait(5)
        return self.free


async def _rotate() -> None:
    """Nothing to rotate in these tests."""


def _service(tmp_path) -> tuple[SetupService, StationService, _World]:
    world = _World()
    stations = StationService(
        StationStore(tmp_path / "stations.json"),
        session_adapter(
            offered_cameras=lambda: frozenset({"cam_head", "cam_left"}),
            change_blocked=lambda: None,
            show_label=lambda label: None,
            rotate_batch=_rotate,
            renamed=lambda previous, name: None,
        ),
        "Deployment",
    )
    setup = SetupService(
        facts=world.read_facts,
        stations=stations,
        calibration_dir=lambda: tmp_path / "calibration",
        output_root=tmp_path / "recordings",
        require_calibration=lambda: world.require_calibration,
        free_bytes=world.free_bytes,
        monotonic=lambda: world.now,
        gloves=lambda: world.gloves,
    )
    return setup, stations, world


async def _with_station_in_use(tmp_path, calibrated: bool = True):
    setup, stations, world = _service(tmp_path)
    await stations.select((await stations.add(BENCH)).station_id)
    if calibrated:
        (tmp_path / "calibration").mkdir()
        for name in CALIBRATION:
            (tmp_path / "calibration" / name).write_text(_calibration_text(name))
    await setup.refresh()
    return setup, stations, world


def _status(setup: SetupService, **overrides) -> dict:
    arguments = {
        "took_today": False,
        "saved_count": 0,
        "report_saved": False,
        "headset_address_changed": False,
        **overrides,
    }
    return setup.status(**arguments)


def _steps(setup: SetupService, **overrides) -> dict[str, tuple[str, str | None]]:
    return {step["id"]: (step["status"], step["detail"]) for step in _status(setup, **overrides)["steps"]}


async def test_with_no_stations_the_checklist_advises_and_never_blocks(tmp_path):
    setup, _, world = _service(tmp_path)
    world.facts = _healthy(livekit_cameras=frozenset({"cam_head"}), livekit_blocked="no capture time")
    assert setup.block_reason() is None  # not even before the first evaluation
    await setup.refresh()
    assert setup.block_reason() is None
    status = _status(setup)
    assert status["enforced"] is False and status["blocked_reason"] is None
    assert [(step["id"], step["label"], step["status"]) for step in status["steps"]] == [
        ("station", "Station", "skipped"),
        ("devices", "Devices", "attention"),
        ("record", "Record", "todo"),
        ("wrap_up", "Wrap up", "todo"),
    ]
    assert _steps(setup)["devices"] == ("attention", "cam_head: no capture time")
    assert [(item["id"], item["status"]) for item in status["checks"]] == [
        ("device:0", "pass"),
        ("camera:cam_head", "fail"),
        ("calibration", "skip"),
        ("disk", "pass"),
    ]


async def test_a_station_in_use_is_held_while_any_item_fails_and_released_when_it_recovers(tmp_path):
    setup, _, world = await _with_station_in_use(tmp_path)
    assert setup.block_reason() is None  # everything is connected: nothing to run, nothing to wait for
    assert _steps(setup) == {
        "station": ("done", "Bench A"),
        "devices": ("done", "all checks pass"),
        "record": ("todo", None),
        "wrap_up": ("todo", None),
    }
    gone = "Left wrist: cam_left: camera 'cam_left' is not offered by the capture session"
    world.facts = _healthy(livekit_cameras=frozenset({"cam_head"}))
    await setup.refresh()
    assert setup.block_reason() == gone
    status = _status(setup)
    assert status["enforced"] is True and status["blocked_reason"] == gone
    assert _steps(setup)["devices"] == ("attention", gone)
    world.facts = _healthy()
    await setup.refresh()
    assert setup.block_reason() is None


async def test_missing_calibration_is_advisory_unless_the_deployment_requires_it(tmp_path):
    setup, _, world = await _with_station_in_use(tmp_path, calibrated=False)
    missing = "Camera calibration: missing: " + ", ".join(CALIBRATION)
    # Off by default: the item warns, the step is done, and nothing holds the take.
    assert setup.block_reason() is None
    status = _status(setup)
    assert status["blocked_reason"] is None
    assert _steps(setup)["devices"] == ("done", f"{missing}; recording is not blocked")
    calibration = next(item for item in status["checks"] if item["id"] == "calibration")
    assert (calibration["label"], calibration["status"]) == ("Camera calibration", "warn")
    assert calibration["detail"] == "missing: " + ", ".join(CALIBRATION)
    # Required: the same item fails and holds recording.
    world.require_calibration = True
    await setup.refresh()
    assert setup.block_reason() == missing and _steps(setup)["devices"] == ("attention", missing)
    calibration = next(item for item in _status(setup)["checks"] if item["id"] == "calibration")
    assert (calibration["label"], calibration["status"]) == ("Camera calibration", "fail")
    (tmp_path / "calibration").mkdir()
    for name in CALIBRATION:
        (tmp_path / "calibration" / name).write_text(_calibration_text(name))
    await setup.refresh()
    assert setup.block_reason() is None and _steps(setup)["devices"] == ("done", "all checks pass")


async def test_a_caller_may_ignore_a_named_item_and_is_still_held_by_everything_else(tmp_path):
    setup, stations, world = await _with_station_in_use(tmp_path, calibrated=False)
    world.require_calibration = True
    await setup.refresh()
    missing = "Camera calibration: missing: " + ", ".join(CALIBRATION)
    calibration = frozenset({"calibration"})
    # A calibration take produces these files, so it cannot wait for them; any other take still does.
    assert setup.block_reason() == missing and setup.block_reason(ignore=frozenset()) == missing
    assert setup.block_reason(ignore=calibration) is None
    assert _status(setup)["blocked_reason"] == missing
    # Another failing item holds it whatever was ignored, as does ignoring an item that is not the one failing.
    world.free = 1024**3
    await setup.refresh()
    assert setup.block_reason(ignore=calibration) == "Free disk space: 1.0 GB free; 10 GB needed"
    assert setup.block_reason(ignore=frozenset({"disk"})) == missing
    world.free = 50 * 1024**3
    world.facts = _healthy(tracking_fresh=False)
    await setup.refresh()
    assert setup.block_reason(ignore=calibration) == "Tracking data: no recent sample"
    # A result that no longer speaks for the station holds it too...
    world.facts = _healthy()
    await setup.refresh()
    assert setup.block_reason(ignore=calibration) is None
    world.now += 60
    assert setup.block_reason(ignore=calibration) == CHECKS_PENDING
    # ... and so does a station problem, which is not an item of the checklist at all.
    await stations.select(None)
    assert setup.block_reason(ignore=calibration) == "select a station before recording"


async def test_a_failed_glove_calibration_is_shown_as_failed_and_holds_no_take_through_the_checklist(tmp_path):
    setup, _, world = await _with_station_in_use(tmp_path)
    problem = "the operator in use has no glove calibration that can be used"
    world.require_calibration = True
    world.gloves = GloveFact(problem)
    await setup.refresh()
    status = _status(setup)
    glove = next(item for item in status["checks"] if item["id"] == GLOVE_ITEM)
    assert glove == {
        "id": "glove_calibration",
        "group": "system",
        "label": "Glove calibration",
        "status": "fail",
        "detail": problem,
        "reported_as": None,
    }
    # It is shown as failed, in the step too. It is not what holds a take: the take's own gate is, which is
    # asked as the take is admitted and for the take's operator, not for whoever was in use a moment ago.
    assert _steps(setup)["devices"] == ("attention", f"Glove calibration: {problem}")
    assert setup.block_reason() is None and status["blocked_reason"] is None
    assert setup.block_reason(ignore=frozenset({"calibration"})) is None
    # Any other failed item still holds the take, beside it or alone.
    world.free = 1024**3
    await setup.refresh()
    disk = "Free disk space: 1.0 GB free; 10 GB needed"
    assert setup.block_reason() == disk == _status(setup)["blocked_reason"]
    world.free = 50 * 1024**3
    world.facts = _healthy(tracking_fresh=False)
    await setup.refresh()
    assert setup.block_reason() == "Tracking data: no recent sample"
    # The cameras' calibration is such an item: it is held here, as the files are the station's, not an operator's.
    world.facts = _healthy()
    for name in CALIBRATION:
        (tmp_path / "calibration" / name).unlink()
    await setup.refresh()
    cameras = "Camera calibration: missing: " + ", ".join(CALIBRATION)
    assert setup.block_reason() == cameras == _status(setup)["blocked_reason"]
    assert setup.block_reason(ignore=frozenset({"calibration"})) is None
    # Where calibration is not required the glove item only warns, as the cameras' does.
    world.require_calibration = False
    await setup.refresh()
    glove = next(item for item in _status(setup)["checks"] if item["id"] == GLOVE_ITEM)
    assert (glove["status"], glove["detail"]) == ("warn", problem) and setup.block_reason() is None
    # A pair that is loaded passes, and a station without gloves has no such item.
    world.gloves = GloveFact(None, "the operator's glove calibration is loaded")
    await setup.refresh()
    glove = next(item for item in _status(setup)["checks"] if item["id"] == GLOVE_ITEM)
    assert (glove["status"], glove["detail"]) == ("pass", "the operator's glove calibration is loaded")
    world.gloves = None
    await setup.refresh()
    assert GLOVE_ITEM not in {item["id"] for item in _status(setup)["checks"]}


async def test_low_disk_space_holds_a_take(tmp_path):
    setup, _, world = await _with_station_in_use(tmp_path)
    world.free = 1024**3
    await setup.refresh()
    assert setup.block_reason() == "Free disk space: 1.0 GB free; 10 GB needed"


async def test_a_device_that_is_not_connected_does_not_hold_a_take(tmp_path):
    setup, _, world = await _with_station_in_use(tmp_path)
    world.facts = _healthy(
        devices=(DeviceFact("Headset", True, headset=True), DeviceFact("Glove", False, "degraded"))
    )
    await setup.refresh()
    assert setup.block_reason() is None
    assert _steps(setup)["devices"] == ("done", "Glove: degraded; recording is not blocked")


async def test_a_device_the_station_requires_holds_a_take_until_it_connects_and_says_why(tmp_path):
    setup, stations, world = await _with_station_in_use(tmp_path)
    headset = DeviceFact("Headset", True, headset=True, kind="headset")
    world.facts = _healthy(devices=(headset, DeviceFact("Left hand", False, "unavailable", kind="glove_left")))
    await setup.refresh()
    assert setup.block_reason() is None
    # Requiring it changes what is judged, so the earlier result no longer speaks for the station.
    await stations.update(stations.registry.selected_id, {"required_devices": ["glove_left", "glove_right"]})
    assert setup.block_reason() == CHECKS_PENDING
    await setup.refresh()
    held = "Left glove: unavailable; this station requires it"
    assert setup.block_reason() == held
    status = _status(setup)
    assert status["blocked_reason"] == held and _steps(setup)["devices"] == ("attention", held)
    assert [(item["id"], item["label"], item["status"], item["detail"]) for item in status["checks"][:3]] == [
        ("device:0", "Headset", "pass", None),
        ("device:1", "Left glove", "fail", "unavailable; this station requires it"),
        # The session reports no right glove at all, which is as missing as one that is switched off.
        (
            "device:required:glove_right",
            "Right glove",
            "fail",
            "not reported by the capture session; this station requires it",
        ),
    ]
    right = DeviceFact("Right glove", True, kind="glove_right")
    world.facts = _healthy(devices=(headset, DeviceFact("Left glove", True, kind="glove_left"), right))
    await setup.refresh()
    assert setup.block_reason() is None and _steps(setup)["devices"] == ("done", "all checks pass")
    # A device this station does not require still only warns, at the same station.
    world.facts = _healthy(devices=(DeviceFact("Headset", False, "disconnected", headset=True, kind="headset"),))
    await stations.update(stations.registry.selected_id, {"required_devices": []})
    await setup.refresh()
    assert setup.block_reason() is None
    assert _steps(setup)["devices"] == ("done", "Headset: disconnected; recording is not blocked")


async def test_a_required_device_that_still_delivers_with_a_problem_does_not_hold_the_station(tmp_path):
    setup, stations, world = await _with_station_in_use(tmp_path)
    await stations.update(stations.registry.selected_id, {"required_devices": ["glove_left"]})
    headset = DeviceFact("Headset", True, headset=True, kind="headset")

    def glove(detail: str, reason: str) -> DeviceFact:
        return DeviceFact("Left hand", False, detail, kind="glove_left", degraded=True, reason=reason)

    # The glove streams with a calibration file it rejected: the session calls it degraded, and it delivers.
    world.facts = _healthy(devices=(headset, glove("glove calibration failed", "CALIBRATION_FAILED")))
    await setup.refresh()
    assert setup.block_reason() is None
    assert _steps(setup)["devices"] == ("done", "Left glove: glove calibration failed; recording is not blocked")
    # Degraded with nothing to send, it holds: Record would save a take without the glove's data.
    silent = "glove present but has no current usable skeleton data"
    world.facts = _healthy(devices=(headset, glove(silent, "NO_CURRENT_DATA")))
    await setup.refresh()
    assert setup.block_reason() == f"Left glove: {silent}; this station requires it"
    assert _steps(setup)["devices"] == ("attention", f"Left glove: {silent}; this station requires it")


async def test_a_stations_file_with_a_requirement_this_build_cannot_read_still_holds_recording(tmp_path):
    # Written by a newer build that knows a sixth device, with the headset required as well. Read strictly,
    # the whole file was unreadable: no station, nothing in use, and takes recorded under no requirement.
    bench = {"id": "st_a", "name": "Bench A", "camera_roles": {"ego": "cam_head"}}
    stored = {"selected": "st_a", "stations": [{**bench, "required_devices": ["headset", "tracker_waist"]}]}
    (tmp_path / "stations.json").write_text(json.dumps(stored))
    setup, stations, world = _service(tmp_path)
    world.facts = _healthy(devices=(DeviceFact("Headset", False, "disconnected", headset=True, kind="headset"),))
    await setup.refresh()
    listing = stations.listing(private=False)
    assert [station["name"] for station in listing["stations"]] == ["Bench A"] and listing["selected"] == "st_a"
    assert "warning" not in listing and stations.label() == "Bench A"
    # The gate holds: for the headset that is off, and for the requirement nothing here can meet.
    assert setup.block_reason() == "Headset: disconnected; this station requires it"
    world.facts = _healthy(devices=(DeviceFact("Headset", True, headset=True, kind="headset"),))
    await setup.refresh()
    unknown = "tracker_waist: not a tracking device this software knows; this station requires it"
    assert setup.block_reason() == unknown
    assert _steps(setup)["devices"] == ("attention", unknown)
    # The operator clears it on the Station tab by saving the requirement without it.
    await stations.update("st_a", {"required_devices": ["headset"]})
    await setup.refresh()
    assert setup.block_reason() is None


#: Why recording is held while the stored stations cannot be read: the Station tab's warning, carried as every
#: reason is, without the closing full stop the page adds.
UNREADABLE = "Saved stations are unreadable. Adding a station replaces them"
_STORED_BENCH = {
    "id": "st_a",
    "name": "Bench A",
    "camera_type": None,
    "camera_roles": {"ego": "cam_head", "wrist_left": None, "wrist_right": None},
    "headset_address": None,
    "required_devices": ["headset"],
}


def _stored_with(**other) -> str:
    return json.dumps({"selected": "st_a", "stations": [{**_STORED_BENCH, **other}]}, indent=2)


@pytest.mark.parametrize(
    "text",
    [
        _stored_with(camera_type="zed_x"),
        _stored_with(camera_roles={**_STORED_BENCH["camera_roles"], "chest": "cam_chest"}),
        _stored_with(headset_address="headset.local"),
        _stored_with(name="B" * 200),
        '{"selected": "st_a", "stations": [{"id": "st_a", "name": "Bench A", "required_devices": ["headset"],}]}',
        _stored_with(required_devices=["headset", *(f"device_{index}" for index in range(100_000))]),
    ],
    ids=[
        "a newer camera type",
        "a newer camera role",
        "an address as a host name",
        "a long name",
        "a comma",
        "a requirement list without end",
    ],
)
async def test_a_stations_file_this_build_cannot_read_holds_recording_until_it_is_replaced(tmp_path, text):
    # The station requires its headset, and the headset is off. A file this build cannot read in any one
    # field says nothing of that requirement here, so nothing may be recorded on its silence.
    (tmp_path / "stations.json").write_text(text)
    setup, stations, world = _service(tmp_path)
    world.facts = _healthy(devices=(DeviceFact("Headset", False, "disconnected", headset=True, kind="headset"),))
    await setup.refresh()
    listing = stations.listing(private=False)
    assert (listing["stations"], listing["warning"], stations.label()) == ([], f"{UNREADABLE}.", "Deployment")
    # Held with the sentence the Station tab shows, for a recording and for a calibration tool's take alike.
    assert setup.block_reason() == UNREADABLE
    tool_take = setup.block_reason(ignore=frozenset({"calibration"}), unused_devices=frozenset({"headset"}))
    assert tool_take == UNREADABLE
    assert _status(setup)["blocked_reason"] == UNREADABLE
    assert _steps(setup)["station"] == ("attention", UNREADABLE)
    # Replaced from the Station tab, the file is this build's again: one station, to be put in use.
    added = await stations.add(BENCH)
    await setup.refresh()
    assert "warning" not in stations.listing(private=False)
    assert setup.block_reason() == "select a station before recording"
    await stations.select(added.station_id)
    world.facts = _healthy()
    await setup.refresh()
    assert setup.block_reason() is None


async def test_no_stations_file_is_still_no_stations_and_holds_nothing(tmp_path):
    setup, stations, world = _service(tmp_path)
    world.facts = _healthy(devices=(DeviceFact("Headset", False, "disconnected", headset=True, kind="headset"),))
    await setup.refresh()
    assert "warning" not in stations.listing(private=False)
    assert setup.block_reason() is None
    assert _steps(setup)["station"] == ("skipped", "no stations set up")


def test_a_take_that_does_not_use_a_device_is_not_held_by_a_stations_requirement_of_it(tmp_path):
    async def held() -> tuple[SetupService, str | None]:
        setup, stations, world = await _with_station_in_use(tmp_path)
        await stations.update(stations.registry.selected_id, {"required_devices": ["headset", "glove_left"]})
        world.facts = _healthy(devices=(DeviceFact("Headset", True, headset=True, kind="headset"),))
        await setup.refresh()
        return setup, setup.block_reason()

    setup, reason = asyncio.run(held())
    assert reason == "Left glove: not reported by the capture session; this station requires it"
    # A camera calibration records no glove: the requirement of one does not hold it.
    assert setup.block_reason(unused_devices=frozenset({"glove_left", "glove_right"})) is None
    # A device the take does use still holds it, and so does every other item.
    assert setup.block_reason(unused_devices=frozenset({"glove_right"})) == reason


async def test_with_no_station_in_use_nothing_is_required(tmp_path):
    setup, stations, world = _service(tmp_path)
    await stations.add({**BENCH, "required_devices": ["glove_left"]})
    await setup.refresh()
    # The station exists and is not in use, so its requirement judges nothing.
    assert [item["id"] for item in _status(setup)["checks"]][:2] == ["device:0", "camera:cam_head"]


async def test_the_gate_answers_from_memory_and_the_files_are_read_in_a_worker_thread(tmp_path):
    setup, _, world = await _with_station_in_use(tmp_path)
    reads, disk_reads = world.fact_reads, len(world.free_reads_on)
    world.free = 1024**3
    for _ in range(50):
        assert setup.block_reason() is None
        _status(setup)
        setup.headset_connected()
    # No reader evaluated anything: the answer stays what the last evaluation found.
    assert (world.fact_reads, len(world.free_reads_on)) == (reads, disk_reads)
    await setup.refresh()
    assert setup.block_reason() == "Free disk space: 1.0 GB free; 10 GB needed"
    assert world.free_reads_on and threading.get_ident() not in world.free_reads_on


async def test_a_stalled_disk_never_stalls_the_event_loop_or_the_gate(tmp_path):
    setup, _, world = await _with_station_in_use(tmp_path)
    world.disk_gate, world.free = threading.Event(), 1024**3
    world.disk_entered.clear()
    evaluation = asyncio.create_task(setup.refresh())
    # The loop keeps running while the disk read hangs, and the gate still answers at once.
    while not world.disk_entered.is_set():
        await asyncio.sleep(0.01)
    assert not evaluation.done() and setup.block_reason() is None
    # Callers that arrive meanwhile wait for that one evaluation instead of each taking a thread.
    waiting = [asyncio.create_task(setup.refresh()) for _ in range(3)]
    await asyncio.sleep(0.05)
    reads = len(world.free_reads_on)
    world.disk_gate.set()
    results = await asyncio.gather(evaluation, *waiting)
    assert len(world.free_reads_on) == reads and all(result is results[0] for result in results)
    assert setup.block_reason() == "Free disk space: 1.0 GB free; 10 GB needed"


async def test_a_result_is_as_old_as_its_facts_however_long_the_disk_took(tmp_path):
    setup, _, world = await _with_station_in_use(tmp_path)
    world.disk_gate = threading.Event()
    world.disk_entered.clear()
    evaluation = asyncio.create_task(setup.refresh())
    while not world.disk_entered.is_set():
        await asyncio.sleep(0.01)
    # The facts were sampled before the stall, so a result that arrives this late is already too old to admit.
    world.now += 11
    world.disk_gate.set()
    late = await evaluation
    assert late.items and setup.block_reason() == CHECKS_PENDING


async def test_a_take_is_held_until_the_station_in_use_has_been_evaluated(tmp_path):
    setup, stations, world = _service(tmp_path)
    bench = await stations.add(BENCH)
    await stations.select(bench.station_id)
    # Before the first evaluation nothing is known, so nothing is admitted and nothing is claimed.
    assert setup.block_reason() == CHECKS_PENDING
    status = _status(setup)
    assert status["blocked_reason"] == CHECKS_PENDING and status["checks"] == []
    assert _steps(setup)["devices"] == ("todo", CHECKS_PENDING)
    assert setup.headset_connected() is False
    await setup.refresh()
    assert setup.block_reason() is None
    # A change of what is judged makes the last result another station's: held until it is judged again.
    await stations.update(bench.station_id, {"camera_roles": {"wrist_left": None}})
    assert setup.block_reason() == CHECKS_PENDING
    await setup.refresh()
    assert setup.block_reason() is None
    # A result that stopped being renewed (an evaluation stuck on a stalled disk) no longer admits a take.
    world.now += 11
    assert setup.block_reason() == CHECKS_PENDING


async def test_a_caller_that_waited_out_an_evaluation_of_another_station_judges_again(tmp_path):
    setup, stations, world = await _with_station_in_use(tmp_path)
    world.disk_gate = threading.Event()
    world.disk_entered.clear()
    first = asyncio.create_task(setup.refresh())
    while not world.disk_entered.is_set():
        await asyncio.sleep(0.01)
    await stations.update(stations.registry.selected_id, {"camera_roles": {"wrist_left": None}})
    second = asyncio.create_task(setup.refresh())
    await asyncio.sleep(0.05)
    world.disk_gate.set()
    stale, fresh = await asyncio.gather(first, second)
    assert stale is not fresh and dict(fresh.key)["wrist_left"] is None
    assert setup.block_reason() is None


async def test_a_station_problem_outranks_the_checklist(tmp_path):
    setup, stations, _ = await _with_station_in_use(tmp_path)
    await stations.update(stations.registry.selected_id, {"camera_roles": {"wrist_right": "cam_gone"}})
    assert (
        setup.block_reason()
        == "station 'Bench A': camera 'cam_gone' (right wrist) is not offered by the capture session"
    )


async def test_a_checklist_that_cannot_be_evaluated_holds_the_take_and_never_raises(tmp_path, caplog):
    setup, _, world = await _with_station_in_use(tmp_path)
    world.facts = RuntimeError("status snapshot is malformed")
    for _ in range(3):
        await setup.refresh()
        assert setup.block_reason() == "Station checks: could not be evaluated; see backend logs"
    assert caplog.text.count("could not be evaluated") == 1  # logged once, not on every evaluation
    assert setup.headset_connected() is False
    world.facts = _healthy()
    await setup.refresh()
    assert setup.block_reason() is None


async def test_the_station_step_follows_the_station_in_use(tmp_path):
    setup, stations, world = _service(tmp_path)
    bench = await stations.add({"name": "Bench A"})
    assert _steps(setup)["station"] == ("todo", "select a station before recording")
    await stations.select(bench.station_id)
    assert _steps(setup)["station"] == (
        "attention",
        "station 'Bench A': no camera is assigned to the ego (head) role",
    )
    await stations.update(bench.station_id, {"camera_roles": {"ego": "cam_head"}})
    await setup.refresh()
    assert _steps(setup)["station"] == ("done", "Bench A")
    # Advisory only: the gate does not judge the headset's network.
    assert _steps(setup, headset_address_changed=True)["station"] == (
        "attention",
        "this host's address changed; update the headset",
    )


async def test_the_record_and_wrap_up_steps_follow_the_day(tmp_path):
    setup, _, _ = await _with_station_in_use(tmp_path)
    assert _steps(setup)["record"] == ("todo", None)
    assert _steps(setup, took_today=True, saved_count=3)["record"] == (
        "done",
        "recorded today · 3 saved in this batch",
    )
    # A new batch restarts its count; the day still has its takes.
    assert _steps(setup, took_today=True)["record"] == ("done", "recorded today")
    # A batch left open overnight has a count, but the new day has no take yet.
    assert _steps(setup, saved_count=3)["record"] == ("todo", None)
    assert _steps(setup, report_saved=True)["wrap_up"] == ("done", "report saved")


async def test_whether_a_headset_is_connected_comes_from_the_same_evaluation(tmp_path):
    setup, _, world = await _with_station_in_use(tmp_path)
    assert setup.headset_connected() is True
    world.facts = _healthy(devices=(DeviceFact("Headset", False, "disconnected", headset=True),))
    await setup.refresh()
    assert setup.headset_connected() is False


# --- reading the capture session ---------------------------------------------------------------------------------


def _device(
    kind: str,
    description: str,
    state: p.DeviceState,
    error: str = "",
    path: str | None = None,
    reason: p.StatusReason = p.StatusReason.NONE,
) -> p.DeviceStatus:
    return p.DeviceStatus(
        id=f"device-{description}",
        path=path or f"/{kind}",
        type=kind,
        description=description,
        provider_id="provider",
        status=state,
        reason=reason,
        error=error,
    )


def _livekit(name: str, mock: bool = False) -> p.LiveKitCameraStream:
    return p.LiveKitCameraStream(
        stream_id=16,
        name=name,
        url="wss://lk",
        room="r",
        publisher="o",
        track="t",
        timestamp_basis=p.LiveKitTimestampBasis.SENSOR_CAPTURE_MONOTONIC_US,
        width=8,
        height=4,
        fps=30.0,
        mock=mock,
    )


def _monitor(
    *, status=None, running=True, started=True, stopped=None, mode=p.CaptureMode.LIVE, streams=(), fresh=()
):
    """A stand-in monitor holding exactly the facts ``capture_facts`` reads."""
    now = time.monotonic()
    slot = SimpleNamespace(received_monotonic=now)
    return SimpleNamespace(
        native=SimpleNamespace(
            started=SimpleNamespace(session_id="s1", mode=mode, streams=streams) if started else None,
            status=SimpleNamespace(running=running) if started else None,
            stopped=stopped,
            latest_status=status,
        ),
        preview=SimpleNamespace(
            tracking=lambda: slot if "tracking" in fresh else None,
        ),
        snapshot=lambda: SimpleNamespace(error_message="connection refused" if not started else None),
    )


_OFF = p.DeviceState.DISCONNECTED


def test_capture_facts_read_devices_and_freshness_from_the_session():
    status = p.StatusSnapshot(
        updated_at_ns=1,
        devices=(
            _device("headset", "Headset", p.DeviceState.CONNECTED),
            _device("controller", "Left controller", _OFF, "battery empty", "/controller/left"),
            # A glove is whatever the capture session calls it; the checklist never depends on that label.
            _device(
                "hand_tracker",
                "",
                p.DeviceState.DEGRADED,
                path="/hand/left",
                reason=p.StatusReason.CALIBRATION_FAILED,
            ),
            _device("hand_tracker", "Right glove", p.DeviceState.DISABLED, path="/hand/right"),
            # A device no station can name is still listed, and judged as before.
            _device("gamepad", "Gamepad", p.DeviceState.CONNECTED),
            # Switched off, and nothing a station can require: no part of any station.
            _device("gamepad", "Spare gamepad", p.DeviceState.DISABLED),
        ),
    )
    facts = capture_facts(_monitor(status=status, fresh=("tracking",)), CaptureStatusConfig())
    assert (facts.running, facts.error, facts.mock, facts.tracking_fresh) == (True, None, False, True)
    assert facts.devices == (
        DeviceFact("Headset", True, "connected", headset=True, kind="headset", reason="NONE"),
        DeviceFact("Left controller", False, "battery empty", kind="controller_left", reason="NONE"),
        # Degraded is the session's word for a device that is there with a problem of its own; the reason it
        # gives, carried by its own name, says whether the device still delivers.
        DeviceFact("device-", False, "degraded", kind="glove_left", degraded=True, reason="CALIBRATION_FAILED"),
        DeviceFact("Gamepad", True, "connected", reason="NONE"),
    )
    assert [device.delivers for device in facts.devices] == [True, False, True, True]
    # A device switched off in the capture configuration is not listed; a station that requires it is told so.
    assert facts.disabled == ("glove_right",)
    # The Station tab is told which devices a station can require this session reports: not the one switched off.
    monitor = _monitor(status=status, fresh=("tracking",))
    assert reported_tracking_devices(monitor) == frozenset({"headset", "controller_left", "glove_left"})
    assert reported_tracking_devices(_monitor(started=False)) is None
    assert facts.headset_connected is True
    assert (facts.livekit_cameras, facts.livekit_blocked) == (frozenset(), None)


def test_capture_facts_before_a_session_and_after_it_stopped():
    never = capture_facts(_monitor(started=False), CaptureStatusConfig())
    assert (never.running, never.error, never.devices, never.livekit_cameras) == (
        False,
        "connection refused",
        (),
        frozenset(),
    )
    stopped = capture_facts(_monitor(stopped=object()), CaptureStatusConfig())
    assert (stopped.running, stopped.error) == (False, "capture is not running")


def test_capture_facts_follow_the_camera_declarations_and_not_the_session_mode():
    config = CaptureStatusConfig()

    def mock(streams, mode=p.CaptureMode.LIVE) -> bool:
        return capture_facts(_monitor(mode=mode, streams=streams), config).mock

    # Every camera declared mock: nothing to calibrate against.
    assert mock((_livekit("a", True), _livekit("b", True))) is True
    # Real video with mock tracking (the session says MOCK): the lens check still runs.
    assert mock((_livekit("a"),), p.CaptureMode.MOCK) is False
    # Mock video with real tracking: the lens check is skipped.
    assert mock((_livekit("a", True),), p.CaptureMode.LIVE) is True
    # A mix is not mock, and no cameras is not mock.
    assert mock((_livekit("a", True), _livekit("b"))) is False
    assert mock((), p.CaptureMode.MOCK) is False


def test_capture_facts_report_livekit_cameras_and_why_they_cannot_be_recorded():
    local = CaptureStatusConfig(capture_server_url="ws://127.0.0.1:8082")
    facts = capture_facts(_monitor(streams=(_livekit("lk_head"),)), local)
    assert (facts.livekit_cameras, facts.livekit_blocked) == (frozenset({"lk_head"}), None)
    # The backend receives none of their video between takes; what a page saw of each is handed in.
    assert facts.livekit_seen == {}
    seen = {"lk_head": "receiving"}
    watched = capture_facts(_monitor(streams=(_livekit("lk_head"),)), local, seen)
    assert watched.livekit_seen == seen and watched.livekit_seen is not seen
    remote = CaptureStatusConfig(capture_server_url="ws://192.168.1.50:8082")
    assert capture_facts(_monitor(streams=(_livekit("lk_head"),)), remote).livekit_blocked is not None


async def test_an_evaluation_outlives_a_caller_that_went_away(tmp_path):
    setup, _, world = await _with_station_in_use(tmp_path)
    world.disk_gate, world.free = threading.Event(), 1024**3
    world.disk_entered.clear()
    gone = asyncio.create_task(setup.refresh())
    while not world.disk_entered.is_set():
        await asyncio.sleep(0.01)
    # A page that closes its request cancels the caller, not the evaluation it asked for.
    gone.cancel()
    assert (await asyncio.gather(gone, return_exceptions=True))[0].__class__ is asyncio.CancelledError
    # A caller that arrives while the disk still hangs waits its turn instead of taking a second thread.
    reads = len(world.free_reads_on)
    waiting = asyncio.create_task(setup.refresh())
    await asyncio.sleep(0.05)
    assert len(world.free_reads_on) == reads and not waiting.done()
    world.disk_gate.set()
    answered = await waiting
    assert answered.items and len(world.free_reads_on) == reads
    assert setup.block_reason() == "Free disk space: 1.0 GB free; 10 GB needed"


# --- a required device must be delivering its data -----------------------------------------------------------

_STATE, _WHY = p.DeviceState, p.StatusReason
#: A hand-tracking glove in every state and reason the capture session accepts from its provider or states
#: itself, with the session's own words, and whether a station that requires the glove records in it.
GLOVE_STATES = [
    (_STATE.CONNECTED, _WHY.NONE, "", True),
    # There and streaming, with a calibration file it rejected: the data is still delivered.
    (_STATE.DEGRADED, _WHY.CALIBRATION_FAILED, "glove calibration failed", True),
    # Degraded and delivering nothing: present, with no skeleton to send, or with an error of its own.
    (_STATE.DEGRADED, _WHY.NO_CURRENT_DATA, "glove present but has no current usable skeleton data", False),
    (_STATE.DEGRADED, _WHY.DEVICE_ERROR, "device error", False),
    (_STATE.UNKNOWN, _WHY.NO_HARDWARE_SIGNAL, "", False),
    (_STATE.UNKNOWN, _WHY.NO_CURRENT_DATA, "", False),
    (_STATE.UNKNOWN, _WHY.DEVICE_ERROR, "", False),
    (_STATE.UNKNOWN, _WHY.NO_REPORT, "", False),
    (_STATE.UNKNOWN, _WHY.STALE_REPORT, "plugin status report is stale", False),
    (_STATE.UNKNOWN, _WHY.MALFORMED_REPORT, "plugin status report contains invalid state/reason pair", False),
    (_STATE.UNKNOWN, _WHY.UNSUPPORTED_SCHEMA_VERSION, "unsupported plugin status schema version 2", False),
    (_STATE.DISCONNECTED, _WHY.NO_HARDWARE_SIGNAL, "", False),
    (_STATE.FAILED, _WHY.DEVICE_ERROR, "driver failed", False),
    (_STATE.INITIALIZING, _WHY.PROVIDER_INITIALIZING, "", False),
    (_STATE.UNAVAILABLE, _WHY.PROVIDER_FAILED, "process exited with code 1", False),
    (_STATE.UNAVAILABLE, _WHY.PROVIDER_STOPPED, "", False),
    # A degraded state under a reason this build was never told delivers: not taken on trust.
    (_STATE.DEGRADED, _WHY.NONE, "", False),
    (_STATE.DEGRADED, _WHY.RUNTIME_UPDATE_FAILED, "", False),
]
#: The same for a controller, whose degraded state the session gives one reason whichever pose is lost.
CONTROLLER_STATES = [
    (_STATE.CONNECTED, _WHY.NONE, "", True),
    (_STATE.DEGRADED, _WHY.NO_CURRENT_DATA, "aim pose tracking unavailable for at least 1 second", False),
    (_STATE.DEGRADED, _WHY.NO_CURRENT_DATA, "grip pose tracking unavailable for at least 1 second", False),
    (_STATE.DEGRADED, _WHY.NO_CURRENT_DATA, "aim and grip pose tracking unavailable for at least 1 second", False),
    (_STATE.DISCONNECTED, _WHY.NO_CURRENT_DATA, "controller is inactive for at least 1 second", False),
    (_STATE.UNKNOWN, _WHY.NO_CURRENT_DATA, "waiting for the first controller tracking sample", False),
    (_STATE.UNKNOWN, _WHY.OPENXR_POLL_ERROR, "poll failed", False),
    (_STATE.INITIALIZING, _WHY.PROVIDER_INITIALIZING, "", False),
]


def _judged(status: p.StatusSnapshot, required: tuple[str, ...], tmp_path) -> list:
    """The checklist of a station that requires ``required``, over the facts read from one status."""
    facts = capture_facts(_monitor(status=status, fresh=("tracking",)), CaptureStatusConfig())
    return checklist(
        facts,
        {"ego": None},
        calibration_dir=tmp_path / "calibration",
        output_root=tmp_path,
        free_bytes=lambda path: 50 * 1024**3,
        required_devices=required,
    )


@pytest.mark.parametrize(
    ("kind", "name", "path", "description", "states"),
    [
        ("glove_left", "Left glove", "/hand/left", "Left hand", GLOVE_STATES),
        ("controller_left", "Left controller", "/controller/left", "Left controller", CONTROLLER_STATES),
    ],
    ids=["glove", "controller"],
)
def test_a_required_device_meets_its_requirement_only_in_a_state_in_which_it_delivers_its_data(
    tmp_path, kind, name, path, description, states
):
    headset = _device("headset", "Headset", _STATE.CONNECTED)
    for state, reason, error, delivers in states:
        device = _device("hand_tracker", description, state, error, path, reason)
        status = p.StatusSnapshot(updated_at_ns=1, devices=(headset, device))
        said = error or state.name.lower()
        # Tracking as a whole is fresh throughout: the headset streams, which is all the freshness item asks.
        held = first_failure(_judged(status, (kind,), tmp_path))
        expected = None if delivers else f"{name}: {said}; this station requires it"
        assert held == expected, (state.name, reason.name)
        # A station that does not require the device is never held by it, whatever it reports.
        assert first_failure(_judged(status, (), tmp_path)) is None, (state.name, reason.name)


#: Where the capture session's own status monitor and its glove plugin's manifest lie beside this example.
_REPOSITORY = Path(__file__).resolve().parents[4]
_SESSION_SOURCES = _REPOSITORY / "src" / "python" / "isaaccapture" / "teleop_session_manager"
_GLOVE_MANIFEST = _REPOSITORY / "src" / "plugins" / "manus" / "plugin.yaml"
_T0 = 10_000_000_000


def _session_monitor(monkeypatch):
    """The capture session's own status monitor with its glove plugin and controllers, and the stand-in the
    plugin's reports are read from. Its modules are loaded from their files, under a name of this test's,
    and are gone from the interpreter's table when the test ends."""
    package = types.ModuleType("egocap_test_session")
    package.__path__ = [str(_SESSION_SOURCES)]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    for module_name in ("status", "status_monitor"):
        spec = importlib.util.spec_from_file_location(
            f"{package.__name__}.{module_name}", _SESSION_SOURCES / f"{module_name}.py"
        )
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
    manifest = yaml.safe_load(_GLOVE_MANIFEST.read_text(encoding="utf-8"))
    reports = SimpleNamespace(report=None)
    reports.get_device_status_snapshot = lambda session: reports.report
    process = SimpleNamespace(
        get_process_snapshot=lambda: SimpleNamespace(
            state=SimpleNamespace(name="RUNNING"),
            pid=42,
            error="",
            exit_code=None,
            term_signal=None,
            reason=SimpleNamespace(name="NONE"),
        )
    )
    monitor = module.StatusMonitor()
    provider = module.PluginProviderSpec(
        plugin_root_id="manus",
        name=manifest["name"],
        devices=tuple(SimpleNamespace(**device) for device in manifest["devices"]),
        tracker=reports,
    )
    monitor.rebuild(
        (provider,), include_openxr=True, external_openxr=False, include_openxr_controllers=True, now_ns=_T0
    )
    monitor.bind_plugin_context("plugin/manus", process)
    monitor.mark_available(now_ns=_T0)
    return monitor, reports


def _glove_report(now_ns: int, left: tuple[str, str, str]) -> SimpleNamespace:
    """One report of the glove plugin: the left hand as given, the right hand connected."""
    hands = (("left", left), ("right", ("CONNECTED", "NONE", "")))
    return SimpleNamespace(
        schema_version=1,
        report_time_ns=now_ns,
        devices=[
            SimpleNamespace(
                path=f"/hand/{side}",
                state=SimpleNamespace(name=state),
                reason=SimpleNamespace(name=reason),
                error=error,
            )
            for side, (state, reason, error) in hands
        ],
    )


def _headset_tracked() -> SimpleNamespace:
    """The headset's provider as the session sees it while the headset is tracked."""
    snapshot = SimpleNamespace(
        state=SimpleNamespace(name="AVAILABLE"),
        headset_state=SimpleNamespace(name="CONNECTED"),
        reason=SimpleNamespace(name="NONE"),
        error="",
        result_code=None,
    )
    return SimpleNamespace(get_provider_snapshot=lambda: snapshot)


def _controller_pose(aim: bool = True, grip: bool = True) -> SimpleNamespace:
    return SimpleNamespace(aim_pose=SimpleNamespace(is_valid=aim), grip_pose=SimpleNamespace(is_valid=grip))


def _held_by(monitor, device_id: str, kind: str, tmp_path) -> tuple[str, str, str | None]:
    """A device's state and reason as the session's monitor states them, mapped as the capture server maps
    them, and what holds a station that requires the device."""
    status = IsaacCaptureAdapter._map_status(monitor.get_status(), 1)
    device = next(device for device in status.devices if device.id == device_id)
    return device.status.name, device.reason.name, first_failure(_judged(status, (kind,), tmp_path))


@pytest.mark.skipif(
    not (_SESSION_SOURCES / "status_monitor.py").is_file() or not _GLOVE_MANIFEST.is_file(),
    reason="the capture session's sources are not beside this example",
)
def test_the_capture_sessions_own_monitor_holds_a_required_device_in_every_state_that_delivers_nothing(
    tmp_path, monkeypatch
):
    tracked = {"left": _controller_pose(), "right": _controller_pose()}
    held = "this station requires it"
    # The glove, in each degraded state its plugin can report.
    for left, expected in [
        (("CONNECTED", "NONE", ""), ("CONNECTED", "NONE", None)),
        (
            ("DEGRADED", "CALIBRATION_FAILED", "glove calibration failed"),
            ("DEGRADED", "CALIBRATION_FAILED", None),
        ),
        (
            ("DEGRADED", "NO_CURRENT_DATA", "glove present but has no current usable skeleton data"),
            (
                "DEGRADED",
                "NO_CURRENT_DATA",
                f"Left glove: glove present but has no current usable skeleton data; {held}",
            ),
        ),
        (
            ("DEGRADED", "DEVICE_ERROR", "device error"),
            ("DEGRADED", "DEVICE_ERROR", f"Left glove: device error; {held}"),
        ),
    ]:
        monitor, reports = _session_monitor(monkeypatch)
        reports.report = _glove_report(_T0 + 1, left)
        monitor.refresh(None, _headset_tracked(), openxr_controllers=tracked, now_ns=_T0 + 1)
        assert _held_by(monitor, "manus/hand/left", "glove_left", tmp_path) == expected

    # The left controller, some time after one tracked sample.
    def controller(left, seconds: float) -> tuple[str, str, str | None]:
        monitor, reports = _session_monitor(monkeypatch)
        for moment in (_T0 + 1, _T0 + 2, _T0 + int(seconds * 1e9)):
            reports.report = _glove_report(moment, ("CONNECTED", "NONE", ""))
            poses = tracked if moment == _T0 + 1 else {"left": left, "right": _controller_pose()}
            monitor.refresh(None, _headset_tracked(), openxr_controllers=poses, now_ns=moment)
        return _held_by(monitor, "openxr/controller/left", "controller_left", tmp_path)

    lost = "pose tracking unavailable for at least 1 second"
    assert controller(_controller_pose(), 1.5) == ("CONNECTED", "NONE", None)
    # Set down for under a second, the session still calls it connected: that pause is the session's own.
    assert controller(_controller_pose(aim=False, grip=False), 0.5) == ("CONNECTED", "NONE", None)
    assert controller(_controller_pose(aim=False), 1.5) == (
        "DEGRADED",
        "NO_CURRENT_DATA",
        f"Left controller: aim {lost}; {held}",
    )
    assert controller(_controller_pose(aim=False, grip=False), 1.5) == (
        "DEGRADED",
        "NO_CURRENT_DATA",
        f"Left controller: aim and grip {lost}; {held}",
    )
    assert controller(None, 1.5) == (
        "DISCONNECTED",
        "NO_CURRENT_DATA",
        f"Left controller: controller is inactive for at least 1 second; {held}",
    )
