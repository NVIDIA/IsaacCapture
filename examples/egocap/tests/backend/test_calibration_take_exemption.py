# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A take a calibration tool records is exempt from the capture checks, and is the recorder's like any other.

The calibration service runs over the real coordinator and the real recording service, configured by the
application's own factory, so the checks in force are a backend's own. Takes are built in the test (see
qc_takes.py): a camera that delivers too few frames, a tracking stream that does not change. Started by a tool
they are kept and read by that tool; started from the recording page, the same frames are rejected and
quarantined. A tool's take that is interrupted, or that the integrity check rejects, waits on the recording page
and is resolved by its commands, and what the tool says of it is what the page says.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import zarr

import recording_service.native_recorder as native
import recording_service.recording_service as service_module
from egocap.calibration.take import CalibrationTake
from egocap.recording import episode_layout
from egocap.recording.episode_layout import read_manifest
from egocap_web.calibration_service import (
    DATA_KEPT,
    INTERRUPTED_TAKE_WAITS,
    NO_TRACKING_RECORDED,
    TAKE_INTERRUPTED,
)
from egocap_web.recording_command import RecordingContext, interrupted_take
from egocap_web.recording_session import SESSION_BEAT_STOPPED
from tests.backend.qc_takes import CAMERA_NAME, changed, is_picture, make_coordinator, offer, take_frames, tree
from tests.backend.test_calibration_service import (
    CAMERA_TAKE,
    GLOVE_TAKE,
    SOLVE,
    Pipeline,
    World,
    finished,
    refused,
)
from tests.backend.test_takes_left_behind_wire import FULL, TOKEN, _full, _lose_capture, _restart, _rows, _send

#: A take the checks would reject (a stalled camera) and one they would mark bad (nothing tracked moves).
TOO_FEW_FRAMES = dict(camera_hole=1.0)
NOTHING_MOVES = dict(frozen_head=True, frozen_hands=True)
CALIBRATION_TASK = "Calibration: head camera"
TAKE_WAITS = "A take is waiting to be recovered or discarded. Resolve it, or start a new batch, before recording."
QUARANTINE_IS_A_LINK = (
    "The quarantine folder in the recording output is a link, so a take marked bad could not be set aside. "
    "Make it a plain folder on the recordings disk."
)


def _station(tmp_path: Path) -> World:
    """A station whose calibration tools record through the real coordinator, wired as the application wires
    them: the head camera is the one the recorder records, and the recording page settles the tools first."""
    coordinator = make_coordinator(tmp_path / "recordings")
    coordinator.set_task("pour water")
    context = RecordingContext(coordinator=coordinator, control_token=TOKEN)
    world = World(tmp_path, context=context)
    world.roles["ego"] = CAMERA_NAME
    world.offered = frozenset({CAMERA_NAME})
    context.settle_tools = world.service.settle
    return world


@pytest.fixture
async def station(tmp_path):
    made = _station(tmp_path)
    yield made
    await made.service.aclose()
    await made.context.coordinator.close(final=True)


async def _calibration_take(world: World, request: dict, frames) -> dict:
    """Record one take with a calibration tool, from its start to its stop; the tool's status after the stop."""
    started = await world.service.start_recording(request)
    assert started["phase"] == "recording", started
    offer(world.context.coordinator, frames)
    return await world.service.stop_recording()


async def _page_take(world: World, frames) -> dict:
    """Record one take from the recording page's commands; the page's record of what became of it."""
    started = await _send(world.context, "start_episode")
    assert started["outcome"] == "ok", started["reason"]
    offer(world.context.coordinator, frames)
    stopped = await _send(world.context, "stop_episode", episode_id=started["snapshot"]["current_episode_id"])
    assert stopped["outcome"] == "ok", stopped["reason"]
    return stopped["snapshot"]["last_result"]


def _exempt_and_unjudged(world: World, take: str) -> None:
    """The take's record and its metadata say it was started exempt, and that no capture check judged it."""
    episode = world.root / take
    manifest = read_manifest(episode.parent / ".recording" / f"{episode.name}.json")
    assert manifest.capture_checks_exempt is True and manifest.capture_quality is None
    assert (manifest.storage_phase, manifest.finalization, manifest.qc_decision) == (
        "FINALIZED",
        "KEEP",
        "SKIPPED",
    )
    attrs = zarr.open_group(str(episode), mode="r").attrs
    assert attrs["capture_qc_exempt"] is True and attrs["capture_qc_decision"] == "SKIPPED"
    assert attrs["domain_checks"] == "SKIPPED" and attrs["quarantined"] is False
    # Nothing of it was set aside or removed.
    assert episode.is_dir() and not (world.root / "_quarantine").exists()


# --- kept and read by the tool, where the same frames from the recording page are not kept -------------------


async def test_a_calibration_take_whose_camera_delivered_too_few_frames_is_kept_and_solved_from(
    station, monkeypatch
):
    world = station
    saved = await _calibration_take(world, CAMERA_TAKE, take_frames(**TOO_FEW_FRAMES))
    assert (saved["phase"], saved["problem"]) == ("saved", None)
    _exempt_and_unjudged(world, saved["take"])
    # The recording page is told the same: kept, and not judged.
    snapshot = world.context.snapshot()
    result = snapshot["last_result"]
    assert (result["outcome"], result["qc_decision"], result["media_removed"]) == ("kept", "SKIPPED", False)
    assert result["location"] == saved["take"] and result["reasons"] == [] and snapshot["saved_count"] == 1
    assert snapshot["pending_takes"] == [] and snapshot["task_text"] == "pour water"
    # The headset tool solves from the take its recording saved: every frame the camera did deliver is there.
    episode = (world.root / saved["take"]).resolve()
    assert CalibrationTake(episode).frame_count(CAMERA_NAME) == 32
    pipeline = Pipeline(monkeypatch)
    started = await world.service.start_solve({**SOLVE, "mode": "intrinsic"})
    assert started["take"] == saved["take"]
    assert (await finished(world))["state"] == "done"
    assert (pipeline.calls[0]["episode"], pipeline.calls[0]["camera"]) == (episode, CAMERA_NAME)


async def test_a_glove_take_in_which_nothing_tracked_moves_is_kept_and_read_by_the_glove_tool(station):
    world = station
    world.calibrate_headset()
    saved = await _calibration_take(world, GLOVE_TAKE, take_frames(**NOTHING_MOVES))
    assert (saved["phase"], saved["problem"], saved["tool"]) == ("saved", None, "glove")
    _exempt_and_unjudged(world, saved["take"])
    assert world.context.snapshot()["last_result"]["outcome"] == "kept"
    # The glove tool means this take, and reads the poses the hands were held in for every picture of it.
    episode = world.service.resolve_take(None, "glove")
    assert episode == (world.root / saved["take"]).resolve()
    take = CalibrationTake(episode)
    times = take.camera_times(CAMERA_NAME)
    head, head_tracked = take.head_poses_at(times)
    assert len(times) == 61 and head_tracked.all() and np.ptp(head, axis=0).max() == 0.0
    hands, hands_tracked = take.hand_poses_at(times)
    assert hands_tracked.all() and all(np.ptp(hands[side], axis=0).max() == 0.0 for side in ("left", "right"))


async def test_the_same_takes_started_from_the_recording_page_are_rejected_and_quarantined(station):
    world = station
    slow = await _page_take(world, take_frames(**TOO_FEW_FRAMES))
    assert (slow["outcome"], slow["qc_decision"], slow["media_removed"]) == ("rejected", "REJECTED_CAMERA", True)
    assert slow["location"] is None and slow["reasons"][0].startswith(f"Camera {CAMERA_NAME} averaged 15.5 fps")
    still = await _page_take(world, take_frames(**NOTHING_MOVES))
    assert (still["outcome"], still["qc_decision"], still["media_removed"]) == (
        "quarantined",
        "FLAGGED_BAD",
        False,
    )
    session = still["episode_id"].split("/")[0]
    assert still["location"] == f"_quarantine/{session}/episode_1"
    assert (world.root / still["location"]).is_dir() and not (world.root / session / "episode_1").exists()
    snapshot = world.context.snapshot()
    assert (snapshot["saved_count"], snapshot["rejected_count"], snapshot["quarantined_count"]) == (0, 1, 1)


async def test_the_exemption_is_the_calibration_takes_alone_and_never_reaches_the_take_after_it(station):
    world = station
    defective = dict(**TOO_FEW_FRAMES, frozen_head=True)
    # A page take, a calibration take and a page take again, of the same frames, in one session.
    first = await _page_take(world, take_frames(**defective))
    saved = await _calibration_take(world, CAMERA_TAKE, take_frames(**defective))
    after = await _page_take(world, take_frames(**defective))
    assert (first["outcome"], saved["phase"], after["outcome"]) == ("rejected", "saved", "rejected")
    _exempt_and_unjudged(world, saved["take"])
    session = world.root / saved["take"].split("/")[0]
    flags = [read_manifest(session / ".recording" / f"episode_{n}.json").capture_checks_exempt for n in range(3)]
    assert flags == [False, True, False]


# --- a take that waits: interrupted, or rejected by the integrity check ----------------------------------------


async def test_an_interrupted_calibration_take_waits_on_the_recording_page_and_is_discarded_there(station):
    world, context = station, station.context
    await world.service.start_recording(CAMERA_TAKE)
    offer(context.coordinator, take_frames()[:90])
    await _lose_capture(context)
    # The tool says so, and where it is resolved; the operator's task text is back in the same look.
    status = await world.service.poll_recording()
    assert (status["phase"], status["take"], status["problem"]) == ("failed", None, TAKE_INTERRUPTED)
    snapshot = context.snapshot()
    assert (snapshot["task_text"], snapshot["episode_phase"]) == ("pour water", "RECOVERY_REQUIRED")
    # The recording page lists it like any interrupted take: it holds Record, and says why it waits.
    result = snapshot["last_result"]
    assert (result["outcome"], result["reasons"]) == (
        "interrupted",
        ["A capture source stopped while the take was recording: capture is not running."],
    )
    (row,) = snapshot["pending_takes"]
    assert (row["episode_id"], row["task"], row["operator"]) == (result["episode_id"], CALIBRATION_TASK, "alex")
    assert (row["current"], row["phase"], row["recoverable"], row["discardable"]) == (True, "WRITING", False, True)
    # What the tools ask before a take is what the page's list says: one take of the open session waits.
    assert interrupted_take(context.coordinator.snapshot().service) is True
    assert [take.current for take in context.coordinator.pending_takes()] == [True]
    # The tools and the page's Record are held by the same take, each in its own sentence.
    await refused(world.service.start_recording(CAMERA_TAKE), 409, INTERRUPTED_TAKE_WAITS)
    await refused(world.service.start_recording(GLOVE_TAKE), 409, INTERRUPTED_TAKE_WAITS)
    record = await _send(context, "start_episode")
    assert (record["outcome"], record["reason"]) == ("rejected", TAKE_WAITS)
    assert context.snapshot()["task_text"] == "pour water"
    # The page's Discard removes it, and only it; the tool records again in the same session.
    before = tree(world.root)
    discarded = await _send(context, "discard_pending", episode_id=row["episode_id"])
    assert (discarded["outcome"], discarded["reason"]) == ("ok", None)
    assert discarded["snapshot"]["pending_takes"] == [] and discarded["snapshot"]["episode_phase"] == "IDLE"
    assert interrupted_take(context.coordinator.snapshot().service) is False
    removed, added, modified = changed(before, tree(world.root))
    session = row["session_id"]
    assert removed and all(path.startswith(f"{session}/episode_0.pending/") for path in removed)
    assert added == set() and modified == {f"{session}/.recording/episode_0.json"}
    saved = await _calibration_take(world, CAMERA_TAKE, take_frames())
    assert (saved["phase"], saved["take"]) == ("saved", f"{session}/episode_1")


async def test_a_calibration_take_recovered_on_the_recording_page_is_finished_exempt_as_it_was_started(
    station, monkeypatch
):
    world, context = station, station.context
    # Finishing the take fails once it was written and sealed: it waits complete, and can be recovered.
    with monkeypatch.context() as patched:
        patched.setattr(native, "check_episode", lambda *a, **k: (_ for _ in ()).throw(_full(world.root)))
        status = await _calibration_take(world, CAMERA_TAKE, take_frames(**TOO_FEW_FRAMES, frozen_head=True))
    assert (status["phase"], status["problem"]) == ("failed", TAKE_INTERRUPTED)
    snapshot = context.snapshot()
    assert snapshot["task_text"] == "pour water"
    (row,) = snapshot["pending_takes"]
    assert (row["current"], row["phase"], row["recoverable"], row["task"]) == (
        True,
        "SEALED",
        True,
        CALIBRATION_TASK,
    )
    assert row["reason"] == FULL and row["recover_note"] == "Recover runs the checks on this take and finishes it."
    # Recover runs the checks, and the take is the exempt one it was started as: kept, where the same frames
    # from the recording page are rejected.
    recovered = await _send(context, "recover_pending", episode_id=row["episode_id"])
    result = recovered["snapshot"]["last_result"]
    assert (recovered["outcome"], result["outcome"], result["qc_decision"]) == ("ok", "kept", "SKIPPED")
    _exempt_and_unjudged(world, result["location"])
    assert recovered["snapshot"]["pending_takes"] == []
    assert (await _calibration_take(world, CAMERA_TAKE, take_frames()))["phase"] == "saved"


async def test_an_interrupted_calibration_take_left_behind_by_a_new_batch_or_a_restart_is_still_listed(tmp_path):
    world = _station(tmp_path)
    context = world.context
    await world.service.start_recording(CAMERA_TAKE)
    offer(context.coordinator, take_frames()[:90])
    await _lose_capture(context)
    assert (await world.service.poll_recording())["problem"] == TAKE_INTERRUPTED
    episode_id = context.snapshot()["pending_takes"][0]["episode_id"]
    # New batch on the recording page leaves it as an earlier session's take, which holds nothing.
    rotated = await _send(context, "new_batch")
    assert rotated["outcome"] == "ok"
    row = _rows(context.snapshot())[episode_id]
    assert (row["current"], row["task"], row["discardable"]) == (False, CALIBRATION_TASK, True)
    # No take of an open session waits any more, so nothing holds the tools: the row is all that is left of it.
    assert interrupted_take(context.coordinator.snapshot().service) is False
    saved = await _calibration_take(world, CAMERA_TAKE, take_frames())
    assert saved["phase"] == "saved" and saved["take"].split("/")[0] != row["session_id"]
    await world.service.aclose()
    await context.coordinator.close(final=True)
    # A backend started over the same recordings lists it too, and its Discard removes it.
    restarted = await _restart(world.root)
    row = _rows(restarted.snapshot())[episode_id]
    assert (row["current"], row["task"], row["phase"]) == (False, CALIBRATION_TASK, "WRITING")
    discarded = await _send(restarted, "discard_pending", episode_id=episode_id)
    assert (discarded["outcome"], discarded["reason"]) == ("ok", None)
    assert discarded["snapshot"]["pending_takes"] == []
    assert discarded["snapshot"]["last_result"]["outcome"] == "discarded"
    await restarted.coordinator.close(final=True)


async def test_a_calibration_take_without_tracking_is_rejected_with_its_data_kept_and_discarded_from_the_page(
    station,
):
    world, context = station, station.context
    pictures = [frame for frame in take_frames() if is_picture(frame)]
    status = await _calibration_take(world, CAMERA_TAKE, pictures)
    said = "The recorded data failed an integrity check: pico_controller: required source has no rows."
    assert (status["phase"], status["take"]) == ("failed", None)
    assert status["problem"] == f"{NO_TRACKING_RECORDED}; {DATA_KEPT}. {said}"
    snapshot = context.snapshot()
    result = snapshot["last_result"]
    assert (result["outcome"], result["qc_decision"], result["reasons"]) == (
        "rejected_data_kept",
        "SKIPPED",
        [said],
    )
    # Its data is where it was recorded, it holds nothing, and the page's Discard is what removes it.
    pending = world.root / result["location"]
    assert pending.name == "episode_0.pending" and pending.is_dir()
    (row,) = snapshot["pending_takes"]
    assert (row["phase"], row["current"], row["recoverable"], row["discardable"]) == (
        "REJECTED",
        False,
        False,
        True,
    )
    assert snapshot["ready_to_record"] is True and snapshot["rejected_count"] == 1
    assert (await _calibration_take(world, CAMERA_TAKE, take_frames()))["phase"] == "saved"
    discarded = await _send(context, "discard_pending", episode_id=row["episode_id"])
    assert (discarded["outcome"], discarded["reason"]) == ("ok", None)
    assert discarded["snapshot"]["pending_takes"] == [] and not pending.exists()


# --- what the tool is told when the recorder will not start --------------------------------------------------


def _no_recorder_text(detail: str, world: World) -> None:
    """A refusal of the tool names no directory, no recorder state and no error of the system."""
    assert str(world.root) not in detail and str(world.root.parent) not in detail
    assert "RECOVERY_REQUIRED" not in detail and "Errno" not in detail and "Error" not in detail


async def test_a_calibration_take_is_refused_in_the_recorders_sentence_while_its_session_marker_is_not_written(
    station, monkeypatch
):
    world, context = station, station.context
    # A beat every 20 ms, counted as missing after 300 ms without one.
    monkeypatch.setattr(episode_layout, "BEAT_SECONDS", 0.02)
    monkeypatch.setattr(episode_layout, "BEAT_WATCH_SECONDS", 0.3)
    # A kept calibration take leaves its session open, idle.
    assert (await _calibration_take(world, CAMERA_TAKE, take_frames()))["phase"] == "saved"
    real_beat, broken = episode_layout.SessionLock.beat, threading.Event()

    def beat(lock):
        if broken.is_set():
            raise RuntimeError("nothing a beat expects")
        real_beat(lock)

    monkeypatch.setattr(episode_layout.SessionLock, "beat", beat)
    broken.set()
    deadline = time.monotonic() + 5.0
    while context.coordinator.readiness()[0]:
        assert time.monotonic() < deadline, "the missing beat was never noticed"
        await asyncio.sleep(0.005)
    # The sentence Record on the recording page is refused with, and no task text was put in the operator's place.
    await refused(world.service.start_recording(CAMERA_TAKE), 409, SESSION_BEAT_STOPPED)
    assert context.snapshot()["not_ready_reason"] == SESSION_BEAT_STOPPED
    assert context.coordinator.snapshot().context.task_text == "pour water"
    broken.clear()
    while not context.coordinator.readiness()[0]:
        assert time.monotonic() < deadline, "the beat never came back"
        await asyncio.sleep(0.005)
    assert (await _calibration_take(world, CAMERA_TAKE, take_frames()))["phase"] == "saved"


async def test_a_calibration_take_the_recorder_refuses_or_fails_to_start_is_told_as_the_page_tells_record(
    station, monkeypatch
):
    world, context = station, station.context
    # A session cannot open while a take marked bad could not be set aside, whoever asks for the take.
    (world.root / "elsewhere").mkdir()
    (world.root / "_quarantine").symlink_to(world.root / "elsewhere")
    said = await refused(world.service.start_recording(CAMERA_TAKE), 409, QUARANTINE_IS_A_LINK)
    _no_recorder_text(said, world)
    record = await _send(context, "start_episode")
    assert (record["outcome"], record["reason"]) == ("rejected", QUARANTINE_IS_A_LINK)
    (world.root / "_quarantine").unlink()
    # A recordings disk with no room left is named, as it is when Record is pressed.
    with monkeypatch.context() as patched:
        patched.setattr(service_module, "write_manifest", lambda *a, **k: (_ for _ in ()).throw(_full(world.root)))
        said = await refused(world.service.start_recording(CAMERA_TAKE), 409, FULL)
    _no_recorder_text(said, world)
    # Each refusal put the operator's task text back, and left nothing started or waiting.
    snapshot = context.snapshot()
    assert (snapshot["task_text"], snapshot["pending_takes"]) == ("pour water", [])
    await refused(world.service.poll_recording(), 404, "no calibration recording has been started")
    assert (await _calibration_take(world, CAMERA_TAKE, take_frames()))["phase"] == "saved"
    assert str(world.root) not in json.dumps(context.snapshot())


async def test_a_tools_take_says_what_it_records_with_and_is_refused_in_the_gates_own_sentence(station):
    world, context = station, station.context
    # The glove tool builds on the head camera's calibration.
    world.calibrate_headset()
    coordinator = context.coordinator
    asked: list[tuple[str, str, frozenset[str] | None]] = []
    held: list[str | None] = ["capture is restarting to load the operator's glove calibration"]

    async def before_take(operator: str, devices: frozenset[str] | None) -> None:
        asked.append(("before_take", operator, devices))

    def gate(operator: str, devices: frozenset[str] | None) -> str | None:
        asked.append(("gate", operator, devices))
        return held[0]

    # As the application wires the gloves: every take says whose it is and what it records with, and is held by
    # what the gate says of that.
    coordinator.before_take, coordinator.operator_gate = before_take, gate
    operator = CAMERA_TAKE["operator"]
    without_gloves = frozenset({"headset", "controller_left", "controller_right"})
    with_gloves = without_gloves | {"glove_left", "glove_right"}
    for request, devices in ((CAMERA_TAKE, without_gloves), (GLOVE_TAKE, with_gloves)):
        asked.clear()
        said = await refused(world.service.start_recording(request), 409, held[0])
        _no_recorder_text(said, world)
        assert asked == [("before_take", operator, devices), ("gate", operator, devices)]
    # Record names no devices: it records with all the station has. It is refused in the same sentence, and
    # the tools' refused takes left the operator's task in place.
    asked.clear()
    record = await _send(context, "start_episode")
    assert (record["outcome"], record["reason"]) == ("rejected", held[0])
    assert asked == [("before_take", "alex", None), ("gate", "alex", None)]
    assert context.snapshot()["task_text"] == "pour water"
    # With nothing held, the tool's take starts, exempt from the capture checks as before.
    held[0] = None
    saved = await _calibration_take(world, CAMERA_TAKE, take_frames(**TOO_FEW_FRAMES))
    assert saved["phase"] == "saved", saved
    _exempt_and_unjudged(world, saved["take"])
