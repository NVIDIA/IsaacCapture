# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A correction of a recorded session's labels, beside the recorder's own rules for an open session and for a
take that waits.

The end-of-day routes run over the real coordinator and the real recording service, and the takes that wait are
resolved by the recording page's own commands, so "open" and "waits" are here what the page lists and acts on.
Takes are built in the test (see qc_takes.py). Where a refusal must change nothing, the whole output is compared
byte for byte, the session's lock file included.
"""

from __future__ import annotations

import asyncio
import dataclasses
import datetime
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import recording_service.native_recorder as native_module
import recording_service.recording_service as service_module
from egocap.recording import episode_layout
from egocap.recording.episode_layout import ROUTE_ATTR, read_manifest, route_id
from egocap.recording.route import assign_output, claim_quarantine_group
from egocap_web import day_report_routes
from egocap_web.recording_command import RecordingContext
from egocap_web.recording_session import RecordingSessionCoordinator
from egocap_web.session_locks import SessionLocks
from egocap_web.station_uptime import UptimeLog
from recording_service import RoutingConfig
from tests.backend.qc_takes import ALWAYS_READY, STATION, config_factory, is_picture, offer, take_frames
from tests.backend.test_takes_left_behind_wire import TOKEN, _context, _lose_capture, _rows, _send, _take

AUTH = {"X-Control-Token": TOKEN}
#: Takes are routed by the session's studio into a group under that studio's folder.
ROUTED = RoutingConfig(session_studio="Kitchen")
#: How far apart the coordinator's two looks at a beat are here, and how often a recorder beats: the production
#: values are 2.5 s and 1 s.
WATCH, BEAT = 0.25, 0.02
#: A take the capture checks mark bad, which this station sets apart: nothing tracked moves.
NOTHING_MOVES = dict(frozen_head=True, frozen_hands=True)
OPEN_IN_A_RECORDER = "this session is open in a recorder; end its batch there before correcting it"
TAKE_WAITS = (
    "an interrupted take of this session must be recovered or discarded first, under Takes waiting for a "
    "decision: where it is filed depends on the labels it was recorded under"
)
TO_BE_FILED_HERE = (
    "an interrupted take of this session must be recovered or discarded first, under Takes waiting for a "
    "decision: it is still to be filed in this group"
)
COPIED = (
    "a take record in this session's folder was written for another session: the folder was copied or renamed "
    "by hand, so its labels are left as they are"
)


def _factory(root: Path, routed: bool):
    """The application's recording configuration, with takes routed by studio when ``routed``."""
    plain = config_factory(root)
    return (lambda: dataclasses.replace(plain(), routing=ROUTED)) if routed else plain


async def _station(root: Path, *, routed: bool = False, watch: float = WATCH) -> RecordingContext:
    """A backend's recorder over ``root``: the real coordinator, with a task set and its commands. Like a
    backend at its start, it has read the output once."""
    coordinator = RecordingSessionCoordinator(
        _factory(root, routed), queue_capacity=8192, readiness_check=ALWAYS_READY, watch_seconds=watch
    )
    await coordinator.refresh_pending()
    return _context(coordinator)


def _page(root: Path, context: RecordingContext) -> TestClient:
    """The end-of-day routes of the backend whose recorder is ``context``."""
    small = FastAPI()
    small.include_router(day_report_routes.router)
    small.state.recording_context = context
    small.state.station_service = SimpleNamespace(label=lambda: STATION)
    small.state.station_uptime = UptimeLog(root.parent / "station_status")
    small.state.recording_output_root = root
    small.state.session_locks = SessionLocks()
    return TestClient(small)


def _studio(client: TestClient, **body):
    return client.post("/api/day-report/studio", json=body, headers=AUTH)


def _task(client: TestClient, **body):
    return client.post("/api/day-report/correct", json=body, headers=AUTH)


def _files(root: Path) -> dict[str, bytes]:
    """Every file under ``root`` with its bytes, lock files included."""
    return {str(path.relative_to(root)): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def _labels(directory: Path) -> dict:
    return json.loads((directory / "zarr.json").read_text())["attributes"]


def _dies(*args, **kwargs):
    raise OSError("the recorder stopped here")


async def _interrupted(context: RecordingContext, monkeypatch, step: str, frames=None) -> str:
    """Record a take whose recorder stops at ``step``, after its checks: the id of the take left waiting."""
    with monkeypatch.context() as stopped:
        stopped.setattr(native_module if hasattr(native_module, step) else service_module, step, _dies)
        snapshot = await _take(context, frames)
    assert snapshot["last_result"]["outcome"] == "interrupted"
    return snapshot["last_result"]["episode_id"]


async def _new_batch(context: RecordingContext) -> dict:
    """End the batch, which closes the session, and read what it left behind; the page's snapshot."""
    assert (await _send(context, "new_batch"))["outcome"] == "ok"
    await context.coordinator.refresh_pending()
    return context.snapshot()


@pytest.fixture
async def closing():
    """Close every recorder a test made, whatever became of the test."""
    made: list[RecordingContext] = []
    yield made.append
    for context in made:
        await context.coordinator.close(final=True)


# --- a take that waits ---------------------------------------------------------------------------------------


async def test_a_correction_is_held_by_a_take_the_page_lists_and_taken_once_that_take_is_discarded_there(
    tmp_path, closing
):
    root = tmp_path / "out"
    context = await _station(root, routed=True)
    closing(context)
    kept = await _take(context)
    group = Path(kept["last_result"]["location"]).parent.as_posix()
    started = await _send(context, "start_episode")
    waiting = started["snapshot"]["current_episode_id"]
    offer(context.coordinator, take_frames(seconds=1.0))
    await _lose_capture(context)
    session = waiting.split("/")[0]
    assert waiting in _rows(await _new_batch(context))
    record = read_manifest(root / session / ".recording" / "episode_1.json")
    assert (record.storage_phase, record.studio, record.assignment) == ("WRITING", "Kitchen", None)

    client = _page(root, context)
    before = _files(root)
    for holder in (group, session):
        for refused in (
            _studio(client, session=holder, studio="Pantry"),
            _task(client, session=holder, episodes="0", task="Wash the cup."),
        ):
            assert (refused.status_code, refused.json()) == (400, {"detail": TAKE_WAITS})
    # Nothing was written, the session's lock file included: the correction left no sign of a recorder.
    assert _files(root) == before
    # So the take is still listed, and the command the sentence names is taken at once.
    assert waiting in _rows(context.snapshot())
    await context.coordinator.refresh_pending()
    assert waiting in _rows(context.snapshot())
    discarded = await _send(context, "discard_pending", episode_id=waiting)
    assert (discarded["outcome"], discarded["reason"]) == ("ok", None)
    assert discarded["snapshot"]["last_result"]["outcome"] == "discarded"
    assert discarded["snapshot"]["pending_takes"] == []
    # With nothing left waiting the correction is taken.
    corrected = _studio(client, session=group, studio="Pantry")
    assert (corrected.status_code, corrected.json()["updated"]) == (200, ["episode_0"])
    assert _labels(root / group)["studio"] == "Pantry"


async def test_a_take_whose_discard_was_started_and_did_not_finish_still_holds_the_correction(
    tmp_path, closing, monkeypatch
):
    root = tmp_path / "out"
    context = await _station(root, routed=True)
    closing(context)
    kept = await _take(context)
    group = Path(kept["last_result"]["location"]).parent.as_posix()
    waiting = await _interrupted(context, monkeypatch, "assign_output")
    await _new_batch(context)
    with monkeypatch.context() as failing:
        failing.setattr(
            episode_layout.shutil, "rmtree", lambda *a, **k: (_ for _ in ()).throw(OSError("device error"))
        )
        half = await _send(context, "discard_pending", episode_id=waiting)
    assert half["outcome"] == "ok" and half["snapshot"]["last_result"]["outcome"] == "interrupted"
    session = waiting.split("/")[0]
    assert read_manifest(root / session / ".recording" / "episode_1.json").discard_requested
    client = _page(root, context)
    refused = _studio(client, session=group, studio="Pantry")
    assert (refused.status_code, refused.json()) == (400, {"detail": TAKE_WAITS})
    # Discarded again, as its row on the page says, it is gone and the correction is taken.
    again = await _send(context, "discard_pending", episode_id=waiting)
    assert again["outcome"] == "ok" and again["snapshot"]["last_result"]["outcome"] == "discarded"
    assert _studio(client, session=group, studio="Pantry").status_code == 200


async def test_a_correction_of_a_session_whose_waiting_take_it_does_not_concern_leaves_that_take_resolvable(
    tmp_path, closing, monkeypatch
):
    root = tmp_path / "out"
    context = await _station(root)  # routing off: a take is filed in its session, by no label
    closing(context)
    kept = await _take(context)
    session = kept["last_result"]["location"].split("/")[0]
    waiting = await _interrupted(context, monkeypatch, "finalize_episode_dir")
    assert waiting in _rows(await _new_batch(context))
    lock_file = root / session / ".recording" / "session.lock"
    left = lock_file.read_bytes()
    client = _page(root, context)
    corrected = _studio(client, session=session, studio="Pantry")
    assert (corrected.status_code, corrected.json()["updated"]) == (200, ["episode_0"])
    relabelled = _task(client, session=session, episodes="0", task="Wash the cup.")
    assert (relabelled.status_code, relabelled.json()["updated"]) == (200, ["episode_0"])
    # The corrections held the session's lock and wrote no beat: the lock file is as its recorder left it.
    assert lock_file.read_bytes() == left
    # So neither is taken for a recorder that has the session open: the take is listed and recovered at once.
    await context.coordinator.refresh_pending()
    assert waiting in _rows(context.snapshot())
    recovered = await _send(context, "recover_pending", episode_id=waiting)
    assert (recovered["outcome"], recovered["reason"]) == ("ok", None)
    result = recovered["snapshot"]["last_result"]
    assert (result["outcome"], result["location"]) == ("kept", f"{session}/episode_1")


async def test_a_take_rejected_with_its_data_kept_holds_no_correction_and_a_copied_folder_is_left_alone(
    tmp_path, closing
):
    root = tmp_path / "out"
    context = await _station(root, routed=True)
    closing(context)
    kept = await _take(context)
    group = Path(kept["last_result"]["location"]).parent.as_posix()
    # No camera frame: the integrity check rejects the take and leaves its data on disk.
    tracking_only = [frame for frame in take_frames() if not is_picture(frame)]
    rejected = await _take(context, tracking_only)
    assert rejected["last_result"]["outcome"] == "rejected_data_kept"
    session = rejected["last_result"]["episode_id"].split("/")[0]
    # Once its session is closed nothing lists it, and it is never filed: no label waits for it.
    assert (await _new_batch(context))["pending_takes"] == []
    client = _page(root, context)
    corrected = _studio(client, session=group, studio="Pantry")
    assert (corrected.status_code, corrected.json()["updated"]) == (200, ["episode_0"])
    assert (root / session / "episode_1.pending").is_dir()

    # A copy of the session's folder holds records written for the session it is a copy of. Nothing acts on
    # them, a correction included, and the sentence says what the folder is.
    shutil.copytree(root / session, root / f"{session}_copy")
    before = _files(root)
    for refused in (
        _studio(client, session=f"{session}_copy", studio="Larder"),
        _task(client, session=f"{session}_copy", episodes="0", task="Wash the cup."),
    ):
        assert (refused.status_code, refused.json()) == (400, {"detail": COPIED})
    assert _files(root) == before and str(root) not in COPIED


# --- a session a recorder has open ---------------------------------------------------------------------------


async def test_a_session_another_recorder_has_open_is_not_corrected_and_its_beat_is_not_touched(
    tmp_path, closing, monkeypatch
):
    monkeypatch.setattr(episode_layout, "BEAT_SECONDS", 3600.0)
    root = tmp_path / "out"
    theirs, ours = await _station(root), await _station(root)
    closing(theirs), closing(ours)
    kept = await _take(theirs)
    session = kept["last_result"]["location"].split("/")[0]
    client = _page(root, ours)
    before = _files(root)
    for refused in (
        _studio(client, session=session, studio="Pantry"),
        _task(client, session=session, episodes="0", task="Wash the cup."),
    ):
        assert (refused.status_code, refused.json()) == (400, {"detail": OPEN_IN_A_RECORDER})
    # The recorder's own beat is still the last thing written to its lock file.
    assert _files(root) == before
    assert (await _take(theirs))["last_result"]["outcome"] == "kept"
    assert (await _send(theirs, "new_batch"))["outcome"] == "ok"
    await asyncio.sleep(WATCH)
    corrected = _studio(client, session=session, studio="Pantry")
    # Its beat changed since this backend last looked, so it is judged again after a watch time at rest.
    if corrected.status_code == 400:
        assert corrected.json() == {"detail": OPEN_IN_A_RECORDER}
        await asyncio.sleep(WATCH)
        corrected = _studio(client, session=session, studio="Pantry")
    assert (corrected.status_code, corrected.json()["updated"]) == (200, ["episode_0", "episode_1"])


async def test_where_the_lock_does_not_reach_a_session_that_beats_is_not_corrected(tmp_path, closing, monkeypatch):
    monkeypatch.setattr(episode_layout, "BEAT_SECONDS", BEAT)
    root = tmp_path / "out"
    # This backend is running before the other machine opens its session, so it has not looked at it yet.
    ours = await _station(root)
    closing(ours)
    theirs = await _station(root)  # on another machine that shares the recordings
    closing(theirs)
    kept = await _take(theirs)
    session = kept["last_result"]["location"].split("/")[0]
    client = _page(root, ours)
    labels = _labels(root / session / "episode_0")
    with monkeypatch.context() as shared_disk:
        # A lock taken on one machine is not seen on the other: every lock is granted.
        shared_disk.setattr(episode_layout.fcntl, "flock", lambda *_: None)
        started = asyncio.get_running_loop().time()
        refused = _studio(client, session=session, studio="Pantry")
        waited = asyncio.get_running_loop().time() - started
    assert (refused.status_code, refused.json()) == (400, {"detail": OPEN_IN_A_RECORDER})
    # Told by its beat, between two looks a watch time apart; nothing was written.
    assert waited >= WATCH and _labels(root / session / "episode_0") == labels
    assert (await _take(theirs))["last_result"]["outcome"] == "kept"


async def test_the_first_correction_of_a_session_this_backend_has_not_watched_waits_for_its_second_look(
    tmp_path, closing, monkeypatch
):
    root = tmp_path / "out"
    recorded = await _station(root, watch=0.0)
    closing(recorded)
    kept = await _take(recorded)
    session = kept["last_result"]["location"].split("/")[0]
    await recorded.coordinator.close(final=True)
    # A backend started later looks at the session for the first time as it starts.
    loop = asyncio.get_running_loop()
    first_look = loop.time()
    ours = await _station(root)
    closing(ours)
    client = _page(root, ours)
    # What each look at the session answered: whether it is at rest, and how long until a look can tell.
    looks: list[tuple[bool | None, float]] = []
    scan = ours.coordinator._output_scan
    judge = scan.judge
    monkeypatch.setattr(scan, "judge", lambda path: looks.append(judge(path)) or looks[-1])
    assert _studio(client, session=session, studio="Pantry").status_code == 200
    # The correction was made on a second look, a watch time after the first or later.
    (asked, wait), second = looks
    assert asked is None and 0 < wait <= WATCH and second == (True, 0.0)
    assert loop.time() - first_look >= WATCH
    assert _task(client, session=session, episodes="0", task="Wash the cup.").status_code == 200
    # Watched and at rest from then on, the next correction waits for nothing: one look answers.
    assert looks[2:] == [(True, 0.0)]


# --- where each take ends ------------------------------------------------------------------------------------


async def test_a_quarantined_take_a_corrected_group_and_a_recovered_take_each_end_where_they_belong(
    tmp_path, closing, monkeypatch
):
    root = tmp_path / "out"
    context = await _station(root, routed=True)
    closing(context)
    kept = await _take(context)
    group = Path(kept["last_result"]["location"]).parent.as_posix()
    bad = await _take(context, take_frames(**NOTHING_MOVES))
    session = bad["last_result"]["episode_id"].split("/")[0]
    assert (bad["last_result"]["outcome"], bad["last_result"]["location"]) == (
        "quarantined",
        f"_quarantine/{session}/episode_1",
    )
    waiting = await _interrupted(context, monkeypatch, "assign_output")
    await _new_batch(context)
    client = _page(root, context)
    assert _studio(client, session=group, studio="Pantry").json() == {"detail": TAKE_WAITS}
    # Recovered from the page, the waiting take is filed in the group it was recorded for, in the next slot.
    recovered = await _send(context, "recover_pending", episode_id=waiting)
    assert recovered["outcome"] == "ok", recovered["reason"]
    result = recovered["snapshot"]["last_result"]
    assert (result["outcome"], result["location"]) == ("kept", f"{group}/episode_1")
    # Corrected, the group says the new studio, keeps its folder and stops being a destination; the quarantine
    # folder and the take in it are as they were.
    quarantine = root / "_quarantine" / session
    set_apart = _files(quarantine)
    corrected = _studio(client, session=group, studio="Pantry")
    assert (corrected.status_code, corrected.json()["updated"]) == (200, ["episode_0", "episode_1"])
    assert _labels(root / group)["studio"] == "Pantry" and (root / group / "episode_1").is_dir()
    assert json.loads((root / session / ".recording" / "routes.json").read_text()) == {}
    assert _files(quarantine) == set_apart
    # The report lists each take where it is, with the studio that place says.
    report = client.get("/api/day-report", headers=AUTH).json()["report"]
    (listed,) = [entry for entry in report["sessions"] if entry["session_id"] == session]
    assert [(take["disposition"], take["location"], take["studio"]) for take in listed["episodes"]] == [
        ("kept", f"{group}/episode_0", "Pantry"),
        ("quarantined", f"_quarantine/{session}/episode_1", "Kitchen"),
        ("kept", f"{group}/episode_1", "Pantry"),
    ]
    # What a recorder that reopens the session does for its next takes: a kept take claims a group of its own,
    # since the corrected one no longer says what the take is recorded under, and a take marked bad joins the
    # one already set apart, in the folder the session claimed before its routes were rewritten.
    later = datetime.datetime.now() + datetime.timedelta(minutes=1)
    fresh, slot = assign_output(root / session, session, "Kitchen", "pour water", "alex", [], later)
    assert fresh != group and slot == 0 and _labels(root / fresh)[ROUTE_ATTR] == route_id(session, fresh)
    assert claim_quarantine_group(root / session, session) == quarantine and _files(quarantine) == set_apart


async def test_a_take_still_to_be_set_apart_holds_a_correction_of_its_sessions_quarantine_folder(
    tmp_path, closing, monkeypatch
):
    root = tmp_path / "out"
    context = await _station(root)  # routing off
    closing(context)
    bad = await _take(context, take_frames(**NOTHING_MOVES))
    session = bad["last_result"]["episode_id"].split("/")[0]
    folder = f"_quarantine/{session}"
    assert bad["last_result"]["location"] == f"{folder}/episode_0"
    waiting = await _interrupted(context, monkeypatch, "finalize_episode_dir", take_frames(**NOTHING_MOVES))
    assert read_manifest(root / session / ".recording" / "episode_1.json").finalization == "QUARANTINE"
    await _new_batch(context)
    client = _page(root, context)
    before = _files(root)
    refused = _studio(client, session=folder, studio="Pantry")
    assert (refused.status_code, refused.json()) == (400, {"detail": TO_BE_FILED_HERE})
    assert _files(root) == before
    recovered = await _send(context, "recover_pending", episode_id=waiting)
    assert recovered["snapshot"]["last_result"]["location"] == f"{folder}/episode_1"
    corrected = _studio(client, session=folder, studio="Pantry")
    assert (corrected.status_code, corrected.json()["updated"]) == (200, ["episode_0", "episode_1"])
