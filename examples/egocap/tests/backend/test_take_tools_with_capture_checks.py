# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Looking through a take and writing its corrected copy, against what the recorder made of the take.

Every take here is recorded through the real coordinator and the real recording service, configured by the
application's own factory (see qc_takes.py), so its record, its place and what the capture checks made of it are
a station's own. The take tools run over the real calibration service, which is what names a take for them. A
kept take is listed, looked through and copied. One the checks marked bad is looked through and not copied,
flagged in its session or set apart in quarantine. A take that waits to be recovered or discarded, one rejected
with its data kept and one marked for discard are no takes to these tools, whatever their directory is named.

A copy being written stands aside for a take from the moment the take is asked for: through what is done
before the take, which can last seconds, for the recording page's take and a calibration tool's alike. It goes
on when the take has ended, and at once when the take was refused or held.

The folder a copy is written into, ``<session>_rectified``, is nobody's recorded session: not to the recorder's
scan of the output and its list of takes waiting, not to the end-of-day report, and not to a label correction.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import recording_service.recording_service as service_module
from egocap.calibration.files import HEAD_INTRINSICS
from egocap.calibration.rectify_take import RECORD_NAME
from egocap.recording import episode_layout
from egocap.recording.capture_qc_policy import CaptureQcPolicy, resolve_policy
from egocap.recording.episode_layout import manifest_path, read_manifest, write_manifest
from egocap_web import rectified_copy
from egocap_web.calibration_common import NOT_A_TAKE, TAKE_NOT_FINISHED, CalibrationRefusal
from egocap_web.recording_command import RecordingContext
from egocap_web.rectification_service import planned
from egocap_web.rectified_copy import (
    COPY_OF_FLAGGED,
    COPY_OF_QUARANTINED,
    DONE,
    OUTCOME_UNREADABLE,
    PAUSED,
    RUNNING,
    TAKE_STARTING,
    RectifiedCopyService,
    copy_place,
    recorded_outcome,
)
from egocap_web.take_inspection import TakeInspection
from tests.backend.kept_takes import freeze, write_kept_take
from tests.backend.qc_takes import CAMERA, CAMERA_NAME, is_picture, make_coordinator, offer, take_frames, tree
from tests.backend.test_calibration_service import CAMERA_TAKE, World
from tests.backend.test_day_report_with_takes_waiting import AUTH, _new_batch, _page, _studio, _task
from tests.backend.test_rectified_copy import Held, finished, until
from tests.backend.test_takes_left_behind_wire import _context, _restart, _rows, _send, _take
from tests.recording.unit.calibration_rectify_helpers import camera_matrix, good_record

#: A take the capture checks mark bad: the head never moves.
MARKED_BAD = dict(frozen_head=True)
#: A station that keeps a take marked bad with its session, flagged, where the default sets it apart.
FLAGS = resolve_policy({}, {"guardrails": {"quarantine": False}})
#: Room on the recordings disk that no test here is held for.
ROOMY = 1024**4
SIZE = (CAMERA.width, CAMERA.height)
GEOMETRY = {"output_size_wh": list(SIZE), "balance": 0.0, "fov_scale": 1.0, "allow_border": True, "K": None}
UNUSABLE = (
    "what became of this take cannot be told from its session's record (not a take record); it is neither shown "
    "nor copied"
)


@pytest.fixture(autouse=True)
def recordings_may_be_browsed(monkeypatch):
    # The take tools are held to the recordings browser's switch, which is not what these tests are about.
    monkeypatch.setenv("EGOCAP_RECORDINGS_ENABLED", "1")


class Station(SimpleNamespace):
    """One station: its recorder's commands, where it records, and its two take tools."""

    context: RecordingContext
    world: World
    root: Path
    takes: TakeInspection
    copies: RectifiedCopyService

    def copy_tool(self, rectify) -> RectifiedCopyService:
        """A copy job wired to the recorder as the application wires it, whose copy is ``rectify``'s; it looks
        at the recorder every hundredth of a second."""
        coordinator = self.context.coordinator
        self.copies = RectifiedCopyService(
            host=self.world.service,
            output_root=self.root,
            rectify=rectify,
            watch_seconds=0.01,
            free_bytes=lambda path: ROOMY,
            take_asked=lambda: coordinator.take_asked_for,
        )
        coordinator.on_episode_starting = self.copies.hold_for_a_take
        return self.copies

    def copy_body(self, take: str) -> dict:
        """A copy of ``take`` as the page asks for one, written by the writer that needs no encoder program."""
        return {"take": take, "cameras": {CAMERA_NAME: "ego"}, "geometry": GEOMETRY, "encoder": "opencv_mp4v"}

    def frame_body(self, take: str) -> dict:
        """One frame of ``take`` as recorded, which needs no lens."""
        return {"take": take, "camera": CAMERA_NAME, "frame": 1, "views": ["recorded"], "max_side": 64}

    async def listed(self, folder: str) -> dict[str, bool]:
        """The folders the take tools list under ``folder``, each with whether it is a take to look through."""
        return {entry["name"]: entry["take"] for entry in (await self.takes.takes(folder))["entries"]}

    async def outcomes(self, folder: str) -> dict[str, str | None]:
        """What the listing says became of each folder under ``folder``."""
        return {entry["name"]: entry["outcome"] for entry in (await self.takes.takes(folder))["entries"]}

    async def refused_everywhere(self, take: str, status: int, detail: str) -> None:
        """Describing the take, showing a frame of it and copying it are each refused, in one sentence."""
        for work in (
            self.takes.describe(take),
            self.takes.frame(self.frame_body(take)),
            self.copies.start(self.copy_body(take)),
        ):
            with pytest.raises(CalibrationRefusal) as refused:
                await work
            assert (refused.value.status, refused.value.detail) == (status, detail)


@pytest.fixture
async def station(tmp_path, request):
    """A station whose capture checks are the policy the test names, the application's default otherwise."""
    policy = getattr(request, "param", CaptureQcPolicy())
    coordinator = make_coordinator(tmp_path / "recordings", policy)
    context = _context(coordinator)
    world = World(tmp_path, context=context)
    world.roles["ego"] = CAMERA_NAME
    world.offered = frozenset({CAMERA_NAME})
    context.settle_tools = world.service.settle
    made = Station(
        context=context,
        world=world,
        root=world.root,
        takes=TakeInspection(host=world.service, output_root=world.root, run=planned),
        copies=RectifiedCopyService(
            host=world.service,
            output_root=world.root,
            free_bytes=lambda path: ROOMY,
            take_asked=lambda: coordinator.take_asked_for,
        ),
    )
    coordinator.on_episode_starting = made.copies.hold_for_a_take
    yield made
    await made.copies.aclose()
    await made.takes.aclose()
    await world.service.aclose()
    await coordinator.close(final=True)


def _dies(*args, **kwargs):
    raise OSError("the recorder stopped here")


async def _recorded(station: Station, **frames) -> str:
    """Record one take from the page; where its data is, as takes are named."""
    snapshot = await _take(station.context, take_frames(**frames))
    return snapshot["last_result"]["location"]


def _lens(station: Station, session: str) -> None:
    """Give a session the head camera's lens file, as a session freezes one, for the recorder's small picture."""
    record = good_record(camera=CAMERA_NAME, image_size_wh=list(SIZE), K=camera_matrix(60.0, 32.0, 24.0).tolist())
    freeze(station.root / session, HEAD_INTRINSICS, record)


# --- a kept take -------------------------------------------------------------------------------------------------


async def test_a_kept_take_is_listed_looked_through_and_copied_beside_its_session(station):
    take = await _recorded(station)
    session = take.split("/")[0]
    _lens(station, session)
    assert recorded_outcome(station.root / take, station.root) == "kept"
    assert await station.listed(session) == {"episode_0": True}
    assert await station.outcomes(session) == {"episode_0": "kept"}
    described = await station.takes.describe(take)
    assert described["take"] == take and [row["camera"] for row in described["cameras"]] == [CAMERA_NAME]
    assert described["copy"] == {"name": f"{session}_rectified/episode_0", "exists": False, "problem": None}
    shown = await station.takes.frame(station.frame_body(take))
    assert shown["take"] == take and shown["views"]["recorded"]["jpeg"]
    recorded = tree(station.root / session)
    await station.copies.start(station.copy_body(take))
    await asyncio.wait_for(station.copies._job.task, 60)
    job = station.copies.status()
    assert (job["state"], job["result"]["copy"]) == (DONE, f"{session}_rectified/episode_0"), job
    # The copy holds the corrected video and the record of its correction, and nothing of the session.
    copy = station.root / f"{session}_rectified"
    assert sorted(path.relative_to(copy).as_posix() for path in copy.rglob("*")) == [
        "episode_0",
        f"episode_0/{CAMERA_NAME}.mp4",
        f"episode_0/{RECORD_NAME}",
    ]
    assert tree(station.root / session) == recorded


# --- a take the capture checks marked bad ------------------------------------------------------------------------


@pytest.mark.parametrize("station", [FLAGS], indirect=True)
async def test_a_flagged_take_is_looked_through_and_not_copied(station):
    take = await _recorded(station, **MARKED_BAD)
    session = take.split("/")[0]
    assert station.context.snapshot()["last_result"]["outcome"] == "flagged"
    _lens(station, session)
    assert recorded_outcome(station.root / take, station.root) == "flagged"
    assert await station.listed(session) == {"episode_0": True}
    # The listing says so, and the page names the take by it.
    assert await station.outcomes(session) == {"episode_0": "flagged"}
    described = await station.takes.describe(take)
    # The page shows this sentence where the copy would be asked for.
    assert described["copy"] == {"name": None, "exists": False, "problem": COPY_OF_FLAGGED}
    assert (await station.takes.frame(station.frame_body(take)))["views"]["recorded"]["jpeg"]
    before = tree(station.root)
    with pytest.raises(CalibrationRefusal) as refused:
        await station.copies.start(station.copy_body(take))
    assert (refused.value.status, refused.value.detail) == (409, COPY_OF_FLAGGED)
    assert tree(station.root) == before and not (station.root / f"{session}_rectified").exists()


async def test_a_take_set_apart_in_quarantine_is_looked_through_and_no_copy_lands_beside_it(station):
    take = await _recorded(station, **MARKED_BAD)
    assert station.context.snapshot()["last_result"]["outcome"] == "quarantined"
    quarantine, session, episode = take.split("/")
    assert (quarantine, episode) == ("_quarantine", "episode_0")
    assert recorded_outcome(station.root / take, station.root) == "quarantined"
    assert await station.listed(f"_quarantine/{session}") == {"episode_0": True}
    assert await station.outcomes(f"_quarantine/{session}") == {"episode_0": "quarantined"}
    described = await station.takes.describe(take)
    assert described["copy"] == {"name": None, "exists": False, "problem": COPY_OF_QUARANTINED}
    assert (await station.takes.frame(station.frame_body(take)))["views"]["recorded"]["jpeg"]
    before = tree(station.root)
    with pytest.raises(CalibrationRefusal) as refused:
        await station.copies.start(station.copy_body(take))
    assert (refused.value.status, refused.value.detail) == (409, COPY_OF_QUARANTINED)
    # Nothing was made in the quarantine folder, where the copy of a take named there would have landed.
    assert tree(station.root) == before
    assert sorted(path.name for path in (station.root / "_quarantine").iterdir()) == [session]


@pytest.mark.parametrize("folder", ["_quarantine", "_QUARANTINE"])
def test_no_copy_is_placed_in_the_quarantine_folder_for_a_take_put_there_with_no_record(tmp_path, folder):
    # Whatever the spelling: on a disk that ignores case, another one names the same folder.
    episode = write_kept_take(tmp_path / folder / "session_a" / "episode_0", {CAMERA_NAME: 2})
    assert recorded_outcome(episode, tmp_path) is None
    with pytest.raises(CalibrationRefusal) as refused:
        copy_place(episode, tmp_path)
    assert (refused.value.status, refused.value.detail) == (409, COPY_OF_QUARANTINED)


# --- a take that is not finished ---------------------------------------------------------------------------------


async def test_a_take_that_waits_to_be_recovered_is_no_take_under_its_pending_name(station, monkeypatch):
    kept = await _recorded(station)
    session = kept.split("/")[0]
    with monkeypatch.context() as stopped:
        stopped.setattr(service_module, "finalize_episode_dir", _dies)
        waiting = (await _take(station.context))["last_result"]
    assert waiting["outcome"] == "interrupted" and (station.root / session / "episode_1.pending").is_dir()
    # The recordings browser does not list a take being written or waiting, so neither do the take tools.
    assert await station.listed(session) == {"episode_0": True}
    await station.refused_everywhere(f"{session}/episode_1.pending", 409, TAKE_NOT_FINISHED)
    assert recorded_outcome(station.root / kept, station.root) == "kept"


async def test_a_take_renamed_and_not_yet_recorded_as_finished_is_no_take_until_it_is_recovered(
    station, monkeypatch
):
    kept = await _recorded(station)
    session = kept.split("/")[0]
    finish = service_module.finalize_episode_dir

    def renamed_and_then_stopped(session_path, manifest):
        # The recorder stops between the rename and its record of it: the directory looks finished.
        finish(session_path, manifest)
        raise OSError("the recorder stopped here")

    with monkeypatch.context() as stopped:
        stopped.setattr(service_module, "finalize_episode_dir", renamed_and_then_stopped)
        waiting = (await _take(station.context))["last_result"]
    take = f"{session}/episode_1"
    assert waiting["outcome"] == "interrupted" and (station.root / take / "zarr.json").is_file()
    assert read_manifest(manifest_path(station.root / session, 1)).storage_phase == "CHECKED"
    # By its name it is a finished take; by its session's record it still waits.
    assert await station.listed(session) == {"episode_0": True, "episode_1": False}
    # A folder that is no take is given no outcome: the list is not where a take that waits is resolved.
    assert await station.outcomes(session) == {"episode_0": "kept", "episode_1": None}
    before = tree(station.root)
    await station.refused_everywhere(take, 409, TAKE_NOT_FINISHED)
    assert tree(station.root) == before
    # Recovered on the recording page, it is a kept take like the other.
    recovered = await _send(station.context, "recover_pending", episode_id=waiting["episode_id"])
    assert recovered["snapshot"]["last_result"]["outcome"] == "kept"
    assert await station.listed(session) == {"episode_0": True, "episode_1": True}
    assert (await station.takes.describe(take))["copy"]["problem"] is None


async def test_a_take_rejected_with_its_data_kept_is_no_take(station):
    kept = await _recorded(station)
    session = kept.split("/")[0]
    # No tracking at all: the integrity check rejects the take and keeps its data for whoever resolves it.
    pictures = [frame for frame in take_frames() if is_picture(frame)]
    rejected = (await _take(station.context, pictures))["last_result"]
    assert rejected["outcome"] == "rejected_data_kept" and rejected["location"] == f"{session}/episode_1.pending"
    assert read_manifest(manifest_path(station.root / session, 1)).storage_phase == "REJECTED"
    assert await station.listed(session) == {"episode_0": True}
    await station.refused_everywhere(rejected["location"], 409, TAKE_NOT_FINISHED)
    # Asked by the directory itself, the session's record says what it is.
    with pytest.raises(CalibrationRefusal) as refused:
        recorded_outcome(station.root / rejected["location"], station.root)
    assert (refused.value.status, refused.value.detail) == (404, NOT_A_TAKE)


async def test_a_take_marked_for_discard_is_no_take_while_its_data_is_still_there(station, monkeypatch):
    kept = await _recorded(station)
    session = kept.split("/")[0]
    with monkeypatch.context() as stopped:
        stopped.setattr(service_module, "finalize_episode_dir", _dies)
        waiting = (await _take(station.context))["last_result"]
    # The discard is recorded and its removal fails: the take is marked for discard and its data is there.
    with monkeypatch.context() as failing:
        failing.setattr(
            episode_layout.shutil, "rmtree", lambda *a, **k: (_ for _ in ()).throw(OSError("device error"))
        )
        half = await _send(station.context, "discard_pending", episode_id=waiting["episode_id"])
    assert half["snapshot"]["last_result"]["outcome"] == "interrupted"
    assert waiting["episode_id"] in _rows(half["snapshot"])
    assert read_manifest(manifest_path(station.root / session, 1)).discard_requested
    pending = f"{session}/episode_1.pending"
    assert (station.root / pending).is_dir()
    assert await station.listed(session) == {"episode_0": True}
    await station.refused_everywhere(pending, 409, TAKE_NOT_FINISHED)
    with pytest.raises(CalibrationRefusal) as refused:
        recorded_outcome(station.root / pending, station.root)
    assert (refused.value.status, refused.value.detail) == (409, TAKE_NOT_FINISHED)


# --- a record that cannot say ------------------------------------------------------------------------------------


async def test_a_finished_directory_whose_record_says_it_was_discarded_is_no_take(station):
    take = await _recorded(station)
    session = station.root / take.split("/")[0]
    # A record and a directory that disagree: the record is the recorder's word, and the directory is not shown.
    write_manifest(
        session, dataclasses.replace(read_manifest(manifest_path(session, 0)), storage_phase="DISCARDED")
    )
    assert await station.listed(session.name) == {"episode_0": False}
    await station.refused_everywhere(take, 404, NOT_A_TAKE)


async def test_a_take_whose_record_cannot_be_used_is_neither_shown_nor_copied_and_the_sentence_names_no_path(
    station, monkeypatch, caplog
):
    take = await _recorded(station)
    session = station.root / take.split("/")[0]
    manifest_path(session, 0).write_text("{")
    assert await station.listed(session.name) == {"episode_0": False}
    await station.refused_everywhere(take, 409, UNUSABLE)
    # A record that cannot even be looked up is said too, and its cause is logged, not shown.
    monkeypatch.setattr(rectified_copy, "take_disposition", _dies)
    await station.refused_everywhere(take, 409, OUTCOME_UNREADABLE)
    assert "the recorder stopped here" in caplog.text
    for sentence in (UNUSABLE, OUTCOME_UNREADABLE, COPY_OF_FLAGGED, COPY_OF_QUARANTINED):
        assert str(station.root) not in sentence and "/" not in sentence
    assert json.dumps(await station.listed(session.name)).count(str(station.root)) == 0


# --- the folder of copies is nobody's recorded session ----------------------------------------------------------

NOT_A_SESSION = {"detail": "that directory is not a recorded session"}


async def _copied(station: Station) -> tuple[str, Path]:
    """A kept take with its corrected copy written: the session's name, and the folder of its copies."""
    take = await _recorded(station)
    session = take.split("/")[0]
    _lens(station, session)
    await station.copies.start(station.copy_body(take))
    await asyncio.wait_for(station.copies._job.task, 60)
    assert station.copies.status()["state"] == DONE
    return session, station.root / f"{session}_rectified"


async def test_the_folder_of_copies_is_no_session_to_the_recorders_scan_and_holds_no_take_that_waits(
    station, monkeypatch
):
    session, copies = await _copied(station)
    # A take of the recorded session waits, so the list that is read is not an empty one.
    with monkeypatch.context() as stopped:
        stopped.setattr(service_module, "finalize_episode_dir", _dies)
        waiting = (await _take(station.context))["last_result"]["episode_id"]
    made = tree(copies)
    rows = _rows(await _new_batch(station.context))
    assert list(rows) == [waiting] and rows[waiting]["session_id"] == session
    # A backend started over the same output reads every folder of it anew, and lists the same one take.
    restarted = await _restart(station.root)
    try:
        again = _rows(restarted.snapshot())
        assert list(again) == [waiting] and again[waiting]["session_id"] == session
        # Resolving it touches the session and never the folder of copies.
        discarded = await _send(restarted, "discard_pending", episode_id=waiting)
        assert discarded["snapshot"]["pending_takes"] == []
    finally:
        await restarted.coordinator.close(final=True)
    assert tree(copies) == made


async def test_the_folder_of_copies_is_no_session_to_the_day_report_or_to_a_label_correction(station):
    session, copies = await _copied(station)
    await _new_batch(station.context)
    made = tree(copies)
    client = _page(station.root, station.context)
    report = client.get("/api/day-report", headers=AUTH).json()["report"]
    # One session with one kept take: the copy is counted nowhere.
    assert [entry["session_id"] for entry in report["sessions"]] == [session]
    assert report["totals"]["episodes"] == 1 and report["totals"]["by_disposition"]["kept"]["count"] == 1
    assert copies.name not in json.dumps(report)
    # Named as a session, the folder of copies is refused by both corrections, and nothing in it is written.
    for refused in (
        _studio(client, session=copies.name, studio="Pantry"),
        _task(client, session=copies.name, episodes="0", task="Wash the cup."),
    ):
        assert (refused.status_code, refused.json()) == (400, NOT_A_SESSION)
    # The session itself is corrected, and its copies hold no label to correct: they are as they were written.
    assert _studio(client, session=session, studio="Pantry").json()["updated"] == ["episode_0"]
    assert _task(client, session=session, episodes="0", task="Wash the cup.").json()["updated"] == ["episode_0"]
    assert tree(copies) == made
    # A copy is still found for the corrected take, and no second one is offered in its place.
    described = await station.takes.describe(f"{session}/episode_0")
    assert described["copy"] == {"name": f"{copies.name}/episode_0", "exists": True, "problem": None}


# --- a copy being written stands aside for a take that is asked for ---------------------------------------------

GLOVES_FIRST = "calibrate the gloves for this operator first"


class SlowGloves:
    """What is done before a take, taking as long as the test lets it: the gloves' look-up and a restart of
    capture last seconds at a station. It notes whether the copy was held already as it began."""

    def __init__(self, tool: RectifiedCopyService) -> None:
        self.tool = tool
        self.done = asyncio.Event()
        self.found_held: list[bool] = []

    async def __call__(self, operator, devices) -> None:
        # A station with no copy under way has none to hold.
        self.found_held.append(self.tool.status().get("paused", False))
        await self.done.wait()


async def _copy_under_way(station: Station) -> tuple[str, RectifiedCopyService, Held, SlowGloves]:
    """A kept take whose copy is being written and stands at its second frame, at a station whose takes wait
    for the gloves first."""
    take = await _recorded(station)
    _lens(station, take.split("/")[0])
    held = Held(at=2)
    tool = station.copy_tool(held)
    gloves = SlowGloves(tool)
    station.context.coordinator.before_take = gloves
    await tool.start(station.copy_body(take))
    await held.wait()
    return take, tool, held, gloves


def _ask_for_a_take(station: Station, kind) -> asyncio.Task:
    """Ask for a take from the recording page, or with a calibration tool."""
    if kind == "page":
        return asyncio.ensure_future(_send(station.context, "start_episode"))
    return asyncio.ensure_future(station.world.service.start_recording(kind))


async def _stays_held(tool: RectifiedCopyService, held: Held) -> None:
    """The frame the copy was at is finished, and not one more is handed to the encoder while it is held."""
    held.go.set()
    await until(lambda: tool.status()["frame"] == 2, "the frame under way is finished")
    # Many looks of the watcher pass, each of which could have let the copy go on.
    await asyncio.sleep(0.2)
    status = tool.status()
    assert (status["state"], status["paused"], status["frame"], status["message"]) == (RUNNING, True, 2, PAUSED)


@pytest.mark.parametrize(
    "kind", ["page", CAMERA_TAKE], ids=["the page's take", "a calibration tool's exempt take"]
)
async def test_a_copy_is_held_before_what_is_done_before_a_take_and_goes_on_when_the_take_is_held(station, kind):
    _take_name, tool, held, gloves = await _copy_under_way(station)
    coordinator = station.context.coordinator
    coordinator.operator_gate = lambda operator, devices: GLOVES_FIRST
    asking = _ask_for_a_take(station, kind)
    await until(lambda: gloves.found_held, "the take waits for the gloves")
    # Held as the take was asked for: before the first thing that takes time began.
    assert gloves.found_held == [True] and coordinator.take_asked_for
    # Nothing of the recorder says a take is coming yet, and the copy stays held all the same.
    assert coordinator.snapshot().active_operation is None and station.world.service.take_in_progress() is None
    await _stays_held(tool, held)
    gloves.done.set()
    # The take is held, in the gate's own sentence, and nothing was recorded.
    (answer,) = await asyncio.gather(asking, return_exceptions=True)
    said = answer.detail if isinstance(answer, CalibrationRefusal) else answer["reason"]
    assert GLOVES_FIRST in said and not coordinator.take_asked_for
    assert coordinator.snapshot().service.episode is None
    # Released at the watcher's next look, the copy is written whole.
    job = await finished(tool)
    assert (job["state"], job["paused"]) == (DONE, False)


async def test_a_copy_goes_on_when_the_take_it_was_held_for_is_refused_for_the_station(station, monkeypatch):
    _take_name, tool, held, gloves = await _copy_under_way(station)
    coordinator = station.context.coordinator
    monkeypatch.setattr(coordinator, "_readiness_check", lambda: (False, "camera not selected"))
    asking = _ask_for_a_take(station, "page")
    await until(lambda: gloves.found_held, "the take waits for the gloves")
    assert gloves.found_held == [True]
    await _stays_held(tool, held)
    gloves.done.set()
    refused = await asking
    assert refused["outcome"] == "rejected" and "camera not selected" in refused["reason"]
    job = await finished(tool)
    assert (job["state"], job["paused"]) == (DONE, False)


async def test_a_copy_held_for_a_take_stays_held_while_it_is_recorded_and_goes_on_when_it_has_ended(station):
    _take_name, tool, held, gloves = await _copy_under_way(station)
    coordinator = station.context.coordinator
    asking = _ask_for_a_take(station, "page")
    await until(lambda: gloves.found_held, "the take waits for the gloves")
    await _stays_held(tool, held)
    gloves.done.set()
    started = await asking
    assert started["outcome"] == "ok" and not coordinator.take_asked_for
    # The start is answered and the take is being written: what holds the copy now is the recorder itself.
    await asyncio.sleep(0.2)
    assert tool.status()["paused"] and tool.status()["frame"] == 2
    offer(coordinator, take_frames())
    stopped = await _send(station.context, "stop_episode", episode_id=started["snapshot"]["current_episode_id"])
    assert stopped["snapshot"]["last_result"]["outcome"] == "kept"
    job = await finished(tool)
    assert (job["state"], job["paused"]) == (DONE, False)


async def test_no_copy_is_started_while_a_take_that_was_asked_for_waits_to_start(station):
    take = await _recorded(station)
    _lens(station, take.split("/")[0])
    tool = station.copy_tool(rectified_copy.rectify_episode)
    gloves = SlowGloves(tool)
    coordinator = station.context.coordinator
    coordinator.before_take = gloves
    coordinator.operator_gate = lambda operator, devices: GLOVES_FIRST
    asking = _ask_for_a_take(station, "page")
    await until(lambda: len(gloves.found_held) == 1, "the take waits for the gloves")
    before = tree(station.root)
    with pytest.raises(CalibrationRefusal) as refused:
        await tool.start(station.copy_body(take))
    assert (refused.value.status, refused.value.detail) == (409, TAKE_STARTING)
    assert tree(station.root) == before and tool.status() == {"state": "idle"}
    gloves.done.set()
    assert (await asking)["outcome"] == "rejected"
    # The take came to nothing, so the copy is admitted in a moment, as the sentence said.
    await tool.start(station.copy_body(take))
    assert (await finished(tool))["state"] == DONE
