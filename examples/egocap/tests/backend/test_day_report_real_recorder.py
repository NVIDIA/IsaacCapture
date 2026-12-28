# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""End-of-day corrections of sessions a real recorder wrote: the recorder's own lock on a session, a routed
group and the session's routes to it, a take still waiting to be filed, and the modes of the files replaced.

Every session here is recorded by a ``RecordingService`` with one numeric source, so its manifests, route stamps,
lock file and file modes are the recorder's own and not a test's idea of them.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest
import zarr
from fastapi import FastAPI
from fastapi.testclient import TestClient

import recording_service.native_recorder as native_module
import recording_service.recording_service as recorder_module
from egocap.recording.episode_layout import ROUTE_ATTR, route_id
from egocap_web import day_report_routes
from egocap_web.session_locks import SessionLocks
from egocap_web.station_uptime import UptimeLog
from recording_service import (
    Disposition,
    EpisodeResult,
    FieldSpec,
    NumericSample,
    NumericSourceSpec,
    OutputScan,
    QcConfig,
    RecordingService,
    RoutingConfig,
    ServiceConfig,
    StateError,
)

TOKEN = "t" * 43
AUTH = {"X-Control-Token": TOKEN}
#: Takes are routed by the session's studio into a group under that studio's folder.
ROUTED = RoutingConfig(session_studio="Kitchen")
OPEN_IN_A_RECORDER = "this session is open in a recorder; end its batch there before correcting it"
UNSETTLED_TAKE = (
    "an interrupted take of this session must be recovered or discarded first, under Takes waiting for a "
    "decision: where it is filed depends on the labels it was recorded under"
)


def _config(root: Path, routing: RoutingConfig | None = None) -> ServiceConfig:
    return ServiceConfig(
        output_root=root,
        numeric_sources=(NumericSourceSpec("tracker", (FieldSpec("v", "float64"),), "PicoTrackingFrame"),),
        qc=QcConfig(required_sources=("tracker",)),
        routing=routing,
        station_label="Bench A",
    )


async def _take(service: RecordingService, task: str = "Pour water.") -> EpisodeResult:
    episode = await service.start_episode(task, "alex")
    for index in range(5):
        sample = NumericSample("tracker", float(index), float(index), {"v": float(index)})
        service.submit_sample(episode.episode_id, sample)
    return await service.stop_episode(episode.episode_id)


async def _recorded(root: Path, routing: RoutingConfig | None, takes: int = 1) -> tuple[str, Path]:
    """A closed session of kept takes: its id, and the directory its takes are filed in."""
    service = RecordingService(_config(root, routing))
    session = await service.open_session()
    results = [await _take(service) for _ in range(takes)]
    await service.close()
    assert {result.disposition for result in results} == {Disposition.KEPT}
    return session.session_id, results[-1].final_path.parent


def _dies(*args, **kwargs):
    raise OSError("the recorder stopped here")


async def _recorded_with_a_take_left_to_file(
    root: Path, routing: RoutingConfig | None, monkeypatch: pytest.MonkeyPatch, step: str | None = None
) -> tuple[str, Path, str]:
    """A closed session of one kept take and one that was checked, is to be kept, and was interrupted before
    it was filed: its id, where the kept take is, and the waiting take's id. ``step`` is the recorder's step
    the take stopped at, when not the first one that files it."""
    service = RecordingService(_config(root, routing))
    session = await service.open_session()
    kept = await _take(service)
    # What a recorder that stops between the check and the filing leaves: with routing, before the take is
    # given its group; without, before it is published in the session.
    step = step or ("assign_output" if routing is not None else "finalize_episode_dir")
    with monkeypatch.context() as stopped:
        stopped.setattr(native_module if hasattr(native_module, step) else recorder_module, step, _dies)
        waiting = await _take(service)
    await service.close()
    assert waiting.disposition is Disposition.RECOVERY_REQUIRED
    return session.session_id, kept.final_path.parent, waiting.episode_id


async def _recover(root: Path, routing: RoutingConfig | None, session_id: str, episode_id: str) -> EpisodeResult:
    service = RecordingService(_config(root, routing))
    await service.open_session(session_id)
    try:
        return await service.recover_episode(episode_id)
    finally:
        await service.close()


def _client(root: Path) -> TestClient:
    """The report's routes for a backend that has no session of its own open."""
    small = FastAPI()
    small.include_router(day_report_routes.router)
    idle = SimpleNamespace(
        snapshot=lambda: SimpleNamespace(service=None, active_operation=None),
        # The coordinator's own rule for a session no recorder has open, as a reader that looks once: the lock.
        hold_closed_session=lambda session: OutputScan(watch_seconds=0.0).held_closed(session),
    )
    small.state.recording_context = SimpleNamespace(control_token=TOKEN, coordinator=idle)
    small.state.station_service = SimpleNamespace(label=lambda: "Bench A")
    small.state.station_uptime = UptimeLog(root.parent / "station_status")
    small.state.recording_output_root = root
    small.state.session_locks = SessionLocks()
    return TestClient(small)


def _studio(client: TestClient, **body):
    return client.post("/api/day-report/studio", json=body, headers=AUTH)


def _task(client: TestClient, **body):
    return client.post("/api/day-report/correct", json=body, headers=AUTH)


def _tree(root: Path) -> dict[str, tuple[bytes, int]]:
    """Every file under ``root`` with its bytes and its permission bits, by path relative to it."""
    return {
        str(path.relative_to(root)): (path.read_bytes(), stat.S_IMODE(path.stat().st_mode))
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _labels(directory: Path) -> dict:
    return json.loads((directory / "zarr.json").read_text())["attributes"]


def _manifest(root: Path, session_id: str, index: int) -> dict:
    return json.loads((root / session_id / ".recording" / f"episode_{index}.json").read_text())


def _routes(root: Path, session_id: str) -> dict:
    return json.loads((root / session_id / ".recording" / "routes.json").read_text())


# --- the recorder's own lock ----------------------------------------------------------------------------------


async def test_a_session_open_in_another_recorder_is_refused_both_corrections_until_that_recorder_closes_it(
    tmp_path,
):
    root = tmp_path / "recordings"
    # Another recorder on the same output: this backend's own recorder knows nothing of its session.
    other = RecordingService(_config(root))
    session = await other.open_session()
    await _take(other)
    client = _client(root)
    before = _tree(root)
    for refused in (
        _studio(client, session=session.session_id, studio="Pantry"),
        _task(client, session=session.session_id, episodes="0", task="Wash the cup."),
    ):
        assert (refused.status_code, refused.json()) == (400, {"detail": OPEN_IN_A_RECORDER})
    assert _tree(root) == before
    # The recorder still owns its session and records into it; once it closes, both takes are corrected as one.
    assert (await _take(other)).disposition is Disposition.KEPT
    await other.close()
    corrected = _studio(client, session=session.session_id, studio="Pantry")
    assert (corrected.status_code, corrected.json()["updated"]) == (200, ["episode_0", "episode_1"])
    assert {_labels(root / session.session_id / f"episode_{index}")["studio"] for index in (0, 1)} == {"Pantry"}


async def test_no_recorder_opens_a_session_between_a_corrections_checks_and_its_last_write(tmp_path, monkeypatch):
    root = tmp_path / "recordings"
    session_id, group = await _recorded(root, ROUTED)
    client = _client(root)
    second = RecordingService(_config(root, ROUTED))
    loop = asyncio.get_running_loop()
    plan = day_report_routes.plan_session_studio
    answers: list[str] = []

    def planning(target: Path, stored: str):
        # In the correction's worker, after every check answered and before its first write: where a recorder
        # that reopened the session and began a take would have that take refused its group afterwards.
        try:
            asyncio.run_coroutine_threadsafe(second.open_session(session_id), loop).result(30)
        except StateError as refused:
            answers.append(str(refused))
        return plan(target, stored)

    monkeypatch.setattr(day_report_routes, "plan_session_studio", planning)
    reply = await asyncio.to_thread(_studio, client, session=group.relative_to(root).as_posix(), studio="Pantry")
    assert reply.status_code == 200, reply.text
    assert answers == [f"session {session_id!r} is owned by another recorder"]
    # The correction written, the lock is the recorder's to take again.
    await second.open_session(session_id)
    assert (await _take(second)).disposition is Disposition.KEPT
    await second.close()


def test_a_session_no_recorder_ever_locked_is_corrected_without_a_lock_file_being_made_for_it(tmp_path):
    root = tmp_path / "recordings"
    session = root / "session_20260309-081500_abc123"
    (session / ".recording").mkdir(parents=True)
    zarr.open_group(str(session / "episode_0"), mode="w")
    reply = _studio(_client(root), session=session.name, studio="Pantry")
    assert (reply.status_code, reply.json()["updated"]) == (200, ["episode_0"])
    assert sorted(path.name for path in (session / ".recording").iterdir()) == []


# --- a routed group and its session's routes ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("correct", "label", "corrected"),
    [
        (lambda client, group: _studio(client, session=group, studio="Pantry"), "studio", "Pantry"),
        (
            lambda client, group: _task(client, session=group, episodes="0", task="Wash the cup."),
            "task_description",
            "Wash the cup.",
        ),
    ],
    ids=["studio", "task of every take"],
)
async def test_a_take_recorded_after_its_group_was_corrected_is_kept_in_a_fresh_group(
    tmp_path, correct, label, corrected
):
    root = tmp_path / "recordings"
    session_id, group = await _recorded(root, ROUTED)
    name = group.relative_to(root).as_posix()
    assert list(_routes(root, session_id).values()) == [name]
    frozen = _manifest(root, session_id, 0)
    reply = correct(_client(root), name)
    assert reply.status_code == 200, reply.text
    # The session no longer sends takes to the group, whose label says something else now; what the take in
    # it was recorded under, and where it was filed, stay in its own record.
    assert _routes(root, session_id) == {}
    assert _manifest(root, session_id, 0) == frozen
    assert frozen["assignment"] == {"group": name, "slot": 0}

    # The same session reopened, and a take of the same studio and task recorded the same day.
    service = RecordingService(_config(root, ROUTED))
    await service.open_session(session_id)
    later = await _take(service)
    await service.close()
    assert (later.disposition, tuple(later.issues)) == (Disposition.KEPT, ())
    fresh = later.final_path.parent
    assert fresh != group and fresh.parent == group.parent
    assert (_labels(fresh)["studio"], _labels(fresh)["task_description"]) == ("Kitchen", "Pour water.")
    # The corrected group holds the take it held, under its corrected label, and is still that session's.
    assert sorted(path.name for path in group.glob("episode_*")) == ["episode_0"]
    assert _labels(group)[label] == corrected
    assert _labels(group)[ROUTE_ATTR] == route_id(session_id, name)


async def test_a_correction_of_some_takes_of_a_group_leaves_it_the_destination_of_later_takes(tmp_path):
    root = tmp_path / "recordings"
    session_id, group = await _recorded(root, ROUTED, takes=2)
    name = group.relative_to(root).as_posix()
    routes = (root / session_id / ".recording" / "routes.json").read_bytes()
    reply = _task(_client(root), session=name, episodes="0", task="Wash the cup.")
    assert (reply.status_code, reply.json()["updated"]) == (200, ["episode_0"])
    # One take's task is its own: the group still says what its session records under.
    assert (root / session_id / ".recording" / "routes.json").read_bytes() == routes
    assert _labels(group)["task_description"] == "Pour water."
    service = RecordingService(_config(root, ROUTED))
    await service.open_session(session_id)
    later = await _take(service)
    await service.close()
    assert (later.disposition, later.final_path) == (Disposition.KEPT, group / "episode_2")


@pytest.mark.parametrize(
    "correct",
    [
        lambda client, group: _studio(client, session=group, studio="Pantry"),
        lambda client, group: _task(client, session=group, episodes="0", task="Wash the cup."),
    ],
    ids=["studio", "task of every take"],
)
async def test_a_group_whose_session_routes_cannot_be_rewritten_is_refused_with_nothing_changed(
    tmp_path, correct, caplog
):
    root = tmp_path / "recordings"
    session_id, group = await _recorded(root, ROUTED)
    (root / session_id / ".recording" / "routes.json").write_text("not json")
    before = _tree(root)
    refused = correct(_client(root), group.relative_to(root).as_posix())
    assert (refused.status_code, refused.json()) == (
        400,
        {
            "detail": "the session's record of where its takes are filed cannot be rewritten, "
            "so its labels are left as they are"
        },
    )
    assert _tree(root) == before
    assert "The routes of a corrected group's session could not be rewritten" in caplog.text


async def test_a_group_that_outlived_its_session_is_corrected_with_no_session_to_lock_or_to_tell(tmp_path):
    root = tmp_path / "recordings"
    session_id, group = await _recorded(root, ROUTED)
    shutil.rmtree(root / session_id)
    reply = _studio(_client(root), session=group.relative_to(root).as_posix(), studio="Pantry")
    assert (reply.status_code, reply.json()["updated"]) == (200, ["episode_0"])
    # Nothing is made in the place of the session that is gone.
    assert not (root / session_id).exists()
    assert _labels(group)["studio"] == "Pantry"


# --- a take still waiting to be filed -------------------------------------------------------------------------


async def test_a_routed_take_left_to_file_holds_both_corrections_and_is_filed_where_it_belongs_after_them(
    tmp_path, monkeypatch
):
    root = tmp_path / "recordings"
    session_id, group, waiting = await _recorded_with_a_take_left_to_file(root, ROUTED, monkeypatch)
    name = group.relative_to(root).as_posix()
    record = _manifest(root, session_id, 1)
    assert (record["storage_phase"], record["studio"], record["assignment"]) == ("CHECKED", "Kitchen", None)
    client = _client(root)
    before = _tree(root)
    for holder in (name, session_id):
        for refused in (
            _studio(client, session=holder, studio="Pantry"),
            _task(client, session=holder, episodes="0", task="Wash the cup."),
        ):
            assert (refused.status_code, refused.json()) == (400, {"detail": UNSETTLED_TAKE})
    assert _tree(root) == before
    # Refused, the corrections left the group saying what the waiting take was recorded under: it is filed.
    recovered = await _recover(root, ROUTED, session_id, waiting)
    assert (recovered.disposition, recovered.final_path) == (Disposition.KEPT, group / "episode_1")
    # Every take settled, the correction is taken.
    corrected = _studio(client, session=name, studio="Pantry")
    assert (corrected.status_code, corrected.json()["updated"]) == (200, ["episode_0", "episode_1"])


async def test_a_take_left_to_file_with_routing_off_holds_no_correction_and_is_recovered_after_them(
    tmp_path, monkeypatch
):
    root = tmp_path / "recordings"
    session_id, session, waiting = await _recorded_with_a_take_left_to_file(root, None, monkeypatch)
    record = _manifest(root, session_id, 1)
    # Recorded to be filed in its own session, by no label.
    assert (record["storage_phase"], record["studio"], record["assignment"]) == ("CHECKED", None, None)
    client = _client(root)
    task = _task(client, session=session_id, episodes="0", task="Wash the cup.")
    assert (task.status_code, task.json()["updated"]) == (200, ["episode_0"])
    studio = _studio(client, session=session_id, studio="Pantry")
    assert (studio.status_code, studio.json()["updated"]) == (200, ["episode_0"])
    assert _manifest(root, session_id, 1) == record
    recovered = await _recover(root, None, session_id, waiting)
    assert (recovered.disposition, recovered.final_path) == (Disposition.KEPT, session / "episode_1")
    # The recovered take says what it was recorded under; the corrected take says its correction.
    assert _labels(session / "episode_1")["task_description"] == "Pour water."
    assert _labels(session / "episode_0")["task_description"] == "Wash the cup."


@pytest.mark.skipif(os.geteuid() == 0, reason="the administrator can list any directory")
async def test_a_sidecar_that_cannot_be_listed_holds_both_corrections_as_a_take_record_that_cannot_be_read(
    tmp_path, monkeypatch
):
    root = tmp_path / "recordings"
    session_id, group, waiting = await _recorded_with_a_take_left_to_file(root, ROUTED, monkeypatch)
    name = group.relative_to(root).as_posix()
    client = _client(root)
    before = _tree(root)
    sidecar = root / session_id / ".recording"
    sidecar.chmod(0o000)
    try:
        replies = [_studio(client, session=holder, studio="Pantry").json() for holder in (name, session_id)] + [
            _task(client, session=name, episodes="0", task="Wash the cup.").json()
        ]
    finally:
        sidecar.chmod(0o755)
    # Not "no take": a record that cannot be read may be a take waiting for these labels.
    assert (
        replies
        == [{"detail": "a take record of this session cannot be read, so its labels are left as they are"}] * 3
    )
    assert _tree(root) == before
    recovered = await _recover(root, ROUTED, session_id, waiting)
    assert (recovered.disposition, recovered.final_path) == (Disposition.KEPT, group / "episode_1")


# --- what a correction replaces on the disk -------------------------------------------------------------------


async def test_every_file_a_correction_replaces_in_a_recorded_group_keeps_the_mode_it_had(tmp_path):
    root = tmp_path / "recordings"
    session_id, group = await _recorded(root, ROUTED)
    stamp, take, config = group / "zarr.json", group / "episode_0" / "zarr.json", group / "config.yaml"
    # The recorder's route stamp is the owner's alone, as recorded.
    assert stat.S_IMODE(stamp.stat().st_mode) == 0o600
    # Someone made the take's metadata read-only and opened the config to a second account.
    take.chmod(0o440)
    config.chmod(0o644)
    modes = {name: mode for name, (_content, mode) in _tree(root).items()}
    client = _client(root)
    studio = _studio(client, session=group.relative_to(root).as_posix(), studio="Pantry")
    assert (studio.status_code, studio.json()["config_updated"]) == (200, True)
    task = _task(client, session=group.relative_to(root).as_posix(), episodes="0", task="Wash the cup.")
    assert (task.status_code, task.json()["config_updated"]) == (200, True)
    assert (_labels(group)["studio"], _labels(group)["task_description"]) == ("Pantry", "Wash the cup.")
    assert (_labels(group / "episode_0")["studio"], _labels(group / "episode_0")["task_description"]) == (
        "Pantry",
        "Wash the cup.",
    )
    after = {name: mode for name, (_content, mode) in _tree(root).items()}
    assert after == modes
    assert [stat.S_IMODE(path.stat().st_mode) for path in (stamp, take, config)] == [0o600, 0o440, 0o644]


async def test_what_an_interrupted_correction_left_in_a_group_is_removed_by_the_next_and_only_under_its_locks(
    tmp_path,
):
    root = tmp_path / "recordings"
    session_id, group = await _recorded(root, ROUTED)
    name = group.relative_to(root).as_posix()
    # What a correction killed between writing a file's replacement and renaming it leaves beside the file.
    strays = [group / "episode_0" / "zarr.3c9fa0c9.partial", group / ".config.yaml.s2sswa6m.tmp"]
    for stray in strays:
        stray.write_text("half written")
        os.utime(stray, (0, 0))
    # And what a writer this backend's locks do not cover, a time-aligner run by hand, made a moment ago and
    # is about to rename into place.
    live = group / "zarr.0a1b2c3d.partial"
    live.write_text("being written")
    kept = sorted(_tree(root))
    client = _client(root)
    # A correction that is refused removes nothing: the session is another recorder's while it is open.
    holder = RecordingService(_config(root, ROUTED))
    await holder.open_session(session_id)
    refused = _studio(client, session=name, studio="Pantry")
    assert (refused.status_code, refused.json()["detail"]) == (400, OPEN_IN_A_RECORDER)
    assert sorted(_tree(root)) == kept
    await holder.close()
    assert _studio(client, session=name, studio="Pantry").status_code == 200
    # The stray files are gone, every recorded file is still there, and so is the file a minute has not aged.
    assert sorted(_tree(root)) == sorted(set(kept) - {str(stray.relative_to(root)) for stray in strays})
    assert live.read_text() == "being written"


async def test_a_stray_in_a_take_folder_that_is_read_only_is_answered_with_the_take_that_cannot_be_rewritten(
    tmp_path,
):
    root = tmp_path / "recordings"
    session_id, group = await _recorded(root, ROUTED, takes=2)
    name = group.relative_to(root).as_posix()
    stray = group / "episode_1" / ".zarr.json.dead.tmp"
    stray.write_text("half written")
    os.utime(stray, (0, 0))
    client = _client(root)
    (group / "episode_1").chmod(0o555)
    try:
        if os.access(group / "episode_1", os.W_OK):
            pytest.skip("this account writes into a folder whatever its mode")
        before = _tree(root)
        refused = _studio(client, session=name, studio="Larder")
        # The stray cannot be removed from that folder; what is said is what the operator can act on.
        assert (refused.status_code, refused.json()) == (
            400,
            {"detail": "episode_1 cannot be rewritten (its folder is read-only), so nothing was changed"},
        )
        assert _tree(root) == before
    finally:
        (group / "episode_1").chmod(0o755)


# --- the task correction is all or nothing too -----------------------------------------------------------------


@pytest.mark.parametrize("routing", [None, ROUTED], ids=["routing off", "routing on"])
async def test_a_take_the_task_correction_cannot_rewrite_refuses_it_whole_and_every_take_keeps_its_task(
    tmp_path, routing
):
    root = tmp_path / "recordings"
    session_id, holder = await _recorded(root, routing, takes=3)
    name = holder.relative_to(root).as_posix()
    client = _client(root)
    (holder / "episode_1").chmod(0o555)
    try:
        if os.access(holder / "episode_1", os.W_OK):
            pytest.skip("this account writes into a folder whatever its mode")
        before = _tree(root)
        # The same answer on every repeat, and never the first take relabelled and the rest not.
        for _again in range(2):
            refused = _task(client, session=name, episodes="0-2", task="Wash the cup.")
            assert (refused.status_code, refused.json()) == (
                400,
                {"detail": "episode_1 cannot be rewritten (its folder is read-only), so nothing was changed"},
            )
            # Nothing: the takes, the session's own label, and its record of where its takes are filed.
            assert _tree(root) == before
    finally:
        (holder / "episode_1").chmod(0o755)
    assert {_labels(holder / f"episode_{index}")["task_description"] for index in range(3)} == {"Pour water."}
    corrected = _task(client, session=name, episodes="0-2", task="Wash the cup.")
    assert (corrected.status_code, corrected.json()["updated"]) == (200, ["episode_0", "episode_1", "episode_2"])
    assert {_labels(holder / f"episode_{index}")["task_description"] for index in range(3)} == {"Wash the cup."}


async def test_a_task_correction_whose_write_fails_part_way_says_nothing_was_changed_and_nothing_was(
    tmp_path, monkeypatch
):
    import zarr.storage._local as zarr_files

    root = tmp_path / "recordings"
    session_id, group = await _recorded(root, ROUTED, takes=3)
    name = group.relative_to(root).as_posix()
    client = _client(root)
    before = _tree(root)
    real = zarr_files._put
    writes: list[str] = []

    def put(path, value, *args, **kwargs):
        writes.append(str(path))
        # The group's own label and the first take are written; the second take cannot be.
        if len(writes) == 3:
            raise OSError(28, "No space left on device")
        return real(path, value, *args, **kwargs)

    with monkeypatch.context() as full:
        full.setattr(zarr_files, "_put", put)
        failed = _task(client, session=name, episodes="0-2", task="Wash the cup.")
    assert (failed.status_code, failed.json()) == (
        400,
        {
            "detail": "the labels could not all be written; those already written were put back, "
            "so nothing was changed"
        },
    )
    # The disk says what the reply says, the session's route to the group included.
    assert _tree(root) == before
    assert str(root) not in failed.text


# --- a lock file that is not a regular file --------------------------------------------------------------------

LOCK_NOT_A_FILE = "this session's lock is not an ordinary file, so its labels are left as they are"


def _a_link_out(lock: Path, outside: Path) -> None:
    lock.unlink()
    lock.symlink_to(outside)


def _a_second_name(lock: Path, outside: Path) -> None:
    lock.unlink()
    os.link(outside, lock)


def _a_folder(lock: Path, outside: Path) -> None:
    lock.unlink()
    lock.mkdir()


@pytest.mark.parametrize("swap", [_a_link_out, _a_second_name, _a_folder])
async def test_a_session_whose_lock_file_is_no_regular_file_is_refused_and_nothing_is_written_through_it(
    tmp_path, swap
):
    root = tmp_path / "recordings"
    session_id, session = await _recorded(root, None)
    outside = tmp_path / "an_operators_file.txt"
    outside.write_text("something outside the recording output\n")
    swap(session / ".recording" / "session.lock", outside)
    client = _client(root)
    before = _tree(root)
    for refused in (
        _studio(client, session=session_id, studio="Pantry"),
        _task(client, session=session_id, episodes="0", task="Wash the cup."),
    ):
        assert (refused.status_code, refused.json()) == (400, {"detail": LOCK_NOT_A_FILE})
    # Taking a recorder's lock opens its file for writing: here that file is somebody else's.
    assert outside.read_text() == "something outside the recording output\n"
    assert _tree(root) == before


# --- a route is forgotten only when a label really differs -----------------------------------------------------


@pytest.mark.parametrize(
    "correct",
    [
        lambda client, group: _studio(client, session=group, studio="Kitchen"),
        lambda client, group: _task(client, session=group, episodes="0", task="Pour water."),
    ],
    ids=["studio", "task of every take"],
)
async def test_a_correction_to_the_label_a_group_already_has_leaves_it_the_destination_of_later_takes(
    tmp_path, correct
):
    root = tmp_path / "recordings"
    session_id, group = await _recorded(root, ROUTED)
    routes = (root / session_id / ".recording" / "routes.json").read_bytes()
    reply = correct(_client(root), group.relative_to(root).as_posix())
    assert reply.status_code == 200, reply.text
    assert (root / session_id / ".recording" / "routes.json").read_bytes() == routes
    service = RecordingService(_config(root, ROUTED))
    await service.open_session(session_id)
    later = await _take(service)
    await service.close()
    # One group for one studio, task and day, as before the correction that changed nothing.
    assert (later.disposition, later.final_path) == (Disposition.KEPT, group / "episode_1")
    assert sorted(path.name for path in group.parent.iterdir()) == [group.name]


async def test_a_correction_that_fails_and_puts_everything_back_leaves_the_group_a_destination(
    tmp_path, monkeypatch
):
    from egocap.data_processing import update_episode_task_description as relabel

    root = tmp_path / "recordings"
    session_id, group = await _recorded(root, ROUTED)
    client = _client(root)
    before = _tree(root)
    real = relabel._replace_file
    writes: list[Path] = []

    def disk(path: Path, content: bytes) -> None:
        writes.append(path)
        # The take is written; the group's own label cannot be.
        if len(writes) == 2:
            raise OSError(28, "No space left on device")
        real(path, content)

    with monkeypatch.context() as full:
        full.setattr(relabel, "_replace_file", disk)
        failed = _studio(client, session=group.relative_to(root).as_posix(), studio="Pantry")
    assert failed.status_code == 400 and "nothing was changed" in failed.json()["detail"]
    # Nothing was changed, the session's record of where its takes are filed included.
    assert _tree(root) == before
    service = RecordingService(_config(root, ROUTED))
    await service.open_session(session_id)
    later = await _take(service)
    await service.close()
    assert (later.disposition, later.final_path) == (Disposition.KEPT, group / "episode_1")
    assert sorted(path.name for path in group.parent.iterdir()) == [group.name]


async def test_a_route_that_cannot_be_put_back_stays_dropped_so_the_next_take_claims_a_group_of_its_own(
    tmp_path, monkeypatch, caplog
):
    from egocap.data_processing import update_episode_task_description as relabel

    root = tmp_path / "recordings"
    session_id, group = await _recorded(root, ROUTED)
    client = _client(root)
    real = relabel._replace_file
    writes: list[Path] = []

    def disk(path: Path, content: bytes) -> None:
        writes.append(path)
        if len(writes) == 2:
            raise OSError(28, "No space left on device")
        real(path, content)

    def no_room(path: Path, data: object) -> None:
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as full:
        full.setattr(relabel, "_replace_file", disk)
        full.setattr(day_report_routes, "write_json_atomic", no_room)
        failed = _studio(client, session=group.relative_to(root).as_posix(), studio="Pantry")
    assert failed.status_code == 400 and "nothing was changed" in failed.json()["detail"]
    assert "The route of a group whose correction failed could not be put back" in caplog.text
    # The safe side: the group says what it said and merely stops receiving, so no later take is refused.
    assert _routes(root, session_id) == {}
    service = RecordingService(_config(root, ROUTED))
    await service.open_session(session_id)
    later = await _take(service)
    await service.close()
    assert later.disposition is Disposition.KEPT and later.final_path.parent != group


# --- a take that already has its place in the group ------------------------------------------------------------

STILL_TO_BE_FILED = (
    "an interrupted take of this session must be recovered or discarded first, under Takes waiting for a "
    "decision: it is still to be filed in this group"
)


async def test_a_take_that_already_has_its_place_in_a_group_holds_that_groups_corrections_until_it_is_filed(
    tmp_path, monkeypatch
):
    root = tmp_path / "recordings"
    # The recorder stopped after the take was given its place and before it was moved there.
    session_id, group, waiting = await _recorded_with_a_take_left_to_file(
        root, ROUTED, monkeypatch, step="finalize_episode_dir"
    )
    name = group.relative_to(root).as_posix()
    record = _manifest(root, session_id, 1)
    assert (record["storage_phase"], record["assignment"]) == ("CHECKED", {"group": name, "slot": 1})
    client = _client(root)
    before = _tree(root)
    for refused in (
        _studio(client, session=name, studio="Pantry"),
        _task(client, session=name, episodes="0", task="Wash the cup."),
    ):
        assert (refused.status_code, refused.json()) == (400, {"detail": STILL_TO_BE_FILED})
    assert _tree(root) == before
    recovered = await _recover(root, ROUTED, session_id, waiting)
    assert (recovered.disposition, recovered.final_path) == (Disposition.KEPT, group / "episode_1")
    # Filed, it is corrected with the take beside it: the group ends with one studio, not two.
    corrected = _studio(client, session=name, studio="Pantry")
    assert (corrected.status_code, corrected.json()["updated"]) == (200, ["episode_0", "episode_1"])
    assert {_labels(directory)["studio"] for directory in (group, group / "episode_0", group / "episode_1")} == {
        "Pantry"
    }


# --- what the report says of a record it cannot open -----------------------------------------------------------


async def test_the_report_names_a_take_record_it_cannot_open_and_never_its_path(tmp_path):
    root = tmp_path / "recordings"
    session_id, session = await _recorded(root, None)
    record = session / ".recording" / "episode_0.json"
    record.chmod(0o000)
    try:
        if os.access(record, os.R_OK):
            pytest.skip("this account reads a file whatever its mode")
        report = _client(root).get("/api/day-report", headers=AUTH)
    finally:
        record.chmod(0o600)
    assert report.status_code == 200
    (listed,) = report.json()["report"]["sessions"]
    # In the recorder's own fixed words: nothing the system said about the file is repeated.
    assert listed["problems"] == ["episode_0.json: the file cannot be read"]
    assert str(tmp_path) not in report.text and "Permission denied" not in report.text


async def test_the_report_says_in_fixed_words_that_a_sessions_records_cannot_be_listed(tmp_path):
    root = tmp_path / "recordings"
    session_id, session = await _recorded(root, None)
    sidecar = session / ".recording"
    sidecar.chmod(0o300)  # its files can be opened by name, and it cannot be listed
    try:
        if os.access(sidecar, os.R_OK):
            pytest.skip("this account lists a directory whatever its mode")
        report = _client(root).get("/api/day-report", headers=AUTH)
    finally:
        sidecar.chmod(0o755)
    assert report.status_code == 200
    (listed,) = report.json()["report"]["sessions"]
    # One line for the session, and no take of it counted: read as an empty session, a waiting take is missed.
    assert (listed["session_id"], listed["episodes"]) == (session_id, [])
    assert listed["problems"] == ["the take records cannot be listed"]
    assert str(tmp_path) not in report.text and "Permission denied" not in report.text
