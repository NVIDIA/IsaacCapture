# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""End-of-day routes: today's report, saving it, and a task correction that stays inside the recording output."""

from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
import zarr
from fastapi import FastAPI
from fastapi.testclient import TestClient

from egocap.data_processing import update_episode_task_description as relabel
from egocap.data_processing.update_episode_task_description import (
    update_episode_task_description,
    update_session_studio,
)
from egocap.eod import eod_studio_session_move
from egocap.recording.episode_layout import ROUTE_ATTR, EpisodeManifest, manifest_path, route_id, write_manifest
from egocap.recording.route import assign_output
from egocap_web import day_report_routes
from egocap_web.session_locks import ALIGNER, SessionLocks
from egocap_web.station_uptime import DOWN, READY, RECORDING, UptimeLog
from recording_service import OutputScan, RecordingPhase

TOKEN = "t" * 43
AUTH = {"X-Control-Token": TOKEN}
TODAY = datetime.date.today().isoformat()
SESSION = f"session_{TODAY.replace('-', '')}-081500_abc123"


class _Recorder:
    """The recording facts a test can change: the open session and the take being written."""

    def __init__(self, root: Path):
        self.root = root
        self.session_id: str | None = None
        self.episode_id: str | None = None
        self.operation: str | None = None
        self.interrupted = False
        # The coordinator's own rule for a session no recorder has open, as a reader that looks once: the lock.
        self.hold_closed_session = lambda session: OutputScan(watch_seconds=0.0).held_closed(session)

    def snapshot(self):
        if self.session_id is None:
            return SimpleNamespace(service=None, active_operation=self.operation)
        episode = SimpleNamespace(episode_id=self.episode_id) if self.episode_id is not None else None
        session = SimpleNamespace(session_id=self.session_id, session_path=self.root / self.session_id)
        if episode is None:
            phase = RecordingPhase.IDLE
        else:
            phase = RecordingPhase.RECOVERY_REQUIRED if self.interrupted else RecordingPhase.RECORDING
        return SimpleNamespace(
            service=SimpleNamespace(session=session, episode=episode, phase=phase),
            active_operation=self.operation,
        )


def _client(tmp_path: Path, ready: bool = True) -> tuple[TestClient, _Recorder]:
    small = FastAPI()
    small.include_router(day_report_routes.router)
    recorder = _Recorder(tmp_path)
    if ready:
        small.state.recording_context = SimpleNamespace(control_token=TOKEN, coordinator=recorder)
        small.state.station_service = SimpleNamespace(label=lambda: "Bench A")
        small.state.station_uptime = UptimeLog(tmp_path / "station_status")
        small.state.recording_output_root = tmp_path
        small.state.session_locks = SessionLocks()
    return TestClient(small), recorder


def _manifest(
    index: int, phase: str, *, session: str = SESSION, duration: float = 10.0, **fields
) -> EpisodeManifest:
    return EpisodeManifest(
        session_id=session,
        episode_id=f"{session}/episode_{index}",
        episode_index=index,
        config_digest="digest",
        task="Pour water.",
        operator="alex",
        sources=[],
        pending_path=f"episode_{index}.pending",
        final_path=f"episode_{index}",
        storage_phase=phase,
        duration_seconds=duration,
        **fields,
    )


def _session(
    root: Path, name: str = SESSION, station: str = "Bench A", takes: tuple[EpisodeManifest, ...] = ()
) -> Path:
    """A recorder session with real Zarr episode groups for its finalized takes."""
    session = root / name
    (session / ".recording").mkdir(parents=True)
    (session / "config.yaml").write_text(f"meta:\n  egocap_station_name: {station}\n")
    for manifest in takes:
        write_manifest(session, manifest)
        if manifest.storage_phase == "FINALIZED":
            group = zarr.open_group(str(session / manifest.final_path), mode="w")
            group.attrs.update(
                {"recorded_at": f"{TODAY}; 08-20-00", "episode_duration": manifest.duration_seconds}
            )
    return session


def _capture(*results):
    """A stored capture report: (name, outcome, issue, measurements) per check."""
    failed = [issue for _name, outcome, issue, _measured in results if outcome != "PASSED"]
    return {
        "outcome": "FAILED" if failed else "PASSED",
        "issues": failed,
        "warnings": [],
        "check_results": [
            {"name": name, "outcome": outcome, "issues": [issue], "measurements": measured}
            for name, outcome, issue, measured in results
        ],
    }


def test_each_take_of_the_day_carries_the_reason_as_the_operator_reads_it(tmp_path):
    passed = {"outcome": "PASSED", "issues": [], "warnings": [], "check_results": []}
    frozen = (
        "sustained_freeze:manus_glove/left_hand_pose",
        "FAILED",
        "manus_glove/left_hand_pose: no motion for 1.80s (limit 1.0s, eps 1e-06)",
        {"longest_still_s": 1.8, "limit_s": 1.0},
    )
    slow = (
        "camera_min_fps:head_human_camera",
        "FAILED",
        "head_human_camera: 15.50 fps average is below 0.86 x 30.0 = 25.80",
        {"fps": 15.5, "minimum_fps": 25.8, "expected_fps": 30.0},
    )
    _session(
        tmp_path,
        takes=(
            _manifest(
                0,
                "QUARANTINED",
                quality=passed,
                capture_quality=_capture(frozen),
                qc_decision="FLAGGED_BAD",
                finalization="QUARANTINE",
            ),
            _manifest(
                1,
                "REJECTED",
                quality=passed,
                capture_quality=_capture(slow),
                qc_decision="REJECTED_CAMERA",
                finalization="REMOVE",
            ),
            _manifest(2, "WRITING", issues=[f"write failed: [Errno 28] No space left on device: '{tmp_path}/x'"]),
        ),
    )
    client, _recorder = _client(tmp_path)
    body = client.get("/api/day-report", headers=AUTH).json()
    report = body["report"]
    assert report["totals"]["by_disposition"]["quarantined"] == {"count": 1, "seconds": 10.0}
    quarantined, rejected, pending = report["sessions"][0]["episodes"]
    assert (quarantined["disposition"], quarantined["location"]) == (
        "quarantined",
        f"_quarantine/{SESSION}/episode_0",
    )
    assert quarantined["reasons"] == [
        "The left glove did not move for 1.8 s (limit 1 s). Check the glove's battery and connection."
    ]
    assert quarantined["media_removed"] is False
    assert (rejected["disposition"], rejected["media_removed"]) == ("rejected", True)
    assert rejected["reasons"] == [
        "Camera head_human_camera averaged 15.5 fps, below the minimum of 25.8 fps (0.86 of 30 fps). "
        "Check the camera's cable and the load on this PC, then record the take again."
    ]
    # A recorder note can name a directory; the day's summary sends the sentence for its kind instead.
    assert pending["disposition"] == "pending"
    assert pending["reasons"] == pending["issues"] == ["Writing the take to disk failed; see the backend log."]
    assert str(tmp_path) not in json.dumps(report["sessions"][0]["episodes"])


def _day(root: Path) -> Path:
    return _session(
        root,
        takes=(
            _manifest(0, "FINALIZED", duration=12.5),
            _manifest(1, "FINALIZED", duration=8.0, qc_decision="FLAGGED_BAD"),
            _manifest(2, "REJECTED", duration=3.0),
            _manifest(3, "SEALED", duration=4.0),
        ),
    )


def _settled_day(root: Path) -> Path:
    """The same day once its interrupted take has been discarded: every take is settled, so the session's
    labels can be corrected."""
    return _session(
        root,
        takes=(
            _manifest(0, "FINALIZED", duration=12.5),
            _manifest(1, "FINALIZED", duration=8.0, qc_decision="FLAGGED_BAD"),
            _manifest(2, "REJECTED", duration=3.0),
            _manifest(3, "DISCARDED", duration=4.0),
        ),
    )


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/api/day-report"),
        ("post", "/api/day-report/save"),
        ("post", "/api/day-report/correct"),
        ("post", "/api/day-report/studio"),
    ],
)
def test_every_route_needs_the_application_and_the_token(tmp_path, method, path):
    starting, _ = _client(tmp_path, ready=False)
    assert getattr(starting, method)(path).status_code == 503
    client, _ = _client(tmp_path)
    body = {} if method == "get" else {"json": {}}
    assert getattr(client, method)(path, **body).status_code == 403
    assert getattr(client, method)(path, headers={"X-Control-Token": "wrong"}, **body).status_code == 403


def test_the_report_shows_todays_takes_for_the_station_in_use_with_its_observed_time(tmp_path):
    client, recorder = _client(tmp_path)
    _day(tmp_path)
    other = f"session_{TODAY.replace('-', '')}-090000_def456"
    _session(tmp_path, other, station="Cart B", takes=(_manifest(0, "FINALIZED", session=other),))
    uptime = client.app.state.station_uptime
    uptime.observe("Bench A", RECORDING, None)
    uptime.observe("Bench A", DOWN, "Headset: disconnected")
    uptime.set_notes("Bench A", "left glove battery")
    body = client.get("/api/day-report", headers=AUTH).json()
    report = body["report"]
    assert (report["date"], report["station"], body["today"], body["station_in_use"]) == (
        TODAY,
        "Bench A",
        TODAY,
        "Bench A",
    )
    assert {name: entry["count"] for name, entry in report["totals"]["by_disposition"].items()} == {
        "kept": 1,
        "flagged": 1,
        "quarantined": 0,
        "rejected": 1,
        "discarded": 0,
        "pending": 1,
        "recording": 0,
    }
    # Another station's session is not this station's day.
    assert report["totals"]["seconds"] == 27.5 and [s["session_id"] for s in report["sessions"]] == [SESSION]
    assert (body["uptime"]["state"], body["uptime"]["reason"], body["uptime"]["notes"]) == (
        DOWN,
        "Headset: disconnected",
        "left glove battery",
    )
    # The take being written now is "recording", not an interrupted one.
    recorder.session_id, recorder.episode_id = SESSION, f"{SESSION}/episode_3"
    live = client.get("/api/day-report", headers=AUTH).json()["report"]
    assert live["sessions"][0]["episodes"][3]["disposition"] == "recording"
    # Once that take is interrupted nothing is writing it: it waits to be recovered or discarded.
    recorder.interrupted = True
    waiting = client.get("/api/day-report", headers=AUTH).json()["report"]
    assert waiting["sessions"][0]["episodes"][3]["disposition"] == "pending"
    # The report is always today's for the station in use: it takes no day and no station.
    same = client.get("/api/day-report", params={"date": "2020-01-01", "station": "*"}, headers=AUTH).json()
    assert (same["report"]["date"], same["report"]["station"]) == (TODAY, "Bench A")


def test_takes_recorded_before_a_rename_are_still_the_stations_day(tmp_path):
    client, _ = _client(tmp_path)
    _session(tmp_path, station="Bnech A", takes=(_manifest(0, "FINALIZED"),))
    uptime = client.app.state.station_uptime
    uptime.observe("Bnech A", RECORDING, None)
    uptime.rename("Bnech A", "Bench A")
    report = client.get("/api/day-report", headers=AUTH).json()["report"]
    assert (report["station"], report["stations"], report["totals"]["episodes"]) == (
        "Bench A",
        ["Bench A", "Bnech A"],
        1,
    )


def test_saving_writes_the_report_and_brings_the_daily_log_up_to_date(tmp_path):
    client, _ = _client(tmp_path)
    _day(tmp_path)
    uptime = client.app.state.station_uptime
    uptime.observe("Bench A", RECORDING, None)
    uptime.observe("Bench A", READY, None)
    uptime.set_notes("Bench A", "left glove battery")
    assert uptime.report_saved("Bench A") is False
    saved = client.post("/api/day-report/save", json={}, headers=AUTH).json()["saved"]
    assert saved == {"report": f"bench_a_{TODAY}_report.json", "activity_log": f"bench_a_{TODAY}_activity.json"}
    assert uptime.report_saved("Bench A") is True
    status_dir = tmp_path / "station_status"
    report = json.loads((status_dir / saved["report"]).read_text())
    assert report["report"]["totals"]["episodes"] == 4 and report["uptime"]["notes"] == "left glove battery"
    assert datetime.datetime.fromisoformat(report["generated_at"]).date().isoformat() == TODAY
    log = json.loads((status_dir / saved["activity_log"]).read_text())
    assert (log["data_seconds"], log["valid_seconds"]) == (27.5, 12.5)  # everything recorded, and kept unflagged
    assert sorted(path.name for path in status_dir.iterdir()) == [
        f"{TODAY}_timeline.json",
        saved["activity_log"],
        saved["report"],
    ]


def test_a_report_that_cannot_be_written_is_a_503(tmp_path, monkeypatch):
    client, _ = _client(tmp_path)

    def refuse(self, station, report):
        raise OSError("disk full")

    monkeypatch.setattr(UptimeLog, "save_report", refuse)
    assert client.post("/api/day-report/save", json={}, headers=AUTH).status_code == 503


def _correct(client: TestClient, **body):
    return client.post("/api/day-report/correct", json=body, headers=AUTH)


def test_a_correction_rewrites_the_task_of_the_named_takes_and_shows_in_the_report(tmp_path):
    client, _ = _client(tmp_path)
    session = _settled_day(tmp_path)
    response = _correct(client, session=SESSION, episodes="0-2", task=" Place the cup on the shelf. ")
    assert response.status_code == 200, response.text
    assert response.json() == {
        "session": SESSION,
        "updated": ["episode_0", "episode_1"],
        "missing": ["episode_2"],
        "config_updated": True,
    }
    meta = yaml.safe_load((session / "config.yaml").read_text())["meta"]
    assert (meta["task_description"], meta["egocap_station_name"]) == ("Place the cup on the shelf.", "Bench A")
    tasks = [
        e["task"] for e in client.get("/api/day-report", headers=AUTH).json()["report"]["sessions"][0]["episodes"]
    ]
    assert tasks == ["Place the cup on the shelf."] * 2 + ["Pour water."] * 2
    # Correcting one of the two finalized takes leaves the session's own task as it was.
    _correct(client, session=SESSION, episodes="1", task="Wipe the table.")
    assert yaml.safe_load((session / "config.yaml").read_text())["meta"]["task_description"] == (
        "Place the cup on the shelf."
    )


@pytest.mark.parametrize(
    ("session", "reason"),
    [
        ("../elsewhere", "the session is outside the recording output"),
        ("/etc", "the session is outside the recording output"),
        ("", "session must be a path under the recording output"),
        (7, "session must be a path under the recording output"),
        (".", "the session is outside the recording output"),
        ("link_out", "the session is outside the recording output"),
        (".egocap", "that directory is not a recorded session"),
        (f"{SESSION}/.recording", "that directory is not a recorded session"),
        ("session_missing", "that directory is not a recorded session"),
        # Inside the output but not a session: an episode, the status folder, a studio folder.
        (f"{SESSION}/episode_0", "that directory is not a recorded session"),
        ("station_status", "that directory is not a recorded session"),
        ("Kitchen", "that directory is not a recorded session"),
        ("Kitchen/2026-03-09-08-15-00/episode_0", "that directory is not a recorded session"),
        # A group is known by the recording service's stamp, not by being a Zarr group two levels down.
        ("Kitchen/unstamped", "that directory is not a recorded session"),
        # A stamp that names no session would make the recording output itself the owner.
        ("Kitchen/nameless", "that directory is not a recorded session"),
        # A time-aligned copy, or an episode of one, is only ever corrected with its session.
        (f"{SESSION}_aligned", "that directory is not a recorded session"),
        (f"{SESSION}_aligned/episode_0", "that directory is not a recorded session"),
        ("Kitchen/2026-03-09-08-15-00_aligned", "that directory is not a recorded session"),
        # Values the filesystem will not even look up.
        ("a\x00b", "that directory is not a recorded session"),
        ("a" * 300, "that directory is not a recorded session"),
        ("a/" * 4000, "that directory is not a recorded session"),
    ],
)
def test_a_correction_of_anything_but_a_recorded_session_inside_the_output_is_refused(tmp_path, session, reason):
    root = tmp_path / "recordings"
    root.mkdir()
    client, _ = _client(root)
    _day(root)
    (root / ".egocap").mkdir()
    (root / "station_status").mkdir()
    stamp = {ROUTE_ATTR: route_id(SESSION, "Kitchen/2026-03-09-08-15-00")}
    routed = zarr.open_group(str(root / "Kitchen" / "2026-03-09-08-15-00"), mode="w", attributes=stamp)
    routed.create_group("episode_0")
    zarr.open_group(str(root / "Kitchen" / "unstamped"), mode="w").create_group("episode_0")
    nameless = {ROUTE_ATTR: route_id("", "Kitchen/nameless")}
    zarr.open_group(str(root / "Kitchen" / "nameless"), mode="w", attributes=nameless).create_group("episode_0")
    # Derived copies carry their source's attributes, the stamp included.
    for copy in (f"{SESSION}_aligned", "Kitchen/2026-03-09-08-15-00_aligned"):
        zarr.open_group(str(root / copy), mode="w", attributes=stamp).create_group("episode_0", attributes=stamp)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    os.symlink(outside, root / "link_out")
    before = sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*"))
    refused = _correct(client, session=session, episodes="0", task="x")
    assert (refused.status_code, refused.json()["detail"]) == (400, reason)
    # Nothing was created anywhere, inside the output or out of it.
    assert sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*")) == before


def test_an_aligned_copy_that_leads_out_of_the_output_refuses_the_correction(tmp_path):
    root = tmp_path / "recordings"
    root.mkdir()
    client, _ = _client(root)
    _day(root)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    os.symlink(outside, root / f"{SESSION}_aligned")
    refused = _correct(client, session=SESSION, episodes="0", task="x")
    assert (refused.status_code, refused.json()["detail"]) == (
        400,
        "the session's aligned copy is outside the recording output",
    )
    assert list(outside.iterdir()) == []


def test_a_correction_is_refused_for_the_session_being_recorded(tmp_path):
    client, recorder = _client(tmp_path)
    _settled_day(tmp_path)
    recorder.session_id = SESSION
    open_session = _correct(client, session=SESSION, episodes="0", task="x")
    assert (open_session.status_code, open_session.json()["detail"]) == (
        400,
        "this session is still open for recording; start a new batch first",
    )
    # A routed group stamped as the open session's is the same recording.
    group = tmp_path / "Kitchen" / "2026-03-09-08-15-00"
    stamped = zarr.open_group(str(group), mode="w")
    stamped.attrs[ROUTE_ATTR] = route_id(SESSION, "Kitchen/2026-03-09-08-15-00")
    stamped.create_group("episode_0")
    held = _correct(client, session="Kitchen/2026-03-09-08-15-00", episodes="0", task="x")
    assert "still open for recording" in held.json()["detail"]
    # Another session is not held by it, but nothing is corrected while a take is being written.
    other = f"session_{TODAY.replace('-', '')}-090000_def456"
    _session(tmp_path, other, takes=(_manifest(0, "FINALIZED", session=other),))
    assert _correct(client, session=other, episodes="0", task="x").status_code == 200
    for episode, operation in ((f"{SESSION}/episode_3", None), (None, "STOPPING")):
        recorder.episode_id, recorder.operation = episode, operation
        busy = _correct(client, session=other, episodes="0", task="x")
        assert (busy.status_code, busy.json()["detail"]) == (
            400,
            "finish or discard the current take before correcting a session",
        )
    recorder.session_id, recorder.episode_id, recorder.operation = None, None, None
    assert _correct(client, session=SESSION, episodes="0", task="x").status_code == 200
    assert _correct(client, session="Kitchen/2026-03-09-08-15-00", episodes="0", task="x").status_code == 200


def test_a_group_whose_stamp_cannot_be_read_is_not_taken_for_the_open_session(tmp_path):
    client, recorder = _client(tmp_path)
    recorder.session_id = SESSION  # open, but its directory was never created
    group = tmp_path / "Kitchen" / "2026-03-09-08-15-00"
    group.mkdir(parents=True)
    (group / "zarr.json").write_text("not json")
    refused = _correct(client, session="Kitchen/2026-03-09-08-15-00", episodes="0", task="x")
    assert (refused.status_code, refused.json()["detail"]) == (400, "that directory is not a recorded session")
    assert (group / "zarr.json").read_text() == "not json"
    # A stamp of the wrong shape is no stamp either.
    (group / "zarr.json").write_text(json.dumps({"attributes": {ROUTE_ATTR: 7}}))
    assert _correct(client, session="Kitchen/2026-03-09-08-15-00", episodes="0", task="x").status_code == 400


def test_a_group_of_another_session_is_corrected_while_the_open_one_has_no_directory_yet(tmp_path):
    client, recorder = _client(tmp_path)
    recorder.session_id = SESSION  # open, but its directory was never created
    other = f"session_{TODAY.replace('-', '')}-090000_def456"
    stamp = {ROUTE_ATTR: route_id(other, "Kitchen/2026-03-09-09-00-00")}
    group = zarr.open_group(str(tmp_path / "Kitchen" / "2026-03-09-09-00-00"), mode="w", attributes=stamp)
    group.create_group("episode_0")
    corrected = _correct(client, session="Kitchen/2026-03-09-09-00-00", episodes="0", task="x")
    assert (corrected.status_code, corrected.json()["updated"]) == (200, ["episode_0"])


def test_metadata_that_cannot_be_rewritten_is_refused_without_naming_a_path(tmp_path, caplog):
    client, _ = _client(tmp_path)
    session = _settled_day(tmp_path)
    (session / "zarr.json").write_text("not json")
    refused = _correct(client, session=SESSION, episodes="0", task="x")
    assert (refused.status_code, refused.json()["detail"]) == (400, "the session's metadata could not be updated")
    assert "A task correction could not be written" in caplog.text


def test_an_interrupted_take_holds_only_its_own_session(tmp_path):
    client, recorder = _client(tmp_path)
    _day(tmp_path)
    other = f"session_{TODAY.replace('-', '')}-090000_def456"
    _session(tmp_path, other, takes=(_manifest(0, "FINALIZED", session=other),))
    recorder.session_id, recorder.episode_id, recorder.interrupted = SESSION, f"{SESSION}/episode_3", True
    # Nothing is being written, so another session can be corrected; the interrupted take's own is still open.
    assert _correct(client, session=other, episodes="0", task="x").status_code == 200
    held = _correct(client, session=SESSION, episodes="0", task="x")
    assert (held.status_code, held.json()["detail"]) == (
        400,
        "this session is still open for recording; start a new batch first",
    )


def test_a_correction_waits_while_a_take_of_that_session_is_being_time_aligned(tmp_path):
    client, _ = _client(tmp_path)
    session = _settled_day(tmp_path)
    other = f"session_{TODAY.replace('-', '')}-090000_def456"
    _session(tmp_path, other, takes=(_manifest(0, "FINALIZED", session=other),))
    locks = client.app.state.session_locks
    # The aligner holds the session while it copies a take's labels and until the copy is published.
    assert locks.acquire(session.resolve(), ALIGNER) is None
    before = (session / "config.yaml").read_text()
    busy = _correct(client, session=SESSION, episodes="0", task="x")
    assert (busy.status_code, busy.json()["detail"]) == (
        400,
        "time alignment of this take is still running; try again in a moment",
    )
    assert (session / "config.yaml").read_text() == before
    assert _correct(client, session=other, episodes="0", task="x").status_code == 200
    locks.release(session.resolve())
    assert _correct(client, session=SESSION, episodes="0", task="x").status_code == 200


def test_a_correction_holds_its_session_from_its_first_write_to_its_last(tmp_path, monkeypatch):
    client, _ = _client(tmp_path)
    session = _settled_day(tmp_path)
    locks = client.app.state.session_locks
    update = day_report_routes.update_episode_task_description
    during: list[tuple[str | None, int]] = []

    def writing(target, episodes, **keywords):
        # What the aligner, and a second correction, find while this one is between its files.
        second = _correct(client, session=SESSION, episodes="0", task="other")
        during.append((locks.acquire(target, ALIGNER), second.status_code))
        return update(target, episodes, **keywords)

    monkeypatch.setattr(day_report_routes, "update_episode_task_description", writing)
    first = _correct(client, session=SESSION, episodes="0", task="Wash the cup.")
    assert first.status_code == 200 and during == [("correction", 400)]
    assert zarr.open_group(str(session / "episode_0"), mode="r").attrs["task_description"] == "Wash the cup."
    # Let go when it ends, however it ends.
    assert locks.acquire(session.resolve(), ALIGNER) is None
    locks.release(session.resolve())

    def failing(target, episodes, **keywords):
        raise OSError("disk full")

    monkeypatch.setattr(day_report_routes, "update_episode_task_description", failing)
    assert _correct(client, session=SESSION, episodes="0", task="x").status_code == 400
    assert locks.acquire(session.resolve(), ALIGNER) is None


def test_two_corrections_of_one_session_never_interleave(tmp_path, monkeypatch):
    client, _ = _client(tmp_path)
    _settled_day(tmp_path)
    update = day_report_routes.update_episode_task_description
    replies: list[tuple[int, str]] = []

    def writing(target, episodes, **keywords):
        second = _correct(client, session=SESSION, episodes="0", task="second")
        replies.append((second.status_code, second.json()["detail"]))
        return update(target, episodes, **keywords)

    monkeypatch.setattr(day_report_routes, "update_episode_task_description", writing)
    assert _correct(client, session=SESSION, episodes="0", task="first").status_code == 200
    assert replies == [(400, "another correction of this session is still being written; try again in a moment")]


def test_a_correction_needs_the_session_locks_the_application_sets(tmp_path):
    client, _ = _client(tmp_path)
    _day(tmp_path)
    del client.app.state.session_locks
    assert _correct(client, session=SESSION, episodes="0", task="x").status_code == 503


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"task": "   "}, "task must be text of 1 to 1000 characters"),
        ({"task": 7}, "task must be text of 1 to 1000 characters"),
        ({"task": "x" * 1001}, "task must be text of 1 to 1000 characters"),
        ({"episodes": "all"}, "episodes: expected 'N' or 'M-N'"),
        ({"episodes": 3}, "episodes must be a take or a range, such as 3 or 2-7"),
        ({"episodes": "0-" + "9" * 40}, "episodes must be a take or a range, such as 3 or 2-7"),
        ({"episodes": "0-3000000000"}, "episodes: a range covers at most 10000 episodes"),
    ],
)
def test_an_invalid_correction_is_refused_with_the_reason_and_changes_nothing(tmp_path, change, reason):
    client, _ = _client(tmp_path)
    session = _settled_day(tmp_path)
    before = (session / "config.yaml").read_text()
    refused = _correct(client, **{"session": SESSION, "episodes": "0", "task": "x", **change})
    assert refused.status_code == 400 and reason in refused.json()["detail"]
    assert (session / "config.yaml").read_text() == before


def test_a_correction_never_moves_a_session_and_ignores_fields_it_does_not_take(tmp_path):
    client, _ = _client(tmp_path)
    session = _settled_day(tmp_path)
    response = _correct(client, session=SESSION, episodes="0", task="x", studio="..", relocate=True)
    assert response.status_code == 200 and response.json()["session"] == SESSION
    assert session.is_dir() and "studio" not in yaml.safe_load((session / "config.yaml").read_text())["meta"]


def test_manifests_are_not_touched_by_a_correction(tmp_path):
    client, _ = _client(tmp_path)
    session = _settled_day(tmp_path)
    before = manifest_path(session, 0).read_text()
    assert _correct(client, session=SESSION, episodes="0", task="Place the cup.").status_code == 200
    assert manifest_path(session, 0).read_text() == before


def test_a_correction_never_gives_a_session_a_root_group_it_did_not_have(tmp_path):
    client, _ = _client(tmp_path)
    session = _settled_day(tmp_path)
    response = _correct(client, session=SESSION, episodes="0", task="Place the cup on the shelf.")
    assert response.status_code == 200 and response.json()["updated"] == ["episode_0"]
    assert not (session / "zarr.json").exists()


def test_a_session_with_no_finalized_take_is_left_exactly_as_it_was(tmp_path):
    client, _ = _client(tmp_path)
    _session(tmp_path, takes=(_manifest(0, "DISCARDED"),))
    before = sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*"))
    response = _correct(client, session=SESSION, episodes="0", task="x")
    assert response.status_code == 200
    assert (response.json()["updated"], response.json()["missing"]) == ([], ["episode_0"])
    assert sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*")) == before


def test_a_session_holding_a_linked_episode_is_refused_and_the_link_is_not_followed(tmp_path):
    root = tmp_path / "recordings"
    root.mkdir()
    client, _ = _client(root)
    session = _day(root)
    outside = tmp_path / "elsewhere"
    group = zarr.open_group(str(outside), mode="w")
    group.attrs["task_description"] = "untouched"
    os.symlink(outside, session / "episode_7")
    refused = _correct(client, session=SESSION, episodes="7", task="x")
    assert (refused.status_code, refused.json()["detail"]) == (
        400,
        "the session holds a linked episode and cannot be corrected here",
    )
    assert zarr.open_group(str(outside), mode="r").attrs["task_description"] == "untouched"


def test_the_recording_state_is_read_on_the_event_loop_not_in_the_worker(tmp_path):
    import threading

    client, recorder = _client(tmp_path)
    _settled_day(tmp_path)
    readers: list[str] = []
    real = recorder.snapshot

    def snapshot():
        readers.append(threading.current_thread().name)
        return real()

    recorder.snapshot = snapshot
    assert _correct(client, session=SESSION, episodes="0", task="x").status_code == 200
    assert client.get("/api/day-report", headers=AUTH).status_code == 200
    assert client.post("/api/day-report/save", json={}, headers=AUTH).status_code == 200
    assert len(readers) == 3 and not any("asyncio_" in name for name in readers)


def test_a_take_record_that_cannot_be_read_is_reported_by_file_name_never_by_directory(tmp_path):
    client, _recorder = _client(tmp_path)
    session = _session(tmp_path, takes=(_manifest(0, "FINALIZED"),))
    good = json.loads(manifest_path(session, 0).read_text())
    (session / ".recording" / "episode_1.json").write_text(json.dumps({**good, "schema_version": 99}))
    (session / ".recording" / "episode_2.json").write_text("{ not json")
    body = client.get("/api/day-report", headers=AUTH)
    (only,) = body.json()["report"]["sessions"]
    assert only["problems"][0] == "episode_1.json: unsupported manifest schema_version 99"
    # What is not a record is called that: no text of the JSON parser or the interpreter, no class name.
    assert only["problems"][1] == "episode_2.json: not a take record"
    assert str(tmp_path) not in body.text


def test_a_folder_of_the_output_that_cannot_be_read_does_not_cost_the_day_its_report(tmp_path, monkeypatch):
    client, _recorder = _client(tmp_path)
    _session(tmp_path, takes=(_manifest(0, "FINALIZED"),))
    (tmp_path / "lost+found").mkdir()
    real_is_dir = Path.is_dir

    def is_dir(self):
        if "lost+found" in self.parts:
            raise PermissionError(13, "Permission denied", str(self))
        return real_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", is_dir)
    response = client.get("/api/day-report", headers=AUTH)
    assert response.status_code == 200
    assert [s["session_id"] for s in response.json()["report"]["sessions"]] == [SESSION]


# --- a take that is not settled holds both corrections ----------------------------------------------------------


def _tree(root: Path) -> dict[str, bytes]:
    """Every file under ``root`` with its bytes, by path relative to it."""
    return {str(path.relative_to(root)): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def _studio(client: TestClient, **body):
    return client.post("/api/day-report/studio", json=body, headers=AUTH)


#: The labels a routed take's manifest freezes, and when the take was recorded.
FROZEN = {"studio": "Kitchen", "task": "Pour water.", "operator": "alex"}
RECORDED = datetime.datetime.combine(datetime.date.today(), datetime.time(8, 20))


def _routed_day(root: Path) -> tuple[Path, str]:
    """A routed session: one take kept and filed in its studio's group, and one that was checked and is to be
    kept but was interrupted before it was filed. Returns the session and the group the first take is in."""
    filed = _manifest(0, "FINALIZED", studio="Kitchen")
    waiting = _manifest(1, "CHECKED", studio="Kitchen", finalization="KEEP")
    session = _session(root, takes=(waiting,))
    group, slot = assign_output(session, SESSION, **FROZEN, reserved=[], now=RECORDED)
    filed.assignment = {"group": group, "slot": slot}
    write_manifest(session, filed)
    episode = zarr.open_group(str(root / group / f"episode_{slot}"), mode="w")
    episode.attrs.update(
        {"recorded_at": f"{TODAY}; 08-20-00", "studio": "Kitchen", "task_description": "Pour water."}
    )
    return session, group


def _file_the_waiting_take(session: Path, group: str) -> tuple[str, int]:
    """What the recording service does when the waiting take is recovered: file it by its frozen labels."""
    return assign_output(session, SESSION, **FROZEN, reserved=[(group, 0)], now=RECORDED)


@pytest.mark.parametrize(
    ("label", "library_correction", "asked"),
    [
        (
            "task",
            lambda group_dir: update_episode_task_description(group_dir, "0", task_description="Wash the cup."),
            lambda client, group: _correct(client, session=group, episodes="0", task="Wash the cup."),
        ),
        (
            "studio",
            lambda group_dir: update_session_studio(group_dir, "Pantry"),
            lambda client, group: _studio(client, session=group, studio="Pantry"),
        ),
    ],
)
def test_a_correction_would_strand_a_take_still_to_be_filed_so_it_is_refused_until_that_take_is_settled(
    tmp_path, label, library_correction, asked
):
    import shutil

    root = tmp_path / "recordings"
    root.mkdir()
    client, _ = _client(root)
    session, group = _routed_day(root)
    # Uncorrected, the waiting take is filed in the group of its studio and task, in the next slot.
    assert _file_the_waiting_take(session, group) == (group, 1)

    # What the correction did before it was held: on a copy of the day, the same rewrite of the group's label
    # makes the recording service refuse to file the waiting take, by the values its manifest froze.
    unguarded = tmp_path / "unguarded"
    shutil.copytree(root, unguarded)
    library_correction(unguarded / group)
    with pytest.raises(PermissionError, match="holds .* in .*, not 'Pour water.' in 'Kitchen'"):
        _file_the_waiting_take(unguarded / SESSION, group)

    # Through the page's route the correction is refused, of the group and of the session alike, nothing is
    # written, and the waiting take can still be filed.
    before = _tree(root)
    for holder in (group, SESSION):
        refused = asked(client, holder)
        assert (refused.status_code, refused.json()["detail"]) == (
            400,
            "an interrupted take of this session must be recovered or discarded first, under Takes waiting for "
            "a decision: where it is filed depends on the labels it was recorded under",
        )
    assert _tree(root) == before
    assert _file_the_waiting_take(session, group) == (group, 1)

    # Once the take is settled (here discarded) the same correction is taken.
    write_manifest(session, _manifest(1, "DISCARDED", studio="Kitchen"))
    assert asked(client, group).status_code == 200, label


@pytest.mark.parametrize("phase", ["WRITING", "SEALED", "CHECKED"])
def test_a_routed_take_in_any_unsettled_phase_holds_both_corrections_of_its_session(tmp_path, phase):
    client, _ = _client(tmp_path)
    # Recorded to be routed by its studio, and not given its place yet: where it goes depends on the labels.
    waiting = _manifest(1, phase, studio="Kitchen")
    session = _session(tmp_path, takes=(_manifest(0, "FINALIZED"), waiting))
    before = _tree(tmp_path)
    for refused in (
        _correct(client, session=SESSION, episodes="0", task="x"),
        _studio(client, session=SESSION, studio="Pantry"),
    ):
        assert refused.status_code == 400 and refused.json()["detail"] == day_report_routes.UNSETTLED_TAKE
    assert _tree(tmp_path) == before
    # The lock is given back when the correction is refused under it.
    assert client.app.state.session_locks.acquire(session.resolve(), ALIGNER) is None


@pytest.mark.parametrize(
    "unsettled",
    [
        # Recorded with routing off: it is filed where it was recorded, by no label.
        {},
        # Routed, and its place was frozen before it was interrupted: recovery files it there, by no label.
        {"studio": "Kitchen", "assignment": {"group": "Kitchen/2026-03-09-08-15-00", "slot": 1}},
    ],
    ids=["routing off", "place already given"],
)
@pytest.mark.parametrize("phase", ["WRITING", "SEALED", "CHECKED"])
def test_an_unsettled_take_whose_filing_depends_on_no_label_holds_no_correction(tmp_path, phase, unsettled):
    client, _ = _client(tmp_path)
    session = _session(tmp_path, takes=(_manifest(0, "FINALIZED"), _manifest(1, phase, **unsettled)))
    record = manifest_path(session, 1).read_bytes()
    task = _correct(client, session=SESSION, episodes="0", task="Wash the cup.")
    assert (task.status_code, task.json()["updated"]) == (200, ["episode_0"])
    studio = _studio(client, session=SESSION, studio="Pantry")
    assert (studio.status_code, studio.json()["updated"]) == (200, ["episode_0"])
    # The waiting take's record is the recorder's: it says what it said, for the recovery to read.
    assert manifest_path(session, 1).read_bytes() == record


def test_a_take_record_that_cannot_be_read_holds_both_corrections_since_it_may_be_a_waiting_take(tmp_path):
    client, _ = _client(tmp_path)
    session = _session(tmp_path, takes=(_manifest(0, "FINALIZED"),))
    (session / ".recording" / "episode_1.json").write_text("not json")
    before = _tree(tmp_path)
    for refused in (
        _correct(client, session=SESSION, episodes="0", task="x"),
        _studio(client, session=SESSION, studio="Pantry"),
    ):
        assert (refused.status_code, refused.json()["detail"]) == (
            400,
            "a take record of this session cannot be read, so its labels are left as they are",
        )
    assert _tree(tmp_path) == before


def test_a_routed_group_is_held_by_the_session_its_stamp_names_and_by_no_other(tmp_path):
    client, _ = _client(tmp_path)
    _session(tmp_path, takes=(_manifest(0, "FINALIZED"), _manifest(1, "SEALED", studio="Kitchen")))
    other = f"session_{TODAY.replace('-', '')}-090000_def456"
    _session(tmp_path, other, takes=(_manifest(0, "FINALIZED", session=other),))
    for owner, group in ((SESSION, "Kitchen/2026-03-09-08-15-00"), (other, "Kitchen/2026-03-09-09-00-00")):
        stamp = {ROUTE_ATTR: route_id(owner, group)}
        zarr.open_group(str(tmp_path / group), mode="w", attributes=stamp).create_group("episode_0")
    held = _studio(client, session="Kitchen/2026-03-09-08-15-00", studio="Pantry")
    assert (held.status_code, held.json()["detail"]) == (400, day_report_routes.UNSETTLED_TAKE)
    assert _studio(client, session="Kitchen/2026-03-09-09-00-00", studio="Pantry").status_code == 200


# --- a studio correction in place ------------------------------------------------------------------------------


def test_a_studio_correction_relabels_the_session_where_it_lies_and_shows_in_the_report(tmp_path):
    client, _ = _client(tmp_path)
    session = _settled_day(tmp_path)
    (session / "episode_0" / "head_camera.mp4").write_bytes(b"recorded video")

    def studios() -> list[str | None]:
        report = client.get("/api/day-report", headers=AUTH).json()["report"]
        return [episode["studio"] for episode in report["sessions"][0]["episodes"]]

    assert studios() == [None, None, None, None]
    before = _tree(tmp_path)
    response = _studio(client, session=SESSION, studio="  living room ")
    assert response.status_code == 200, response.text
    assert response.json() == {
        "session": SESSION,
        "studio": "living_room",
        "updated": ["episode_0", "episode_1"],
        "config_updated": True,
    }
    after = _tree(tmp_path)
    # No file was added, removed or moved; only the session's config and its two episodes' metadata changed.
    assert sorted(after) == sorted(before)
    assert sorted(name for name in after if after[name] != before[name]) == [
        f"{SESSION}/config.yaml",
        f"{SESSION}/episode_0/zarr.json",
        f"{SESSION}/episode_1/zarr.json",
    ]
    meta = yaml.safe_load((session / "config.yaml").read_text())["meta"]
    assert meta == {"egocap_station_name": "Bench A", "studio": "living_room"}
    # Every take of the session is reported under its studio now; its tasks are what they were.
    assert studios() == ["living_room"] * 4
    report = client.get("/api/day-report", headers=AUTH).json()["report"]
    assert {e["task"] for e in report["sessions"][0]["episodes"]} == {"Pour water."}
    assert not (session / "zarr.json").exists()


def test_a_studio_correction_of_a_routed_group_changes_its_label_and_never_its_folder(tmp_path, monkeypatch):
    def moved(*args, **kwargs):
        raise AssertionError("a recording-service session must never be relocated")

    # Whatever the correction does, the legacy move is not part of it.
    monkeypatch.setattr(eod_studio_session_move, "relocate_session_to_canonical_studio", moved)
    monkeypatch.setattr(
        "egocap.data_processing.update_episode_task_description.relocate_session_to_canonical_studio", moved
    )
    root = tmp_path / "recordings"
    root.mkdir()
    client, _ = _client(root)
    session, group = _routed_day(root)
    write_manifest(session, _manifest(1, "DISCARDED", studio="Kitchen"))
    manifests = {path.name: path.read_bytes() for path in (session / ".recording").glob("episode_*.json")}
    before = _tree(root)
    response = _studio(client, session=group, studio="Pantry", relocate=True, task="ignored")
    assert response.status_code == 200, response.text
    assert response.json() == {
        "session": group,
        "studio": "Pantry",
        "updated": ["episode_0"],
        "config_updated": False,
    }
    after = _tree(root)
    # The group is where it was recorded, under the studio folder it was recorded in; nothing new exists.
    assert sorted(after) == sorted(before) and not (root / "Pantry").exists()
    # Besides the labels, only the session's record of where its later takes go: the group is dropped from it.
    assert sorted(name for name in after if after[name] != before[name]) == [
        f"{group}/episode_0/zarr.json",
        f"{group}/zarr.json",
        f"{SESSION}/.recording/routes.json",
    ]
    assert json.loads((session / ".recording" / "routes.json").read_text()) == {}
    stamped = json.loads((root / group / "zarr.json").read_text())["attributes"]
    assert (stamped["studio"], stamped["task_description"]) == ("Pantry", "Pour water.")
    assert stamped[ROUTE_ATTR] == route_id(SESSION, group)
    # The manifests keep what each take was recorded under: they are the recorder's record, not a label.
    assert {path.name: path.read_bytes() for path in (session / ".recording").glob("episode_*.json")} == manifests
    (take,) = [
        e
        for e in client.get("/api/day-report", headers=AUTH).json()["report"]["sessions"][0]["episodes"]
        if e["disposition"] == "kept"
    ]
    assert (take["studio"], take["location"]) == ("Pantry", f"{group}/episode_0")


def test_a_studio_correction_is_held_to_every_rule_a_task_correction_is(tmp_path):
    client, recorder = _client(tmp_path)
    session = _settled_day(tmp_path)
    before = _tree(tmp_path)
    recorder.session_id = SESSION
    open_session = _studio(client, session=SESSION, studio="Pantry")
    assert (open_session.status_code, open_session.json()["detail"]) == (
        400,
        "this session is still open for recording; start a new batch first",
    )
    other = f"session_{TODAY.replace('-', '')}-090000_def456"
    recorder.session_id, recorder.episode_id = other, f"{other}/episode_0"
    writing = _studio(client, session=SESSION, studio="Pantry")
    assert writing.json()["detail"] == "finish or discard the current take before correcting a session"
    recorder.session_id, recorder.episode_id = None, None
    locks = client.app.state.session_locks
    assert locks.acquire(session.resolve(), ALIGNER) is None
    aligning = _studio(client, session=SESSION, studio="Pantry")
    assert aligning.json()["detail"] == "time alignment of this take is still running; try again in a moment"
    locks.release(session.resolve())
    outside = _studio(client, session="../elsewhere", studio="Pantry")
    assert (outside.status_code, outside.json()["detail"]) == (400, "the session is outside the recording output")
    assert _tree(tmp_path) == before
    del client.app.state.session_locks
    assert _studio(client, session=SESSION, studio="Pantry").status_code == 503


@pytest.mark.parametrize(
    "studio",
    [
        None,
        7,
        "",
        "   ",
        "x" * 65,
        "..",
        ".hidden",
        "../elsewhere",
        "a\nb",
        "&&&",
        ["Pantry"],
        # A folder's bookkeeping names, however they are cased or underscored.
        "_unmatched",
        "__unmatched",
        "_Unmatched",
        "UNMATCHED",
        "unknown",
        "Unknown",
        "UNKNOWN",
        "un known",
    ],
)
def test_a_studio_that_is_not_a_name_is_refused_and_changes_nothing(tmp_path, studio):
    client, _ = _client(tmp_path)
    _settled_day(tmp_path)
    before = _tree(tmp_path)
    refused = _studio(client, session=SESSION, studio=studio)
    assert (refused.status_code, refused.json()["detail"]) == (
        400,
        "studio must be a name of 1 to 64 characters, such as Kitchen",
    )
    assert _tree(tmp_path) == before


def test_a_studio_correction_that_cannot_be_written_is_refused_without_naming_a_path(tmp_path, caplog):
    client, _ = _client(tmp_path)
    session = _settled_day(tmp_path)
    (session / "episode_1" / "zarr.json").write_text("not json")
    before = _tree(tmp_path)
    refused = _studio(client, session=SESSION, studio="Pantry")
    # Found before the first write: the take is named as the session names it, and nothing was changed.
    assert refused.status_code == 400
    assert refused.json() == {"detail": "episode_1 cannot be read, so nothing was changed"}
    assert _tree(tmp_path) == before
    assert "A studio correction could not be written" in caplog.text
    assert str(tmp_path) not in refused.text
    # The lock is given back, and the same correction completes once the cause is gone.
    assert client.app.state.session_locks.acquire(session.resolve(), ALIGNER) is None
    client.app.state.session_locks.release(session.resolve())
    zarr.open_group(str(session / "episode_1"), mode="w")
    assert _studio(client, session=SESSION, studio="Pantry").json()["updated"] == ["episode_0", "episode_1"]


def test_a_studio_correction_of_a_session_with_no_recorded_take_changes_nothing(tmp_path):
    client, _ = _client(tmp_path)
    _session(tmp_path, takes=(_manifest(0, "DISCARDED"),))
    before = _tree(tmp_path)
    response = _studio(client, session=SESSION, studio="Pantry")
    assert response.status_code == 200
    assert (response.json()["updated"], response.json()["config_updated"]) == ([], False)
    assert _tree(tmp_path) == before


def test_a_studio_typed_in_either_unicode_form_is_stored_as_one_studio(tmp_path):
    client, _ = _client(tmp_path)
    session = _settled_day(tmp_path)
    combining = _studio(client, session=SESSION, studio="Cafe\u0301")
    assert (combining.status_code, combining.json()["studio"]) == (200, "Caf\u00e9")
    assert yaml.safe_load((session / "config.yaml").read_text(encoding="utf-8"))["meta"]["studio"] == "Caf\u00e9"


# --- all or nothing --------------------------------------------------------------------------------------------

ONE_STUDIO_STILL = (
    "the labels could not all be written; those already written were put back, so nothing was changed"
)


@pytest.mark.skipif(os.geteuid() == 0, reason="the administrator writes into any directory")
def test_a_take_whose_folder_is_read_only_refuses_the_studio_correction_with_every_label_as_it_was(tmp_path):
    client, _ = _client(tmp_path)
    session = _settled_day(tmp_path)
    (session / "episode_1").chmod(0o555)
    try:
        before = _tree(tmp_path)
        # Found before the first take is written, and found again on every repeat: never half a relabel.
        for _ in range(2):
            refused = _studio(client, session=SESSION, studio="Pantry")
            assert (refused.status_code, refused.json()) == (
                400,
                {"detail": "episode_1 cannot be rewritten (its folder is read-only), so nothing was changed"},
            )
            assert _tree(tmp_path) == before
    finally:
        (session / "episode_1").chmod(0o755)
    assert _studio(client, session=SESSION, studio="Pantry").json()["updated"] == ["episode_0", "episode_1"]


def test_a_studio_correction_whose_write_fails_part_way_answers_a_failure_with_one_studio_in_the_session(
    tmp_path, monkeypatch
):
    client, _ = _client(tmp_path)
    _settled_day(tmp_path)
    before = _tree(tmp_path)
    real = relabel._replace_file

    def disk(path: Path, content: bytes) -> None:
        # Both takes are written, and then the session's own label cannot be.
        if path.name == "config.yaml":
            raise OSError(28, "No space left on device")
        real(path, content)

    monkeypatch.setattr(relabel, "_replace_file", disk)
    refused = _studio(client, session=SESSION, studio="Pantry")
    assert (refused.status_code, refused.json()) == (400, {"detail": ONE_STUDIO_STILL})
    # The takes written before the failure say what they said, byte for byte.
    assert _tree(tmp_path) == before
    report = client.get("/api/day-report", headers=AUTH).json()["report"]
    assert {episode["studio"] for episode in report["sessions"][0]["episodes"]} == {None}


def test_a_label_that_could_not_be_put_back_is_named_in_the_reply_and_in_a_field_of_its_own(tmp_path, monkeypatch):
    client, _ = _client(tmp_path)
    _settled_day(tmp_path)
    before = _tree(tmp_path)
    real = relabel._replace_file
    wrote: list[Path] = []

    def disk(path: Path, content: bytes) -> None:
        wrote.append(path)
        # The session's own label cannot be written, and after that neither can the first take: it stays.
        if path.name == "config.yaml" or (path.parent.name == "episode_0" and len(wrote) > 2):
            raise OSError(5, "Input/output error")
        real(path, content)

    monkeypatch.setattr(relabel, "_replace_file", disk)
    refused = _studio(client, session=SESSION, studio="Pantry")
    assert (refused.status_code, refused.json()) == (
        400,
        {
            "detail": "the labels could not all be written, and episode_0 could not be put back: "
            "it says Pantry now, and the rest what they said before",
            "left_changed": ["episode_0"],
        },
    )
    after = _tree(tmp_path)
    assert sorted(name for name in after if after[name] != before[name]) == [f"{SESSION}/episode_0/zarr.json"]
    assert str(tmp_path) not in refused.text


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (b"- numeric_sources\n", "config.yaml does not hold the session's settings, so nothing was changed"),
        (b"meta:\n  station: Caf\xe9\n", "config.yaml cannot be read, so nothing was changed"),
    ],
    ids=["a list", "not UTF-8"],
)
def test_a_config_that_would_not_be_rewritten_refuses_both_corrections_with_nothing_changed(
    tmp_path, content, reason
):
    client, _ = _client(tmp_path)
    session = _settled_day(tmp_path)
    (session / "config.yaml").write_bytes(content)
    before = _tree(tmp_path)
    for refused in (
        _correct(client, session=SESSION, episodes="0-1", task="Wash the cup."),
        _studio(client, session=SESSION, studio="Pantry"),
    ):
        assert (refused.status_code, refused.json()) == (400, {"detail": reason})
    assert _tree(tmp_path) == before


def test_a_config_that_was_not_rewritten_is_a_failure_and_never_a_success_that_says_so_in_a_field(
    tmp_path, monkeypatch
):
    client, _ = _client(tmp_path)
    _settled_day(tmp_path)
    before = _tree(tmp_path)
    real = relabel._replace_file
    failed: list[Path] = []

    def disk(path: Path, content: bytes) -> None:
        # The config cannot be written once; the takes written before it are then put back.
        if path.name == "config.yaml" and not failed:
            failed.append(path)
            raise OSError(28, "No space left on device")
        real(path, content)

    monkeypatch.setattr(relabel, "_replace_file", disk)
    refused = _correct(client, session=SESSION, episodes="0-1", task="Wash the cup.")
    assert refused.status_code == 400
    assert refused.json() == {"detail": ONE_STUDIO_STILL}
    # A failure, and what it says of the disk is so: both takes say the task they said.
    assert _tree(tmp_path) == before
    monkeypatch.undo()
    # The fault gone, the same correction says the config was written.
    assert _correct(client, session=SESSION, episodes="0-1", task="Wash the cup.").json()["config_updated"] is True


# --- answers in sentences --------------------------------------------------------------------------------------


@pytest.mark.parametrize("content", ["[]", "null", "7", '"text"', "{}"])
def test_a_take_record_that_is_json_and_no_record_is_answered_in_a_sentence_by_every_route(tmp_path, content):
    client, _ = _client(tmp_path)
    session = _settled_day(tmp_path)
    (session / ".recording" / "episode_9.json").write_text(content)
    before = _tree(tmp_path)
    for refused in (
        _correct(client, session=SESSION, episodes="0", task="x"),
        _studio(client, session=SESSION, studio="Pantry"),
    ):
        assert (refused.status_code, refused.json()) == (400, {"detail": day_report_routes.UNREADABLE_TAKE})
    # The report still lists the takes whose records can be read.
    report = client.get("/api/day-report", headers=AUTH)
    assert report.status_code == 200
    assert len(report.json()["report"]["sessions"][0]["episodes"]) == 4
    assert _tree(tmp_path) == before


@pytest.mark.parametrize(
    ("path", "rest"),
    [
        ("/api/day-report/studio", '"studio": "Pantry"'),
        ("/api/day-report/correct", '"episodes": "0", "task": "x"'),
    ],
)
def test_a_session_name_that_cannot_be_encoded_is_not_a_session(tmp_path, path, rest):
    client, _ = _client(tmp_path)
    _settled_day(tmp_path)
    before = _tree(tmp_path)
    # Half of a surrogate pair: text no filesystem name can hold.
    body = ('{"session": "\\ud800", %s}' % rest).encode()
    refused = client.post(path, content=body, headers={**AUTH, "Content-Type": "application/json"})
    assert (refused.status_code, refused.json()) == (400, {"detail": "that directory is not a recorded session"})
    assert _tree(tmp_path) == before


def _routed_group_with_its_copy(root: Path) -> Path:
    """A routed group of a session that is gone, and its time-aligned copy beside it."""
    group = root / "Kitchen" / "2026-03-09-08-15-00"
    stamp = {ROUTE_ATTR: route_id(SESSION, "Kitchen/2026-03-09-08-15-00"), "studio": "Kitchen"}
    for directory in (group, group.with_name(f"{group.name}_aligned")):
        zarr.open_group(str(directory), mode="w", attributes=stamp).create_group("episode_0")
    return group


@pytest.mark.parametrize("suffix", ["_aligned", "_ALIGNED", "_Aligned"])
def test_the_aligned_copy_is_never_corrected_by_its_own_name_however_the_name_is_cased(tmp_path, suffix):
    client, _ = _client(tmp_path)
    group = _routed_group_with_its_copy(tmp_path)
    before = _tree(tmp_path)
    # On a disk that folds case every spelling names the copy; it carries the group's stamp, and is no group.
    refused = _studio(client, session=f"Kitchen/{group.name}{suffix}", studio="Other")
    assert (refused.status_code, refused.json()) == (400, {"detail": "that directory is not a recorded session"})
    assert _tree(tmp_path) == before


def test_a_correction_by_another_spelling_of_a_directory_finds_it_held_by_the_aligner(tmp_path):
    client, _ = _client(tmp_path)
    group = _routed_group_with_its_copy(tmp_path)
    folds_case = (tmp_path / "KITCHEN").exists()
    locks = client.app.state.session_locks
    assert locks.acquire(group.resolve(), ALIGNER) is None
    before = _tree(tmp_path)
    refused = _studio(client, session=f"KITCHEN/{group.name}", studio="Pantry")
    # Where the other spelling is the same directory it is the same lock; elsewhere it names nothing.
    reason = (
        "time alignment of this take is still running; try again in a moment"
        if folds_case
        else "that directory is not a recorded session"
    )
    assert (refused.status_code, refused.json()) == (400, {"detail": reason})
    assert _tree(tmp_path) == before


class _Uploads:
    """What the uploader tells the report, and what the correction tells the uploader."""

    def __init__(self):
        self.changed: list[tuple[Path, list[str]]] = []

    def take_states(self, session_id: str) -> dict:
        return {
            f"{session_id}/episode_0": {"state": "uploaded", "at": "2026-11-27T11:53:00", "word": "Uploaded 11:53"}
        }

    def takes_changed(self, group: Path, names) -> None:
        self.changed.append((group, list(names)))


def test_the_report_says_whether_each_take_was_uploaded_and_never_where(tmp_path: Path):
    client, _recorder = _client(tmp_path)
    client.app.state.upload = _Uploads()
    _session(tmp_path, takes=(_manifest(0, "FINALIZED"), _manifest(1, "DISCARDED")))
    report = client.get("/api/day-report", headers=AUTH).json()["report"]
    uploads = [episode["upload"] for episode in report["sessions"][0]["episodes"]]
    assert uploads == [
        {"state": "uploaded", "at": "2026-11-27T11:53:00", "word": "Uploaded 11:53"},
        {"state": "never", "at": None, "word": "Never"},
    ]
    saved = client.post("/api/day-report/save", headers=AUTH, json={})
    assert saved.status_code == 200
    stored = json.loads((tmp_path / "station_status" / saved.json()["saved"]["report"]).read_text())
    assert [episode["upload"]["state"] for episode in stored["report"]["sessions"][0]["episodes"]] == [
        "uploaded",
        "never",
    ]
    # Without an uploader the report is as it always was.
    del client.app.state.upload
    plain = client.get("/api/day-report", headers=AUTH).json()["report"]
    assert "upload" not in plain["sessions"][0]["episodes"][0]


def test_a_corrected_take_is_handed_to_the_uploader_to_send_again(tmp_path: Path):
    client, _recorder = _client(tmp_path)
    uploads = _Uploads()
    client.app.state.upload = uploads
    session = _session(tmp_path, takes=(_manifest(0, "FINALIZED"), _manifest(1, "FINALIZED")))
    body = {"session": SESSION, "episodes": "1", "task": "Pour juice."}
    assert client.post("/api/day-report/correct", headers=AUTH, json=body).status_code == 200
    assert uploads.changed == [(session.resolve(), ["episode_1"])]


class _FailingUploads:
    """An uploader whose own files fail it."""

    def take_states(self, session_id: str) -> dict:
        raise PermissionError("/a/path")

    def takes_changed(self, group: Path, names) -> None:
        raise PermissionError("/a/path")


def test_neither_the_report_nor_a_correction_fails_over_the_uploader(tmp_path: Path, caplog):
    client, _recorder = _client(tmp_path)
    client.app.state.upload = _FailingUploads()
    session = _session(tmp_path, takes=(_manifest(0, "FINALIZED"),))
    report = client.get("/api/day-report", headers=AUTH)
    assert report.status_code == 200 and "upload" not in report.json()["report"]["sessions"][0]["episodes"][0]
    # The correction is applied and answered as applied; that the uploader could not be told is logged.
    body = {"session": SESSION, "episodes": "0", "task": "Pour juice."}
    corrected = client.post("/api/day-report/correct", headers=AUTH, json=body)
    assert corrected.status_code == 200 and corrected.json()["updated"] == ["episode_0"]
    attributes = json.loads((session / "episode_0" / "zarr.json").read_text())["attributes"]
    assert attributes["task_description"] == "Pour juice."
    assert "could not be told of a correction: PermissionError" in caplog.text and "/a/path" not in caplog.text


def test_an_uploader_that_knows_nothing_of_a_batch_leaves_the_report_as_it_was(tmp_path: Path):
    client, _recorder = _client(tmp_path)
    client.app.state.upload = SimpleNamespace(take_states=lambda session_id: None)
    _session(tmp_path, takes=(_manifest(0, "FINALIZED"),))
    report = client.get("/api/day-report", headers=AUTH).json()["report"]
    assert "upload" not in report["sessions"][0]["episodes"][0]


def test_a_studio_correction_hands_every_relabelled_take_to_the_uploader_to_send_again(tmp_path: Path):
    client, _recorder = _client(tmp_path)
    uploads = _Uploads()
    client.app.state.upload = uploads
    session = _session(tmp_path, takes=(_manifest(0, "FINALIZED"), _manifest(1, "FINALIZED")))
    corrected = _studio(client, session=SESSION, studio="Pantry")
    assert corrected.status_code == 200 and corrected.json()["updated"] == ["episode_0", "episode_1"]
    # The label is in each take's own metadata, so what was uploaded of each is no longer what is on disk.
    assert uploads.changed == [(session.resolve(), ["episode_0", "episode_1"])]


def test_a_correction_that_changed_nothing_tells_the_uploader_nothing(tmp_path: Path):
    client, _recorder = _client(tmp_path)
    uploads = _Uploads()
    client.app.state.upload = uploads
    _session(tmp_path, takes=(_manifest(0, "DISCARDED"),))
    corrected = _studio(client, session=SESSION, studio="Pantry")
    assert corrected.status_code == 200 and corrected.json()["updated"] == []
    assert uploads.changed == []


def test_a_correction_that_could_not_put_every_label_back_has_every_take_of_the_session_sent_again(
    tmp_path, monkeypatch
):
    client, _ = _client(tmp_path)
    uploads = _Uploads()
    client.app.state.upload = uploads
    _settled_day(tmp_path)
    real = relabel._replace_file
    wrote: list[Path] = []

    def disk(path: Path, content: bytes) -> None:
        wrote.append(path)
        # The session's own label cannot be written, and after that neither can the first take: it stays.
        if path.name == "config.yaml" or (path.parent.name == "episode_0" and len(wrote) > 2):
            raise OSError(5, "Input/output error")
        real(path, content)

    monkeypatch.setattr(relabel, "_replace_file", disk)
    refused = _studio(client, session=SESSION, studio="Pantry")
    assert refused.status_code == 400 and refused.json()["left_changed"] == ["episode_0"]
    # The correction failed, and a take's files are not what they were all the same. Which takes hold a label
    # that stayed is not told take by take, so the uploader is handed every take the session holds.
    ((group, names),) = uploads.changed
    assert group == (tmp_path / SESSION).resolve()
    assert names == sorted(path.name for path in (tmp_path / SESSION).glob("episode_*"))
    assert "episode_0" in names and len(names) > 1


def test_a_session_whose_takes_cannot_be_listed_after_a_failed_correction_tells_the_uploader_nothing(tmp_path):
    assert day_report_routes._take_names(tmp_path / "no-such-session") == []
