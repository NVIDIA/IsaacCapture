# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import datetime
import json
import os
from pathlib import Path

import pytest

from egocap.analytics import day_report
from egocap.analytics.day_report import build_day_report, episode_disposition, recorded_seconds, take_disposition
from egocap.recording.episode_layout import (
    IDENTITY_ATTR,
    MISPLACED_RECORD,
    ROUTE_ATTR,
    EpisodeManifest,
    ManifestError,
    manifest_path,
    route_id,
    write_manifest,
)

DAY = "2026-03-09"
SESSION = "session_20260309-081500_abc123"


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


def _checkpoint_on(path: Path, day: str) -> None:
    """Set a manifest's last-checkpoint time to noon on ``day``."""
    noon = datetime.datetime.fromisoformat(f"{day}T12:00:00").timestamp()
    os.utime(path, (noon, noon))


def _session(root: Path, name: str = SESSION, station: str | None = "Bench A") -> Path:
    session = root / name
    (session / ".recording").mkdir(parents=True)
    if station is not None:
        (session / "config.yaml").write_text(f"meta:\n  egocap_station_name: {station}\n")
    return session


def _take(session: Path, manifest: EpisodeManifest, *, day: str = DAY, recorded_at: str | None = None) -> None:
    """Write one take's manifest, checkpointed on ``day``; ``recorded_at`` also writes its finalized episode."""
    write_manifest(session, manifest)
    _checkpoint_on(manifest_path(session, manifest.episode_index), day)
    if recorded_at is not None:
        episode = session / manifest.final_path
        episode.mkdir()
        (episode / "zarr.json").write_text(json.dumps({"attributes": {"recorded_at": recorded_at}}))


def _dispositions(report: dict) -> dict[str, int]:
    return {name: entry["count"] for name, entry in report["totals"]["by_disposition"].items() if entry["count"]}


@pytest.mark.parametrize(
    ("phase", "fields", "expected"),
    [
        ("FINALIZED", {}, "kept"),
        ("FINALIZED", {"qc_decision": "PASSED"}, "kept"),
        ("FINALIZED", {"qc_decision": "FLAGGED_BAD"}, "flagged"),
        ("QUARANTINED", {"qc_decision": "FLAGGED_BAD", "finalization": "QUARANTINE"}, "quarantined"),
        ("REJECTED", {"qc_decision": "REJECTED_CAMERA"}, "rejected"),
        ("DISCARDED", {}, "discarded"),
        ("WRITING", {}, "pending"),
        ("SEALED", {}, "pending"),
        ("CHECKED", {"qc_decision": "ERROR"}, "pending"),
    ],
)
def test_a_take_shows_what_actually_became_of_it(phase, fields, expected):
    assert episode_disposition(_manifest(0, phase, **fields)) == expected


def test_the_take_being_recorded_is_not_mistaken_for_an_interrupted_one():
    manifest = _manifest(3, "WRITING")
    assert episode_disposition(manifest, active_episode_id=manifest.episode_id) == "recording"
    assert episode_disposition(manifest, active_episode_id="another/episode_0") == "pending"
    # A finished take keeps its outcome whatever is being recorded now.
    assert episode_disposition(_manifest(3, "FINALIZED"), active_episode_id=manifest.episode_id) == "kept"


def test_totals_come_from_the_manifests_with_each_takes_real_disposition(tmp_path):
    session = _session(tmp_path)
    _take(session, _manifest(0, "FINALIZED", duration=12.5), recorded_at=f"{DAY}; 08-20-00")
    _take(session, _manifest(1, "FINALIZED", duration=8.0, qc_decision="FLAGGED_BAD", issues=["sustained_freeze"]))
    _take(
        session, _manifest(2, "REJECTED", duration=3.0, qc_decision="REJECTED_CAMERA", issues=["camera_min_fps"])
    )
    _take(session, _manifest(3, "DISCARDED", duration=1.5))
    _take(session, _manifest(4, "SEALED", duration=4.0))
    report = build_day_report(tmp_path, DAY)
    assert _dispositions(report) == {"kept": 1, "flagged": 1, "rejected": 1, "discarded": 1, "pending": 1}
    assert report["totals"]["episodes"] == 5 and report["totals"]["seconds"] == 29.0
    assert report["totals"]["by_disposition"]["flagged"] == {"count": 1, "seconds": 8.0}
    assert (report["date"], report["stations"]) == (DAY, None)
    (only,) = report["sessions"]
    assert (only["session_id"], only["station"], only["started_at"]) == (SESSION, "Bench A", "2026-03-09T08:15:00")
    assert only["problems"] == [] and only["by_disposition"] == report["totals"]["by_disposition"]
    assert [(e["index"], e["disposition"]) for e in only["episodes"]] == [
        (0, "kept"),
        (1, "flagged"),
        (2, "rejected"),
        (3, "discarded"),
        (4, "pending"),
    ]
    assert only["episodes"][1] == {
        "index": 1,
        "episode_id": f"{SESSION}/episode_1",
        "disposition": "flagged",
        "duration_seconds": 8.0,
        "task": "Pour water.",
        # A recording that was never given a studio has none to report.
        "studio": None,
        "task_details": "",
        "operator": "alex",
        "issues": ["sustained_freeze"],
        "practice": False,
        "qc_decision": "FLAGGED_BAD",
        "reasons": [],
        "warnings": [],
        "location": f"{SESSION}/episode_1",
    }
    assert recorded_seconds(report) == (29.0, 12.5)


def _capture_report(*results, warnings=()):
    """A stored capture report: (name, outcome, issues) per check."""
    failed = [issue for _name, outcome, issues in results if outcome != "PASSED" for issue in issues]
    return {
        "outcome": "FAILED" if failed else "PASSED",
        "issues": failed,
        "warnings": list(warnings),
        "check_results": [{"name": n, "outcome": o, "issues": list(i)} for n, o, i in results],
    }


def test_quarantined_takes_are_counted_apart_from_kept_flagged_and_rejected_ones(tmp_path):
    session = _session(tmp_path)
    _take(session, _manifest(0, "FINALIZED", duration=10.0, qc_decision="PASSED"))
    _take(session, _manifest(1, "FINALIZED", duration=6.0, qc_decision="FLAGGED_BAD"))
    _take(session, _manifest(2, "QUARANTINED", duration=7.0, qc_decision="FLAGGED_BAD", finalization="QUARANTINE"))
    _take(session, _manifest(3, "QUARANTINED", duration=5.0, qc_decision="FLAGGED_BAD", finalization="QUARANTINE"))
    _take(session, _manifest(4, "REJECTED", duration=3.0, qc_decision="REJECTED_CAMERA", finalization="REMOVE"))
    report = build_day_report(tmp_path, DAY)
    assert _dispositions(report) == {"kept": 1, "flagged": 1, "quarantined": 2, "rejected": 1}
    assert report["totals"]["by_disposition"]["quarantined"] == {"count": 2, "seconds": 12.0}
    assert list(report["totals"]["by_disposition"]) == [
        "kept",
        "flagged",
        "quarantined",
        "rejected",
        "discarded",
        "pending",
        "recording",
    ]
    # Only kept and unflagged time is valid data: a quarantined take's time is never part of it.
    assert recorded_seconds(report) == (31.0, 10.0)


def test_a_quarantined_take_is_located_in_the_quarantine_folder_and_dated_from_its_episode(tmp_path):
    session = _session(tmp_path)
    _take(
        session,
        _manifest(2, "QUARANTINED", qc_decision="FLAGGED_BAD", finalization="QUARANTINE"),
        day="2026-03-10",
    )
    folder = tmp_path / "_quarantine" / SESSION
    (folder / "episode_2").mkdir(parents=True)
    (folder / "zarr.json").write_text(
        json.dumps({"attributes": {ROUTE_ATTR: route_id(SESSION, f"_quarantine/{SESSION}")}})
    )
    (folder / "episode_2" / "zarr.json").write_text(
        json.dumps({"attributes": {"recorded_at": f"{DAY}; 09-00-00"}})
    )
    (take,) = build_day_report(tmp_path, DAY)["sessions"][0]["episodes"]
    assert take["disposition"] == "quarantined" and take["location"] == f"_quarantine/{SESSION}/episode_2"


def test_the_quarantine_folder_is_not_read_as_a_session(tmp_path):
    session = _session(tmp_path)
    _take(session, _manifest(0, "QUARANTINED", qc_decision="FLAGGED_BAD", finalization="QUARANTINE"))
    (tmp_path / "_quarantine" / SESSION / "episode_0").mkdir(parents=True)
    assert [s["session_id"] for s in build_day_report(tmp_path, DAY)["sessions"]] == [SESSION]


def test_each_take_carries_the_findings_that_decided_its_outcome_and_its_warnings(tmp_path):
    session = _session(tmp_path)
    frozen = ("sustained_freeze:glove/left", "FAILED", ["glove/left: no motion for 1.80s (limit 1.0s, eps 1e-06)"])
    slow = ("camera_min_fps:cam", "FAILED", ["cam: 30.00 fps average is below 0.86 x 60.0 = 51.60"])
    healthy = ("camera_min_fps:cam", "PASSED", [])
    unread = ("sustained_freeze:glove/right", "ERROR", ["sustained_freeze:glove/right could not run"])
    _take(
        session,
        _manifest(
            0,
            "QUARANTINED",
            qc_decision="FLAGGED_BAD",
            finalization="QUARANTINE",
            quality={"outcome": "PASSED", "issues": []},
            capture_quality=_capture_report(
                healthy, frozen, unread, warnings=["cam: 9 dropped frames in 2s (> 6)"]
            ),
        ),
    )
    _take(
        session,
        _manifest(
            1,
            "REJECTED",
            qc_decision="REJECTED_CAMERA",
            finalization="REMOVE",
            quality={"outcome": "PASSED", "issues": []},
            capture_quality=_capture_report(slow, frozen),
        ),
    )
    _take(
        session,
        _manifest(
            2,
            "REJECTED",
            finalization="RETAIN",
            quality={"outcome": "FAILED", "issues": ["cam: mp4 missing"]},
        ),
    )
    _take(
        session,
        _manifest(
            3,
            "FINALIZED",
            qc_decision="PASSED",
            finalization="KEEP",
            quality={"outcome": "PASSED", "issues": []},
            capture_quality=_capture_report(healthy, warnings=["the take lasted 0.50s, outside 1.0s to 600.0s"]),
        ),
    )
    _take(session, _manifest(4, "WRITING"))
    _take(session, _manifest(5, "FINALIZED", quality={"outcome": "PASSED", "issues": []}, finalization="KEEP"))
    takes = build_day_report(tmp_path, DAY)["sessions"][0]["episodes"]
    assert [(t["reasons"], t["warnings"]) for t in takes] == [
        # Only the failed gate decided; the one that could not run did not.
        (["glove/left: no motion for 1.80s (limit 1.0s, eps 1e-06)"], ["cam: 9 dropped frames in 2s (> 6)"]),
        # The camera failure decided; the freeze measured beside it did not.
        (["cam: 30.00 fps average is below 0.86 x 60.0 = 51.60"], []),
        (["cam: mp4 missing"], []),
        ([], ["the take lasted 0.50s, outside 1.0s to 600.0s"]),
        ([], []),
        ([], []),
    ]


def test_an_application_can_word_each_takes_record_from_its_manifest(tmp_path):
    session = _session(tmp_path)
    _take(session, _manifest(0, "FINALIZED", qc_decision="PASSED"))
    seen = []

    def describe(manifest):
        seen.append(manifest.episode_id)
        return {"reasons": ["worded by the application"], "outcome": "kept"}

    (take,) = build_day_report(tmp_path, DAY, describe=describe)["sessions"][0]["episodes"]
    assert seen == [f"{SESSION}/episode_0"]
    assert take["reasons"] == ["worded by the application"] and take["outcome"] == "kept"
    assert take["warnings"] == [] and take["disposition"] == "kept"


def test_a_take_belongs_to_the_day_it_was_recorded_not_the_day_its_session_opened(tmp_path):
    session = _session(tmp_path)
    # Finalized after midnight: its own recorded_at outranks the manifest's checkpoint time.
    _take(session, _manifest(0, "FINALIZED"), day="2026-03-10", recorded_at=f"{DAY}; 23-59-30")
    _take(session, _manifest(1, "FINALIZED"), day="2026-03-10", recorded_at="2026-03-10; 00-04-00")
    # Never finalized: the day its manifest was last checkpointed.
    _take(session, _manifest(2, "DISCARDED"), day="2026-03-10")
    assert [e["index"] for e in build_day_report(tmp_path, DAY)["sessions"][0]["episodes"]] == [0]
    assert [e["index"] for e in build_day_report(tmp_path, "2026-03-10")["sessions"][0]["episodes"]] == [1, 2]
    assert build_day_report(tmp_path, "2026-03-11")["sessions"] == []


def test_a_task_corrected_after_recording_is_the_one_reported(tmp_path):
    session = _session(tmp_path)
    _take(session, _manifest(0, "FINALIZED"), recorded_at=f"{DAY}; 08-20-00")
    _take(session, _manifest(1, "FINALIZED"), recorded_at=f"{DAY}; 08-21-00")
    attributes = {"recorded_at": f"{DAY}; 08-21-00", "task_description": "Place the cup on the shelf."}
    (session / "episode_1" / "zarr.json").write_text(json.dumps({"attributes": attributes}))
    tasks = [e["task"] for e in build_day_report(tmp_path, DAY)["sessions"][0]["episodes"]]
    assert tasks == ["Pour water.", "Place the cup on the shelf."]
    # The same reading, asked of one take at a time.
    assert [day_report.take_task(session, _manifest(index, "FINALIZED")) for index in (0, 1)] == tasks


def test_a_studio_corrected_after_recording_is_the_one_reported_for_a_session_and_for_a_routed_group(tmp_path):
    session = _session(tmp_path)
    _take(session, _manifest(0, "FINALIZED"), recorded_at=f"{DAY}; 08-20-00")
    _take(session, _manifest(1, "FINALIZED"), recorded_at=f"{DAY}; 08-21-00")
    _take(session, _manifest(2, "SEALED"))

    def studios() -> list[str | None]:
        return [e["studio"] for e in build_day_report(tmp_path, DAY)["sessions"][0]["episodes"]]

    assert studios() == [None, None, None]
    # The session's own label speaks for every take of it, the ones with no finalized episode included.
    (session / "config.yaml").write_text("meta:\n  egocap_station_name: Bench A\n  studio: Pantry\n")
    assert studios() == ["Pantry", "Pantry", "Pantry"]
    # A take's own label is the take's.
    attributes = {"recorded_at": f"{DAY}; 08-21-00", "studio": "Larder"}
    (session / "episode_1" / "zarr.json").write_text(json.dumps({"attributes": attributes}))
    assert studios() == ["Pantry", "Larder", "Pantry"]
    # Two labels in one folder is what a correction stopped part-way leaves, so the session says so.
    assert build_day_report(tmp_path, DAY)["sessions"][0]["notes"] == [
        f"The takes in {SESSION} carry more than one studio (Larder, Pantry). If a studio correction was "
        "interrupted, correct the studio again."
    ]
    for unusable in ("", "  ", 7):
        (session / "episode_1" / "zarr.json").write_text(json.dumps({"attributes": {"studio": unusable}}))
        assert studios()[1] == "Pantry"

    # A routed take lies in a folder named after the studio it was recorded under. The group's own label is
    # what is reported once it differs; the folder's studio only while the group states none.
    other = "session_20260309-091500_def456"
    routed_session = _session(tmp_path, other)
    group = "Kitchen/2026-03-09-09-15-00"
    assigned = {"group": group, "slot": 0}
    _take(routed_session, _manifest(0, "FINALIZED", session=other, studio="Kitchen", assignment=assigned))
    _take(routed_session, _manifest(1, "CHECKED", session=other, studio="Kitchen"))
    (tmp_path / group / "episode_0").mkdir(parents=True)
    stamp = {ROUTE_ATTR: route_id(other, group)}
    (tmp_path / group / "zarr.json").write_text(json.dumps({"attributes": stamp}))
    (tmp_path / group / "episode_0" / "zarr.json").write_text(
        json.dumps({"attributes": {"recorded_at": f"{DAY}; 09-20-00"}})
    )

    def routed() -> list[str | None]:
        return [e["studio"] for e in build_day_report(tmp_path, DAY)["sessions"][1]["episodes"]]

    assert routed() == ["Kitchen", "Kitchen"]
    (tmp_path / group / "zarr.json").write_text(json.dumps({"attributes": {**stamp, "studio": "Pantry"}}))
    # The take still to be routed keeps the studio it was recorded under, which is where it will be filed.
    assert routed() == ["Pantry", "Kitchen"]
    # Different folders, different labels: nothing was interrupted.
    assert build_day_report(tmp_path, DAY)["sessions"][1]["notes"] == []
    assert build_day_report(tmp_path, DAY)["sessions"][1]["episodes"][0]["location"] == f"{group}/episode_0"


def test_a_quarantined_take_reports_the_studio_of_the_folder_it_was_set_apart_in(tmp_path):
    session = _session(tmp_path)
    (session / "config.yaml").write_text("meta:\n  egocap_station_name: Bench A\n  studio: Kitchen\n")
    _take(session, _manifest(0, "FINALIZED"), recorded_at=f"{DAY}; 08-20-00")
    _take(session, _manifest(1, "QUARANTINED", qc_decision="FLAGGED_BAD", finalization="QUARANTINE"))
    # Checked and marked for quarantine, and interrupted before it was moved there: still in its session.
    _take(session, _manifest(2, "CHECKED", qc_decision="FLAGGED_BAD", finalization="QUARANTINE"))
    folder = tmp_path / "_quarantine" / SESSION
    (folder / "episode_1").mkdir(parents=True)
    (folder / "zarr.json").write_text(
        json.dumps({"attributes": {ROUTE_ATTR: route_id(SESSION, f"_quarantine/{SESSION}")}})
    )
    (folder / "episode_1" / "zarr.json").write_text(
        json.dumps({"attributes": {"recorded_at": f"{DAY}; 08-21-00"}})
    )
    # The folder carries the copy of the session's settings the recorder gave it when the take was set apart.
    (folder / "config.yaml").write_text("meta:\n  egocap_station_name: Bench A\n  studio: Kitchen\n")

    def studios() -> list[str | None]:
        return [e["studio"] for e in build_day_report(tmp_path, DAY)["sessions"][0]["episodes"]]

    assert studios() == ["Kitchen", "Kitchen", "Kitchen"]
    # A correction of the session relabels the session where it lies. The quarantine folder is another folder,
    # and the take in it goes on saying what that folder says; the one still waiting is the session's.
    (session / "config.yaml").write_text("meta:\n  egocap_station_name: Bench A\n  studio: Pantry\n")
    assert studios() == ["Pantry", "Kitchen", "Pantry"]


def test_an_unusable_recorded_at_falls_back_to_the_checkpoint_time(tmp_path):
    session = _session(tmp_path)
    _take(session, _manifest(0, "FINALIZED"), recorded_at="soon")
    _take(session, _manifest(1, "FINALIZED"))
    (session / "episode_1").mkdir()
    (session / "episode_1" / "zarr.json").write_text(json.dumps({"attributes": {"recorded_at": 20260309}}))
    assert [e["index"] for e in build_day_report(tmp_path, DAY)["sessions"][0]["episodes"]] == [0, 1]


def test_a_station_report_holds_only_that_stations_sessions(tmp_path):
    _take(_session(tmp_path), _manifest(0, "FINALIZED"))
    other = "session_20260309-090000_def456"
    _take(_session(tmp_path, other, station="Cart B"), _manifest(0, "FINALIZED", session=other, duration=7.0))
    unlabelled = "session_20260309-100000_0a0a0a"
    _take(_session(tmp_path, unlabelled, station=None), _manifest(0, "FINALIZED", session=unlabelled))
    assert [s["station"] for s in build_day_report(tmp_path, DAY)["sessions"]] == ["Bench A", "Cart B", None]
    cart = build_day_report(tmp_path, DAY, stations={"Cart B"})
    assert [s["session_id"] for s in cart["sessions"]] == [other]
    assert (cart["stations"], cart["totals"]["episodes"], cart["totals"]["seconds"]) == (["Cart B"], 1, 7.0)
    # A station renamed during the day has two names; its takes under either are its own.
    renamed = build_day_report(tmp_path, DAY, stations={"Cart B", "Bench A"})
    assert (renamed["stations"], len(renamed["sessions"])) == (["Bench A", "Cart B"], 2)


def test_a_routed_take_is_located_at_its_assigned_slot_and_dated_from_it(tmp_path):
    session = _session(tmp_path)
    group = "Kitchen/2026-03-09-08-15-00"
    routed = _manifest(0, "FINALIZED", studio="Kitchen", assignment={"group": group, "slot": 4})
    _take(session, routed, day="2026-03-10")
    episode = tmp_path / group / "episode_4"
    episode.mkdir(parents=True)
    (tmp_path / group / "zarr.json").write_text(json.dumps({"attributes": {ROUTE_ATTR: route_id(SESSION, group)}}))
    (episode / "zarr.json").write_text(json.dumps({"attributes": {"recorded_at": f"{DAY}; 08-30-00"}}))
    (take,) = build_day_report(tmp_path, DAY)["sessions"][0]["episodes"]
    assert take["location"] == f"{group}/episode_4"


def test_a_take_whose_final_location_cannot_be_trusted_is_dated_from_its_manifest(tmp_path):
    session = _session(tmp_path)
    # The group is stamped for another session, so the routed location is refused; the take is still counted.
    group = "Kitchen/2026-03-09-08-15-00"
    _take(session, _manifest(0, "FINALIZED", studio="Kitchen", assignment={"group": group, "slot": 0}))
    (tmp_path / group).mkdir(parents=True)
    (tmp_path / group / "zarr.json").write_text(json.dumps({"attributes": {ROUTE_ATTR: "someone-else|x"}}))
    # A slot that is not a number is refused the same way.
    _take(session, _manifest(1, "FINALIZED", studio="Kitchen", assignment={"group": group, "slot": "x"}))
    assert [e["index"] for e in build_day_report(tmp_path, DAY)["sessions"][0]["episodes"]] == [0, 1]


def test_an_unreadable_manifest_is_reported_for_its_sessions_day_and_never_dropped(tmp_path):
    session = _session(tmp_path)
    (session / ".recording" / "episode_0.json").write_text("not json")
    report = build_day_report(tmp_path, DAY)
    (only,) = report["sessions"]
    assert only["episodes"] == [] and len(only["problems"]) == 1 and "episode_0.json" in only["problems"][0]
    assert report["totals"]["episodes"] == 0
    assert build_day_report(tmp_path, "2026-03-10")["sessions"] == []
    # A session whose name carries no date cannot be placed on a day, so it is reported on every day.
    odd = _session(tmp_path, "legacy_session")
    (odd / ".recording" / "episode_0.json").write_text("not json")
    assert [s["session_id"] for s in build_day_report(tmp_path, "2026-03-10")["sessions"]] == ["legacy_session"]
    assert build_day_report(tmp_path, "2026-03-10")["sessions"][0]["started_at"] is None


def test_readable_takes_of_another_day_do_not_carry_a_sessions_problems(tmp_path):
    session = _session(tmp_path)
    _take(session, _manifest(0, "FINALIZED"), day="2026-03-10")
    (session / ".recording" / "episode_1.json").write_text("not json")
    (next_day,) = build_day_report(tmp_path, "2026-03-10")["sessions"]
    assert [e["index"] for e in next_day["episodes"]] == [0] and next_day["problems"] == []


@pytest.mark.parametrize(
    "fields",
    [
        {"studio": "Kitchen", "assignment": {}},
        {"studio": "Kitchen", "assignment": ["Kitchen/2026-03-09-08-15-00", 0]},
        {"duration": None},
        {"duration": "ten"},
        {"issues": None},
    ],
)
def test_a_take_record_of_the_wrong_shape_is_reported_and_the_rest_of_the_day_survives(tmp_path, fields):
    session = _session(tmp_path)
    _take(session, _manifest(0, "FINALIZED", duration=12.5))
    _take(session, _manifest(1, "FINALIZED", **fields))
    report = build_day_report(tmp_path, DAY)
    (only,) = report["sessions"]
    assert [e["index"] for e in only["episodes"]] == [0] and report["totals"]["seconds"] == 12.5
    assert only["problems"] == ["episode_1.json: malformed take record"]


def test_a_manifest_that_vanishes_during_the_read_is_skipped(tmp_path, monkeypatch):
    session = _session(tmp_path)
    _take(session, _manifest(0, "FINALIZED"))
    _take(session, _manifest(1, "DISCARDED"))
    real = day_report.manifest_path

    def vanishing(session_path, index):
        if index == 1:
            return session_path / ".recording" / "gone.json"
        return real(session_path, index)

    monkeypatch.setattr(day_report, "manifest_path", vanishing)
    assert [e["index"] for e in build_day_report(tmp_path, DAY)["sessions"][0]["episodes"]] == [0]


def test_only_recording_service_sessions_are_read(tmp_path):
    (tmp_path / ".egocap").mkdir()
    (tmp_path / ".egocap" / ".recording").mkdir()
    (tmp_path / "station_status").mkdir()
    (tmp_path / "notes.txt").write_text("x")
    assert build_day_report(tmp_path, DAY)["sessions"] == []
    assert build_day_report(tmp_path / "missing", DAY) == {
        "date": DAY,
        "stations": None,
        "totals": {
            "episodes": 0,
            "seconds": 0,
            "by_disposition": {name: {"count": 0, "seconds": 0.0} for name in day_report.DISPOSITIONS},
            "practice": {"count": 0, "seconds": 0.0},
        },
        "sessions": [],
    }


def test_a_session_opened_after_the_day_is_passed_over_without_being_read(tmp_path, monkeypatch):
    earlier, later = _session(tmp_path, "session_20260308-230000_aaa111"), "session_20260310-070000_bbb222"
    _take(earlier, _manifest(0, "FINALIZED", session=earlier.name), recorded_at=f"{DAY}; 00-10-00")
    _take(_session(tmp_path), _manifest(0, "FINALIZED"), recorded_at=f"{DAY}; 09-00-00")
    _take(_session(tmp_path, later), _manifest(0, "FINALIZED", session=later), day="2026-03-10")
    _take(_session(tmp_path, "legacy_session"), _manifest(0, "DISCARDED", session="legacy_session"))
    opened: list[str] = []
    station_name = day_report._read_session_station_name

    def reading(session_path):
        opened.append(session_path.name)
        return station_name(session_path)

    monkeypatch.setattr(day_report, "_read_session_station_name", reading)
    report = build_day_report(tmp_path, DAY, stations={"Bench A"})
    # A session opened on an earlier day may hold the day's takes, and one without a date may too.
    assert [s["session_id"] for s in report["sessions"]] == ["legacy_session", earlier.name, SESSION]
    # No take of the day can be in a session opened on a later day, so that one is never opened.
    assert later not in opened and set(opened) == {"legacy_session", earlier.name, SESSION}
    assert [s["session_id"] for s in build_day_report(tmp_path, "2026-03-10")["sessions"]] == [later]


def test_a_problem_names_the_file_and_never_a_directory(tmp_path):
    session = _session(tmp_path)
    _take(session, _manifest(0, "FINALIZED"))
    good = json.loads(manifest_path(session, 0).read_text())
    (session / ".recording" / "episode_1.json").write_text(json.dumps({**good, "schema_version": 99}))
    (only,) = build_day_report(tmp_path, DAY)["sessions"]
    assert only["problems"] == ["episode_1.json: unsupported manifest schema_version 99"]
    assert str(tmp_path) not in json.dumps(only)


def test_a_file_that_is_no_take_record_is_called_that_without_the_interpreters_words_or_a_class_name(tmp_path):
    session = _session(tmp_path)
    _take(session, _manifest(0, "FINALIZED"))
    good = json.loads(manifest_path(session, 0).read_text())
    sidecar = session / ".recording"
    # A field nobody declared, text that is not JSON, and a list where an object belongs.
    (sidecar / "episode_1.json").write_text(json.dumps({**good, "surprise_field": 1}))
    (sidecar / "episode_2.json").write_text('{"schema_version": 5, "episode_index": ')
    (sidecar / "episode_3.json").write_text("[1, 2, 3]")
    (only,) = build_day_report(tmp_path, DAY)["sessions"]
    assert only["problems"] == [
        "episode_1.json: not a take record",
        "episode_2.json: not a take record",
        "episode_3.json: not a take record",
    ]
    assert [e["index"] for e in only["episodes"]] == [0]


def test_a_copied_session_directory_reports_its_records_as_problems_and_counts_no_take_twice(tmp_path):
    session = _session(tmp_path)
    _take(session, _manifest(0, "FINALIZED"))
    copy = _session(tmp_path, "session_20260309-081500_copy00")
    (copy / ".recording" / "episode_0.json").write_bytes(manifest_path(session, 0).read_bytes())
    report = build_day_report(tmp_path, DAY)
    assert report["totals"]["episodes"] == 1
    by_session = {s["session_id"]: s for s in report["sessions"]}
    assert [e["episode_id"] for e in by_session[SESSION]["episodes"]] == [f"{SESSION}/episode_0"]
    assert by_session["session_20260309-081500_copy00"]["episodes"] == []
    assert by_session["session_20260309-081500_copy00"]["problems"] == [
        "episode_0.json: written for another session; this session directory was copied or renamed"
    ]


def test_an_entry_of_the_output_that_cannot_be_looked_into_does_not_cost_the_day_its_report(tmp_path, monkeypatch):
    """A file system's own folder, or another account's: asking whether it holds a session is refused."""
    session = _session(tmp_path)
    _take(session, _manifest(0, "FINALIZED"))
    (tmp_path / "lost+found").mkdir()
    real_is_dir = Path.is_dir

    def is_dir(self):
        if "lost+found" in self.parts:
            raise PermissionError(13, "Permission denied", str(self))
        return real_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", is_dir)
    report = build_day_report(tmp_path, DAY)
    assert [s["session_id"] for s in report["sessions"]] == [SESSION] and report["totals"]["episodes"] == 1


def test_a_session_whose_records_cannot_be_listed_is_passed_over_and_the_rest_is_reported(tmp_path, monkeypatch):
    readable = _session(tmp_path)
    _take(readable, _manifest(0, "FINALIZED"))
    locked = _session(tmp_path, "session_20260309-090000_locked")
    real_scan = day_report.scan_manifests

    def scan(session_path):
        if session_path == locked:
            raise PermissionError(13, "Permission denied", str(session_path))
        return real_scan(session_path)

    monkeypatch.setattr(day_report, "scan_manifests", scan)
    report = build_day_report(tmp_path, DAY)
    assert [s["session_id"] for s in report["sessions"]] == [SESSION]
    assert str(tmp_path) not in json.dumps(report)


# --- what became of the take an episode directory holds ---------------------------------------------------------


def _stamped(directory: Path, index: int, session: str = SESSION) -> Path:
    """An episode directory that names its take the way the recorder stamps one."""
    directory.mkdir(parents=True)
    stamp = {"attributes": {IDENTITY_ATTR: f"{session}/episode_{index}"}}
    (directory / "zarr.json").write_text(json.dumps(stamp))
    return directory


def _quarantine_folder(root: Path, session: str = SESSION) -> Path:
    """The folder a session's quarantined takes are set apart in, claimed for that session."""
    folder = root / "_quarantine" / session
    folder.mkdir(parents=True)
    stamp = {"attributes": {ROUTE_ATTR: route_id(session, f"_quarantine/{session}")}}
    (folder / "zarr.json").write_text(json.dumps(stamp))
    return folder


@pytest.mark.parametrize(
    ("fields", "expected"),
    [({}, "kept"), ({"qc_decision": "PASSED"}, "kept"), ({"qc_decision": "FLAGGED_BAD"}, "flagged")],
)
def test_a_finished_take_in_its_session_is_kept_or_flagged_by_its_sessions_record(tmp_path, fields, expected):
    session = _session(tmp_path)
    _take(session, _manifest(3, "FINALIZED", **fields))
    assert take_disposition(tmp_path, _stamped(session / "episode_3", 3)) == expected


def test_a_take_set_apart_is_quarantined_by_the_record_its_session_kept(tmp_path):
    session = _session(tmp_path)
    _take(session, _manifest(2, "QUARANTINED", qc_decision="FLAGGED_BAD", finalization="QUARANTINE"))
    episode = _stamped(_quarantine_folder(tmp_path) / "episode_2", 2)
    assert take_disposition(tmp_path, episode) == "quarantined"


def test_a_routed_take_is_found_by_the_session_it_names_and_not_by_the_folder_it_lies_in(tmp_path):
    session = _session(tmp_path)
    group = "Kitchen/2026-03-09-08-15-00"
    _take(session, _manifest(0, "FINALIZED", studio="Kitchen", assignment={"group": group, "slot": 4}))
    episode = _stamped(tmp_path / group / "episode_4", 0)
    (tmp_path / group / "zarr.json").write_text(json.dumps({"attributes": {ROUTE_ATTR: route_id(SESSION, group)}}))
    assert take_disposition(tmp_path, episode) == "kept"


@pytest.mark.parametrize(
    ("phase", "fields", "expected"),
    [
        ("WRITING", {}, "pending"),
        ("SEALED", {}, "pending"),
        ("CHECKED", {"qc_decision": "PASSED", "finalization": "KEEP"}, "pending"),
        # Marked for discard and not yet removed: still waiting, and never a kept take.
        ("SEALED", {"discard_requested": True}, "pending"),
        # Rejected for integrity with its data kept for whoever resolves it.
        ("REJECTED", {"qc_decision": "REJECTED_INTEGRITY", "finalization": "RETAIN"}, "rejected"),
        ("DISCARDED", {}, "discarded"),
    ],
)
def test_a_take_still_under_its_pending_name_is_never_a_kept_one(tmp_path, phase, fields, expected):
    session = _session(tmp_path)
    _take(session, _manifest(1, phase, **fields))
    assert take_disposition(tmp_path, _stamped(session / "episode_1.pending", 1)) == expected


def test_a_take_renamed_and_not_yet_recorded_as_finished_is_pending_under_its_final_name(tmp_path):
    session = _session(tmp_path)
    # Interrupted between the rename and the record of it: the directory looks finished and the take waits.
    _take(session, _manifest(5, "CHECKED", qc_decision="PASSED", finalization="KEEP"))
    assert take_disposition(tmp_path, _stamped(session / "episode_5", 5)) == "pending"


def test_a_directory_no_record_owns_has_no_outcome(tmp_path):
    session = _session(tmp_path)
    _take(session, _manifest(0, "FINALIZED"))
    # No metadata, metadata that names no take, and metadata that is no object at all.
    bare = tmp_path / "loose" / "episode_0"
    bare.mkdir(parents=True)
    assert take_disposition(tmp_path, bare) is None
    (bare / "zarr.json").write_text(json.dumps({"attributes": {IDENTITY_ATTR: 7}}))
    assert take_disposition(tmp_path, bare) is None
    (bare / "zarr.json").write_text("[]")
    assert take_disposition(tmp_path, bare) is None
    # A session name that is no folder's name.
    (bare / "zarr.json").write_text(json.dumps({"attributes": {IDENTITY_ATTR: "../episode_0"}}))
    assert take_disposition(tmp_path, bare) is None
    # A take of a session that is not under this output, and one whose session never recorded it.
    assert take_disposition(tmp_path, _stamped(tmp_path / "a" / "episode_0", 0, "session_gone")) is None
    assert take_disposition(tmp_path, _stamped(session / "episode_9", 9)) is None
    # A copy of a recorded take somewhere else names the take, and is not the directory its record leads to.
    assert take_disposition(tmp_path, _stamped(tmp_path / f"{SESSION}_rectified" / "episode_0", 0)) is None
    assert take_disposition(tmp_path, _stamped(session / "episode_0", 0)) == "kept"


def test_a_directory_its_record_cannot_lead_to_has_no_outcome(tmp_path):
    session = _session(tmp_path)
    # Quarantined by its record, with a folder claimed by nobody standing where it would have been set apart.
    _take(session, _manifest(2, "QUARANTINED", qc_decision="FLAGGED_BAD", finalization="QUARANTINE"))
    unclaimed = tmp_path / "_quarantine" / SESSION
    assert take_disposition(tmp_path, _stamped(unclaimed / "episode_2", 2)) is None


@pytest.mark.parametrize(
    ("content", "said"),
    [
        ("{not json", "not a take record"),
        ("[]", "not a take record"),
        (json.dumps({"schema_version": 99}), "unsupported manifest schema_version 99"),
    ],
)
def test_a_record_that_cannot_be_used_is_said_and_never_read_as_no_record(tmp_path, content, said):
    session = _session(tmp_path)
    manifest_path(session, 4).write_text(content)
    with pytest.raises(ManifestError) as refused:
        take_disposition(tmp_path, _stamped(session / "episode_4", 4))
    assert str(refused.value) == said


def test_a_record_that_cannot_be_opened_is_said_in_words_that_name_no_path(tmp_path):
    session = _session(tmp_path)
    # A directory under the record's name: the read fails, and the take is not passed for one without a record.
    manifest_path(session, 4).mkdir()
    with pytest.raises(ManifestError) as refused:
        take_disposition(tmp_path, _stamped(session / "episode_4", 4))
    assert str(refused.value) == "the file cannot be read"


def test_a_record_written_for_another_session_vouches_for_no_take_here(tmp_path):
    session = _session(tmp_path)
    # A session directory that was copied or renamed keeps the records of the session it was.
    other = "session_20260309-070000_other1"
    write_manifest(session, _manifest(0, "FINALIZED", session=other))
    with pytest.raises(ManifestError) as refused:
        take_disposition(tmp_path, _stamped(session / "episode_0", 0))
    assert str(refused.value) == MISPLACED_RECORD


def test_practice_takes_are_listed_with_their_outcome_and_counted_apart_from_the_days_data(tmp_path):
    real = _session(tmp_path)
    _take(real, _manifest(0, "FINALIZED", duration=30.0))
    _take(real, _manifest(1, "REJECTED", duration=4.0))
    practice = _session(tmp_path, "session_20260309-101500_def456")
    name = practice.name
    _take(practice, _manifest(0, "FINALIZED", session=name, duration=20.0, practice=True))
    _take(
        practice, _manifest(1, "FINALIZED", session=name, duration=7.0, practice=True, qc_decision="FLAGGED_BAD")
    )
    _take(practice, _manifest(2, "DISCARDED", session=name, duration=2.0, practice=True))
    report = build_day_report(tmp_path, DAY)
    # The day's counts and recorded time are of the takes that are data.
    assert _dispositions(report) == {"kept": 1, "rejected": 1}
    assert (report["totals"]["episodes"], report["totals"]["seconds"]) == (2, 34.0)
    assert report["totals"]["practice"] == {"count": 3, "seconds": 29.0}
    # The hours the daily log is given are hours of data: everything recorded, and what was kept.
    assert recorded_seconds(report) == (34.0, 30.0)
    first, second = report["sessions"]
    assert first["practice"] == {"count": 0, "seconds": 0.0}
    assert [take["practice"] for take in first["episodes"]] == [False, False]
    # A practice take keeps what became of it, is listed in its session, and is in no outcome's count.
    assert second["practice"] == {"count": 3, "seconds": 29.0}
    assert [(take["disposition"], take["practice"]) for take in second["episodes"]] == [
        ("kept", True),
        ("flagged", True),
        ("discarded", True),
    ]
    assert all(entry["count"] == 0 for entry in second["by_disposition"].values())


@pytest.mark.parametrize("word", [True, None, "no", 0, 1, "false", [], {}])
def test_only_a_record_that_says_no_is_not_a_practice_take(tmp_path, word):
    session = _session(tmp_path)
    _take(session, _manifest(0, "FINALIZED", practice=word))
    _take(session, _manifest(1, "FINALIZED", practice=False))
    report = build_day_report(tmp_path, DAY)
    assert [take["practice"] for take in report["sessions"][0]["episodes"]] == [True, False]
    assert report["totals"]["practice"]["count"] == 1 and _dispositions(report) == {"kept": 1}
    assert day_report.is_practice(_manifest(2, "FINALIZED")) is False
