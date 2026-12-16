# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Takes recorded against the capture server's mock are marked by the backend itself and never uploaded."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from capture_server import protocol as p
from egocap.recording.episode_layout import SessionLock, manifest_path, read_manifest
from egocap_web import app as app_module
from egocap_web import upload_plan as plan
from egocap_web import upload_text as text
from egocap_web.recording_command import RecordingContext, handle_recording_command, parse_recording_command
from tests.backend import qc_takes
from tests.backend.upload_fakes import FOLDERS, Station, add_take, make_session, session_name
from tests.support.s3_stand_in import StandIn

TOKEN = "<test-token>"


def _monitor(mode: p.CaptureMode | None) -> SimpleNamespace:
    started = None if mode is None else SimpleNamespace(mode=mode)
    return SimpleNamespace(native=SimpleNamespace(started=started))


def test_the_fact_is_the_capture_servers_own_report_of_its_mode():
    assert app_module._capture_is_synthetic(_monitor(p.CaptureMode.MOCK)) is True
    assert app_module._capture_is_synthetic(_monitor(p.CaptureMode.LIVE)) is False
    # Before a capture session has begun there is nothing to go by.
    assert app_module._capture_is_synthetic(_monitor(None)) is None


async def _send(context: RecordingContext, action: str, **payload) -> dict:
    """One command through the handler the page's socket uses, with whatever the page chooses to put in it."""
    command = parse_recording_command(
        {
            "request_id": "r",
            "action": action,
            "payload": {"batch_id": context.batch_id, **payload},
            "operator_token": "alex",
            "control_token": TOKEN,
        }
    )
    return await handle_recording_command(command, context)


async def _take(context: RecordingContext, **hostile) -> str:
    started = await _send(context, "start_episode", **hostile)
    assert started["outcome"] == "ok", started["reason"]
    episode_id = started["snapshot"]["current_episode_id"]
    qc_takes.offer(context.coordinator, qc_takes.take_frames())
    stopped = await _send(context, "stop_episode", episode_id=episode_id, **hostile)
    assert stopped["outcome"] == "ok", stopped["reason"]
    return episode_id


async def test_each_take_is_marked_by_what_the_capture_side_says_when_it_starts_whatever_the_page_sends(
    tmp_path: Path,
):
    said: list[bool | None] = [True]
    coordinator = qc_takes.make_coordinator(tmp_path, capture_is_synthetic=lambda: said[0])
    coordinator.set_task("pour water")
    context = RecordingContext(coordinator=coordinator, control_token=TOKEN)
    # The page tries every name it could think of to say the take is real.
    hostile = {"synthetic_capture": False, "mock": False, "mock_capture": False, "mode": 1, "capture_mode": "live"}
    first = await _take(context, **hostile)
    # The station is restarted from mock to real capture; the batch stays open. The page now claims mock.
    said[0] = False
    second = await _take(context, synthetic_capture=True, mock=True)
    # A moment in which the backend cannot know: the take says nothing, and is treated as real.
    said[0] = None
    third = await _take(context)
    session = tmp_path / first.split("/")[0]
    marks = [read_manifest(manifest_path(session, index)).synthetic_capture for index in range(3)]
    assert marks == [True, False, None]
    await coordinator.close(final=True)
    batch = plan.plan_batch(tmp_path.resolve(), tmp_path.resolve() / session.name)
    assert [take.episode_id for take in batch.takes] == [second, third]
    assert batch.never == {"mock": 1} and batch.skipped == {first: "mock"}
    # The take's own metadata says so too, for whoever copies it by hand.
    attributes = json.loads((session / "episode_0" / "zarr.json").read_text())["attributes"]
    assert attributes["synthetic_capture"] is True
    assert (
        json.loads((session / "episode_1" / "zarr.json").read_text())["attributes"]["synthetic_capture"] is False
    )
    assert "synthetic_capture" not in json.loads((session / "episode_2" / "zarr.json").read_text())["attributes"]


async def test_a_coordinator_that_is_told_nothing_leaves_the_mark_unsaid(tmp_path: Path):
    coordinator = qc_takes.make_coordinator(tmp_path)
    coordinator.set_task("pour water")
    result = await qc_takes.record(coordinator)
    await coordinator.close(final=True)
    assert read_manifest(manifest_path(result.final_path.parent, 0)).synthetic_capture is None


@pytest.fixture
def station(tmp_path: Path, stand_in: StandIn) -> Station:
    return Station(tmp_path, stand_in)


def test_a_mock_take_is_never_sent_to_any_folder_and_its_batch_does_not_wait(station: Station):
    practice = make_session(station.out, session_name(clock="080000", tail="mock00"))
    add_take(practice, 0, "kept", mock=True, aligned=True)
    add_take(practice, 1, "flagged", mock=True)
    add_take(practice, 2, "quarantined", mock=True)
    add_take(practice, 3, "kept", mock=True, exempt=True)
    mixed = make_session(station.out, session_name(clock="090000", tail="mixed0"))
    add_take(mixed, 0, "kept", mock=True, aligned=True)
    add_take(mixed, 1, "kept", mock=False)
    add_take(mixed, 2, "kept")
    station.set_up()
    described = station.service.describe(True)
    # Only the two real takes wait: a batch of practice takes is not one whose upload is stuck.
    assert described["state"] == "waiting" and described["waiting"] == {
        "batches": 1,
        "takes": 2,
        "bytes": described["waiting"]["bytes"],
    }
    rows = {row["id"]: row for row in described["batches"]}
    assert (rows[practice.name]["state"], rows[practice.name]["word"]) == ("mock", "Mock capture")
    assert rows[practice.name]["sentence"].endswith("4 takes recorded with mock capture, never uploaded.")
    assert rows[practice.name]["never"] == {"mock": 4} and rows[practice.name]["takes"] == 0
    assert rows[mixed.name]["sentence"].endswith(" 1 take recorded with mock capture: never uploaded.")
    assert rows[mixed.name]["never"] == {"mock": 1} and rows[mixed.name]["copies"] == 0
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date"
    sent = station.sent()
    # Nothing of a mock take left the station: not to the kept folder, not as an aligned copy, not set aside.
    assert not any("mock00" in name or "_quarantine" in name for name in sent)
    assert not any(name.startswith(FOLDERS["aligned_folder"]) for name in sent)
    assert not any("/episode_0/" in name for name in sent)
    assert any(f"{mixed.name}/episode_1/head.mp4" in name for name in sent)
    assert any(f"{mixed.name}/episode_2/head.mp4" in name for name in sent)
    # The day's report has a word of its own for them: not waiting, not uploaded, and not merely "never".
    states = station.service.take_states(mixed.name)
    assert states[f"{mixed.name}/episode_0"] == {
        "state": "mock",
        "at": None,
        "word": "Mock capture: never uploaded",
    }
    assert states[f"{mixed.name}/episode_1"]["state"] == "uploaded"
    assert states[f"{mixed.name}/episode_1"]["word"].startswith("Uploaded ")
    assert {state["state"] for state in station.service.take_states(practice.name).values()} == {"mock"}
    rows = {row["id"]: row for row in station.service.describe(True)["batches"]}
    assert rows[mixed.name]["state"] == "uploaded" and rows[practice.name]["state"] == "mock"


def test_the_other_states_of_the_days_report_have_their_words_too(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "discarded")
    add_take(session, 2, "kept", exempt=True)
    states = station.service.take_states(session.name)
    assert states[f"{session.name}/episode_0"] == {"state": "waiting", "at": None, "word": "Waiting"}
    assert states[f"{session.name}/episode_1"] == {"state": "never", "at": None, "word": "Never"}
    assert states[f"{session.name}/episode_2"] == {"state": "never", "at": None, "word": "Never"}


def test_a_station_on_mock_capture_is_told_that_nothing_is_stuck(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", mock=True)
    station.set_up()
    station.service.set_auto(True)
    station.service.observe(recording=False, open_session=session.name, mock_capture=True)
    station.service.round()
    described = station.service.describe(True)
    assert described["state"] == "up_to_date" and described["line"]["text"] == "Upload up to date"
    assert {"id": "mock", **text.MOCK_NOTICE} in described["notices"]
    (row,) = described["batches"]
    assert row["sentence"].endswith(text.MOCK_BATCH_OPEN) and (row["state"], row["word"]) == (
        "mock",
        "Mock capture",
    )
    assert "takes recorded with mock capture" in described["never_note"]
    assert {"take": "Recorded with mock capture", "to": "Nowhere"} in described["what_goes_where"]
    # An open batch that already holds a real take is still one that will be sent: only the notice says more.
    add_take(session, 1, "kept")
    station.service.round()
    (row,) = station.service.describe(True)["batches"]
    assert row["state"] == "not_yet" and not row["sentence"].endswith(text.MOCK_BATCH_OPEN)
    # A word about takes and the open session that says nothing of the capture's source leaves it as it was.
    station.service.observe(recording=False, open_session=None)
    assert any(notice["id"] == "mock" for notice in station.service.describe(True)["notices"])
    # Back on the real devices (or not known): the notice goes.
    for mode in (False, None):
        station.service.observe(recording=False, open_session=None, mock_capture=mode)
        assert not any(notice["id"] == "mock" for notice in station.service.describe(True)["notices"])


@pytest.mark.parametrize(
    ("mark", "mock"),
    [
        (True, True),
        # Any other word another writer may have left there: none of them is taken for "real".
        ("true", True),
        ("false", True),
        ("yes", True),
        (1, True),
        (0, True),
        ("", True),
        ([], True),
        ({"mode": "live"}, True),
        # Only "no", "nothing said" and a record that has no such word are real takes.
        (False, False),
        (None, False),
        ("absent", False),
    ],
)
def test_only_a_plain_no_or_nothing_is_a_real_take(station: Station, mark, mock):
    session = make_session(station.out)
    add_take(session, 0, "kept", aligned=True)
    record = manifest_path(session, 0)
    stored = json.loads(record.read_text())
    if mark == "absent":
        del stored["synthetic_capture"]
    else:
        stored["synthetic_capture"] = mark
    record.write_text(json.dumps(stored))
    station.set_up()
    station.service.upload_now()
    station.service.round()
    (row,) = station.service.describe(True)["batches"]
    states = station.service.take_states(session.name)
    if mock:
        assert station.sent() == [] and row["state"] == "mock" and row["never"] == {"mock": 1}
        assert states[f"{session.name}/episode_0"]["word"] == "Mock capture: never uploaded"
    else:
        assert row["state"] == "uploaded" and states[f"{session.name}/episode_0"]["state"] == "uploaded"


def test_takes_whose_record_does_not_say_are_counted_and_said_before_anything_is_sent(station: Station):
    def told() -> tuple[int, str | None]:
        described = station.service.describe(True)
        return described["unmarked_takes"], described["unmarked_note"]

    old = make_session(station.out, session_name(clock="080000", tail="old000"))
    add_take(old, 0, "kept", aligned=True)
    add_take(old, 1, "flagged")
    add_take(old, 2, "quarantined")
    # Not among what is sent, so not counted: a take this version marked, a practice take, a calibration take
    # and a discarded one.
    add_take(old, 3, "kept", mock=False)
    add_take(old, 4, "kept", mock=True)
    add_take(old, 5, "kept", exempt=True)
    add_take(old, 6, "discarded")
    # Said before upload is set up at all, which is when a station that holds old recordings first reads it.
    station.service.round()
    assert station.state() == "not_set_up" and station.sent() == []
    assert told() == (
        3,
        "3 takes were recorded before this version marked mock-capture takes; they are sent as real takes.",
    )
    # A batch another recorder has open is sent once it has ended, so its takes are counted too.
    open_batch = make_session(station.out, session_name(clock="090000", tail="open00"))
    add_take(open_batch, 0, "kept")
    elsewhere = SessionLock(open_batch)
    station.set_up()
    assert told()[0] == 4 and station.sent() == []
    # Which takes are sent is as it was: all three of the old batch, and the marked one.
    station.service.upload_now()
    station.service.round()
    assert sum(name.endswith("/head.mp4") and "old000" in name for name in station.sent()) == 5
    # What is left to say is the open batch's one take, in the singular.
    assert told() == (
        1,
        "1 take was recorded before this version marked mock-capture takes; it is sent as a real take.",
    )
    elsewhere.release()
    # Its beat changed while it was held, so the first look after that still counts it as open.
    station.service.round()
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date" and told() == (0, None)


def test_a_station_whose_takes_all_say_where_they_came_from_is_told_nothing_of_it(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept", mock=False)
    add_take(session, 1, "kept", mock=True)
    station.set_up()
    described = station.service.describe(True)
    assert described["waiting"]["takes"] == 1
    assert (described["unmarked_takes"], described["unmarked_note"]) == (0, None)
