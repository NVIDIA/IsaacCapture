# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The batch this station's recorder has open: its settled takes are uploaded between takes, and the batch is
called complete only once it has ended."""

from __future__ import annotations

import datetime
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from egocap_web import upload_plan
from egocap_web import upload_status as st
from egocap_web import upload_text as text
from egocap_web.upload_unavailable import UnavailableUpload
from tests.backend import qc_takes
from tests.backend.upload_fakes import FILED, FOLDERS, Station, add_take, make_session
from tests.support.s3_stand_in import StandIn

KEPT, ALIGNED, ASIDE = FOLDERS["kept_folder"], FOLDERS["aligned_folder"], FOLDERS["flagged_folder"]


@pytest.fixture
def station(tmp_path: Path, stand_in: StandIn) -> Station:
    return Station(tmp_path, stand_in)


def _open(station: Station, session: Path, **said) -> None:
    """The recorder has ``session`` open and records no take now."""
    station.service.observe(recording=False, open_session=session.name, **said)


def _on(station: Station) -> None:
    station.set_up()
    station.service.set_auto(True)


def _batch_records(station: Station) -> list[str]:
    return [name for name in station.sent() if name.endswith(".batch.json")]


def _row(station: Station) -> dict:
    return station.service.describe(True)["batches"][0]


def _recordings(station: Station) -> dict[str, str]:
    return {name: digest for name, digest in qc_takes.tree(station.out).items() if not name.startswith(".egocap/")}


def test_a_settled_take_of_the_open_batch_is_uploaded_while_the_batch_is_open(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    _open(station, session)
    before = _recordings(station)
    _on(station)
    station.service.round()
    assert f"{KEPT}/{FILED}/{session.name}/episode_0/head.mp4" in station.sent()
    assert f"{KEPT}/.upload-records/{FILED}/{session.name}/episode_0.json" in station.sent()
    # Its session's own files go beside it, as for a batch that has ended.
    assert f"{KEPT}/{FILED}/{session.name}/config.yaml" in station.sent()
    assert station.service.take_states(session.name)[f"{session.name}/episode_0"]["state"] == "uploaded"
    # The next take goes when it is saved, with no end of the batch between.
    add_take(session, 1, "kept")
    station.service.round()
    assert f"{KEPT}/{FILED}/{session.name}/episode_1/head.mp4" in station.sent()
    # Upload read the session and wrote nothing into it or beside it.
    after = _recordings(station)
    assert {name: digest for name, digest in after.items() if "episode_1" not in name} == before


def test_only_a_take_whose_outcome_is_final_goes_from_the_open_batch(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "pending")
    add_take(session, 2, "rejected")
    add_take(session, 3, "discarded")
    add_take(session, 4, "flagged")
    add_take(session, 5, "quarantined")
    add_take(session, 6, "kept", exempt=True)
    add_take(session, 7, "kept", practice=True)
    add_take(session, 8, "kept", mock=True)
    _open(station, session)
    _on(station)
    station.service.round()
    takes = {name.split("/episode_")[1].split("/")[0] for name in station.sent() if "/episode_" in name}
    assert takes == {"0", "0.json", "4", "4.json", "5", "5.json"}
    assert not any(".pending" in name for name in station.sent())
    assert any(name.startswith(f"{ASIDE}/{FILED}/{session.name}/episode_4/") for name in station.sent())
    assert any(
        name.startswith(f"{ASIDE}/{FILED}/_quarantine/{session.name}/episode_5/") for name in station.sent()
    )
    states = station.service.take_states(session.name)
    assert states[f"{session.name}/episode_1"]["state"] == "never"
    assert states[f"{session.name}/episode_7"]["state"] == "practice"
    assert states[f"{session.name}/episode_8"]["state"] == "mock"


def test_the_take_being_written_is_never_read(station: Station, monkeypatch):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "pending")
    _open(station, session)
    _on(station)
    walked: list[str] = []
    real = os.walk

    def noted(top, *arguments, **named):
        walked.append(str(top))
        return real(top, *arguments, **named)

    monkeypatch.setattr(os, "walk", noted)
    station.service.round()
    assert walked and not any(".pending" in top for top in walked)


def test_the_open_batch_is_not_complete_until_it_has_ended(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    _open(station, session)
    _on(station)
    station.service.round()
    station.service.round()
    assert _batch_records(station) == [] and _row(station)["state"] != "uploaded"
    station.service.observe(recording=False, open_session=None)
    station.service.round()
    station.service.round()
    assert _batch_records(station) == [f"{KEPT}/.upload-records/{session.name}.batch.json"]
    assert station.state() == "up_to_date" and _row(station)["state"] == "uploaded"
    # The take that went while the batch was open was sent once.
    assert station.puts("episode_0/head.mp4") == 1


def test_the_open_batchs_lock_is_never_asked_for(station: Station, monkeypatch):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    _open(station, session)
    _on(station)
    asked: list[str] = []
    monkeypatch.setattr(upload_plan, "session_lock_is_free", lambda path: asked.append(path.name) or True)
    station.service.round()
    assert station.sent() != [] and asked == []


def test_bad_takes_hours_apart_in_one_open_batch_do_not_stop_the_upload(tmp_path: Path, stand_in: StandIn):
    if os.geteuid() == 0:
        pytest.skip("the superuser reads whatever the mode says")
    now = [1000.0]
    station = Station(tmp_path, stand_in, clock=lambda: now[0])
    session = make_session(station.out)
    _open(station, session)
    _on(station)
    bad = [session / f"episode_{index}" / "head.mp4" for index in range(3)]
    try:
        for index in (0, 1):
            add_take(session, index, "kept")
            os.chmod(bad[index], 0)
            station.service.round()
        assert station.state() == "takes_held"
        # The batch stays open all day: a third bad take hours later is no row of them, and what is good
        # still goes.
        now[0] += 4 * 3600
        add_take(session, 2, "kept")
        os.chmod(bad[2], 0)
        add_take(session, 3, "kept")
        station.service.round()
    finally:
        for path in bad:
            if path.exists():
                os.chmod(path, 0o644)
    told = station.service.describe(True)
    assert told["state"] == "takes_held" and told["takes_held"]["takes"] == 3
    assert f"{KEPT}/{FILED}/{session.name}/episode_3/head.mp4" in station.sent()


def test_nothing_of_the_open_batch_is_sent_while_a_take_is_recorded(tmp_path: Path, stand_in: StandIn):
    station = Station(tmp_path, stand_in, look_seconds=0.05)
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    station.service.observe(recording=True, open_session=session.name)
    station.service.set_auto(True)
    station.service.start()
    try:
        station.wait_for(lambda: station.state() == "paused_recording")
        assert station.sent() == []
        assert station.service.describe(True)["line"]["text"] == "Upload paused while recording"
        station.service.observe(recording=False, open_session=session.name)
        station.wait_for(lambda: station.state() == "up_to_date")
        assert f"{KEPT}/{FILED}/{session.name}/episode_0/head.mp4" in station.sent()
    finally:
        station.service.close()


def test_with_the_switch_off_only_a_press_sends_the_open_batchs_takes(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    _open(station, session)
    station.set_up()
    station.service.round()
    told = station.service.describe(True)
    assert station.sent() == [] and told["state"] == "waiting"
    assert told["line"]["text"] == "Upload off: 1 batch waiting"
    station.service.upload_now()
    station.service.round()
    assert f"{KEPT}/{FILED}/{session.name}/episode_0/head.mp4" in station.sent()
    # A take saved after the press waits for the next one.
    add_take(session, 1, "kept")
    station.service.round()
    assert not any("episode_1" in name for name in station.sent()) and station.state() == "waiting"


def test_a_pause_holds_the_open_batchs_takes_until_carry_on(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    _open(station, session)
    _on(station)
    station.service.pause()
    station.service.round()
    assert station.sent() == [] and station.state() == "paused"
    station.service.resume()
    station.service.round()
    assert station.sent() != []


def test_an_open_batch_held_back_sends_nothing_new_until_released(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    _open(station, session)
    _on(station)
    station.service.round()
    station.service.hold_batch(session.name)
    add_take(session, 1, "kept")
    station.service.round()
    assert not any("episode_1" in name for name in station.sent())
    row = _row(station)
    assert row["word"] == "Held back" and text.HELD_BACK_OPEN_HERE in row["sentence"]
    assert station.state() == "held_back"
    station.service.release_batch(session.name)
    station.service.round()
    assert f"{KEPT}/{FILED}/{session.name}/episode_1/head.mp4" in station.sent()


def test_a_copy_made_while_the_batch_is_open_goes_when_it_is_there(tmp_path: Path, stand_in: StandIn):
    station = Station(tmp_path, stand_in, auto_align=lambda: True)
    session = make_session(station.out)
    add_take(session, 0, "kept")
    _open(station, session)
    _on(station)
    station.service.round()
    assert not any(name.startswith(ALIGNED) for name in station.sent())
    # The take is at the storage and its copy is still owed: the row says so, and does not call it done.
    row = _row(station)
    assert text.copies_awaited(1) in row["sentence"] and row["state"] != "uploaded"
    copy = station.out / f"{session.name}_aligned" / "episode_0"
    copy.mkdir(parents=True)
    (copy / "zarr.json").write_text((session / "episode_0" / "zarr.json").read_text())
    (copy / "head.mp4").write_bytes(b"aligned")
    station.service.round()
    assert f"{ALIGNED}/{FILED}/{session.name}/episode_0/head.mp4" in station.sent()
    assert text.copies_awaited(1) not in _row(station)["sentence"]


def _hand_over(session: Path, name: str, content: str) -> None:
    """Give the session a file beside its takes, in the recorder's own record of them."""
    record = session / ".recording" / "calibration_assets.json"
    recorded = json.loads(record.read_text()) if record.exists() else {}
    recorded[name] = "digest"
    (session / name).write_text(content)
    record.write_text(json.dumps(recorded))


def test_a_file_the_open_session_gains_later_is_sent_without_a_new_take(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    _open(station, session)
    _on(station)
    station.service.round()
    _hand_over(session, "glove_pair.json", "{}")
    station.service.round()
    assert f"{KEPT}/{FILED}/{session.name}/glove_pair.json" in station.sent()
    assert station.state() == "up_to_date"


def test_a_session_file_that_changed_while_open_is_right_at_the_storage_when_the_batch_ends(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    _hand_over(session, "lens.json", "first")
    _open(station, session)
    _on(station)
    station.service.round()
    name = f"{KEPT}/{FILED}/{session.name}/lens.json"
    assert station.store.objects[("example-bucket", name)] == b"first"
    # Changed with a take after it: the newer file goes with that take.
    _hand_over(session, "lens.json", "second")
    add_take(session, 1, "kept")
    station.service.round()
    assert station.store.objects[("example-bucket", name)] == b"second"
    # Changed with no take after it: it goes before the batch is called complete.
    _hand_over(session, "lens.json", "third")
    station.service.observe(recording=False, open_session=None)
    station.service.round()
    station.service.round()
    assert station.store.objects[("example-bucket", name)] == b"third"
    assert _batch_records(station) != []
    puts = [path for method, path, _headers in station.store.requests if method == "PUT"]
    last_file = max(index for index, path in enumerate(puts) if path.endswith("/lens.json"))
    assert last_file < min(index for index, path in enumerate(puts) if path.endswith(".batch.json"))


def test_a_take_that_cannot_be_read_is_set_aside_and_the_open_batch_goes_on(station: Station):
    if os.geteuid() == 0:
        pytest.skip("the superuser reads whatever the mode says")
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    _open(station, session)
    _on(station)
    os.chmod(session / "episode_0" / "head.mp4", 0)
    try:
        station.service.round()
    finally:
        os.chmod(session / "episode_0" / "head.mp4", 0o644)
    assert f"{KEPT}/{FILED}/{session.name}/episode_1/head.mp4" in station.sent()
    told = station.service.describe(True)
    assert told["state"] == "takes_held" and told["takes_held"]["takes"] == 1
    assert text.set_aside_takes(1) in told["batches"][0]["sentence"]


def test_a_label_corrected_after_the_batch_ended_sends_again_what_went_while_it_was_open(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    _open(station, session)
    _on(station)
    station.service.round()
    station.service.observe(recording=False, open_session=None)
    station.service.round()
    station.service.round()
    station.correct_task(session, ["episode_0"], "Stack cups.")
    station.service.round()
    station.service.round()
    assert any(
        name.endswith(f"/{session.name}/episode_0/head.mp4") and not name.startswith(f"{KEPT}/{FILED}/")
        for name in station.sent()
    )


def test_a_take_whose_verdict_is_in_wakes_the_worker(station: Station):
    session = make_session(station.out)
    _open(station, session, checking=1)
    station.service._wake.clear()
    _open(station, session, checking=1)
    assert not station.service._wake.is_set()
    _open(station, session, checking=0)
    assert station.service._wake.is_set()
    # Where upload could not start there is nobody to wake, and nothing fails.
    assert UnavailableUpload().observe(recording=False, open_session=session.name, checking=0) is None


def test_sends_now_is_true_for_an_ended_batch_and_for_the_recorders_own_open_one_only():
    assert upload_plan.sends_now(True, "one", None) and upload_plan.sends_now(True, "one", "two")
    assert upload_plan.sends_now(False, "one", "one")
    assert not upload_plan.sends_now(False, "one", "two") and not upload_plan.sends_now(False, "one", None)
    assert not upload_plan.sends_now(None, "one", None) and not upload_plan.sends_now(None, "one", "one")


# --- what the page is told ---------------------------------------------------------------------------------------

NOW = datetime.datetime(2026, 11, 27, 12, 0, tzinfo=datetime.timezone.utc)
TODAY = NOW.date()
KEY = {"where": "keychain", "since": NOW.isoformat(), "by": "alex", "id": "key", "server": "server"}


def _state(**changes) -> dict:
    base = {"auto": True, "paused": False, "key": KEY, "key_gone": None, "key_left": False, "hold": None}
    return {**base, "in_flight": [], "test": None, **changes}


def _told(rows, monkeypatch, **changes) -> dict:
    # The test in force is not what these are about: the station is taken to be ready.
    monkeypatch.setattr(st, "_current_test", lambda snap: {"passed": True, "at": NOW.isoformat()})
    settings = type("Saved", (), {"folder": lambda self, name: "", "saved_at": None, "saved_by": "alex"})()
    monkeypatch.setattr(st, "_setup", lambda snap, at_station: {})
    base = {"now": NOW, "settings": settings, "settings_problem": None, "state": _state(), "rows": list(rows)}
    return st.describe(st.Snapshot(**{**base, **changes}), True)


def _open_row(**changes) -> st.BatchRow:
    base = {
        "session_id": "open",
        "day": TODAY,
        "number": 2,
        "started_at": f"{TODAY}T10:55:00",
        "ended_at": None,
        "ended": False,
        "open_here": True,
        "counts": {"kept": 3},
        "takes": 3,
        "takes_uploaded": 2,
        "bytes": 3000,
        "bytes_uploaded": 2000,
    }
    return st.BatchRow(**{**base, **changes})


def test_an_open_batch_with_a_take_to_send_waits_and_is_never_up_to_date(monkeypatch):
    told = _told([_open_row()], monkeypatch)
    assert told["state"] == "queued" and told["line"]["text"] == "Upload: 1 batch waiting"
    assert told["waiting"] == {"batches": 1, "takes": 1, "bytes": 1000}
    row = told["batches"][0]
    assert row["open"] is True and row["word"] == "Waiting"
    assert row["sentence"] == f"Open since 10:55. {text.open_progress(2, 3)} {text.OPEN_TAKES_GO}"
    off = _told([_open_row()], monkeypatch, state=_state(auto=False))
    assert off["state"] == "waiting" and off["batches"][0]["sentence"].endswith(text.OPEN_TAKES_CAN_GO)
    # One the recorder let go of a moment ago is not sent until it is seen to have ended.
    let_go = _told([replace(_open_row(), ended=None)], monkeypatch)
    assert let_go["state"] == "up_to_date" and text.BATCH_JUST_ENDED in let_go["batches"][0]["sentence"]


def test_an_open_batch_with_everything_so_far_uploaded_says_so_and_is_not_called_uploaded(monkeypatch):
    told = _told([_open_row(takes_uploaded=3, bytes_uploaded=3000)], monkeypatch)
    row = told["batches"][0]
    assert told["state"] == "up_to_date" and row["word"] == "Open" and row["state"] == "not_yet"
    assert row["sentence"] == f"Open since 10:55. {text.open_progress(3, 3)} {text.OPEN_TAKES_GO}"
    assert told["detail"] == f"Today's batch 2 is still open. {text.OPEN_TAKES_GO}"
    assert "when it ends" not in json.dumps(told["batches"])
    recording = _told([_open_row(takes_uploaded=3, bytes_uploaded=3000)], monkeypatch, recording=True)
    assert recording["batches"][0]["sentence"].endswith(text.OPEN_TAKE_RECORDING)


def test_an_open_batch_being_sent_reads_as_every_batch_being_sent(monkeypatch):
    told = _told([_open_row()], monkeypatch, running="open")
    assert told["state"] == "uploading" and told["batches"][0]["word"] == "Uploading"
    assert told["headline"] == "Uploading today's batch 2: 2 of 3 takes."
    paused = _told([_open_row()], monkeypatch, running="open", recording=True)
    assert paused["state"] == "paused_recording" and paused["batches"][0]["word"] == "Paused"


def test_an_open_batch_without_a_key_says_its_takes_wait(monkeypatch):
    gone = {"why": "forgotten", "at": NOW.isoformat(), "by": "alex"}
    told = _told([_open_row()], monkeypatch, state=_state(key=None, key_gone=gone))
    row = told["batches"][0]
    assert row["word"] == "Will wait" and row["sentence"].endswith(text.OPEN_WAITS_FOR_KEY)
    assert "The takes of today's batch 2 wait on this station." in told["detail"]


def test_the_switch_and_the_note_under_the_batches_say_takes_go_as_they_are_saved(monkeypatch):
    told = _told([], monkeypatch)
    assert told["auto"]["sentence"].startswith(text.AUTO_ON)
    assert told["batches_note"] == text.BATCHES_NOTE
    for said in (text.AUTO_ON, text.BATCHES_NOTE, text.END_OF_DAY_WILL_END, text.END_OF_DAY_ENDED):
        assert "uploaded when it ends" not in said and "like every other finished batch" not in said


# --- the time aligner at work on a take that is being sent ------------------------------------------------------


def _stage(station: Station, session: Path, index: int, tail: str = "123-abcd") -> Path:
    """What the aligner has done up to its rename: the take's video linked into a staging folder of its own,
    named as the aligner names it."""
    staging = station.out / f".{session.name}_aligned.staging-{tail}"
    (staging / f"episode_{index}").mkdir(parents=True)
    os.link(session / f"episode_{index}" / "head.mp4", staging / f"episode_{index}" / "head.mp4")
    stamp = (session / f"episode_{index}" / "zarr.json").read_text()
    (staging / f"episode_{index}" / "zarr.json").write_text(stamp)
    return staging


def _publish(station: Station, session: Path, index: int, staging: Path, remove: bool = True) -> None:
    """The aligner's one rename, after which its staging folder is gone (unless it is left, as by a crash)."""
    final = station.out / f"{session.name}_aligned"
    final.mkdir(exist_ok=True)
    os.rename(staging / f"episode_{index}", final / f"episode_{index}")
    if remove:
        staging.rmdir()


def _aligning(tmp_path: Path, stand_in: StandIn) -> tuple[Station, Path]:
    station = Station(tmp_path, stand_in, auto_align=lambda: True)
    session = make_session(station.out)
    add_take(session, 0, "kept")
    _open(station, session)
    _on(station)
    return station, session


def _ends_whole(station: Station, session: Path) -> None:
    """The batch ends, and is then complete at the storage with nothing held."""
    station.service.observe(recording=False, open_session=None)
    for _ in range(3):
        station.service.round()
    told = station.service.describe(True)
    assert told["state"] == "up_to_date" and told["takes_held"]["takes"] == 0
    assert _batch_records(station) != []
    assert f"{ALIGNED}/{FILED}/{session.name}/episode_0/head.mp4" in station.sent()


def test_a_take_the_aligner_is_staging_is_sent_and_never_held(tmp_path: Path, stand_in: StandIn):
    station, session = _aligning(tmp_path, stand_in)
    staging = _stage(station, session, 0)
    station.service.round()
    assert station.puts("episode_0/head.mp4") == 1
    assert station.service.take_states(session.name)[f"{session.name}/episode_0"]["state"] == "uploaded"
    told = station.service.describe(True)
    assert told["takes_held"]["takes"] == 0 and "takes_held" not in [notice["id"] for notice in told["notices"]]
    _publish(station, session, 0, staging)
    station.service.round()
    _ends_whole(station, session)
    assert station.puts(f"{KEPT}", "episode_0/head.mp4") == 1


def test_a_link_the_aligner_makes_while_the_take_is_sent_does_not_hold_it(tmp_path: Path, stand_in: StandIn):
    station, session = _aligning(tmp_path, stand_in)
    staged: list[Path] = []

    def stage_at_the_last_request(method: str, path: str) -> None:
        if method == "PUT" and path.endswith("episode_0.json"):
            station.store.on_request = None
            staged.append(_stage(station, session, 0))

    station.store.on_request = stage_at_the_last_request
    station.service.round()
    assert staged and station.service.take_states(session.name)[f"{session.name}/episode_0"]["state"] == "uploaded"
    _publish(station, session, 0, staged[0])
    station.service.round()
    _ends_whole(station, session)
    assert station.puts(f"{KEPT}", "episode_0/head.mp4") == 1


def test_staging_a_crashed_aligner_left_holds_neither_the_take_nor_a_later_copy(tmp_path: Path, stand_in: StandIn):
    station, session = _aligning(tmp_path, stand_in)
    _stage(station, session, 0, "111-dead")
    station.service.round()
    assert station.puts("episode_0/head.mp4") == 1
    # A later run publishes: the video then has its name in the copy and the one the crash left.
    _publish(station, session, 0, _stage(station, session, 0, "222-live"))
    station.service.round()
    _ends_whole(station, session)


def test_a_take_of_an_ended_batch_aligned_again_later_is_not_held(tmp_path: Path, stand_in: StandIn):
    station, session = _aligning(tmp_path, stand_in)
    station.service.observe(recording=False, open_session=None)
    station.service.round()
    station.service.round()
    assert station.puts("episode_0/head.mp4") == 1
    staging = _stage(station, session, 0)
    # A record written meanwhile makes the batch be planned again, in the middle of the aligner's work.
    add_take(session, 1, "rejected")
    station.service.round()
    assert station.service.describe(True)["takes_held"]["takes"] == 0
    _publish(station, session, 0, staging)
    _ends_whole(station, session)


@pytest.mark.parametrize(
    "where",
    ["outside the recordings", "staging of another take", "another name in staging", "staging that is a link"],
)
def test_a_second_name_that_is_not_the_aligners_still_holds_the_take(station: Station, tmp_path: Path, where: str):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    video = session / "episode_0" / "head.mp4"
    staging = station.out / f".{session.name}_aligned.staging-123-abcd"
    if where == "outside the recordings":
        os.link(video, tmp_path / "backup.mp4")
    elif where == "staging of another take":
        (staging / "episode_7").mkdir(parents=True)
        os.link(video, staging / "episode_7" / "head.mp4")
    elif where == "another name in staging":
        (staging / "episode_0").mkdir(parents=True)
        os.link(video, staging / "episode_0" / "other.mp4")
    else:
        (tmp_path / "elsewhere" / "episode_0").mkdir(parents=True)
        os.link(video, tmp_path / "elsewhere" / "episode_0" / "head.mp4")
        staging.symlink_to(tmp_path / "elsewhere")
    assert upload_plan.why_held(session / "episode_0") == upload_plan.LINKED
    _open(station, session)
    _on(station)
    station.service.round()
    assert station.sent() == [] and station.service.describe(True)["takes_held"]["takes"] == 1


def test_the_aligners_names_are_known_for_the_take_and_for_its_copy(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    take = session / "episode_0"
    staging = _stage(station, session, 0)
    assert upload_plan.why_held(take) is None
    assert "head.mp4" in [name for name, _path in upload_plan.take_files(take)]
    # Published with the staging left behind: the copy's video has the take's name and the one left.
    left = _stage(station, session, 0, "999-left")
    _publish(station, session, 0, staging)
    copy = station.out / f"{session.name}_aligned" / "episode_0"
    assert left.is_dir() and os.lstat(copy / "head.mp4").st_nlink == 3
    assert upload_plan.why_held(copy) is None and upload_plan.why_held(take) is None
    assert "head.mp4" in [name for name, _path in upload_plan.take_files(copy)]
    # The name is the aligner's own statement of it, not a second one here.
    from egocap.recording.aligned_writer import staging_prefix

    assert left.name.startswith(staging_prefix(f"{session.name}_aligned"))


def test_a_batch_not_seen_to_have_ended_is_not_looked_into_unless_it_was_this_recorders(
    tmp_path: Path, stand_in: StandIn, monkeypatch
):
    from egocap_web import upload_service as service_module

    station = Station(tmp_path, stand_in, watch_seconds=30.0, auto_align=lambda: True)
    own = make_session(station.out)
    add_take(own, 0, "kept")
    _open(station, own)
    _on(station)
    station.service.round()
    other = make_session(station.out, own.name.replace("abc123", "other0"))
    add_take(other, 0, "kept")
    asked: list[str] = []
    real = service_module.aligned_copy

    def noted(take):
        asked.append(take.location.split("/")[0])
        return real(take)

    monkeypatch.setattr(service_module, "aligned_copy", noted)
    station.service.observe(recording=False, open_session=None)
    station.service.round()
    rows = {row["id"]: row for row in station.service.describe(True)["batches"]}
    # Neither is seen to have ended yet. The one this recorder let go of keeps what was uploaded of it.
    assert rows[own.name]["open"] is False and rows[own.name]["takes_uploaded"] == 1
    assert other.name not in asked and rows[other.name]["takes_uploaded"] == 0
    assert station.puts("other0") == 0


def test_a_take_that_is_asked_for_holds_the_uploader_at_once(station: Station):
    station.service.observe(recording=False, open_session=None)
    station.service.take_asked_for()
    assert station.service._recording is True and station.service.describe(True)["recording"] is True
    # The next word from the event loop says what the recorder says by then.
    station.service.observe(recording=False, open_session=None)
    assert station.service._recording is False
    assert UnavailableUpload().take_asked_for() is None


def test_a_copy_published_between_the_look_at_the_staging_and_the_look_at_the_copy_holds_nothing(
    station: Station, monkeypatch
):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    staging = _stage(station, session, 0)
    real, published = upload_plan._is_that_file, []

    def publishes_after_the_staging_is_seen(found, place):
        there = real(found, place)
        if there and not published and place.is_relative_to(staging):
            # The aligner's one rename, right now: the same name is then found at the copy as well.
            published.append(place)
            _publish(station, session, 0, staging)
        return there

    monkeypatch.setattr(upload_plan, "_is_that_file", publishes_after_the_staging_is_seen)
    assert upload_plan.why_held(session / "episode_0") is None
    assert published


def test_a_second_name_elsewhere_is_looked_for_a_few_times_and_then_holds_the_take(
    station: Station, tmp_path: Path, monkeypatch
):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    _stage(station, session, 0)
    os.link(session / "episode_0" / "head.mp4", tmp_path / "backup.mp4")
    real, looks = upload_plan._aligner_names, []

    def counted(directory, path):
        looks.append(path.name)
        return real(directory, path)

    monkeypatch.setattr(upload_plan, "_aligner_names", counted)
    assert upload_plan.why_held(session / "episode_0") == upload_plan.LINKED
    assert looks.count("head.mp4") == upload_plan._NAME_LOOKS


def test_the_batch_before_a_new_batch_keeps_what_went_of_it_until_it_is_seen_to_have_ended(
    tmp_path: Path, stand_in: StandIn
):
    station = Station(tmp_path, stand_in, watch_seconds=30.0)
    first = make_session(station.out)
    add_take(first, 0, "kept")
    _open(station, first)
    _on(station)
    station.service.round()
    # New batch: the recorder goes straight from the one to the next.
    second = make_session(station.out, first.name.replace("abc123", "def456"))
    _open(station, second)
    station.service.round()
    rows = {row["id"]: row for row in station.service.describe(True)["batches"]}
    assert rows[first.name]["open"] is False and rows[second.name]["open"] is True
    assert rows[first.name]["takes_uploaded"] == 1 and rows[first.name]["bytes"] > 0


def test_a_batch_let_go_of_while_it_is_sent_sends_no_further_take_until_it_is_seen_to_have_ended(
    tmp_path: Path, stand_in: StandIn
):
    station = Station(tmp_path, stand_in, watch_seconds=30.0)
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    _open(station, session)
    _on(station)

    def let_go(method: str, path: str) -> None:
        if method == "PUT" and "/episode_0/" in path:
            station.store.on_request = None
            station.service.observe(recording=False, open_session=None)

    station.store.on_request = let_go
    station.service.round()
    # The take on its way was finished; the next one waits for the batch's end to be seen.
    states = station.service.take_states(session.name)
    assert states[f"{session.name}/episode_0"]["state"] == "uploaded"
    assert station.puts("episode_1/head.mp4") == 0
