# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What a press is good for: Upload now, Pause and Carry on, and what the answer to a command says.

A press of Upload now asks for what waits to go with the key, the settings and the test of that moment. It
does not carry over to another key, other settings, another storage or a hold. A pause and its Carry on belong
to one run. The answer to a command describes what the command made. The worker thread is the real one here.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from egocap_web.upload_service import UploadRefused
from tests.backend.conftest import STAND_IN_BUCKET, STAND_IN_KEY_ID, STAND_IN_SECRET
from tests.backend.upload_fakes import Station, add_take, make_session, session_name
from tests.support.s3_stand_in import Key, StandIn


def _station(tmp_path: Path, store: StandIn, batches: int = 2, **options) -> Station:
    """A station with batches of one take each, large enough to be sent in parts."""
    station = Station(tmp_path, store, look_seconds=0.1, **options)
    for index in range(batches):
        session = make_session(station.out, session_name(clock=f"08{index:02d}00", tail=f"batch{index}"))
        add_take(session, 0, "kept", size=60_000)
    return station


def _takes_at(store: StandIn) -> int:
    """How many takes' videos a storage holds whole."""
    return len([name for name in store.names(STAND_IN_BUCKET) if name.endswith("head.mp4")])


def _once_at(store: StandIn, marker: str, act) -> None:
    """Call ``act`` once, when the first request whose address holds ``marker`` arrives at the storage."""
    seen: list[int] = []

    def on_request(_method: str, path: str) -> None:
        if marker in path and not seen:
            seen.append(1)
            act()

    store.on_request = on_request


def _stays(station: Station, state: str, store: StandIn, takes: int, seconds: float = 0.8) -> None:
    """The station stays in ``state`` with ``takes`` at the storage for a while in which the worker looks
    several times: nothing is sent behind anyone's back."""
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        assert (station.state(), _takes_at(store)) == (state, takes)
        time.sleep(0.05)


@pytest.fixture
def worker(tmp_path: Path, stand_in: StandIn):
    station = _station(tmp_path, stand_in)
    station.set_up()
    station.service.start()
    yield station
    stand_in.on_request = None
    station.service.close()


def test_a_press_does_not_outlive_forget_key_and_a_new_key(worker: Station, stand_in: StandIn):
    _once_at(stand_in, "partNumber=2", lambda: worker.service.forget_key("sam"))
    worker.service.upload_now()
    worker.wait_for(lambda: worker.state() == "key_forgotten")
    assert worker.service.describe(True)["auto"]["on"] is False and worker.service._requested is False
    before = _takes_at(stand_in)
    # A key is entered again and tested. Nobody presses Upload now, and the switch is off throughout.
    worker.service.save_key(worker.key(), "alex")
    worker.service.start_test()
    worker.wait_for(lambda: worker.state() == "waiting")
    _stays(worker, "waiting", stand_in, before)
    # A press of its own sends what waits.
    worker.service.upload_now()
    worker.wait_for(lambda: worker.state() == "up_to_date")
    assert _takes_at(stand_in) == 2


def test_a_press_is_never_carried_to_another_storage(tmp_path: Path, stand_in: StandIn):
    other = StandIn()
    other.buckets.add(STAND_IN_BUCKET)
    other.keys[STAND_IN_KEY_ID] = Key(STAND_IN_SECRET)
    station = _station(tmp_path, stand_in)
    station.set_up()
    station.service.start()
    try:
        _once_at(stand_in, "partNumber=2", lambda: station.service.forget_key("sam"))
        station.service.upload_now()
        station.wait_for(lambda: station.state() == "key_forgotten")
        stand_in.on_request = None
        at_first = _takes_at(stand_in)
        # The station is pointed at another storage, a key is entered for it and tested.
        station.service.save_settings(station.settings(endpoint=other.url), "alex", merge=False)
        station.service.save_key(station.key(), "alex")
        station.service.start_test()
        station.wait_for(lambda: station.state() == "waiting")
        # With the switch off and no new press, nothing goes to the new storage, and nothing more to the old.
        _stays(station, "waiting", other, 0)
        assert _takes_at(stand_in) == at_first
        assert not [path for method, path, _headers in other.requests if method == "PUT" and "head.mp4" in path]
    finally:
        station.service.close()
        other.close()


@pytest.mark.parametrize("command", ["new settings", "a new key"])
def test_new_settings_and_a_new_key_drop_a_press_at_once(tmp_path: Path, stand_in: StandIn, command):
    station = _station(tmp_path, stand_in, batches=1, watch_seconds=30.0)
    station.set_up()
    # Pressed while the batch's end is not known yet: the press waits for the look that will tell.
    station.service.upload_now()
    assert station.service._requested is True
    if command == "new settings":
        station.service.save_settings({"read_timeout_s": 30}, "alex", merge=True)
    else:
        station.service.save_key(station.key(), "alex")
    assert station.service._requested is False


def test_a_press_is_dropped_whenever_the_station_is_found_not_ready(tmp_path: Path, stand_in: StandIn):
    station = _station(tmp_path, stand_in, batches=1)
    station.set_up()
    station.service.upload_now()
    # Something else than a command of the page took the test away (its record, edited or lost).
    station.service._state.change(lambda state: state.update(test=None))
    assert station.service._may_send(station.service._epoch) is False and station.service._requested is False
    station.service.start_test()
    station.service.round()
    assert station.state() == "waiting" and _takes_at(stand_in) == 0


def test_a_failed_test_drops_a_press(tmp_path: Path, stand_in: StandIn):
    station = _station(tmp_path, stand_in, batches=1, watch_seconds=30.0)
    station.set_up()
    station.service.upload_now()
    stand_in.keys[STAND_IN_KEY_ID].no_writing_under = ("",)
    station.service.start_test()
    station.service.round()
    assert station.state() == "test_failed" and station.service._requested is False


def test_carry_on_takes_up_the_run_that_pause_stopped_with_the_switch_off(worker: Station, stand_in: StandIn):
    paused_at: list[str] = []

    def pause() -> None:
        worker.service.pause()
        # The answer to Pause says paused, though the request that brought it here has not even ended.
        paused_at.append(worker.state())

    _once_at(stand_in, "partNumber=2", pause)
    worker.service.upload_now()
    worker.wait_for(lambda: bool(paused_at))
    assert paused_at == ["paused"]
    told = worker.service.describe(True)
    assert told["state"] == "paused" and told["detail"].startswith("Nothing is sent until you press Carry on.")
    before = _takes_at(stand_in)
    _stays(worker, "paused", stand_in, before, seconds=0.5)
    # Carry on takes the run up again: no second press of Upload now, and the switch is still off.
    worker.service.resume()
    assert worker.state() != "waiting"
    worker.wait_for(lambda: worker.state() == "up_to_date")
    assert _takes_at(stand_in) == 2 and worker.service.describe(True)["auto"]["on"] is False


def test_a_run_the_switch_began_is_taken_up_by_carry_on_though_the_switch_was_switched_off_meanwhile(
    tmp_path: Path, stand_in: StandIn
):
    station = _station(tmp_path, stand_in)
    station.set_up()
    station.service.set_auto(True)
    _once_at(stand_in, "partNumber=2", station.service.pause)
    station.service.start()
    try:
        station.wait_for(lambda: station.state() == "paused")
        station.service.set_auto(False)
        # The pause and its Carry on belong to one run: what was being sent goes on.
        assert station.service.describe(True)["detail"].startswith("Nothing is sent until you press Carry on.")
        station.service.resume()
        # About to be sent, or already being sent again: never "waiting" for a press.
        assert station.state() in ("queued", "uploading")
        station.wait_for(lambda: station.state() == "up_to_date")
        assert _takes_at(stand_in) == 2
    finally:
        stand_in.on_request = None
        station.service.close()


def test_a_pause_with_nothing_being_sent_is_only_lifted_by_carry_on_and_says_so(tmp_path: Path, stand_in: StandIn):
    station = _station(tmp_path, stand_in, batches=1)
    station.set_up()
    station.service.pause()
    told = station.service.describe(True)
    assert told["state"] == "paused"
    assert told["detail"].startswith(
        "Nothing is sent. Upload automatically is off: press Carry on, then Upload now."
    )
    station.service.resume()
    station.service.round()
    assert station.state() == "waiting" and _takes_at(stand_in) == 0


def test_the_answer_to_upload_now_says_it_is_about_to_be_sent(tmp_path: Path, stand_in: StandIn):
    station = _station(tmp_path, stand_in, batches=1)
    station.set_up()
    assert station.state() == "waiting"
    station.service.upload_now()
    # The worker has not begun: the page is told what the press made, not that it should be pressed again.
    assert station.state() == "queued"
    station.service.round()
    assert station.state() == "up_to_date"


def test_the_answer_to_stop_test_no_longer_says_testing(tmp_path: Path, stand_in: StandIn):
    station = _station(tmp_path, stand_in, batches=0)
    station.set_up(test=False)
    station.service.start()
    reached, let_go = threading.Event(), threading.Event()

    def hold(_method: str, path: str) -> None:
        if "partNumber=1" in path and not reached.is_set():
            reached.set()
            let_go.wait(5.0)

    stand_in.on_request = hold
    try:
        station.service.start_test()
        assert reached.wait(5.0) and station.state() == "testing"
        station.service.stop_test()
        # At once, while the test's last request is still on its way: the test is over for the page.
        told = station.service.describe(True)
        assert told["state"] == "needs_test" and told["test"]["running"] is False
        let_go.set()
        # What the stopped test went on to find is not shown, and not kept.
        _stays(station, "needs_test", stand_in, 0, seconds=0.4)
        assert station.service._state.read()["test"] is None
    finally:
        let_go.set()
        stand_in.on_request = None
        station.service.close()


def test_a_test_asked_for_and_then_overtaken_by_a_changed_address_says_why_the_key_went(
    tmp_path: Path, stand_in: StandIn
):
    other = StandIn()
    station = _station(tmp_path, stand_in, batches=0)
    station.set_up()
    try:
        station.service.start_test()
        station.service.save_settings(station.settings(endpoint=other.url), "alex", merge=False)
        station.service.round()
        told = station.service.describe(True)
        assert other.requests == [] and told["state"] == "key_dropped"
        # The key went because the address changed, and that is what stays said: not that someone took it
        # out of the keychain behind the page's back.
        assert "a key is kept for the storage it was entered for" in told["setup"]["key"]["sentence"]
        assert "removed there" not in told["setup"]["key"]["sentence"]
        with pytest.raises(UploadRefused):
            station.service.start_test()
    finally:
        other.close()
