# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A stop that passes by itself is tried again on a slow timer; every other stop waits for someone."""

from __future__ import annotations

import datetime
import ssl
from pathlib import Path

import botocore.exceptions
import pytest

from egocap_web import upload_client as client
from egocap_web import upload_service as service_module
from egocap_web import upload_settings as us
from egocap_web import upload_status as status
from egocap_web import upload_text as text
from egocap_web.upload_ledger import LEDGER_DIR
from egocap_web.upload_service import UploadRefused
from tests.backend.upload_fakes import Station, add_take, make_session
from tests.support.s3_stand_in import StandIn

KEY_ID = "example-key-id"
#: The wait the tests' stations are given in place of the spread one.
WAIT = 300.0


class Clock:
    """The uploader's clock for its slow timer, moved by the test."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def station(tmp_path: Path, stand_in: StandIn, clock: Clock) -> Station:
    return Station(tmp_path, stand_in, clock=clock, come_back=lambda stops: WAIT)


def _on(method: str, marker: str):
    return lambda sent, path: sent == method and marker in path


def _answer(status_code: int, code: str) -> botocore.exceptions.ClientError:
    answer = {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status_code}}
    return botocore.exceptions.ClientError(answer, "PutObject")


def _stop(station: Station, auto: bool = True, **fault) -> dict:
    """One kept take whose video the storage fails five times, sent with the switch as given."""
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    station.store.fail(5, matches=_on("PUT", "episode_0/head.mp4"), **fault)
    if auto:
        station.service.set_auto(True)
    else:
        station.service.upload_now()
    station.service.round()
    return station.service.describe(True)


# --- which failures pass by themselves ------------------------------------------------------------------------

URL = "https://storage.example.com"
PASSING = [
    (botocore.exceptions.EndpointConnectionError(endpoint_url=URL), client.UNREACHABLE),
    (botocore.exceptions.ConnectTimeoutError(endpoint_url=URL), client.UNREACHABLE),
    (botocore.exceptions.ReadTimeoutError(endpoint_url=URL), client.UNREACHABLE),
    (botocore.exceptions.ConnectionClosedError(endpoint_url=URL), client.UNREACHABLE),
    (_answer(503, "SlowDown"), client.BUSY),
    (_answer(503, "ServiceUnavailable"), client.BUSY),
    (_answer(409, "OperationAborted"), client.BUSY),
    (_answer(500, "InternalServerError"), client.BUSY),
    (_answer(429, "TooManyRequests"), client.BUSY),
    (_answer(502, "502"), client.BUSY),
    (_answer(400, "Throttling"), client.BUSY),
    (_answer(400, "RequestTimeout"), client.BUSY),
    (_answer(500, "InternalError"), client.BUSY),
    (_answer(429, "429"), client.BUSY),
    (_answer(500, ""), client.BUSY),
    (_answer(502, "BadGateway"), client.BUSY),
    (_answer(503, ""), client.BUSY),
    (_answer(504, "GatewayTimeout"), client.BUSY),
]
STAYING = [
    (botocore.exceptions.ProxyConnectionError(proxy_url=URL), client.UNREACHABLE),
    (botocore.exceptions.HTTPClientError(error="x"), client.UNREACHABLE),
    (botocore.exceptions.ResponseStreamingError(error="x"), client.UNREACHABLE),
    (botocore.exceptions.SSLError(endpoint_url=URL, error="x"), client.TLS_FAILED),
    (_answer(501, "NotImplemented"), client.BUSY),
    (_answer(507, ""), client.BUSY),
    # A status for "later" with a code the table does not know: a storage can report a key or a quota so.
    (_answer(503, "KeyExpired"), client.BUSY),
    (_answer(500, "AuthFailure"), client.BUSY),
    (_answer(503, "QuotaExceeded"), client.BUSY),
    (_answer(502, "GatewayTimeout"), client.BUSY),
    # A code for "later" with a status that cannot mean later.
    (_answer(403, "SlowDown"), client.BUSY),
    (_answer(403, "ServiceUnavailable"), client.BUSY),
    (_answer(404, "InternalError"), client.BUSY),
    (_answer(0, "SlowDown"), client.BUSY),
    # A refusal, a damaged arrival or lost parts stay what they are with a status for "later".
    (_answer(503, "BadDigest"), client.DAMAGED),
    (_answer(500, "NoSuchUpload"), client.BROKEN_PARTS),
    (_answer(503, "ExpiredToken"), client.KEY_EXPIRED),
    (_answer(503, "AccessDenied"), client.FORBIDDEN),
    (_answer(500, "InvalidAccessKeyId"), client.KEY_UNKNOWN),
    (_answer(503, "SignatureDoesNotMatch"), client.REQUEST_REFUSED),
    (_answer(503, "NoSuchBucket"), client.NO_BUCKET),
    (_answer(403, "InvalidAccessKeyId"), client.KEY_UNKNOWN),
    (_answer(400, "ExpiredToken"), client.KEY_EXPIRED),
    (_answer(403, "SignatureDoesNotMatch"), client.REQUEST_REFUSED),
    (_answer(403, "AccessDenied"), client.FORBIDDEN),
    (_answer(403, ""), client.FORBIDDEN),
    (_answer(404, "NoSuchBucket"), client.NO_BUCKET),
    (_answer(403, "RequestTimeTooSkewed"), client.CLOCK),
    (_answer(400, "BadDigest"), client.DAMAGED),
    (_answer(404, "NoSuchUpload"), client.BROKEN_PARTS),
    (_answer(400, "SomethingNew"), client.UNEXPECTED),
    (ValueError("x"), client.UNEXPECTED),
]


def _named(value) -> str:
    return str(value)[:40]


@pytest.mark.parametrize(("raised", "kind"), PASSING, ids=_named)
def test_no_network_and_a_storage_that_is_busy_or_down_for_now_pass_by_themselves(raised, kind):
    failure = client.classify(raised)
    assert (failure.kind, failure.passes_by_itself) == (kind, True)


@pytest.mark.parametrize(("raised", "kind"), STAYING, ids=_named)
def test_every_other_failure_and_every_one_that_cannot_be_told_stays(raised, kind):
    failure = client.classify(raised)
    assert (failure.kind, failure.passes_by_itself) == (kind, False)


def test_a_failure_made_without_saying_so_does_not_pass_by_itself():
    assert client.StorageError(client.UNREACHABLE, "Anything").passes_by_itself is False
    assert client.StorageError(client.DAMAGED, "TagMismatch").passes_by_itself is False


# --- the wait -------------------------------------------------------------------------------------------------


def test_the_wait_is_minutes_doubles_to_a_cap_and_is_spread(monkeypatch):
    monkeypatch.setattr(service_module.random, "uniform", lambda low, high: high)
    waits = [service_module._come_back_after(stops) for stops in (1, 2, 3, 4, 5, 500, 10**6)]
    assert waits == [300.0, 600.0, 1200.0, 1800.0, 1800.0, 1800.0, 1800.0]
    monkeypatch.setattr(service_module.random, "uniform", lambda low, high: low)
    assert service_module._come_back_after(1) == 300.0 * service_module._COME_BACK_SPREAD == 225.0
    monkeypatch.undo()
    drawn = {service_module._come_back_after(1) for _draw in range(50)}
    assert len(drawn) > 1 and all(225.0 <= wait <= 300.0 for wait in drawn)


# --- a stop that passes by itself -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fault", "cause"),
    [
        ({"status": 503, "code": "SlowDown"}, "the storage stayed busy"),
        ({"status": 500, "code": "InternalError"}, "the storage stayed busy"),
        ({"status": 429, "code": "TooManyRequests"}, "the storage stayed busy"),
        ({"cut": True}, "the storage could not be reached"),
    ],
)
def test_a_stop_that_passes_by_itself_says_when_it_is_tried_again(station: Station, clock: Clock, fault, cause):
    described = _stop(station, **fault)
    again = (datetime.datetime.now().astimezone() + datetime.timedelta(seconds=WAIT)).strftime("%H:%M")
    earlier = (datetime.datetime.now().astimezone() + datetime.timedelta(seconds=WAIT - 60)).strftime("%H:%M")
    assert described["state"] == "stopped" and described["ready"]
    headlines = {f"Uploading stopped: {cause}. Trying again at {at}." for at in (again, earlier)}
    assert described["headline"] in headlines
    assert described["detail"].endswith(text.COMES_BACK) and described["steps"][-1] == text.RETRY_AT_ONCE
    assert described["actions"] == ["upload_now"]
    assert described["line"]["shape"] == "retry"
    assert described["line"]["text"].startswith("Upload stopped: trying again at ")
    assert text.clock(described["again_at"]) in (again, earlier)
    (row,) = described["batches"]
    assert row["state"] == "trying_again" and row["word"].startswith("Trying again at ")


def test_the_timer_fires_and_uploading_carries_on_with_nothing_sent_twice(station: Station, clock: Clock):
    session = make_session(station.out)
    for index in range(3):
        add_take(session, index, "kept")
    station.set_up()
    station.store.fail(5, status=503, code="SlowDown", matches=_on("PUT", "episode_1/pico/c/0"))
    station.service.set_auto(True)
    station.service.round()
    assert station.state() == "stopped" and station.puts("episode_1/pico/c/0") == 5
    entry = station.service._ledger.entry(session.name, "takes", f"{session.name}/episode_1")
    assert entry["state"] == "partial" and sorted(entry["done"]) == ["head.mp4", "zarr.json"]
    # Before its time nothing is tried, however many rounds pass.
    clock.now += WAIT - 1
    for _round in range(5):
        station.service.round()
    assert station.state() == "stopped" and station.puts("episode_1/pico/c/0") == 5
    # At its time the stop is lifted and the same round sends what waits.
    clock.now += 1
    station.service.round()
    described = station.service.describe(True)
    assert described["state"] == "up_to_date" and described["again_at"] is None
    assert station.puts("episode_1/pico/c/0") == 6
    # What had arrived before the stop was not sent again: each file once, each take's list once.
    for index in range(3):
        assert station.puts(f"episode_{index}/head.mp4") == 1 and station.puts(f"episode_{index}/zarr.json") == 1
        assert station.puts(".upload-records", f"episode_{index}.json") == 1
    assert station.puts("episode_0/pico/c/0") == 1 and station.puts("episode_2/pico/c/0") == 1


def test_a_storage_that_stays_down_is_tried_seldom_and_ever_more_seldom(tmp_path, stand_in, monkeypatch):
    clock = Clock()
    station = Station(tmp_path, stand_in, clock=clock)
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    requests: list[float] = []

    def busy(self, name, data, checksum=None):
        requests.append(clock.now - 1000.0)
        raise client.classify(_answer(503, "SlowDown"))

    monkeypatch.setattr(client.Storage, "put", busy)
    station.service.set_auto(True)
    # Six hours of rounds, half a minute apart.
    for _round in range(6 * 120):
        station.service.round()
        clock.now += 30.0
    tried_at = sorted(set(requests))
    # Each run tries its one request as often as the settings say, and no more.
    assert all(requests.count(at) == 5 for at in tried_at)
    waits = [later - earlier for earlier, later in zip(tried_at, tried_at[1:])]
    low, cap = service_module._COME_BACK_SPREAD, service_module._COME_BACK_CAP_SECONDS
    # Never sooner than the shortest wait, and from the fourth stop on never sooner than the cap's low end.
    assert tried_at[0] == 0.0 and all(wait >= service_module._COME_BACK_SECONDS * low for wait in waits)
    assert all(wait >= cap * low for wait in waits[3:]) and all(wait <= cap + 30.0 for wait in waits)
    # So in any hour there are at most this many runs, and far fewer once the wait has reached its cap.
    most_an_hour = 3600.0 / (service_module._COME_BACK_SECONDS * low)
    for start in tried_at:
        assert sum(start <= at < start + 3600.0 for at in tried_at) <= most_an_hour
    assert all(sum(start <= at < start + 3600.0 for at in tried_at) <= 4 for start in tried_at[3:])
    assert 9 <= len(tried_at) <= 6 * most_an_hour
    assert station.state() == "stopped" and station.sent() == []


def test_each_stop_in_a_row_is_asked_for_by_its_number_until_something_is_sent(tmp_path, stand_in, clock):
    asked: list[int] = []
    station = Station(tmp_path, stand_in, clock=clock, come_back=lambda stops: asked.append(stops) or WAIT)
    session = make_session(station.out)
    add_take(session, 0, "kept")
    add_take(session, 1, "kept")
    station.set_up()
    station.store.fail(15, status=503, code="SlowDown", matches=_on("PUT", "episode_1/head.mp4"))
    station.service.set_auto(True)
    for _stop_number in range(3):
        station.service.round()
        clock.now += WAIT
    # The first run sent a take before it stopped; the two after it sent nothing.
    assert asked == [1, 2, 3]
    station.service.round()
    assert station.state() == "up_to_date"
    # A run that came through: the next stop is the first of its row again.
    add_take(session, 2, "kept")
    station.store.fail(5, status=503, code="SlowDown", matches=_on("PUT", "episode_2/head.mp4"))
    station.service.round()
    assert asked == [1, 2, 3, 1]
    # And so is the stop after a take got through, though the run then stopped.
    add_take(session, 3, "kept")
    station.store.fail(5, status=503, code="SlowDown", matches=_on("PUT", "episode_3/head.mp4"))
    clock.now += WAIT
    station.service.round()
    assert asked == [1, 2, 3, 1, 1] and station.puts("episode_2/head.mp4") == 6


def test_a_run_that_left_every_batch_alone_sent_nothing_and_does_not_start_the_row_of_stops_anew(
    tmp_path, stand_in, clock
):
    asked: list[int] = []
    station = Station(tmp_path, stand_in, clock=clock, come_back=lambda stops: asked.append(stops) or WAIT)
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    station.store.fail(15, status=503, code="SlowDown", matches=_on("PUT", "episode_0/head.mp4"))
    station.service.set_auto(True)
    for _stop_number in range(2):
        station.service.round()
        clock.now += WAIT
    assert asked == [1, 2] and station.puts("episode_0/head.mp4") == 10
    # The third run finds its only batch reopened by the recorder when it comes to send it: the batch is left
    # alone, and the run comes through without one request to the storage.
    ended, land = station.service._ended.ended, station.service._land_left_behind
    reopened: list[bool] = []

    def landed(epoch):
        reopened.append(True)
        return land(epoch)

    def asked_again(*args, **kwargs):
        answer = ended(*args, **kwargs)
        return (False, *answer[1:]) if reopened else answer

    station.service._land_left_behind = landed
    station.service._ended.ended = asked_again
    station.service.round()
    assert reopened == [True] and station.puts("episode_0/head.mp4") == 10 and station.sent() == []
    # The storage was not heard from, so the stop that follows is the third of its row, not the first.
    station.service._land_left_behind, station.service._ended.ended = land, ended
    reopened.clear()
    clock.now += WAIT
    station.service.round()
    assert asked == [1, 2, 3] and station.puts("episode_0/head.mp4") == 15


def test_retry_now_lifts_a_stop_that_would_be_tried_again_and_starts_the_row_anew(tmp_path, stand_in, clock):
    asked: list[int] = []
    station = Station(tmp_path, stand_in, clock=clock, come_back=lambda stops: asked.append(stops) or WAIT)
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    station.store.fail(15, status=503, code="SlowDown", matches=_on("PUT", "episode_0/head.mp4"))
    station.service.set_auto(True)
    station.service.round()
    clock.now += WAIT
    station.service.round()
    assert asked == [1, 2] and station.state() == "stopped"
    # Pressed long before the timer: tried at once, and the stop that follows is the first of a new row.
    station.service.upload_now()
    station.service.round()
    assert asked == [1, 2, 1] and station.puts("episode_0/head.mp4") == 15 and station.state() == "stopped"
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date" and station.puts("episode_0/head.mp4") == 16


# --- where the station does not send by itself ----------------------------------------------------------------


def test_with_the_switch_off_a_stop_waits_for_retry_now_however_long(station: Station, clock: Clock):
    described = _stop(station, auto=False, status=503, code="SlowDown")
    assert described["headline"] == "Uploading stopped: the storage stayed busy."
    assert described["detail"].endswith(text.NOT_BY_ITSELF_OFF) and described["steps"][-1] == "Press Retry now."
    assert described["line"] == {"text": "Upload needs attention", "shape": "attention"}
    assert described["again_at"] is None and described["batches"][0]["word"] == "Stopped"
    for _hour in range(48):
        clock.now += 3600.0
        station.service.round()
    assert station.state() == "stopped" and station.puts("episode_0/head.mp4") == 5
    # Switched on, the station sends by itself again, and the wait is long over.
    station.service.set_auto(True)
    assert station.service.describe(True)["headline"].endswith("Trying again shortly.")
    station.service.round()
    assert station.state() == "up_to_date" and station.puts("episode_0/head.mp4") == 6


def test_a_stop_is_not_lifted_while_uploading_is_paused(station: Station, clock: Clock):
    _stop(station, status=503, code="SlowDown")
    station.service.pause()
    clock.now += 10 * WAIT
    station.service.round()
    described = station.service.describe(True)
    assert described["state"] == "stopped" and described["detail"].endswith(text.NOT_BY_ITSELF_PAUSED)
    assert described["line"]["shape"] == "attention" and station.puts("episode_0/head.mp4") == 5
    # Retry now lifts the pause and the stop together, as it always did.
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date"


def test_a_stop_is_not_lifted_while_a_take_is_being_recorded(station: Station, clock: Clock):
    _stop(station, status=503, code="SlowDown")
    clock.now += WAIT
    station.service.observe(recording=True, open_session=None)
    # Asked of the come-back itself first: were the stop lifted, the round below would wait at the take's
    # gate for good, and this test would hang where it should fail.
    station.service._come_back()
    assert station.service._stopped is not None
    station.service.round()
    described = station.service.describe(True)
    assert described["state"] == "stopped" and station.puts("episode_0/head.mp4") == 5
    assert described["headline"].endswith("Trying again shortly.")
    assert described["line"]["text"] == "Upload stopped: trying again shortly"
    assert described["batches"][0]["word"] == "Trying again shortly"
    station.service.observe(recording=False, open_session=None)
    station.service.round()
    assert station.state() == "up_to_date"


def test_a_failed_test_holds_a_stop_until_a_test_passes(station: Station, clock: Clock):
    _stop(station, status=503, code="SlowDown")
    station.store.fail(1, cut=True)
    station.service.start_test()
    station.service.round()
    assert station.state() == "test_failed"
    clock.now += 10 * WAIT
    station.service.round()
    assert station.state() == "test_failed" and station.puts("episode_0/head.mp4") == 5
    # The stop is still there under the failed test, and a passing test lifts both.
    assert station.service._stopped is not None
    station.service.start_test()
    station.service.round()
    assert station.state() == "up_to_date"


def test_a_restart_lifts_a_stop_as_it_always_did_and_keeps_a_hold(station: Station, clock: Clock):
    _stop(station, status=503, code="SlowDown")
    restarted = station.new_service()
    restarted.round()
    assert restarted.describe(True)["state"] == "up_to_date" and station.puts("episode_0/head.mp4") == 6
    # A refusal that someone must act on is in the saved state, and no restart lifts it.
    station.store.keys[KEY_ID].no_writing_under = ("",)
    session = make_session(station.out, "session_20261127-101500_def456")
    add_take(session, 0, "kept")
    restarted.round()
    assert restarted.describe(True)["state"] == "held"
    again = station.new_service()
    again.round()
    assert again.describe(True)["state"] == "held"


# --- stops and holds that never come back by themselves -------------------------------------------------------


def _never_again(station: Station, clock: Clock, state: str) -> None:
    """Run the clock for a month of rounds and see that nothing more reached the storage."""
    described = station.service.describe(True)
    assert described["state"] == state and described["again_at"] is None
    assert described["line"]["shape"] == "attention"
    before = len(station.store.requests)
    for _day in range(30):
        clock.now += 86400.0
        station.service.round()
    assert station.state() == state and len(station.store.requests) == before


@pytest.mark.parametrize(
    ("fault", "headline"),
    [
        ({"status": 403, "code": "AccessDenied"}, "This key may not write to the folder for kept takes."),
        ({"status": 403, "code": "SignatureDoesNotMatch"}, "The storage knows this key, but refused the request."),
        ({"status": 403, "code": "InvalidAccessKeyId"}, "The storage does not know this access key."),
        ({"status": 404, "code": "NoSuchBucket"}, "The storage has no bucket of the name that is set."),
        ({"status": 400, "code": "SomethingNew"}, text.FAILURES[client.UNEXPECTED]["headline"]),
    ],
)
def test_a_refusal_someone_must_act_on_is_held_and_never_tried_again(station, clock, fault, headline):
    described = _stop(station, **fault)
    assert described["headline"] == headline and not described["ready"]
    assert station.puts("episode_0/head.mp4") == 1
    _never_again(station, clock, "held")
    with pytest.raises(UploadRefused):
        station.service.upload_now()


@pytest.mark.parametrize(
    ("fault", "cause"),
    [
        ({"status": 501, "code": "NotImplemented"}, "the storage stayed busy"),
        ({"status": 507, "code": "InsufficientStorage"}, "the storage stayed busy"),
        ({"status": 503, "code": "KeyExpired"}, "the storage stayed busy"),
        ({"status": 403, "code": "SlowDown"}, "the storage stayed busy"),
    ],
)
def test_a_failure_that_cannot_be_told_to_pass_stays_stopped_until_retry_now(station, clock, fault, cause):
    described = _stop(station, **fault)
    assert described["headline"] == f"Uploading stopped until this is fixed: {cause}."
    assert described["detail"].endswith(text.STAYS_STOPPED) and described["steps"][-1] == "Press Retry now."
    assert described["batches"][0]["word"] == "Stopped" and station.puts("episode_0/head.mp4") == 5
    _never_again(station, clock, "stopped")
    # Retry now works as ever.
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date" and station.puts("episode_0/head.mp4") == 6


@pytest.mark.parametrize("status", [503, 400])
def test_files_that_keep_arriving_damaged_for_one_take_set_it_aside_and_do_not_stop(station, status):
    described = _stop(station, status=status, code="BadDigest")
    assert described["state"] == "takes_held" and described["headline"] == text.takes_set_aside(1)
    assert station.puts("episode_0/head.mp4") == 5
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date" and station.puts("episode_0/head.mp4") == 6


def test_a_certificate_that_fails_mid_upload_is_held_and_never_tried_again(station, clock, monkeypatch):
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    station.service.set_auto(True)

    def refuse(self, name, data, checksum=None):
        raise client.classify(
            botocore.exceptions.SSLError(endpoint_url=URL, error=ssl.SSLCertVerificationError(1, "verify failed"))
        )

    monkeypatch.setattr(client.Storage, "put", refuse)
    station.service.round()
    assert station.service.describe(True)["headline"] == "The storage's certificate could not be verified."
    _never_again(station, clock, "held")


def test_a_proxy_that_refuses_stays_stopped(station: Station, clock: Clock, monkeypatch):
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    station.service.set_auto(True)

    def refuse(self, name, data, checksum=None):
        raise client.classify(botocore.exceptions.ProxyConnectionError(proxy_url=URL))

    monkeypatch.setattr(client.Storage, "put", refuse)
    station.service.round()
    assert station.service.describe(True)["headline"] == (
        "Uploading stopped until this is fixed: the storage could not be reached."
    )
    _never_again(station, clock, "stopped")


def test_a_take_with_a_file_that_cannot_be_read_is_set_aside_until_it_can(station: Station):
    session = make_session(station.out)
    add_take(session, 0, "kept")
    station.set_up()
    (session / "episode_0" / "head.mp4").chmod(0)
    station.service.set_auto(True)
    station.service.round()
    described = station.service.describe(True)
    assert described["state"] == "takes_held" and described["headline"] == text.takes_set_aside(1)
    assert described["detail"] == text.TAKES_SET_ASIDE_DETAIL
    (session / "episode_0" / "head.mp4").chmod(0o644)
    station.service.upload_now()
    station.service.round()
    assert station.state() == "up_to_date"


def test_a_ledger_that_cannot_be_written_as_on_a_full_disk_stays_stopped(station: Station, clock: Clock):
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    (station.out / ".egocap").mkdir()
    (station.out / LEDGER_DIR).write_text("in the way")
    station.service.set_auto(True)
    station.service.round()
    assert (
        "until this is fixed: the list of what was uploaded could not be written"
        in (station.service.describe(True)["headline"])
    )
    _never_again(station, clock, "stopped")


def test_a_keychain_that_refuses_is_held_and_never_tried_again(station: Station, clock: Clock):
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    station.keychain.failing.add("get")
    station.service.set_auto(True)
    station.service.round()
    assert station.service.describe(True)["headline"] == text.FAILURES["keychain"]["headline"]
    _never_again(station, clock, "held")


def test_settings_the_station_refuses_are_never_tried(station: Station, clock: Clock):
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    station.service.set_auto(True)
    (station.config / "station-upload.json").chmod(0o644)
    station.service.round()
    assert station.service.describe(True)["headline"] == text.FAILURES[us.NOT_PRIVATE]["headline"]
    _never_again(station, clock, "settings_refused")


def test_a_stop_from_an_earlier_version_of_the_snapshot_reads_as_one_that_stays():
    stopped = {"kind": client.UNREACHABLE, "batch": None, "tries": 5}
    state = {"auto": True, "paused": False, "key": None, "key_gone": None, "test": None, "hold": None}
    snap = status.Snapshot(
        now=datetime.datetime.now().astimezone(), settings=None, settings_problem=None, state=state, rows=[]
    )
    snap.stopped = stopped
    assert status._comes_back(snap) is False


def test_a_time_of_day_that_is_already_past_is_never_shown():
    # The wait stands still while the computer sleeps: the worker still has seconds to go, the clock on the
    # wall is past the time noted at the stop.
    now = datetime.datetime.now().astimezone()
    state = {"auto": True, "paused": False, "key": None, "key_gone": None, "test": None, "hold": None}
    snap = status.Snapshot(now=now, settings=None, settings_problem=None, state=state, rows=[])
    past = (now - datetime.timedelta(minutes=20)).isoformat(timespec="seconds")
    ahead = (now + datetime.timedelta(minutes=4)).isoformat(timespec="seconds")
    snap.stopped = {"kind": client.BUSY, "batch": None, "tries": 5, "again_at": past, "again_in_s": 240.0}
    assert status._again(snap) == "shortly"
    snap.stopped["again_at"] = ahead
    assert status._again(snap) == f"at {text.clock(ahead)}"
    snap.stopped["again_in_s"] = 0.0
    assert status._again(snap) == "shortly"
    # A time stored without its offset cannot be held against now, and is not shown either.
    snap.stopped.update(again_at=ahead[:19], again_in_s=240.0)
    assert status._again(snap) == "shortly" and text.instant(None) is None and text.instant("x") is None
