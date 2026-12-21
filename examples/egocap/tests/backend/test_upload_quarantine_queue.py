# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A quarantined take at the head of the queue: a persistent listing omission sets only it aside, a 403 holds."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from egocap_web import upload_text as text
from tests.backend.upload_fakes import FILED, FOLDERS, Station, add_take, make_session, session_name
from tests.support.s3_stand_in import StandIn

ASIDE = FOLDERS["flagged_folder"]
STOPPING = ("stopped", "paused", "held")


@pytest.fixture
def station(tmp_path: Path, stand_in: StandIn) -> Station:
    return Station(tmp_path, stand_in)


def _queue(station: Station) -> tuple[Path, Path]:
    """A valid quarantined take, then a kept take, then a later batch."""
    first = make_session(station.out)
    add_take(first, 0, "quarantined")
    add_take(first, 1, "kept")
    later = make_session(station.out, session_name(clock="091500", tail="def456"))
    add_take(later, 0, "kept")
    return first, later


def _order(station: Station) -> list[str]:
    """The video files PUT, in the order they were sent, as episode paths."""
    heads = [path for method, path, _ in station.store.requests if method == "PUT" and "head.mp4" in path]
    return [path.split("example-bucket/", 1)[1].split("/head.mp4")[0] for path in heads]


def _upload(station: Station) -> None:
    station.service.upload_now()
    station.service.round()


def _omitting_from_listings(station: Station, monkeypatch, marker: str) -> dict[str, int]:
    """Make every LIST answer under ``marker`` leave out its first row, as a storage that has not caught up
    does, until ``seen["on"]`` is set to 0. Done in the stand-in's answer, so it holds for however the
    uploader reads the listing."""
    handler = station.store._server.RequestHandlerClass
    real, seen = handler._list, {"on": 1, "lists": 0}

    def listing(self, bucket: str, query: dict[str, str]) -> None:
        if not (seen["on"] and marker in query.get("prefix", "")):
            real(self, bucket, query)
            return
        answer = self._answer

        def without_first_row(status: int, body: bytes = b"", headers=None) -> None:
            seen["lists"] += 1
            answer(status, re.sub(rb"<Contents>.*?</Contents>", b"", body, count=1), headers)

        # The handler serves a whole connection: put the answer back once this one is given.
        self._answer = without_first_row
        try:
            real(self, bucket, query)
        finally:
            del self._answer

    monkeypatch.setattr(handler, "_list", listing)
    return seen


def test_a_persistent_listing_omission_on_the_quarantined_take_sets_only_it_aside_and_siblings_go_on(
    station: Station, monkeypatch
):
    first, later = _queue(station)
    station.set_up()
    seen = _omitting_from_listings(station, monkeypatch, "_quarantine")
    states: list[str] = []
    station.store.on_request = lambda _method, _path: states.append(station.state())
    _upload(station)
    station.store.on_request = None
    assert seen["lists"] >= 1
    # Every read of the listing in the round omitted the row. Neither a stop nor a hold:
    # the take is said as set aside, and the takes behind it arrived.
    assert not set(states) & set(STOPPING)
    described = station.service.describe(True)
    assert described["state"] == "takes_held" and described["headline"] == text.takes_set_aside(1)
    assert described["takes_held"] == {"batches": 1, "takes": 1}
    assert station.puts(f"{first.name}/episode_1/head.mp4") == 1
    assert station.puts(f"{later.name}/episode_0/head.mp4") == 1
    assert station.sent(f"{ASIDE}/.upload-records/") == []
    # The listing is whole at the next press: the take goes again, and nothing else is sent twice.
    seen["on"] = 0
    _upload(station)
    assert station.state() == "up_to_date"
    assert station.puts(f"{first.name}/episode_1/head.mp4") == 1
    assert station.puts(f"{later.name}/episode_0/head.mp4") == 1
    assert any(name.startswith(f"{ASIDE}/.upload-records/") for name in station.sent())
    # The quarantined take went first and is the one sent again; the kept takes follow it in order.
    assert _order(station) == [
        f"{ASIDE}/{FILED}/_quarantine/{first.name}/episode_0",
        f"incoming/bench/{FILED}/{first.name}/episode_1",
        f"incoming/bench/{FILED}/{later.name}/episode_0",
        f"{ASIDE}/{FILED}/_quarantine/{first.name}/episode_0",
    ]


def test_a_refused_flagged_folder_holds_the_whole_destination_and_later_uploads_wait_until_access_returns(
    station: Station,
):
    first, later = _queue(station)
    station.set_up()
    station.store.keys["example-key-id"].no_writing_under = (ASIDE,)
    _upload(station)
    # The hold is destination-wide by design: later uploads wait, not die.
    # Nothing behind the head is sent, and a round changes nothing.
    assert station.state() == "held"
    station.service.round()
    assert station.puts("_quarantine", "episode_0/head.mp4") == 1
    assert station.puts(f"{first.name}/episode_1") == 0 and station.puts(f"{later.name}/episode_0") == 0
    # Lifted and tested, one press sends the whole queue, the quarantined take first.
    station.store.keys["example-key-id"].no_writing_under = ()
    station.service.start_test()
    station.service.round()
    _upload(station)
    assert station.state() == "up_to_date"
    assert _order(station)[1:] == [
        f"{ASIDE}/{FILED}/_quarantine/{first.name}/episode_0",
        f"incoming/bench/{FILED}/{first.name}/episode_1",
        f"incoming/bench/{FILED}/{later.name}/episode_0",
    ]
