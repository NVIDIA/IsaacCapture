# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A quarantined take at the head of the queue never freezes the uploads behind it."""

from __future__ import annotations

from pathlib import Path

import pytest

from egocap_web import upload_client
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


def _dropping_one_listed_file(monkeypatch, marker: str) -> list[int]:
    """Make the first listing under ``marker`` omit one file, as a storage still settling would."""
    real, omitted = upload_client.Storage.sizes, [0]

    def sizes(self, prefix: str) -> dict[str, int]:
        found = real(self, prefix)
        if marker in prefix and not omitted[0] and found:
            omitted[0] += 1
            found.pop(sorted(found)[0])
        return found

    monkeypatch.setattr(upload_client.Storage, "sizes", sizes)
    return omitted


def test_a_clean_queue_with_a_quarantined_take_first_sends_everything_in_order(station: Station):
    first, later = _queue(station)
    station.set_up()
    _upload(station)
    assert station.state() == "up_to_date"
    order = _order(station)
    assert order == [
        f"{ASIDE}/{FILED}/_quarantine/{first.name}/episode_0",
        f"incoming/bench/{FILED}/{first.name}/episode_1",
        f"incoming/bench/{FILED}/{later.name}/episode_0",
    ]


def test_a_listing_that_omits_a_quarantined_file_sets_only_that_take_aside_and_it_is_sent_again(
    station: Station, monkeypatch
):
    first, later = _queue(station)
    station.set_up()
    omitted = _dropping_one_listed_file(monkeypatch, "_quarantine")
    states: list[str] = []
    station.store.on_request = lambda _method, _path: states.append(station.state())
    _upload(station)
    station.store.on_request = None
    assert omitted == [1]
    # Neither a stop nor a hold: the take is said as set aside, and the takes behind it arrived.
    assert not set(states) & set(STOPPING)
    described = station.service.describe(True)
    assert described["state"] == "takes_held" and described["headline"] == text.takes_set_aside(1)
    assert described["takes_held"] == {"batches": 1, "takes": 1}
    assert (
        station.puts(f"{first.name}/episode_1/head.mp4") == 1
        and station.puts(f"{later.name}/episode_0/head.mp4") == 1
    )
    assert station.sent(f"{ASIDE}/.upload-records/") == []
    # The listing is whole the next time: the take goes again, and nothing else is sent twice.
    _upload(station)
    assert station.state() == "up_to_date"
    assert (
        station.puts(f"{first.name}/episode_1/head.mp4") == 1
        and station.puts(f"{later.name}/episode_0/head.mp4") == 1
    )
    assert station.puts("_quarantine", "episode_0/head.mp4") == 2
    assert any(name.startswith(f"{ASIDE}/.upload-records/") for name in station.sent())


def test_a_refused_flagged_folder_holds_the_destination_and_a_new_test_lets_the_queue_go_on(station: Station):
    first, later = _queue(station)
    station.set_up()
    station.store.keys["example-key-id"].no_writing_under = (ASIDE,)
    _upload(station)
    # A held destination, not a dead worker: nothing is sent behind the take that was refused.
    described = station.service.describe(True)
    assert described["state"] == "held"
    assert described["headline"] == "This key may not write to the folder for flagged and quarantined takes."
    assert station.puts("_quarantine", "episode_0/head.mp4") == 1
    assert station.puts(f"{first.name}/episode_1/head.mp4") == 0 and station.puts(f"{later.name}/episode_0") == 0
    assert not [name for name in station.sent() if "/.upload-records/" in name]
    station.service.round()
    assert station.puts("_quarantine", "episode_0/head.mp4") == 1
    # The key may write there again: the test lifts the hold and a press sends the whole queue.
    station.store.keys["example-key-id"].no_writing_under = ()
    station.service.start_test()
    station.service.round()
    _upload(station)
    assert station.state() == "up_to_date"
    assert _order(station)[-3:][0] == f"{ASIDE}/{FILED}/_quarantine/{first.name}/episode_0"
    assert (
        station.puts(f"{first.name}/episode_1/head.mp4") == 1
        and station.puts(f"{later.name}/episode_0/head.mp4") == 1
    )
