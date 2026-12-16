# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What operator pages report seeing of the LiveKit cameras: kept per page, aged, and the best one read."""

from __future__ import annotations

import pytest

from egocap_web.livekit_sightings import (
    FRESH_SECONDS,
    MAX_PAGES,
    MAX_STREAMS,
    NO_TRACK,
    NOT_CONNECTED,
    RECEIVING,
    SILENT,
    LiveKitSightings,
    SightingError,
)


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _sightings() -> tuple[LiveKitSightings, _Clock]:
    clock = _Clock()
    return LiveKitSightings(clock), clock


def test_nothing_is_known_of_a_camera_until_a_page_reports_it():
    sightings, _ = _sightings()
    assert sightings.seen() == {}
    sightings.report("page-a", {"Head left": RECEIVING})
    assert sightings.seen() == {"Head left": RECEIVING}


def test_a_page_replaces_its_own_report_and_a_stream_it_stops_naming_is_no_longer_known():
    sightings, _ = _sightings()
    sightings.report("page-a", {"Head left": RECEIVING, "Left wrist": SILENT})
    sightings.report("page-a", {"Head left": NO_TRACK})
    assert sightings.seen() == {"Head left": NO_TRACK}
    sightings.report("page-a", {})
    assert sightings.seen() == {}


def test_a_report_speaks_for_a_camera_only_while_it_is_fresh():
    sightings, clock = _sightings()
    sightings.report("page-a", {"Head left": RECEIVING})
    clock.now += FRESH_SECONDS
    assert sightings.seen() == {"Head left": RECEIVING}
    clock.now += 0.1
    # The page closed, or went out of view and stopped reporting: nobody is watching the camera any more.
    assert sightings.seen() == {}


@pytest.mark.parametrize(
    ("first", "second", "best"),
    [
        (SILENT, RECEIVING, RECEIVING),
        (RECEIVING, NOT_CONNECTED, RECEIVING),
        (NO_TRACK, SILENT, SILENT),
        (NOT_CONNECTED, NO_TRACK, NO_TRACK),
        (NOT_CONNECTED, NOT_CONNECTED, NOT_CONNECTED),
    ],
)
def test_one_page_receiving_frames_shows_they_arrive_whatever_another_page_fails_to_show(first, second, best):
    sightings, clock = _sightings()
    sightings.report("page-a", {"Head left": first})
    sightings.report("page-b", {"Head left": second, "Left wrist": SILENT})
    assert sightings.seen() == {"Head left": best, "Left wrist": SILENT}
    # A stale report does not count, however good it was.
    clock.now += FRESH_SECONDS - 1
    sightings.report("page-b", {"Head left": second})
    clock.now += 2
    assert sightings.seen() == {"Head left": second}


def test_the_pages_remembered_are_bounded_and_the_one_silent_longest_gives_way():
    sightings, _ = _sightings()
    for index in range(MAX_PAGES):
        sightings.report(f"page-{index}", {f"cam-{index}": RECEIVING})
    # Reporting again makes a page the newest, so it is not the one to go.
    sightings.report("page-0", {"cam-0": RECEIVING})
    sightings.report("page-new", {"cam-new": RECEIVING})
    seen = sightings.seen()
    assert len(seen) == MAX_PAGES and "cam-1" not in seen
    assert {"cam-0", "cam-new", f"cam-{MAX_PAGES - 1}"} <= set(seen)


_STATES = "each stream must be one of receiving, silent, no_track, not_connected"


@pytest.mark.parametrize(
    ("page", "streams", "reason"),
    [
        (None, {}, "page must be a short text id"),
        ("", {}, "page must be a short text id"),
        ("p" * 129, {}, "page must be a short text id"),
        (7, {}, "page must be a short text id"),
        ("page-a", None, f"streams must be an object of at most {MAX_STREAMS} stream names"),
        ("page-a", ["Head left"], f"streams must be an object of at most {MAX_STREAMS} stream names"),
        (
            "page-a",
            {f"cam-{index}": RECEIVING for index in range(MAX_STREAMS + 1)},
            f"streams must be an object of at most {MAX_STREAMS} stream names",
        ),
        ("page-a", {"c" * 129: RECEIVING}, "a stream name is too long"),
        ("page-a", {"Head left": "fine"}, "each stream must be one of receiving, silent, no_track, not_connected"),
        ("page-a", {"Head left": 30}, "each stream must be one of receiving, silent, no_track, not_connected"),
        (
            "page-a",
            {"Head left": ["receiving"]},
            "each stream must be one of receiving, silent, no_track, not_connected",
        ),
    ],
)
def test_a_malformed_report_is_refused_with_the_reason_and_changes_nothing(page, streams, reason):
    sightings, _ = _sightings()
    sightings.report("page-a", {"Head left": RECEIVING})
    with pytest.raises(SightingError) as refused:
        sightings.report(page, streams)
    assert refused.value.public_message == reason
    assert sightings.seen() == {"Head left": RECEIVING}
