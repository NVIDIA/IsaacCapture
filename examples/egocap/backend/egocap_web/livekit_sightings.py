# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What operator pages last saw of each LiveKit camera, for the station checklist.

The backend joins a LiveKit room only for the length of a take or of a live check of the head calibration, so
the rest of the time it receives nothing from a camera that arrives that way. The page is in the room all the
time, to show the picture. A page that holds the run's control token therefore tells the backend what its preview
is receiving of each stream, and the checklist reads the best report that is still fresh.

A report is one browser's observation, not the recorder's. It can show that frames are arriving; it cannot show
that the recorder would fail to receive them, so the checklist never holds a take on one (see setup_checks.py).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

#: What a page can say of one stream, best first: frames are being shown; the track is subscribed and no frame
#: arrives; the sender has not published the track; the page is not in the room.
RECEIVING, SILENT, NO_TRACK, NOT_CONNECTED = "receiving", "silent", "no_track", "not_connected"
_BEST_FIRST = (RECEIVING, SILENT, NO_TRACK, NOT_CONNECTED)

#: How long a report speaks for a camera. The page reports every couple of seconds while it is in view, so a
#: report this old means no page is watching any more.
FRESH_SECONDS = 6.0
#: Pages remembered at once and streams per report: a station has a few of each, and the bounds keep a caller
#: from growing the table.
MAX_PAGES = 8
MAX_STREAMS = 16
_MAX_NAME_CHARS = 128


class SightingError(ValueError):
    """A report that was refused, with a public reason."""

    @property
    def public_message(self) -> str:
        """The reason, safe to return to the caller."""
        return str(self)


def _checked(page: Any, streams: Any) -> tuple[str, dict[str, str]]:
    """A report's page id and what it saw per stream, or a refusal naming what is malformed."""
    if not isinstance(page, str) or not 0 < len(page) <= _MAX_NAME_CHARS:
        raise SightingError("page must be a short text id")
    if not isinstance(streams, dict) or len(streams) > MAX_STREAMS:
        raise SightingError(f"streams must be an object of at most {MAX_STREAMS} stream names")
    for name, seen in streams.items():
        if len(name) > _MAX_NAME_CHARS:
            raise SightingError("a stream name is too long")
        if seen not in _BEST_FIRST:
            raise SightingError(f"each stream must be one of {', '.join(_BEST_FIRST)}")
    return page, dict(streams)


class LiveKitSightings:
    """The newest report of each operator page. Written and read on the event loop."""

    def __init__(self, monotonic: Callable[[], float] = time.monotonic) -> None:
        """``monotonic`` is the clock reports are aged by; tests pass their own."""
        self._monotonic = monotonic
        # Page id to when it reported and what it saw, oldest report first.
        self._reports: dict[str, tuple[float, dict[str, str]]] = {}

    def report(self, page: Any, streams: Any) -> None:
        """Keep one page's report in place of its previous one; a malformed report raises
        :class:`SightingError` and changes nothing."""
        page, seen = _checked(page, streams)
        # Removed first so that the page's new report is the newest entry, whatever its previous position.
        self._reports.pop(page, None)
        self._reports[page] = (self._monotonic(), seen)
        # The page that has been silent longest gives way: a reloaded page reports under a new id.
        while len(self._reports) > MAX_PAGES:
            del self._reports[next(iter(self._reports))]

    def seen(self) -> dict[str, str]:
        """What is known of each stream now: the best of the fresh reports that name it. A stream no fresh
        report names is absent."""
        now = self._monotonic()
        best: dict[str, str] = {}
        for at, streams in self._reports.values():
            if now - at > FRESH_SECONDS:
                continue
            for name, seen in streams.items():
                # One page receiving frames shows they are arriving, whatever another page fails to show.
                if name not in best or _BEST_FIRST.index(seen) < _BEST_FIRST.index(best[name]):
                    best[name] = seen
        return best
